"""ClimX main track - warming-level analog emulator with delta adjustment.

Emulator (daily fields first, indices second):
  * Forced global-mean warming w(year) is predicted from forcings (log CO2 + global SO2
    emissions, 4-yr exponential memory, ridge regression) fitted on training scenarios.
  * Realization k of target year Y = the daily tasmax/tasmin/tas/pr fields of the k-th
    training year A (historical + training SSPs) with the closest forced warming,
    adjusted by per-cell, per-month pattern scaling:
        T'  = T_A  + b(cell, month) * (w(Y) - w(A))       for tasmax, tasmin, tas
        pr' = pr_A * exp(g(cell, month) * (w(Y) - w(A)))
    where b, g are least-squares slopes of monthly means on forced warming (training data).
  * The 15 indices are computed on each realization's daily series (2015-2100) with an
    exact re-implementation of src/indices_xclim.py (verified bit-identical on all lite
    training data), then averaged with an unweighted mean across realizations.

MODE=val   : train on hist+ssp126+ssp585, emulate ssp370, score with official rnNSE.py
MODE=final : train on hist+ssp126+ssp370+ssp585, emulate ssp245, write submissions.
"""
from __future__ import annotations

import gc
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()
MODE = os.environ.get("CLIMX_MODE", "__MODE__")
GRID = os.environ.get("CLIMX_GRID", "full")          # full | lite (lite = local test)
KS = [int(k) for k in os.environ.get("CLIMX_KS", "__KS__").split(",")]
KMAX = max(KS)
PATTERNS = os.environ.get("CLIMX_PATTERNS", "native")   # native | lite
# variance scaling of daily temperature anomalies around the monthly mean (1 = on)
VARSCALE = os.environ.get("CLIMX_VARSCALE", "__VS__") == "1"
# weight of the global SO2 emission mismatch in the analog distance (0 = warming only)
_lam = os.environ.get("CLIMX_LAM", "__LAM__")
LAM = float(_lam) if _lam[:1].isdigit() else 0.0
ON_KAGGLE = Path("/kaggle").exists()
WORK = Path("/kaggle/working") if ON_KAGGLE else Path(os.environ.get("CLIMX_WORK", "."))
LITE_DIR = Path("/kaggle/input/climx-main-track") if ON_KAGGLE else Path(os.environ["CLIMX_LITE"])
HF = "https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main"
REPO = WORK / "ClimX"


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


if ON_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xclim==0.59.1", "h5py", "-U", "huggingface_hub", "hf_xet"], check=False)
    hits = list(Path("/kaggle/input").rglob("*subsampled_16_train_ssp126.nc"))
    if hits:
        LITE_DIR = hits[0].parent
    else:  # fall back to the organisers' Hugging Face copy of the lite files
        LITE_DIR = WORK / "lite"
        LITE_DIR.mkdir(exist_ok=True)
        for k in ["forcings_all", "test_forcings_ssp245", "train_ssp126", "train_ssp370", "train_ssp585",
                  "hist_train_1850_1931", "hist_train_1932_2014"]:
            fn = f"NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_{k}.nc"
            if not (LITE_DIR / fn).exists():
                subprocess.run(["curl", "-sSL", "--retry", "5", "-o", str(LITE_DIR / fn),
                                f"https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/lite/{fn}"], check=True)
    print("LITE_DIR", LITE_DIR, flush=True)
    if not REPO.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/IPL-UV/ClimX.git", str(REPO)], check=True)
else:
    REPO = Path(os.environ["CLIMX_REPO"])
sys.path.insert(0, str(REPO))

import h5py  # noqa: E402
import numba as nb  # noqa: E402
import xarray as xr  # noqa: E402

INDEX_ORDER = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL",
               "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
MONTH_LEN = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MONTH_OF_DOY = np.repeat(np.arange(12), MONTH_LEN).astype(np.int64)
JULY1 = 181
# fixed thresholds compared in float32, as NumPy does for float32 data vs Python floats
C27315 = np.float32(273.15)
C29315 = np.float32(293.15)
C29815 = np.float32(298.15)
C27815 = np.float32(278.15)
LITE_PFX = "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
FULL_PFX = "NorESM2-MM_r1i1p1f1_with_forcing_"
FILES = {  # (file key, first year, n_years)
    "hist": [("hist_train_1850_1931", 1850, 82), ("hist_train_1932_2014", 1932, 83)],
    "ssp126": [("train_ssp126", 2015, 86)],
    "ssp370": [("train_ssp370", 2015, 86)],
    "ssp585": [("train_ssp585", 2015, 86)],
}
TVARS = ["tasmax", "tasmin", "tas"]

# ======================================================================================
# 1. Data access
# ======================================================================================
_H5 = {}
LAND = None   # indices of scored (AR6 land) cells; None = all cells


HF_LOCAL = Path("/tmp/hf")


def h5file(key: str):
    """Full-resolution files are downloaded whole (fast hf_xet transfer) then read locally."""
    if key not in _H5:
        if GRID == "lite":
            _H5[key] = h5py.File(LITE_DIR / f"{LITE_PFX}{key}.nc", "r")
        else:
            from huggingface_hub import hf_hub_download
            t = time.time()
            for attempt in range(30):   # retry: the Hub rate-limits concurrent downloads (HTTP 429)
                try:
                    p = hf_hub_download("isp-uv-es/ClimX", f"full/{FULL_PFX}{key}.nc", repo_type="dataset",
                                        local_dir=str(HF_LOCAL))
                    break
                except Exception as e:  # noqa: BLE001
                    log("download retry", attempt, key, type(e).__name__, str(e)[:120])
                    time.sleep(min(60 * (attempt + 1), 300))
            else:
                raise RuntimeError(f"download failed: {key}")
            log("downloaded", key, round(os.path.getsize(p) / 1e9, 1), "GB in", round(time.time() - t), "s")
            _H5[key] = h5py.File(p, "r")
    return _H5[key]


def release(key: str):
    if key in _H5:
        _H5.pop(key).close()
    if GRID != "lite":   # free disk: a Kaggle session cannot hold all four files (~130 GB)
        fp = HF_LOCAL / "full" / f"{FULL_PFX}{key}.nc"
        if fp.exists():
            fp.unlink()
    gc.collect()


def locate(scen: str, year: int):
    for key, y0, ny in FILES[scen]:
        if y0 <= year < y0 + ny:
            return key, (year - y0) * 365
    raise KeyError((scen, year))


def read_days(scen: str, year: int, var: str, d0: int = 0, d1: int = 365) -> np.ndarray:
    """Daily maps (ndays, nlat*nlon) float32 for days [d0, d1) of `year` (files end on Dec 30
    of their last year: the result is then shorter)."""
    key, off = locate(scen, year)
    ds = h5file(key)[var]
    nt = ds.shape[1]
    a, b = off + d0, min(off + d1, nt)
    arr = ds[0, a:b]
    arr = arr.reshape(arr.shape[0], -1)
    if LAND is not None:
        arr = arr[:, LAND]
    return np.ascontiguousarray(arr, dtype=np.float32)


def read_year(scen, year):
    return {v: read_days(scen, year, v) for v in TVARS + ["pr"]}


# ======================================================================================
# 2. Lite-grid quantities: forcings, global warming, warming patterns
# ======================================================================================
def lite_ds(key):
    ds = xr.open_dataset(LITE_DIR / f"{LITE_PFX}{key}.nc")
    if "forcing_scenario" in ds.dims:
        ds = ds.isel(forcing_scenario=0, drop=True)
    return ds


def forcing_table(name):
    key = {"hist": "hist_train_1850_1931", "ssp245": "test_forcings_ssp245"}.get(name, f"train_{name}")
    ds = lite_ds(key)
    co2 = ds["CO2_LBC"].values.astype(float)
    w = np.cos(np.deg2rad(ds["lat"]))
    so2 = ds["SO2"].weighted(w).mean(("lat", "lon")).values.reshape(len(co2), 12).mean(1)
    return np.stack([np.log(co2), so2], 1)


class ForcedGMT:
    """Forced global warming from log CO2 and global SO2 emissions with a 4-yr exponential
    memory; ridge 1e-2. Chosen by leave-one-scenario-out RMSE on training scenarios."""

    def __init__(self, tau=4.0, ridge=1e-2):
        self.tau, self.ridge = tau, ridge
        self.F = {}

    def feats(self, name):
        a = np.exp(-1.0 / self.tau)
        Fh = self.F.setdefault("hist", forcing_table("hist"))
        s = Fh[0].copy()
        rows_h = []
        for f in Fh:
            s = a * s + (1 - a) * f
            rows_h.append(s.copy())
        if name == "hist":
            return np.array(rows_h)
        rows = []
        for f in self.F.setdefault(name, forcing_table(name)):
            s = a * s + (1 - a) * f
            rows.append(s.copy())
        return np.array(rows)

    def fit(self, names, gmt):
        X = np.concatenate([self.feats(n) for n in names])
        y = np.concatenate([gmt[n] for n in names])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        A = Z.T @ Z + self.ridge * len(Z) * np.diag([0.0] + [1.0] * X.shape[1])
        self.coef = np.linalg.solve(A, Z.T @ y)
        return self

    def predict(self, name):
        X = self.feats(name)
        return np.c_[np.ones(len(X)), (X - self.mu) / self.sd] @ self.coef


def lite_daily(scen, var):
    parts = [lite_ds(k)[var].transpose("time", "lat", "lon").values for k, _, _ in FILES[scen]]
    a = np.concatenate(parts).reshape(-1, 216).astype(np.float32)
    ny = int(np.ceil(a.shape[0] / 365))
    if a.shape[0] < ny * 365:
        a = np.vstack([a, a[-(ny * 365 - a.shape[0]):]])
    return a.reshape(ny, 365, 216)


def lite_gmt_and_patterns(pool, wf):
    lat = lite_ds("train_ssp126")["lat"].values
    wl = np.repeat(np.cos(np.deg2rad(lat)), 18)
    wl /= wl.sum()
    gmt, mon = {}, {v: [] for v in TVARS + ["pr"]}
    for s in ["hist", "ssp126", "ssp370", "ssp585"]:
        tas = lite_daily(s, "tas")
        gmt[s] = tas.mean(1) @ wl
    base = gmt["hist"][:51].mean()
    gmt = {s: g - base for s, g in gmt.items()}
    if wf is None:
        return gmt, None
    for s in pool:
        for v in TVARS + ["pr"]:
            d = lite_daily(s, v)
            m = np.stack([d[:, MONTH_OF_DOY == i].mean(1) for i in range(12)], 1)
            mon[v].append(np.log(m * 86400 + 1e-3) if v == "pr" else m)
    W = np.concatenate([wf[s] for s in pool])
    P = np.linalg.pinv(np.c_[np.ones_like(W), W])
    pat = {v: np.einsum("ky,ymn->kmn", P, np.concatenate(mon[v]))[1] for v in mon}  # (12, 216)
    return gmt, pat


def native_patterns(pool_ids, w_pool, file_order):
    """Per-cell, per-month least-squares slopes of monthly means on forced warming, fitted on
    the native-grid daily fields of every pool year (pr fitted on log of the monthly mean)."""
    names = TVARS + ["pr"] + ([v + "_sd" for v in TVARS] if VARSCALE else [])
    mon = {v: np.zeros((len(pool_ids), 12, len(LAND)), np.float64) for v in names}
    for key in file_order:
        js = [j for j in range(len(pool_ids)) if locate(*pool_ids[j])[0] == key]
        for j in js:
            f = read_year(*pool_ids[j])
            m = MONTH_OF_DOY[:f["tas"].shape[0]]
            for v in TVARS + ["pr"]:
                mon[v][j] = np.stack([f[v][m == i].mean(0) for i in range(12)])
            if VARSCALE:
                for v in TVARS:
                    mon[v + "_sd"][j] = np.log(np.stack([f[v][m == i].std(0) for i in range(12)]) + 1e-3)
            del f
        release(key)
        log("monthly means", key, len(js), "years")
    mon["pr"] = np.log(mon["pr"] * 86400 + 1e-3)
    P = np.linalg.pinv(np.c_[np.ones_like(w_pool), w_pool])
    return {v: np.ascontiguousarray(np.einsum("ky,ymn->kmn", P, mon[v])[1], dtype=np.float32) for v in mon}


def upsample_pattern(p, nlat, nlon):
    """(12, 216) lite pattern -> (12, nlat*nlon) by block replication (lite cell = 16x16 block)."""
    if nlat == 12:
        return p.astype(np.float32)
    f = nlat // 12
    p = p.reshape(12, 12, 18).repeat(f, 1).repeat(f, 2)
    return np.ascontiguousarray(p.reshape(12, -1), dtype=np.float32)


# ======================================================================================
# 3. Percentile thresholds with the official code (hist 1961-1990, 5-day window)
# ======================================================================================
def thresholds(n_cells, nlat, nlon):
    import cftime
    import xclim
    cache = WORK / f"thr_{GRID}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    times = xr.date_range("1961-01-01 12:00", periods=30 * 365, freq="D", calendar="noleap", use_cftime=True)
    out = {}
    for key, var, q in [("tx90", "tasmax", 90.0), ("tn10", "tasmin", 10.0), ("pr95", "pr", 95.0)]:
        data = np.concatenate([read_days("hist", y, var) for y in range(1961, 1991)])  # (10950, n)
        res = np.empty((365, n_cells), np.float64)
        band = max(1, nlat // 12)
        for i0 in range(0, nlat, band):
            sl = slice(i0 * nlon, min(nlat, i0 + band) * nlon)
            da = xr.DataArray(data[:, sl].reshape(len(times), -1, nlon), dims=("time", "lat", "lon"),
                              coords={"time": times})
            # identical call to src/indices_xclim._percentile_threshold
            p = xclim.core.calendar.percentile_doy(da, window=5, per=q).squeeze("percentiles", drop=True)
            res[:, sl] = p.transpose("dayofyear", "lat", "lon").values.reshape(365, -1)
        out[key] = res
        log("threshold", key, "done")
        del data
        gc.collect()
    np.savez(cache, **out)
    return out


# ======================================================================================
# 4. Fused index kernel (exact re-implementation of the official 15 indices)
# ======================================================================================
@nb.njit(parallel=True, cache=True, fastmath=False)
def indices_kernel(tx, tn, tg, pr, prev, has_prev, stx, stn, stg, sx, sn, sg, fpr, mon, tx90, tn10, pr95, out, wgt):
    """Accumulate wgt * indices of the adjusted fields into out (15, n).
    tx,tn,tg,pr: (T, n) float32 base fields; stx/stn/stg: (12, n) float32 shifts already
    multiplied by dw; fpr: (12, n) float32 precip factors; prev: (4, n) float32 adjusted pr of
    the previous 4 days of the realization (has_prev=0 at series start)."""
    T, n = tx.shape
    for j in nb.prange(n):
        txx = -1e30
        tnn = 1e30
        su = 0.0
        tr = 0.0
        fd = 0.0
        idd = 0.0
        wsdi = 0.0
        csdi = 0.0
        runw = 0
        runc = 0
        # GSL state
        gstart = -1
        grun = 0
        gend = -1
        gcrun = 0
        # precip state
        rx5 = -1e30
        cdd = 0.0
        cwd = 0.0
        rd = 0
        rw = 0
        r95 = 0.0
        r10 = 0.0
        wsum = 0.0
        wcnt = 0.0
        w0 = np.float32(0.0)
        w1 = np.float32(0.0)
        w2 = np.float32(0.0)
        w3 = np.float32(0.0)
        nwin = 0
        if has_prev:
            w0 = np.float32(prev[0, j] * np.float32(86400.0))
            w1 = np.float32(prev[1, j] * np.float32(86400.0))
            w2 = np.float32(prev[2, j] * np.float32(86400.0))
            w3 = np.float32(prev[3, j] * np.float32(86400.0))
            nwin = 4
        for t in range(T):
            m = mon[t]
            # adjusted value = scale * base + shift (scale = 1 gives exactly base + shift)
            x = np.float32(np.float32(tx[t, j] * sx[m, j]) + stx[m, j])
            y = np.float32(np.float32(tn[t, j] * sn[m, j]) + stn[m, j])
            g = np.float32(np.float32(tg[t, j] * sg[m, j]) + stg[m, j])
            p = np.float32(pr[t, j] * fpr[m, j])
            pm = np.float32(p * np.float32(86400.0))
            if x > txx:
                txx = x
            if y < tnn:
                tnn = y
            if x > C29815:
                su += 1
            if x < C27315:
                idd += 1
            if y > C29315:
                tr += 1
            if y < C27315:
                fd += 1
            # WSDI / CSDI (runs >= 6 days inside the year)
            if x > tx90[t, j]:
                runw += 1
            else:
                if runw >= 6:
                    wsdi += runw
                runw = 0
            if y < tn10[t, j]:
                runc += 1
            else:
                if runc >= 6:
                    csdi += runc
                runc = 0
            # GSL
            if gstart < 0:
                if g >= C27815:
                    grun += 1
                    if grun >= 6:
                        s = t - 5
                        if s < JULY1:
                            gstart = s
                        else:
                            gstart = -2  # start after mid date -> no season
                else:
                    grun = 0
            elif gstart >= 0 and gend < 0:
                if g < C27815:
                    gcrun += 1
                    if gcrun >= 6 and (t - 5) >= JULY1:
                        gend = t - 5
                else:
                    gcrun = 0
            # Rx5day (rolling 5-day sum over the continuous realization series)
            if nwin >= 4:
                s5 = np.float64(w0) + np.float64(w1) + np.float64(w2) + np.float64(w3) + np.float64(pm)
                if s5 > rx5:
                    rx5 = s5
            w0 = w1
            w1 = w2
            w2 = w3
            w3 = pm
            nwin += 1
            # CDD / CWD
            if pm < 1.0:
                rd += 1
                if rw > cwd:
                    cwd = rw
                rw = 0
            else:
                rw += 1
                if rd > cdd:
                    cdd = rd
                rd = 0
                wsum += pm
                wcnt += 1
            if pm > pr95[t, j]:
                r95 += pm
            if pm >= 10.0:
                r10 += 1
        if runw >= 6:
            wsdi += runw
        if runc >= 6:
            csdi += runc
        if rd > cdd:
            cdd = rd
        if rw > cwd:
            cwd = rw
        if gstart >= 0:
            gsl = (gend if gend >= 0 else T) - gstart
        else:
            gsl = 0.0
        sdii = wsum / wcnt if wcnt > 0 else 0.0
        out[0, j] += wgt * txx
        out[1, j] += wgt * tnn
        out[2, j] += wgt * su
        out[3, j] += wgt * tr
        out[4, j] += wgt * fd
        out[5, j] += wgt * idd
        out[6, j] += wgt * wsdi
        out[7, j] += wgt * csdi
        out[8, j] += wgt * gsl
        out[9, j] += wgt * rx5
        out[10, j] += wgt * cdd
        out[11, j] += wgt * cwd
        out[12, j] += wgt * r95
        out[13, j] += wgt * r10
        out[14, j] += wgt * sdii


# ======================================================================================
# 5. Main
# ======================================================================================
def main():
    if MODE == "val":
        pool, target = ["hist", "ssp126", "ssp585"], "ssp370"
    else:
        pool, target = ["hist", "ssp126", "ssp370", "ssp585"], "ssp245"
    log("MODE", MODE, "GRID", GRID, "KS", KS)

    gmt, _ = lite_gmt_and_patterns(pool, None)
    fm = ForcedGMT().fit(pool, gmt)
    wf = {s: fm.predict(s) for s in pool}
    w_tgt = fm.predict(target)
    _, pat_lite = lite_gmt_and_patterns(pool, wf)
    log("forced warming target range", w_tgt.min().round(2), w_tgt.max().round(2))

    k0 = FILES["hist"][1][0]
    f0 = h5file(k0)
    nlat, nlon = f0["lat"].shape[0], f0["lon"].shape[0]
    lat = f0["lat"][:]
    lon = f0["lon"][:]
    assert np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0)
    nfull = nlat * nlon
    thr = thresholds(nfull, nlat, nlon)
    import importlib.util
    spec = importlib.util.spec_from_file_location("rnNSE", REPO / "rnNSE.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    if GRID == "full":
        reg = R._decode_mask()[0]
    else:
        sys.path.insert(0, str(Path(__file__).parent.parent / "work"))
        from common import lite_region_mask
        reg = lite_region_mask(lat, lon)
    assert reg.shape == (nlat, nlon)
    global LAND
    LAND = np.flatnonzero(reg.ravel() >= 0)
    n = len(LAND)
    log("scored land cells:", n, "of", nfull)
    tx90 = np.ascontiguousarray(thr["tx90"][:, LAND], dtype=np.float64)
    tn10 = np.ascontiguousarray(thr["tn10"][:, LAND], dtype=np.float64)
    pr95 = np.ascontiguousarray(thr["pr95"][:, LAND] * 86400.0, dtype=np.float64)

    # ---- analog pool: historical years 1932-2014 (one file) + training SSP years
    pool_ids, w_list, a_list = [], [], []
    so2 = {s: forcing_table(s)[:, 1] for s in pool + [target]}   # annual global SO2 emissions
    for s in pool:
        y0 = FILES[s][0][1]
        for i, y in enumerate(range(y0, y0 + len(wf[s]))):
            if s == "hist" and y < 1932:
                continue
            if s == "hist" and y == 2014 or s != "hist" and y == 2100:
                continue   # incomplete years (files end on Dec 30): not used as analogs
            pool_ids.append((s, y))
            w_list.append(wf[s][i])
            a_list.append(so2[s][i])
    w_pool = np.array(w_list)
    a_pool = np.array(a_list)
    a_tgt = so2[target]
    T = len(w_tgt)
    # days of each target year, from the target file's time axis (it ends on Dec 30, 2100)
    nt_tgt = lite_ds("test_forcings_ssp245" if target == "ssp245" else f"train_{target}").sizes["time"]
    TLEN = np.array([min(365, nt_tgt - 365 * t) for t in range(T)])
    log("target year lengths: last", TLEN[-3:])
    file_order = ["hist_train_1932_2014", "train_ssp126", "train_ssp370", "train_ssp585"]
    if PATTERNS == "native":
        pat = native_patterns(pool_ids, w_pool, file_order)
    else:
        pat = {v: upsample_pattern(pat_lite[v], nlat, nlon)[:, LAND] for v in pat_lite}
    log("patterns", PATTERNS, "tas slope land mean", float(pat["tas"].mean().round(3)))
    # realization k of target year t uses pool year order[t, k] (k-th closest forced warming)
    sw, sa = w_pool.std(), a_pool.std()
    order = np.array([np.argsort(np.abs(w_pool - w_tgt[t]) / sw + LAM * np.abs(a_pool - a_tgt[t]) / sa,
                                 kind="stable")[:KMAX] for t in range(T)])
    log("analog distance: SO2 weight", LAM)
    needed = sorted(set(order.ravel().tolist()))
    log("pool years needed:", len(needed), "of", len(pool_ids))
    uses = {j: [] for j in needed}
    for t in range(T):
        for k in range(KMAX):
            uses[order[t, k]].append((t, k))

    preds = {K: np.zeros((T, 15, n), np.float64) for K in KS}   # float64: exact means
    rx5_in = np.zeros((T, KMAX, n), np.float32)   # Rx5day over windows inside the year
    head4, tail4 = {}, {}
    acc = np.zeros((15, n), np.float64)
    truth = np.zeros((T, 15, n), np.float32) if MODE == "val" else None
    zero12 = np.zeros((12, n), np.float32)
    one12 = np.ones((12, n), np.float32)
    nop = np.zeros((4, n), np.float32)
    c = 0
    for key in file_order:
        js = [j for j in needed if locate(*pool_ids[j])[0] == key]
        do_truth = MODE == "val" and key == f"train_{target}"
        if not js and not do_truth:
            continue
        for j in js:
            s, y = pool_ids[j]
            f = read_year(s, y)
            nd = f["tasmax"].shape[0]
            mon = MONTH_OF_DOY[:nd]
            head4[j] = f["pr"][:4].copy()
            tail4[j] = f["pr"][-4:].copy()
            if VARSCALE:   # monthly means of this analog year, centre of the anomaly scaling
                mA = {v: np.stack([f[v][mon == i].mean(0) for i in range(12)]).astype(np.float32) for v in TVARS}
            for (t, k) in uses[j]:
                dw = np.float32(w_tgt[t] - w_pool[j])
                if VARSCALE:
                    sc = {v: np.exp(pat[v + "_sd"] * dw).astype(np.float32) for v in TVARS}
                    st = {v: (pat[v] * dw + mA[v] * (1.0 - sc[v])).astype(np.float32) for v in TVARS}
                else:
                    sc = {v: one12 for v in TVARS}
                    st = {v: (pat[v] * dw).astype(np.float32) for v in TVARS}
                fpr = np.exp(pat["pr"] * dw).astype(np.float32)
                L = TLEN[t]   # emulate the target year with its own number of days
                acc[:] = 0.0
                indices_kernel(f["tasmax"][:L], f["tasmin"][:L], f["tas"][:L], f["pr"][:L], nop, 0,
                               st["tasmax"], st["tasmin"], st["tas"], sc["tasmax"], sc["tasmin"], sc["tas"],
                               fpr, mon[:L],
                               tx90, tn10, pr95, acc, 1.0)
                rx5_in[t, k] = acc[9]
                acc[9] = 0.0
                for K in KS:
                    if k < K:
                        preds[K][t] += acc / K
            c += 1
            if c % 10 == 1:
                log(f"pool year {c}/{len(needed)} ({s} {y}) uses={len(uses[j])}")
            del f
        if do_truth:
            for t, y in enumerate(range(2015, 2015 + T)):
                f = read_year(target, y)
                mon = MONTH_OF_DOY[:f["tasmax"].shape[0]]
                if t > 0:
                    prev, hp = read_days(target, y - 1, "pr", 361, 365)[-4:], 1
                else:
                    prev, hp = nop, 0
                acc[:] = 0.0
                indices_kernel(f["tasmax"], f["tasmin"], f["tas"], f["pr"], prev, hp,
                               zero12, zero12, zero12, one12, one12, one12, one12, mon, tx90, tn10, pr95, acc, 1.0)
                truth[t] = acc
            log("truth computed")
        release(key)

    # ---- Rx5day: add the 5-day windows that cross Jan 1 of each realization's series
    # (previous days = adjusted Dec tail of the analog used for year t-1 by the same realization)
    for t in range(T):
        for k in range(KMAX):
            rx = rx5_in[t, k]
            if t > 0:
                j, jp = order[t, k], order[t - 1, k]
                dw = np.float32(w_tgt[t] - w_pool[j])
                dwp = np.float32(w_tgt[t - 1] - w_pool[jp])
                fh = np.exp(pat["pr"][0] * dw).astype(np.float32)
                fp = np.exp(pat["pr"][11] * dwp).astype(np.float32)
                hd = ((head4[j] * fh[None]).astype(np.float32) * np.float32(86400.0)).astype(np.float32)
                tl = ((tail4[jp] * fp[None]).astype(np.float32) * np.float32(86400.0)).astype(np.float32)
                seq = np.vstack([tl, hd]).astype(np.float64)  # 8 days: Dec 28-31, Jan 1-4
                bnd = np.max(np.stack([seq[d:d + 5].sum(0) for d in range(4)]), 0)
                rx = np.maximum(rx, bnd.astype(np.float32))
            for K in KS:
                if k < K:
                    preds[K][t, 9] += rx / K
    def full(a):
        out = np.zeros(a.shape[:-1] + (nfull,), np.float32)
        out[..., LAND] = a
        return out
    preds = {K: full(preds[K]) for K in KS}
    if truth is not None:
        truth = full(truth)
    n = nfull
    for K in KS:
        np.save(WORK / f"pred_{MODE}_{GRID}_K{K}.npy", preds[K])
    log("emulation done")

    if MODE == "val":
        np.save(WORK / f"truth_{target}_{GRID}.npy", truth)
        import pandas as pd
        if GRID == "full":
            sol = pd.DataFrame({k: truth[:, i].ravel() for i, k in enumerate(INDEX_ORDER)})
            for K in KS:
                sub = pd.DataFrame({k: preds[K][:, i].ravel() for i, k in enumerate(INDEX_ORDER)})
                log(f"VAL ssp370 official rnNSE K={K}: {R.score(sol.copy(), sub, 'row_id'):.5f}")
        else:
            sys.path.insert(0, str(Path(__file__).parent.parent / "work"))
            from common import lite_region_mask, rnnse
            reg = lite_region_mask(lat, lon)
            g = truth.transpose(1, 0, 2).reshape(15, T, nlat, nlon)
            for K in KS:
                p = preds[K].transpose(1, 0, 2).reshape(15, T, nlat, nlon)
                log(f"VAL ssp370 lite rnNSE K={K}: {rnnse(g, p, reg, lat):.5f}")
    else:
        import pandas as pd
        for K in KS:
            ds = xr.Dataset({k: (("time", "lat", "lon"), preds[K][:, i].reshape(T, nlat, nlon))
                             for i, k in enumerate(INDEX_ORDER)},
                            coords={"time": np.array([np.datetime64(f"{y}-01-01", "ns") for y in range(2015, 2015 + T)]),
                                    "lat": lat, "lon": lon})
            import src.utils.kaggle_submission as ks
            path = WORK / f"submission_K{K}.parquet"
            ks.write_kaggle_submission_parquet(ds, path)
            log("wrote", path, path.stat().st_size // 2**20, "MB")
    log("ALL DONE")


if __name__ == "__main__":
    main()
