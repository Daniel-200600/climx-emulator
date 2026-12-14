"""Validation of the analog + delta-adjusted emulator on the lite grid (fast indices).

Realization k for target year Y: daily fields of pool year A_k (k-th closest forced
warming), with temperatures shifted by b_cell,month * (w*(Y) - w(A_k)) and
precipitation scaled by exp(g_cell,month * (w*(Y) - w(A_k))). Prediction = unweighted
mean over K realizations of the indices computed on each realization."""
import argparse
import time

import numpy as np
import xarray as xr

from common import INDEX_ORDER, OUT, lite_region_mask, open_lite, rnnse
from fastidx import MONTH_LEN, year_indices
from forced import ForcedGMT

SCEN = ["hist", "ssp126", "ssp370", "ssp585"]
MONTH_OF_DOY = np.repeat(np.arange(12), MONTH_LEN)
TVARS = ["tasmax", "tasmin", "tas"]


def load_daily():
    cache = OUT / "daily_lite.npz"
    if cache.exists():
        z = np.load(cache)
        return {s: {v: z[f"{s}_{v}"] for v in TVARS + ["pr"]} for s in SCEN}
    D, save = {}, {}
    for s in SCEN:
        ds = open_lite(s)
        D[s] = {}
        for v in TVARS + ["pr"]:
            a = ds[v].transpose("time", "lat", "lon").values.reshape(-1, 216).astype(np.float32)
            # pad the missing final Dec 31 (files end on Dec 30) by repeating Dec 30
            ny = int(np.ceil(a.shape[0] / 365))
            if a.shape[0] < ny * 365:
                a = np.vstack([a, a[-(ny * 365 - a.shape[0]):]])
            D[s][v] = a.reshape(ny, 365, 216)
            save[f"{s}_{v}"] = D[s][v]
    np.savez(cache, **save)
    return D


D = load_daily()
idx = {s: xr.open_dataset(OUT / f"idx_lite_{s}.nc") for s in SCEN}
lat, lon = idx["hist"]["lat"].values, idx["hist"]["lon"].values
region = lite_region_mask(lat, lon)
truth = {s: np.stack([idx[s][v].values for v in INDEX_ORDER]) for s in SCEN}
wlat = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
wflat = (wlat / wlat.sum()).ravel()
gmt = {s: D[s]["tas"].mean(1) @ wflat for s in SCEN}
base = gmt["hist"][:51].mean()
gmt = {s: g - base for s, g in gmt.items()}
z = np.load(OUT / "thr_lite.npz")
THR = {k: z[k].reshape(365, -1) for k in ["tx90", "tn10", "pr95"]}


def fit_patterns(pool, wf):
    """Per cell & month: T = a + b w ; log pr = a + g w (least squares over pool years)."""
    W = np.concatenate([wf[s] for s in pool])
    X = np.c_[np.ones_like(W), W]
    P = np.linalg.pinv(X)
    pat = {}
    for v in TVARS + ["pr"]:
        A = np.concatenate([D[s][v] for s in pool])  # (Y,365,n)
        mon = np.stack([A[:, MONTH_OF_DOY == m].mean(1) for m in range(12)], 1)  # (Y,12,n)
        if v == "pr":
            mon = np.log(mon * 86400 + 1e-3)
        coef = np.einsum("ky,ymn->kmn", P, mon)
        pat[v] = coef[1]  # slope (12, n)
    return pat


def emulate(target, pool, K=20, delta=True, sel_window=None, verbose=True):
    fm = ForcedGMT().fit(pool, gmt)
    wf = {s: fm.predict(s) for s in pool}
    w_tgt = fm.predict(target)
    pat = fit_patterns(pool, wf) if delta else None
    pool_ids = [(s, i) for s in pool for i in range(len(wf[s]))]
    w_pool = np.concatenate([wf[s] for s in pool])
    T = len(w_tgt)
    pred = np.zeros((15, T, 216))
    for t in range(T):
        order = np.argsort(np.abs(w_pool - w_tgt[t]))[:K]
        acc = np.zeros((15, 216))
        for j in order:
            s, i = pool_ids[j]
            dw = w_tgt[t] - w_pool[j]
            f = {}
            for v in TVARS:
                f[v] = D[s][v][i] + (pat[v][MONTH_OF_DOY] * dw if delta else 0.0)
            f["pr"] = D[s]["pr"][i] * (np.exp(pat["pr"][MONTH_OF_DOY] * dw) if delta else 1.0)
            prev = D[s]["pr"][i - 1][-4:] if i > 0 else None
            o = year_indices(f["tasmax"], f["tasmin"], f["tas"], f["pr"], THR["tx90"], THR["tn10"], THR["pr95"], prev)
            acc += np.stack([o[k] for k in INDEX_ORDER])
        pred[:, t] = acc / K
    pred = pred.reshape(15, T, len(lat), len(lon))
    sc = rnnse(truth[target], pred, region, lat, per_index=True)
    if verbose:
        print(f"{target} K={K} delta={delta}: {np.nanmean(sc):.4f}  " +
              " ".join(f"{k}:{v:.3f}" for k, v in zip(INDEX_ORDER, sc)), flush=True)
    return np.nanmean(sc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="ssp370,ssp126")
    ap.add_argument("--K", default="10,20,40,80")
    a = ap.parse_args()
    for tgt in a.targets.split(","):
        pool = [s for s in SCEN if s != tgt]
        for K in map(int, a.K.split(",")):
            t0 = time.time()
            emulate(tgt, pool, K, delta=False)
            emulate(tgt, pool, K, delta=True)
            print("   time", round(time.time() - t0), "s", flush=True)
