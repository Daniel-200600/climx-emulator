"""Validation of the pure-analog emulator on the lite grid.

Hold out one SSP (target); pool = hist + remaining SSPs. For each target year, the K pool
years with the closest forced global warming are the realizations; the prediction is the
unweighted mean of their (official) indices."""
import numpy as np
import xarray as xr

from common import INDEX_ORDER, OUT, lite_region_mask, rnnse
from forced import ForcedGMT

SCEN = ["hist", "ssp126", "ssp370", "ssp585"]
idx = {s: xr.open_dataset(OUT / f"idx_lite_{s}.nc") for s in SCEN}
ann = {s: xr.open_dataset(OUT / f"ann_lite_{s}.nc") for s in SCEN}
lat, lon = idx["hist"]["lat"].values, idx["hist"]["lon"].values
region = lite_region_mask(lat, lon)
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
gmt = {s: (ann[s]["tas"].values * w).sum((1, 2)) / w.sum() for s in SCEN}
base = gmt["hist"][:51].mean()  # 1850-1900
gmt = {s: g - base for s, g in gmt.items()}
arr = {s: np.stack([idx[s][v].values for v in INDEX_ORDER]) for s in SCEN}  # (15,T,la,lo)


def run(target, K=20, use_true_forced=False, verbose=False):
    pool = [s for s in SCEN if s != target]
    fm = ForcedGMT().fit(pool, gmt)
    w_pool = np.concatenate([fm.predict(s) for s in pool])
    w_tgt = fm.predict(target)
    if use_true_forced:  # oracle check: smoothed actual target GMT
        from numpy.polynomial import polynomial as P
        yrs = np.arange(len(gmt[target]))
        w_tgt = P.polyval(yrs, P.polyfit(yrs, gmt[target], 4))
    pool_idx = np.concatenate([arr[s] for s in pool], axis=1)
    pred = np.empty_like(arr[target])
    for t, wt in enumerate(w_tgt):
        nn = np.argsort(np.abs(w_pool - wt))[:K]
        pred[:, t] = pool_idx[:, nn].mean(1)
    rmse_gmt = np.sqrt(np.mean((fm.predict(target) - gmt[target]) ** 2))
    s = rnnse(arr[target], pred, region, lat, per_index=True)
    if verbose:
        print(target, f"K={K}", "GMT rmse", round(rmse_gmt, 3), "score", round(np.nanmean(s), 4))
        print("   ", dict(zip(INDEX_ORDER, np.round(s, 3))))
    return np.nanmean(s)


if __name__ == "__main__":
    for tgt in ["ssp370", "ssp126"]:
        clim = arr[tgt].mean(1, keepdims=True) * 0 + np.concatenate([arr[s] for s in SCEN if s != tgt], 1)[:, -60:].mean(1, keepdims=True)
        print(tgt, "baseline (pool last-60y mean):", round(rnnse(arr[tgt], np.broadcast_to(clim, arr[tgt].shape), region, lat), 4))
        for K in [5, 10, 20, 40, 80]:
            run(tgt, K, verbose=(K == 20))
            print(tgt, K, round(run(tgt, K), 4), "oracle-GMT:", round(run(tgt, K, True), 4))
