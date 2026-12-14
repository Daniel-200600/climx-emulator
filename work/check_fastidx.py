"""Compare fastidx against official indices on lite data for one scenario."""
import sys
import time

import numpy as np
import xarray as xr

from common import I, INDEX_ORDER, OUT, open_lite
from fastidx import year_indices

name = sys.argv[1] if len(sys.argv) > 1 else "ssp370"
hist = open_lite("hist")
ds = hist if name == "hist" else open_lite(name)
off = xr.open_dataset(OUT / f"idx_lite_{name}.nc")
bp = I.DEFAULT_BASE_PERIOD
thr = {}
for key, var, q in [("tx90", "tasmax", 90.0), ("tn10", "tasmin", 10.0), ("pr95", "pr", 95.0)]:
    th = I._percentile_threshold(var, q, hist, bp, 5)
    thr[key] = np.asarray(th.transpose("dayofyear", "lat", "lon").values, dtype=np.float64)
np.savez(OUT / "thr_lite.npz", **thr)
nla, nlo = ds.sizes["lat"], ds.sizes["lon"]
V = {v: ds[v].transpose("time", "lat", "lon").values.reshape(-1, nla * nlo) for v in ["tasmax", "tasmin", "tas", "pr"]}
years = ds["time"].dt.year.values
doy = ds["time"].dt.dayofyear.values
t0 = time.time()
res = {k: [] for k in INDEX_ORDER}
for y in np.unique(years):
    sel = np.where(years == y)[0]
    d = doy[sel] - 1
    i0 = sel[0]
    prev = V["pr"][i0 - 4:i0] if i0 >= 4 else None
    o = year_indices(V["tasmax"][sel], V["tasmin"][sel], V["tas"][sel], V["pr"][sel],
                     thr["tx90"].reshape(365, -1)[d], thr["tn10"].reshape(365, -1)[d],
                     thr["pr95"].reshape(365, -1)[d], prev)
    for k in INDEX_ORDER:
        res[k].append(o[k])
print("fast time", round(time.time() - t0, 2), "s for", len(np.unique(years)), "years")
for k in INDEX_ORDER:
    a = np.array(res[k]).reshape(-1, nla, nlo)
    b = off[k].transpose("year", "lat", "lon").values
    diff = np.abs(a - b)
    bad = np.nanmax(diff)
    nbad = int((diff > 1e-3).sum())
    print(f"{k:7s} maxdiff {bad:.4g}  n>1e-3: {nbad} / {diff.size}  nan_off {int(np.isnan(b).sum())}")
