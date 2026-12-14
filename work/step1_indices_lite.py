"""Compute official indices for every training year (lite grid) + annual tas fields."""
import time

from common import OUT, compute_indices, open_lite

hist = open_lite("hist")
for name in ["hist", "ssp126", "ssp370", "ssp585"]:
    t0 = time.time()
    ds = hist if name == "hist" else open_lite(name)
    idx = compute_indices(ds, hist)
    idx.to_netcdf(OUT / f"idx_lite_{name}.nc")
    # annual-mean fields for warming-level analysis
    ann = ds[["tas", "tasmax", "tasmin", "pr"]].groupby("time.year").mean()
    ann.to_netcdf(OUT / f"ann_lite_{name}.nc")
    print(name, idx.sizes, f"{time.time() - t0:.0f}s", flush=True)
