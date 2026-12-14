"""Shared helpers for the ClimX analog-emulator experiments."""
from __future__ import annotations

import inspect
import sys
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
DATA = ROOT / "data"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(REPO))

from src import indices_xclim as I  # noqa: E402  (official index code)

INDEX_ORDER = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL",
               "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
TARGET_VARS = ["tas", "tasmax", "tasmin", "pr"]
PFX = "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"


def _squeeze(ds: xr.Dataset) -> xr.Dataset:
    if "forcing_scenario" in ds.dims:
        ds = ds.isel(forcing_scenario=0, drop=True)
    return ds.drop_vars("forcing_scenario", errors="ignore")


def open_lite(name: str, variables=TARGET_VARS) -> xr.Dataset:
    """name: hist | ssp126 | ssp370 | ssp585"""
    d = DATA / "lite"
    if name == "hist":
        parts = [xr.open_dataset(d / f"{PFX}hist_train_{p}.nc")[variables] for p in ("1850_1931", "1932_2014")]
        ds = xr.concat([_squeeze(p) for p in parts], dim="time")
    else:
        ds = _squeeze(xr.open_dataset(d / f"{PFX}train_{name}.nc")[variables])
    return ds.load()


def compute_indices(ds: xr.Dataset, hist: xr.Dataset) -> xr.Dataset:
    """Official ClimX indices (src/indices_xclim.SELECTED_INDICES), annualised exactly
    like src/utils/indices_utils.format_indices (TXx/Rx5day: max, TNn: min)."""
    out = {}
    for name, func in I.SELECTED_INDICES.items():
        params = inspect.signature(func).parameters
        kw = {"historical_data_path": hist} if "historical_data_path" in params else {}
        da = func(ds, **kw)
        if name in ("TXx", "Rx5day"):
            da = da.resample(time="YS").max()
        elif name == "TNn":
            da = da.resample(time="YS").min()
        da = da.assign_coords(time=da["time"].dt.year.values).rename(time="year")
        out[name] = da.astype("float64").drop_vars([c for c in da.coords if c not in ("year", "lat", "lon")])
    return xr.Dataset(out)[INDEX_ORDER]


# ----------------------------------------------------------------------------------
# Metric: region-wise nNSE (official rnNSE.py), adapted to an arbitrary grid by
# assigning each coarse cell the majority AR6 region of the full-res cells it covers.
# ----------------------------------------------------------------------------------
def _official_mask():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rnNSE", REPO / "rnNSE.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m._decode_mask()


def lite_region_mask(lat_c: np.ndarray, lon_c: np.ndarray, factor: int = 16):
    mask, lats = _official_mask()
    nla, nlo = len(lat_c), len(lon_c)
    reg = np.full((nla, nlo), -1, dtype=int)
    for i in range(nla):
        for j in range(nlo):
            blk = mask[i * factor:(i + 1) * factor, j * factor:(j + 1) * factor].ravel()
            blk = blk[blk >= 0]
            # land fraction >= 50% -> assign majority land region
            if blk.size >= (factor * factor) / 2:
                vals, cnt = np.unique(blk, return_counts=True)
                reg[i, j] = vals[np.argmax(cnt)]
    return reg


def rnnse(gt: np.ndarray, pred: np.ndarray, region: np.ndarray, lats: np.ndarray, per_index=False):
    """gt/pred: (n_index, T, nlat, nlon)."""
    cos_w = np.cos(np.deg2rad(lats))
    regions = np.unique(region[region >= 0])
    scores = []
    for v in range(gt.shape[0]):
        g, p = gt[v], pred[v]
        var = g.var(axis=0)
        mse = ((g - p) ** 2).mean(axis=0)
        valid = var > 1e-6
        r2 = np.where(valid, 1 - mse / np.maximum(var, 1e-6), np.nan)
        nn = np.where(valid, r2 / (2 - r2), np.nan)
        rs = []
        for rc in regions:
            inr = (region == rc) & valid
            w = cos_w[:, None] * inr
            if w.sum() < 1e-12:
                continue
            rs.append(np.sum(nn[inr] * w[inr]) / w.sum())
        scores.append(np.mean(rs) if rs else np.nan)
    scores = np.array(scores)
    return (scores if per_index else float(np.nanmean(scores)))
