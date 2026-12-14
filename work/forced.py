"""Forced global-mean warming from forcings (simple two-timescale impulse-response
regression), fitted on training scenarios only."""
from __future__ import annotations

import numpy as np
import xarray as xr

from common import DATA, OUT, PFX, _squeeze

GHG = ["CO2_LBC", "CH4_LBC", "N2O_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]
AER = ["SO2", "BC_AX", "BC_N", "OM_NI", "SO4_PR"]


def _gm(da):
    w = np.cos(np.deg2rad(da["lat"]))
    return da.weighted(w).mean(("lat", "lon"))


_FT_CACHE: dict = {}


def forcing_table(name: str) -> np.ndarray:
    """Annual forcing features (years, nfeat) for hist | ssp126 | ssp245 | ssp370 | ssp585."""
    if name not in _FT_CACHE:
        cache = OUT / f"forcing_{name}.npy"
        if cache.exists():
            _FT_CACHE[name] = np.load(cache)
        else:
            _FT_CACHE[name] = _forcing_table(name)
            np.save(cache, _FT_CACHE[name])
    return _FT_CACHE[name]


def _forcing_table(name: str) -> np.ndarray:
    d = DATA / "lite"
    if name == "hist":
        ds = _squeeze(xr.open_dataset(d / f"{PFX}hist_train_1850_1931.nc"))
    elif name == "ssp245":
        ds = _squeeze(xr.open_dataset(d / f"{PFX}test_forcings_ssp245.nc"))
    else:
        ds = _squeeze(xr.open_dataset(d / f"{PFX}train_{name}.nc"))
    co2 = ds["CO2_LBC"].values.astype(float)
    ch4 = ds["CH4_LBC"].values.astype(float)
    n2o = ds["N2O_LBC"].values.astype(float)
    cfc = ds["CFC11eq_LBC"].values.astype(float) + ds["CF2CL2_LBC"].values.astype(float)
    ny = len(co2)
    aer = []
    for v in ["SO2", "BC_AX", "OM_NI"]:
        m = _gm(ds[v]).values.reshape(ny, 12).mean(1)
        aer.append(m)
    # ERF-style GHG predictor (log CO2, sqrt CH4/N2O, linear CFC)
    f_ghg = np.stack([np.log(co2), np.sqrt(ch4), np.sqrt(n2o), cfc], 1)
    return np.concatenate([f_ghg, np.stack(aer, 1)], 1)


def lagged(F: np.ndarray, taus=(1.0, 4.0, 30.0), F0=None) -> np.ndarray:
    """Exponential-memory filters of each feature (continuation state from F0 history)."""
    out = []
    for tau in taus:
        a = np.exp(-1.0 / tau)
        s = np.zeros(F.shape[1]) if F0 is None else F0[tau]
        rows = []
        for t in range(len(F)):
            s = a * s + (1 - a) * F[t]
            rows.append(s.copy())
        out.append(np.array(rows))
    return np.concatenate(out, 1)


class ForcedGMT:
    """GMT_forced(year) = linear model on lagged forcing features."""

    def __init__(self, taus=(4.0,), ridge=1e-2, cols=(0, 4)):
        # selected by leave-one-scenario-out on training scenarios (gmt_select.py)
        self.taus, self.ridge, self.cols = taus, ridge, list(cols)

    def _features(self, name):
        F_h = forcing_table("hist")[:, self.cols]
        # initialise memories at pre-industrial (first year) values
        init = {tau: F_h[0].copy() for tau in self.taus}
        if name == "hist":
            X = lagged(F_h, self.taus, init)
        else:
            # run hist to obtain end states, then continue
            st = {}
            for tau in self.taus:
                a = np.exp(-1.0 / tau)
                s = init[tau].copy()
                for t in range(len(F_h)):
                    s = a * s + (1 - a) * F_h[t]
                st[tau] = s
            X = lagged(forcing_table(name)[:, self.cols], self.taus, st)
        return X

    def fit(self, names, gmt: dict):
        Xs = [self._features(n) for n in names]
        X = np.concatenate(Xs)
        y = np.concatenate([gmt[n] for n in names])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu) / self.sd
        Z1 = np.c_[np.ones(len(Z)), Z]
        A = Z1.T @ Z1 + self.ridge * len(Z) * np.eye(Z1.shape[1])
        A[0, 0] -= self.ridge * len(Z)
        self.coef = np.linalg.solve(A, Z1.T @ y)
        return self

    def predict(self, name):
        Z = (self._features(name) - self.mu) / self.sd
        return np.c_[np.ones(len(Z)), Z] @ self.coef
