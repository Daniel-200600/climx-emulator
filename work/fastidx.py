"""Fast NumPy/Numba re-implementation of the 15 official ClimX indices for ONE year of
daily data (365 noleap days). Used only for fast experimentation; it is validated
against the official xclim code (src/indices_xclim.py) on the lite grid.

Inputs are float arrays of shape (365, ncell) in native units (K, kg m-2 s-1).
Percentile thresholds (from official percentile_doy on hist 1961-1990) are given as
(365, ncell) arrays: tx90, tn10 in K, pr95 in kg m-2 s-1.
"""
from __future__ import annotations

import numba as nb
import numpy as np

KG2MM = 86400.0
# month boundaries for a noleap year
MONTH_LEN = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MID_JULY1 = int(MONTH_LEN[:6].sum())  # index of July 1 (0-based) = 181


@nb.njit(cache=True)
def _runs_stats(mask, minlen):
    """mask (T, n) bool -> (days in runs >= minlen, longest run) per cell."""
    T, n = mask.shape
    wrc = np.zeros(n)
    lng = np.zeros(n)
    for j in range(n):
        run = 0
        for t in range(T + 1):
            if t < T and mask[t, j]:
                run += 1
            else:
                if run >= minlen:
                    wrc[j] += run
                if run > lng[j]:
                    lng[j] = run
                run = 0
    return wrc, lng


@nb.njit(cache=True)
def _gsl(tas, thresh, window, mid):
    """xclim growing_season_length: start = first index of first run of >= window days
    with tas >= thresh, start must be before mid (run must begin before mid date);
    end = first index of first run of >= window days with tas < thresh that starts at
    or after mid (and after start); if no end -> T. length = end - start; no start -> 0."""
    T, n = tas.shape
    out = np.zeros(n)
    for j in range(n):
        start = -1
        run = 0
        for t in range(T):
            if tas[t, j] >= thresh:
                run += 1
                if run >= window:
                    s = t - window + 1
                    if s < mid:
                        start = s
                    break
            else:
                run = 0
        if start < 0:
            out[j] = 0.0
            continue
        end = T
        run = 0
        t0 = max(start, mid)
        for t in range(start, T):
            if tas[t, j] < thresh:
                run += 1
                if run >= window and (t - window + 1) >= mid:
                    end = t - window + 1
                    break
            else:
                run = 0
        out[j] = end - start
    return out


def year_indices(tasmax, tasmin, tas, pr, tx90, tn10, pr95, pr_prev4=None):
    """Return dict name -> (ncell,) for one year. pr_prev4: (4, ncell) last 4 days of the
    previous year (for Rx5day windows crossing Jan 1; None -> windows start on Jan 5)."""
    out = {}
    out["TXx"] = tasmax.max(0)
    out["TNn"] = tasmin.min(0)
    out["SU"] = (tasmax > 298.15).sum(0).astype(float)
    out["TR"] = (tasmin > 293.15).sum(0).astype(float)
    out["FD"] = (tasmin < 273.15).sum(0).astype(float)
    out["ID"] = (tasmax < 273.15).sum(0).astype(float)
    out["WSDI"] = _runs_stats(tasmax > tx90, 6)[0]
    out["CSDI"] = _runs_stats(tasmin < tn10, 6)[0]
    out["GSL"] = _gsl(np.ascontiguousarray(tas), 278.15, 6, MID_JULY1)
    prm = pr * KG2MM
    if pr_prev4 is None:
        c = np.cumsum(np.vstack([np.zeros((1, prm.shape[1])), prm]), 0)
        r5 = c[5:] - c[:-5]
    else:
        ext = np.vstack([pr_prev4 * KG2MM, prm])
        c = np.cumsum(np.vstack([np.zeros((1, ext.shape[1])), ext]), 0)
        r5 = c[5:] - c[:-5]
    out["Rx5day"] = r5.max(0)
    dry = prm < 1.0
    out["CDD"] = _runs_stats(dry, 1)[1]
    out["CWD"] = _runs_stats(~dry, 1)[1]
    out["R95p"] = np.where(prm > pr95 * KG2MM, prm, 0.0).sum(0)
    out["R10mm"] = (prm >= 10.0).sum(0).astype(float)
    wet = prm >= 1.0
    nw = wet.sum(0)
    out["SDII"] = np.where(nw == 0, 0.0, np.where(wet, prm, 0.0).sum(0) / np.maximum(nw, 1))
    return out
