# ClimX main track: warming-level analog emulator

*[Version française](README.fr.md)*

Solution code for the Kaggle competition
[ClimX main track](https://www.kaggle.com/competitions/climx-main-track): emulate NorESM2-MM
daily climate under SSP2-4.5 (2015-2100, native 192 x 288 grid) and predict 15 ETCCDI
extreme indices, scored with region-wise nNSE over AR6 land regions.

## Method

Daily fields are produced first, indices second, as the rules require.

1. **Forced global warming.** Annual global-mean warming is predicted from forcings
   (log CO2 and area-weighted global SO2 emissions, 4-year exponential memory, ridge 1e-2),
   fitted on the historical run and the training SSPs. The features, memory and ridge were
   chosen by leave-one-scenario-out RMSE (`work/gmt_select.py`).
2. **Analog years.** Realization *k* of target year *Y* uses the real daily fields
   (tasmax, tasmin, tas, pr) of the *k*-th training year (historical 1932-2014 plus training
   SSPs) whose forced warming is closest to that of *Y*.
3. **Pattern-scaled delta.** Each analog day is moved to the target warming with per-cell,
   per-month slopes of monthly means against forced warming, fitted on the native grid:
   `T' = T + b(cell, month) * dw` and `pr' = pr * exp(g(cell, month) * dw)`.
4. **Indices and ensemble mean.** The 15 indices are computed for every realization, then
   averaged with an unweighted mean across realizations: the only post-processing the rules
   allow. Rx5day windows that cross 1 January use the adjusted December tail of the analog
   that the same realization used for the previous year.

Percentile thresholds (tx90, tn10, pr95) come from the official
`xclim.core.calendar.percentile_doy(window=5)` on historical 1961-1990, as in the organisers'
`src/indices_xclim.py`.

### Exact re-implementation of the indices

At full resolution the official xclim code is too slow for thousands of realization-years.
`kernel/climx_analog.py` therefore contains a numba re-implementation of the 15 indices.
It was checked against the official code on all lite training data (`work/check_fastidx.py`)
and on SSP3-7.0 truth: identical to the official values, apart from float rounding below
1e-5 (Rx5day, R95p, SDII).

Only AR6 land cells, the cells the metric scores, are emulated. Ocean rows are written as 0.

## Hyperparameters

All settings are chosen on training data only, never on the leaderboard:

* forced-warming model: leave-one-scenario-out over the training SSPs;
* number of realizations K: native-grid validation with SSP3-7.0 held out (the global
  warming fit, the patterns and the analog pool all exclude it), scored with the official
  `rnNSE.py`.

## Validation

Native grid, SSP3-7.0 held out, official `rnNSE.py`:

| K (realizations) | 80 | 120 | 200 |
|---|---|---|---|
| rnNSE | 0.1725 | **0.1725** | 0.1694 |

Later variants, same validation:

| Variant | K=80 | K=120 | K=160 |
|---|---|---|---|
| + variance scaling (`CLIMX_VARSCALE=1`) | 0.1733 | 0.1739 | 0.1739 |
| + variance scaling + SO2-aware analogs (`CLIMX_LAM=0.5`) | 0.1732 | **0.1747** | 0.1740 |

Submitted: variance scaling + SO2-aware analogs, K = 120 (public leaderboard 0.0983).
The per-index values below are for the base version, K = 120. Per index (K = 120): TXx 0.307, TNn 0.198, SU 0.311,
TR 0.387, FD 0.181, ID 0.184, WSDI 0.458, CSDI -0.007, GSL 0.596, Rx5day -0.008,
CDD -0.006, CWD -0.008, R95p 0.003, R10mm -0.004, SDII -0.005. Precipitation indices are
dominated by internal variability and stay near zero.

The test series, like every training file, ends on 30 December 2100: each target year is
emulated with its own number of days, and incomplete years are not used as analogs.

## Layout

| Path | Content |
|---|---|
| `kernel/climx_analog.py` | full pipeline, run as a Kaggle script (`MODE=val` or `final`) |
| `kaggle/*/kernel-metadata.json` | Kaggle kernel definitions used for the runs |
| `make_push.sh` | fills the mode and ensemble sizes into the script, then pushes a kernel |
| `work/` | lite-grid experiments: official indices, GMT model selection, analog validation, index check |

## Running

On Kaggle, with internet enabled and the competition attached:

```bash
./make_push.sh val 40,80,120     # validation, SSP3-7.0 held out
./make_push.sh final 40,80,120   # SSP2-4.5 submission files submission_K{K}.parquet
```

The script clones the official repository (https://github.com/IPL-UV/ClimX) for the metric,
the AR6 mask and the submission writer, and downloads the native files from the organisers'
Hugging Face dataset (`isp-uv-es/ClimX`). About 140 GB of free disk is needed; the run
takes several hours on a 4-core Kaggle CPU session.

Locally on the lite grid (quick test):

```bash
CLIMX_MODE=val CLIMX_GRID=lite CLIMX_KS=40,80 CLIMX_WORK=out CLIMX_LITE=data/lite \
CLIMX_REPO=path/to/ClimX python kernel/climx_analog.py
```

No data outside the competition data is used.

## License

MIT, see `LICENSE`.
