"""Select the forced-GMT model by leave-one-scenario-out on training scenarios."""
import itertools

import numpy as np

import forced
from forced import ForcedGMT

SCEN = ["hist", "ssp126", "ssp370", "ssp585"]
z = np.load(forced.OUT / "daily_lite.npz")
lat = np.linspace(-82.93, 82.93, 12)
w = np.repeat(np.cos(np.deg2rad(lat)), 18)
w = w / w.sum()
gmt = {s: z[f"{s}_tas"].mean(1) @ w for s in SCEN}
base = gmt["hist"][:51].mean()
gmt = {s: g - base for s, g in gmt.items()}


def smooth(y, k=4):
    x = np.arange(len(y))
    return np.polyval(np.polyfit(x, y, k), x)


orig = forced.forcing_table


def make_ft(cols):
    def ft(name):
        return orig(name)[:, cols]
    return ft


results = []
colsets = {"all": [0, 1, 2, 3, 4, 5, 6], "co2+so2": [0, 4], "ghg+so2": [0, 1, 2, 3, 4], "co2+aer": [0, 4, 5, 6]}
for (cname, cols), taus, ridge in itertools.product(colsets.items(), [(1.0, 4.0, 30.0), (2.0, 20.0), (1.0, 8.0, 50.0, 200.0), (4.0,)], [1e-4, 1e-2, 1e-1]):
    forced.forcing_table = make_ft(cols)
    errs = []
    for tgt in ["ssp126", "ssp370", "ssp585"]:
        pool = [s for s in SCEN if s != tgt]
        fm = ForcedGMT(taus=taus, ridge=ridge).fit(pool, gmt)
        p = fm.predict(tgt)
        errs.append(np.sqrt(np.mean((p - smooth(gmt[tgt])) ** 2)))
    results.append((np.mean(errs[:2]), cname, taus, ridge, np.round(errs, 3)))
forced.forcing_table = orig
for r in sorted(results, key=lambda r: r[0])[:12]:
    print(r)
