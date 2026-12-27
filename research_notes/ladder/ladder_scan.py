"""z = 0 stellar mass against a multiplier on the energy loading (at fixed mass loading)
and on the mass loading (at fixed energy loading), for every rung."""
import pickle
import sys

import numpy as np

from gas_regulator import run_halo_grid
from gas_regulator.parameters import split_params

Z_START = float(sys.argv[1]); OUT = sys.argv[2]
M = [1e10, 3e10, 1e11, 3e11, 1e12, 3e12]
CR = {"model": "turbcr"}
RUNGS = [
    ("baseline (Carr+23)", {"model": "baseline"}),
    ("+ ISM metals", {"model": "hybrid"}),
    ("+ turbulence", {"model": "turb"}),
    ("+ cosmic rays", CR),
    ("+ fountain 0.5", {**CR, "f_fountain": 0.5}),
    ("+ wind escape", {**CR, "f_fountain": 0.5, "wind_escape": 1.0}),
    ("+ black hole", {**CR, "f_fountain": 0.5, "wind_escape": 1.0, "f_BH": 1e-3}),
    ("fire2 (Pandya+23)", {"model": "fire2"}),
    ("fire2 + cosmic rays", {"model": "fire2cr"}),
    ("fire2 + CR + fountain 0.5", {"model": "fire2cr", "f_fountain": 0.5}),
    ("fire2 + CR + fountain + BH", {"model": "fire2cr", "f_fountain": 0.5, "f_BH": 1e-3}),
]
MULT = 10 ** np.linspace(-1.5, 1.5, 13)
res = {"M": np.array(M), "mult": MULT}
for name, p in RUNGS:
    fire = p["model"].startswith("fire2")
    th = split_params(p)[0]
    out = {}
    for which in ("E", "M"):
        rows = []
        for m in MULT:
            if fire:   # eta_E = eta_M v_B^2 / 2 e_SN
                q = ({"fire_vB_scale": float(th["fire_vB_scale"]) * m ** 0.5} if which == "E" else
                     {"fire_eta_M_scale": float(th["fire_eta_M_scale"]) * m, "fire_vB_scale": float(th["fire_vB_scale"]) * m ** -0.5})
            else:
                q = {"eta_E_A": float(th["eta_E_A"]) * m} if which == "E" else {"eta_M_norm": float(th["eta_M_norm"]) * m}
            try:
                r = run_halo_grid(M, Z_START, params={**p, **q})
                rows.append(np.where(r["success"], np.log10(r["M_star"][:, -1]), np.nan))
            except Exception:
                rows.append(np.full(len(M), np.nan))
        out[which] = np.array(rows)          # (multiplier, halo)
    res[name] = out
    pickle.dump(res, open(OUT, "wb"))
    print(name, flush=True)
    for which in ("E", "M"):
        for j, mh in enumerate(M):
            print("  eta_%s x  M_h %.0e: " % (which, mh) + " ".join("%5.2f" % v for v in out[which][:, j]), flush=True)
print("done")
