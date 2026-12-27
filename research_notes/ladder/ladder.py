"""Response of the z = 0 galaxy to the energy and mass loading, model by model.

Carr-family rungs use Carr+23's own loadings (their Eqs. 21, 22: the defaults).
S_E = d ln X / d ln eta_E at fixed eta_M, S_M = d ln X / d ln eta_M at fixed eta_E.
In fire2 the energy loading is eta_M v_B^2 / 2, so with a = d/dln(eta_M scale) and
b = d/dln(v_B scale): S_E = b / 2 and S_M = a - b / 2.
"""
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from gas_regulator import solve
from gas_regulator.parameters import split_params

Z_START = float(sys.argv[1]); OUT = sys.argv[2]
M = jnp.array([1e10, 3e10, 1e11, 3e11, 1e12, 3e12])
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
KEYS = ("M_star", "M_ISM", "M_CGM", "Z_ISM", "SFR")
res = {}
for name, p in RUNGS:
    fire = p["model"].startswith("fire2")
    names = ("fire_eta_M_scale", "fire_vB_scale") if fire else ("eta_M_norm", "eta_E_A")
    base = solve(M, Z_START, params=p, n_save=2)

    def f(logx, p=p, names=names):
        q = dict(p)
        for n, lx in zip(names, logx):
            q[n] = START[n] * jnp.exp(lx)
        r = solve(M, Z_START, params=q, n_save=2, forward_mode=True)
        return jnp.stack([jnp.log(jnp.maximum(r[k][:, -1], 1e-300)) for k in KEYS], axis=1)
    START = {n: float(split_params(p)[0][n]) for n in names}
    t = time.time()
    val = np.exp(np.array(f(jnp.zeros(2))))
    try:
        J = np.array(jax.jacfwd(f)(jnp.zeros(2)))      # (halo, key, param)
        how = "exact"
    except Exception as e:
        h = 0.02
        J = np.stack([(np.array(f(jnp.zeros(2).at[i].set(h))) - np.array(f(jnp.zeros(2).at[i].set(-h)))) / (2 * h) for i in range(2)], axis=-1)
        how = "finite differences (%s)" % type(e).__name__
    a, b = J[..., 0], J[..., 1]
    S_M, S_E = (a - b / 2, b / 2) if fire else (a, b)
    res[name] = dict(M=np.array(M), value=val, S_E=S_E, S_M=S_M, keys=KEYS, how=how, success=np.array(base["success"]))
    print("%-28s %s  %.0fs  ok %s" % (name, how, time.time() - t, np.array(base["success"]).astype(int)), flush=True)
    print("   log M*     " + " ".join("%6.2f" % np.log10(v) for v in val[:, 0]), flush=True)
    print("   S_E(M*)    " + " ".join("%6.2f" % v for v in S_E[:, 0]), flush=True)
    print("   S_M(M*)    " + " ".join("%6.2f" % v for v in S_M[:, 0]), flush=True)
    pickle.dump(res, open(OUT, "wb"))
print("done")
