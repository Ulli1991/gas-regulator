"""Grid of two-phase CC85_turbulence winds, evaluated at the inner edge of the CGM.

For each (SFR, eta_M, eta_E, eta_turb, v_circ) the wind is launched from r_star and
followed to r_hand = 0.1 r_vir(v_circ, z = 0). Recorded: whether it gets there, and
the hot/cold mass and energy fluxes and the split of the hot energy flux there.
The fountain share in gas_regulator.physics.fountain_terms is a logistic fit to
``reached`` against v_B / v_circ, v_B = 709 km/s sqrt(eta_E / eta_M), over the rows
with ok and status != -1.

Needs the cc85-turbulence package. Usage: python wind_grid.py grid.jsonl <processes>
(resumes from the rows already in the file).
"""
import itertools
import json
import os
import signal
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from cc85_turbulence import solve_wind_multiphase
from cc85_turbulence.constants import Msun, km_s, kpc, pc, yr

H0 = 70 * km_s / (1e3 * kpc)
LIMIT = 90          # seconds of wall time allowed per wind


class TooSlowError(Exception):
    pass


def _alarm(signum, frame):
    raise TooSlowError(f"no solution within {LIMIT} s")
R_STAR = 300 * pc
GRID = dict(
    SFR=[0.01, 0.1, 1.0, 10.0, 100.0],          # Msun / yr
    eta_M=[0.1, 0.3, 1.0, 3.0],
    eta_E=[0.03, 0.1, 0.3, 1.0],
    eta_turb=[0.0, 0.1, 0.3, 0.5],
    v_circ=[30.0, 60.0, 120.0, 200.0],          # km / s
)


def one(args):
    SFR_, eta_M, eta_E, eta_turb, vc = args
    SFR = SFR_ * Msun / yr
    Edot = eta_E * 1e51 / (100 * Msun) * SFR
    Mdot = eta_M * SFR
    r_hand = 0.1 * vc * km_s / (10 * H0)
    R = R_STAR

    def diss(r, rho, sigma):
        return 0.0 if r < R else 0.3 * rho * sigma ** 3 / max(R, r)

    row = dict(SFR=SFR_, eta_M=eta_M, eta_E=eta_E, eta_turb=eta_turb, v_circ=vc,
               r_hand_kpc=r_hand / kpc)
    t = time.time()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(LIMIT)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = solve_wind_multiphase(
                R=R, Mdot=Mdot, Eth_dot=(1 - eta_turb) * Edot, Eturb_dot=eta_turb * Edot,
                cooling="wiersma", T_floor=1e4, metallicity=1.0, L_ISM=2 * R,
                ell_c_ism=30 * pc, mdot_cold_seed=0.05 * Mdot, f_grow=0.02, f_destroy=3.0,
                Lambda_fn=diss, v_circ=vc * km_s, r_outer=r_hand)
        r_end = min(float(np.asarray(sol["r"])[-1]), float(np.asarray(sol["r_end"]).ravel()[-1]))
        a = sol.at(min(r_hand, r_end * (1 - 1e-9)))
        g, gt = float(sol["gamma"]), float(sol["gamma_turb"])
        i = int(np.argmin(np.abs(np.asarray(sol["r"]) - min(r_hand, r_end))))
        rho, v, P, Pt = (float(np.asarray(sol[k])[i]) for k in ("rho", "v", "P", "Pturb"))
        kin, th, tu = 0.5 * v * v, g / (g - 1) * P / rho, gt / (gt - 1) * Pt / rho
        row.update(
            ok=True, status=int(sol["coupled_solve_status"]), reached=bool(r_end >= 0.999 * r_hand),
            r_end_kpc=r_end / kpc,
            r_stall_kpc=float(np.asarray(sol["r_stall"]).ravel()[0]) / kpc,
            r_packing_kpc=float(np.asarray(sol["r_packing"]).ravel()[0]) / kpc,
            T=float(np.asarray(sol["T"])[i]), v_h=float(a["v_h"]) / km_s,
            v_c=float(a["v_c"]) / km_s, f_c_vol=float(a["f_c_vol"]),
            mdot_hot=float(a["mdot_hot"]) / Mdot, mdot_cold=float(a["mdot_cold"]) / Mdot,
            edot_hot=float(a["edot_hot"]) / Edot, edot_cold=float(a["edot_cold"]) / Edot,
            f_kin=kin / (kin + th + tu), f_th=th / (kin + th + tu), f_turb=tu / (kin + th + tu))
    except Exception as e:
        row.update(ok=False, error=f"{type(e).__name__}: {str(e)[:120]}")
    finally:
        signal.alarm(0)
    row["seconds"] = round(time.time() - t, 2)
    return row


if __name__ == "__main__":
    out, nproc = sys.argv[1], int(sys.argv[2])
    pts = list(itertools.product(*GRID.values()))
    if len(sys.argv) > 3:
        pts = pts[:: int(sys.argv[3])]
    done = set()
    if os.path.exists(out):
        with open(out) as old:
            done = {tuple(json.loads(line)[k] for k in GRID) for line in old}
    pts = [p for p in pts if tuple(float(x) for x in p) not in done]
    print(len(done), "done,", len(pts), "to do", flush=True)
    with Pool(nproc) as pool, open(out, "a") as fh:
        for n, row in enumerate(pool.imap_unordered(one, pts), 1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if n % 100 == 0:
                print(n, "/", len(pts), flush=True)
