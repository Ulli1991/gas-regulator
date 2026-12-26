"""
Carr et al. 2023, Figure 6 - recover the energy loading eta_E(M_halo) that makes
the model reproduce the Behroozi et al. 2019 z=0 stellar-to-halo mass relation.
Compared against Carr's best-fit eta_E = 0.051 (M/1e12)^-0.65 (their Eq. 22).

All halos are bisected together in log eta_E, one vmapped solve per iteration. By
default uses Carr's setup: mass-dependent eta_M (norm=1, beta=0.5 -> eta_M=10 at
1e10, 1 at 1e12) and eta_Z=0.5.
"""
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gas_regulator import behroozi19 as b19
from gas_regulator import default_params, solve

from ._common import build_params, model_label, solver_kwargs

NAME = "fig6"
DESCRIPTION = "Recover eta_E(M_halo) matching the Behroozi 2019 z=0 SHMR"

ETA_E_LO, ETA_E_HI = 1e-3, 10.0   # eta_E > 1 is already more than the SN energy
N_BISECT = 14                     # interval shrinks to (hi/lo)^(2^-14): < 0.1 per cent


def recover_eta_E(masses, args):
    """Bisect log eta_E per halo so that log M_star(z=0) matches Behroozi+19.

    Returns (eta_E, status) with status one of 'ok', 'below' (the model
    under-produces stars even at ETA_E_LO), 'above' (over-produces even at
    ETA_E_HI) or 'failed' (an integration did not reach z=0)
    eta_E is NaN
    unless status is 'ok'.
    """
    masses = np.asarray(masses, dtype=float)
    target = b19.log10_Mstar(np.log10(masses), 0.0)
    params = build_params(model=args.model, eta_M=args.eta_M, eta_M_beta=args.eta_M_beta,
                          eta_Z=args.eta_Z, args=args)
    kw = solver_kwargs(args)

    def excess(log_eta_E):
        """log M_star(model) - log M_star(Behroozi) per halo, and the success flags."""
        mstar, ok = [], []
        for Mh, le in zip(masses, log_eta_E, strict=True):
            out = solve(Mh, args.z_start, 0.0, {**params, "eta_E_A": 10.0 ** le},
                        n_save=2, **kw)
            mstar.append(float(out["M_star"][-1]))
            ok.append(bool(out["success"]))
        return np.log10(np.maximum(mstar, 1e-300)) - target, np.asarray(ok)

    lo = np.full(len(masses), np.log10(ETA_E_LO))
    hi = np.full(len(masses), np.log10(ETA_E_HI))
    f_lo, ok_lo = excess(lo)
    f_hi, ok_hi = excess(hi)
    status = np.full(len(masses), "ok", dtype=object)
    status[f_lo < 0] = "below"
    status[f_hi > 0] = "above"
    status[~(ok_lo & ok_hi)] = "failed"
    for _ in range(N_BISECT):
        mid = 0.5 * (lo + hi)
        f_mid, ok = excess(mid)
        status[(status == "ok") & ~ok] = "failed"
        over = f_mid > 0          # too many stars: more energy loading is needed
        lo = np.where(over, mid, lo)
        hi = np.where(over, hi, mid)
    eta_E = np.where(status == "ok", 10.0 ** (0.5 * (lo + hi)), np.nan)
    return eta_E, status


def generate(args):
    masses = np.logspace(args.halo_lo, args.halo_hi, args.halo_n)
    eta_E, status = recover_eta_E(masses, args)
    for Mh, e, st in zip(masses, eta_E, status, strict=False):
        print(f"[fig6] M_halo={Mh:.2e}  eta_E*={e:.4f}  ({st})")

    A, lam = default_params["eta_E_A"], default_params["eta_E_lambda"]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.loglog(masses, eta_E, "o-", color="navy",
              label=rf"recovered $\eta_E^\ast$ [{model_label(args.model)}]")
    ax.loglog(masses, A * (masses / 1e12) ** (-lam), "--", color="crimson",
              label=rf"Carr+23 fit: ${A}\,(M/10^{{12}})^{{-{lam}}}$")
    ax.set_xlabel(r"$M_{\rm halo}(z=0)\ [M_\odot]$")
    ax.set_ylabel(r"$\eta_E^\ast$")
    ax.set_title(f"Carr+23 Fig. 6 - recovered energy loading "
                 f"(eta_M_norm={args.eta_M}, beta={args.eta_M_beta}, eta_Z={args.eta_Z})")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out = os.path.join(args.out, f"fig6_etaE_{args.model}.png")
    fig.savefig(out, dpi=150)
    print(f"[fig6] saved {out}")
    return out
