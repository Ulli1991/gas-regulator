"""
Shared helpers for the Carr et al. 2023 figure orchestrators.

The three supported model variants (selected by ``--model``):
  - ``baseline`` : the Carr+23 equations as published (thermal CGM, their Eq. 20 metals)
  - ``hybrid``   : baseline masses and energy with an ISM metal reservoir
  - ``turb``   : hybrid with thermal + turbulent CGM energy (inspired by Pandya+23)
  - ``turb-ts`` : turb with the NFW free-fall time and dissipation in t_cool
  - ``turbcr``   : turb + cosmic-ray energy reservoir
"""
import numpy as np

MODELS = ("baseline", "hybrid", "turb", "turb-ts", "turbcr")


def build_params(model="baseline", eta_M=0.1, eta_E=0.1, eta_Z=0.5,
                 eta_M_beta=0.0, eta_E_lambda=0.0, args=None, **extra):
    """Build a parameter dict for the chosen model variant.

    eta_M / eta_E are the normalisations at M_halo = 1e12 Msun; eta_M_beta and
    eta_E_lambda give their (negative) power-law slope with halo mass.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    p = {"model": "baseline" if model == "baseline" else "hybrid"}
    p["eta_M_norm"], p["eta_M_beta"] = eta_M, eta_M_beta
    p["eta_E_A"], p["eta_E_lambda"] = eta_E, eta_E_lambda
    p["eta_Z"] = eta_Z
    p["enable_turbulence"] = model in ("turb", "turb-ts", "turbcr")
    p["enable_cosmic_rays"] = (model == "turbcr")
    p["use_nfw_timescales"] = (model == "turb-ts")
    if args is not None:
        p["cooling"], p["cooling_table"] = args.cooling, args.cooling_table
    p.update(extra)
    return p


def solver_kwargs(args):
    """Integration settings shared by all figures."""
    return dict(rtol=args.rtol, atol=args.atol, max_step=args.max_step)


def report_failures(tag, masses, res):
    """Print the halos whose integration failed (they are NaN in ``res``)."""
    for Mh in np.asarray(masses)[~res["success"]]:
        print(f"  ! {tag}: M_halo={Mh:.2e} did not reach z=0 (plotted as a gap)")


def model_label(model):
    return {"baseline": "baseline (Carr+23 equations)",
            "hybrid": "hybrid (ISM metals)",
            "turb": "turbulence",
            "turb-ts": "turbulence, NFW timescales",
            "turbcr": "turbulence + cosmic rays"}[model]


def halo_grid(lo=10.0, hi=12.0, n=8):
    """Log-spaced z=0 halo-mass grid [Msun]."""
    return np.logspace(lo, hi, n)


# Per-figure fiducials, as in Carr+23: Fig. 2 runs a 1e12 Msun halo from z ~ 6 with
# eta_M = eta_E = 0.1, eta_Z = 0.2; Figs. 3 and 5 vary one loading around eta_M = 1,
# eta_E = 0.1, eta_Z = 0.5; Fig. 6 uses eta_M = (M_halo / 1e12 Msun)^-0.5 (Eq. 21).
# The paper states the start redshift only for Fig. 2. Fig. 6 starts at z = 3, where
# the recovered eta_E comes closest to the paper's fit (Eq. 22); it rises for
# earlier starts, so treat its normalisation as dependent on that choice.
FIGURE_DEFAULTS = {
    "fig2": dict(eta_M=0.1, eta_E=0.1, eta_Z=0.2, eta_M_beta=0.0, z_start=6.0),
    "fig3": dict(eta_M=1.0, eta_E=0.1, eta_Z=0.5, eta_M_beta=0.0, z_start=6.0),
    "fig5": dict(eta_M=1.0, eta_E=0.1, eta_Z=0.5, eta_M_beta=0.0, z_start=6.0),
    "fig6": dict(eta_M=1.0, eta_E=0.1, eta_Z=0.5, eta_M_beta=0.5, z_start=3.0),
}
# loading values varied in Figs. 3 and 5 of the paper
LOADING_GRID = (
    ("eta_M", r"$\eta_M$", [0.1, 0.5, 1.0, 5.0, 10.0, 20.0]),
    ("eta_E", r"$\eta_E$", [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]),
    ("eta_Z", r"$\eta_Z$", [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]),
)


def resolve_loadings(args, figure):
    """Fill any factor left as None (loadings, z_start) with the figure's default."""
    for key, val in FIGURE_DEFAULTS[figure].items():
        if getattr(args, key) is None:
            setattr(args, key, val)
