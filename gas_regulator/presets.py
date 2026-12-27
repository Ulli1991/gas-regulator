"""Fitted parameter sets and the targets they were fitted to.

``FIRE2CR_FIT`` is the best fit of the ``fire2`` model with cosmic rays and a black
hole to ``fit_targets()``: stellar mass against halo mass at z = 0, 0.5, 1 and 2,
the main sequence, cold-gas fractions, the mass-metallicity relation, L_gamma / SFR
of Local Group galaxies and one black-hole mass (chi^2 = 16.9 over 31 points with 11
free parameters, starting at z = 10 with the full cooling tables). The README says
what it does and does not reproduce and how robust it is.
"""
from . import fit

FIT_HALOS = (3e10, 1e11, 3e11, 1e12, 2e12)      # z = 0 halo masses [Msun]
FIT_Z_START = 10.0

FIRE2CR_FIT = {
    "model": "fire2",
    "enable_cosmic_rays": True,
    "f_CGM_init": 1.0,
    "fire_vB_scale": 0.524543,
    "fire_eta_M_scale": 2.73328,
    "fire_tdep_scale": 0.709118,
    "y_SN": 0.0220278,
    "Sigma_crit_CR": 0.0307206,
    "fire_tdep_slope": 1.5869,
    "fire_eta_M_slope": -1.4089,
    "fire_eta_M_zslope": 0.921305,
    "fire_vB_zslope": 0.000865585,
    "f_BH": 0.000184286,
    "eps_AGN": 0.00991423,
}

# free parameters of that fit: bounds, the ones fitted linearly, and priors
FIT_FREE = {
    "fire_vB_scale": (0.2, 5), "fire_eta_M_scale": (0.1, 10), "fire_tdep_scale": (0.1, 10),
    "y_SN": (0.004, 0.1), "Sigma_crit_CR": (0.004, 0.5),
    "fire_tdep_slope": (-4, 6), "fire_eta_M_slope": (-4, 6),
    "fire_eta_M_zslope": (-4, 4), "fire_vB_zslope": (-3, 3),
    "f_BH": (1e-6, 1e-1), "eps_AGN": (1e-4, 0.1),
}
FIT_LINEAR = ("fire_tdep_slope", "fire_eta_M_slope", "fire_eta_M_zslope", "fire_vB_zslope")
FIT_PRIORS = {"y_SN": 0.3, "Sigma_crit_CR": 0.48}


def fit_targets(halos=FIT_HALOS):
    """The targets of ``FIRE2CR_FIT``, keyed by a short name. The black-hole mass is
    the late-type relation of Greene+20 (arXiv:1911.09678) at M_star = 3e10 Msun,
    log M_BH = 6.70, with its scatter rounded to 0.7 dex, applied at 1e12 Msun."""
    M = tuple(halos)
    mid = tuple(m for m in M if 0.9e11 <= m <= 1.1e12)
    return {
        "smhm_z0": fit.smhm_target(M),
        "smhm_z0.5": fit.smhm_target([m for m in M if m >= 0.9e11], z=0.5),
        "smhm_z1": fit.smhm_target([m for m in M if m >= 0.9e11], z=1.0),
        "smhm_z2": fit.smhm_target([m for m in M if m >= 0.9e11], z=2.0),
        "main_sequence": fit.main_sequence_target(mid),
        "gas_fraction": fit.gas_fraction_target([m for m in M if m <= 1.1e12]),
        "mzr": fit.mzr_target(mid),
        "gamma": fit.local_group_gamma_target(mid),
        "black_hole": fit.Target("M_BH (Greene+20 late types)", "M_BH", (1e12,), (6.70,),
                                 0.7),
    }
