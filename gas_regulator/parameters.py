"""Default model parameters.

Every entry of ``default_params`` is read by the model. The numeric entries are
passed to the solver as traced JAX values, so the solution can be differentiated
with respect to any of them; the entries in ``STATIC_KEYS`` select a model
variant and must be plain Python values.

The defaults are those of Carr+23. The other models start from ``HYBRID_DEFAULTS``
(``fire2`` from ``FIRE2_DEFAULTS``) for the keys listed there, unless the caller sets
them.
"""
import jax.numpy as jnp

from .constants import KPC, M_SUN, Z_SUN

default_params = {
    # CGM structure: rho(r) = rho_0 (r / r_0)^-alpha between r_0 and r_vir
    "alpha": 1.4,
    "r0_fraction": 0.1,           # r_0 / r_vir
    "r_cool_fraction": 0.3,       # radius / r_vir at which Lambda(T, n_H) is evaluated
    "Delta_vir": 200.0,           # virial overdensity w.r.t. critical
    "f_b": 0.16,                  # cosmic baryon fraction

    # Star formation: t_dep = norm * (M_star / Msun)^M_exp * (1 + z)^z_exp
    "f_rec": 0.4,                 # recycled fraction
    "t_dep_norm": 10 ** 4.92 * 1e9,   # yr
    "t_dep_M_exp": -0.37,
    "t_dep_z_exp": -1.5,
    "t_dep_Mstar_floor": 5e7,     # Msun; M_star is floored here inside t_dep

    # Halo accretion: dM/dt = norm * M * (M / 1e12 Msun)^M_exp * ((1 + z) / 3)^z_exp
    "halo_accr_norm": 0.47,       # Gyr^-1
    "halo_accr_M_exp": 0.15,
    "halo_accr_z_exp": 2.25,

    # Wind loadings: eta_M = norm * (M_halo(z=0) / 1e12 Msun)^-beta,
    #                eta_E = A * (M_halo(z=0) / 1e12 Msun)^-lambda * (1 + z)^gamma
    "eta_M_norm": 1.0,
    "eta_M_beta": 0.5,
    "eta_E_A": 0.051,
    "eta_E_lambda": 0.65,
    "eta_E_gamma": 0.0,
    "eta_Z": 0.5,                 # fraction of new metals launched into the CGM
    "y_SN": 0.02,                 # metal yield per stellar mass formed (Carr+23 Eq. 20)
    "E_SN_per_mass": 1e51 / (100 * M_SUN),    # erg / g of stars formed

    # Initial CGM mass as a fraction of f_b * M_halo(z_start). Carr+23 gives no
    # initial conditions but describes reservoirs that grow steeply from little gas,
    # so the default 0 starts from small seeds; 1 starts with the full baryon share.
    "f_CGM_init": 0.0,

    # Fountain: the share of the wind mass that returns to the ISM without joining
    # the CGM is f_fountain + f_fountain_wind (1 - f_fountain) / (1 + (x / x_half)^slope),
    # x = v_B / V_vir; the second term is a fit to CC85_turbulence winds (half of
    # them reach 0.1 r_vir at x = 4.7). Off by default.
    "f_fountain": 0.0,
    "f_fountain_wind": 0.0,       # weight of the wind-model term, 0 to 1
    "fountain_x_half": 4.68,
    "fountain_slope": 2.46,
    "tau_fountain": 0.3,          # return time / (r_vir / V_vir)
    "fountain_energy_share": 1.0,  # share of that gas's wind energy lost with it

    # Preventive feedback and the IGM
    "alpha_prevent": 2.0,
    "Z_IGM": 0.01 * Z_SUN,

    # Model: "baseline" (Carr+23 as published), "hybrid" (adds an ISM metal reservoir)
    # or "fire2" (Pandya+23 as published)
    "model": "baseline",

    # fire2: multipliers on the FIRE-2 fits of t_dep, eta_M and v_B; extra power-law
    # slopes in V_vir on t_dep and eta_M, as (V_vir / fire_slope_pivot [km/s])^slope
    # (0 keeps the FIRE-2 slopes); extra powers of (1 + z) on eta_M and v_B (0 keeps
    # the FIRE-2 redshift dependence; the scales then apply at z = 0); and the time
    # [Gyr] and rate [1/Gyr] at which the eddy scale drops from R_vir to R_max
    "fire_tdep_scale": 1.0,
    "fire_eta_M_scale": 1.0,
    "fire_vB_scale": 1.0,
    "fire_tdep_slope": 0.0,
    "fire_eta_M_slope": 0.0,
    "fire_slope_pivot": 125.0,
    "fire_eta_M_zslope": 0.0,
    "fire_vB_zslope": 0.0,
    "fire_Rturb_pivot": 7.0,
    "fire_Rturb_slope": 2.0,

    # Turbulence; switching it on selects the hybrid-based "turb" model
    "enable_turbulence": False,
    "f_thermal_accretion": 0.5,   # thermal share of the accretion energy
    "f_thermal_wind": 0.5,        # thermal share of the wind energy eta_E
    "R_turb_fraction": 0.5,       # driving scale / r_vir
    "c_NFW": 10.0,
    "use_nfw_timescales": False,   # NFW free-fall time and dissipation in t_cool

    # Cosmic rays; switching them on selects the hybrid-based "turbcr" model
    "enable_cosmic_rays": False,
    "eta_CR": 0.1,                # share of the SN energy injected as CRs
    # diffusivity kappa_CR (r / kappa_CR_radius)^kappa_CR_slope [cm^2 / s]; the
    # default is the constant halo value required by gamma rays
    "kappa_CR": 3e29,
    "kappa_CR_radius": 10.0 * KPC,
    "kappa_CR_slope": 0.0,
    # losses inside the galaxy: a share Sigma_gas / (Sigma_gas + Sigma_crit_CR) of the
    # injected CRs never reaches the CGM. Sigma_crit = 2 m_p kappa_ISM / (Lambda H)
    # for kappa_ISM = 3e28 cm^2/s and a CR scale height H = 1 kpc: 0.045 g/cm^2,
    # 215 Msun/pc^2. Sigma_gas is taken inside r_disc_fraction * r_vir.
    "Sigma_crit_CR": 0.045,

    # Gas disc: halo spin parameter; the disc scale length is lambda r_vir / sqrt(2)
    # when the ISM carries the halo's specific angular momentum
    "lambda_spin": 0.035,

    # Wind escape (off by default): the largest share of the wind that leaves the
    # halo, reached when its termination shock lies far outside r_vir, and the
    # steepness of the transition in r_ts / r_vir
    "wind_escape": 0.0,
    "wind_escape_slope": 4.0,

    # Black hole (off by default): share of the cooling flow accreted, the halo mass
    # and steepness of the switch, the radiative efficiency, the power coupled to
    # the CGM in units of Mdot c^2, and the share of that power in cosmic rays
    "f_BH": 0.0,
    "M_halo_BH": 1e12 * M_SUN,
    "BH_switch_slope": 2.0,
    "eps_r": 0.1,
    "eps_AGN": 5e-3,
    "f_CR_AGN": 0.1,
    "beta_plasma": 100.0,         # thermal over magnetic pressure; sets v_A
    "f_CR_stream": 1.0,           # streaming speed / v_A

    # Cooling: "wiersma" (Wiersma+09 tables) or "simple" (broken power law below)
    "cooling": "wiersma",
    "cooling_table": None,        # table file or directory; None -> see cooling.py
    "Lambda_norm": 1e-22,         # erg cm^3 / s at T_norm (per n_H^2)
    "T_norm": 1e6,                # K
    "alpha_cool_low": -0.7,       # slope below T_transition
    "alpha_cool_high": 0.5,       # slope above T_transition
    "T_transition": 10 ** 5.5,    # K
}

# Defaults of every model other than "baseline": the yield this code used before the
# baseline was made to follow the paper exactly.
HYBRID_DEFAULTS = {"y_SN": 0.033}
# Pandya+23: Planck15 baryon fraction, n ~ r^-1.5, yield 0.02 (all of it into the ISM)
FIRE2_DEFAULTS = {"f_b": 0.158, "alpha": 1.5, "y_SN": 0.02}

STATIC_KEYS = ("model", "enable_turbulence", "use_nfw_timescales", "enable_cosmic_rays",
               "cooling", "cooling_table")
THETA_KEYS = tuple(k for k in default_params if k not in STATIC_KEYS)


MODELS = ("baseline", "hybrid", "turb", "turbcr", "fire2", "fire2cr")
# parameters with a hard range: (lower, upper, lower included, upper included)
RANGES = {"r0_fraction": (0.0, 1.0, False, False), "f_rec": (0.0, 1.0, True, False),
          "kappa_CR_slope": (0.0, 2.0, True, False),
          "fountain_energy_share": (0.0, 1.0, True, True),
          "f_fountain": (0.0, 1.0, True, True), "wind_escape": (0.0, 1.0, True, True)}


def select_model(params):
    """Name of the model that the ``model`` entry and the two switches ask for.

    ``model`` may be any of ``MODELS``. ``enable_turbulence`` and
    ``enable_cosmic_rays`` extend it: hybrid -> turb -> turbcr and fire2 -> fire2cr
    (cosmic rays bring the turbulent split with them). Without a ``model`` entry
    the switches extend the hybrid model, and no switch means "baseline".
    Combinations that would have to be ignored are errors.
    """
    full = {**default_params, **params}
    name, turbulence, cosmic_rays = (full["model"], bool(full["enable_turbulence"]),
                                     bool(full["enable_cosmic_rays"]))
    if name not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {name!r}")
    if name == "baseline" and (turbulence or cosmic_rays):
        if "model" in params:
            raise ValueError("model='baseline' is Carr+23 as published and takes no "
                             "turbulence or cosmic rays; use model='hybrid' with them")
        name = "hybrid"
    if name.startswith("fire2"):
        if turbulence:
            raise ValueError("the fire2 model always has turbulence; "
                             "enable_turbulence does not apply to it")
        if full["use_nfw_timescales"]:
            raise ValueError("the fire2 model always uses the NFW timescales")
        return "fire2cr" if cosmic_rays or name == "fire2cr" else "fire2"
    if cosmic_rays or name == "turbcr":
        name = "turbcr"
    elif turbulence or name == "turb":
        name = "turb"
    if full["use_nfw_timescales"] and name not in ("turb", "turbcr"):
        raise ValueError("use_nfw_timescales needs a turbulent model "
                         "(enable_turbulence or enable_cosmic_rays)")
    return name


def split_params(params=None):
    """Return (theta, model, use_nfw_ts, cooling, cooling_table).

    ``theta`` is a dict of float64 JAX scalars (entries may be tracers).
    Missing keys take their defaults; unknown keys are an error, so a misspelt
    parameter cannot be silently ignored, and so are values outside ``RANGES``.
    """
    params = dict(params or {})
    unknown = sorted(set(params) - set(default_params))
    if unknown:
        raise KeyError(f"unknown parameter(s) {unknown}; "
                       f"valid keys are {sorted(default_params)}")
    model = select_model(params)
    for key, (lo, hi, with_lo, with_hi) in RANGES.items():
        value = params.get(key)
        if isinstance(value, (int, float)) and not (     # tracers are not checked
                (lo <= value if with_lo else lo < value)
                and (value <= hi if with_hi else value < hi)):
            raise ValueError(f"{key} = {value} is outside its range "
                             f"{'[' if with_lo else '('}{lo}, {hi}{']' if with_hi else ')'}")
    full = {**default_params, **params}
    if model.startswith("fire2"):
        full = {**default_params, **FIRE2_DEFAULTS, **params}
    elif model != "baseline":
        full = {**default_params, **HYBRID_DEFAULTS, **params}
    theta = {k: jnp.asarray(full[k], dtype=jnp.float64) for k in THETA_KEYS}
    if full["cooling"] not in ("wiersma", "simple"):
        raise ValueError(f"cooling must be 'wiersma' or 'simple', got {full['cooling']!r}")
    return (theta, model, bool(full["use_nfw_timescales"]), full["cooling"],
            full["cooling_table"])
