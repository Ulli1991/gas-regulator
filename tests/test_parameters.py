"""Every entry of default_params must reach the model."""
import numpy as np
import pytest
from conftest import FIDUCIAL, M_SUN, random_state, restrict, with_fountain

from gas_regulator import default_params, fire2, physics, run_single_halo, solve
from gas_regulator.parameters import STATIC_KEYS, THETA_KEYS, split_params

# the model variant in which each parameter is active
ACTIVE_IN = {
    "f_thermal_accretion": "turb", "f_thermal_wind": "turb",
    "R_turb_fraction": "turb", "c_NFW": "turb-ts",
    "eta_CR": "turbcr", "kappa_CR": "turbcr", "beta_plasma": "turbcr",
    "f_CR_stream": "turbcr", "kappa_CR_radius": "turbcr", "kappa_CR_slope": "turbcr",
    "Sigma_crit_CR": "turbcr", "f_CR_AGN": "turbcr",
    "Lambda_norm": "simple", "T_norm": "simple", "alpha_cool_low": "simple",
    "alpha_cool_high": "simple", "T_transition": "simple",
    "fire_tdep_scale": "fire2", "fire_eta_M_scale": "fire2", "fire_vB_scale": "fire2",
    "fire_Rturb_pivot": "fire2", "fire_Rturb_slope": "fire2",
    "fire_tdep_slope": "fire2", "fire_eta_M_slope": "fire2", "fire_slope_pivot": "fire2",
    "fire_eta_M_zslope": "fire2", "fire_vB_zslope": "fire2",
}
VARIANT = {
    "hybrid": dict(model="hybrid", use_nfw_ts=False, cooling="wiersma"),
    "turb": dict(model="turb", use_nfw_ts=False, cooling="wiersma"),
    "turb-ts": dict(model="turb", use_nfw_ts=True, cooling="wiersma"),
    "turbcr": dict(model="turbcr", use_nfw_ts=False, cooling="wiersma"),
    "simple": dict(model="hybrid", use_nfw_ts=False, cooling="simple"),
    "fire2": dict(model="fire2", cooling="wiersma"),
}


def test_parameter_table_is_complete():
    assert set(THETA_KEYS) | set(STATIC_KEYS) == set(default_params)
    assert set(ACTIVE_IN) <= set(THETA_KEYS)


@pytest.mark.parametrize("key", THETA_KEYS)
def test_every_numeric_parameter_changes_the_right_hand_side(key):
    """Perturb one parameter by 20 per cent: some flux must move. Catches a
    parameter that is defined but never read."""
    variant = VARIANT[ACTIVE_IN.get(key, "hybrid")]
    rng = np.random.default_rng(3)
    base = {**default_params, "eta_E_gamma": 0.3, "eta_M_beta": 0.5, "f_CGM_init": 0.5,
            "f_fountain": 0.2, "f_fountain_wind": 0.5, "kappa_CR_slope": 0.5,
            "fountain_energy_share": 0.5,
            "wind_escape": 0.6, "f_BH": 1e-3, "fire_tdep_slope": 0.5,
            "fire_eta_M_slope": -0.5, "fire_eta_M_zslope": 0.5, "fire_vB_zslope": 0.5}
    moved = False
    for hot in (True, False, True, False):
        z, s = random_state(rng, hot=hot)
        s = with_fountain(restrict(s, variant["model"]), rng, variant["model"])
        flux_fn = fire2.fluxes if variant["model"] == "fire2" else physics.fluxes
        s["M_star"] = min(s["M_star"], 1e7 * M_SUN) if key == "t_dep_Mstar_floor" \
            else s["M_star"]
        if key in ("alpha_cool_low",):
            s["E_th"] *= 1e-3      # below T_transition
        out = []
        for factor in (1.0, 1.2):
            theta = split_params({**base, key: base[key] * factor})[0]
            f = flux_fn(z, s, 3e11 * M_SUN, theta, **variant)
            d = physics.derivatives(f, theta, variant["model"])
            d["ic"] = physics.initial_state(s["M_halo"], z, theta)["M_CGM"]
            out.append(np.array([float(v) for v in d.values()]))
        moved |= bool(np.any(np.abs(out[1] - out[0]) > 1e-9 * np.abs(out[0])))
    assert moved, f"parameter {key!r} has no effect on the model"


def test_unknown_parameters_are_rejected():
    with pytest.raises(KeyError, match="use_wiersma_cooling"):
        run_single_halo(1e11, 3.0, params={"use_wiersma_cooling": True})
    with pytest.raises(ValueError, match="cooling"):
        split_params({"cooling": "tabulated"})
    with pytest.raises(ValueError, match="fire2"):
        split_params({"model": "fire2", "use_nfw_timescales": True})
    # switches that could only be ignored are refused
    with pytest.raises(ValueError, match="always has turbulence"):
        split_params({"model": "fire2", "enable_turbulence": True})
    with pytest.raises(ValueError, match="model='hybrid'"):
        split_params({"model": "baseline", "enable_turbulence": True})
    with pytest.raises(ValueError, match="model='hybrid'"):
        split_params({"model": "baseline", "enable_cosmic_rays": True})
    with pytest.raises(ValueError, match="turbulent model"):
        split_params({"model": "hybrid", "use_nfw_timescales": True})
    with pytest.raises(ValueError, match="turbulent model"):
        split_params({"use_nfw_timescales": True})


@pytest.mark.parametrize("key,bad,good", [
    ("r0_fraction", (0.0, 1.0, -0.1), 0.5), ("f_rec", (1.0, -0.1), 0.0),
    ("kappa_CR_slope", (2.0, -0.5), 1.99), ("fountain_energy_share", (1.01, -0.1), 1.0),
    ("f_fountain", (1.5,), 1.0), ("wind_escape", (-0.2, 1.2), 0.0)])
def test_values_outside_their_range_are_refused(key, bad, good):
    for value in bad:
        with pytest.raises(ValueError, match=key):
            split_params({key: value})
    assert float(split_params({key: good})[0][key]) == good


@pytest.mark.parametrize("flags,model,ts", [
    (dict(), "baseline", False),
    (dict(model="hybrid"), "hybrid", False),
    (dict(enable_turbulence=True), "turb", False),
    (dict(enable_turbulence=True, use_nfw_timescales=True), "turb", True),
    (dict(enable_cosmic_rays=True), "turbcr", False),
    (dict(model="fire2"), "fire2", False),
    (dict(model="turb"), "turb", False),
    (dict(model="turbcr", use_nfw_timescales=True), "turbcr", True),
    (dict(model="hybrid", enable_cosmic_rays=True), "turbcr", False),
    (dict(model="fire2cr"), "fire2cr", False),
    (dict(model="fire2", enable_cosmic_rays=True), "fire2cr", False),
])
def test_flags_select_the_model(flags, model, ts):
    assert split_params(flags)[1:3] == (model, ts)


@pytest.mark.slow
@pytest.mark.parametrize("key,factor", [("f_rec", 0.5), ("y_SN", 2.0), ("alpha", 1.2),
                                        ("t_dep_norm", 3.0), ("halo_accr_norm", 1.3),
                                        ("alpha_prevent", 0.3), ("f_b", 0.5)])
def test_parameters_change_the_integrated_solution(key, factor):
    """End to end: parameters that used to be hard-coded constants now matter."""
    base = solve(1e11, 3.0, params=FIDUCIAL, n_save=2)
    new = solve(1e11, 3.0, params={**FIDUCIAL, key: default_params[key] * factor}, n_save=2)
    change = max(abs(float(new[k][-1] / base[k][-1]) - 1)
                 for k in ("M_star", "M_CGM", "Z_CGM", "T_CGM"))
    assert change > 0.02
