"""Integrated solutions: conservation over a whole run, convergence, pinned values,
and the behaviour of the public entry points."""
import numpy as np
import pytest
from conftest import FIDUCIAL, GYR, M_SUN, MODEL_FLAGS, MODELS, YR, rel

from gas_regulator import SolverError, physics, run_halo_grid, run_single_halo, solve
from gas_regulator.parameters import split_params

pytestmark = pytest.mark.slow

# z = 0 values of the fiducial 1e11 Msun halo started at z = 3 (bundled z = 0 table),
# from the solver at rtol = 1e-10.
PINNED = {
    "baseline": dict(M_star=1.0914e9, M_CGM=4.5587e7, T_CGM=3.9454e6, Z_CGM=0.78475),
    "hybrid": dict(M_star=1.1880e9, M_CGM=3.5968e7, T_CGM=5.024e6, Z_CGM=1.7165),
    "turb": dict(M_star=1.0476e9, M_CGM=5.7352e7, T_CGM=2.780e6, Z_CGM=1.2035),
    "turbcr": dict(M_star=9.7463e8, M_CGM=4.2008e7, T_CGM=3.2648e6, Z_CGM=1.3811),
}


@pytest.mark.parametrize("model", MODELS)
def test_pinned_fiducial_values(model, fiducial_runs):
    r = fiducial_runs[model]
    for key, want in PINNED[model].items():
        assert rel(r[key][-1], want) < 2e-3, key


@pytest.mark.parametrize("model", MODELS)
def test_halo_reaches_the_requested_mass(model, fiducial_runs):
    r = fiducial_runs[model]
    assert rel(r["M_halo"][-1], 1e11) < 1e-6
    assert r["redshift"][0] == 3.0 and r["redshift"][-1] == 0.0
    assert np.all(np.diff(r["time"]) > 0) and rel(r["time"][-1], 13.467) < 2e-3


def _budget(model, n=4000):
    """Baryon, metal and energy change over a run against the time integral of the
    external sources and sinks, evaluated from the fluxes on a dense output grid."""
    params = {**FIDUCIAL, **MODEL_FLAGS[model]}
    r = run_single_halo(1e11, 3.0, params=params, n_save=n, rtol=1e-10, atol=1e-10)
    theta = {k: float(v) for k, v in split_params(params)[0].items()}
    t = r["time"] * GYR
    rows = []
    for i in range(n):
        s = physics.cgs_state(r, i)
        f = physics.fluxes(r["redshift"][i], s, 1e11 * M_SUN, theta, model=model)
        rows.append({k: float(v) for k, v in f.items()})
    f = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    return r, f, t, theta


@pytest.mark.parametrize("model", MODELS)
def test_baryons_metals_and_energy_are_conserved_over_a_run(model):
    r, f, t, theta = _budget(model)
    integral = lambda y: np.trapezoid(y, t)  # noqa: E731

    baryons = (r["M_CGM"] + r["M_ISM"] + r["M_star"]) * M_SUN
    gained = integral(f["dM_in"])
    assert abs(baryons[-1] - baryons[0] - gained + integral(f["dM_out"])) < 2e-5 * gained

    Z_CGM = r["M_Z_CGM"] / r["M_CGM"]
    made = integral(theta["y_SN"] * f["dM_SFR"])
    if model == "baseline":
        metals = r["M_Z_CGM"] * M_SUN
        net = integral(theta["Z_IGM"] * f["dM_in"]
                       + theta["eta_Z"] * theta["y_SN"] * f["dM_SFR"]
                       - Z_CGM * (f["dM_cool"] + f["dM_out"]))
    else:
        Z_ISM = r["M_Z_ISM"] / r["M_ISM"]
        metals = (r["M_Z_CGM"] + r["M_Z_ISM"]) * M_SUN
        net = integral(theta["Z_IGM"] * f["dM_in"] + theta["y_SN"] * f["dM_SFR"]
                       - (1 - theta["f_rec"]) * Z_ISM * f["dM_SFR"] - Z_CGM * f["dM_out"])
    assert abs(metals[-1] - metals[0] - net) < 2e-5 * made

    eta_CR = theta["eta_CR"] * (1 - f["f_cal"]) if model == "turbcr" else 0.0
    e_sn = 1e51 / (100 * M_SUN)
    injected = integral((f["eta_E"] + eta_CR) * e_sn * f["dM_SFR"])
    dE_out = f["dE_out_th"] + f["dE_out_kin"] + f["dE_out_CR"]
    e_vir = 1.381e-16 * f["T_vir"] / (0.6 * 1.673e-24)
    net = integral(e_vir * f["dM_in"] + (f["eta_E"] + eta_CR) * e_sn * f["dM_SFR"]
                   - f["dE_cool"] - dE_out - f["dE_CR_diff"] - f["dE_CR_stream"]
                   - f["dE_CR_coll"] + f["dE_CR_coll_heat"])
    assert abs(r["E_CGM"][-1] - r["E_CGM"][0] - net) < 2e-5 * injected


def test_stellar_mass_is_the_integral_of_the_star_formation_rate():
    r, f, t, _theta = _budget("hybrid")
    formed = np.trapezoid(f["dM_SFR"], t) / M_SUN
    assert rel(r["M_star"][-1] - r["M_star"][0], 0.6 * formed) < 2e-5
    # and the SFR follows the depletion-time law
    i = len(t) // 2
    t_dep = 10 ** 4.92 * 1e9 * YR * max(r["M_star"][i], 5e7) ** -0.37 \
        * (1 + r["redshift"][i]) ** -1.5
    assert rel(f["dM_SFR"][i], r["M_ISM"][i] * M_SUN / t_dep) < 1e-10


@pytest.mark.parametrize("model", MODELS)
def test_solution_converges_with_tolerance(model, fiducial_runs):
    ref = fiducial_runs[model]
    params = {**FIDUCIAL, **MODEL_FLAGS[model]}
    errs = []
    for tol in (1e-4, 1e-6):
        r = run_single_halo(1e11, 3.0, params=params, n_save=40, rtol=tol, atol=tol)
        errs.append(max(rel(r[k][-1], ref[k][-1]) for k in ("M_star", "M_CGM", "T_CGM")))
    assert errs[0] < 2e-2 and errs[1] < 2e-4


def test_absolute_tolerance_does_not_swamp_small_halos():
    """The energy is evolved in virial units, so a loose atol must still resolve the
    CGM temperature of a dwarf halo (the fixed 1e57 erg unit did not)."""
    tight = run_single_halo(1e10, 3.0, params=FIDUCIAL, n_save=30, rtol=1e-9, atol=1e-9)
    loose = run_single_halo(1e10, 3.0, params=FIDUCIAL, n_save=30, rtol=1e-3, atol=1e-3)
    assert np.max(np.abs(loose["T_CGM"] / tight["T_CGM"] - 1)) < 0.05
    assert rel(loose["M_star"][-1], tight["M_star"][-1]) < 0.01


def test_state_stays_physical(fiducial_runs):
    for r in fiducial_runs.values():
        keys = ["M_halo", "M_CGM", "M_ISM", "M_star", "E_CGM", "M_Z_CGM", "T_CGM"]
        keys += ["M_Z_ISM"] if r["model"] != "baseline" else []
        for key in keys:
            assert np.all(np.isfinite(r[key])) and np.all(r[key] > 0), key
        assert np.all(np.diff(r["M_halo"]) > 0) and np.all(np.diff(r["M_star"]) > 0)
        assert np.all(r["M_CGM"] + r["M_ISM"] + r["M_star"] < 0.16 * r["M_halo"])


def test_every_model_returns_the_same_fields(fiducial_runs):
    """One set of keys; a reservoir or diagnostic the model does not have is zero."""
    keys = set(fiducial_runs["baseline"])
    assert all(set(r) == keys for r in fiducial_runs.values())
    assert keys >= {*physics.STATE_KEYS, "E_CGM", "T_CGM", "Z_CGM", "Z_ISM", "v_turb",
                    "SFR", "L_gamma", "r_disc", "Sigma_gas", "P_cr_over_P_th", "redshift",
                    "time", "success", "num_steps", "model", "params", "cooling_table"}
    base, hybrid, turb = (fiducial_runs[m] for m in ("baseline", "hybrid", "turb"))
    assert np.all(base["M_Z_ISM"] == 0) and np.all(base["Z_ISM"] == 0)
    assert np.all(hybrid["Z_ISM"][1:] > 0)
    for r in (base, hybrid):
        assert np.all(r["E_kin"] == 0) and np.all(r["v_turb"] == 0)
        np.testing.assert_array_equal(r["E_CGM"], r["E_th"])
    for r in (base, hybrid, turb):
        assert np.all(r["E_CR"] == 0) and np.all(r["L_gamma"] == 0)
        assert np.all(r["P_cr_over_P_th"] == 0)
    # the diagnostics are the flux-dict entries at the saved states
    for name, r in fiducial_runs.items():
        i = 17
        f = physics.fluxes(r["redshift"][i], physics.cgs_state(r, i), 1e11 * M_SUN,
                           split_params(r["params"])[0], model=name)
        assert rel(r["SFR"][i], float(f["dM_SFR"]) / M_SUN * YR) < 1e-6
        assert rel(r["T_CGM"][i], float(f["T_CGM"])) < 1e-9
        assert rel(r["r_disc"][i], float(f["r_disc"]) / 3.086e21) < 1e-9
        assert rel(r["Sigma_gas"][i], float(f["Sigma_gas"])) < 1e-9
        assert rel(r["Z_CGM"][i], float(f["Z_CGM"]) / 0.0134) < 1e-9
    r = fiducial_runs["turbcr"]
    i = 17
    assert rel(r["P_cr_over_P_th"][i], r["E_CR"][i] / 3 / r["E_th"][i]) < 1e-9
    assert r["L_gamma"][i] > 0
    np.testing.assert_allclose(r["E_CGM"], r["E_th"] + r["E_kin"] + r["E_CR"])
    assert r["model"] == "turbcr" and r["cooling_table"].endswith("z_0.000.hdf5")
    assert np.all(r["E_CR"][1:] > 0) and np.all(r["E_kin"][1:] > 0)


def test_more_energy_loading_makes_fewer_stars():
    mstar = [float(solve(1e11, 3.0, params={**FIDUCIAL, "eta_E_A": e}, n_save=2)
                   ["M_star"][-1]) for e in (0.03, 0.1, 0.3, 1.0)]
    assert np.all(np.diff(mstar) < 0) and mstar[0] > 2 * mstar[-1]


def test_batch_matches_single_halos():
    masses = np.array([1e10, 1e11, 1e12])
    tol = dict(n_save=3, rtol=1e-9, atol=1e-9)
    grid = run_halo_grid(masses, 3.0, params=FIDUCIAL, **tol)
    assert grid["M_star"].shape == (3, 3) and grid["success"].all()
    for i, Mh in enumerate(masses):
        one = run_single_halo(Mh, 3.0, params=FIDUCIAL, **tol)
        for key in ("M_halo", "M_star", "M_CGM", "T_CGM", "Z_CGM"):
            np.testing.assert_allclose(grid[key][i], one[key], rtol=1e-6)


def test_failed_integrations_are_reported_not_hidden():
    with pytest.raises(SolverError, match="max_steps") as err:
        run_single_halo(1e11, 3.0, params=FIDUCIAL, max_steps=5)
    assert "inf" not in str(err.value) and "1.000e+11 Msun" in str(err.value)
    grid = run_halo_grid([1e10, 1e12], 3.0, params=FIDUCIAL, max_steps=5)
    assert not grid["success"].any() and np.isnan(grid["M_star"]).all()
    out = solve(1e11, 3.0, params=FIDUCIAL, max_steps=5)
    assert not bool(out["success"])


def test_explicit_initial_halo_mass_and_save_redshifts():
    r = run_single_halo(1e11, 3.0, params=FIDUCIAL, M_halo_init=2e10, n_save=5)
    assert r["M_halo"][0] == pytest.approx(2e10) and r["M_halo"][-1] < 1e11
    out = solve(1e11, 3.0, params=FIDUCIAL, save_z=[2.0, 1.0, 0.5])
    assert out["M_star"].shape == (3,) and float(out["redshift"][-1]) == 0.5


def test_simple_cooling_runs_without_tables(monkeypatch):
    from gas_regulator import model

    def no_table(*a, **k):
        raise AssertionError("cooling table must not be read")
    monkeypatch.setattr(model, "resolve_table_path", no_table)
    monkeypatch.setattr(model, "get_table", no_table)
    r = run_single_halo(1e11, 3.0, params={**FIDUCIAL, "cooling": "simple"}, n_save=3)
    assert r["cooling_table"] is None and r["M_star"][-1] > 1e7


@pytest.mark.slow
def test_baseline_reproduces_carr_fig_2():
    """Carr+23 Fig. 2: a 1e12 Msun halo from z ~ 6 with eta_M = eta_E = 0.1 and
    eta_Z = 0.2 ends with M_star, M_ISM and M_CGM all ~1e10 Msun, a CGM above its
    virial energy and Z_CGM ~ 0.07 Z_sun. The bounds are loose because only the
    z = 0 cooling table is bundled and the numbers are read off the figure."""
    r = run_single_halo(1e12, 6.0, n_save=3, params=dict(
        model="baseline", eta_M_norm=0.1, eta_M_beta=0.0, eta_E_A=0.1, eta_E_lambda=0.0,
        eta_Z=0.2))
    for key in ("M_star", "M_ISM", "M_CGM"):
        assert 10 ** 9.5 < r[key][-1] < 10 ** 10.5, key
    assert 0.05 < r["Z_CGM"][-1] < 0.11
    hybrid = run_single_halo(1e12, 6.0, n_save=3, params=dict(
        model="hybrid", eta_M_norm=0.1, eta_M_beta=0.0, eta_E_A=0.1, eta_E_lambda=0.0,
        eta_Z=0.2))
    assert hybrid["Z_CGM"][-1] > 2 * r["Z_CGM"][-1]     # the two metal models differ


@pytest.mark.parametrize("args,kwargs,message", [
    ((None, 3.0), {}, "give M_halo_z0 and z_start"),
    ((1e11, None), {}, "give M_halo_z0 and z_start"),
    ((1e11, 3.0), dict(save_z=[1.0, 2.0]), "strictly descending"),
    ((1e11, 3.0), dict(save_z=[2.0, 2.0, 1.0]), "strictly descending"),
    ((1e11, 3.0), dict(save_z=[4.0, 1.0]), "must not exceed z_start"),
    ((1e11, 3.0, 0.0), dict(save_z=[2.0, 1.0]), "leave z_end out"),
    ((1e11, 3.0, 3.0), {}, "strictly descending"),
    ((1e11, 1.0, 2.0), {}, "strictly descending"),
    (([[1e11, 1e12]], 3.0), {}, "scalar or a 1D array"),
])
def test_inputs_that_cannot_be_integrated_are_refused_with_a_reason(args, kwargs, message):
    with pytest.raises(ValueError, match=message):
        solve(*args, params=FIDUCIAL, **kwargs)
