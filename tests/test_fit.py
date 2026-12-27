"""The fitting layer: targets, residual definition, observables and parameter recovery."""
import numpy as np
import pytest
from conftest import M_SUN, rel

from gas_regulator import behroozi19, fire2, fit, run_single_halo
from gas_regulator.constants import KPC, YEAR
from gas_regulator.cooling import resolve_table_path
from gas_regulator.parameters import split_params

FLAGS = {"model": "fire2", "enable_cosmic_rays": True, "f_CGM_init": 1.0}


def test_gamma_ray_relation_is_ackermann12():
    """L = 1.85e39 erg/s (SFR / (1.7 x 0.79))^1.16."""
    assert rel(fit.gamma_ray_relation(1.7 * 0.79), 1.85e39) < 1e-12
    assert rel(fit.gamma_ray_relation(10 * 1.343) / fit.gamma_ray_relation(1.343),
               10 ** 1.16) < 1e-12


def test_builtin_targets():
    M = np.array([1e11, 1e12])
    t = fit.smhm_target(M, sigma=0.15)
    assert t.observable == "M_star" and t.sigma == 0.15 and t.M_halo == (1e11, 1e12)
    assert np.allclose(t.log10_value, np.log10(np.asarray(behroozi19.Mstar(M, 0.0))))
    g = fit.gamma_ray_target(M)
    assert g.observable == "L_gamma_over_relation" and g.log10_value == (0.0, 0.0)
    with pytest.raises(ValueError, match="differ in length"):
        fit.Target("x", "M_star", (1e11, 1e12), (9.0,))
    with pytest.raises(ValueError, match="sigma"):
        fit.Target("x", "M_star", (1e11,), (9.0,), sigma=0.0)


def test_layout_shares_halos_between_targets():
    a = fit.Target("a", "M_star", (1e12, 1e10), (10.0, 7.0))
    b = fit.Target("b", "f_gas", (1e11, 1e12), (0.0, -1.0))
    masses, index = fit._layout([a, b])
    assert np.all(masses == [1e10, 1e11, 1e12])
    assert list(index[0]) == [2, 0] and list(index[1]) == [1, 2]


def test_fit_rejects_bad_bounds():
    t = [fit.smhm_target([1e11])]
    with pytest.raises(ValueError, match="bounds"):
        fit.fit(t, {"fire_vB_scale": (1.5, 5.0)}, {"model": "fire2"})
    with pytest.raises(ValueError, match="bounds"):
        fit.fit(t, {"fire_vB_scale": (0.0, 5.0)}, {"model": "fire2"})


@pytest.mark.slow
def test_predict_matches_a_single_run_and_its_definitions():
    M = np.array([1e11, 1e12])
    o = {k: np.asarray(v) for k, v in fit.predict(M, FLAGS, z_start=6.0).items()}
    r = run_single_halo(1e12, 6.0, params=FLAGS, n_save=3)
    assert np.all(o["success"])
    for k in ("M_star", "M_ISM", "M_CGM", "Z_ISM", "Z_CGM", "T_CGM"):
        assert rel(o[k][1], r[k][-1]) < 1e-3, k
    assert rel(o["f_gas"][1], o["M_ISM"][1] / o["M_star"][1]) < 1e-12
    theta, model, _, _, table = split_params(FLAGS)
    s = {k: r[k][-1] * M_SUN for k in r if k.startswith("M_")}
    s.update(E_th=r["E_th"][-1], E_kin=r["E_kin"][-1], E_CR=r["E_CR"][-1],
             J_ISM=r["J_ISM"][-1] * M_SUN * KPC * 1e5)
    f = fire2.fluxes(0.0, s, 1e12 * M_SUN, theta, model=model,
                     cooling_table=resolve_table_path(table))
    assert rel(o["SFR"][1], float(f["dM_SFR"]) / M_SUN * YEAR) < 1e-3
    assert rel(o["L_gamma"][1], float(f["L_gamma"])) < 1e-3 and o["L_gamma"][1] > 0
    assert rel(o["r_disc"][1], float(f["r_disc"]) / KPC) < 1e-3
    assert rel(o["L_gamma_over_relation"][1],
               o["L_gamma"][1] / fit.gamma_ray_relation(o["SFR"][1])) < 1e-12
    # fire2: P_cr V = E_CR / 3 and P_th V = (2/3) E_th
    assert rel(o["P_cr_over_P_th"][1], r["E_CR"][-1] / (2.0 * r["E_th"][-1])) < 1e-3


@pytest.mark.slow
def test_residuals_and_recovery_of_a_known_parameter():
    """Targets made by the model with fire_vB_scale = 1.3 are recovered from a start
    at 1; residuals are (log10 model - log10 target) / sigma."""
    M = np.array([1e10, 1e11, 1e12])
    truth = fit.predict(M, {**FLAGS, "fire_vB_scale": 1.3}, z_start=6.0)
    t = [fit.Target("stars", "M_star", tuple(M),
                    tuple(np.log10(np.asarray(truth["M_star"]))), 0.1),
         fit.Target("gamma", "L_gamma", tuple(M[1:]),
                    tuple(np.log10(np.asarray(truth["L_gamma"][1:]))), 0.2)]
    here = fit.predict(M, FLAGS, z_start=6.0)
    res = np.asarray(fit.residuals(np.zeros(1), ("fire_vB_scale",), t, FLAGS, 6.0))
    want = np.concatenate([
        np.log10(np.asarray(here["M_star"] / truth["M_star"])) / 0.1,
        np.log10(np.asarray(here["L_gamma"][1:] / truth["L_gamma"][1:])) / 0.2])
    assert np.max(np.abs(res - want)) < 1e-6 and np.max(np.abs(res)) > 0.5
    out = fit.fit(t, {"fire_vB_scale": (0.3, 3.0)}, FLAGS, z_start=6.0)
    assert out.success and out.n_points == 5
    assert rel(out.best["fire_vB_scale"], 1.3) < 0.01
    assert out.chi2 < 1e-3 * out.chi2_start
    assert 0 < out.log10_sigma["fire_vB_scale"] < 0.1
    assert out.jacobian in ("exact", "finite differences") and out.at_bound == ()
    pinned = fit.fit(t, {"fire_vB_scale": (0.3, 1.1)}, FLAGS, z_start=6.0)
    assert pinned.at_bound == ("fire_vB_scale",)
    assert rel(pinned.best["fire_vB_scale"], 1.1) < 1e-5
