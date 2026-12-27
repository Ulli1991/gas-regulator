"""The fitting layer: targets, residual definition, observables and parameter recovery."""
import jax
import jax.numpy as jnp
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


def test_relations_are_the_published_ones():
    """Saintonge & Catinella 2022 main sequence, Curti+20 metallicities, Scholte+24
    HI stacks with the xGASS H2/HI ratios and 1.36 for helium."""
    assert rel(np.log10(float(fit.main_sequence(10 ** 10.59))), 0.412 - np.log10(2.0)) < 1e-12
    assert rel(float(fit.main_sequence(1e9)),
               10 ** 0.412 / (1 + (1e9 / 10 ** 10.59) ** -0.718)) < 1e-12
    oh = np.log10(float(fit.mass_metallicity(10 ** 10.02))) + 8.69
    assert abs(oh - (8.793 - 0.28 / 1.2 * np.log10(2.0))) < 1e-12
    oh9 = np.log10(float(fit.mass_metallicity(1e9))) + 8.69
    assert abs(oh9 - (8.793 - 0.28 / 1.2 * np.log10(1 + 10 ** (1.2 * 1.02)))) < 1e-12
    # at a tabulated bin of both tables: log f_HI = -0.90 at 10.425; H2/HI between bins
    r_mol = 10 ** np.interp(10.425, [10.22, 10.59], [-0.704, -0.662])
    assert rel(float(fit.cold_gas_fraction(10 ** 10.425)),
               1.36 * 10 ** -0.90 * (1 + r_mol)) < 1e-9
    # below the CO data the ratio is held at its lowest measured value
    assert rel(float(fit.cold_gas_fraction(10 ** 7.425)),
               1.36 * 10 ** 0.39 * (1 + 10 ** -0.903)) < 1e-9


def test_virial_mass_conversion():
    """Bryan & Norman overdensity and the NFW mass ratio M_vir / M_200c."""
    from gas_regulator.constants import OMEGA_M
    x = OMEGA_M - 1.0
    assert rel(float(fit.virial_overdensity(0.0)), 18 * np.pi ** 2 + 82 * x - 39 * x ** 2) < 1e-12
    assert abs(float(fit.virial_overdensity(30.0)) - 18 * np.pi ** 2) < 0.1
    c = 10.0
    ratio = float(fit.m_vir_over_m_halo(c, 0.0))
    assert 1.14 < ratio < 1.18

    def m(y):
        return np.log1p(y) - y / (1 + y)
    # the radius that encloses that mass has the virial mean density
    xr = np.exp(np.interp(np.log(ratio), np.log(m(c * np.linspace(1, 2, 20001)) / m(c)),
                          np.log(np.linspace(1, 2, 20001))))
    assert rel(ratio / xr ** 3, float(fit.virial_overdensity(0.0)) / 200.0) < 1e-6
    assert rel(float(fit.m_vir_over_m_halo(c, 0.0, Delta=float(fit.virial_overdensity(0.0)))),
               1.0) < 1e-9
    assert float(fit.m_vir_over_m_halo(c, 2.0)) < 1.05


def test_builtin_targets():
    M = np.array([1e10, 1e11, 1e12, 2e12])
    t = fit.smhm_target(M)
    assert t.observable == "M_star_over_smhm" and t.z == 0.0 and t.sigma_sys == 0.0
    assert t.M_halo == (1e10, 1e11, 1e12, 2e12) and t.log10_value == (0.0,) * 4
    assert tuple(t.sigmas) == (0.45, 0.2, 0.2, 0.3)
    tz = fit.smhm_target(M[1:], z=1.0)
    assert tz.z == 1.0 and tz.sigma_sys == 0.3 and tuple(tz.sigmas) == (0.1,) * 3
    assert tz.name != t.name
    for make, obs, sys in ((fit.main_sequence_target, "sSFR_over_MS", 0.25),
                           (fit.gas_fraction_target, "f_gas_over_relation", 0.25),
                           (fit.mzr_target, "Z_ISM_over_MZR", 0.0),
                           (fit.gamma_ray_target, "L_gamma_over_relation", 0.0)):
        g = make(M)
        assert g.observable == obs and g.sigma_sys == sys and g.log10_value == (0.0,) * 4
    lg = fit.local_group_gamma_target(M)
    assert lg.observable == "L_gamma_over_SFR" and lg.log10_value == (38.5,) * 4
    assert lg.sigma_sys == 0.3
    with pytest.raises(ValueError, match="differ in length"):
        fit.Target("x", "M_star", (1e11, 1e12), (9.0,))
    with pytest.raises(ValueError, match="sigma"):
        fit.Target("x", "M_star", (1e11,), (9.0,), sigma=0.0)
    with pytest.raises(ValueError, match="sigma"):
        fit.Target("x", "M_star", (1e11, 1e12), (9.0, 9.0), sigma=(0.1, -0.1))


def test_layout_shares_halos_and_redshifts_between_targets():
    a = fit.Target("a", "M_star", (1e12, 1e10), (10.0, 7.0), z=1.0)
    b = fit.Target("b", "f_gas", (1e11, 1e12), (0.0, -1.0), sigma_sys=0.2)
    masses, index, zs, z_index = fit._layout([a, b])
    assert np.all(masses == [1e10, 1e11, 1e12]) and np.all(zs == [0.0, 1.0])
    assert list(index[0]) == [2, 0] and list(index[1]) == [1, 2]
    assert z_index == [1, 0] and fit._nuisance([a, b]) == [1]


def test_fit_rejects_bad_bounds():
    t = [fit.smhm_target([1e11])]
    with pytest.raises(ValueError, match="bounds"):
        fit.fit(t, {"fire_vB_scale": (1.5, 5.0)}, {"model": "fire2"})
    with pytest.raises(ValueError, match="bounds"):
        fit.fit(t, {"fire_vB_scale": (0.0, 5.0)}, {"model": "fire2"})


def test_fit_starts_from_the_defaults_of_the_selected_model():
    """f_b is 0.158 in the fire2 model and 0.16 elsewhere: bounds that hold only the
    latter are refused for a fire2 fit before anything is integrated."""
    target = [fit.smhm_target([1e11])]
    with pytest.raises(ValueError, match="strictly contain the start"):
        fit.fit(target, {"f_b": (0.159, 0.2)}, {"model": "fire2"})
    with pytest.raises(ValueError, match="strictly contain the start"):
        fit.fit(target, {"f_b": (0.1, 0.159)}, {"model": "hybrid"})
    with pytest.raises(ValueError, match="does not take"):
        fit.predict([1e11], {}, 3.0, save_z=[1.0])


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
    ms = o["M_star"][1]
    assert rel(o["sSFR"][1], o["SFR"][1] / ms) < 1e-12
    assert rel(o["sSFR_over_MS"][1], o["SFR"][1] / float(fit.main_sequence(ms))) < 1e-9
    assert rel(o["f_gas_over_relation"][1],
               o["f_gas"][1] / float(fit.cold_gas_fraction(ms))) < 1e-9
    assert rel(o["Z_ISM_over_MZR"][1], o["Z_ISM"][1] / float(fit.mass_metallicity(ms))) < 1e-9
    assert rel(o["L_gamma_over_SFR"][1], o["L_gamma"][1] / o["SFR"][1]) < 1e-12
    m_vir = o["M_halo"][1] * float(fit.m_vir_over_m_halo(10.0, 0.0))
    assert rel(o["M_star_over_smhm"][1], ms / float(behroozi19.Mstar(m_vir, 0.0))) < 1e-9
    # several redshifts in any order: rows follow the request; z = 0 row is unchanged
    oz = {k: np.asarray(v) for k, v in
          fit.predict(M, FLAGS, z_start=6.0, z=[0.0, 2.0, 1.0]).items()}
    assert oz["M_star"].shape == (3, 2)
    assert np.allclose(oz["M_star"][0], o["M_star"], rtol=1e-3)
    assert np.all(oz["M_halo"][1] < oz["M_halo"][2]) and np.all(oz["M_halo"][2] < M)
    assert np.all(oz["M_star"][1] < oz["M_star"][2])
    hist = run_single_halo(1e12, 6.0, params=FLAGS, n_save=7)    # z = 6, 5, ..., 0
    assert rel(oz["M_star"][1][1], hist["M_star"][4]) < 1e-3
    m_vir2 = oz["M_halo"][1][1] * float(fit.m_vir_over_m_halo(10.0, 2.0))
    assert rel(oz["M_star_over_smhm"][1][1],
               oz["M_star"][1][1] / float(behroozi19.Mstar(m_vir2, 2.0))) < 1e-9
    # fire2: P_cr V = E_CR / 3 and P_th V = (2/3) E_th
    assert rel(o["P_cr_over_P_th"][1], r["E_CR"][-1] / (2.0 * r["E_th"][-1])) < 1e-3


@pytest.mark.slow
def test_residuals_offsets_priors_and_recovery_of_a_known_parameter():
    """Targets made by the model with fire_vB_scale = 1.3 are recovered from a start
    at 1; residuals are (log10 model - log10 target - offset) / sigma, followed by
    offset / sigma_sys; a common shift of one target goes into its offset; a prior
    pulls a parameter back towards its start."""
    M = np.array([1e10, 1e11, 1e12])
    truth = fit.predict(M, {**FLAGS, "fire_vB_scale": 1.3}, z_start=6.0, z=[0.0, 1.0])
    lg = np.log10(np.asarray(truth["L_gamma"][0][1:]))
    t = [fit.Target("stars", "M_star", tuple(M),
                    tuple(np.log10(np.asarray(truth["M_star"][0]))), (0.1, 0.1, 0.2)),
         fit.Target("stars z=1", "M_star", tuple(M),
                    tuple(np.log10(np.asarray(truth["M_star"][1]))), 0.1, z=1.0),
         fit.Target("gamma", "L_gamma", tuple(M[1:]), tuple(lg + 0.2), 0.05,
                    sigma_sys=0.5)]
    here = fit.predict(M, FLAGS, z_start=6.0, z=[0.0, 1.0])
    res = np.asarray(fit.residuals(np.zeros(1), ("fire_vB_scale",), t, FLAGS, 6.0,
                                   offsets=np.array([0.1])))
    want = np.concatenate([
        np.log10(np.asarray(here["M_star"][0] / truth["M_star"][0])) / [0.1, 0.1, 0.2],
        np.log10(np.asarray(here["M_star"][1] / truth["M_star"][1])) / 0.1,
        (np.log10(np.asarray(here["L_gamma"][0][1:])) - lg - 0.2 - 0.1) / 0.05,
        [0.1 / 0.5]])
    assert np.max(np.abs(res - want)) < 1e-6 and np.max(np.abs(res)) > 0.5
    out = fit.fit(t, {"fire_vB_scale": (0.3, 3.0)}, FLAGS, z_start=6.0)
    assert out.success and out.n_points == 8
    assert rel(out.best["fire_vB_scale"], 1.3) < 0.01
    # the gamma-ray values were raised by 0.2 dex, so their offset comes out at -0.2
    assert abs(out.offsets["gamma"] + 0.2) < 0.01 and list(out.offsets) == ["gamma"]
    assert out.chi2 < 0.3 and rel(out.reduced_chi2, out.chi2 / 7) < 1e-12
    assert 0 < out.log10_sigma["fire_vB_scale"] < 0.1
    assert out.jacobian == "exact" and out.at_bound == ()
    tight = fit.fit(t[:1], {"fire_vB_scale": (0.3, 3.0)}, FLAGS, z_start=6.0,
                    priors={"fire_vB_scale": 0.003})
    assert rel(tight.best["fire_vB_scale"], 1.0) < 0.02
    pinned = fit.fit(t[:1], {"fire_vB_scale": (0.3, 1.1)}, FLAGS, z_start=6.0)
    assert pinned.at_bound == ("fire_vB_scale",)
    assert rel(pinned.best["fire_vB_scale"], 1.1) < 1e-5
    with pytest.raises(ValueError, match="priors"):
        fit.fit(t[:1], {"fire_vB_scale": (0.3, 3.0)}, FLAGS, priors={"y_SN": 0.3})
    with pytest.raises(ValueError, match="linear"):
        fit.fit(t[:1], {"fire_vB_scale": (0.3, 3.0)}, FLAGS, linear=("y_SN",))


@pytest.mark.slow
def test_linear_parameters_can_be_negative():
    """A slope fitted linearly is recovered at a negative value from a start at 0."""
    M = np.array([1e10, 1e11, 1e12])
    truth = fit.predict(M, {**FLAGS, "fire_eta_M_slope": -0.6}, z_start=6.0)
    t = [fit.Target("stars", "M_star", tuple(M),
                    tuple(np.log10(np.asarray(truth["M_star"]))), 0.1)]
    res = np.asarray(fit.residuals(np.array([-0.6]), ("fire_eta_M_slope",), t, FLAGS, 6.0,
                                   linear=("fire_eta_M_slope",)))
    assert np.max(np.abs(res)) < 1e-6
    out = fit.fit(t, {"fire_eta_M_slope": (-3.0, 3.0)}, FLAGS, z_start=6.0,
                  linear=("fire_eta_M_slope",))
    assert out.linear == ("fire_eta_M_slope",) and out.at_bound == ()
    assert abs(out.best["fire_eta_M_slope"] + 0.6) < 0.01
    assert out.chi2 < 1e-3 * out.chi2_start


def test_preset_is_well_formed():
    """The stored fit: every fitted parameter exists, lies inside its bounds, and the
    targets are the nine relations it was fitted to."""
    from gas_regulator import default_params, presets
    assert set(presets.FIT_FREE) <= set(default_params)
    assert set(presets.FIT_LINEAR) | set(presets.FIT_PRIORS) <= set(presets.FIT_FREE)
    for n, (lo, hi) in presets.FIT_FREE.items():
        assert lo < presets.FIRE2CR_FIT[n] < hi, n
    assert split_params(presets.FIRE2CR_FIT)[1] == "fire2cr"
    T = presets.fit_targets()
    assert list(T) == ["smhm_z0", "smhm_z0.5", "smhm_z1", "smhm_z2", "main_sequence",
                       "gas_fraction", "mzr", "gamma", "black_hole"]
    assert sum(len(t.M_halo) for t in T.values()) == 31
    assert T["smhm_z0"].M_halo == presets.FIT_HALOS and T["smhm_z2"].z == 2.0
    assert T["main_sequence"].M_halo == (1e11, 3e11, 1e12) == T["mzr"].M_halo
    assert T["gas_fraction"].M_halo == (3e10, 1e11, 3e11, 1e12)
    assert T["black_hole"].log10_value == (6.70,) and T["black_hole"].sigma == 0.7
    assert len({t.name for t in T.values()}) == 9


@pytest.mark.slow
def test_evaluate_agrees_with_the_fit_residuals_at_the_best_offsets():
    """``evaluate`` scores a parameter set as ``fit`` would: with each target's
    offset at the minimum of its chi^2 including the offset's prior."""
    from gas_regulator import presets
    T = list(presets.fit_targets().values())
    ev = fit.evaluate(T, presets.FIRE2CR_FIT, z_start=6.0)
    assert ev["n_points"] == 31 and np.isfinite(ev["chi2"])
    sys = [t for t in T if t.sigma_sys > 0]
    offsets = np.array([ev["per_target"][t.name]["offset"] for t in sys])
    assert np.all(np.array([ev["per_target"][t.name]["offset"] for t in T
                            if t.sigma_sys == 0]) == 0.0)

    def chi2(off):
        r = np.asarray(fit.residuals(np.zeros(0), (), T, presets.FIRE2CR_FIT, 6.0,
                                     offsets=off))
        return float(np.sum(r ** 2))
    assert rel(chi2(offsets), ev["chi2"]) < 1e-8
    assert rel(sum(v["chi2"] for v in ev["per_target"].values()), ev["chi2"]) < 1e-12
    for i in range(len(sys)):           # each offset is at its minimum
        for d in (-0.02, 0.02):
            off = offsets.copy()
            off[i] += d
            assert chi2(off) > ev["chi2"]
    first = ev["per_target"][T[0].name]
    assert np.allclose(first["pulls"], first["residuals"] / T[0].sigmas)


def test_failed_halos_count_the_same_in_residuals_and_evaluate():
    """A halo whose integration failed is FAILURE_PULL sigma off in both, whatever
    the offset, and does not enter the offset."""
    T = [fit.smhm_target([1e11, 1e12]), fit.main_sequence_target([1e11, 1e12])]
    kw = dict(z_start=3.0, max_steps=5)
    ev = fit.evaluate(T, {"model": "fire2"}, **kw)
    ms = ev["per_target"][T[1].name]
    assert np.all(ms["pulls"] == fit.FAILURE_PULL) and np.all(np.isnan(ms["residuals"]))
    assert ms["offset"] == 0.0 and ev["chi2"] == 4 * fit.FAILURE_PULL ** 2
    r = np.asarray(fit.residuals(np.zeros(0), (), T, {"model": "fire2"}, offsets=[0.3], **kw))
    assert np.all(r[:4] == fit.FAILURE_PULL) and rel(r[4], 0.3 / T[1].sigma_sys) < 1e-12


def test_jacobian_fallback_is_announced_and_other_errors_propagate(monkeypatch):
    """A RuntimeError from the solver's derivative gives central differences for that
    Jacobian, with a warning; any other exception is a bug and is not swallowed."""
    T = [fit.Target("toy", "M_star", (1e11,), (10.0,), 0.1)]
    calls = {"n": 0}

    def toy_predict(M, params, z_start, z=0.0, **kw):
        calls["n"] += 1
        x = jnp.asarray(params["eta_M_norm"])
        if isinstance(x, jax.core.Tracer) and calls["fail"] == "runtime":
            raise RuntimeError("linear solver received non-finite input")
        if calls["fail"] == "key":
            raise KeyError("a programming error")
        return {"M_star": jnp.reshape(1e9 * x ** 2, (1, 1)),
                "success": jnp.ones((1, 1), dtype=bool)}

    monkeypatch.setattr(fit, "predict", toy_predict)
    calls["fail"] = "runtime"
    with pytest.warns(UserWarning, match="exact Jacobian failed"):
        out = fit.fit(T, {"eta_M_norm": (0.1, 100.0)}, {"eta_M_norm": 1.0})
    assert out.jacobian == "finite differences"
    assert rel(out.best["eta_M_norm"], np.sqrt(10.0)) < 1e-4
    calls["fail"] = None
    out = fit.fit(T, {"eta_M_norm": (0.1, 100.0)}, {"eta_M_norm": 1.0})
    assert out.jacobian == "exact" and rel(out.best["eta_M_norm"], np.sqrt(10.0)) < 1e-6
    calls["fail"] = "key"
    with pytest.raises(KeyError):
        fit.fit(T, {"eta_M_norm": (0.1, 100.0)}, {"eta_M_norm": 1.0})
