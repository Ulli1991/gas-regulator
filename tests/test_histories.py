"""Tabulated accretion histories: the solver must follow the table, reproduce the
analytic law when given its table, and run a batch of different histories."""
import numpy as np
import pytest
from conftest import GYR, M_SUN, rel, theta_of

from gas_regulator import histories, physics, run_halo_grid, run_single_halo, solve
from gas_regulator import model as model_mod
from gas_regulator.cosmology import age_of_z


def test_table_of_the_law_satisfies_the_law():
    """d ln M / dt of the tabulated law equals halo_accr_norm (M / 1e12)^a
    ((1 + z) / 3)^b per Gyr, and the table ends at the requested mass."""
    h = histories.from_law(3e11, 8.0, n=400)
    z, M = h["z"], h["M_halo"]
    assert rel(M[-1], 3e11) < 1e-9 and z[0] == 8.0 and z[-1] == 0.0
    assert np.all(np.diff(z) < 0) and np.all(np.diff(M) > 0)
    t = np.asarray(age_of_z(z))
    rate = np.gradient(np.log(M), t)[5:-5]
    theta = theta_of()
    law = (float(theta["halo_accr_norm"]) * (M / 1e12) ** float(theta["halo_accr_M_exp"])
           * ((1 + z) / 3) ** float(theta["halo_accr_z_exp"]) / GYR)[5:-5]
    assert np.max(np.abs(rate / law - 1)) < 2e-3


def test_history_arrays():
    """Rates are centred differences of ln M in cosmic time, one-sided at the ends
    and never negative; the concentration defaults to the c_NFW parameter."""
    z = np.array([4.0, 3.0, 2.0, 1.0, 0.0])
    M = np.array([1e10, 3e10, 2.5e10, 6e10, 1e11])
    z0, M0, Mi, (_, rate, c) = model_mod._history_arrays({"z": z, "M_halo": M}, theta_of())
    tt, lnM = np.asarray(age_of_z(z)), np.log(M * M_SUN)
    assert float(z0) == 4.0 and rel(float(M0), 1e11 * M_SUN) < 1e-12
    assert rel(float(Mi), 1e10 * M_SUN) < 1e-12
    assert rel(float(rate[0]), (lnM[1] - lnM[0]) / (tt[1] - tt[0])) < 1e-12
    assert rel(float(rate[2]), (lnM[3] - lnM[1]) / (tt[3] - tt[1])) < 1e-12
    assert rel(float(rate[-1]), (lnM[4] - lnM[3]) / (tt[4] - tt[3])) < 1e-12
    falling = {"z": z, "M_halo": np.array([1e10, 3e10, 2e10, 1.5e10, 1e11])}
    assert float(model_mod._history_arrays(falling, theta_of())[3][1][2]) == 0.0
    assert np.all(np.asarray(c) == float(theta_of()["c_NFW"]))
    with pytest.raises(ValueError, match="descending"):
        model_mod._history_arrays({"z": z[::-1], "M_halo": M}, theta_of())


def test_tabulated_rate_and_concentration_reach_the_fluxes():
    """The vector field takes dM/dt = M dlnM/dt and c_NFW from the table, linear in
    time between nodes, in place of the accretion law and the c_NFW parameter."""
    theta = theta_of(enable_turbulence=True, use_nfw_timescales=True)
    z = np.array([3.0, 2.0, 1.0, 0.0])
    h = {"z": z, "M_halo": np.array([2e10, 5e10, 8e10, 1e11]),
         "c_NFW": np.array([4.0, 6.0, 9.0, 12.0])}
    _, _, _, hist = model_mod._history_arrays(h, theta)
    t = 0.5 * float(age_of_z(2.0) + age_of_z(1.0))
    s0 = physics.initial_state(6e10 * M_SUN, 1.5, theta)
    keys = physics.STATE_KEYS["turb"]
    unit = {k: (1e50 if k.startswith("E_") else physics.J_UNIT if k == "J_ISM" else M_SUN)
            for k in keys}
    y = np.array([float(s0[k]) / unit[k] for k in keys])
    d = np.asarray(model_mod._vector_field(
        t, y, (theta, 1e11 * M_SUN, 1e50, hist), model="turb", use_nfw_ts=True,
        cooling="simple", cooling_table=None, tabulated=True))
    rate = 0.5 * float(hist[1][1] + hist[1][2])
    assert rel(d[keys.index("M_halo")] , 6e10 * rate) < 1e-10
    from gas_regulator.cosmology import z_of_t
    f = physics.fluxes(float(z_of_t(t)), {k: s0[k] for k in s0}, 1e11 * M_SUN, theta,
                       model="turb", use_nfw_ts=True, cooling="simple",
                       halo=(6e10 * M_SUN * rate, 7.5))
    g = physics.fluxes(float(z_of_t(t)), {k: s0[k] for k in s0}, 1e11 * M_SUN,
                       {**theta, "c_NFW": 7.5}, model="turb", use_nfw_ts=True,
                       cooling="simple")
    assert rel(float(f["t_ff"]), float(g["t_ff"])) < 1e-12
    assert rel(float(f["dM_halo"]), 6e10 * M_SUN * rate) < 1e-12


def test_scatter_keeps_the_final_mass_and_changes_the_path():
    h = histories.sample_histories(1e11, 6.0, n_halo=6, sigma=0.5, seed=3)
    assert h["M_halo"].shape == (6, 200)
    assert np.max(np.abs(h["M_halo"][:, -1] / 1e11 - 1)) < 1e-8
    assert np.std(np.log(h["M_halo"][:, 0])) > 0.05
    same = histories.sample_histories(1e11, 6.0, n_halo=2, sigma=0.0)
    assert np.allclose(same["M_halo"][0], same["M_halo"][1])


@pytest.mark.slow
@pytest.mark.parametrize("flags", [{"model": "baseline"}, {"model": "fire2"}])
def test_table_of_the_law_reproduces_the_run(flags):
    a = run_single_halo(1e11, 6.0, params=flags, n_save=5)
    b = run_single_halo(history=histories.from_law(1e11, 6.0, params=flags), params=flags,
                        n_save=5)
    assert rel(b["M_halo"][-1], 1e11) < 1e-4
    for k in ("M_star", "M_ISM", "M_CGM"):
        assert rel(b[k][-1], a[k][-1]) < 3e-3, k


@pytest.mark.slow
def test_batch_of_histories_and_gradient():
    """Different histories in one batched solve, each ending at its table's mass;
    the solve stays differentiable with a history."""
    import jax
    h = histories.sample_histories(1e11, 6.0, n_halo=3, sigma=0.5, seed=5)
    g = run_halo_grid(history=h, params={"model": "fire2"})
    assert np.all(g["success"]) and np.max(np.abs(g["M_halo"][:, -1] / 1e11 - 1)) < 1e-3
    assert np.std(np.log(g["M_star"][:, -1])) > 0.01
    one = {"z": h["z"], "M_halo": h["M_halo"][0]}

    def lnM(x):
        return jax.numpy.log(solve(history=one, params={"model": "fire2",
                                                        "fire_vB_scale": x},
                                   n_save=2)["M_star"][-1])
    grad = float(jax.grad(lnM)(1.0))
    fd = float(lnM(1.01) - lnM(0.99)) / 0.02
    assert np.isfinite(grad) and rel(grad, fd) < 0.05
