"""The fountain: a share of the wind mass that returns to the ISM without joining
the CGM. Off by default; with it on, every model still closes its budgets."""
import numpy as np
import pytest
from conftest import (
    FIDUCIAL,
    GYR,
    M_SUN,
    MODEL_FLAGS,
    MODELS,
    G,
    random_state,
    rel,
    restrict,
    theta_of,
    virial,
    with_fountain,
)

from gas_regulator import fire2, physics, run_single_halo

RNG = np.random.default_rng(23)
E_SN = 1e51 / (100 * M_SUN)
ALL = (*MODELS, "fire2")
ON = dict(f_fountain=0.3, f_fountain_wind=0.6, tau_fountain=0.4, fountain_energy_share=0.7)


def evaluate(model, z, s, theta, M0=None):
    fn = fire2.fluxes if model == "fire2" else physics.fluxes
    f = fn(z, s, s["M_halo"] if M0 is None else M0, theta, model=model, cooling="simple")
    f = {k: float(v) for k, v in f.items()}
    return f, {k: float(v) for k, v in physics.derivatives(f, theta, model).items()}


def draws(model, n=8):
    for _ in range(n):
        z, s = random_state(RNG)
        yield z, with_fountain(restrict(s, model), RNG, model)


def theta_for(model, **over):
    return theta_of(**({"model": "fire2"} if model == "fire2" else {}), **over)


@pytest.mark.parametrize("model", ALL)
def test_fountain_is_off_by_default(model):
    theta = theta_for(model)
    assert theta["f_fountain"] == 0.0 and theta["f_fountain_wind"] == 0.0
    for z, s in draws(model, 3):
        s["M_fount"] = s["M_Z_fount"] = 0.0
        f, d = evaluate(model, z, s, theta)
        assert f["dM_fount_in"] == 0.0 and d["M_fount"] == 0.0 and d["M_Z_fount"] == 0.0
        assert f["wind_energy_factor"] == 1.0


@pytest.mark.parametrize("model", ALL)
def test_share_and_return_time(model):
    """share = f + w (1 - f) / (1 + (x / x_half)^slope) with x = v_B / V_vir, and the
    gas returns after tau r_vir / V_vir."""
    theta = theta_for(model, **ON, fountain_x_half=3.0, fountain_slope=2.0)
    for z, s in draws(model):
        f, _ = evaluate(model, z, s, theta)
        r_vir, _ = virial(s["M_halo"], z)
        v_vir = np.sqrt(G * s["M_halo"] / r_vir)
        v_B = np.sqrt(f["eta_E"] * E_SN / f["eta_M"])
        share = 0.3 + 0.6 * 0.7 / (1 + (v_B / v_vir / 3.0) ** 2.0)
        assert rel(f["f_fountain"], share) < 1e-10
        assert rel(f["dM_fount_in"], share * f["dM_wind"]) < 1e-10
        assert rel(f["dMZ_fount_in"], share * f["dMZ_wind"]) < 1e-10 or f["dMZ_wind"] == 0
        t_ret = 0.4 * r_vir / v_vir
        assert rel(f["dM_fount_ret"], s["M_fount"] / t_ret) < 1e-10
        assert rel(f["dMZ_fount_ret"], s["M_Z_fount"] / t_ret) < 1e-10 or model == "baseline"
        assert rel(f["wind_energy_factor"], 1 - 0.7 * share) < 1e-10


def test_wind_term_follows_the_wind_grid_fit():
    """Slow winds fall back, fast winds escape, half at v_B = 4.68 V_vir."""
    z, s = random_state(RNG)
    s = restrict(s, "hybrid")
    r_vir, _ = virial(s["M_halo"], z)
    v_vir = np.sqrt(G * s["M_halo"] / r_vir)
    theta = theta_of(f_fountain_wind=1.0)
    share = [float(physics.fountain_terms(s, 1.0, 0.0, x * v_vir, s["M_halo"], r_vir,
                                          theta)["f_fountain"]) for x in (1.0, 4.68, 30.0)]
    assert share[0] > 0.97 and rel(share[1], 0.5) < 1e-10 and share[2] < 0.02


@pytest.mark.parametrize("model", ALL)
def test_budgets_close_with_the_fountain(model):
    """Baryons: CGM + ISM + stars + fountain change by inflow minus halo outflow.
    The fountain takes its mass and metals from the wind and gives them to the ISM.
    The CGM receives the wind energy reduced by the share lost with that gas."""
    theta = theta_for(model, **ON, eta_M_norm=0.8, eta_E_A=0.3)
    for z, s in draws(model):
        f, d = evaluate(model, z, s, theta)
        total = d["M_CGM"] + d["M_ISM"] + d["M_star"] + d["M_fount"]
        assert rel(total, f["dM_in"] - f["dM_out"]) < 1e-10
        assert rel(d["M_fount"], f["dM_fount_in"] - f["dM_fount_ret"]) < 1e-12
        cgm = f["dM_in"] - f["dM_cool"] + f["dM_wind"] - f["dM_fount_in"] - f["dM_out"]
        assert abs(d["M_CGM"] - cgm) < 1e-10 * (f["dM_in"] + f["dM_cool"] + f["dM_wind"])
        ism = (f["dM_cool"] - 0.6 * f["dM_SFR"] - f["dM_wind"] + f["dM_fount_ret"])
        assert abs(d["M_ISM"] - ism) < 1e-10 * (f["dM_cool"] + f["dM_wind"]
                                                + f["dM_fount_ret"])
        if model != "baseline":
            metals = d["M_Z_CGM"] + d["M_Z_ISM"] + d["M_Z_fount"] + f["dMZ_locked"]
            made = f["dMZ_yield_CGM"] + f["dMZ_yield_ISM"]
            assert abs(metals - (f["dMZ_in"] + made - f["dMZ_out"])) < 1e-10 * (
                made + f["dMZ_in"] + f["dMZ_out"] + f["dMZ_cool"])
        if model == "fire2":
            v_B2 = f["eta_E"] * E_SN / f["eta_M"]
            wind = f["dM_wind"] * v_B2
        else:
            wind = f["eta_E"] * E_SN * f["dM_SFR"]
        assert rel(f["dE_wind_th"] + f["dE_wind_kin"],
                   (1 - 0.7 * f["f_fountain"]) * wind) < 1e-10


@pytest.mark.slow
@pytest.mark.parametrize("model", ["hybrid", "fire2"])
def test_integrated_run_with_a_fountain(model):
    """Over a run the baryons are conserved with the fountain included, and for a
    constant share the reservoir holds about share x wind rate x return time."""
    flags = {"model": "fire2"} if model == "fire2" else {**FIDUCIAL, **MODEL_FLAGS[model]}
    params = {**flags, "f_fountain": 0.5, "tau_fountain": 0.3}
    r = run_single_halo(1e11, 6.0, params=params, n_save=200, rtol=1e-8, atol=1e-8)
    off = run_single_halo(1e11, 6.0, params=flags, n_save=200, rtol=1e-8, atol=1e-8)
    assert np.all(r["M_fount"] >= 0) and r["M_fount"][-1] > 0
    assert np.all(off["M_fount"] == 0)
    theta = theta_for(model, **{k: v for k, v in params.items() if k != "model"})
    t = r["time"] * GYR
    rates = []
    for i in range(len(t)):
        s = {k: r[k][i] * M_SUN for k in ("M_halo", "M_CGM", "M_ISM", "M_star", "M_Z_CGM",
                                            "M_Z_ISM", "M_fount", "M_Z_fount")}
        s.update(E_th=r["E_th"][i] if "E_th" in r else r["E_CGM"][i],
                 E_kin=r["E_kin"][i] if "E_kin" in r else 0.0, E_CR=0.0)
        rates.append(evaluate(model, r["redshift"][i], s, theta, 1e11 * M_SUN)[0])
    f = {k: np.array([x[k] for x in rates]) for k in rates[0]}
    baryons = (r["M_CGM"] + r["M_ISM"] + r["M_star"] + r["M_fount"]) * M_SUN
    gained = np.trapezoid(f["dM_in"] - f["dM_out"], t)
    assert abs(baryons[-1] - baryons[0] - gained) < 2e-3 * np.trapezoid(f["dM_in"], t)
    # quasi-steady reservoir at late times
    want = 0.5 * f["dM_wind"][-1] * f["t_fountain"][-1] / M_SUN
    assert rel(r["M_fount"][-1], want) < 0.3
