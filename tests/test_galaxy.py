"""The three one-zone additions shared by every model: the size of the gas disc
from the angular momentum of the ISM, winds that leave the halo without heating
the CGM, and a central black hole fed by the cooling flow."""
import numpy as np
import pytest
from conftest import K_B, M_P, M_SUN, MU, PC, G, random_state, rel, restrict, theta_of, virial

from gas_regulator import fire2, physics, run_single_halo
from gas_regulator.parameters import split_params

RNG = np.random.default_rng(47)
KPC = 1e3 * PC
C = 2.998e10
FLAGS = {"baseline": {"model": "baseline"}, "hybrid": {"model": "hybrid"},
         "turb": {"enable_turbulence": True},
         "turbcr": {"enable_turbulence": True, "enable_cosmic_rays": True},
         "fire2": {"model": "fire2"},
         "fire2cr": {"model": "fire2", "enable_cosmic_rays": True}}
ON = dict(wind_escape=0.8, wind_escape_slope=3.0, f_BH=2e-3, M_halo_BH=3e11 * M_SUN,
          BH_switch_slope=1.5, eps_r=0.08, eps_AGN=4e-3, f_CR_AGN=0.25, eta_Z=0.3)
MODELS = tuple(FLAGS)


def evaluate(model, z, s, **params):
    theta = split_params({**FLAGS[model], **params})[0]
    fn = fire2.fluxes if model.startswith("fire2") else physics.fluxes
    f = fn(z, s, s["M_halo"], theta, model=model, cooling="simple")
    f = {k: float(v) for k, v in f.items()}
    d = {k: float(v) for k, v in physics.derivatives(f, theta, model).items()}
    return f, d, theta


def draws(model, n=8, hot=None):
    for _ in range(n):
        z, s = random_state(RNG, hot=hot)
        yield z, restrict(s, model)


# ------------------------------------------------------------------ gas disc
@pytest.mark.parametrize("model", MODELS)
def test_disc_size_follows_the_angular_momentum_of_the_ism(model):
    """j_halo = sqrt(2) lambda V_vir r_vir (Mo, Mao & White 1998); an exponential disc
    on a flat rotation curve has r_d = j / (2 V_vir) and half its mass inside
    1.678 r_d; Sigma_gas is the mean surface density inside that radius."""
    for z, s in draws(model, 5):
        f, _, _ = evaluate(model, z, s, lambda_spin=0.05)
        R = f["r_vir"]                      # fire2 uses its own virial definition
        V = np.sqrt(G * s["M_halo"] / R)
        assert rel(f["j_halo"], np.sqrt(2) * 0.05 * V * R) < 1e-12
        j = s["J_ISM"] / s["M_ISM"]
        assert rel(f["r_disc"], 1.678 * j / (2 * V)) < 1e-12
        assert rel(f["Sigma_gas"], 0.5 * s["M_ISM"] / (np.pi * f["r_disc"] ** 2)) < 1e-12
        # in step with the halo: r_d = lambda r_vir / sqrt(2)
        f, _, _ = evaluate(model, z, dict(s, J_ISM=s["M_ISM"] * f["j_halo"]),
                           lambda_spin=0.05)
        assert rel(f["r_disc"], 1.678 * 0.05 * R / np.sqrt(2)) < 1e-12


def test_half_mass_radius_of_an_exponential_disc():
    x = 1.678
    assert abs(1 - (1 + x) * np.exp(-x) - 0.5) < 2e-4


@pytest.mark.parametrize("model", MODELS)
def test_angular_momentum_budget(model):
    """Inflow brings the halo's j; stars, winds and the black hole remove gas at the
    disc's j; fountain gas returns at the disc's j."""
    for z, s0 in draws(model, 6):
        s = dict(s0, M_fount=0.3 * s0["M_ISM"])
        f, d, theta = evaluate(model, z, s, f_fountain=0.3, **ON)
        j = s["J_ISM"] / s["M_ISM"]
        gain = f["j_halo"] * (f["dM_cool"] - f["dM_BH_acc"])
        loss = j * ((1 - theta["f_rec"]) * f["dM_SFR"] + f["dM_wind"] - f["dM_fount_ret"])
        assert abs(d["J_ISM"] - (gain - loss)) < 1e-11 * (gain + abs(loss))
        # a disc already at the halo's j keeps it while only gaining and losing mass
        s_eq = dict(s, J_ISM=s["M_ISM"] * f["j_halo"])
        f, d, _ = evaluate(model, z, s_eq, f_fountain=0.3, **ON)
        assert abs(d["J_ISM"] - f["j_halo"] * d["M_ISM"]) < 1e-10 * f["j_halo"] * (
            f["dM_cool"] + f["dM_wind"])


def test_initial_disc_carries_the_halo_spin():
    theta = theta_of(lambda_spin=0.04)
    M, z = 1e11 * M_SUN, 4.0
    s = physics.initial_state(M, z, theta)
    R, _ = virial(M, z)
    assert rel(float(s["J_ISM"] / s["M_ISM"]), np.sqrt(2 * G * M * R) * 0.04) < 1e-12
    assert float(s["M_BH"]) == 0.0


# ------------------------------------------------------------------ wind escape
@pytest.mark.parametrize("model", MODELS)
def test_wind_escape_follows_the_termination_shock(model):
    """r_ts^2 = pdot / (4 pi P_CGM) with pdot = sqrt(2 Mdot Edot) of the wind that
    would reach the CGM and P_CGM = n k T_CGM + ((2/3) E_kin + E_CR / 3) / V, with
    the gas temperature the model itself reports. The share
    w x^n / (1 + x^n), x = r_ts / r_vir, leaves with its mass, metals and energy."""
    seen = []
    for z, s in draws(model, 8):
        off, _, _ = evaluate(model, z, s, eta_Z=0.3)
        f, _, _ = evaluate(model, z, s, **ON)
        R = f["r_vir"]
        dM = off["dM_wind"]
        dE = off["dE_wind_th"] + off["dE_wind_kin"]
        V = 4 / 3 * np.pi * R ** 3
        mu = 0.59 * M_P if model.startswith("fire2") else MU
        P = (s["M_CGM"] / mu * K_B * f["T_CGM"] + (2 / 3) * s["E_kin"] + s["E_CR"] / 3) / V
        r_ts = np.sqrt(np.sqrt(2 * dM * dE) / (4 * np.pi * P))
        assert rel(f["r_ts"], r_ts) < 1e-9
        x = r_ts / R
        share = 0.8 * x ** 3 / (1 + x ** 3)
        assert rel(f["f_wind_escape"], share) < 1e-9
        assert rel(f["dM_wind_esc"], share * dM) < 1e-9
        assert rel(f["dE_wind_th"] + f["dE_wind_kin"], (1 - share) * dE) < 1e-9
        assert rel(f["dE_wind_esc"], share * dE) < 1e-9
        metals = off["dMZ_wind"] + (0.0 if model.startswith("fire2") else off["dMZ_yield_CGM"])
        assert rel(f["dMZ_wind_esc"], share * metals) < 1e-9
        seen.append(share)
    assert max(seen) > 1.2 * min(seen), "draws must span different escape shares"


def test_wind_escape_limits():
    """A wind far weaker than the CGM pressure is stopped inside the halo; one far
    stronger leaves at the full share."""
    z, s = random_state(RNG)
    R, _ = virial(s["M_halo"], z)
    theta = theta_of(wind_escape=0.7)
    PV = (2 / 3) * (s["E_th"] + s["E_kin"]) + s["E_CR"] / 3
    for x, want in ((0.05, 0.0), (1.0, 0.35), (30.0, 0.7)):
        pdot = x ** 2 * 3 * PV / R
        esc = physics.wind_escape_terms(PV, pdot, 0.0, 0.5 * pdot, R, theta)
        assert abs(float(esc["f_wind_escape"]) - want) < 1e-4
        assert rel(float(esc["r_ts"]), x * R) < 1e-9


# ------------------------------------------------------------------ black hole
@pytest.mark.parametrize("model", MODELS)
def test_black_hole_accretion_and_heating(model):
    """Mdot_acc = f_BH S Mdot_cool, S = 1 / (1 + (M_sw / M_halo)^k); the hole keeps
    (1 - eps_r) of it; eps_AGN Mdot_acc c^2 goes to the CGM, the share f_CR_AGN as
    cosmic rays in the model that has them."""
    for z, s in draws(model, 6):
        _, d0, _ = evaluate(model, z, s, eta_Z=0.3)
        f, d, _ = evaluate(model, z, s, **{**ON, "wind_escape": 0.0})
        S = 1 / (1 + (3e11 * M_SUN / s["M_halo"]) ** 1.5)
        acc = 2e-3 * S * f["dM_cool"]
        assert rel(f["dM_BH_acc"], acc) < 1e-12
        assert rel(d["M_BH"], 0.92 * acc) < 1e-12
        assert abs(d["M_ISM"] - (d0["M_ISM"] - acc)) < 1e-10 * f["dM_cool"]
        L = 4e-3 * acc * C ** 2
        f_cr = 0.25 if model in ("turbcr", "fire2cr") else 0.0
        assert rel(f["dE_AGN_th"], (1 - f_cr) * L) < 1e-12
        assert abs(f["dE_AGN_CR"] - f_cr * L) <= 1e-12 * L
        assert abs(d["E_th"] - d0["E_th"] - (1 - f_cr) * L) < 1e-9 * (L + abs(d0["E_th"]))
        assert abs(d["E_CR"] - d0["E_CR"] - f_cr * L) < 1e-9 * (L + abs(d0["E_CR"]))
        assert rel(f["dMZ_BH_acc"], s["M_Z_CGM"] / s["M_CGM"] * acc) < 1e-12


def test_black_hole_switch():
    theta = theta_of(f_BH=1e-3)
    acc = [float(physics.agn_terms(M * M_SUN, 1.0, 0.0, theta, False)["dM_BH_acc"])
           for M in (1e10, 1e12, 1e14)]
    assert rel(acc[1], 0.5e-3) < 1e-12 and acc[0] < 1.1e-7 and rel(acc[2], 1e-3) < 2e-4


# ------------------------------------------------------------------ budgets
@pytest.mark.parametrize("model", MODELS)
def test_budgets_close_with_everything_on(model):
    """Baryons: CGM + ISM + stars + fountain + black hole change by inflow minus
    halo outflow, escaped wind and the mass radiated by the hole. Metals likewise.
    Wind energy reaching the CGM plus the escaped part is what was launched."""
    for z, s0 in draws(model, 6):
        s = dict(s0, M_fount=0.2 * s0["M_ISM"])
        f, d, _ = evaluate(model, z, s, f_fountain=0.2, **ON)
        total = d["M_CGM"] + d["M_ISM"] + d["M_star"] + d["M_fount"] + d["M_BH"]
        want = f["dM_in"] - f["dM_out"] - f["dM_wind_esc"] - 0.08 * f["dM_BH_acc"]
        assert abs(total - want) < 1e-10 * (f["dM_in"] + f["dM_out"] + f["dM_wind"])
        if model != "baseline":
            metals = (d["M_Z_CGM"] + d["M_Z_ISM"] + d["M_Z_fount"] + f["dMZ_locked"])
            made = f["dMZ_yield_CGM"] + f["dMZ_yield_ISM"]
            want = f["dMZ_in"] + made - f["dMZ_out"] - f["dMZ_wind_esc"] - f["dMZ_BH_acc"]
            assert abs(metals - want) < 1e-10 * (f["dMZ_in"] + made + f["dMZ_out"])
        off, _, _ = evaluate(model, z, s, f_fountain=0.2, **{**ON, "wind_escape": 0.0})
        launched = off["dE_wind_th"] + off["dE_wind_kin"]
        assert rel(f["dE_wind_th"] + f["dE_wind_kin"] + f["dE_wind_esc"], launched) < 1e-10


@pytest.mark.parametrize("model", MODELS)
def test_off_by_default(model):
    for z, s in draws(model, 3):
        f, d, theta = evaluate(model, z, s)
        assert theta["wind_escape"] == 0.0 and theta["f_BH"] == 0.0
        assert f["dM_wind_esc"] == 0.0 and f["dE_wind_esc"] == 0.0
        assert f["dM_BH_acc"] == 0.0 and d["M_BH"] == 0.0 and f["dE_AGN_th"] == 0.0


@pytest.mark.slow
@pytest.mark.parametrize("model", ["hybrid", "turbcr", "fire2", "fire2cr"])
def test_integrated_run(model):
    """A 1e12 Msun halo with wind escape and a black hole: baryons are conserved
    over the run, the hole grows, and the gas disc ends at a few kpc."""
    params = {**FLAGS[model], "wind_escape": 1.0, "f_BH": 1e-4}
    r = run_single_halo(1e12, 6.0, params=params, n_save=200, rtol=1e-8, atol=1e-8)
    theta = split_params(params)[0]
    fn = fire2.fluxes if model.startswith("fire2") else physics.fluxes
    t = r["time"] * 3.156e16
    rows = []
    for i in range(len(t)):
        s = {k: r.get(k, np.zeros_like(t))[i] * M_SUN for k in (
            "M_halo", "M_CGM", "M_ISM", "M_star", "M_Z_CGM", "M_Z_ISM", "M_fount",
            "M_Z_fount", "M_BH")}
        s.update(E_th=r.get("E_th", r["E_CGM"])[i], E_kin=r.get("E_kin", 0 * t)[i],
                 E_CR=r.get("E_CR", 0 * t)[i])
        s["J_ISM"] = r["J_ISM"][i] * M_SUN * KPC * 1e5
        f = fn(r["redshift"][i], s, 1e12 * M_SUN, theta, model=model,
               cooling_table=r["cooling_table"])
        rows.append({k: float(f[k]) for k in ("dM_in", "dM_out", "dM_wind_esc",
                                              "dM_BH_acc", "r_disc")})
    f = {k: np.array([x[k] for x in rows]) for k in rows[0]}
    net = np.trapezoid(f["dM_in"] - f["dM_out"] - f["dM_wind_esc"]
                       - theta["eps_r"] * f["dM_BH_acc"], t) / M_SUN
    total = r["M_CGM"] + r["M_ISM"] + r["M_star"] + r["M_fount"] + r["M_BH"]
    assert abs(total[-1] - total[0] - net) < 2e-3 * total[-1]
    assert r["M_BH"][-1] > 1e5 and np.all(np.diff(r["M_BH"]) >= 0)
    assert 1.0 < f["r_disc"][-1] / KPC < 30.0
