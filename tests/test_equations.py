"""The right-hand side against the model's balance laws, written out here
independently of the code.

With SFR = M_ISM / t_dep, e_vir = k T_vir / mu = G M_halo / (2 r_vir), and the
SN energy per unit mass of stars e_SN:

    baryons   d(M_CGM + M_ISM + M_star)/dt = f_b f_prevent Mdot_halo - Mdot_out
    metals    d(M_Z,CGM + M_Z,ISM)/dt      = Z_IGM Mdot_in + y_SN SFR
                                             - (1 - f_rec) Z_ISM SFR - Z_CGM Mdot_out
    energy    d(E_th + E_kin + E_CR)/dt    = e_vir Mdot_in + (eta_E + eta_CR) e_SN SFR
                                             - Edot_cool - Edot_out - (CR escape and
                                               radiated collisional losses)
    outflow   Mdot_out / M_CGM = Edot_out / E_total  (it leaves at the mean specific energy)

The code may assemble these in any form; the tests check that its derivatives
satisfy them, and each closure against its definition.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import (
    GYR,
    K_B,
    M_SUN,
    MODELS,
    MU,
    MU_H,
    YR,
    G,
    random_state,
    rel,
    restrict,
    theta_of,
    virial,
)
from scipy.integrate import quad

from gas_regulator import model as model_mod
from gas_regulator import physics as P
from gas_regulator.parameters import split_params

RNG = np.random.default_rng(1)
E_SN = 1e51 / (100 * M_SUN)
CASES = [(m, ts) for m in MODELS for ts in (False, True)]


def evaluate(model, z, s, M0, theta, use_ts=False, cooling="simple"):
    f = P.fluxes(z, s, M0, theta, model=model, use_nfw_ts=use_ts, cooling=cooling)
    f = {k: float(v) for k, v in f.items()}
    d = {k: float(v) for k, v in P.derivatives(f, theta, model).items()}
    return f, d


def draws(model, n=12, hot=None):
    for _ in range(n):
        z, s = random_state(RNG, hot=hot)
        yield z, restrict(s, model), s["M_halo"] * RNG.uniform(1.0, 5.0)


@pytest.mark.parametrize("model,use_ts", CASES)
@pytest.mark.parametrize("cooling", ["simple", "wiersma"])
def test_baryons_metals_and_energy_balance(model, use_ts, cooling):
    theta = theta_of(eta_M_norm=0.7, eta_E_A=0.2, eta_E_gamma=0.3, eta_Z=0.35)
    for z, s, M0 in draws(model):
        f, d = evaluate(model, z, s, M0, theta, use_ts, cooling)
        _, e_vir = virial(s["M_halo"], z)
        sfr = f["dM_SFR"]
        Z_CGM, Z_ISM = s["M_Z_CGM"] / s["M_CGM"], s["M_Z_ISM"] / s["M_ISM"]
        mdot_in = theta["f_b"] * f["f_prevent"] * f["dM_halo"]

        baryons = mdot_in - f["dM_out"]
        assert rel(d["M_CGM"] + d["M_ISM"] + d["M_star"], baryons) < 1e-11

        if model == "baseline":    # Carr+23 Eq. 20: the CGM is the only metal reservoir
            metals = (theta["Z_IGM"] * mdot_in + theta["eta_Z"] * theta["y_SN"] * sfr
                      - Z_CGM * (f["dM_cool"] + f["dM_out"]))
            assert d["M_Z_ISM"] == 0.0
        else:
            metals = (theta["Z_IGM"] * mdot_in + theta["y_SN"] * sfr
                      - (1 - theta["f_rec"]) * Z_ISM * sfr - Z_CGM * f["dM_out"])
        assert rel(d["M_Z_CGM"] + d["M_Z_ISM"], metals) < 1e-10

        # the CR share that escapes the galaxy; see test_cosmic_rays.py
        eta_CR = theta["eta_CR"] * (1 - f["f_cal"]) if model == "turbcr" else 0.0
        dE_out = f["dE_out_th"] + f["dE_out_kin"] + f["dE_out_CR"]
        # CR losses that leave the CGM; each is checked in test_cosmic_rays.py
        cr_lost = (f["dE_CR_diff"] + f["dE_CR_stream"] + f["dE_CR_coll"] - f["dE_CR_coll_heat"])
        energy = (e_vir * mdot_in + (f["eta_E"] + eta_CR) * E_SN * sfr - f["dE_cool"]
                  - dE_out - cr_lost)
        scale = e_vir * mdot_in + f["dE_cool"] + dE_out
        assert abs(d["E_th"] + d["E_kin"] + d["E_CR"] - energy) < 1e-11 * scale


@pytest.mark.parametrize("model", MODELS)
def test_each_reservoir_exchanges_what_the_other_receives(model):
    """Stars lock (1 - f_rec) of the SFR, the wind moves eta_M SFR from ISM to CGM,
    the cooling flow moves M_CGM / (t_cool + t_ff) from CGM to ISM."""
    theta = theta_of(eta_M_norm=2.0, eta_M_beta=0.4)
    for z, s, M0 in draws(model):
        f, d = evaluate(model, z, s, M0, theta)
        eta_M = 2.0 * (M0 / (1e12 * M_SUN)) ** -0.4
        t_dep = (theta["t_dep_norm"] * YR * max(s["M_star"] / M_SUN, 5e7) ** -0.37
                 * (1 + z) ** -1.5)
        sfr = s["M_ISM"] / t_dep
        mdot_cool = s["M_CGM"] / (s["E_th"] / f["dE_cool"] + f["t_ff"])
        assert rel(f["dM_SFR"], sfr) < 1e-12
        assert rel(d["M_star"], 0.6 * sfr) < 1e-12
        assert rel(f["dM_wind"], eta_M * sfr) < 1e-12
        assert rel(f["dM_cool"], mdot_cool) < 1e-12
        assert rel(d["M_ISM"], mdot_cool - 0.6 * sfr - eta_M * sfr) < 1e-10
        assert d["M_halo"] == f["dM_halo"]


def test_baseline_metals_follow_carr_eq_20():
    """Mdot_Z,CGM = eta_Z y_SN SFR + Z_IGM Mdot_in - Z_CGM (Mdot_cool + Mdot_out), with
    y_SN = 0.02 by default, no ISM metal reservoir and no metals carried by the wind."""
    assert theta_of()["y_SN"] == 0.02
    assert "M_Z_ISM" not in P.STATE_KEYS["baseline"]
    theta = theta_of(eta_Z=0.2, eta_M_norm=3.0)
    for z, s, M0 in draws("baseline"):
        f, d = evaluate("baseline", z, s, M0, theta)
        Z_CGM = s["M_Z_CGM"] / s["M_CGM"]
        want = (0.2 * 0.02 * f["dM_SFR"] + 0.01 * 0.0134 * f["dM_in"]
                - Z_CGM * (f["dM_cool"] + f["dM_out"]))
        scale = Z_CGM * f["dM_cool"] + 0.02 * f["dM_SFR"]
        assert abs(d["M_Z_CGM"] - want) < 1e-11 * scale
        assert f["dMZ_wind"] == 0.0 and f["dMZ_yield_ISM"] == 0.0


@pytest.mark.parametrize("model", [m for m in MODELS if m != "baseline"])
def test_metal_fluxes_carry_the_metallicity_of_their_source(model):
    theta = theta_of(eta_Z=0.3)
    for z, s, M0 in draws(model):
        f, d = evaluate(model, z, s, M0, theta)
        Z_CGM, Z_ISM = s["M_Z_CGM"] / s["M_CGM"], s["M_Z_ISM"] / s["M_ISM"]
        sfr = f["dM_SFR"]
        cgm = (theta["Z_IGM"] * f["dM_in"] + 0.3 * theta["y_SN"] * sfr
               + Z_ISM * f["dM_wind"] - Z_CGM * (f["dM_cool"] + f["dM_out"]))
        ism = (Z_CGM * f["dM_cool"] + 0.7 * theta["y_SN"] * sfr
               - Z_ISM * (0.6 * sfr + f["dM_wind"]))
        scale = Z_CGM * f["dM_cool"] + theta["y_SN"] * sfr
        assert abs(d["M_Z_CGM"] - cgm) < 1e-11 * scale
        assert abs(d["M_Z_ISM"] - ism) < 1e-11 * scale


@pytest.mark.parametrize("model", ["turb", "turbcr"])
def test_dissipation_moves_kinetic_energy_to_heat(model):
    """Edot_diss = E_kin v_turb / R_turb with v_turb = sqrt(2 E_kin / M_CGM); it
    leaves E_kin and enters E_th, and the wind and accretion energy split by
    f_thermal_wind and f_thermal_accretion."""
    theta = theta_of(f_thermal_wind=0.7, f_thermal_accretion=0.2, R_turb_fraction=0.4)
    for z, s, M0 in draws(model):
        f, d = evaluate(model, z, s, M0, theta)
        r_vir, e_vir = virial(s["M_halo"], z)
        v_turb = np.sqrt(2 * s["E_kin"] / s["M_CGM"])
        diss = s["E_kin"] * v_turb / (0.4 * r_vir)
        assert rel(f["dE_diss"], diss) < 1e-9
        wind = f["eta_E"] * E_SN * f["dM_SFR"]
        acc = e_vir * f["dM_in"]
        E_total = s["E_th"] + s["E_kin"] + s["E_CR"]
        dE_out = f["dE_out_th"] + f["dE_out_kin"] + f["dE_out_CR"]
        kin = (0.8 * acc + 0.3 * wind - diss - s["E_kin"] / E_total * dE_out)
        th = (0.2 * acc + 0.7 * wind + diss - f["dE_cool"] - s["E_th"] / E_total * dE_out
              + f["dE_CR_heat"] + f["dE_CR_coll_heat"])
        scale = acc + wind + diss + f["dE_cool"] + dE_out
        assert abs(d["E_kin"] - kin) < 1e-11 * scale
        assert abs(d["E_th"] - th) < 1e-11 * scale


def test_carr_model_has_no_kinetic_or_cosmic_ray_terms():
    theta = theta_of()
    for z, s, M0 in draws("hybrid"):
        f, d = evaluate("hybrid", z, s, M0, theta)
        assert d["E_kin"] == 0.0 and d["E_CR"] == 0.0
        assert f["dE_diss"] == 0.0 and f["dE_wind_CR"] == 0.0


@pytest.mark.parametrize("model", MODELS)
def test_overpressure_outflow_and_preventive_feedback(model):
    """With E_eff = E_th + E_kin + E_CR / 2 the gas leaves at Mdot_out / M_CGM =
    max(1 - e_vir M_CGM / E_eff, 0) c_s / r_vir, c_s^2 = 5 k T / (3 mu), and carries
    the mean specific energy E_total / M_CGM;
    f_prevent = min(alpha e_vir f_b Mdot_halo / Edot_out, 1) uses the unsuppressed
    inflow."""
    theta = theta_of(alpha_prevent=1.5)
    seen = set()
    for hot in (True, False):
        for z, s, M0 in draws(model, hot=hot):
            f, _ = evaluate(model, z, s, M0, theta)
            r_vir, e_vir = virial(s["M_halo"], z)
            E_total = s["E_th"] + s["E_kin"] + s["E_CR"]
            c_s = np.sqrt(5 / 3 * s["E_th"] / s["M_CGM"])
            E_eff = E_total - 0.5 * s["E_CR"]
            mdot_out = max(1 - e_vir * s["M_CGM"] / E_eff, 0.0) * c_s / r_vir * s["M_CGM"]
            assert abs(f["dM_out"] - mdot_out) <= 1e-12 * mdot_out
            dE_out = mdot_out * E_total / s["M_CGM"]
            got = f["dE_out_th"] + f["dE_out_kin"] + f["dE_out_CR"]
            assert abs(got - dE_out) <= 1e-12 * max(dE_out, got)
            if model != "turbcr":       # with CRs counted half, a draw can change side
                assert (dE_out > 0) == hot
            venting = dE_out > 0
            assert (abs(f["dM_out"] * E_total - dE_out * s["M_CGM"])
                    <= 1e-12 * dE_out * s["M_CGM"])
            free = e_vir * theta["f_b"] * f["dM_halo"]
            want = min(1.5 * free / dE_out, 1.0) if venting else 1.0
            assert rel(f["f_prevent"], want) < 1e-12
            assert rel(f["dM_in"], theta["f_b"] * want * f["dM_halo"]) < 1e-12
            seen.add(want < 1.0)
    assert seen == {True, False}, "draws must cover suppressed and free accretion"


def test_halo_and_virial_closures():
    theta = theta_of()
    for z, s, _ in draws("hybrid"):
        M = s["M_halo"]
        r_vir, e_vir = virial(M, z)
        assert rel(float(P.r_vir(M, z, theta)), r_vir) < 1e-12
        assert rel(float(P.T_vir(M, r_vir)), MU * e_vir / K_B) < 1e-12
        # mean density inside r_vir is 200 rho_crit; t_ff = sqrt(3 pi / (32 G rho))
        rho = M / (4 / 3 * np.pi * r_vir ** 3)
        assert rel(float(P.t_ff(M, r_vir)), np.sqrt(3 * np.pi / (32 * G * rho))) < 1e-12
        mdot = 0.47 / GYR * M * (M / (1e12 * M_SUN)) ** 0.15 * ((1 + z) / 3) ** 2.25
        assert rel(float(P.halo_accretion(M, z, theta)), mdot) < 1e-12
    # Dekel+09: a 1e12 Msun halo at z = 2 grows by 0.47 of its mass per Gyr
    got = float(P.halo_accretion(1e12 * M_SUN, 2.0, theta)) * GYR / M_SUN
    assert rel(got, 0.47e12) < 1e-12


def test_nfw_vmax_is_the_maximum_of_the_circular_velocity():
    M, r_vir, c = 1e12 * M_SUN, 200e3 * 3.086e18, 10.0

    def v_circ(r):
        m = (np.log(1 + c * r / r_vir) - (c * r / r_vir) / (1 + c * r / r_vir)) \
            / (np.log(1 + c) - c / (1 + c))
        return np.sqrt(G * M * m / r)

    v_max, r_max = (float(x) for x in P.nfw_vmax(M, r_vir, c))
    assert rel(v_max, v_circ(r_max)) < 1e-12
    radii = np.geomspace(0.01, 1.0, 4000) * r_vir
    assert rel(r_max, radii[np.argmax(v_circ(radii))]) < 2e-3
    assert v_max >= v_circ(radii).max() * (1 - 1e-6)


@pytest.mark.parametrize("alpha", [1.0, 1.4, 2.0, 2.5])
def test_density_profile_holds_the_cgm_mass_and_sets_the_cooling_rate(alpha):
    """rho_0 normalises rho = rho_0 (r / r_0)^-alpha to M_CGM over [r_0, r_vir], and
    Edot_cool is the volume integral of n_H^2 Lambda with n_H = rho / mu_H."""
    theta = theta_of(alpha=alpha, r0_fraction=0.08)
    M_CGM, r_vir, T = 3e10 * M_SUN, 150e3 * 3.086e18, 8e5
    r0 = 0.08 * r_vir
    rho0 = float(P.rho_0(M_CGM, r_vir, theta))

    def rho(r):
        return rho0 * (r / r0) ** -alpha

    mass, _ = quad(lambda r: 4 * np.pi * r ** 2 * rho(r), r0, r_vir, epsrel=1e-12)
    assert rel(mass, M_CGM) < 1e-10
    lam = theta["Lambda_norm"] * (T / theta["T_norm"]) ** theta["alpha_cool_high"]
    lam *= T ** 4 / (T ** 4 + 1e16)      # cut-off below ~1e4 K
    want, _ = quad(lambda r: 4 * np.pi * r ** 2 * (rho(r) / MU_H) ** 2 * lam, r0, r_vir,
                   epsrel=1e-12)
    got = float(P.cooling_rate(rho0, r_vir, T, 0.01, 0.0, theta, "simple"))
    assert rel(got, want) < 1e-10


def test_wiersma_cooling_is_evaluated_at_the_characteristic_radius():
    from gas_regulator.cooling import get_table
    theta = theta_of(r_cool_fraction=0.45)
    M_CGM, r_vir, T, Z = 3e10 * M_SUN, 150e3 * 3.086e18, 8e5, 0.004
    rho0 = float(P.rho_0(M_CGM, r_vir, theta))
    r0 = 0.1 * r_vir
    nH = rho0 * (0.45 * r_vir / r0) ** -1.4 / MU_H
    lam = float(get_table().cooling(T, nH, Z, 0.0))
    want, _ = quad(lambda r: 4 * np.pi * r ** 2 * (rho0 * (r / r0) ** -1.4 / MU_H) ** 2 * lam,
                   r0, r_vir, epsrel=1e-12)
    got = float(P.cooling_rate(rho0, r_vir, T, Z, 0.0, theta, "wiersma"))
    assert lam > 0 and rel(got, want) < 1e-10


def test_net_heating_is_clipped_to_zero():
    theta = theta_of()
    # cold, dilute, metal-free gas is photoheated by the UV background
    got = float(P.cooling_rate(1e-30, 1e23, 2e4, 0.0, 0.0, theta, "wiersma"))
    assert got == 0.0


@pytest.mark.parametrize("model", ["turb", "turbcr"])
def test_nfw_timescales(model):
    """t_ff,eff = (R_max / V_max) sqrt(1 + (v_turb^2 + v_CR^2) / V_max^2), with
    v_turb^2 = 2 E_kin / M_CGM and v_CR^2 = E_CR / M_CGM (equal pressures), and
    t_cool = E_th / (Edot_cool - Edot_diss) (Pandya+23 eqs 27-28)."""
    theta = theta_of(c_NFW=12.0, Lambda_norm=1e-20)
    checked = 0
    for z, s, M0 in draws(model, n=30):
        f, _ = evaluate(model, z, s, M0, theta, use_ts=True)
        r_vir, _ = virial(s["M_halo"], z)
        v_max, r_max = (float(x) for x in P.nfw_vmax(s["M_halo"], r_vir, 12.0))
        v2 = (2 * s["E_kin"] + s["E_CR"]) / s["M_CGM"]
        assert rel(f["t_ff"], r_max / v_max * np.sqrt(1 + v2 / v_max ** 2)) < 1e-9
        net = f["dE_cool"] - f["dE_diss"]
        if net > 1e-3 * f["dE_cool"]:
            assert rel(f["t_cool"], s["E_th"] / net) < 1e-9
            assert rel(f["dM_cool"], s["M_CGM"] / (s["E_th"] / net + f["t_ff"])) < 1e-9
            checked += 1
        elif net < 0:
            assert f["dM_cool"] < 1e-15 * s["M_CGM"] / f["t_ff"]
    assert checked >= 5


def test_loadings_scale_with_the_z0_halo_mass_and_redshift():
    theta = theta_of(eta_M_norm=1.3, eta_M_beta=0.5, eta_E_A=0.051, eta_E_lambda=0.65,
                     eta_E_gamma=0.5)
    eta_M, eta_E = (float(x) for x in P.loadings(1e10 * M_SUN, 3.0, theta))
    assert rel(eta_M, 1.3 * 10.0) < 1e-12
    assert rel(eta_E, 0.051 * 100 ** 0.65 * 4 ** 0.5) < 1e-12


def test_initial_state_is_virialised_gas_at_the_igm_metallicity():
    theta = theta_of()
    for M in (1e7 * M_SUN, 1e11 * M_SUN):     # below and above the 1e6 Msun caps
        s = {k: float(v) for k, v in P.initial_state(M, 4.0, theta).items()}
        _, e_vir = virial(M, 4.0)
        assert rel(s["M_CGM"], min(1e6 * M_SUN, 0.05 * 0.16 * M)) < 1e-12
        assert rel(s["M_ISM"], min(1e6 * M_SUN, 0.01 * 0.16 * M)) < 1e-12
        assert rel(s["M_star"], min(1e6 * M_SUN, 0.001 * 0.16 * M)) < 1e-12
        assert rel(s["E_th"], e_vir * s["M_CGM"]) < 1e-12
        assert rel(s["M_Z_CGM"] / s["M_CGM"], theta["Z_IGM"]) < 1e-12
        assert rel(s["M_Z_ISM"] / s["M_ISM"], theta["Z_IGM"]) < 1e-12
        assert s["E_kin"] == 0.0 and s["E_CR"] == 0.0 and s["M_halo"] == M
    # f_CGM_init places that fraction of the halo's baryon share in the CGM
    s = P.initial_state(1e11 * M_SUN, 4.0, theta_of(f_CGM_init=1.0))
    assert rel(float(s["M_CGM"]), 0.16 * 1e11 * M_SUN) < 1e-12
    half = P.initial_state(1e11 * M_SUN, 4.0, theta_of(f_CGM_init=0.5))
    assert rel(float(s["M_CGM"]), 2 * float(half["M_CGM"])) < 1e-12


@pytest.mark.parametrize("model,use_ts", CASES)
def test_vector_field_is_the_scaled_derivative_in_state_order(model, use_ts):
    """The solver's vector field: masses in Msun, energies in e_unit, the angular
    momentum of the ISM in Msun kpc (100 km/s), ordered as
    STATE_KEYS, evaluated at the redshift of cosmic time t."""
    from gas_regulator.cosmology import age_of_z
    theta = theta_of()
    e_unit = 3.7e48
    for z, s, M0 in draws(model, n=4):
        _, d = evaluate(model, z, s, M0, theta, use_ts)
        keys = P.STATE_KEYS[model]
        unit = {k: (e_unit if k.startswith("E_") else M_SUN) for k in keys}
        unit["J_ISM"] = M_SUN * 3.086e21 * 1e7      # Msun kpc (100 km/s)
        y = np.array([s[k] / unit[k] for k in keys])
        with jax.disable_jit():
            got = np.asarray(model_mod._vector_field(
                float(age_of_z(z)), y, (theta, M0, e_unit, None), model=model,
                use_nfw_ts=use_ts, cooling="simple", cooling_table=None))
        want = np.array([d[k] / unit[k] for k in keys])
        np.testing.assert_allclose(got, want, rtol=1e-8)


def test_vector_field_stays_finite_at_the_absurd_states_of_a_diverging_solve():
    """A diverging iteration of the implicit solve asks for the rates at states like
    +-1e151 Msun (seen at 1e12 Msun in fire2 where the cooling tables begin). The
    rates and their derivatives must stay finite there, or the gradients of the whole
    solve are lost even though the step is rejected."""
    from gas_regulator.cooling import resolve_table_path
    from gas_regulator.cosmology import age_of_z
    theta, model, _, _, table = split_params({"model": "fire2"})
    keys = P.STATE_KEYS[model]
    y = dict.fromkeys(keys, 0.0)
    y.update(M_halo=1.46e10, M_CGM=-7.11e151, M_ISM=7.11e151, M_star=6.87e147,
             E_th=-2.98e155, E_kin=3.27e150, M_Z_CGM=-8.7e147, M_Z_ISM=8.93e147,
             J_ISM=2.42e151)
    y = jnp.array([y[k] for k in keys])

    def field(y):
        return model_mod._vector_field(
            float(age_of_z(8.986)), y, (theta, 1e12 * M_SUN, 1e57, None), model=model,
            use_nfw_ts=False, cooling="wiersma", cooling_table=resolve_table_path(table))
    assert np.all(np.isfinite(np.asarray(field(y))))
    assert np.all(np.isfinite(np.asarray(jax.jacfwd(field)(y))))
    assert np.all(np.isfinite(np.asarray(jax.jacrev(field)(y))))
    # states inside the bound are untouched
    ok = jnp.abs(y) < 1e16
    small = jnp.where(ok, y, 1.0)
    np.testing.assert_array_equal(np.asarray(jnp.clip(small, -model_mod.STATE_BOUND,
                                                      model_mod.STATE_BOUND)),
                                  np.asarray(small))


def test_floors_keep_a_slightly_negative_state_physical():
    """An implicit step can overshoot a reservoir below zero. The floors must return
    a state the fluxes can be evaluated on, and no flux may change sign with it."""
    z, s = random_state(RNG)
    neg = {**s, "E_kin": -1e-3 * s["E_th"], "E_CR": -1e-3 * s["E_th"],
           "M_Z_CGM": -1.0, "M_Z_ISM": -1.0, "M_ISM": -1.0}
    floored = {k: float(v) for k, v in P.floor_state(neg).items()}
    for key in ("E_kin", "E_CR", "M_Z_CGM", "M_Z_ISM"):
        assert floored[key] == 0.0, key
    assert floored["M_ISM"] > 0.0 and floored["E_th"] == s["E_th"]
    assert float(P.specific_velocity(-1e40, s["M_CGM"])) == pytest.approx(1e-10)
    # cosmic rays cannot diffuse out of an empty (overshot) reservoir
    f, _ = evaluate("turbcr", z, {**s, "E_CR": -1e-3 * s["E_th"]}, s["M_halo"], theta_of())
    assert f["dE_CR_diff"] == 0.0


@pytest.mark.parametrize("alpha", [1.5, 3.0, 1.4, 2.2])
def test_profile_integrals_have_no_singular_slope(alpha):
    """rho_0 and the cooling integral at the slopes where their closed forms are
    0 / 0 (alpha = 3 and alpha = 3/2), against direct quadrature."""
    theta = {**split_params({"cooling": "simple"})[0], "alpha": jnp.asarray(alpha)}
    M, R, T = 3e9 * M_SUN, 3e23, 4e5
    r0 = 0.1 * R
    rho0 = float(P.rho_0(M, R, theta))
    mass = quad(lambda r: 4 * np.pi * r ** 2 * rho0 * (r / r0) ** -alpha, r0, R)[0]
    assert rel(mass, M) < 1e-8
    lam = float(P.simple_cooling(T, theta))
    want = quad(lambda r: 4 * np.pi * r ** 2 * (rho0 * (r / r0) ** -alpha / MU_H) ** 2 * lam,
                r0, R)[0]
    got = float(P.cooling_rate(rho0, R, T, 0.0, 0.0, theta, "simple"))
    assert rel(got, want) < 1e-8
    grad = jax.grad(lambda a: P.cooling_rate(P.rho_0(M, R, {**theta, "alpha": a}), R, T, 0.0,
                                             0.0, {**theta, "alpha": a}, "simple"))(
        jnp.asarray(alpha))
    h = 1e-5
    fd = [float(P.cooling_rate(P.rho_0(M, R, {**theta, "alpha": a}), R, T, 0.0, 0.0,
                               {**theta, "alpha": a}, "simple")) for a in (alpha - h, alpha + h)]
    assert rel(float(grad), (fd[1] - fd[0]) / (2 * h)) < 1e-4
