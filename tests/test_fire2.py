"""The Pandya+23 model (``fire2``) against the paper: its balance laws, its closures
written out here independently, the fitted parameters at their pivots, and the
equilibrium of the paper's z = 0 Milky Way example (their Section 3.1)."""
import numpy as np
import pytest
from conftest import GYR, K_B, M_P, M_SUN, PC, YR, G, random_state, rel, restrict, theta_of
from scipy.integrate import quad
from scipy.optimize import fsolve

import gas_regulator
from gas_regulator import fire2, physics, run_single_halo
from gas_regulator.cooling import get_table

KM, KPC = 1e5, 1e3 * PC
MU = 0.59 * M_P
RNG = np.random.default_rng(11)
THETA = theta_of(model="fire2")


def explicit(**over):
    """Arguments of ``closure`` for the paper's z = 0 Milky Way example."""
    kw = dict(M_halo=1e12 * M_SUN, rvir=275 * KPC, c_NFW=15.0, dM_gross=75 * M_SUN / YR,
              z=0.0, t_dep=2.0 * GYR, eta_M=0.5, v_B=300 * KM, Z_in=0.002, f_prev=1.0,
              f_uv=1.0, f_th_acc=0.5, f_th_wind=0.5, R_turb=0.5 * 275 * KPC, theta=THETA,
              cooling="simple")
    kw.update(over)
    return kw


def evaluate(s, **over):
    f = {k: float(v) for k, v in fire2.closure(s, **explicit(**over)).items()}
    d = {k: float(v) for k, v in physics.derivatives(f, THETA, "fire2").items()}
    return f, d


def states(n=10, hot=None):
    for _ in range(n):
        _, s = random_state(RNG, hot=hot)
        yield restrict(s, "fire2")


def test_defaults_are_the_papers():
    assert THETA["f_b"] == 0.158 and THETA["alpha"] == 1.5 and THETA["y_SN"] == 0.02


def test_baryons_metals_and_energy_balance():
    """Pandya+23 Eq. 1, summed over the reservoirs."""
    for s in states():
        f, d = evaluate(s)
        baryons = d["M_CGM"] + d["M_ISM"] + d["M_star"]
        assert rel(baryons, f["dM_in"] - f["dM_out"]) < 1e-12
        metals = d["M_Z_CGM"] + d["M_Z_ISM"] + f["dMZ_locked"]
        assert rel(metals, f["dMZ_in"] + 0.02 * f["dM_SFR"] - f["dMZ_out"]) < 1e-12
        energy = d["E_th"] + d["E_kin"]
        want = (f["dE_in_th"] + f["dE_in_kin"] + f["dE_wind_th"] + f["dE_wind_kin"]
                - f["dE_cool"] - f["dE_out_th"] - f["dE_out_kin"])
        assert rel(energy, want) < 1e-10
        assert d["E_CR"] == 0.0


def test_accretion_carries_the_virial_energy_and_the_inflow_metallicity():
    for s in states(4):
        f, _ = evaluate(s, f_prev=0.6, f_uv=0.5, f_th_acc=0.3)
        v2 = G * 1e12 * M_SUN / (275 * KPC)
        assert rel(f["dM_in"], 0.6 * 0.5 * 0.158 * 75 * M_SUN / YR) < 1e-12
        # (3/2) k T_vir / (mu m_p) with T_vir = mu m_p V_vir^2 / (2 k)
        assert rel(f["dE_in_th"] + f["dE_in_kin"], 0.75 * v2 * f["dM_in"]) < 1e-12
        assert rel(f["dE_in_th"], 0.3 * 0.75 * v2 * f["dM_in"]) < 1e-12
        assert rel(f["dMZ_in"], 0.002 * f["dM_in"]) < 1e-12
        assert rel(f["T_vir"], 35.9 * (np.sqrt(v2) / KM) ** 2) < 0.01     # their Eq. 4


@pytest.mark.parametrize("alpha_n", [-1.5, -1.2, -2.0])
def test_profile_holds_the_cgm_mass_and_thermal_energy(alpha_n):
    """Their Eqs. 20-23: integrate n(r) and (3/2) n k T over [0.1 R_vir, R_vir]."""
    M, E, R = 3e10 * M_SUN, 4e58, 200 * KPC
    n0, T0 = (float(x) for x in fire2.cgm_profile(M, E, R, alpha_n, 0.1))
    mass = quad(lambda r: 4 * np.pi * r ** 2 * MU * n0 * (r / R) ** alpha_n, 0.1 * R, R)[0]
    heat = quad(lambda r: 4 * np.pi * r ** 2 * 1.5 * n0 * (r / R) ** alpha_n * K_B * T0,
                0.1 * R, R)[0]
    assert rel(mass, M) < 1e-8 and rel(heat, E) < 1e-8


@pytest.mark.parametrize("alpha_n", [-1.5, -1.2])
def test_cooling_rate_is_the_integral_of_n_squared_lambda(alpha_n):
    """Their Eq. 24 with a constant Lambda, against an independent quadrature."""
    n0, R, T0 = 2e-5, 250 * KPC, 8e5
    lam = float(gas_regulator.cooling.simple_cooling(T0, THETA))
    got = float(fire2.cooling_rate(n0, T0, 0.004, 0.5, R, alpha_n, 0.1, THETA, "simple",
                                   None))
    want = quad(lambda r: 4 * np.pi * r ** 2 * (n0 * (r / R) ** alpha_n) ** 2 * lam,
                0.1 * R, R)[0]
    assert rel(got, want) < 1e-8


def test_cooling_uses_the_local_density_and_stops_above_the_last_table():
    """With the tables Lambda depends on n_H(r) = n(r) mu / mu_H; above z = 8.989
    the paper sets Lambda = 0."""
    table = gas_regulator.cooling.BUNDLED_TABLE
    n0, R, T0, Z = 2e-5, 250 * KPC, 3e5, 0.004
    lam = get_table(table).cooling

    def integrand(r):
        n = n0 * (r / R) ** -1.5
        return 4 * np.pi * r ** 2 * n ** 2 * float(lam(T0, n * 0.59 * 0.75, Z, 0.0))

    got = float(fire2.cooling_rate(n0, T0, Z, 0.0, R, -1.5, 0.1, THETA, "wiersma", table))
    # the tabulated Lambda is piecewise linear, so the quadrature is good to ~1e-4
    assert rel(got, quad(integrand, 0.1 * R, R, epsrel=1e-7, limit=400)[0]) < 1e-3
    assert float(fire2.cooling_rate(n0, T0, Z, 9.0, R, -1.5, 0.1, THETA, "wiersma",
                                    table)) == 0.0
    # the cut belongs to the tables, not to the analytic stand-in
    simple = [float(fire2.cooling_rate(n0, T0, Z, z, R, -1.5, 0.1, THETA, "simple", None))
              for z in (0.0, 9.5)]
    assert simple[0] == simple[1] > 0.0


def test_cooling_flow_timescales():
    """Their Eqs. 28-31: t_cool,eff from the cooling net of dissipation, and the NFW
    free-fall time at R_max = 2.16 R_s lengthened by turbulent support."""
    R, c, M = 275 * KPC, 15.0, 1e12 * M_SUN
    for s in states(8, hot=False):
        f, _ = evaluate(s)
        v_turb = np.sqrt(2 * s["E_kin"] / s["M_CGM"])
        assert rel(f["dE_diss"], s["E_kin"] * v_turb / (0.5 * R)) < 1e-10
        x = 2.16 / c
        m = lambda y: np.log(1 + y) - y / (1 + y)       # noqa: E731
        v_max = np.sqrt(G * M / R) * np.sqrt(m(c * x) / (x * m(c)))
        tff = x * R / v_max * np.sqrt(1 + v_turb ** 2 / v_max ** 2)
        assert rel(f["t_ff"], tff) < 1e-10
        net = f["dE_cool"] - f["dE_diss"]
        if net > 0:
            assert rel(f["dM_cool"], s["M_CGM"] / (s["E_th"] / net + tff)) < 1e-10
        else:       # dissipation exceeds cooling: no cooling flow
            assert f["dM_cool"] < 2e-20 * s["M_CGM"]      # t_cool > 1e12 yr


def test_winds_carry_the_bernoulli_energy_and_ism_metals():
    for s in states(6):
        f, d = evaluate(s, eta_M=0.7, v_B=250 * KM, f_th_wind=0.35, t_dep=3 * GYR)
        assert rel(f["dM_SFR"], s["M_ISM"] / (3 * GYR)) < 1e-12
        assert rel(f["dM_wind"], 0.7 * f["dM_SFR"]) < 1e-12
        wind = f["dM_wind"] * (250 * KM) ** 2
        assert rel(f["dE_wind_th"], 0.35 * wind) < 1e-12
        assert rel(f["dE_wind_kin"], 0.65 * wind) < 1e-12
        assert rel(f["eta_E"], 0.7 * (250 * KM) ** 2 / (1e51 / (100 * M_SUN))) < 1e-10
        assert rel(f["dMZ_wind"], s["M_Z_ISM"] / s["M_ISM"] * f["dM_wind"]) < 1e-12
        assert f["dMZ_yield_CGM"] == 0.0
        assert rel(f["dMZ_yield_ISM"], 0.02 * f["dM_SFR"]) < 1e-12
        assert rel(d["M_star"], 0.6 * f["dM_SFR"]) < 1e-12
        assert rel(f["dMZ_locked"], s["M_Z_ISM"] / s["M_ISM"] * 0.6 * f["dM_SFR"]) < 1e-12


def test_overpressurised_cgm_vents_on_the_halo_dynamical_time():
    """Their Eqs. 37-42."""
    R, M = 275 * KPC, 1e12 * M_SUN
    v_vir = np.sqrt(G * M / R)
    for hot in (True, False):
        for s in states(6, hot=hot):
            # the random state is hot or cold relative to its own halo; rescale it
            # to this one
            e_bind = 0.75 * v_vir ** 2 * s["M_CGM"]
            scale = (2.0 if hot else 0.5) * e_bind / (s["E_th"] + s["E_kin"])
            s["E_th"] *= scale
            s["E_kin"] *= scale
            f, _ = evaluate(s)
            E = s["E_th"] + s["E_kin"]
            want = max(E - e_bind, 0.0) * v_vir / R
            assert abs(f["dE_out_th"] + f["dE_out_kin"] - want) <= 1e-10 * E * v_vir / R
            assert rel(f["dE_out_th"] * s["E_kin"], f["dE_out_kin"] * s["E_th"]) < 1e-10
            assert abs(f["dM_out"] - want * s["M_CGM"] / E) <= 1e-10 * f["dM_in"]
            assert (f["dM_out"] > 0) == hot


def test_fits_at_the_pivot_velocity_and_redshift_zero():
    """Their Section 4.3 at V_vir = 125 km/s, z = 0, where every power law is its
    normalisation, and the two logistics at their mid-points."""
    fit = {k: float(v) for k, v in fire2.fire2_fits(125 * KM, 0.0).items()}
    assert rel(fit["t_dep"], 10 ** 0.46 * GYR) < 1e-12
    assert rel(fit["eta_M"], 10 ** -0.2) < 1e-12
    assert rel(fit["v_B"], 10 ** 2.36 * KM) < 1e-12
    assert rel(fit["Z_in"], 10 ** -0.6 * 0.0134) < 0.06      # Z_sun of the package
    assert rel(fit["f_th_acc"], 10 ** -0.17) < 1e-12
    mid = {k: float(v) for k, v in
           fire2.fire2_fits(10 ** 1.88 * KM, 0.0).items()}
    assert rel(mid["f_prev"], 0.5 * (0.25 + 0.96)) < 1e-12
    low = {k: float(v) for k, v in
           fire2.fire2_fits(10 ** 1.5 * KM, 0.0).items()}
    assert rel(low["f_th_wind"], 0.5 * (0.35 + 1.0)) < 1e-12
    slow = fire2.fire2_fits(10 * KM, 0.0)
    assert float(slow["f_th_acc"]) == 1.0                    # capped at one


def test_fits_scale_with_velocity_and_redshift():
    a = {k: float(v) for k, v in fire2.fire2_fits(250 * KM, 1.0).items()}
    lz = np.log10(2.0)
    assert rel(a["t_dep"], 10 ** 0.46 * 2 ** (-3.0 + 2.4 * lz) * 2 ** -0.7 * GYR) < 1e-12
    assert rel(a["eta_M"], 10 ** -0.2 * 2 ** (-3.7 + 4.2 * lz) * 2 ** 2.4) < 1e-12
    assert rel(a["v_B"], 10 ** 2.36 * 2 ** (1.0 - 0.3 * lz) * 2 ** -0.24 * KM) < 1e-12
    assert rel(a["f_th_acc"], 10 ** -0.17 * 2 ** (-0.28 - 0.87 * lz) * 2 ** -0.66) < 1e-12


def test_eddy_scale_drops_from_the_virial_radius_to_r_max():
    """Their Eq. 49: R_vir early, R_max late, half-way at 7 Gyr."""
    args = (3.0, 1.0)
    assert rel(float(fire2.eddy_scale(*args, 0.5, THETA)), 3.0) < 1e-4
    assert rel(float(fire2.eddy_scale(*args, 13.5, THETA)), 1.0) < 1e-4
    assert rel(float(fire2.eddy_scale(*args, 7.0, THETA)), 2.0) < 1e-12
    assert rel(float(fire2.eddy_scale(*args, 7.5, THETA)), 1 + 2 / (1 + np.e)) < 1e-12


def test_uv_background_suppression():
    """Okamoto+08 Eq. 1: half of the baryons at the characteristic mass, none lost far
    above it, ~ (M / M_c)^3 far below; the mass scale takes the values quoted by
    Okamoto+08 and Pandya+23; no suppression before reionisation."""
    h = 0.7
    assert rel(float(fire2.characteristic_mass(0.0)), 6.49e9 / h * M_SUN) < 1e-6
    assert rel(float(fire2.characteristic_mass(9.0)), 1e7 / h * M_SUN) < 1e-6
    assert rel(float(fire2.characteristic_mass(4.0)), 1e8 * M_SUN) < 0.05
    for z in (0.0, 2.0, 5.0):
        Mc = float(fire2.characteristic_mass(z))
        assert rel(float(fire2.f_UV(Mc, z)), 0.5) < 1e-12
        assert float(fire2.f_UV(1e3 * Mc, z)) > 0.999
        assert rel(float(fire2.f_UV(1e-2 * Mc, z)) / float(fire2.f_UV(2e-2 * Mc, z)),
                   1 / 8) < 0.01
    assert float(fire2.f_UV(1e6 * M_SUN, 9.5)) == 1.0


def test_kravtsov_filtering_mass():
    """Kravtsov+04 Eq. B1 at a = 1, with the bracket of Eq. B2 written out for
    z_o = 8, z_r = 7, alpha = 6."""
    ao, ar = 1 / 9, 1 / 8
    f = 3 * (ao ** 2 * (1 / 8 - 2 * ao ** 0.5 / 17) + ar ** 2 / 10 * (5 - 4 * ar ** 0.5)
             - ao ** 2 / 10 * (5 - 4 * ao ** 0.5) + ar / 3
             - ar ** 2 / 3 * (3 - 2 * ar ** 0.5))
    want = 2.5e11 / 0.7 / np.sqrt(0.3) * 0.59 ** -1.5 * f ** 1.5 * M_SUN
    assert rel(float(fire2.filtering_mass(0.0)), want) < 1e-10
    # continuous across the three stages
    for zc in (7.0, 8.0):
        lo, hi = (float(fire2.filtering_mass(zc + d)) for d in (-1e-6, 1e-6))
        assert rel(lo, hi) < 1e-4


def test_fluxes_evaluate_the_fits_for_the_model_halo():
    """``fluxes`` is ``closure`` with the fits at the halo's V_vir, z and time."""
    for _ in range(4):
        z, s = random_state(RNG)
        s = restrict(s, "fire2")
        theta = theta_of(model="fire2", fire_eta_M_scale=1.3, fire_vB_scale=0.8,
                         fire_tdep_scale=2.0, fire_tdep_slope=1.5,
                         fire_eta_M_slope=-0.7, fire_slope_pivot=90.0,
                         fire_eta_M_zslope=0.8, fire_vB_zslope=-0.4)
        f = fire2.fluxes(z, s, s["M_halo"], theta, cooling="simple")
        rvir = float(physics.r_vir(s["M_halo"], z, theta))
        v_vir = np.sqrt(G * s["M_halo"] / rvir)
        t = float(gas_regulator.cosmology.age_of_z(z))
        r_max = 2.16 * rvir / theta["c_NFW"]
        fit = fire2.fire2_fits(v_vir, z)
        tilt = v_vir / 90e5         # extra power laws in V_vir / (90 km/s)
        assert rel(float(f["eta_M"]),
                   1.3 * tilt ** -0.7 * (1 + z) ** 0.8 * float(fit["eta_M"])) < 1e-10
        assert rel(float(f["dM_SFR"]),
                   s["M_ISM"] / (2.0 * tilt ** 1.5 * float(fit["t_dep"]))) < 1e-10
        assert rel(float(f["dE_wind_th"] + f["dE_wind_kin"]),
                   float(f["dM_wind"]) * (0.8 * (1 + z) ** -0.4 * float(fit["v_B"])) ** 2) < 1e-10
        assert rel(float(f["R_turb"]),
                   float(fire2.eddy_scale(rvir, r_max, t / GYR, theta))) < 1e-10
        gross = float(physics.halo_accretion(s["M_halo"], z, theta))
        want = float(fit["f_prev"]) * float(fire2.f_UV(s["M_halo"], z)) * 0.158 * gross
        assert rel(float(f["dM_in"]), want) < 1e-10
        assert rel(float(f["dMZ_in"]), float(fit["Z_in"]) * want) < 1e-10


def test_milky_way_equilibrium_of_the_paper():
    """Pandya+23 Section 3.1: for their z = 0 Milky Way parameters and SFR = Mdot_cool
    the thermal and kinetic energies are both stationary at T_0 ~ 8e5 K and
    v_turb ~ 130 km/s (read off their Fig. 2), with Edot_th > 0 below ~5e5 K."""
    table = gas_regulator.cooling.BUNDLED_TABLE
    M_CGM = 5e10 * M_SUN

    def rates(T0, v_turb):
        s = dict(M_halo=1e12 * M_SUN, M_CGM=M_CGM, M_ISM=M_SUN, M_star=M_SUN,
                 E_th=1.5 * M_CGM * K_B * T0 / MU, E_kin=0.5 * M_CGM * (v_turb * KM) ** 2,
                 M_Z_CGM=0.3 * 0.0127 * M_CGM, M_Z_ISM=0.0, E_CR=0.0, M_fount=0.0,
                 M_Z_fount=0.0, M_BH=0.0, J_ISM=0.0)
        kw = explicit(cooling="wiersma", cooling_table=table, Z_in=0.0)
        cool = float(fire2.closure(s, **kw)["dM_cool"])
        s["M_ISM"] = cool * kw["t_dep"]              # SFR = Mdot_cool
        _, d = evaluate(s, cooling="wiersma", cooling_table=table, Z_in=0.0)
        return d["E_th"], d["E_kin"]

    x = fsolve(lambda x: np.array(rates(10 ** x[0], x[1])) / 1e41, [np.log10(8e5), 130.0])
    T0, v_turb = 10 ** x[0], x[1]
    assert 6.5e5 < T0 < 9e5 and 110 < v_turb < 140
    assert rel(T0, 7.1e5) < 0.03 and rel(v_turb, 120.0) < 0.03      # this code's values
    assert rates(4e5, 130.0)[0] > 0 and rates(1.5e6, 130.0)[0] < 0


@pytest.mark.slow
def test_integrated_run_conserves_and_barely_depends_on_the_start_redshift():
    """A 1e12 Msun halo: baryons are conserved over the run, and starting at z = 6
    or z = 10 changes the final stellar mass by a few per cent only."""
    runs = {zs: run_single_halo(1e12, zs, params={"model": "fire2"}, n_save=30)
            for zs in (6.0, 10.0)}
    a, b = runs[6.0], runs[10.0]
    assert rel(a["M_star"][-1], b["M_star"][-1]) < 0.05
    assert 1e10 < b["M_star"][-1] < 2e11
    assert np.all(b["M_CGM"] > 0) and np.all(b["T_CGM"] > 1e3)
    assert np.all(b["E_kin"][1:] > 0) and np.all(b["E_CR"] == 0)


# ------------------------------------------------------------------ cosmic rays
THETA_CR = theta_of(model="fire2", enable_cosmic_rays=True, eta_CR=0.15, beta_plasma=40.0,
                    f_BH=1e-3, f_CR_AGN=0.3)


def evaluate_cr(z, s, theta=THETA_CR):
    f = {k: float(v) for k, v in fire2.fluxes(z, s, s["M_halo"], theta, model="fire2cr",
                                              cooling="simple").items()}
    return f, {k: float(v) for k, v in physics.derivatives(f, theta, "fire2cr").items()}


def test_cosmic_ray_flag_selects_fire2cr():
    from gas_regulator.parameters import split_params
    assert split_params({"model": "fire2", "enable_cosmic_rays": True})[1] == "fire2cr"
    assert physics.SPECS["fire2cr"].cosmic_rays and not physics.SPECS["fire2"].cosmic_rays
    assert physics.SPECS["fire2cr"][:2] + physics.SPECS["fire2cr"][3:] == \
        physics.SPECS["fire2"][:2] + physics.SPECS["fire2"][3:]


def test_fire2cr_without_cosmic_rays_is_fire2():
    """No CR energy and no CR sources: every flux equals the fire2 one."""
    theta = theta_of(model="fire2", enable_cosmic_rays=True, eta_CR=0.0)
    for _ in range(4):
        z, s = random_state(RNG)
        s = restrict(s, "fire2")
        a = fire2.fluxes(z, s, s["M_halo"], theta, model="fire2", cooling="simple")
        b = fire2.fluxes(z, s, s["M_halo"], theta, model="fire2cr", cooling="simple")
        for k in a:
            if k in ("f_cal", "v_CR"):      # f_cal: not computed by fire2; v_CR: its
                continue                    # gradient-safe floor of 1e-10 cm/s
            assert abs(float(a[k]) - float(b[k])) <= 1e-12 * abs(float(a[k])), k


def test_fire2cr_terms():
    """CR sources and losses as in physics.cosmic_ray_terms, with P / rho =
    (2/3) E_th / M_CGM in this model's energy convention; the infall time grows with
    v_CR^2 = E_CR / M_CGM; CRs count half towards the excess that is vented, on the
    halo dynamical time, and leave with the gas."""
    seen = set()
    for hot in (True, False, True, False, True, False):
        z, s = random_state(RNG, hot=hot)
        f, _ = evaluate_cr(z, s)
        R = f["r_vir"]
        V = np.sqrt(G * s["M_halo"] / R)
        want = physics.cosmic_ray_terms(s["E_CR"], (2 / 3) * s["E_th"], s["M_CGM"], R,
                                        THETA_CR)
        for k, v in want.items():
            assert rel(f[k], float(v)) < 1e-12, k
        v_A = np.sqrt(2 * (2 / 3) * s["E_th"] / (40.0 * s["M_CGM"]))
        assert rel(f["dE_CR_stream"], (8 / 3) * v_A * s["E_CR"] / R) < 1e-10
        f_cal = f["Sigma_gas"] / (f["Sigma_gas"] + 0.045)
        assert rel(f["dE_wind_CR"], 0.15 * (1 - f_cal) * 1e51 / (100 * M_SUN) * f["dM_SFR"]) \
            < 1e-10
        assert rel(f["v_CR"] ** 2, s["E_CR"] / s["M_CGM"]) < 1e-10
        no_cr, _ = evaluate_cr(z, dict(s, E_CR=0.0))
        v_max = float(physics.nfw_vmax(s["M_halo"], R, THETA_CR["c_NFW"])[0])
        v_t2 = 2 * s["E_kin"] / s["M_CGM"]
        boost = np.sqrt((1 + (v_t2 + s["E_CR"] / s["M_CGM"]) / v_max ** 2)
                        / (1 + v_t2 / v_max ** 2))
        assert rel(f["t_ff"] / no_cr["t_ff"], boost) < 1e-10
        E_tot = s["E_th"] + s["E_kin"] + s["E_CR"]
        E_eff = E_tot - 0.5 * s["E_CR"]
        mdot = max(1 - 0.75 * V ** 2 * s["M_CGM"] / E_eff, 0.0) * V / R * s["M_CGM"]
        assert abs(f["dM_out"] - mdot) <= 1e-10 * max(mdot, f["dM_out"])
        assert abs(f["dE_out_CR"] - s["E_CR"] * mdot / s["M_CGM"]) <= 1e-10 * E_tot * V / R
        seen.add(mdot > 0)
    assert seen == {True, False}


def test_fire2cr_energy_budget():
    """d(E_th + E_kin + E_CR)/dt = accretion + wind + CR injection + AGN - cooling
    - venting - the CR losses that leave the CGM."""
    for _ in range(6):
        z, s = random_state(RNG)
        f, d = evaluate_cr(z, s)
        gain = (f["dE_in_th"] + f["dE_in_kin"] + f["dE_wind_th"] + f["dE_wind_kin"]
                + f["dE_wind_CR"] + f["dE_AGN_th"] + f["dE_AGN_CR"])
        loss = (f["dE_cool"] + f["dE_out_th"] + f["dE_out_kin"] + f["dE_out_CR"]
                + f["dE_CR_diff"] + f["dE_CR_stream"] + f["dE_CR_coll"]
                - f["dE_CR_coll_heat"])
        assert abs(d["E_th"] + d["E_kin"] + d["E_CR"] - (gain - loss)) < 1e-11 * (gain + loss)
        L = 5e-3 * f["dM_BH_acc"] * 2.998e10 ** 2
        assert rel(f["dE_AGN_CR"], 0.3 * L) < 1e-12


@pytest.mark.slow
def test_fire2cr_run():
    """A 1e12 Msun halo with CRs on the FIRE-2 closures: the reservoir stays positive
    and CRs do not raise the stellar mass."""
    cr = run_single_halo(1e12, 6.0, params={"model": "fire2", "enable_cosmic_rays": True},
                         n_save=30)
    no = run_single_halo(1e12, 6.0, params={"model": "fire2"}, n_save=30)
    assert np.all(cr["E_CR"][1:] > 0)
    assert cr["M_star"][-1] < 1.02 * no["M_star"][-1]
