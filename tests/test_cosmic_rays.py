"""The cosmic-ray reservoir of the 'turbcr' model: each loss and heating term
against its definition, the steady states they imply, and where the energy goes."""
import numpy as np
import pytest
from conftest import K_B, M_P, M_SUN, PC, G, random_state, rel, theta_of, virial
from scipy.integrate import quad

from gas_regulator import physics, run_single_halo

RNG = np.random.default_rng(31)
KPC = 1e3 * PC
E_SN = 1e51 / (100 * M_SUN)


def evaluate(z, s, theta, use_ts=False):
    f = physics.fluxes(z, s, s["M_halo"], theta, model="turbcr", use_nfw_ts=use_ts,
                       cooling="simple")
    f = {k: float(v) for k, v in f.items()}
    return f, {k: float(v) for k, v in physics.derivatives(f, theta, "turbcr").items()}


def draws(n=10, hot=None):
    for _ in range(n):
        yield random_state(RNG, hot=hot)


def test_defaults():
    """10 per cent of the SN energy, the halo diffusivity that gamma rays require,
    and streaming at the Alfven speed of a beta = 100 plasma."""
    theta = theta_of(enable_cosmic_rays=True)
    assert theta["eta_CR"] == 0.1 and theta["kappa_CR"] == 3e29
    assert theta["beta_plasma"] == 100.0 and theta["f_CR_stream"] == 1.0


def test_injection_is_the_share_that_escapes_the_galaxy():
    """eta_CR of the SN energy goes into CRs; a share Sigma / (Sigma + Sigma_crit)
    is lost inside the galaxy, Sigma being half the ISM mass over the area inside
    the half-mass radius 1.678 r_d of the gas disc, r_d = J_ISM / (2 M_ISM V_vir)
    (test_galaxy.py). A third of the hadronic part of that loss is gamma rays."""
    theta = theta_of(eta_CR=0.07, Sigma_crit_CR=0.02)
    for z, s in draws(6):
        f, _ = evaluate(z, s, theta)
        R, _ = virial(s["M_halo"], z)
        r_d = s["J_ISM"] / s["M_ISM"] / (2 * np.sqrt(G * s["M_halo"] / R))
        sigma = 0.5 * s["M_ISM"] / (np.pi * (1.678 * r_d) ** 2)
        f_cal = sigma / (sigma + 0.02)
        assert rel(f["Sigma_gas"], sigma) < 1e-12 and rel(f["f_cal"], f_cal) < 1e-12
        injected = 0.07 * E_SN * f["dM_SFR"]
        assert rel(f["dE_wind_CR"], (1 - f_cal) * injected) < 1e-12
        hadronic = 1 / (1 + 0.28 * 0.875)
        assert rel(f["L_gamma"], hadronic / 3 * f_cal * injected) < 1e-12


def test_critical_surface_density_default():
    """Sigma_crit = 2 m_p kappa / (Lambda (1 + 0.28 x_e) H) for kappa = 3e28 cm^2/s in
    the ISM and H = 1 kpc: 0.045 g/cm^2 (216 Msun/pc^2). Galaxies like the Milky Way
    (~10 Msun/pc^2) lose a few per cent, starbursts (> 1e3) most."""
    want = 2 * M_P * 3e28 / (5.8e-16 * (1 + 0.28 * 0.875) * KPC)
    assert rel(theta_of()["Sigma_crit_CR"], want) < 0.01
    per_pc2 = M_SUN / PC ** 2
    f_cal = lambda sigma: sigma * per_pc2 / (sigma * per_pc2 + 0.045)  # noqa: E731
    assert 0.03 < f_cal(10.0) < 0.06 and f_cal(3000.0) > 0.9


def test_diffusivity_rising_with_radius():
    """kappa(r) = kappa_0 (r / r_ref)^d. The steady profile is
    e_cr = L / (4 pi (1 + d) kappa(r) r), which holds L R^2 / ((1 + d)(2 - d) kappa(R))
    inside R; the streaming and heating coefficients follow from e_cr ~ r^-(1 + d)."""
    L, R, r_ref, k0 = 1e41, 200 * KPC, 10 * KPC, 3e29
    for d in (0.0, 0.5, 1.0, 1.3):
        kappa = lambda r, d=d: k0 * (r / r_ref) ** d  # noqa: E731
        e_cr = lambda r, d=d, kappa=kappa: L / (4 * np.pi * (1 + d) * kappa(r) * r)  # noqa: E731
        # that profile carries the flux L outwards: -4 pi r^2 kappa de/dr = L
        r, h = 50 * KPC, 1e-4 * KPC
        flux = -4 * np.pi * r ** 2 * kappa(r) * (e_cr(r + h) - e_cr(r - h)) / (2 * h)
        assert rel(flux, L) < 1e-6
        held = quad(lambda r, e_cr=e_cr: 4 * np.pi * r ** 2 * e_cr(r), 0, R)[0]
        theta = theta_of(kappa_CR=k0, kappa_CR_slope=d, kappa_CR_radius=r_ref,
                         beta_plasma=40.0)
        M, E_th = 1e10 * M_SUN, 1e58
        cr = {k: float(v) for k, v in
              physics.cosmic_ray_terms(held, E_th, M, R, theta).items()}
        assert rel(cr["dE_CR_diff"], L) < 1e-8          # steady against diffusion
        v_st = np.sqrt(2 * E_th / (40.0 * M))
        assert rel(cr["dE_CR_stream"], 4 * np.pi * R ** 2 * v_st * (4 / 3) * e_cr(R)) < 1e-8
        heat = quad(lambda r, e_cr=e_cr, d=d, v_st=v_st: 4 * np.pi * r ** 2 * v_st
                    * (1 + d) * e_cr(r) / (3 * r), 0.1 * R, R)[0]
        assert rel(cr["dE_CR_heat"], heat) < 1e-7
    # 3e29 at 10 kpc and d = 1 reaches 3e30 at 100 kpc, the observed lower limit
    assert rel(k0 * (100 * KPC / r_ref) ** 1.0, 3e30) < 1e-12


def test_diffusive_escape_time_is_r_squared_over_two_kappa():
    """The steady solution of constant-kappa diffusion from a central source of power
    L is e_cr(r) = L / (4 pi kappa r); integrated to r_vir it holds L r_vir^2 /
    (2 kappa). So the escape rate of an energy E_CR is 2 kappa E_CR / r_vir^2."""
    kappa, L, R = 3e29, 1e41, 200 * KPC
    held = quad(lambda r: 4 * np.pi * r ** 2 * L / (4 * np.pi * kappa * r), 0, R)[0]
    assert rel(held, L * R ** 2 / (2 * kappa)) < 1e-10
    theta = theta_of(kappa_CR=kappa)
    for z, s in draws(6):
        f, _ = evaluate(z, s, theta)
        r_vir, _ = virial(s["M_halo"], z)
        assert rel(f["dE_CR_diff"], 2 * kappa * s["E_CR"] / r_vir ** 2) < 1e-10
    # the code holds exactly that energy in steady state against diffusion alone
    cr = physics.cosmic_ray_terms(held, 1e58, 1e10 * M_SUN, R, theta)
    assert rel(float(cr["dE_CR_diff"]), L) < 1e-10


def test_streaming_escape_and_heating_follow_the_one_over_r_profile():
    """With e_cr = e_R r_vir / r between r_0 and r_vir: the streaming flux through
    r_vir is 4 pi r_vir^2 v_st (4/3) e_R, and the heating is the integral of
    v_st |dP_cr/dr| with P_cr = e_cr / 3. v_st = f v_A, v_A^2 = 2 P_th / (beta rho)."""
    theta = theta_of(beta_plasma=50.0, f_CR_stream=2.0)
    for z, s in draws(6):
        f, _ = evaluate(z, s, theta)
        R, _ = virial(s["M_halo"], z)
        v_st = 2.0 * np.sqrt(2 * s["E_th"] / (50.0 * s["M_CGM"]))
        e_R = s["E_CR"] / (2 * np.pi * R ** 3)       # E_CR = int_0^R 4 pi r^2 e_cr dr
        assert rel(f["dE_CR_stream"], 4 * np.pi * R ** 2 * v_st * (4 / 3) * e_R) < 1e-10
        # 4 pi r^2 v_st |d(e_cr / 3)/dr| = (4 pi / 3) v_st e_R R, constant in r
        heat = quad(lambda r, k=4 * np.pi / 3 * v_st * e_R * R: k, 0.1 * R, R)[0]
        assert rel(f["dE_CR_heat"], heat) < 1e-8


def test_alfven_speed_for_a_typical_halo():
    """T = 1e6 K (code convention E_th / M = k T / mu, mu = 0.6) and beta = 100 give
    v_A = 16.6 km/s, i.e. B ~ 0.1 microgauss at n ~ 1e-4 cm^-3."""
    M, R = 1e10 * M_SUN, 200 * KPC
    E_th = M * K_B * 1e6 / (0.6 * M_P)
    cr = physics.cosmic_ray_terms(1e57, E_th, M, R, theta_of())
    v_A = float(cr["dE_CR_stream"]) * R / ((8 / 3) * 1e57)
    assert rel(v_A, 16.6e5) < 0.01


def test_collisional_losses_and_their_heating():
    """Lambda (n_n + 0.28 n_e) e_cr with Lambda = 5.8e-16 cm^3/s at the mean CGM
    density; a sixth of the hadronic part and all of the Coulomb part heat the gas,
    0.98e-16 (n_n + 1.7 n_e) e_cr in the form of Hopkins+20."""
    theta = theta_of()
    for z, s in draws(6):
        f, _ = evaluate(z, s, theta)
        R, _ = virial(s["M_halo"], z)
        n_n = s["M_CGM"] / M_P / (4 / 3 * np.pi * R ** 3 * (1 - 0.1 ** 3))
        n_e = 0.875 * n_n
        assert rel(f["dE_CR_coll"], 5.8e-16 * (n_n + 0.28 * n_e) * s["E_CR"]) < 1e-10
        assert rel(f["dE_CR_coll_heat"], 0.98e-16 * (n_n + 1.7 * n_e) * s["E_CR"]) < 0.03
        assert f["dE_CR_coll_heat"] < f["dE_CR_coll"]
    # a loss time of ~550 Gyr at n = 1e-4: negligible in the CGM
    t_loss = 1.0 / (5.8e-16 * 1e-4 * (1 + 0.28 * 0.875)) / (3.156e7 * 1e9)
    assert 400 < t_loss < 600


def test_every_erg_is_accounted_for():
    """The CRs lose escape + streaming + heating + collisions + venting; the gas gains
    the streaming heating and the collisional heating; the rest leaves the CGM."""
    theta = theta_of(eta_CR=0.2, beta_plasma=30.0)
    for z, s in draws():
        f, d = evaluate(z, s, theta)
        lost = (f["dE_CR_diff"] + f["dE_CR_stream"] + f["dE_CR_heat"] + f["dE_CR_coll"]
                + f["dE_out_CR"])
        assert abs(d["E_CR"] - (f["dE_wind_CR"] - lost)) < 1e-10 * (f["dE_wind_CR"] + lost)
        heat = (f["dE_in_th"] + f["dE_wind_th"] + f["dE_diss"] + f["dE_CR_heat"]
                + f["dE_CR_coll_heat"])
        cool = f["dE_cool"] + f["dE_out_th"]
        assert abs(d["E_th"] - (heat - cool)) < 1e-10 * (heat + cool)
        assert f["dE_CR_heat"] > 0 and f["dE_CR_coll_heat"] > 0


def test_cosmic_rays_never_reduce_the_venting():
    """Adding CR energy to a CGM that already vents must increase the mass and the
    thermal energy that leave. (An earlier form took the excess with CRs at half
    weight but removed mass at the full mean specific energy, which made CRs hold
    gas back in strongly over-pressured halos.)"""
    for z, s in draws(8):
        _, e_vir = virial(s["M_halo"], z)
        E_bind = e_vir * s["M_CGM"]
        for over in (1.2, 3.0, 10.0):
            base = dict(s, E_th=0.7 * over * E_bind, E_kin=0.3 * over * E_bind)
            f0, _ = evaluate(z, dict(base, E_CR=0.0), theta_of())
            f1, _ = evaluate(z, dict(base, E_CR=0.5 * over * E_bind), theta_of())
            assert f1["dM_out"] > f0["dM_out"] > 0
            assert f1["dE_out_th"] > f0["dE_out_th"]
            # every reservoir leaves with the gas
            for key, res in (("dE_out_th", "E_th"), ("dE_out_kin", "E_kin"),
                             ("dE_out_CR", "E_CR")):
                E = 0.5 * over * E_bind if res == "E_CR" else base[res]
                assert rel(f1[key], E * f1["dM_out"] / s["M_CGM"]) < 1e-10


def test_cosmic_rays_count_half_towards_overpressure():
    """Virial theorem for a mixture: 2 E_th + 2 E_kin + E_CR + W = 0, so a CR erg
    unbinds half as much as a thermal one."""
    for z, s in draws(8):
        _, e_vir = virial(s["M_halo"], z)
        E_bind = e_vir * s["M_CGM"]
        base = dict(s, E_th=0.6 * E_bind, E_kin=0.2 * E_bind)

        def vents(E_CR, base=base, z=z):
            return evaluate(z, dict(base, E_CR=E_CR), theta_of())[0]["dM_out"]

        assert vents(0.39 * E_bind) == 0.0      # 0.8 + 0.195 < 1
        assert vents(0.41 * E_bind) > 0.0       # 0.8 + 0.205 > 1


def test_cosmic_ray_pressure_slows_the_cooling_flow():
    """P_cr = E_CR / (3 V) equals the pressure of turbulence with v^2 = E_CR / M_CGM;
    the infall time grows by sqrt(1 + v_CR^2 / V^2), with V the virial velocity (or
    V_max with the NFW timescales)."""
    for z, s in draws(6, hot=False):
        R, _ = virial(s["M_halo"], z)
        v_vir2 = G * s["M_halo"] / R
        f, _ = evaluate(z, s, theta_of())
        none, _ = evaluate(z, dict(s, E_CR=0.0), theta_of())
        v_CR2 = s["E_CR"] / s["M_CGM"]
        assert rel(f["v_CR"] ** 2, v_CR2) < 1e-9
        assert rel(f["t_ff"] / none["t_ff"], np.sqrt(1 + v_CR2 / v_vir2)) < 1e-9
        heavy, _ = evaluate(z, dict(s, E_CR=30 * s["E_CR"]), theta_of())
        assert heavy["dM_cool"] < f["dM_cool"] < none["dM_cool"]


def test_no_cosmic_ray_terms_without_cosmic_rays():
    for z, s in draws(3):
        gas = dict(s, E_CR=0.0)
        for model in ("hybrid", "turb"):
            f = physics.fluxes(z, gas, gas["M_halo"], theta_of(), model=model,
                               cooling="simple")
            assert all(float(f[k]) == 0.0 for k in physics.NO_COSMIC_RAYS)
            assert float(f["v_CR"]) == 0.0


@pytest.mark.slow
def test_run_settles_where_injection_balances_the_losses():
    """A 1e12 Msun halo: E_CR stays positive, CRs make fewer stars than the same model
    without them, and at z = 0 the reservoir is within a factor of a few of
    injection times the loss time."""
    base = dict(enable_turbulence=True, eta_M_norm=0.5, eta_M_beta=0.0, eta_E_A=0.1,
                eta_E_lambda=0.0)
    cr = run_single_halo(1e12, 6.0, params={**base, "enable_cosmic_rays": True}, n_save=40)
    no = run_single_halo(1e12, 6.0, params=base, n_save=40)
    assert np.all(cr["E_CR"][1:] > 0)
    assert cr["M_star"][-1] < no["M_star"][-1]
    theta = theta_of(**base, enable_cosmic_rays=True)
    s = {k: cr[k][-1] * M_SUN for k in ("M_halo", "M_CGM", "M_ISM", "M_star", "M_Z_CGM",
                                         "M_Z_ISM", "M_fount", "M_Z_fount", "M_BH")}
    s["J_ISM"] = cr["J_ISM"][-1] * M_SUN * 1e3 * PC * 1e5
    s.update(E_th=cr["E_th"][-1], E_kin=cr["E_kin"][-1], E_CR=cr["E_CR"][-1])
    f = physics.fluxes(0.0, s, 1e12 * M_SUN, theta, model="turbcr",
                       cooling_table=cr["cooling_table"])
    losses = sum(float(f[k]) for k in ("dE_CR_diff", "dE_CR_stream", "dE_CR_heat",
                                       "dE_CR_coll", "dE_out_CR"))
    assert 0.3 < float(f["dE_wind_CR"]) / losses < 3.0
