"""The CGM-galaxy model of Pandya et al. 2023 (arXiv:2211.09755), model ``fire2``.

The CGM has a thermal and a turbulent energy reservoir. Compared with the ``turb``
model, which only borrows that split, every closure here is the paper's:

* specific energies are (3/2) k T / (mu m_p), with mu = 0.59, and the binding
  energy of the CGM is (3/2) k T_vir / (mu m_p) per unit mass;
* the gas follows n(r) = n_0 (r / R_vir)^alpha_n at one temperature T_0 between
  0.1 R_vir and R_vir, and the cooling rate is the integral of n^2 Lambda over it;
* the cooling flow runs on t_cool,eff + t_ff,eff with
  t_cool,eff = E_th / (Edot_cool - Edot_diss) and the NFW free-fall time at R_max,
  lengthened by turbulent support;
* an over-pressurised CGM vents on R_vir / V_vir;
* cosmic accretion is reduced by a prescribed preventive factor and by the UV
  background (Okamoto+08);
* winds carry Mdot_wind v_B^2 and the metallicity of the ISM; all new metals are
  released into the ISM;
* t_dep, eta_M, v_B, Z_in, the thermal fractions of accretion and winds and the
  eddy scale R_turb(t) are the paper's fits to the FIRE-2 simulations.

``closure`` is the model for explicit halo properties and parameters (the form of
the paper's equilibrium test, its Section 3); ``fluxes`` evaluates the FIRE-2 fits
and calls it. Not from the paper: the halo history and concentration (the paper
uses those of each simulated halo; here the accretion law of the other models and
a constant ``c_NFW``); no cooling flow while dissipation exceeds cooling (the paper
does not say what it does when t_cool,eff is negative); and the mass scale of the UV
suppression. The paper cites the filtering mass of Kravtsov+04 but quotes values
(1e8 Msun at z = 4, 8e9 Msun at z = 0) that are those of the characteristic mass of
Okamoto+08, 5 to 60 times lower; ``characteristic_mass`` follows the quoted values
and ``filtering_mass`` is the Kravtsov+04 fit.

All quantities are CGS.
"""
import jax.numpy as jnp
import numpy as np

from .constants import GYR, H0_KMS_MPC, K_B, M_P, M_SUN, OMEGA_M, Z_SUN, G
from .cooling import get_table, simple_cooling
from .cosmology import age_of_z
from .physics import (
    GAMMA_SHARE,
    NO_COSMIC_RAYS,
    agn_terms,
    calorimetric_fraction,
    cosmic_ray_terms,
    disc_terms,
    fountain_terms,
    halo_accretion,
    nfw_vmax,
    r_vir,
    specific_velocity,
    wind_escape_terms,
)

MU_P23 = 0.59 * M_P
KM = 1e5
V_PIVOT = 125.0 * KM            # pivot of the FIRE-2 fits
Z_TABLE_MAX = 8.989             # Lambda = 0 above the last Wiersma+09 table
Z_OVERLAP, Z_REION, ALPHA_REION = 8.0, 7.0, 6.0     # Kravtsov+04, Appendix B
Z_UVB = 9.0                     # reionisation in Okamoto+08
# Gauss-Legendre nodes for the radial integral of the cooling rate, in ln r
_GL_X, _GL_W = (jnp.asarray(a) for a in np.polynomial.legendre.leggauss(16))


# ---------------------------------------------------------------- UV background
def filtering_mass(z):
    """Filtering mass [g] of Gnedin (2000) in the fit of Kravtsov+04 (their Eqs. B1-B2),
    for reionisation between z = 8 and z = 7."""
    a = 1.0 / (1.0 + z)
    ao, ar, al = 1.0 / (1.0 + Z_OVERLAP), 1.0 / (1.0 + Z_REION), ALPHA_REION
    early = 3.0 * a / ((2.0 + al) * (5.0 + 2.0 * al)) * (a / ao) ** al

    def head(x):         # the term shared by the two later stages
        return ao ** 2 * (1.0 / (2.0 + al) - 2.0 * (x / ao) ** -0.5 / (5.0 + 2.0 * al))

    def tail(x, a_ref):
        return a_ref ** 2 / 10.0 * (5.0 - 4.0 * (x / a_ref) ** -0.5)

    a_mid = jnp.clip(a, ao, None)
    mid = 3.0 / a_mid * (head(a_mid) + a_mid ** 2 / 10.0 - tail(a_mid, ao))
    a_late = jnp.clip(a, ar, None)
    late = 3.0 / a_late * (head(a_late) + tail(a_late, ar) - tail(a_late, ao)
                           + a_late * ar / 3.0
                           - ar ** 2 / 3.0 * (3.0 - 2.0 * (a_late / ar) ** -0.5))
    f = jnp.where(a <= ao, early, jnp.where(a <= ar, mid, late))
    h = H0_KMS_MPC / 100.0
    M_J0 = 2.5e11 / h / jnp.sqrt(OMEGA_M) * (MU_P23 / M_P) ** -1.5 * M_SUN
    return M_J0 * f ** 1.5


def characteristic_mass(z):
    """Halo mass [g] that has lost half of its baryons to photoheating, Okamoto+08:
    6.49e9 / h Msun at z = 0 and 1e7 / h Msun just after reionisation at z = 9
    (their Section 3), joined by a power law in 1 + z. That gives 1e8 Msun at z = 4,
    the value quoted by Pandya+23. Only meaningful below z = 9."""
    h = H0_KMS_MPC / 100.0
    lg = jnp.log10(6.49e9 / h) + (jnp.log10(1.0 + z) / jnp.log10(1.0 + Z_UVB)
                                  * jnp.log10(1e7 / 6.49e9))
    return 10.0 ** lg * M_SUN


def f_UV(M_halo, z, alpha=2.0):
    """Baryon fraction of a halo relative to the cosmic mean, Okamoto+08 Eq. 1; one
    before reionisation."""
    x = M_halo / characteristic_mass(jnp.minimum(z, Z_UVB))
    f = (1.0 + (2.0 ** (alpha / 3.0) - 1.0) * x ** -alpha) ** (-3.0 / alpha)
    return jnp.where(z > Z_UVB, 1.0, f)


# ---------------------------------------------------------------- FIRE-2 fits
def fire2_fits(v_vir, z, t, r_vir_, r_max):
    """The fitted parameters of Pandya+23 Section 4.3 for virial velocity v_vir [cm/s],
    redshift z and cosmic time t [s]."""
    v = v_vir / V_PIVOT
    lz = jnp.log10(1.0 + z)
    lv = jnp.log10(v_vir / KM)
    return dict(
        t_dep=10 ** 0.46 * v ** (-3.0 + 2.4 * lz) * (1.0 + z) ** -0.7 * GYR,
        eta_M=10 ** -0.2 * v ** (-3.7 + 4.2 * lz) * (1.0 + z) ** 2.4,
        v_B=10 ** 2.36 * v ** (1.0 - 0.3 * lz) * (1.0 + z) ** -0.24 * KM,
        Z_in=10 ** -0.6 * v ** (2.2 + 0.1 * lz) * (1.0 + z) ** -1.3 * Z_SUN,
        f_prev=0.25 + (0.96 - 0.25) / (1.0 + jnp.exp(-7.13 * (lv - 1.88))),
        f_th_acc=jnp.minimum(
            10 ** -0.17 * v ** (-0.28 - 0.87 * lz) * (1.0 + z) ** -0.66, 1.0),
        f_th_wind=0.35 + (1.0 - 0.35) / (1.0 + jnp.exp(20.88 * (lv - 1.5))),
        R_turb_early=r_vir_, R_turb_late=r_max, t_gyr=t / GYR,
    )


def eddy_scale(r_early, r_late, t_gyr, theta):
    """R_turb(t): from r_early (R_vir) to r_late (R_max) around the pivot time."""
    return r_late + (r_early - r_late) / (
        1.0 + jnp.exp(theta["fire_Rturb_slope"] * (t_gyr - theta["fire_Rturb_pivot"])))


# ---------------------------------------------------------------- the model
def cgm_profile(M_CGM, E_th, rvir, alpha_n, r0_fraction):
    """(n_0, T_0): normalisation at R_vir of n(r) = n_0 (r / R_vir)^alpha_n and the
    temperature, from M_CGM and E_th held between r0_fraction R_vir and R_vir
    (Pandya+23 Eqs. 22-23 with alpha_T = 0)."""
    p = 3.0 + alpha_n
    n0 = p * M_CGM / (4.0 * jnp.pi * MU_P23 * rvir ** 3 * (1.0 - r0_fraction ** p))
    T0 = (2.0 / 3.0) * (MU_P23 / K_B) * E_th / M_CGM
    return n0, T0


def cooling_rate(n0, T0, Z, z, rvir, alpha_n, r0_fraction, theta, cooling, cooling_table):
    """Edot_cool = int 4 pi r^2 n(r)^2 Lambda dr over the profile (their Eq. 24), by
    Gauss-Legendre quadrature in ln r. The tabulated Lambda is zero above z = 8.989.

    The tables hold Lambda / n_H^2 and are multiplied here by the total particle
    density squared, n^2 = 5.1 n_H^2. That is the paper's Eq. 24 as printed, and is
    deliberate."""
    ln0 = jnp.log(r0_fraction)
    u = 0.5 * (_GL_X + 1.0) * (0.0 - ln0) + ln0         # ln(r / R_vir)
    x = jnp.exp(u)
    n = n0 * x ** alpha_n
    if cooling == "simple":
        lam = simple_cooling(T0, theta) * jnp.ones_like(n)
    else:
        nH = n * MU_P23 / (M_P / 0.75)
        lam = get_table(cooling_table).cooling(T0 * jnp.ones_like(n), nH, Z, z)
        lam = jnp.where(z > Z_TABLE_MAX, 0.0, lam)
    integrand = 4.0 * jnp.pi * (rvir * x) ** 3 * n ** 2 * lam       # per d ln r
    return jnp.maximum(0.5 * (0.0 - ln0) * jnp.sum(_GL_W * integrand), 0.0)


def closure(s, *, M_halo, rvir, c_NFW, dM_gross, z, t_dep, eta_M, v_B, Z_in, f_prev,
            f_uv, f_th_acc, f_th_wind, R_turb, theta, cooling="wiersma",
            cooling_table=None, cosmic_rays=False):
    """Every exchange term of Pandya+23 Eq. 1 for the state ``s`` and explicit halo
    properties and parameters. Returns the same keys as ``physics.fluxes``.

    With ``cosmic_rays`` (the 'fire2cr' model) the CGM also holds a cosmic-ray energy
    E_CR, with the sources and losses of ``physics.cosmic_ray_terms``. It slows the
    cooling flow through its pressure, counts half towards over-pressurisation and is
    vented with the gas. This part is not in Pandya+23.
    """
    M_CGM, M_ISM = s["M_CGM"], s["M_ISM"]
    E_th, E_kin = s["E_th"], s["E_kin"]
    E_CR = s["E_CR"] if cosmic_rays else 0.0 * E_th
    alpha_n, r0f = -theta["alpha"], theta["r0_fraction"]
    v_vir = jnp.sqrt(G * M_halo / rvir)
    e_vir = 0.75 * v_vir ** 2                   # (3/2) k T_vir / (mu m_p)
    Z_CGM, Z_ISM = s["M_Z_CGM"] / M_CGM, s["M_Z_ISM"] / M_ISM

    # cosmic accretion
    dM_in = f_prev * f_uv * theta["f_b"] * dM_gross
    dE_in = e_vir * dM_in

    # CGM structure, cooling and turbulent dissipation
    n0, T0 = cgm_profile(M_CGM, E_th, rvir, alpha_n, r0f)
    dE_cool = cooling_rate(n0, T0, Z_CGM, z, rvir, alpha_n, r0f, theta, cooling,
                           cooling_table)
    v_turb = specific_velocity(E_kin, M_CGM)
    dE_diss = E_kin * v_turb / R_turb

    # cooling flow on t_cool,eff + t_ff,eff; none while dissipation exceeds cooling
    v_max, r_max = nfw_vmax(M_halo, rvir, c_NFW)
    v_CR = specific_velocity(0.5 * E_CR, M_CGM)      # P_cr = E_CR / (3 V)
    tff = (r_max / v_max) * jnp.sqrt(1.0 + (v_turb ** 2 + v_CR ** 2) / v_max ** 2)
    t_cool = E_th / jnp.maximum(dE_cool - dE_diss, E_th * 1e-20)
    dM_cool = M_CGM / (t_cool + tff)

    # star formation and winds
    dM_SFR = M_ISM / t_dep
    dM_wind = eta_M * dM_SFR
    fount = fountain_terms(s, dM_wind, Z_ISM * dM_wind, v_B, M_halo, rvir, theta)
    esc = wind_escape_terms(
        (2.0 / 3.0) * (E_th + E_kin) + E_CR / 3.0, dM_wind - fount["dM_fount_in"],
        Z_ISM * dM_wind - fount["dMZ_fount_in"],
        fount["wind_energy_factor"] * dM_wind * v_B ** 2, rvir, theta)
    dE_wind = fount["wind_energy_factor"] * dM_wind * v_B ** 2 - esc["dE_wind_esc"]
    agn = agn_terms(M_halo, dM_cool, Z_CGM, theta, cosmic_rays)
    disc = disc_terms(s, M_halo, rvir, dM_cool - agn["dM_BH_acc"],
                      (1.0 - theta["f_rec"]) * dM_SFR + dM_wind - fount["dM_fount_ret"],
                      theta)

    # venting of an over-pressurised CGM on the halo dynamical time. CRs count half
    # towards the excess (virial theorem) and leave with the gas.
    E_total = E_th + E_kin + E_CR
    E_eff = E_total - 0.5 * E_CR
    dE_out = jnp.maximum(E_eff - e_vir * M_CGM, 0.0) * v_vir / rvir * (E_total / E_eff)
    dM_out = dE_out * M_CGM / E_total
    f_th, f_kin = E_th / E_total, E_kin / E_total

    zero = 0.0 * dM_in
    if cosmic_rays:
        # P / rho = (2/3) E_th / M here, where physics.py has E_th / M
        cr = cosmic_ray_terms(E_CR, (2.0 / 3.0) * E_th, M_CGM, rvir, theta)
        f_cal = calorimetric_fraction(disc["Sigma_gas"], theta)
        dE_SN = theta["E_SN_per_mass"] * dM_SFR
        dE_wind_CR = theta["eta_CR"] * (1.0 - f_cal) * dE_SN
        L_gamma = GAMMA_SHARE * f_cal * theta["eta_CR"] * dE_SN
    else:
        cr, f_cal, dE_wind_CR, L_gamma = dict.fromkeys(NO_COSMIC_RAYS, zero), zero, zero, zero
    return dict(
        # diagnostics
        r_vir=rvir, T_vir=(2.0 / 3.0) * (MU_P23 / K_B) * e_vir, T_CGM=T0, n_0=n0,
        Z_CGM=Z_CGM, Z_ISM=Z_ISM, eta_M=eta_M,
        eta_E=eta_M * v_B ** 2 / theta["E_SN_per_mass"], f_prevent=f_prev * f_uv,
        t_cool=t_cool, t_ff=tff, v_turb=v_turb, v_CR=v_CR, R_turb=R_turb,
        f_cal=f_cal, L_gamma=L_gamma,
        # mass
        dM_halo=dM_gross, dM_in=dM_in, dM_cool=dM_cool, dM_SFR=dM_SFR,
        dM_wind=dM_wind, dM_out=dM_out,
        # energy
        dE_in_th=f_th_acc * dE_in, dE_in_kin=(1.0 - f_th_acc) * dE_in,
        dE_wind_th=f_th_wind * dE_wind, dE_wind_kin=(1.0 - f_th_wind) * dE_wind,
        dE_wind_CR=dE_wind_CR, dE_cool=dE_cool, dE_diss=dE_diss, **cr,
        dE_out_th=f_th * dE_out, dE_out_kin=f_kin * dE_out,
        dE_out_CR=(E_CR / E_total) * dE_out,
        # metals
        dMZ_in=Z_in * dM_in, dMZ_cool=Z_CGM * dM_cool, dMZ_yield_CGM=zero,
        dMZ_yield_ISM=theta["y_SN"] * dM_SFR, dMZ_wind=Z_ISM * dM_wind,
        dMZ_out=Z_CGM * dM_out, dMZ_locked=Z_ISM * (1.0 - theta["f_rec"]) * dM_SFR,
        **fount, **esc, **agn, **disc,
    )


def fluxes(z, s, M_halo_z0, theta, *, cooling="wiersma", cooling_table=None,
           model="fire2", halo=None, **_):
    """``closure`` with the FIRE-2 fits, for a halo growing by the accretion law of
    the other models."""
    M_halo = s["M_halo"]
    if halo is not None:        # tabulated accretion history: (dM/dt, c_NFW)
        theta = {**theta, "c_NFW": halo[1]}
    rvir = r_vir(M_halo, z, theta)
    v_vir = jnp.sqrt(G * M_halo / rvir)
    _, r_max = nfw_vmax(M_halo, rvir, theta["c_NFW"])
    fit = fire2_fits(v_vir, z, age_of_z(z), rvir, r_max)
    tilt = v_vir / (theta["fire_slope_pivot"] * 1e5)    # extra power laws in V_vir
    return closure(
        s, M_halo=M_halo, rvir=rvir, c_NFW=theta["c_NFW"],
        dM_gross=halo_accretion(M_halo, z, theta) if halo is None else halo[0], z=z,
        t_dep=theta["fire_tdep_scale"] * tilt ** theta["fire_tdep_slope"] * fit["t_dep"],
        eta_M=(theta["fire_eta_M_scale"] * tilt ** theta["fire_eta_M_slope"]
               * (1.0 + z) ** theta["fire_eta_M_zslope"] * fit["eta_M"]),
        v_B=theta["fire_vB_scale"] * (1.0 + z) ** theta["fire_vB_zslope"] * fit["v_B"],
        Z_in=fit["Z_in"],
        f_prev=fit["f_prev"], f_uv=f_UV(M_halo, z),
        f_th_acc=fit["f_th_acc"], f_th_wind=fit["f_th_wind"],
        R_turb=eddy_scale(fit["R_turb_early"], fit["R_turb_late"], fit["t_gyr"], theta),
        theta=theta, cooling=cooling, cooling_table=cooling_table,
        cosmic_rays=model == "fire2cr")
