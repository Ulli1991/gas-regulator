"""Right-hand side of the gas-regulator model.

Models
------
baseline  Carr+23 as published: thermal CGM, metals by their Eq. 20 (no ISM metal
        reservoir; the CGM receives eta_Z y_SN SFR directly).
hybrid  Carr+23 masses and energy with an ISM metal reservoir: a share eta_Z of the
        yield goes to the CGM, the rest to the ISM, and winds carry ISM metals.
turb    hybrid with the CGM energy split into thermal and turbulent parts
        (inspired by, but not identical to, Pandya+23).
turbcr  turb plus a cosmic-ray energy reservoir with diffusive and streaming escape,
        streaming and collisional heating of the gas, and pressure support; see
        ``cosmic_ray_terms``.
fire2   Pandya+23 as published, with its FIRE-2 fits; implemented in ``fire2.py``.

All functions take and return CGS quantities and are pure JAX. ``fluxes`` returns
every exchange term by name, so the conservation budgets can be checked term by
term; ``derivatives`` assembles them into the time derivatives of the state.

State (CGS): M_halo, M_CGM, M_ISM, M_star [g]; E_th, E_kin, E_CR [erg];
M_Z_CGM, M_Z_ISM [g]; M_fount, M_Z_fount [g]. E_kin is evolved by the 'turb',
'turbcr' and 'fire2' models, E_CR by 'turbcr' only and M_Z_ISM by all but
'baseline'; they are zero otherwise.

Fountain (every model; off by default): a share of the wind mass does not reach the
CGM. It is held in M_fount, with its metals in M_Z_fount, and returns to the ISM
after ``tau_fountain`` halo dynamical times. See ``fountain_terms``.

Three further one-zone additions are in every model. The last two are off by default.

J_ISM [g cm^2/s]  angular momentum of the ISM, which sets the size of the gas disc
                  and its surface density (``disc_terms``).
wind escape       a wind whose termination shock would lie outside r_vir leaves
                  the halo with its mass, metals and energy (``wind_escape_terms``).
M_BH [g]          a central black hole fed by a share of the cooling flow, heating
                  the CGM and injecting cosmic rays (``agn_terms``).
"""
import jax.numpy as jnp

from .constants import C_LIGHT, GYR, K_B, KPC, M_P, M_SUN, MU, MU_H, YEAR, G
from .cooling import get_table, simple_cooling
from .cosmology import rho_crit

FOUNTAIN_KEYS = ("M_fount", "M_Z_fount")
STATE_KEYS = {
    "baseline": ("M_halo", "M_CGM", "M_ISM", "M_star", "E_th", "M_Z_CGM"),
    "hybrid": ("M_halo", "M_CGM", "M_ISM", "M_star", "E_th", "M_Z_CGM", "M_Z_ISM"),
    "turb": ("M_halo", "M_CGM", "M_ISM", "M_star", "E_th", "E_kin", "M_Z_CGM", "M_Z_ISM"),
    "turbcr": ("M_halo", "M_CGM", "M_ISM", "M_star", "E_th", "E_kin", "E_CR",
               "M_Z_CGM", "M_Z_ISM"),
    "fire2": ("M_halo", "M_CGM", "M_ISM", "M_star", "E_th", "E_kin", "M_Z_CGM", "M_Z_ISM"),
    "fire2cr": ("M_halo", "M_CGM", "M_ISM", "M_star", "E_th", "E_kin", "E_CR",
                "M_Z_CGM", "M_Z_ISM"),
}
EXTRA_KEYS = ("M_BH", "J_ISM")
STATE_KEYS = {m: keys + FOUNTAIN_KEYS + EXTRA_KEYS for m, keys in STATE_KEYS.items()}
J_UNIT = M_SUN * KPC * 1e7        # Msun kpc (100 km/s): the unit J_ISM is evolved in
ENERGY_KEYS = ("E_th", "E_kin", "E_CR")


# ---------------------------------------------------------------- halo
def r_vir(M_halo, z, theta):
    return (3.0 * M_halo / (4.0 * jnp.pi * theta["Delta_vir"] * rho_crit(z))) ** (1.0 / 3.0)


def T_vir(M_halo, rvir):
    """k T_vir = (mu / 2) G M / r_vir."""
    return (MU / (2.0 * K_B)) * G * M_halo / rvir


def t_ff(M_halo, rvir):
    """Free-fall time at the mean halo density."""
    rho_mean = 3.0 * M_halo / (4.0 * jnp.pi * rvir ** 3)
    return jnp.sqrt(3.0 * jnp.pi / (32.0 * G * rho_mean))


def halo_accretion(M_halo, z, theta):
    """dM_halo/dt [g/s]."""
    M12 = M_halo / (1e12 * M_SUN)
    return (theta["halo_accr_norm"] * M_halo * M12 ** theta["halo_accr_M_exp"]
            * ((1.0 + z) / 3.0) ** theta["halo_accr_z_exp"] / GYR)


def nfw_vmax(M_halo, rvir, c_NFW):
    """(V_max, R_max) of an NFW halo of concentration c_NFW."""
    v_vir = jnp.sqrt(G * M_halo / rvir)
    r_max = 2.16 * rvir / c_NFW
    x = r_max / rvir
    g_c = jnp.log(1.0 + c_NFW) - c_NFW / (1.0 + c_NFW)
    cx = c_NFW * x
    g_cx = jnp.log(1.0 + cx) - cx / (1.0 + cx)
    return v_vir * jnp.sqrt(g_cx / (x * g_c)), r_max


# ---------------------------------------------------------------- CGM
def power_integral(x, p):
    """(x^p - 1) / p, the integral of t^(p - 1) from 1 to x. Near p = 0, where it
    tends to ln x, its series is used, so value and gradient are finite there."""
    lnx = jnp.log(x)
    u = p * lnx
    small = jnp.abs(u) < 1e-4
    u_safe = jnp.where(small, 1.0, u)
    return lnx * jnp.where(small, 1.0 + u / 2.0 + u ** 2 / 6.0, jnp.expm1(u_safe) / u_safe)


def rho_0(M_CGM, rvir, theta):
    """Normalisation of rho(r) = rho_0 (r / r_0)^-alpha holding M_CGM in [r_0, r_vir]."""
    r0 = theta["r0_fraction"] * rvir
    return M_CGM / (4.0 * jnp.pi * r0 ** 3 * power_integral(rvir / r0, 3.0 - theta["alpha"]))


def cooling_rate(rho0, rvir, T, Z, z, theta, cooling, cooling_table=None):
    """Radiative loss rate of the CGM [erg/s]: the integral of n_H^2 Lambda over the
    power-law profile, with Lambda evaluated at r_cool_fraction * r_vir. Net heating
    (Lambda < 0) is clipped to zero."""
    alpha = theta["alpha"]
    r0 = theta["r0_fraction"] * rvir
    x = rvir / r0
    nH_char = rho0 * (theta["r_cool_fraction"] * rvir / r0) ** (-alpha) / MU_H
    if cooling == "simple":
        lam = simple_cooling(T, theta)
    else:
        lam = get_table(cooling_table).cooling(T, nH_char, Z, z)
    profile = power_integral(x, 3.0 - 2.0 * alpha)
    dE = 4.0 * jnp.pi * rho0 ** 2 * r0 ** 3 * (lam / MU_H ** 2) * profile
    return jnp.maximum(dE, 0.0)


def sound_speed(T):
    return jnp.sqrt(5.0 * K_B * T / (3.0 * MU))


def t_dep(M_star, z, theta):
    """Gas depletion time of the ISM [s]."""
    m = jnp.maximum(M_star / M_SUN, theta["t_dep_Mstar_floor"])
    return (theta["t_dep_norm"] * m ** theta["t_dep_M_exp"]
            * (1.0 + z) ** theta["t_dep_z_exp"] * YEAR)


def specific_velocity(E, M):
    """sqrt(2 E / M); the 1e-20 floor keeps the gradient finite at E = 0."""
    return jnp.sqrt(2.0 * jnp.maximum(E, 0.0) / M + 1e-20)


# ---------------------------------------------------------------- loadings
def loadings(M_halo_z0, z, theta):
    """(eta_M, eta_E) for a halo of z = 0 mass M_halo_z0 [g] at redshift z."""
    m12 = M_halo_z0 / (1e12 * M_SUN)
    eta_M = theta["eta_M_norm"] * m12 ** (-theta["eta_M_beta"])
    eta_E = (theta["eta_E_A"] * m12 ** (-theta["eta_E_lambda"])
             * (1.0 + z) ** theta["eta_E_gamma"])
    return eta_M, eta_E


# ---------------------------------------------------------------- cosmic rays
# Collisional losses of GeV protons per unit volume, Lambda (n_n + 0.28 n_e) e_cr with
# Lambda = 5.8e-16 cm^3/s: hadronic on nucleons and Coulomb on electrons (Guo & Oh
# 2008, as used by Chan+19 and Hopkins+20). A sixth of the hadronic loss and all of
# the Coulomb loss heat the gas; the rest leaves as gamma rays and neutrinos.
LAMBDA_CR = 5.8e-16
COULOMB_SHARE = 0.28
HADRONIC_HEAT_SHARE = 1.0 / 6.0
ELECTRONS_PER_NUCLEON = 0.875      # fully ionised, X = 0.75
# share of the collisional loss that emerges as gamma rays: the hadronic part of the
# total, of which a third goes to neutral pions
GAMMA_SHARE = (1.0 / 3.0) / (1.0 + COULOMB_SHARE * ELECTRONS_PER_NUCLEON)


def calorimetric_fraction(sigma_gas, theta):
    """Share of the injected CR energy lost to collisions inside the galaxy before
    the CRs escape: Sigma_gas / (Sigma_gas + Sigma_crit), the ratio of the escape
    time to the sum of escape and collisional loss times, both of which scale with
    the gas column. Sigma_gas [g/cm^2] is the mean surface density inside the
    half-mass radius of the gas disc (``disc_terms``)."""
    return sigma_gas / (sigma_gas + theta["Sigma_crit_CR"])


def cosmic_ray_terms(E_CR, E_th, M_CGM, rvir, theta):
    """Loss and heating rates [erg/s] of a cosmic-ray energy E_CR in the CGM.

    The diffusivity is kappa(r) = kappa_CR (r / kappa_CR_radius)^d with
    d = kappa_CR_slope (0 <= d < 2; d = 0 is a constant). The CRs are taken to follow
    the steady profile of diffusion from a central source of power L,
    e_cr = L / (4 pi (1 + d) kappa(r) r) ~ r^-p with p = 1 + d, which holds
    E_CR = L r_vir^2 / ((1 + d) (2 - d) kappa(r_vir)) inside r_vir.

    diff    diffusive escape, E_CR / t_diff with
            t_diff = r_vir^2 / ((1 + d) (2 - d) kappa(r_vir)).
    stream  escape by streaming through r_vir at v_st = f_CR_stream v_A, carrying the
            enthalpy (4/3) e_cr: (4/3) (3 - p) v_st E_CR / r_vir for that profile.
    heat    streaming heating of the gas, the volume integral of v_st |grad P_cr|
            between r_0 and r_vir: (p (3 - p) / 3) g v_st E_CR / r_vir with
            g = (1 - x_0^(2 - p)) / (2 - p), x_0 = r0_fraction. Lost by the CRs,
            gained by E_th.
    coll    hadronic and Coulomb losses at the mean CGM density; ``coll_heat`` of
            it heats the gas.

    The Alfven speed follows from the plasma beta of the CGM,
    v_A = sqrt(2 P_th / (beta rho)) with P_th / rho = E_th / M_CGM. Adiabatic work on
    the growing halo is left out, as it is for the gas.
    """
    E = jnp.maximum(E_CR, 0.0)
    v_st = theta["f_CR_stream"] * jnp.sqrt(2.0 * E_th / (theta["beta_plasma"] * M_CGM))
    x0 = theta["r0_fraction"]
    n_n = M_CGM / ((4.0 * jnp.pi / 3.0) * rvir ** 3 * (1.0 - x0 ** 3)) / M_P
    hadronic = LAMBDA_CR * n_n * E
    coulomb = COULOMB_SHARE * LAMBDA_CR * ELECTRONS_PER_NUCLEON * n_n * E
    d = theta["kappa_CR_slope"]
    p = 1.0 + d
    kappa_vir = theta["kappa_CR"] * (rvir / theta["kappa_CR_radius"]) ** d
    g = -power_integral(x0, 2.0 - p)       # (1 - x0^(2 - p)) / (2 - p)
    return dict(
        dE_CR_diff=(1.0 + d) * (2.0 - d) * kappa_vir * E / rvir ** 2,
        dE_CR_stream=(4.0 / 3.0) * (3.0 - p) * v_st * E / rvir,
        dE_CR_heat=(p * (3.0 - p) / 3.0) * g * v_st * E / rvir,
        dE_CR_coll=hadronic + coulomb,
        dE_CR_coll_heat=HADRONIC_HEAT_SHARE * hadronic + coulomb)


NO_COSMIC_RAYS = dict(dE_CR_diff=0.0, dE_CR_stream=0.0, dE_CR_heat=0.0, dE_CR_coll=0.0,
                      dE_CR_coll_heat=0.0)


# ---------------------------------------------------------------- fountain
def fountain_terms(s, dM_wind, dMZ_wind, v_B, M_halo, rvir, theta):
    """The part of the wind that falls back to the ISM without joining the CGM.

    The share is ``f_fountain`` plus, weighted by ``f_fountain_wind``, the fraction
    of winds that do not reach 0.1 r_vir in a grid of two-phase CC85_turbulence
    winds: 1 / (1 + (x / x_half)^slope) with x = v_B / V_vir, the wind's Bernoulli
    velocity over the halo's virial velocity. The gas returns after ``tau_fountain``
    halo dynamical times r_vir / V_vir. ``fountain_energy_share`` of the energy of
    that gas is lost with it; the rest still heats the CGM.
    """
    v_vir = jnp.sqrt(G * M_halo / rvir)
    x = jnp.maximum(v_B / v_vir, 1e-10)
    fall_back = 1.0 / (1.0 + (x / theta["fountain_x_half"]) ** theta["fountain_slope"])
    share = theta["f_fountain"] + (theta["f_fountain_wind"] * (1.0 - theta["f_fountain"])
                                   * fall_back)
    t_ret = theta["tau_fountain"] * rvir / v_vir
    return dict(
        f_fountain=share, t_fountain=t_ret,
        wind_energy_factor=1.0 - theta["fountain_energy_share"] * share,
        dM_fount_in=share * dM_wind, dM_fount_ret=s.get("M_fount", 0.0) / t_ret,
        dMZ_fount_in=share * dMZ_wind, dMZ_fount_ret=s.get("M_Z_fount", 0.0) / t_ret)


# ---------------------------------------------------------------- gas disc
HALF_MASS_RADII = 1.678      # half-mass radius of an exponential disc / scale length


def disc_terms(s, M_halo, rvir, dM_to_ISM, dM_from_ISM, theta):
    """Size of the gas disc from the angular momentum of the ISM (Mo, Mao & White 1998).

    Gas reaching the ISM from the cooling flow carries the halo's specific angular
    momentum j_halo = sqrt(2) lambda_spin V_vir r_vir; gas leaving the ISM (stars
    locked up, winds, black-hole accretion) and fountain gas coming back carry the
    disc's current mean j = J_ISM / M_ISM. An exponential disc on a flat rotation
    curve V_vir has scale length r_d = j / (2 V_vir), so a disc in step with its halo
    has r_d = lambda_spin r_vir / sqrt(2). Sigma_gas is the mean surface density
    inside the half-mass radius 1.678 r_d.

    dM_to_ISM is the cooling-flow rate reaching the ISM, dM_from_ISM the net rate
    at which ISM gas leaves at the disc's own j.
    """
    v_vir = jnp.sqrt(G * M_halo / rvir)
    j_halo = jnp.sqrt(2.0) * theta["lambda_spin"] * v_vir * rvir
    M_ISM = s["M_ISM"]
    # a disc without angular momentum on record (J_ISM = 0) is given the halo's
    J_ISM = s.get("J_ISM", 0.0)
    j_ISM = jnp.where(J_ISM > 0.0, J_ISM / M_ISM, j_halo)
    r_half = HALF_MASS_RADII * j_ISM / (2.0 * v_vir)
    return dict(
        j_halo=j_halo, j_ISM=j_ISM, r_disc=r_half,
        Sigma_gas=0.5 * M_ISM / (jnp.pi * r_half ** 2),
        dJ_ISM=j_halo * dM_to_ISM - j_ISM * dM_from_ISM)


# ---------------------------------------------------------------- wind escape
def wind_escape_terms(PV, dM_wind, dMZ_wind, dE_wind, rvir, theta):
    """The part of the wind that leaves the halo without heating the CGM.

    A wind of momentum flux pdot = sqrt(2 Mdot_wind Edot_wind) is stopped where its
    ram pressure equals the CGM pressure, r_ts^2 = pdot / (4 pi P_CGM). ``PV`` is
    that pressure times the halo volume: P_th V + (2/3) E_kin + E_CR / 3, where
    P_th V is E_th in the models that define E_th = M k T / mu and (2/3) E_th in
    the fire2 models. For x = r_ts / r_vir > 1 there is no
    shock inside the halo. The escaping share is
    ``wind_escape`` x^n / (1 + x^n), n = ``wind_escape_slope``; it takes its mass,
    metals and energy with it. dM_wind, dMZ_wind and dE_wind are the rates that
    would otherwise reach the CGM. Preventive feedback by the escaped wind outside
    r_vir is not modelled.
    """
    pdot = jnp.sqrt(2.0 * dM_wind * dE_wind + 1e-300)
    x2 = pdot * rvir / (3.0 * PV)                  # (r_ts / r_vir)^2
    xn = x2 ** (0.5 * theta["wind_escape_slope"])
    share = theta["wind_escape"] * xn / (1.0 + xn)
    return dict(f_wind_escape=share, r_ts=jnp.sqrt(x2) * rvir,
                dM_wind_esc=share * dM_wind, dMZ_wind_esc=share * dMZ_wind,
                dE_wind_esc=share * dE_wind)


# ---------------------------------------------------------------- black hole
def agn_terms(M_halo, dM_cool, Z_CGM, theta, cosmic_rays):
    """A central black hole fed by the cooling flow.

    A share ``f_BH`` S of the cooling flow is accreted instead of reaching the ISM,
    S = 1 / (1 + (M_halo_BH / M_halo)^BH_switch_slope) switching accretion on around
    the halo mass where supernova-driven outflows stop being buoyant (Bower+17).
    The hole keeps (1 - eps_r) of that mass. A power ``eps_AGN`` Mdot c^2 (radiative
    efficiency times coupling) goes into the CGM: the share ``f_CR_AGN`` as cosmic
    rays where the model has them, the rest as heat. No Eddington limit, seed or
    black-hole mass dependence.
    """
    switch = 1.0 / (1.0 + (theta["M_halo_BH"] / M_halo) ** theta["BH_switch_slope"])
    dM_acc = theta["f_BH"] * switch * dM_cool
    L = theta["eps_AGN"] * dM_acc * C_LIGHT ** 2
    f_cr = theta["f_CR_AGN"] if cosmic_rays else 0.0
    return dict(dM_BH_acc=dM_acc, dMZ_BH_acc=Z_CGM * dM_acc,
                dM_BH=(1.0 - theta["eps_r"]) * dM_acc,
                dE_AGN_th=(1.0 - f_cr) * L, dE_AGN_CR=f_cr * L)


# ---------------------------------------------------------------- fluxes
def fluxes(z, s, M_halo_z0, theta, *, model="baseline", use_nfw_ts=False,
           cooling="wiersma", cooling_table=None, halo=None):
    """All exchange terms at redshift z for the CGS state dict ``s``.

    Mass rates are in g/s and energy rates in erg/s. ``halo``, if given, is
    (dM_halo/dt [g/s], c_NFW) from a tabulated accretion history and replaces the
    accretion law and the constant concentration.
    """
    if halo is not None:
        theta = {**theta, "c_NFW": halo[1]}
    M_halo, M_CGM, M_ISM, M_star = s["M_halo"], s["M_CGM"], s["M_ISM"], s["M_star"]
    E_th, E_kin, E_CR = s["E_th"], s["E_kin"], s["E_CR"]
    turbulent = model in ("turb", "turbcr")
    cosmic_rays = model == "turbcr"
    ism_metals = model != "baseline"

    E_total = E_th + E_kin + E_CR
    T_CGM = (MU / K_B) * (E_th / M_CGM)
    Z_CGM = s["M_Z_CGM"] / M_CGM
    Z_ISM = s["M_Z_ISM"] / M_ISM if ism_metals else 0.0
    rvir = r_vir(M_halo, z, theta)
    Tvir = T_vir(M_halo, rvir)
    e_vir = K_B * Tvir / MU
    eta_M, eta_E = loadings(M_halo_z0, z, theta)

    dM_halo = halo_accretion(M_halo, z, theta) if halo is None else halo[0]
    dE_cool = cooling_rate(rho_0(M_CGM, rvir, theta), rvir, T_CGM, Z_CGM, z, theta,
                           cooling, cooling_table)
    dM_SFR = M_ISM / t_dep(M_star, z, theta)
    dM_wind = eta_M * dM_SFR
    dE_SN = dM_SFR * theta["E_SN_per_mass"]

    # turbulent dissipation E_kin v_turb / R_turb, and the support velocities
    if turbulent:
        v_turb = specific_velocity(E_kin, M_CGM)
        dE_diss = E_kin * v_turb / (theta["R_turb_fraction"] * rvir)
    else:
        v_turb, dE_diss = 0.0, 0.0
    # CR support velocity: P_cr = E_CR / (3 V) is the pressure of turbulence with
    # v^2 = E_CR / M_CGM (turbulence: P = (2/3) E_kin / V, v_turb^2 = 2 E_kin / M_CGM)
    v_CR = specific_velocity(0.5 * E_CR, M_CGM) if cosmic_rays else 0.0

    # cooling flow onto the ISM: M_CGM / (t_cool + t_ff); CR pressure slows the infall
    if use_nfw_ts and turbulent:
        v_max, r_max = nfw_vmax(M_halo, rvir, theta["c_NFW"])
        tff = (r_max / v_max) * jnp.sqrt(1.0 + (v_turb ** 2 + v_CR ** 2) / v_max ** 2)
        net_loss = dE_cool - dE_diss
    else:
        tff = t_ff(M_halo, rvir) * jnp.sqrt(1.0 + v_CR ** 2 / (G * M_halo / rvir))
        net_loss = dE_cool
    t_cool = E_th / jnp.maximum(net_loss, E_th * 1e-20)
    dM_cool = M_CGM / (t_cool + tff)

    # outflow of an over-pressurised CGM: the energy above virial leaves in a
    # sound-crossing time, carrying mass at the mean specific energy. CRs count half
    # in that comparison (the virial theorem weighs relativistic energy by 1 and
    # non-relativistic by 2): with E_eff = E_th + E_kin + E_CR / 2 the gas leaves at
    # Mdot_out / M_CGM = (c_s / r_vir) max(1 - e_vir M_CGM / E_eff, 0), and every
    # reservoir is carried out with it, Edot_out = E_total Mdot_out / M_CGM.
    E_eff = E_total - 0.5 * E_CR
    E_excess = jnp.maximum(E_eff - e_vir * M_CGM, 0.0)
    dE_out = E_excess * sound_speed(T_CGM) / rvir * (E_total / E_eff)
    dM_out = dE_out * M_CGM / E_total

    # preventive feedback: accretion is suppressed where the outflow carries more
    # than alpha_prevent times the energy of the unimpeded inflow
    dE_in_free = e_vir * theta["f_b"] * dM_halo
    f_prevent = jnp.minimum(
        theta["alpha_prevent"] * dE_in_free / jnp.maximum(dE_out, 1e-12 * dE_in_free + 1e-300),
        1.0)
    dM_in = theta["f_b"] * f_prevent * dM_halo
    dE_in = e_vir * dM_in

    # split of each energy flux between the thermal, kinetic and CR reservoirs
    if turbulent:
        f_acc, f_wind = theta["f_thermal_accretion"], theta["f_thermal_wind"]
        f_th = E_th / jnp.maximum(E_total, 1e-30)
        f_kin = E_kin / jnp.maximum(E_total, 1e-30)
    else:
        f_acc, f_wind, f_th, f_kin = 1.0, 1.0, 1.0, 0.0
    v_B = jnp.sqrt(eta_E * theta["E_SN_per_mass"] / jnp.maximum(eta_M, 1e-30))
    fount = fountain_terms(s, dM_wind, Z_ISM * dM_wind, v_B, M_halo, rvir, theta)
    dMZ_yield_CGM = theta["eta_Z"] * theta["y_SN"] * dM_SFR
    esc = wind_escape_terms(
        E_th + (2.0 / 3.0) * E_kin + E_CR / 3.0, dM_wind - fount["dM_fount_in"],
        Z_ISM * dM_wind - fount["dMZ_fount_in"] + dMZ_yield_CGM,
        fount["wind_energy_factor"] * eta_E * dE_SN, rvir, theta)
    dE_wind = fount["wind_energy_factor"] * eta_E * dE_SN - esc["dE_wind_esc"]
    agn = agn_terms(M_halo, dM_cool, Z_CGM, theta, cosmic_rays)
    disc = disc_terms(
        s, M_halo, rvir, dM_cool - agn["dM_BH_acc"],
        (1.0 - theta["f_rec"]) * dM_SFR + dM_wind - fount["dM_fount_ret"], theta)
    sigma_gas = disc["Sigma_gas"]
    if cosmic_rays:
        f_cal = calorimetric_fraction(sigma_gas, theta)
        dE_wind_CR = theta["eta_CR"] * (1.0 - f_cal) * dE_SN
        # gamma rays: a third of the hadronic part of the losses inside the galaxy
        L_gamma = GAMMA_SHARE * f_cal * theta["eta_CR"] * dE_SN
        cr = cosmic_ray_terms(E_CR, E_th, M_CGM, rvir, theta)
        f_CR = E_CR / jnp.maximum(E_total, 1e-30)
    else:
        dE_wind_CR, cr, f_CR = 0.0, NO_COSMIC_RAYS, 0.0
        f_cal, L_gamma = 0.0, 0.0

    return dict(
        # diagnostics
        r_vir=rvir, T_vir=Tvir, T_CGM=T_CGM, Z_CGM=Z_CGM, Z_ISM=Z_ISM,
        eta_M=eta_M, eta_E=eta_E, f_prevent=f_prevent, t_cool=t_cool, t_ff=tff,
        v_turb=v_turb, v_CR=v_CR, f_cal=f_cal, Sigma_gas=sigma_gas, L_gamma=L_gamma,
        # mass
        dM_halo=dM_halo, dM_in=dM_in, dM_cool=dM_cool, dM_SFR=dM_SFR,
        dM_wind=dM_wind, dM_out=dM_out,
        # energy
        dE_in_th=f_acc * dE_in, dE_in_kin=(1.0 - f_acc) * dE_in,
        dE_wind_th=f_wind * dE_wind, dE_wind_kin=(1.0 - f_wind) * dE_wind,
        dE_wind_CR=dE_wind_CR, dE_cool=dE_cool, dE_diss=dE_diss, **cr,
        dE_out_th=f_th * dE_out, dE_out_kin=f_kin * dE_out, dE_out_CR=f_CR * dE_out,
        # metals
        dMZ_in=theta["Z_IGM"] * dM_in, dMZ_cool=Z_CGM * dM_cool,
        dMZ_yield_CGM=dMZ_yield_CGM,
        dMZ_yield_ISM=((1.0 - theta["eta_Z"]) * theta["y_SN"] * dM_SFR
                       if ism_metals else 0.0),
        dMZ_wind=Z_ISM * dM_wind, dMZ_out=Z_CGM * dM_out,
        dMZ_locked=Z_ISM * (1.0 - theta["f_rec"]) * dM_SFR,
        **fount, **esc, **agn, **{k: v for k, v in disc.items() if k != "Sigma_gas"},
    )


def derivatives(f, theta, model="hybrid"):
    """Time derivatives of the full CGS state from the flux dict ``f``. In the
    'baseline' model the metals that cool onto the ISM are not followed further."""
    ism_metals = model != "baseline"
    return dict(
        M_halo=f["dM_halo"],
        M_CGM=(f["dM_in"] - f["dM_cool"] + f["dM_wind"] - f["dM_fount_in"]
               - f["dM_wind_esc"] - f["dM_out"]),
        M_ISM=(f["dM_cool"] - f["dM_BH_acc"] - (1.0 - theta["f_rec"]) * f["dM_SFR"]
               - f["dM_wind"] + f["dM_fount_ret"]),
        M_star=(1.0 - theta["f_rec"]) * f["dM_SFR"],
        E_th=(f["dE_in_th"] + f["dE_wind_th"] + f["dE_diss"] + f["dE_CR_heat"]
              + f["dE_CR_coll_heat"] + f["dE_AGN_th"] - f["dE_cool"] - f["dE_out_th"]),
        E_kin=f["dE_in_kin"] + f["dE_wind_kin"] - f["dE_diss"] - f["dE_out_kin"],
        E_CR=(f["dE_wind_CR"] + f["dE_AGN_CR"] - f["dE_CR_diff"] - f["dE_CR_stream"]
              - f["dE_CR_heat"] - f["dE_CR_coll"] - f["dE_out_CR"]),
        M_Z_CGM=(f["dMZ_in"] - f["dMZ_cool"] + f["dMZ_yield_CGM"] + f["dMZ_wind"]
                 - f["dMZ_fount_in"] - f["dMZ_wind_esc"] - f["dMZ_out"]),
        M_Z_ISM=((f["dMZ_cool"] - f["dMZ_BH_acc"] + f["dMZ_yield_ISM"] - f["dMZ_locked"]
                  - f["dMZ_wind"] + f["dMZ_fount_ret"])
                 if ism_metals else 0.0),
        M_fount=f["dM_fount_in"] - f["dM_fount_ret"],
        M_Z_fount=f["dMZ_fount_in"] - f["dMZ_fount_ret"],
        M_BH=f["dM_BH"],
        J_ISM=f["dJ_ISM"],
    )


def floor_state(s):
    """Positivity floors applied to the state before the fluxes are evaluated."""
    out = dict(s)
    for k in ("M_CGM", "M_ISM", "M_star"):
        out[k] = jnp.maximum(s[k], 1e-30 * M_SUN)
    out["E_th"] = jnp.maximum(s["E_th"], 1e-30)
    for k in ("E_kin", "E_CR", "M_Z_CGM", "M_Z_ISM", "M_fount", "M_Z_fount", "M_BH",
              "J_ISM"):
        out[k] = jnp.maximum(s[k], 0.0)
    return out


def initial_state(M_halo_init, z_start, theta):
    """Reservoirs at z_start (CGS). The CGM holds f_CGM_init of the halo's baryon
    share f_b M_halo (but at least a seed of min(1e6 Msun, 5% of that share)); ISM
    and stars start from small seeds. Gas is at the virial temperature and Z_IGM."""
    fb_M = theta["f_b"] * M_halo_init
    M_CGM = jnp.maximum(theta["f_CGM_init"] * fb_M, jnp.minimum(1e6 * M_SUN, 0.05 * fb_M))
    M_ISM = jnp.minimum(1e6 * M_SUN, 0.01 * fb_M)
    M_star = jnp.minimum(1e6 * M_SUN, 0.001 * fb_M)
    rvir = r_vir(M_halo_init, z_start, theta)
    Tvir = T_vir(M_halo_init, rvir)
    j_halo = jnp.sqrt(2.0 * G * M_halo_init * rvir) * theta["lambda_spin"]
    return dict(M_BH=0.0 * M_CGM, J_ISM=j_halo * M_ISM,
                M_halo=M_halo_init, M_CGM=M_CGM, M_ISM=M_ISM, M_star=M_star,
                E_th=(K_B * Tvir / MU) * M_CGM, E_kin=0.0 * M_CGM, E_CR=0.0 * M_CGM,
                M_Z_CGM=theta["Z_IGM"] * M_CGM, M_Z_ISM=theta["Z_IGM"] * M_ISM,
                M_fount=0.0 * M_CGM, M_Z_fount=0.0 * M_CGM)
