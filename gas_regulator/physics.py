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
fire2   Pandya+23 as published, with its FIRE-2 fits; its closure is in ``fire2.py``.
fire2cr fire2 plus the cosmic-ray reservoir of turbcr.

``SPECS`` holds what distinguishes them. The models differ in their closures
(``fluxes`` here for the first four, ``fire2.fluxes`` for the last two); everything
else is shared: ``assemble`` turns a closure's quantities into every exchange term
by name, so the conservation budgets can be checked term by term, and
``derivatives`` assembles those into the time derivatives of the state. All
functions take and return CGS quantities and are pure JAX.

State (CGS), the same for every model: M_halo, M_CGM, M_ISM, M_star [g]; E_th,
E_kin, E_CR [erg]; M_Z_CGM, M_Z_ISM [g]; M_fount, M_Z_fount [g]; M_BH [g]; J_ISM
[g cm^2/s]. E_kin is evolved by the turbulent models (turb, turbcr, fire2, fire2cr),
E_CR by turbcr and fire2cr and M_Z_ISM by all but baseline; they stay at zero
otherwise.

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
from typing import NamedTuple

import jax.numpy as jnp

from .constants import C_LIGHT, GYR, K_B, KM, KPC, M_P, M_SUN, MU, MU_H, MU_P23, YEAR, G
from .cooling import get_table, simple_cooling
from .cosmology import rho_crit


class ModelSpec(NamedTuple):
    """What distinguishes one model from another."""
    family: str         # closure: "carr" (this module) or "fire2" (fire2.py)
    turbulent: bool     # E_kin is evolved
    cosmic_rays: bool   # E_CR is evolved
    ism_metals: bool    # M_Z_ISM is evolved
    pv_factor: float    # P_th V / E_th: 1 where E_th = M k T / mu, 2/3 where
    #                     E_th = (3/2) M k T / mu
    mu: float           # mean particle mass [g]


SPECS = {
    "baseline": ModelSpec("carr", False, False, False, 1.0, MU),
    "hybrid": ModelSpec("carr", False, False, True, 1.0, MU),
    "turb": ModelSpec("carr", True, False, True, 1.0, MU),
    "turbcr": ModelSpec("carr", True, True, True, 1.0, MU),
    "fire2": ModelSpec("fire2", True, False, True, 2.0 / 3.0, MU_P23),
    "fire2cr": ModelSpec("fire2", True, True, True, 2.0 / 3.0, MU_P23),
}

# Every model integrates the same state; a reservoir a model does not evolve stays
# at zero.
STATE_KEYS = ("M_halo", "M_CGM", "M_ISM", "M_star", "E_th", "E_kin", "E_CR",
              "M_Z_CGM", "M_Z_ISM", "M_fount", "M_Z_fount", "M_BH", "J_ISM")
ENERGY_KEYS = ("E_th", "E_kin", "E_CR")
J_UNIT = M_SUN * KPC * 100.0 * KM     # Msun kpc (100 km/s): the unit J_ISM is evolved in
J_SOLAR = M_SUN * KPC * KM            # Msun kpc km/s: the unit J_ISM is returned in


def state_units(e_unit):
    """CGS value of one solver unit of each state component: Msun for masses,
    ``e_unit`` for energies and ``J_UNIT`` for the angular momentum."""
    return {k: (e_unit if k in ENERGY_KEYS else J_UNIT if k == "J_ISM" else M_SUN)
            for k in STATE_KEYS}


def cgs_state(result, index=slice(None)):
    """The CGS state dict at save point ``index`` of a result of ``solve`` or
    ``run_single_halo`` (masses in Msun, J_ISM in Msun kpc km/s, energies in erg)."""
    return {k: result[k][..., index] * (1.0 if k in ENERGY_KEYS else
                                        J_SOLAR if k == "J_ISM" else M_SUN)
            for k in STATE_KEYS}


def active_state(s, spec):
    """The state with the energy reservoirs that the model does not evolve at zero."""
    zero = 0.0 * s["E_th"]
    return {**s, "E_kin": s["E_kin"] if spec.turbulent else zero,
            "E_CR": s["E_CR"] if spec.cosmic_rays else zero}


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


class Halo(NamedTuple):
    """The halo at one time: mass [g], virial radius [cm] and velocity [cm/s], NFW
    concentration and accretion rate [g/s]."""
    M: float
    r_vir: float
    v_vir: float
    c_NFW: float      # noqa: N815
    dM_dt: float      # noqa: N815


def halo_of(M_halo, z, theta, tabulated=None):
    """The ``Halo`` of mass M_halo at redshift z. ``tabulated``, if given, is
    (dM_halo/dt [g/s], c_NFW) from an accretion history and replaces the accretion
    law and the constant concentration."""
    rvir = r_vir(M_halo, z, theta)
    dM_dt, c_NFW = ((halo_accretion(M_halo, z, theta), theta["c_NFW"])
                    if tabulated is None else tabulated)
    return Halo(M_halo, rvir, jnp.sqrt(G * M_halo / rvir), c_NFW, dM_dt)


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


CR_TERMS = ("dE_CR_diff", "dE_CR_stream", "dE_CR_heat", "dE_CR_coll", "dE_CR_coll_heat")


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
        dM_fount_in=share * dM_wind, dM_fount_ret=s["M_fount"] / t_ret,
        dMZ_fount_in=share * dMZ_wind, dMZ_fount_ret=s["M_Z_fount"] / t_ret)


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
    J_ISM = s["J_ISM"]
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
def venting(s, e_vir, rate):
    """(Edot_out, Mdot_out) of an over-pressurised CGM.

    The energy above the binding energy e_vir M_CGM leaves at ``rate`` [1/s],
    carrying mass at the mean specific energy. Cosmic rays count half in that
    comparison (the virial theorem weighs relativistic energy by 1 and
    non-relativistic by 2): with E_eff = E_th + E_kin + E_CR / 2,
    Mdot_out / M_CGM = rate max(1 - e_vir M_CGM / E_eff, 0), and every reservoir is
    carried out with the gas, Edot_out = E_total Mdot_out / M_CGM.
    """
    E_total = s["E_th"] + s["E_kin"] + s["E_CR"]
    E_eff = E_total - 0.5 * s["E_CR"]
    dE_out = jnp.maximum(E_eff - e_vir * s["M_CGM"], 0.0) * rate * (E_total / E_eff)
    return dE_out, dE_out * s["M_CGM"] / E_total


def assemble(s, halo, spec, theta, *, e_vir, T_CGM, dE_cool, f_prevent, Z_in, t_dep,
             eta_M, e_wind, v_B, f_th_acc, f_th_wind, R_turb, t_ff, v_support,
             flow_turbulent, vent_rate, yield_CGM, yield_ISM, extra=None):
    """Every exchange term, from the quantities in which the closures differ.

    e_vir            binding energy of the CGM per unit mass
    T_CGM, dE_cool   gas temperature and radiative loss rate
    f_prevent        share of the baryonic accretion f_b Mdot_halo that arrives
    Z_in             metal mass fraction of the accreted gas
    t_dep, eta_M     depletion time of the ISM and mass loading of the wind
    e_wind, v_B      wind energy per unit mass of stars formed, and the wind's
                     Bernoulli velocity (for the fountain)
    f_th_acc, f_th_wind   thermal shares of the accretion and wind energy
    R_turb           eddy scale of the turbulence
    t_ff, v_support  free-fall time of the cooling flow and the velocity against
                     which non-thermal support is measured
    flow_turbulent   whether turbulence supports the gas against the cooling flow
                     and its dissipation offsets the cooling
    vent_rate        rate at which an over-pressurised CGM vents (``venting``)
    yield_CGM, yield_ISM  new metals per unit mass of stars formed, by destination
    extra            further diagnostics to return

    Mass rates are in g/s and energy rates in erg/s.
    """
    M_CGM, M_ISM = s["M_CGM"], s["M_ISM"]
    E_th, E_kin, E_CR = s["E_th"], s["E_kin"], s["E_CR"]
    E_total = jnp.maximum(E_th + E_kin + E_CR, 1e-30)
    Z_CGM = s["M_Z_CGM"] / M_CGM
    Z_ISM = s["M_Z_ISM"] / M_ISM if spec.ism_metals else 0.0
    rvir = halo.r_vir

    dM_in = theta["f_b"] * f_prevent * halo.dM_dt
    dE_in = e_vir * dM_in

    # turbulent dissipation E_kin v_turb / R_turb. CR support: P_cr = E_CR / (3 V) is
    # the pressure of turbulence with v^2 = E_CR / M_CGM
    v_turb = specific_velocity(E_kin, M_CGM) if spec.turbulent else 0.0
    dE_diss = E_kin * v_turb / R_turb if spec.turbulent else 0.0
    v_CR = specific_velocity(0.5 * E_CR, M_CGM) if spec.cosmic_rays else 0.0

    # cooling flow onto the ISM, M_CGM / (t_cool + t_ff); none while dissipation
    # exceeds cooling
    support = (v_turb ** 2 if flow_turbulent else 0.0) + v_CR ** 2
    tff = t_ff * jnp.sqrt(1.0 + support / v_support ** 2)
    net_loss = dE_cool - dE_diss if flow_turbulent else dE_cool
    t_cool = E_th / jnp.maximum(net_loss, E_th * 1e-20)
    dM_cool = M_CGM / (t_cool + tff)

    # star formation and winds: part falls back (fountain), part leaves the halo.
    # The cosmic rays injected by supernovae are reduced by neither.
    dM_SFR = M_ISM / t_dep
    dM_wind = eta_M * dM_SFR
    dMZ_wind = Z_ISM * dM_wind
    dMZ_yield_CGM = yield_CGM * dM_SFR
    fount = fountain_terms(s, dM_wind, dMZ_wind, v_B, halo.M, rvir, theta)
    dE_wind = fount["wind_energy_factor"] * e_wind * dM_SFR
    esc = wind_escape_terms(
        spec.pv_factor * E_th + (2.0 / 3.0) * E_kin + E_CR / 3.0,
        dM_wind - fount["dM_fount_in"],
        dMZ_wind - fount["dMZ_fount_in"] + dMZ_yield_CGM, dE_wind, rvir, theta)
    dE_wind = dE_wind - esc["dE_wind_esc"]
    agn = agn_terms(halo.M, dM_cool, Z_CGM, theta, spec.cosmic_rays)
    disc = disc_terms(
        s, halo.M, rvir, dM_cool - agn["dM_BH_acc"],
        (1.0 - theta["f_rec"]) * dM_SFR + dM_wind - fount["dM_fount_ret"], theta)
    dE_out, dM_out = venting(s, e_vir, vent_rate)

    if spec.cosmic_rays:
        dE_SN = theta["E_SN_per_mass"] * dM_SFR
        f_cal = calorimetric_fraction(disc["Sigma_gas"], theta)
        dE_wind_CR = theta["eta_CR"] * (1.0 - f_cal) * dE_SN
        # gamma rays: a third of the hadronic part of the losses inside the galaxy
        L_gamma = GAMMA_SHARE * f_cal * theta["eta_CR"] * dE_SN
        cr = cosmic_ray_terms(E_CR, spec.pv_factor * E_th, M_CGM, rvir, theta)
    else:
        f_cal = dE_wind_CR = L_gamma = 0.0 * dM_SFR
        cr = dict.fromkeys(CR_TERMS, 0.0 * dM_SFR)

    return dict(
        # diagnostics
        r_vir=rvir, T_vir=spec.pv_factor * (spec.mu / K_B) * e_vir, T_CGM=T_CGM,
        Z_CGM=Z_CGM, Z_ISM=Z_ISM, eta_M=eta_M, eta_E=e_wind / theta["E_SN_per_mass"],
        f_prevent=f_prevent, t_cool=t_cool, t_ff=tff, v_turb=v_turb, v_CR=v_CR,
        f_cal=f_cal, L_gamma=L_gamma,
        P_cr_over_P_th=(E_CR / 3.0) / (spec.pv_factor * E_th),
        # mass
        dM_halo=halo.dM_dt, dM_in=dM_in, dM_cool=dM_cool, dM_SFR=dM_SFR,
        dM_wind=dM_wind, dM_out=dM_out,
        # energy
        dE_in_th=f_th_acc * dE_in, dE_in_kin=(1.0 - f_th_acc) * dE_in,
        dE_wind_th=f_th_wind * dE_wind, dE_wind_kin=(1.0 - f_th_wind) * dE_wind,
        dE_wind_CR=dE_wind_CR, dE_cool=dE_cool, dE_diss=dE_diss, **cr,
        dE_out_th=(E_th / E_total) * dE_out, dE_out_kin=(E_kin / E_total) * dE_out,
        dE_out_CR=(E_CR / E_total) * dE_out,
        # metals
        dMZ_in=Z_in * dM_in, dMZ_cool=Z_CGM * dM_cool, dMZ_yield_CGM=dMZ_yield_CGM,
        dMZ_yield_ISM=yield_ISM * dM_SFR, dMZ_wind=dMZ_wind, dMZ_out=Z_CGM * dM_out,
        dMZ_locked=Z_ISM * (1.0 - theta["f_rec"]) * dM_SFR,
        **fount, **esc, **agn, **disc, **(extra or {}),
    )


def fluxes(z, s, M_halo_z0, theta, *, model="baseline", use_nfw_ts=False,
           cooling="wiersma", cooling_table=None, halo=None):
    """All exchange terms of the baseline, hybrid, turb and turbcr models at redshift
    z for the CGS state dict ``s`` (see ``assemble``). ``halo``, if given, is
    (dM_halo/dt [g/s], c_NFW) from a tabulated accretion history."""
    spec = SPECS[model]
    s = active_state(s, spec)
    h = halo_of(s["M_halo"], z, theta, halo)
    M_CGM = s["M_CGM"]
    T_CGM = (MU / K_B) * (s["E_th"] / M_CGM)
    e_vir = 0.5 * h.v_vir ** 2                  # k T_vir / mu
    eta_M, eta_E = loadings(M_halo_z0, z, theta)
    dE_cool = cooling_rate(rho_0(M_CGM, h.r_vir, theta), h.r_vir, T_CGM,
                           s["M_Z_CGM"] / M_CGM, z, theta, cooling, cooling_table)
    vent_rate = sound_speed(T_CGM) / h.r_vir    # venting in a sound-crossing time

    # preventive feedback: accretion is suppressed where the outflow carries more
    # than alpha_prevent times the energy of the unimpeded inflow
    dE_out, _ = venting(s, e_vir, vent_rate)
    dE_in_free = e_vir * theta["f_b"] * h.dM_dt
    f_prevent = jnp.minimum(
        theta["alpha_prevent"] * dE_in_free / jnp.maximum(dE_out, 1e-12 * dE_in_free + 1e-300),
        1.0)

    nfw = use_nfw_ts and spec.turbulent     # else: free fall at the mean halo density
    if nfw:
        v_support, r_max = nfw_vmax(h.M, h.r_vir, h.c_NFW)
    else:
        v_support = h.v_vir
    e_SN = theta["E_SN_per_mass"]
    return assemble(
        s, h, spec, theta, e_vir=e_vir, T_CGM=T_CGM, dE_cool=dE_cool,
        f_prevent=f_prevent, Z_in=theta["Z_IGM"], t_dep=t_dep(s["M_star"], z, theta),
        eta_M=eta_M, e_wind=eta_E * e_SN,
        v_B=jnp.sqrt(eta_E * e_SN / jnp.maximum(eta_M, 1e-30)),
        f_th_acc=theta["f_thermal_accretion"] if spec.turbulent else 1.0,
        f_th_wind=theta["f_thermal_wind"] if spec.turbulent else 1.0,
        R_turb=theta["R_turb_fraction"] * h.r_vir,
        t_ff=r_max / v_support if nfw else t_ff(h.M, h.r_vir), v_support=v_support,
        flow_turbulent=nfw, vent_rate=vent_rate,
        yield_CGM=theta["eta_Z"] * theta["y_SN"],
        yield_ISM=(1.0 - theta["eta_Z"]) * theta["y_SN"] if spec.ism_metals else 0.0)


def derivatives(f, theta, model="hybrid"):
    """Time derivatives of the full CGS state from the flux dict ``f``. In the
    'baseline' model the metals that cool onto the ISM are not followed further."""
    ism_metals = SPECS[model].ism_metals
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
