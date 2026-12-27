"""Fitting model parameters to galaxy scaling relations.

``predict`` runs a batch of halos and returns their observables as JAX arrays;
``fit`` adjusts chosen parameters so that those observables match a list of
``Target`` s, by bounded least squares with exact Jacobians, and returns the best fit
with its Gauss-Newton (Fisher) covariance.

Most relations are functions of stellar mass, so they are compared as ratios: the
model galaxy against observed galaxies of its own stellar mass. Each built-in target
carries an independent error per point and a common-mode error; the latter is fitted
as one offset per target with a Gaussian prior, so that a calibration error shared by
all points does not average down with the number of points.

Built-in targets, in the order recommended in ``docs/fit_data/3_critique.md``:

smhm_target            stellar mass against halo mass at any redshift, Behroozi+19,
                       evaluated at the Bryan & Norman virial mass of the model halo.
main_sequence_target   specific SFR against the z = 0 star-forming main sequence of
                       Saintonge & Catinella 2022 (arXiv:2202.00690).
gas_fraction_target    cold gas over stellar mass against the HI stacks of
                       representative star-forming galaxies of Scholte+24
                       (arXiv:2408.03996), times 1.36 for helium and (1 + H2/HI) from
                       xGASS (Catinella+18, arXiv:1802.02373). Fit it with the
                       depletion time free: it calibrates that, not the winds.
mzr_target             gas-phase metallicity against Curti+20 (arXiv:1910.00597).
                       Fit it with the yield free and a prior on it: only the shape
                       of the relation is informative.
local_group_gamma_target   L_gamma / SFR of normal galaxies (see its docstring).
gamma_ray_target       L(0.1-100 GeV) against SFR of Ackermann+12 (arXiv:1206.1346).
                       Set by starbursts; for a model of normal galaxies it is an
                       upper envelope, not a target.

Every coefficient below was read from the arXiv source of the paper cited and
re-checked independently (``docs/fit_data/2_check.md``). The error budgets are
judgements taken from ``docs/fit_data/3_critique.md``, not published numbers.
"""
import warnings
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from . import behroozi19
from .constants import KPC, M_SUN, OMEGA_L, OMEGA_M, YEAR
from .model import _prepare, flux_function, solve
from .parameters import split_params

MASS_KEYS = ("M_halo", "M_CGM", "M_ISM", "M_star", "M_Z_CGM", "M_Z_ISM", "M_fount",
             "M_Z_fount", "M_BH")
ACKERMANN12_NORM = 1.85e39          # erg / s
ACKERMANN12_SLOPE = 1.16
ACKERMANN12_SFR = 1.7 * 0.79        # Msun / yr

# Scholte+24, appendix table, representative star-forming sample: log10(M_HI / M_star)
# from weighted-median HI stacks in bins of log10(M_star / Msun)
SCHOLTE24_LOG_MSTAR = np.array([6.825, 7.125, 7.425, 7.725, 8.025, 8.325, 8.625, 8.925,
                                9.225, 9.525, 9.825, 10.125, 10.425, 10.725, 11.025])
SCHOLTE24_LOG_FHI = np.array([0.70, 0.38, 0.39, 0.28, 0.34, 0.31, 0.19, 0.04, -0.016,
                              -0.23, -0.39, -0.70, -0.90, -1.18, -1.43])
# xGASS (Catinella+18), mean log10(M_H2 / M_HI) in bins of log10(M_star / Msun)
XGASS_LOG_MSTAR = np.array([9.18, 9.53, 9.88, 10.22, 10.59, 10.91, 11.2])
XGASS_LOG_RMOL = np.array([-0.903, -0.865, -0.660, -0.704, -0.662, -0.530, -0.578])
HELIUM = 1.36                       # Saintonge & Catinella 2022
OH_SUN = 8.69                       # 12 + log10(O/H) of the Sun (Asplund+09)
LOCAL_GROUP_LOG_LGAMMA_OVER_SFR = 38.5


# ------------------------------------------------------------------ relations
def gamma_ray_relation(sfr):
    """L(0.1-100 GeV) [erg/s] of a star-forming galaxy with SFR [Msun/yr]
    (Ackermann+12)."""
    return ACKERMANN12_NORM * (sfr / ACKERMANN12_SFR) ** ACKERMANN12_SLOPE


def main_sequence(M_star):
    """SFR [Msun/yr] on the z = 0 star-forming main sequence at M_star [Msun]:
    log SFR = 0.412 - log(1 + (M_star / 10^10.59)^-0.718) (Saintonge & Catinella 2022).
    Calibrated for M_star = 10^8.7 - 10^10.6 or so."""
    return 10.0 ** 0.412 / (1.0 + (M_star / 10.0 ** 10.59) ** -0.718)


def cold_gas_fraction(M_star):
    """M_gas / M_star of representative star-forming galaxies at z = 0:
    1.36 M_HI (1 + M_H2 / M_HI), with M_HI / M_star interpolated in the Scholte+24
    stacks and M_H2 / M_HI in the xGASS means. Below 10^9.18 Msun, where no
    representative CO data exist, M_H2 / M_HI is held at its lowest measured value
    (0.125); outside 10^6.8 - 10^11 Msun the HI fraction is held at its end values."""
    lm = jnp.log10(M_star)
    f_HI = 10.0 ** jnp.interp(lm, SCHOLTE24_LOG_MSTAR, SCHOLTE24_LOG_FHI)
    r_mol = 10.0 ** jnp.interp(lm, XGASS_LOG_MSTAR, XGASS_LOG_RMOL)
    return HELIUM * f_HI * (1.0 + r_mol)


def mass_metallicity(M_star):
    """Gas-phase metallicity [Z_sun] at M_star [Msun]:
    12 + log(O/H) = 8.793 - (0.28 / 1.2) log(1 + (M_star / 10^10.02)^-1.2)
    (Curti+20, valid above 10^7.95 Msun), with 8.69 for the Sun. Reading O/H as the
    model's total metallicity assumes a solar abundance pattern."""
    oh = 8.793 - (0.28 / 1.2) * jnp.log10(1.0 + (M_star / 10.0 ** 10.02) ** -1.2)
    return 10.0 ** (oh - OH_SUN)


def virial_overdensity(z):
    """Bryan & Norman (1998) virial overdensity with respect to critical."""
    Ez2 = OMEGA_M * (1.0 + z) ** 3 + OMEGA_L
    x = OMEGA_M * (1.0 + z) ** 3 / Ez2 - 1.0
    return 18.0 * jnp.pi ** 2 + 82.0 * x - 39.0 * x ** 2


def m_vir_over_m_halo(c, z, Delta=200.0):
    """Bryan & Norman virial mass over the mass inside the radius of mean density
    ``Delta`` x critical, for an NFW halo of concentration c (= r_Delta / r_s).
    1.14 - 1.18 at z = 0 for c = 7 - 13; tends to 1 where the virial overdensity
    tends to 178."""
    def m(y):
        return jnp.log1p(y) - y / (1.0 + y)

    target = virial_overdensity(z) / Delta
    lo, hi = jnp.full_like(target, 0.2), jnp.full_like(target, 5.0)
    for _ in range(60):     # bisection on x = r_vir / r_Delta: mean density falls with x
        mid = 0.5 * (lo + hi)
        dense = m(c * mid) / (m(c) * mid ** 3) > target
        lo, hi = jnp.where(dense, mid, lo), jnp.where(dense, hi, mid)
    x = 0.5 * (lo + hi)
    return m(c * x) / m(c)


# ------------------------------------------------------------------ observables
def predict(M_halo_z0, params=None, z_start=10.0, z=0.0, **solve_kwargs):
    """Observables of the main progenitors of halos with z = 0 masses M_halo_z0
    [Msun] (1D), at redshift(s) ``z``.

    Returns a dict of JAX arrays of shape (n_halo,) for a scalar ``z`` and
    (n_z, n_halo) for a sequence (any order; the run ends at the lowest):

    M_halo, M_star, M_ISM, M_CGM, M_BH [Msun]; f_gas = M_ISM / M_star; Z_ISM, Z_CGM
    [Z_sun]; T_CGM [K]; SFR [Msun/yr]; sSFR [1/yr]; L_gamma [erg/s];
    P_cr_over_P_th; r_disc [kpc]; ``success``; and the ratios to observed relations
    at the model's own stellar mass (or halo mass, for the first):

    M_star_over_smhm       to Behroozi+19 at the halo's virial mass and redshift
    sSFR_over_MS           to ``main_sequence`` (z = 0 relation)
    f_gas_over_relation    to ``cold_gas_fraction`` (z = 0)
    Z_ISM_over_MZR         to ``mass_metallicity`` (z = 0)
    L_gamma_over_relation  to ``gamma_ray_relation`` at the model's SFR
    L_gamma_over_SFR       [erg/s per Msun/yr], not a ratio to a relation

    Differentiable with respect to numeric entries of ``params``.
    """
    clash = sorted({"history", "save_z", "M_halo_init"} & set(solve_kwargs))
    if clash:
        raise ValueError(f"predict does not take {clash}: it runs the accretion law "
                         "from z_start and chooses the save points itself")
    theta, model, use_ts, cooling, table = _prepare(params)
    M = jnp.atleast_1d(jnp.asarray(M_halo_z0, dtype=jnp.float64))
    scalar = np.ndim(z) == 0
    zs = np.atleast_1d(np.asarray(z, dtype=float))
    order = np.argsort(-zs)
    if zs.max() >= z_start:
        raise ValueError("observation redshifts must be below z_start")
    out = solve(M, z_start, float(zs.min()), params,
                save_z=np.concatenate([[z_start], zs[order]]), **solve_kwargs)
    rows = []
    for j, zj in enumerate(zs[order], start=1):
        def final_fluxes(i, j=j, zj=zj):
            s = {k: out[k][i, j] * M_SUN for k in MASS_KEYS}
            s.update(E_th=out["E_th"][i, j], E_kin=out["E_kin"][i, j],
                     E_CR=out["E_CR"][i, j], J_ISM=out["J_ISM"][i, j] * M_SUN * KPC * 1e5)
            return flux_function(model)(zj, s, M[i] * M_SUN, theta, model=model,
                                        use_nfw_ts=use_ts, cooling=cooling,
                                        cooling_table=table)

        f = jax.vmap(final_fluxes)(jnp.arange(M.shape[0]))
        sfr = f["dM_SFR"] / M_SUN * YEAR
        L_gamma = f["L_gamma"] + 0.0 * sfr
        M_star, M_ISM, M_h = out["M_star"][:, j], out["M_ISM"][:, j], out["M_halo"][:, j]
        # P V = (2/3) E_th in fire2's convention and E_th in the others'
        PV_th = ((2.0 / 3.0) if model.startswith("fire2") else 1.0) * out["E_th"][:, j]
        M_vir = M_h * m_vir_over_m_halo(theta["c_NFW"], zj, theta["Delta_vir"])
        rows.append(dict(
            M_halo=M_h, M_star=M_star, M_ISM=M_ISM, M_CGM=out["M_CGM"][:, j],
            M_BH=out["M_BH"][:, j], f_gas=M_ISM / M_star,
            Z_ISM=out["Z_ISM"][:, j], Z_CGM=out["Z_CGM"][:, j], T_CGM=out["T_CGM"][:, j],
            SFR=sfr, sSFR=sfr / M_star, L_gamma=L_gamma,
            P_cr_over_P_th=out["E_CR"][:, j] / 3.0 / PV_th,
            r_disc=f["r_disc"] / KPC,
            M_star_over_smhm=M_star / behroozi19.Mstar(M_vir, zj),
            sSFR_over_MS=sfr / main_sequence(M_star),
            f_gas_over_relation=M_ISM / M_star / cold_gas_fraction(M_star),
            Z_ISM_over_MZR=out["Z_ISM"][:, j] / mass_metallicity(M_star),
            L_gamma_over_relation=L_gamma / gamma_ray_relation(sfr),
            L_gamma_over_SFR=L_gamma / sfr,
            success=out["success"]))
    inverse = np.argsort(order)
    stacked = {k: jnp.stack([r[k] for r in rows])[inverse] for k in rows[0]}
    return {k: v[0] for k, v in stacked.items()} if scalar else stacked


# ------------------------------------------------------------------ targets
@dataclass(frozen=True)
class Target:
    """An observed relation: log10 of ``observable`` (a key of ``predict``) at
    redshift ``z`` for halos of z = 0 masses ``M_halo`` [Msun] should equal
    ``log10_value``.

    sigma : independent error per point [dex], one number or one per point.
    sigma_sys : error common to all points of this target [dex]. If positive, the fit
        adds an offset to this target's values as a nuisance parameter with a
        Gaussian prior of this width.
    """
    name: str
    observable: str
    M_halo: tuple
    log10_value: tuple
    sigma: float | tuple = 0.2
    z: float = 0.0
    sigma_sys: float = 0.0

    def __post_init__(self):
        if len(self.M_halo) != len(self.log10_value):
            raise ValueError(f"target {self.name!r}: M_halo and log10_value differ in length")
        sig = np.broadcast_to(np.asarray(self.sigma, dtype=float), (len(self.M_halo),))
        if np.any(sig <= 0) or self.sigma_sys < 0:
            raise ValueError(f"target {self.name!r}: sigma must be positive")

    @property
    def sigmas(self):
        return np.broadcast_to(np.asarray(self.sigma, dtype=float), (len(self.M_halo),))


def _halos(M_halo):
    return tuple(float(m) for m in np.atleast_1d(np.asarray(M_halo, dtype=float)))


def smhm_target(M_halo, z=0.0, sigma=None, sigma_sys=None):
    """Median stellar mass of the main progenitor at redshift z against Behroozi+19,
    for halos of z = 0 mass M_halo [Msun].

    Default errors at z = 0: 0.2 dex for 3e10 - 1e12 Msun, 0.3 dex above, 0.45 dex
    below (where the relation is an extrapolation of the simulation and the data),
    independent. At z > 0: 0.1 dex per point and 0.3 dex common to the redshift.
    """
    M = _halos(M_halo)
    if sigma is None:
        sigma = tuple(0.45 if m < 2.9e10 else 0.3 if m > 1.01e12 else 0.2 for m in M) \
            if z == 0 else 0.1
    if sigma_sys is None:
        sigma_sys = 0.0 if z == 0 else 0.3
    return Target(f"SMHM z={z:g} (Behroozi+19)", "M_star_over_smhm", M, (0.0,) * len(M),
                  sigma, float(z), sigma_sys)


def main_sequence_target(M_halo, sigma=0.1, sigma_sys=0.25):
    """Specific SFR on the z = 0 main sequence (Saintonge & Catinella 2022). Use for
    halos whose stellar mass is 10^8.7 - 10^10.6 Msun (about 1e11 - 1e12 Msun)."""
    M = _halos(M_halo)
    return Target("main sequence (Saintonge & Catinella 22)", "sSFR_over_MS", M,
                  (0.0,) * len(M), sigma, 0.0, sigma_sys)


def gas_fraction_target(M_halo, sigma=0.1, sigma_sys=0.25):
    """Cold-gas fraction of representative star-forming galaxies (``cold_gas_fraction``).
    Use for stellar masses of 10^7.5 - 10^10.5 Msun, and free the depletion time
    (``fire_tdep_scale``) with it."""
    M = _halos(M_halo)
    return Target("cold-gas fraction (Scholte+24, xGASS)", "f_gas_over_relation", M,
                  (0.0,) * len(M), sigma, 0.0, sigma_sys)


def mzr_target(M_halo, sigma=0.15):
    """Gas-phase metallicity on the Curti+20 relation. Use for stellar masses of
    10^8 - 10^10.3 Msun, and free the yield ``y_SN`` with a prior of about 0.3 dex:
    the normalisation carries the abundance-scale systematic."""
    M = _halos(M_halo)
    return Target("mass-metallicity (Curti+20)", "Z_ISM_over_MZR", M, (0.0,) * len(M),
                  sigma)


def local_group_gamma_target(M_halo, sigma=0.1, sigma_sys=0.3):
    """Pion-decay L_gamma / SFR = 10^38.5 erg/s per Msun/yr for normal galaxies.

    This value is a synthesis made for this package, not a published number: the
    0.1-100 GeV luminosities over non-infrared SFRs of the SMC, LMC, M33 and Milky
    Way (10^38.67, 38.47, 38.84, 38.63; Kornecki+20, arXiv:2007.07430) average
    10^38.65 with no trend in SFR, lowered by 0.15 dex for the share that is not
    pion decay (64-76% is, in the Milky Way models of Strong+10). Use for halos of
    about 1e11 - 1e12 Msun. It constrains the product of ``eta_CR`` and the in-galaxy
    loss, so free ``Sigma_crit_CR`` and keep ``eta_CR`` fixed, or read only the
    product."""
    M = _halos(M_halo)
    return Target("L_gamma/SFR (Local Group)", "L_gamma_over_SFR", M,
                  (LOCAL_GROUP_LOG_LGAMMA_OVER_SFR,) * len(M), sigma, 0.0, sigma_sys)


def gamma_ray_target(M_halo, sigma=0.3):
    """L_gamma on the Ackermann+12 relation at the model's own SFR. That relation is
    set by starbursts; prefer ``local_group_gamma_target``."""
    M = _halos(M_halo)
    return Target("L_gamma-SFR (Ackermann+12)", "L_gamma_over_relation", M,
                  (0.0,) * len(M), sigma)


# ------------------------------------------------------------------ fitting
def _layout(targets):
    """Unique halo masses and redshifts of all targets, and each target's indices
    into the masses and into the redshifts."""
    masses = np.unique(np.concatenate([np.asarray(t.M_halo, dtype=float) for t in targets]))
    zs = np.unique([t.z for t in targets])
    index = [np.searchsorted(masses, np.asarray(t.M_halo, dtype=float)) for t in targets]
    z_index = [int(np.searchsorted(zs, t.z)) for t in targets]
    return masses, index, zs, z_index


def _nuisance(targets):
    """Indices of the targets that carry a common-mode offset."""
    return [i for i, t in enumerate(targets) if t.sigma_sys > 0]


FD_STEP = 1e-3           # step of the fallback central differences, in fit variables
FAILURE_PULL = 10.0      # residual, in sigma, of a halo whose integration failed


def _pulls(obs, targets, offsets):
    """Per target: ((log10 model - log10 observed - offset) / sigma, valid). A point
    is not valid if its halo's integration failed or its value is not finite; it
    then counts as ``FAILURE_PULL`` sigma off, with no gradient."""
    _, index, _, z_index = _layout(targets)
    with_offset = _nuisance(targets)
    out = []
    for k, (t, idx, iz) in enumerate(zip(targets, index, z_index, strict=True)):
        log_model = jnp.log10(jnp.maximum(obs[t.observable][iz][idx], 1e-300))
        shift = offsets[with_offset.index(k)] if k in with_offset else 0.0
        r = (log_model - jnp.asarray(t.log10_value) - shift) / jnp.asarray(t.sigmas)
        valid = obs["success"][iz][idx] & jnp.isfinite(r)
        out.append((jnp.where(valid, r, FAILURE_PULL), valid))
    return out


def residuals(log10_x, names, targets, params=None, z_start=10.0, offsets=None,
              linear=(), **solve_kwargs):
    """(log10 model - log10 observed - offset) / sigma for every point of every
    target, with parameters ``names`` set to 10**log10_x (or to log10_x itself for
    the names in ``linear``), followed by offset / sigma_sys for every target with
    a common-mode error. ``offsets`` [dex] has one entry per such target, in order
    (default: zeros). A halo whose integration failed counts as ``FAILURE_PULL``
    sigma off, with no gradient."""
    masses, _, zs, _ = _layout(targets)
    with_offset = _nuisance(targets)
    offsets = jnp.zeros(len(with_offset)) if offsets is None else jnp.asarray(offsets)
    p = {**(params or {}), **{n: log10_x[i] if n in linear else 10.0 ** log10_x[i]
                              for i, n in enumerate(names)}}
    obs = predict(masses, p, z_start, z=zs, **solve_kwargs)
    sigma_sys = jnp.asarray([targets[k].sigma_sys for k in with_offset]).reshape(-1)
    return jnp.concatenate([r for r, _ in _pulls(obs, targets, offsets)]
                           + [offsets / sigma_sys])


def evaluate(targets, params=None, z_start=10.0, **solve_kwargs):
    """How well a fixed parameter set matches ``targets``, without fitting.

    Returns a dict with ``chi2`` (total), ``n_points`` and ``per_target``: target
    name -> dict of ``chi2``, ``offset`` [dex], ``residuals`` [dex, model - observed;
    NaN where the halo failed] and ``pulls`` [(residual - offset) / sigma]. Each
    target with a common-mode error gets the offset that minimises its chi^2
    including the offset's prior, from its valid points; with those offsets the
    pulls are exactly what ``residuals`` returns.
    """
    masses, _, zs, _ = _layout(targets)
    with_offset = _nuisance(targets)
    obs = predict(masses, params, z_start, z=zs, **solve_kwargs)
    raw = _pulls(obs, targets, jnp.zeros(len(with_offset)))
    offsets = []
    for k in with_offset:
        w = np.asarray(raw[k][1]) / targets[k].sigmas ** 2
        offsets.append(float(np.sum(w * np.asarray(raw[k][0]) * targets[k].sigmas)
                             / (np.sum(w) + 1.0 / targets[k].sigma_sys ** 2)))
    final = _pulls(obs, targets, jnp.asarray(offsets))
    out, total, n = {}, 0.0, 0
    for k, t in enumerate(targets):
        offset = offsets[with_offset.index(k)] if k in with_offset else 0.0
        pulls, valid = np.asarray(final[k][0]), np.asarray(final[k][1])
        chi2 = float(np.sum(pulls ** 2)
                     + ((offset / t.sigma_sys) ** 2 if t.sigma_sys > 0 else 0.0))
        out[t.name] = dict(chi2=chi2, offset=offset, pulls=pulls, residuals=np.where(
            valid, np.asarray(raw[k][0]) * t.sigmas, np.nan))
        total += chi2
        n += len(pulls)
    return dict(chi2=total, n_points=n, per_target=out)


@dataclass
class FitResult:
    names: tuple
    best: dict                  # parameter -> best-fit value
    log10_sigma: dict           # parameter -> 1 sigma from the Fisher matrix: in log10,
                                # or in the parameter's own units if it is in ``linear``
    linear: tuple               # parameters fitted linearly
    correlation: np.ndarray     # correlation matrix of the parameters (as fitted)
    chi2: float                 # including the priors on offsets and parameters
    chi2_start: float
    n_points: int               # data points (without prior terms)
    reduced_chi2: float         # chi2 / (n_points - number of free parameters)
    per_target: dict            # target name -> (halo masses, residuals in sigma)
    offsets: dict               # target name -> fitted common-mode offset [dex]
    predictions: dict           # z = 0 observables at the best fit (NumPy)
    success: bool
    message: str
    n_evaluations: int
    jacobian: str               # "exact" or "finite differences" (the fallback)
    at_bound: tuple             # parameters that ended on a bound: their sigma means nothing


def fit(targets, free, params=None, z_start=10.0, priors=None, max_evaluations=40,
        linear=(), **solve_kwargs):
    """Fit the parameters in ``free`` to ``targets``.

    free : dict name -> (lower, upper) bounds. Parameters are fitted in log10 and
        must have positive bounds, except those named in ``linear``. Each starts
        from its value in ``params`` (or its default).
    linear : names of free parameters fitted linearly (slopes, which can be zero or
        negative).
    priors : dict name -> sigma of a Gaussian prior centred on the start value: in
        dex, or in the parameter's own units if it is in ``linear``.
    Returns a ``FitResult``. The covariance is the inverse of J^T J at the best fit
    (J the Jacobian of the residuals, priors and offsets included, the offsets then
    marginalised): a local, Gaussian estimate that ignores model inadequacy and any
    parameter held fixed, so read the errors as lower bounds and check
    ``reduced_chi2``. The Jacobian is exact (forward mode through the solver).
    Where the solver cannot differentiate a point (a ``RuntimeError`` from the
    solve, or non-finite values), that one Jacobian is taken by central differences
    with a warning, and ``FitResult.jacobian`` says so.
    """
    params = dict(params or {})
    priors = dict(priors or {})
    names = tuple(free)
    if set(priors) - set(names):
        raise ValueError("priors can only be set on free parameters")
    theta0 = split_params(params)[0]       # with the selected model's defaults
    start = np.array([float(theta0[n]) for n in names])
    lo = np.array([free[n][0] for n in names], dtype=float)
    hi = np.array([free[n][1] for n in names], dtype=float)
    linear = tuple(linear)
    if set(linear) - set(names):
        raise ValueError("linear can only name free parameters")
    is_lin = np.array([n in linear for n in names])
    if np.any(lo[~is_lin] <= 0) or np.any(start <= lo) or np.any(start >= hi):
        raise ValueError("bounds must be positive and strictly contain the start values")

    def to_x(v):
        return np.where(is_lin, v, np.log10(np.where(is_lin, 1.0, v)))

    solve_kwargs = {"forward_mode": True, **solve_kwargs}
    n_par, n_off = len(names), len(_nuisance(targets))
    x0 = np.concatenate([to_x(start), np.zeros(n_off)])
    prior_idx = jnp.asarray([names.index(n) for n in priors], dtype=int)
    prior_sig = jnp.asarray([priors[n] for n in priors], dtype=jnp.float64)

    def res(x):
        r = residuals(x[:n_par], names, targets, params, z_start, offsets=x[n_par:],
                      linear=linear, **solve_kwargs)
        return jnp.concatenate([r, (x[prior_idx] - x0[prior_idx]) / prior_sig])

    exact = jax.jacfwd(res)
    used = {"exact": 0, "finite differences": 0}

    def jac(x, h=FD_STEP):
        """Exact Jacobian; central differences at a point where that fails."""
        try:
            J = np.asarray(exact(jnp.asarray(x)))
            reason = "non-finite values"
        except RuntimeError as err:     # raised inside the ODE solve
            J, reason = None, str(err).strip().splitlines()[0][:120]
        if J is not None and np.all(np.isfinite(J)):
            used["exact"] += 1
            return J
        warnings.warn(f"exact Jacobian failed ({reason}); using central differences "
                      f"at x = {np.round(np.asarray(x), 4).tolist()}", stacklevel=2)
        used["finite differences"] += 1
        cols = []
        for i in range(len(x)):
            e = np.zeros(len(x))
            e[i] = h
            cols.append((np.asarray(res(jnp.asarray(x + e)))
                         - np.asarray(res(jnp.asarray(x - e)))) / (2 * h))
        return np.stack(cols, axis=1)

    r0 = np.asarray(res(jnp.asarray(x0)))
    sol = least_squares(lambda x: np.asarray(res(jnp.asarray(x))), x0, jac=jac,
                        bounds=(np.concatenate([to_x(lo), np.full(n_off, -np.inf)]),
                                np.concatenate([to_x(hi), np.full(n_off, np.inf)])),
                        max_nfev=max_evaluations, x_scale=1.0)
    J = sol.jac
    cov = np.linalg.pinv(J.T @ J)[:n_par, :n_par]
    sig = np.sqrt(np.diag(cov))
    masses, _, _, _ = _layout(targets)
    per_target, k = {}, 0
    for t in targets:
        per_target[t.name] = (np.asarray(t.M_halo), sol.fun[k:k + len(t.M_halo)])
        k += len(t.M_halo)
    best = {n: float(v if n in linear else 10.0 ** v)
            for n, v in zip(names, sol.x[:n_par], strict=True)}
    pred = {key: np.asarray(v) for key, v in
            predict(masses, {**params, **best}, z_start, **solve_kwargs).items()}
    chi2 = float(np.sum(sol.fun ** 2))
    return FitResult(
        names=names, best=best, log10_sigma=dict(zip(names, sig, strict=True)),
        linear=linear,
        correlation=cov / np.outer(sig, sig), chi2=chi2,
        chi2_start=float(np.sum(r0 ** 2)), n_points=k,
        reduced_chi2=chi2 / max(k - n_par, 1), per_target=per_target,
        offsets={targets[i].name: float(v) for i, v in
                 zip(_nuisance(targets), sol.x[n_par:], strict=True)},
        predictions=pred, success=bool(sol.success), message=str(sol.message),
        n_evaluations=int(sol.nfev),
        jacobian="finite differences" if used["finite differences"] else "exact",
        at_bound=tuple(n for n, v, a, b in zip(names, sol.x[:n_par], to_x(lo),
                                               to_x(hi), strict=True)
                       if min(v - a, b - v) < 1e-6))
