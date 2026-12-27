"""Fitting model parameters to galaxy scaling relations at z = 0.

``predict`` runs a batch of halos and returns their z = 0 observables as JAX
arrays; ``fit`` adjusts chosen parameters so that those observables match a list
of ``Target`` s, by bounded least squares with exact Jacobians, and returns the
best fit with its Gauss-Newton (Fisher) covariance.

Built-in targets:

smhm_target        median stellar mass at fixed halo mass, Behroozi+19.
gamma_ray_target   L(0.1-100 GeV) against SFR of star-forming galaxies, Ackermann+12
                   (arXiv:1206.1346): L = 1.85e39 erg/s (SFR / 1.343 Msun/yr)^1.16,
                   where 1.343 = 1.7 x 0.79 converts their IR-based rate to a Chabrier
                   IMF. Needs a model with cosmic rays.

Any other relation (gas fractions, metallicities, ...) is a ``Target`` with the
observed values supplied by the caller.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from . import behroozi19
from .constants import KPC, M_SUN, YEAR
from .model import _prepare, flux_function, solve
from .parameters import default_params

MASS_KEYS = ("M_halo", "M_CGM", "M_ISM", "M_star", "M_Z_CGM", "M_Z_ISM", "M_fount",
             "M_Z_fount", "M_BH")
ACKERMANN12_NORM = 1.85e39          # erg / s
ACKERMANN12_SLOPE = 1.16
ACKERMANN12_SFR = 1.7 * 0.79        # Msun / yr


def gamma_ray_relation(sfr):
    """L(0.1-100 GeV) [erg/s] of a star-forming galaxy with SFR [Msun/yr]."""
    return ACKERMANN12_NORM * (sfr / ACKERMANN12_SFR) ** ACKERMANN12_SLOPE


def predict(M_halo_z0, params=None, z_start=10.0, **solve_kwargs):
    """z = 0 observables of halos with masses M_halo_z0 [Msun] (1D).

    Returns a dict of JAX arrays of shape (n_halo,): M_halo, M_star, M_ISM, M_CGM,
    M_BH [Msun]; f_gas = M_ISM / M_star; Z_ISM, Z_CGM [Z_sun]; T_CGM [K];
    SFR [Msun/yr]; L_gamma [erg/s]; L_gamma_over_relation, the ratio of L_gamma to
    the Ackermann+12 relation at the model's SFR; P_cr_over_P_th; r_disc [kpc];
    and ``success``. Differentiable with respect to numeric entries of ``params``.
    """
    theta, model, use_ts, cooling, table = _prepare(params)
    M = jnp.atleast_1d(jnp.asarray(M_halo_z0, dtype=jnp.float64))
    out = solve(M, z_start, 0.0, params, n_save=2, **solve_kwargs)

    def final_fluxes(i):
        s = {k: out[k][i, -1] * M_SUN for k in MASS_KEYS}
        s.update(E_th=out["E_th"][i, -1], E_kin=out["E_kin"][i, -1],
                 E_CR=out["E_CR"][i, -1], J_ISM=out["J_ISM"][i, -1] * M_SUN * KPC * 1e5)
        return flux_function(model)(0.0, s, M[i] * M_SUN, theta, model=model,
                                    use_nfw_ts=use_ts, cooling=cooling,
                                    cooling_table=table)

    f = jax.vmap(final_fluxes)(jnp.arange(M.shape[0]))
    sfr = f["dM_SFR"] / M_SUN * YEAR
    L_gamma = f.get("L_gamma", 0.0 * sfr) + 0.0 * sfr
    # P V = (2/3) E_th in fire2's convention and E_th in the others'
    PV_th = ((2.0 / 3.0) if model.startswith("fire2") else 1.0) * out["E_th"][:, -1]
    return dict(
        M_halo=out["M_halo"][:, -1], M_star=out["M_star"][:, -1],
        M_ISM=out["M_ISM"][:, -1], M_CGM=out["M_CGM"][:, -1], M_BH=out["M_BH"][:, -1],
        f_gas=out["M_ISM"][:, -1] / out["M_star"][:, -1],
        Z_ISM=out["Z_ISM"][:, -1], Z_CGM=out["Z_CGM"][:, -1], T_CGM=out["T_CGM"][:, -1],
        SFR=sfr, L_gamma=L_gamma,
        L_gamma_over_relation=L_gamma / gamma_ray_relation(sfr),
        P_cr_over_P_th=out["E_CR"][:, -1] / 3.0 / PV_th,
        r_disc=f["r_disc"] / KPC, success=out["success"])


@dataclass(frozen=True)
class Target:
    """An observed relation: log10 of ``observable`` (a key of ``predict``) at halo
    masses ``M_halo`` [Msun] should equal ``log10_value`` within ``sigma`` dex."""
    name: str
    observable: str
    M_halo: tuple
    log10_value: tuple
    sigma: float = 0.2

    def __post_init__(self):
        if len(self.M_halo) != len(self.log10_value):
            raise ValueError(f"target {self.name!r}: M_halo and log10_value differ in length")
        if self.sigma <= 0:
            raise ValueError(f"target {self.name!r}: sigma must be positive")


def smhm_target(M_halo, sigma=0.2):
    """Median z = 0 stellar mass at the given halo masses (Behroozi+19)."""
    M = np.atleast_1d(np.asarray(M_halo, dtype=float))
    return Target("SMHM (Behroozi+19)", "M_star", tuple(M),
                  tuple(np.log10(np.asarray(behroozi19.Mstar(M, 0.0)))), sigma)


def gamma_ray_target(M_halo, sigma=0.3):
    """L_gamma on the Ackermann+12 relation at the model's own SFR."""
    M = np.atleast_1d(np.asarray(M_halo, dtype=float))
    return Target("L_gamma-SFR (Ackermann+12)", "L_gamma_over_relation", tuple(M),
                  (0.0,) * len(M), sigma)


def _layout(targets):
    """Unique halo masses of all targets, and each target's indices into them."""
    masses = np.unique(np.concatenate([np.asarray(t.M_halo, dtype=float) for t in targets]))
    index = [np.searchsorted(masses, np.asarray(t.M_halo, dtype=float)) for t in targets]
    return masses, index


def residuals(log10_x, names, targets, params=None, z_start=10.0, **solve_kwargs):
    """(log10 model - log10 observed) / sigma for every point of every target, with
    parameters ``names`` set to 10**log10_x. A halo whose integration failed counts
    as 10 sigma off, with no gradient."""
    masses, index = _layout(targets)
    p = {**(params or {}), **{n: 10.0 ** log10_x[i] for i, n in enumerate(names)}}
    obs = predict(masses, p, z_start, **solve_kwargs)
    out = []
    for t, idx in zip(targets, index, strict=True):
        model = jnp.log10(jnp.maximum(obs[t.observable][idx], 1e-300))
        r = (model - jnp.asarray(t.log10_value)) / t.sigma
        out.append(jnp.where(obs["success"][idx] & jnp.isfinite(r), r, 10.0))
    return jnp.concatenate(out)


@dataclass
class FitResult:
    names: tuple
    best: dict                  # parameter -> best-fit value
    log10_sigma: dict           # parameter -> 1 sigma in log10, from the Fisher matrix
    correlation: np.ndarray     # parameter correlation matrix (log10 space)
    chi2: float
    chi2_start: float
    n_points: int
    per_target: dict            # target name -> (halo masses, residuals in sigma)
    predictions: dict           # z = 0 observables at the best fit (NumPy)
    success: bool
    message: str
    n_evaluations: int
    jacobian: str               # "exact" or "finite differences" (the fallback)
    at_bound: tuple             # parameters that ended on a bound: their sigma means nothing


def fit(targets, free, params=None, z_start=10.0, max_evaluations=40, **solve_kwargs):
    """Fit the parameters in ``free`` to ``targets``.

    free : dict name -> (lower, upper) bounds; all must be positive, and are fitted
        in log10. Each starts from its value in ``params`` (or its default).
    Returns a ``FitResult``. The covariance is the inverse of J^T J at the best fit
    (J the Jacobian of the residuals): a local, Gaussian estimate that ignores
    model error and any parameter held fixed. The Jacobian is exact (forward mode
    through the solver); if that returns non-finite values, which happens for some
    parameter sets, the fit switches to central differences and says so in
    ``FitResult.jacobian``.
    """
    params = dict(params or {})
    names = tuple(free)
    start = np.array([float({**default_params, **params}[n]) for n in names])
    lo = np.array([free[n][0] for n in names], dtype=float)
    hi = np.array([free[n][1] for n in names], dtype=float)
    if np.any(lo <= 0) or np.any(start <= lo) or np.any(start >= hi):
        raise ValueError("bounds must be positive and strictly contain the start values")

    solve_kwargs = {"forward_mode": True, **solve_kwargs}

    def res(x):
        return residuals(x, names, targets, params, z_start, **solve_kwargs)

    exact = jax.jacfwd(res)
    used = {"exact": 0, "finite differences": 0}

    def jac(x, h=1e-3):
        """Exact Jacobian; central differences in log10 where that fails."""
        if not used["finite differences"]:
            try:
                J = np.asarray(exact(jnp.asarray(x)))
                if np.all(np.isfinite(J)):
                    used["exact"] += 1
                    return J
            except Exception:       # non-finite tangents inside the ODE solve
                pass
        used["finite differences"] += 1
        cols = []
        for i in range(len(x)):
            e = np.zeros(len(x))
            e[i] = h
            cols.append((np.asarray(res(jnp.asarray(x + e)))
                         - np.asarray(res(jnp.asarray(x - e)))) / (2 * h))
        return np.stack(cols, axis=1)
    x0 = np.log10(start)
    r0 = np.asarray(res(jnp.asarray(x0)))
    sol = least_squares(lambda x: np.asarray(res(jnp.asarray(x))), x0,
                        jac=jac,
                        bounds=(np.log10(lo), np.log10(hi)), max_nfev=max_evaluations,
                        x_scale=1.0)
    J = sol.jac
    cov = np.linalg.pinv(J.T @ J)
    sig = np.sqrt(np.diag(cov))
    masses, _ = _layout(targets)
    per_target, k = {}, 0
    for t in targets:
        per_target[t.name] = (np.asarray(t.M_halo), sol.fun[k:k + len(t.M_halo)])
        k += len(t.M_halo)
    best = {n: float(10.0 ** v) for n, v in zip(names, sol.x, strict=True)}
    pred = {k: np.asarray(v) for k, v in
            predict(masses, {**params, **best}, z_start, **solve_kwargs).items()}
    return FitResult(
        names=names, best=best, log10_sigma=dict(zip(names, sig, strict=True)),
        correlation=cov / np.outer(sig, sig), chi2=float(np.sum(sol.fun ** 2)),
        chi2_start=float(np.sum(r0 ** 2)), n_points=len(sol.fun), per_target=per_target,
        predictions=pred, success=bool(sol.success), message=str(sol.message),
        n_evaluations=int(sol.nfev),
        jacobian="finite differences" if used["finite differences"] else "exact",
        at_bound=tuple(n for n, v, a, b in zip(names, sol.x, np.log10(lo), np.log10(hi),
                                               strict=True)
                       if min(v - a, b - v) < 1e-6))
