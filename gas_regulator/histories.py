"""Tabulated halo accretion histories for ``solve(history=...)``.

A history is a dict with ``z`` (descending redshifts ending at the final one),
``M_halo`` [Msun] of shape (n,) or (n_halo, n), and optionally ``c_NFW`` of the same
shape. Histories read from merger trees (main-progenitor branches) can be passed in
the same form; smooth them first, since the solver takes the accretion rate from
differences of ln M between nodes.
"""
import numpy as np
from scipy.integrate import solve_ivp

from .constants import GYR
from .cosmology import hubble
from .parameters import split_params


def _law(M_msun, z, theta):
    """d ln M / dt [1/s] of the model's accretion law."""
    return (theta["halo_accr_norm"] * (M_msun / 1e12) ** theta["halo_accr_M_exp"]
            * ((1.0 + z) / 3.0) ** theta["halo_accr_z_exp"] / GYR)


def redshift_grid(z_start, z_end=0.0, n=200):
    """n redshifts from z_start to z_end, uniform in ln(1 + z)."""
    z = np.expm1(np.linspace(np.log1p(z_start), np.log1p(z_end), n))
    z[0], z[-1] = z_start, z_end
    return z


def sample_histories(M_halo_z0, z_start, n_halo=1, sigma=0.0, n_modes=4, seed=0,
                     params=None, z_end=0.0, n=200):
    """Histories that follow the model's accretion law times a smooth random factor,
    all ending at M_halo_z0 [Msun].

    d ln M / dt = law(M, z) exp(delta(z)), where delta is a sum of ``n_modes`` cosines
    in ln(1 + z) with random amplitudes and phases and an rms of ``sigma`` (natural
    log) over the history. sigma = 0 returns the accretion law itself. The scatter
    model is a stand-in with no calibration: it is meant for testing how results
    depend on assembly history, not as a halo population model.
    """
    theta = {k: float(v) for k, v in split_params(params)[0].items()}
    z = redshift_grid(z_start, z_end, n)
    u = np.log1p(z) / np.log1p(z_start)
    rng = np.random.default_rng(seed)
    M0 = np.broadcast_to(np.asarray(M_halo_z0, dtype=float), (n_halo,))
    out = np.empty((n_halo, n))
    for i in range(n_halo):
        amp = rng.normal(size=n_modes) / np.sqrt(np.arange(1, n_modes + 1))
        phase = rng.uniform(0, 2 * np.pi, n_modes)
        delta = sum(a * np.cos(np.pi * (k + 1) * u + p)
                    for k, (a, p) in enumerate(zip(amp, phase, strict=True)))
        delta = sigma * (delta - delta.mean()) / max(delta.std(), 1e-30) if sigma else 0 * u

        def rhs(zz, lnM, delta=delta):      # d ln M / dz
            boost = np.exp(np.interp(zz, z[::-1], delta[::-1]))
            return -_law(np.exp(lnM), zz, theta) * boost / ((1.0 + zz) * float(hubble(zz)))

        sol = solve_ivp(rhs, (z_end, z_start), [np.log(M0[i])], t_eval=z[::-1],
                        rtol=1e-10, atol=1e-12)
        out[i] = np.exp(sol.y[0][::-1])
    return {"z": z, "M_halo": out if n_halo > 1 else out[0]}


def from_law(M_halo_z0, z_start, params=None, z_end=0.0, n=200):
    """The model's own accretion law as a table (for checks and as a template)."""
    return sample_histories(M_halo_z0, z_start, params=params, z_end=z_end, n=n)


__all__ = ["from_law", "redshift_grid", "sample_histories"]
