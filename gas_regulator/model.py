"""Time integration of the gas-regulator model with diffrax.

``solve`` is pure JAX: it can be differentiated with respect to any numeric
parameter, the halo mass or the redshifts, and vmapped. ``run_single_halo`` and
``run_halo_grid`` wrap it and return NumPy results in solar units.
"""
from functools import cache

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from . import fire2
from .constants import GYR, K_B, KPC, M_SUN, MU, Z_SUN
from .cooling import get_table, resolve_table_path
from .cosmology import age_of_z, hubble, z_of_t
from .parameters import split_params
from .physics import (
    ENERGY_KEYS,
    EXTRA_KEYS,
    FOUNTAIN_KEYS,
    J_UNIT,
    STATE_KEYS,
    T_vir,
    derivatives,
    floor_state,
    fluxes,
    halo_accretion,
    initial_state,
    r_vir,
)


class SolverError(RuntimeError):
    """The ODE integration did not reach z_end (step limit or solver failure)."""


def _dlnM_dz(z, lnM, theta):
    M = jnp.exp(lnM)
    return -halo_accretion(M, z, theta) / (M * (1.0 + z) * hubble(z))


def halo_mass_at(M_halo_z0, z, theta):
    """Halo mass [g] at redshift z of a halo with mass M_halo_z0 [g] at z = 0,
    from the accretion law integrated backwards in redshift."""
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(_dlnM_dz), diffrax.Dopri5(), t0=0.0, t1=z, dt0=None,
        y0=jnp.log(M_halo_z0), args=theta,
        stepsize_controller=diffrax.PIDController(rtol=1e-10, atol=1e-12),
        max_steps=10_000)
    return jnp.exp(sol.ys[-1])


def _units(model, e_unit):
    """Scaling of each state component: Msun for masses, e_unit for energies and
    Msun kpc (100 km/s) for the angular momentum."""
    return {k: (e_unit if k in ENERGY_KEYS else J_UNIT if k == "J_ISM" else M_SUN)
            for k in STATE_KEYS[model]}


def _unpack(y, model, e_unit):
    units = _units(model, e_unit)
    s = {k: y[..., i] * units[k] for i, k in enumerate(STATE_KEYS[model])}
    for k in (*ENERGY_KEYS, "M_Z_ISM", *FOUNTAIN_KEYS, *EXTRA_KEYS):
        s.setdefault(k, jnp.zeros_like(s["M_halo"]))
    return s


def flux_function(model):
    """The function returning every exchange term of ``model``."""
    return fire2.fluxes if model.startswith("fire2") else fluxes


def _vector_field(t, y, args, *, model, use_nfw_ts, cooling, cooling_table):
    theta, M_halo_z0, e_unit = args
    s = floor_state(_unpack(y, model, e_unit))
    f = flux_function(model)(z_of_t(t), s, M_halo_z0, theta, model=model,
                             use_nfw_ts=use_nfw_ts, cooling=cooling,
                             cooling_table=cooling_table)
    d = derivatives(f, theta, model)
    units = _units(model, e_unit)
    return jnp.stack([d[k] / units[k] for k in STATE_KEYS[model]])


def _solve(M_halo_z0, M_halo_init, z_start, save_z, theta, rtol, atol, dtmax, *,
           model, use_nfw_ts, cooling, cooling_table, max_steps):
    s0 = initial_state(M_halo_init, z_start, theta)
    # energies are evolved in units of the initial specific virial energy times Msun,
    # so every non-zero component starts at >~ 1 and one atol serves them all
    Tvir0 = T_vir(M_halo_init, r_vir(M_halo_init, z_start, theta))
    e_unit = (K_B * Tvir0 / MU) * M_SUN
    units = _units(model, e_unit)
    y0 = jnp.stack([s0[k] / units[k] for k in STATE_KEYS[model]])

    def vf(t, y, args):
        return _vector_field(t, y, args, model=model, use_nfw_ts=use_nfw_ts,
                             cooling=cooling, cooling_table=cooling_table)

    ts = age_of_z(save_z)
    t0, t1 = age_of_z(z_start), ts[-1]
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(vf), diffrax.Kvaerno5(), t0=t0, t1=t1, dt0=(t1 - t0) * 1e-3,
        y0=y0, args=(theta, M_halo_z0, e_unit), saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol, dtmax=dtmax),
        max_steps=max_steps, throw=False)
    state = _unpack(sol.ys, model, e_unit)
    return state, diffrax.is_successful(sol.result), sol.stats["num_steps"]


@cache
def _compiled(model, use_nfw_ts, cooling, cooling_table, max_steps, batched):
    def fn(M_halo_z0, M_halo_init, z_start, save_z, theta, rtol, atol, dtmax):
        return _solve(M_halo_z0, M_halo_init, z_start, save_z, theta, rtol, atol, dtmax,
                      model=model, use_nfw_ts=use_nfw_ts, cooling=cooling,
                      cooling_table=cooling_table, max_steps=max_steps)
    if batched:
        fn = jax.vmap(fn, in_axes=(0, 0, None, None, None, None, None, None))
    return jax.jit(fn)


def _prepare(params, cooling_table=None):
    theta, model, use_ts, cooling, table = split_params(params)
    if cooling == "wiersma":
        table = resolve_table_path(table if cooling_table is None else cooling_table)
        get_table(table)    # read the file outside of tracing
    else:
        table = None
    return theta, model, use_ts, cooling, table


def solve(M_halo_z0, z_start, z_end=0.0, params=None, *, save_z=None, n_save=60,
          rtol=1e-6, atol=1e-6, max_step=None, M_halo_init=None, max_steps=100_000):
    """Integrate one halo (or, for an array of M_halo_z0, a batch) from z_start to z_end.

    Parameters
    ----------
    M_halo_z0 : halo mass at z = 0 [Msun]; scalar or 1D array.
    z_start, z_end : initial and final redshift.
    params : dict overriding entries of ``default_params``.
    save_z : redshifts at which to return the state (descending, ending at the
        final redshift); default ``n_save`` points linear in z.
    rtol, atol : tolerances on the scaled state (masses in Msun, energies in
        units of the initial virial specific energy times Msun).
    max_step : largest time step [s].
    M_halo_init : halo mass at z_start [Msun]; default from the accretion law.

    Returns
    -------
    dict of JAX arrays, time along the last axis: M_halo, M_CGM, M_ISM, M_star,
    M_Z_CGM, M_Z_ISM, M_fount, M_Z_fount, M_BH [Msun], J_ISM [Msun kpc km/s], E_th,
    E_kin, E_CR, E_CGM [erg], T_CGM [K], Z_CGM, Z_ISM [Z_sun], redshift, time [Gyr],
    and ``success`` (False where the integration stopped early; those states are not
    valid) and ``num_steps``.
    """
    theta, model, use_ts, cooling, table = _prepare(params)
    M0 = jnp.asarray(M_halo_z0, dtype=jnp.float64) * M_SUN
    if save_z is None:
        save_z = jnp.linspace(z_start, z_end, n_save)
    save_z = jnp.asarray(save_z, dtype=jnp.float64)
    if M_halo_init is None:
        M_init = halo_mass_at(M0, z_start, theta) if M0.ndim == 0 else \
            jax.vmap(halo_mass_at, in_axes=(0, None, None))(M0, z_start, theta)
    else:
        M_init = jnp.broadcast_to(jnp.asarray(M_halo_init, dtype=jnp.float64) * M_SUN,
                                  M0.shape)
    dtmax = jnp.inf if max_step is None else max_step
    run = _compiled(model, use_ts, cooling, table, int(max_steps), M0.ndim == 1)
    s, ok, nsteps = run(M0, M_init, z_start, save_z, theta, rtol, atol, dtmax)

    M_CGM = jnp.maximum(s["M_CGM"], 1e-30 * M_SUN)
    M_ISM = jnp.maximum(s["M_ISM"], 1e-30 * M_SUN)
    out = {k: s[k] / M_SUN for k in ("M_halo", "M_CGM", "M_ISM", "M_star",
                                     "M_Z_CGM", "M_Z_ISM", "M_fount", "M_Z_fount",
                                     "M_BH")}
    out["J_ISM"] = s["J_ISM"] / (M_SUN * KPC * 1e5)
    out.update(
        E_th=s["E_th"], E_kin=s["E_kin"], E_CR=s["E_CR"],
        E_CGM=s["E_th"] + s["E_kin"] + s["E_CR"],
        # E_th / M is k T / mu, except (3/2) k T / mu in the fire2 model
        T_CGM=((2.0 / 3.0) * fire2.MU_P23 if model.startswith("fire2") else MU) / K_B
        * s["E_th"] / M_CGM,
        Z_CGM=s["M_Z_CGM"] / M_CGM / Z_SUN, Z_ISM=s["M_Z_ISM"] / M_ISM / Z_SUN,
        v_turb=jnp.sqrt(2.0 * jnp.maximum(s["E_kin"], 0.0) / M_CGM),
        redshift=save_z, time=age_of_z(save_z) / GYR, success=ok, num_steps=nsteps)
    return out


def _to_numpy(out, model, params, table):
    res = {k: np.asarray(v) for k, v in out.items()}
    if model in ("baseline", "hybrid"):
        for k in ("E_th", "E_kin", "v_turb"):
            del res[k]
    if model == "baseline":
        for k in ("M_Z_ISM", "Z_ISM"):
            del res[k]
    if model not in ("turbcr", "fire2cr"):
        del res["E_CR"]
    res.update(model=model, params=dict(params or {}), cooling_table=table)
    return res


def run_single_halo(M_halo_z0, z_start, z_end=0.0, params=None, n_save=60,
                    rtol=1e-6, atol=1e-6, max_step=None, M_halo_init=None,
                    max_steps=100_000):
    """Integrate one halo and return NumPy arrays (masses in Msun, energies in erg,
    metallicities in Z_sun, time in Gyr). Raises ``SolverError`` if the integration
    does not reach z_end. See ``solve`` for the arguments."""
    _, model, _, _, table = _prepare(params)
    out = solve(M_halo_z0, z_start, z_end, params, n_save=n_save, rtol=rtol, atol=atol,
                max_step=max_step, M_halo_init=M_halo_init, max_steps=max_steps)
    if not bool(out["success"]):
        raise SolverError(
            f"integration of M_halo(z=0) = {float(M_halo_z0):.3e} Msun from z = {z_start} "
            f"stopped after {int(out['num_steps'])} steps (max_steps = {max_steps})")
    return _to_numpy(out, model, params, table)


def run_halo_grid(M_halo_z0, z_start, z_end=0.0, params=None, n_save=2,
                  rtol=1e-6, atol=1e-6, max_step=None, max_steps=100_000):
    """Integrate a 1D array of halo masses in one vmapped solve.

    Returns NumPy arrays of shape (n_halo, n_save). Halos whose integration failed
    have ``success`` False and NaN in every other field.
    """
    _, model, _, _, table = _prepare(params)
    out = solve(np.atleast_1d(M_halo_z0), z_start, z_end, params, n_save=n_save,
                rtol=rtol, atol=atol, max_step=max_step, max_steps=max_steps)
    res = _to_numpy(out, model, params, table)
    bad = ~res["success"]
    for k, v in res.items():
        if isinstance(v, np.ndarray) and v.ndim == 2 and v.dtype.kind == "f":
            res[k] = np.where(bad[:, None], np.nan, v)
    return res
