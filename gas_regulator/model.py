"""Time integration of the gas-regulator model with diffrax.

``solve`` returns JAX arrays and can be differentiated with respect to any numeric
parameter, the halo mass or the start redshift; an array of halo masses is
integrated in one vmapped solve. ``run_single_halo`` and ``run_halo_grid`` wrap it
and return NumPy results.
"""
import warnings
from functools import cache

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from . import fire2, physics
from .constants import GYR, K_B, KPC, M_SUN, MU, YEAR, Z_SUN
from .cooling import get_table, resolve_table_path
from .cosmology import age_of_z, hubble, z_of_t
from .parameters import split_params
from .physics import (
    ENERGY_KEYS,
    J_SOLAR,
    SPECS,
    STATE_KEYS,
    T_vir,
    derivatives,
    floor_state,
    halo_accretion,
    initial_state,
    r_vir,
    state_units,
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


def flux_function(model):
    """The function returning every exchange term of ``model``."""
    return fire2.fluxes if SPECS[model].family == "fire2" else physics.fluxes


STATE_BOUND = 1e25     # in solver units (Msun, e_unit, J_UNIT); real states are < 1e16
# flux-dict entries returned with the solution, and the unit each is divided by
DIAGNOSTICS = {"T_CGM": 1.0, "Z_CGM": Z_SUN, "Z_ISM": Z_SUN, "v_turb": 1.0,
               "dM_SFR": M_SUN / YEAR, "L_gamma": 1.0, "r_disc": KPC, "Sigma_gas": 1.0,
               "P_cr_over_P_th": 1.0}


def _fluxes_at(t, y, args, *, model, use_nfw_ts, cooling, cooling_table, tabulated):
    """(flux dict, state units) at cosmic time t for the state y in solver units."""
    theta, M_halo_z0, e_unit, hist = args
    # A diverging iteration of the implicit solve can ask for the rates at absurd
    # states (1e150 Msun), where they overflow. Such a step is rejected, but a
    # non-finite value in it still poisons the derivatives of the solve.
    y = jnp.clip(y, -STATE_BOUND, STATE_BOUND)
    units = state_units(e_unit)
    s = floor_state({k: y[i] * units[k] for i, k in enumerate(STATE_KEYS)})
    halo = None
    if tabulated:       # dM/dt = M dlnM/dt and c_NFW, linear in time between nodes
        t_grid, dlnM_dt, c_grid = hist
        halo = (s["M_halo"] * jnp.interp(t, t_grid, dlnM_dt), jnp.interp(t, t_grid, c_grid))
    f = flux_function(model)(z_of_t(t), s, M_halo_z0, theta, model=model,
                             use_nfw_ts=use_nfw_ts, cooling=cooling,
                             cooling_table=cooling_table, halo=halo)
    return f, units


def _vector_field(t, y, args, *, model, use_nfw_ts, cooling, cooling_table,
                  tabulated=False):
    f, units = _fluxes_at(t, y, args, model=model, use_nfw_ts=use_nfw_ts,
                          cooling=cooling, cooling_table=cooling_table,
                          tabulated=tabulated)
    d = derivatives(f, args[0], model)
    return jnp.stack([jnp.asarray(d[k] / units[k], dtype=y.dtype) for k in STATE_KEYS])


def _solve(M_halo_z0, M_halo_init, z_start, save_z, theta, rtol, atol, dtmax, hist, *,
           model, use_nfw_ts, cooling, cooling_table, max_steps, tabulated,
           forward_mode=False):
    """(CGS state, diagnostics, success, number of steps) at the redshifts save_z."""
    static = dict(model=model, use_nfw_ts=use_nfw_ts, cooling=cooling,
                  cooling_table=cooling_table, tabulated=tabulated)
    s0 = initial_state(M_halo_init, z_start, theta)
    # energies are evolved in units of the initial specific virial energy times Msun,
    # so every non-zero component starts at >~ 1 and one atol serves them all
    Tvir0 = T_vir(M_halo_init, r_vir(M_halo_init, z_start, theta))
    e_unit = (K_B * Tvir0 / MU) * M_SUN
    units = state_units(e_unit)
    args = (theta, M_halo_z0, e_unit, hist)
    ts = age_of_z(save_z)
    t0, t1 = age_of_z(z_start), ts[-1]
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, y, a: _vector_field(t, y, a, **static)),
        diffrax.Kvaerno5(), t0=t0, t1=t1, dt0=(t1 - t0) * 1e-3,
        y0=jnp.stack([s0[k] / units[k] for k in STATE_KEYS]), args=args,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol, dtmax=dtmax),
        max_steps=max_steps, throw=False,
        adjoint=(diffrax.ForwardMode() if forward_mode
                 else diffrax.RecursiveCheckpointAdjoint()))

    def diagnostics(t, y):
        f = _fluxes_at(t, y, args, **static)[0]
        return {k: jnp.asarray(f[k] / unit, dtype=y.dtype) for k, unit in DIAGNOSTICS.items()}

    state = {k: sol.ys[..., i] * units[k] for i, k in enumerate(STATE_KEYS)}
    return (state, jax.vmap(diagnostics)(ts, sol.ys), diffrax.is_successful(sol.result),
            sol.stats["num_steps"])


@cache
def _compiled(model, use_nfw_ts, cooling, cooling_table, max_steps, batched, tabulated,
              forward_mode=False):
    def fn(M_halo_z0, M_halo_init, z_start, save_z, theta, rtol, atol, dtmax, hist):
        return _solve(M_halo_z0, M_halo_init, z_start, save_z, theta, rtol, atol, dtmax,
                      hist, model=model, use_nfw_ts=use_nfw_ts, cooling=cooling,
                      cooling_table=cooling_table, max_steps=max_steps,
                      tabulated=tabulated, forward_mode=forward_mode)
    if batched:     # one time grid for the batch; rates and concentrations per halo
        fn = jax.vmap(fn, in_axes=(0, 0, None, None, None, None, None, None,
                                   (None, 0, 0)))
    return jax.jit(fn)


def _history_arrays(history, theta):
    """(z_start, M_z0 [g], M_init [g], (t_grid, dlnM/dt, c_NFW)) of a tabulated
    accretion history: a dict with ``z`` (descending), ``M_halo`` [Msun] of shape (n,)
    or (n_halo, n), and optionally ``c_NFW`` of the same shape (default: the
    ``c_NFW`` parameter). The rate at each node is the centred difference of ln M in
    cosmic time (one-sided at the ends), never negative."""
    z = jnp.asarray(history["z"], dtype=jnp.float64)
    M = jnp.asarray(history["M_halo"], dtype=jnp.float64) * M_SUN
    if z.ndim != 1 or z.shape[0] < 3 or M.shape[-1] != z.shape[0]:
        raise ValueError("history needs z of shape (n >= 3,) and M_halo of shape (..., n)")
    if not bool(jnp.all(jnp.diff(z) < 0)):
        raise ValueError("history redshifts must be strictly descending")
    t, lnM = age_of_z(z), jnp.log(M)
    inner = (lnM[..., 2:] - lnM[..., :-2]) / (t[2:] - t[:-2])
    first = (lnM[..., 1:2] - lnM[..., :1]) / (t[1] - t[0])
    last = (lnM[..., -1:] - lnM[..., -2:-1]) / (t[-1] - t[-2])
    rate = jnp.maximum(jnp.concatenate([first, inner, last], axis=-1), 0.0)
    c = jnp.broadcast_to(jnp.asarray(history.get("c_NFW", theta["c_NFW"]),
                                     dtype=jnp.float64), M.shape)
    return z[0], M[..., -1], M[..., 0], (t, rate, c)


def _prepare(params, cooling_table=None):
    theta, model, use_ts, cooling, table = split_params(params)
    if cooling == "wiersma":
        table = resolve_table_path(table if cooling_table is None else cooling_table)
        get_table(table)    # read the file outside of tracing
    else:
        table = None
    return theta, model, use_ts, cooling, table


def _concrete(x):
    """x as a NumPy array, or None if it is being traced (then it is not checked)."""
    return None if isinstance(x, jax.core.Tracer) else np.asarray(x, dtype=float)


def _check_inputs(M_halo_z0, z_start, z_end, save_z, history):
    """Reject inputs that would fail later with an obscure message; return z_end."""
    if history is None and (M_halo_z0 is None or z_start is None):
        raise ValueError("give M_halo_z0 and z_start, or a tabulated history")
    M, z0 = _concrete(0.0 if M_halo_z0 is None else M_halo_z0), _concrete(
        0.0 if z_start is None else z_start)
    if M is not None and M.ndim > 1:
        raise ValueError("M_halo_z0 must be a scalar or a 1D array")
    if save_z is None:
        z_end = 0.0 if z_end is None else z_end
        zs = None if z0 is None or _concrete(z_end) is None or history is not None \
            else np.array([z0, _concrete(z_end)])
    else:
        zs = _concrete(save_z)
        if zs is not None:
            if z_end is not None and _concrete(z_end) is not None \
                    and abs(zs[-1] - _concrete(z_end)) > 1e-12:
                raise ValueError(f"save_z ends at z = {zs[-1]} but z_end = {z_end}; "
                                 "leave z_end out when giving save_z")
            z_end = zs[-1]
            if history is None and z0 is not None and zs[0] > z0:
                raise ValueError("save_z must not exceed z_start")
        elif z_end is None:
            z_end = save_z[-1]
    if zs is not None and (zs.ndim != 1 or np.any(np.diff(zs) >= 0)):
        raise ValueError("redshifts must be strictly descending "
                         "(z_start > z_end; save_z from early to late)")
    return z_end


def solve(M_halo_z0=None, z_start=None, z_end=None, params=None, *, save_z=None,
          n_save=60, rtol=1e-6, atol=1e-6, max_step=None, M_halo_init=None,
          max_steps=100_000, history=None, forward_mode=False):
    """Integrate one halo (or, for an array of M_halo_z0, a batch) from z_start to z_end.

    Parameters
    ----------
    M_halo_z0 : halo mass at z = 0 [Msun]; scalar or 1D array.
    z_start, z_end : initial and final redshift (z_end: 0, or the last of save_z).
    params : dict overriding entries of ``default_params``.
    save_z : redshifts at which to return the state (strictly descending, none
        above z_start; the run ends at the last); default ``n_save`` points linear
        in z between z_start and z_end.
    rtol, atol : tolerances on the scaled state (masses in Msun, energies in
        units of the initial virial specific energy times Msun).
    max_step : largest time step [s].
    M_halo_init : halo mass at z_start [Msun]; default from the accretion law.
    history : tabulated accretion history replacing the accretion law, a dict with
        ``z`` (descending, ending at z_end), ``M_halo`` [Msun] of shape (n,) or
        (n_halo, n), and optionally ``c_NFW`` of the same shape. The run starts at
        its first redshift with its first mass; M_halo_z0, z_start and M_halo_init
        are then taken from it. See ``gas_regulator.histories``.
    forward_mode : differentiate the solve in forward mode (``jax.jvp``,
        ``jax.jacfwd``) instead of reverse mode (``jax.grad``, ``jax.jacrev``).
        Cheaper when there are fewer parameters than outputs.

    Returns
    -------
    dict of JAX arrays, time along the last axis, with the same keys for every
    model (a reservoir the model does not have is zero):

    M_halo, M_CGM, M_ISM, M_star, M_Z_CGM, M_Z_ISM, M_fount, M_Z_fount, M_BH [Msun];
    J_ISM [Msun kpc km/s]; E_th, E_kin, E_CR, E_CGM (their sum) [erg]; T_CGM [K];
    Z_CGM, Z_ISM [Z_sun]; v_turb [cm/s]; SFR [Msun/yr]; L_gamma [erg/s]; r_disc
    [kpc]; Sigma_gas [g/cm^2]; P_cr_over_P_th; redshift; time [Gyr]; ``success``
    (False where the integration stopped early; those states are not valid) and
    ``num_steps``.
    """
    theta, model, use_ts, cooling, table = _prepare(params)
    z_end = _check_inputs(M_halo_z0, z_start, z_end, save_z, history)
    if (table is not None and not get_table(table).redshift_dependent
            and (_concrete(z_start) is None or history is not None or z_start > 0)):
        warnings.warn(
            f"cooling uses the single z = 0 table {table} at every redshift; point "
            "GAS_REGULATOR_COOLING_TABLES or the 'cooling_table' parameter at the "
            "full Wiersma+09 set for redshift-dependent cooling", stacklevel=2)
    if history is not None:
        z_start, M0, M_init, hist = _history_arrays(history, theta)
        if abs(float(history["z"][-1]) - z_end) > 1e-12:
            raise ValueError("the history must end at z_end")
    else:
        M0 = jnp.asarray(M_halo_z0, dtype=jnp.float64) * M_SUN
        hist = (jnp.zeros(2), jnp.zeros((*M0.shape, 2)), jnp.zeros((*M0.shape, 2)))
    if save_z is None:
        save_z = jnp.linspace(z_start, z_end, n_save)
    save_z = jnp.asarray(save_z, dtype=jnp.float64)
    if history is not None:
        pass        # M_init comes from the table
    elif M_halo_init is None:
        M_init = halo_mass_at(M0, z_start, theta) if M0.ndim == 0 else \
            jax.vmap(halo_mass_at, in_axes=(0, None, None))(M0, z_start, theta)
    else:
        M_init = jnp.broadcast_to(jnp.asarray(M_halo_init, dtype=jnp.float64) * M_SUN,
                                  M0.shape)
    dtmax = jnp.inf if max_step is None else max_step
    run = _compiled(model, use_ts, cooling, table, int(max_steps), M0.ndim == 1,
                    history is not None, bool(forward_mode))
    s, diag, ok, nsteps = run(M0, M_init, z_start, save_z, theta, rtol, atol, dtmax, hist)
    out = {k: s[k] / (1.0 if k in ENERGY_KEYS else J_SOLAR if k == "J_ISM" else M_SUN)
           for k in STATE_KEYS}
    if not SPECS[model].ism_metals:     # the seed is carried along but means nothing
        out["M_Z_ISM"] = jnp.zeros_like(out["M_Z_ISM"])
    out["E_CGM"] = s["E_th"] + s["E_kin"] + s["E_CR"]
    out.update({("SFR" if k == "dM_SFR" else k): v for k, v in diag.items()})
    out.update(redshift=save_z, time=age_of_z(save_z) / GYR, success=ok, num_steps=nsteps)
    return out


def _to_numpy(out, model, params, table):
    res = {k: np.asarray(v) for k, v in out.items()}
    res.update(model=model, params=dict(params or {}), cooling_table=table)
    return res


def run_single_halo(M_halo_z0=None, z_start=None, z_end=0.0, params=None, n_save=60,
                    rtol=1e-6, atol=1e-6, max_step=None, M_halo_init=None,
                    max_steps=100_000, history=None):
    """Integrate one halo and return NumPy arrays (masses in Msun, energies in erg,
    metallicities in Z_sun, time in Gyr). Raises ``SolverError`` if the integration
    does not reach z_end. See ``solve`` for the arguments."""
    _, model, _, _, table = _prepare(params)
    out = solve(M_halo_z0, z_start, z_end, params, n_save=n_save, rtol=rtol, atol=atol,
                max_step=max_step, M_halo_init=M_halo_init, max_steps=max_steps,
                history=history)
    if not bool(out["success"]):
        M0 = history["M_halo"][-1] if history is not None else M_halo_z0
        raise SolverError(
            f"integration of the M_halo(z = 0) = {float(M0):.3e} Msun halo from "
            f"z = {float(out['redshift'][0])} "
            f"stopped after {int(out['num_steps'])} steps (max_steps = {max_steps})")
    return _to_numpy(out, model, params, table)


def run_halo_grid(M_halo_z0=None, z_start=None, z_end=0.0, params=None, n_save=2,
                  rtol=1e-6, atol=1e-6, max_step=None, max_steps=100_000, history=None):
    """Integrate a 1D array of halo masses in one vmapped solve.

    Returns NumPy arrays of shape (n_halo, n_save). Halos whose integration failed
    have ``success`` False and NaN in every other field.
    """
    _, model, _, _, table = _prepare(params)
    if history is not None:
        history = {**history, "M_halo": np.atleast_2d(history["M_halo"])}
        if "c_NFW" in history:
            history["c_NFW"] = np.broadcast_to(history["c_NFW"], history["M_halo"].shape)
    out = solve(None if history is not None else np.atleast_1d(M_halo_z0), z_start, z_end,
                params, n_save=n_save, rtol=rtol, atol=atol, max_step=max_step,
                max_steps=max_steps, history=history)
    res = _to_numpy(out, model, params, table)
    bad = ~res["success"]
    for k, v in res.items():
        if isinstance(v, np.ndarray) and v.ndim == 2 and v.dtype.kind == "f":
            res[k] = np.where(bad[:, None], np.nan, v)
    return res
