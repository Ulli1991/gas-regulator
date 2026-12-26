"""The solution is differentiable end to end: jax.grad against finite differences."""
import jax
import jax.numpy as jnp
import pytest
from conftest import FIDUCIAL, MODEL_FLAGS

from gas_regulator import solve

pytestmark = pytest.mark.slow
TOL = dict(n_save=2, rtol=1e-9, atol=1e-9)


def log_mstar(params, M=1e11):
    return jnp.log(solve(M, 3.0, params=params, **TOL)["M_star"][-1])


CASES = [("baseline", k) for k in ("eta_E_A", "eta_M_norm", "f_rec", "alpha")] + \
    [(m, "eta_E_A") for m in ("hybrid", "pandya", "turbcr")]


@pytest.mark.parametrize("model,key", CASES)
def test_gradient_of_stellar_mass_with_respect_to_a_parameter(model, key):
    base = {**FIDUCIAL, **MODEL_FLAGS[model]}
    x0 = float({**{"f_rec": 0.4, "alpha": 1.4}, **FIDUCIAL}[key])

    def f(x):
        return log_mstar({**base, key: x})

    grad = float(jax.grad(f)(x0))
    # a step large enough that the solver tolerance does not dominate the difference
    h = 3e-3 * x0
    fd = float((f(x0 + h) - f(x0 - h)) / (2 * h))
    assert abs(fd) > 1e-3 and grad == pytest.approx(fd, rel=1e-2, abs=1e-3)


def test_gradient_with_respect_to_halo_mass_and_start_redshift():
    f = lambda M: log_mstar(FIDUCIAL, M)  # noqa: E731
    grad = float(jax.grad(f)(1e11))
    fd = float((f(1e11 * 1.0001) - f(1e11 * 0.9999)) / (2e-4 * 1e11))
    assert grad == pytest.approx(fd, rel=2e-3)

    g = lambda z: jnp.log(solve(1e11, z, params=FIDUCIAL, **TOL)["M_star"][-1])  # noqa: E731
    grad = float(jax.grad(g)(3.0))
    fd = float((g(3.0 + 1e-4) - g(3.0 - 1e-4)) / 2e-4)
    assert grad == pytest.approx(fd, rel=5e-3)


def test_gradient_of_several_observables_at_once():
    def obs(eta):
        out = solve(1e11, 3.0, params={**FIDUCIAL, "eta_E_A": eta[0], "eta_M_norm": eta[1]},
                    **TOL)
        return jnp.log(jnp.stack([out["M_star"][-1], out["M_CGM"][-1], out["Z_CGM"][-1]]))

    x0 = jnp.array([0.1, 0.1])
    jac = jax.jacrev(obs)(x0)
    assert jac.shape == (3, 2) and bool(jnp.all(jnp.isfinite(jac)))
    h = 3e-4
    fd = (obs(x0.at[0].add(h)) - obs(x0.at[0].add(-h))) / (2 * h)
    assert jnp.allclose(jac[:, 0], fd, rtol=1e-2)
