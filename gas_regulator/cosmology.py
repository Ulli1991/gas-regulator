"""Flat-LCDM background, analytic and differentiable."""
import jax.numpy as jnp

from .constants import H0, OMEGA_L, OMEGA_M, G

_A_AGE = 2.0 / (3.0 * H0 * OMEGA_L ** 0.5)
_B_AGE = (OMEGA_L / OMEGA_M) ** 0.5


def age_of_z(z):
    """Age of the universe at redshift z [s]."""
    return _A_AGE * jnp.arcsinh(_B_AGE * (1.0 + z) ** -1.5)


def z_of_t(t):
    """Redshift at cosmic time t [s]; the exact inverse of ``age_of_z``."""
    return (_B_AGE / jnp.sinh(t / _A_AGE)) ** (2.0 / 3.0) - 1.0


def hubble(z):
    """H(z) [s^-1]."""
    return H0 * jnp.sqrt(OMEGA_M * (1.0 + z) ** 3 + OMEGA_L)


def rho_crit(z):
    """Critical density [g cm^-3]."""
    return 3.0 * hubble(z) ** 2 / (8.0 * jnp.pi * G)
