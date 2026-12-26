"""The flat-LCDM background and the backward halo-mass extrapolation."""
import numpy as np
import pytest
from conftest import GYR, H0, M_SUN, OMEGA_L, OMEGA_M, hubble, rel, theta_of
from scipy.integrate import quad

from gas_regulator import cosmology, halo_mass_at


@pytest.mark.parametrize("z", [0.0, 0.5, 1.0, 3.0, 6.0, 10.0])
def test_age_is_the_integral_of_dt(z):
    want, _ = quad(lambda zz: 1.0 / ((1 + zz) * hubble(zz)), z, np.inf, epsrel=1e-12)
    assert rel(float(cosmology.age_of_z(z)), want) < 1e-9
    assert abs(float(cosmology.z_of_t(cosmology.age_of_z(z))) - z) < 1e-10


def test_age_today():
    # H0 = 70, Omega_m = 0.3: 13.47 Gyr
    assert rel(float(cosmology.age_of_z(0.0)) / GYR, 13.467) < 2e-3


def test_hubble_and_critical_density():
    assert rel(float(cosmology.hubble(2.0)), H0 * np.sqrt(OMEGA_M * 27 + OMEGA_L)) < 1e-12
    assert rel(float(cosmology.rho_crit(0.0)), 9.2e-30) < 5e-3


@pytest.mark.parametrize("log_M0", [10.0, 12.0])
def test_halo_mass_extrapolation_inverts_the_accretion_law(log_M0):
    """M(z) from halo_mass_at must satisfy dM/dt of the accretion law: integrate
    forward from z = 4 with an independent quadrature and recover M(z = 0)."""
    from scipy.integrate import solve_ivp
    theta = theta_of()
    M0 = 10 ** log_M0 * M_SUN
    M4 = float(halo_mass_at(M0, 4.0, theta))

    def dM_dz(z, M):
        mdot = 0.47 / GYR * M * (M / (1e12 * M_SUN)) ** 0.15 * ((1 + z) / 3) ** 2.25
        return -mdot / ((1 + z) * hubble(z))

    back = solve_ivp(dM_dz, (4.0, 0.0), [M4], rtol=1e-11, atol=0.0).y[0, -1]
    assert rel(back, M0) < 1e-7
    assert M4 < 0.3 * M0 and float(halo_mass_at(M0, 0.0, theta)) == pytest.approx(M0)
