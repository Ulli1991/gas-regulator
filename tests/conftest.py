"""Shared helpers and fixtures for the gas_regulator test suite.

Nothing here integrates at import time; the reusable solves are session-scoped
fixtures so a given configuration is integrated (and compiled) once.
"""
import os

import numpy as np
import pytest

import gas_regulator
from gas_regulator import default_params, run_single_halo
from gas_regulator.parameters import split_params

# Pin the bundled z = 0 table: the reference values below were computed with it, and
# a full redshift set in data/cooling_tables/ would otherwise be picked up instead.
os.environ["GAS_REGULATOR_COOLING_TABLES"] = gas_regulator.cooling.BUNDLED_TABLE

# Constants written out here, independently of gas_regulator.constants (CGS).
G = 6.674e-8
K_B = 1.381e-16
M_P = 1.673e-24
M_SUN = 1.989e33
PC = 3.086e18
YR = 3.154e7
GYR = 1e9 * YR
MU = 0.6 * M_P
MU_H = M_P / 0.75
H0 = 70.0 * 1e5 / (1e6 * PC)
OMEGA_M, OMEGA_L = 0.3, 0.7

MODELS = ("baseline", "hybrid", "turb", "turbcr")
MODEL_FLAGS = {
    "baseline": dict(model="baseline"),
    "hybrid": dict(model="hybrid"),
    "turb": dict(enable_turbulence=True),
    "turbcr": dict(enable_turbulence=True, enable_cosmic_rays=True),
}
# the loadings of the figure fiducials (constant with halo mass)
FIDUCIAL = dict(eta_M_norm=0.1, eta_M_beta=0.0, eta_E_A=0.1, eta_E_lambda=0.0, eta_Z=0.5)


def rel(got, want):
    """Relative error |got - want| / |want|."""
    return abs(got - want) / max(abs(want), 1e-300)


def theta_of(**over):
    """Float parameter dict (plain floats) with overrides."""
    theta = split_params(over)[0]
    return {k: float(v) for k, v in theta.items()}


def hubble(z):
    return H0 * np.sqrt(OMEGA_M * (1 + z) ** 3 + OMEGA_L)


def virial(M_halo, z, Delta=200.0):
    """(r_vir, specific virial energy k T_vir / mu) from the definitions."""
    rho_c = 3 * hubble(z) ** 2 / (8 * np.pi * G)
    r = (3 * M_halo / (4 * np.pi * Delta * rho_c)) ** (1 / 3)
    return r, 0.5 * G * M_halo / r


def random_state(rng, hot=None):
    """A plausible CGS state at a random redshift. ``hot`` forces the CGM above
    (True) or below (False) the virial energy; None draws either."""
    z = rng.uniform(0.0, 5.0)
    M_halo = 10 ** rng.uniform(10, 12.5) * M_SUN
    _, e_vir = virial(M_halo, z)
    M_CGM = 0.16 * M_halo * 10 ** rng.uniform(-2.5, -0.3)
    M_ISM = 0.16 * M_halo * 10 ** rng.uniform(-3, -1)
    M_star = 0.16 * M_halo * 10 ** rng.uniform(-3.5, -0.5)
    lo, hi = {None: (-0.7, 0.7), True: (0.05, 0.7), False: (-0.7, -0.05)}[hot]
    E_total = e_vir * M_CGM * 10 ** rng.uniform(lo, hi)
    split = rng.dirichlet([4.0, 2.0, 1.0])
    s = dict(M_halo=M_halo, M_CGM=M_CGM, M_ISM=M_ISM, M_star=M_star,
             E_th=split[0] * E_total, E_kin=split[1] * E_total, E_CR=split[2] * E_total,
             M_Z_CGM=M_CGM * 0.0134 * 10 ** rng.uniform(-2, 0.3),
             M_Z_ISM=M_ISM * 0.0134 * 10 ** rng.uniform(-2, 0.5))
    s["M_fount"] = s["M_Z_fount"] = 0.0      # see with_fountain
    s["M_BH"] = 0.0
    # ISM angular momentum: that of a disc with 0.3 to 3 times the halo's specific j
    r, _ = virial(M_halo, z)
    s["J_ISM"] = M_ISM * np.sqrt(2 * G * M_halo * r) * 0.035 * 10 ** rng.uniform(-0.5, 0.5)
    return z, s


def with_fountain(s, rng, model="hybrid"):
    """The state with gas (and, outside 'baseline', metals) held in the fountain."""
    s = dict(s)
    s["M_fount"] = s["M_ISM"] * 10 ** rng.uniform(-2, 0)
    s["M_Z_fount"] = (0.0 if model == "baseline"
                      else s["M_fount"] * 0.0134 * 10 ** rng.uniform(-2, 0.5))
    return s


def restrict(s, model):
    """Zero the energy reservoirs a model does not evolve, keeping E_total."""
    s = dict(s)
    if model == "baseline":
        s["M_Z_ISM"] = s["M_Z_fount"] = 0.0
    if model in ("baseline", "hybrid"):
        s["E_th"] += s["E_kin"] + s["E_CR"]
        s["E_kin"] = s["E_CR"] = 0.0
    elif model in ("turb", "fire2"):      # 'turbcr' and 'fire2cr' keep all three
        s["E_th"] += s["E_CR"]
        s["E_CR"] = 0.0
    return s


@pytest.fixture(scope="session")
def fiducial_runs():
    """z = 3 -> 0 solves of the fiducial 1e11 Msun halo, one per model, tight tolerance."""
    return {m: run_single_halo(1e11, 3.0, params={**FIDUCIAL, **MODEL_FLAGS[m]},
                               n_save=40, rtol=1e-8, atol=1e-8) for m in MODELS}


@pytest.fixture(scope="session")
def defaults():
    return dict(default_params)
