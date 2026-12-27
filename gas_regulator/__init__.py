"""Gas-regulator models of star formation regulated by the CGM: Carr et al. 2023 and
Pandya et al. 2023 as published, and extensions with turbulence, cosmic rays, a
fountain, a gas disc, wind escape and a black hole. Differentiable, with a fitting
layer (``fit``) for galaxy scaling relations.

The model is written in JAX/diffrax and needs 64-bit floats, which importing this
package enables for the whole process (``jax_enable_x64``).

Set ``JAX_REGULATOR_MAX_CORES=N`` before the first import to restrict the process to
N cores and single-threaded BLAS/XLA, for shared nodes with a thread limit.
"""
from ._threads import limit_threads_from_env

limit_threads_from_env()

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

from . import (  # noqa: E402
    behroozi19,
    constants,
    cooling,
    cosmology,
    fit,
    histories,
    physics,
    presets,
)
from .model import (  # noqa: E402
    SolverError,
    halo_mass_at,
    run_halo_grid,
    run_single_halo,
    solve,
)
from .parameters import default_params  # noqa: E402

__version__ = "0.3.0"
__all__ = ["SolverError", "behroozi19", "constants", "cooling", "cosmology",
           "default_params", "fit", "halo_mass_at", "histories", "physics", "presets",
           "run_halo_grid",
           "run_single_halo", "solve"]
