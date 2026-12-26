"""Former home of the model; kept so that old imports keep working.

The code now lives in ``physics`` (right-hand side), ``model`` (integration),
``cooling``, ``cosmology`` and ``constants``.
"""
from .cosmology import age_of_z, z_of_t  # noqa: F401
from .model import halo_mass_at, run_single_halo, solve  # noqa: F401
