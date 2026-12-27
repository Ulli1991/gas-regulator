"""Radiative cooling functions Lambda / n_H^2 [erg cm^3 / s], differentiable.

``WiersmaTable`` interpolates the Wiersma, Schaye & Smith (2009) tables,
combined as Lambda = Lambda_HHe + (Z / Z_sun) Lambda_metals. It accepts a single
table file (no redshift dependence) or a directory of ``z_*.hdf5`` files
(interpolated in redshift).

Table lookup order: the ``cooling_table`` parameter, the environment variable
``GAS_REGULATOR_COOLING_TABLES``, the directory ``data/cooling_tables/CoolingTables``
in the repository root if it holds tables, and last the bundled z = 0 table.
"""
import glob
import os
from functools import cache

import jax.numpy as jnp
import numpy as np

from .constants import Z_SUN

_HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLED_TABLE = os.path.join(_HERE, "data", "z_0.000.hdf5")
_REPO_TABLE_DIR = os.path.join(os.path.dirname(_HERE), "data", "cooling_tables",
                               "CoolingTables")
_VARIANTS = ("nocompton", "collis", "photodis")


def _table_files(path):
    """Sorted table files at ``path`` (a file or a directory of z_*.hdf5)."""
    if os.path.isfile(path):
        return [path]
    files = sorted(glob.glob(os.path.join(path, "z_*.hdf5")))
    return [f for f in files if not any(v in os.path.basename(f) for v in _VARIANTS)]


def resolve_table_path(path=None):
    """The table file or directory to use (absolute path)."""
    if path is not None:
        if not _table_files(path):
            raise FileNotFoundError(f"no Wiersma+09 cooling tables at {path!r}")
        return os.path.abspath(path)
    env = os.environ.get("GAS_REGULATOR_COOLING_TABLES")
    if env:
        if not _table_files(env):
            raise FileNotFoundError(
                f"no Wiersma+09 cooling tables at GAS_REGULATOR_COOLING_TABLES={env!r}")
        return os.path.abspath(env)
    for cand in (_REPO_TABLE_DIR, BUNDLED_TABLE):
        if _table_files(cand):
            return cand
    raise FileNotFoundError(
        "no Wiersma+09 cooling tables found: the bundled gas_regulator/data/z_0.000.hdf5 "
        "is missing; set GAS_REGULATOR_COOLING_TABLES or the 'cooling_table' parameter.")


def _interp_idx(grid, x):
    """(i0, frac) for linear interpolation of x on an ascending grid, clamped."""
    n = grid.shape[0]
    i1 = jnp.clip(jnp.searchsorted(grid, x), 1, n - 1)
    i0 = i1 - 1
    frac = jnp.clip((x - grid[i0]) / (grid[i1] - grid[i0]), 0.0, 1.0)
    return i0, frac


class WiersmaTable:
    """Multilinear interpolation in (log10(z + 1e-3), log10 T, log10 n_H)."""

    def __init__(self, path=None):
        import h5py

        self.path = resolve_table_path(path)
        files = _table_files(self.path)
        zs, metals, hhe, bins = [], [], [], None
        for fn in files:
            with h5py.File(fn, "r") as f:
                zs.append(float(f["/Header/Redshift"][0]))
                metals.append(f["/Total_Metals/Net_cooling"][:].astype(np.float64))
                # helium mass fraction index -3 of 7, as in Fielding & Bryan (2022)
                hhe.append(f["/Metal_free/Net_Cooling"][-3].astype(np.float64))
                # float64 before taking logs: the files store float32
                T_bins = f["/Total_Metals/Temperature_bins"][:].astype(np.float64)
                nH_bins = f["/Total_Metals/Hydrogen_density_bins"][:].astype(np.float64)
            if bins is not None and not (np.array_equal(bins[0], T_bins)
                                         and np.array_equal(bins[1], nH_bins)):
                raise ValueError(f"cooling table {fn} has a different temperature or "
                                 "density grid than the others")
            bins = (T_bins, nH_bins)
        order = np.argsort(zs)
        self.redshifts = np.asarray(zs)[order]
        if np.any(np.diff(self.redshifts) <= 0):
            raise ValueError(f"duplicate redshifts in cooling tables at {self.path}")
        self.lz = jnp.asarray(np.log10(self.redshifts + 1e-3))
        self.lT = jnp.asarray(np.log10(T_bins))
        self.lnH = jnp.asarray(np.log10(nH_bins))
        self.Lm = jnp.asarray(np.asarray(metals)[order])
        self.Lhhe = jnp.asarray(np.asarray(hhe)[order])
        self.T_min, self.nH_min = float(T_bins.min()), float(nH_bins.min())
        self.redshift_dependent = len(files) > 1

    def _bilinear(self, table2d, iT, fT, iH, fH):
        return ((1 - fT) * (1 - fH) * table2d[iT, iH] + (1 - fT) * fH * table2d[iT, iH + 1]
                + fT * (1 - fH) * table2d[iT + 1, iH] + fT * fH * table2d[iT + 1, iH + 1])

    def _interp(self, table, lz, lT, lnH):
        iT, fT = _interp_idx(self.lT, lT)
        iH, fH = _interp_idx(self.lnH, lnH)
        if not self.redshift_dependent:
            return self._bilinear(table[0], iT, fT, iH, fH)
        iz, fz = _interp_idx(self.lz, lz)
        return ((1 - fz) * self._bilinear(table[iz], iT, fT, iH, fH)
                + fz * self._bilinear(table[iz + 1], iT, fT, iH, fH))

    def components(self, T, nH, z):
        """(Lambda_HHe, Lambda_metals at solar) / n_H^2; inputs clamped to the table."""
        lT = jnp.clip(jnp.log10(jnp.maximum(T, self.T_min)), self.lT[0], self.lT[-1])
        lnH = jnp.clip(jnp.log10(jnp.maximum(nH, self.nH_min)), self.lnH[0], self.lnH[-1])
        lz = jnp.log10(jnp.maximum(z, 0.0) + 1e-3)
        return self._interp(self.Lhhe, lz, lT, lnH), self._interp(self.Lm, lz, lT, lnH)

    def cooling(self, T, nH, Z, z):
        """Lambda / n_H^2 at temperature T [K], n_H [cm^-3], metal mass fraction Z
        and redshift z. Negative values are net heating by the UV background."""
        hhe, metals = self.components(T, nH, z)
        return hhe + (Z / Z_SUN) * metals


@cache
def _read_table(resolved_path):
    return WiersmaTable(resolved_path)


def get_table(path=None):
    """The table at ``path`` (resolved as in the module docstring). Each file or
    directory is read once."""
    return _read_table(resolve_table_path(path))


def simple_cooling(T, theta):
    """Broken power law in T, continuous at T_transition, independent of n_H, Z and z.

    A crude stand-in for testing and for runs without tables:
    Lambda = Lambda_norm (T / T_norm)^alpha_cool_high above T_transition and
    follows slope alpha_cool_low below it, cut off below ~1e4 K (as atomic cooling
    is) so that a cooling CGM settles there instead of running away to T = 0.
    """
    L_tr = theta["Lambda_norm"] * (theta["T_transition"] / theta["T_norm"]) \
        ** theta["alpha_cool_high"]
    x = T / theta["T_transition"]
    slope = jnp.where(x > 1.0, theta["alpha_cool_high"], theta["alpha_cool_low"])
    cutoff = T ** 4 / (T ** 4 + 1e4 ** 4)
    return L_tr * x ** slope * cutoff
