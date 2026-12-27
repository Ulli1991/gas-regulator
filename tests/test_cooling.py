"""Cooling-table interpolation, table lookup and the power-law stand-in."""
import shutil

import h5py
import numpy as np
import pytest
from conftest import rel, theta_of
from scipy.interpolate import RegularGridInterpolator

from gas_regulator import cooling
from gas_regulator.constants import Z_SUN

RNG = np.random.default_rng(2)


@pytest.fixture(scope="module")
def raw():
    with h5py.File(cooling.BUNDLED_TABLE, "r") as f:
        raw = dict(T=f["/Total_Metals/Temperature_bins"][:],
                   nH=f["/Total_Metals/Hydrogen_density_bins"][:],
                   metals=f["/Total_Metals/Net_cooling"][:],
                   hhe=f["/Metal_free/Net_Cooling"][-3],
                   Y=f["/Metal_free/Helium_mass_fraction_bins"][:])
    return {k: v.astype(np.float64) for k, v in raw.items()}


def test_bundled_table_is_the_z0_wiersma_table(raw):
    table = cooling.get_table(cooling.BUNDLED_TABLE)
    assert not table.redshift_dependent and table.redshifts.tolist() == [0.0]
    assert raw["T"].shape == (352,) and raw["nH"].shape == (81,)
    assert rel(raw["Y"][-3], 0.278) < 0.02     # the helium fraction of the H+He part


def test_interpolation_reproduces_the_table_nodes(raw):
    table = cooling.get_table(cooling.BUNDLED_TABLE)
    for _ in range(40):
        i, j = RNG.integers(0, 352), RNG.integers(0, 81)
        T, nH = float(raw["T"][i]), float(raw["nH"][j])
        hhe, met = (float(x) for x in table.components(T, nH, 0.0))
        assert hhe == pytest.approx(raw["hhe"][i, j], rel=1e-9, abs=1e-40)
        assert met == pytest.approx(raw["metals"][i, j], rel=1e-9, abs=1e-40)


def test_interpolation_is_bilinear_in_log_T_and_log_nH(raw):
    table = cooling.get_table(cooling.BUNDLED_TABLE)
    axes = (np.log10(raw["T"]), np.log10(raw["nH"]))
    ref_h = RegularGridInterpolator(axes, raw["hhe"])
    ref_m = RegularGridInterpolator(axes, raw["metals"])
    for _ in range(60):
        lT, lnH = RNG.uniform(2.1, 8.9), RNG.uniform(-7.9, -0.1)
        Z = 10 ** RNG.uniform(-4, -1.5)
        got = float(table.cooling(10 ** lT, 10 ** lnH, Z, 0.0))
        want = float(ref_h((lT, lnH)) + Z / Z_SUN * ref_m((lT, lnH)))
        assert got == pytest.approx(want, rel=1e-9, abs=1e-36)


def test_metals_scale_linearly_and_inputs_clamp_to_the_table(raw):
    table = cooling.get_table(cooling.BUNDLED_TABLE)
    T, nH = 3e5, 1e-4
    l0, l1, l2 = (float(table.cooling(T, nH, Z, 0.0)) for Z in (0.0, Z_SUN, 2 * Z_SUN))
    assert l1 > l0 > 0 and rel(l2 - l0, 2 * (l1 - l0)) < 1e-12
    assert float(table.cooling(1e12, nH, Z_SUN, 0.0)) == \
        pytest.approx(float(table.cooling(float(raw["T"][-1]), nH, Z_SUN, 0.0)))
    assert float(table.cooling(T, 1e-20, Z_SUN, 0.0)) == \
        pytest.approx(float(table.cooling(T, float(raw["nH"][0]), Z_SUN, 0.0)))
    # a single table has no redshift dependence
    assert float(table.cooling(T, nH, Z_SUN, 5.0)) == l1


@pytest.fixture
def table_dir(tmp_path):
    """Two tables: the bundled one at z = 0 and a copy, cooling doubled, at z = 3;
    plus a variant file that must be ignored."""
    shutil.copy(cooling.BUNDLED_TABLE, tmp_path / "z_0.000.hdf5")
    shutil.copy(cooling.BUNDLED_TABLE, tmp_path / "z_3.000.hdf5")
    shutil.copy(cooling.BUNDLED_TABLE, tmp_path / "z_collis.hdf5")
    with h5py.File(tmp_path / "z_3.000.hdf5", "r+") as f:
        f["/Header/Redshift"][0] = 3.0
        f["/Total_Metals/Net_cooling"][:] *= 2.0
        f["/Metal_free/Net_Cooling"][:] *= 2.0
    return tmp_path


def test_redshift_interpolation_between_tables(table_dir):
    table = cooling.WiersmaTable(str(table_dir))
    assert table.redshift_dependent and table.redshifts.tolist() == [0.0, 3.0]
    T, nH, Z = 4e5, 3e-5, 0.3 * Z_SUN
    l0 = float(table.cooling(T, nH, Z, 0.0))
    assert l0 == pytest.approx(float(cooling.get_table(cooling.BUNDLED_TABLE)
                                     .cooling(T, nH, Z, 0.0)), rel=1e-12)
    assert float(table.cooling(T, nH, Z, 3.0)) == pytest.approx(2 * l0, rel=1e-12)
    assert float(table.cooling(T, nH, Z, 9.0)) == pytest.approx(2 * l0, rel=1e-12)
    # linear in log10(z + 1e-3) in between
    w = (np.log10(1.0 + 1e-3) - np.log10(1e-3)) / (np.log10(3.0 + 1e-3) - np.log10(1e-3))
    assert float(table.cooling(T, nH, Z, 1.0)) == pytest.approx((1 + w) * l0, rel=1e-10)


def test_table_lookup_order(table_dir, tmp_path_factory, monkeypatch):
    monkeypatch.delenv("GAS_REGULATOR_COOLING_TABLES", raising=False)
    monkeypatch.setattr(cooling, "_REPO_TABLE_DIR", str(tmp_path_factory.mktemp("none")))
    assert cooling.resolve_table_path() == cooling.BUNDLED_TABLE
    monkeypatch.setattr(cooling, "_REPO_TABLE_DIR", str(table_dir))
    assert cooling.resolve_table_path() == str(table_dir)
    monkeypatch.setenv("GAS_REGULATOR_COOLING_TABLES", cooling.BUNDLED_TABLE)
    assert cooling.resolve_table_path() == cooling.BUNDLED_TABLE
    assert cooling.resolve_table_path(str(table_dir)) == str(table_dir)
    empty = tmp_path_factory.mktemp("empty")
    with pytest.raises(FileNotFoundError):
        cooling.resolve_table_path(str(empty))
    monkeypatch.setenv("GAS_REGULATOR_COOLING_TABLES", str(empty))
    with pytest.raises(FileNotFoundError):
        cooling.resolve_table_path()


def test_simple_cooling_is_a_continuous_broken_power_law():
    theta = theta_of()
    Tt = theta["T_transition"]
    lam = lambda T: float(cooling.simple_cooling(T, theta))  # noqa: E731
    assert lam(1e6) == pytest.approx(1e-22)
    assert lam(Tt * (1 - 1e-9)) == pytest.approx(lam(Tt * (1 + 1e-9)), rel=1e-6)
    assert lam(4e6) / lam(1e6) == pytest.approx(4 ** 0.5)
    cut = lambda T: T ** 4 / (T ** 4 + 1e16)  # noqa: E731
    assert lam(1e4) / lam(1e5) == pytest.approx(10 ** 0.7 * cut(1e4) / cut(1e5))
    assert cut(1e4) == 0.5 and lam(1e3) < 1e-2 * lam(1e4)     # no cooling runaway


def test_tables_on_different_grids_are_refused(table_dir):
    with h5py.File(table_dir / "z_3.000.hdf5", "r+") as f:
        f["/Total_Metals/Temperature_bins"][0] *= 1.5
    with pytest.raises(ValueError, match="different temperature or density grid"):
        cooling.WiersmaTable(str(table_dir))


def test_a_table_is_read_once_however_it_is_named(monkeypatch):
    monkeypatch.setenv("GAS_REGULATOR_COOLING_TABLES", cooling.BUNDLED_TABLE)
    assert cooling.get_table(None) is cooling.get_table(cooling.BUNDLED_TABLE)


def test_single_table_runs_say_so(monkeypatch):
    """A run from z > 0 on the redshift-independent bundled table warns; one on a
    redshift-dependent set, or with the analytic cooling, does not."""
    import warnings

    from gas_regulator import solve
    with pytest.warns(UserWarning, match="single z = 0 table"):
        solve(1e11, 3.0, n_save=2, max_steps=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solve(1e11, 3.0, params={"cooling": "simple"}, n_save=2, max_steps=3)
