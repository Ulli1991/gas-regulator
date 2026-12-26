# Bundled cooling table

`z_0.000.hdf5` is the z = 0 table of Wiersma, Schaye & Smith (2009, MNRAS 393, 99),
copied unchanged from the `CC85_turbulence` repository. It is third-party data;
cite that paper when using it.

With only this file the cooling function has no redshift dependence. To use the
full redshift set, point `GAS_REGULATOR_COOLING_TABLES` (or the `cooling_table`
parameter) at a directory of `z_*.hdf5` files.
