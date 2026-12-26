# gas-regulator

A differentiable gas-regulator model of galaxies and their circumgalactic medium
(CGM), written in JAX and integrated with diffrax. It starts from the equations of
Carr et al. (2023) and adds extensions on top of them.

The model is a system of ODEs for the exchange of mass, energy and metals between
the dark-matter halo, the CGM, the interstellar medium (ISM) and stars.

## Models

| name | what it is |
|---|---|
| `baseline` | The Carr+23 equations as published: thermal CGM, metals by their Eq. 20 (`y_SN = 0.02`, no ISM metal reservoir). Default. |
| `hybrid` | Baseline masses and energy, plus an ISM metal reservoir: a share `eta_Z` of the yield goes to the CGM, the rest to the ISM, and winds carry ISM metals. Default `y_SN = 0.033`. |
| `turb` | `hybrid` with the CGM energy split into thermal and turbulent parts. Inspired by Pandya et al. (2023) but not that model: the closures (outflow time, preventive feedback, cooling integral, wind energy, metals) remain those of the baseline. |
| `turbcr` | `turb` plus a cosmic-ray energy reservoir. Not taken from either paper. |

Select with `params={"model": "baseline" | "hybrid"}`; `enable_turbulence=True` and
`enable_cosmic_rays=True` select `turb` and `turbcr`.

### How the baseline compares with the paper

- Carr+23 Fig. 2 (1e12 Msun halo from z = 6, `eta_M = eta_E = 0.1`, `eta_Z = 0.2`):
  with the full redshift-dependent cooling tables the baseline gives
  M_star = 2.1e10, M_ISM = 1.6e10, M_CGM = 1.5e10 Msun and Z_CGM = 0.071 Z_sun
  (0.083 with the bundled z = 0 table alone); the paper shows all three masses
  near 1e10 Msun and Z_CGM near 0.07 Z_sun.
- The energy loading recovered from the Behroozi+19 relation (`fig6`) depends on
  the start redshift, which the paper does not state for this fit. With the full
  tables, at 1e10 / 1e11 / 1e12 Msun: 0.95 / 0.38 / 0.073 from z = 3 and
  3.6 / 0.95 / 0.15 from z = 6, against 1.0 / 0.23 / 0.051 from the paper's Eq. 22.
  A start at z = 3 with seed reservoirs ignores the gas the halo accreted earlier.
- Choices the paper does not state and this code makes: flat LCDM with H0 = 70,
  Omega_m = 0.3; virial overdensity 200 x critical; `f_b = 0.16`; cooling per
  n_H^2 with Lambda evaluated at 0.3 r_vir; small seed reservoirs at the start.
- Only the z = 0 Wiersma+09 cooling table is bundled. For redshift-dependent
  cooling put the full set of `z_*.hdf5` files in `data/cooling_tables/CoolingTables/`
  (picked up automatically when running from the repository) or point
  `GAS_REGULATOR_COOLING_TABLES` at them.

## Install

```bash
pip install -e .            # numpy, jax, diffrax, h5py
pip install -e ".[figures,test]"
```

## Use

```python
import jax
from gas_regulator import run_single_halo, run_halo_grid, solve

r = run_single_halo(1e12, z_start=6.0, params={"eta_E_A": 0.1})   # NumPy arrays
grid = run_halo_grid([1e10, 1e11, 1e12], 6.0)                     # one vmapped solve

# gradients with respect to any numeric parameter
f = lambda eta: solve(1e12, 6.0, params={"eta_E_A": eta}, n_save=2)["M_star"][-1]
dM_deta = jax.grad(f)(0.1)
```

All parameters and their defaults are in `gas_regulator/parameters.py`; unknown
keys raise an error. Set `JAX_REGULATOR_MAX_CORES` to cap the CPU threads.

## Figures

```bash
python make_figures.py fig2|fig3|fig5|fig6|all [--model baseline] [--out DIR]
```

The defaults follow the setups of Carr+23 Figs. 2, 3, 5 and 6; `--help` lists the
options.

## Tests

```bash
pytest -m "not slow"    # seconds
pytest                  # full suite, several minutes
```

`tools/mutate_gate.py` breaks the model's right-hand side one line at a time and
checks that the equation tests fail; CI requires at least 80% of the breaks to be
caught (currently all 101 are):

```bash
python tools/mutate_gate.py --file gas_regulator/physics.py --lines 38-268 \
    --max-mutants 200 --cmd "pytest -q -x tests/test_equations.py"
```

## References

- Carr et al. 2023 (the baseline model)
- Pandya et al. 2023, ApJ 956, 118 (turbulent CGM)
- Wiersma, Schaye & Smith 2009, MNRAS 393, 99 (cooling tables)
- Behroozi et al. 2019 (stellar-to-halo mass relation)
