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
| `turbcr` | `turb` plus a cosmic-ray energy reservoir (see Cosmic rays below). Not taken from either paper. |
| `fire2` + `enable_cosmic_rays` | The `fire2` closures with the same cosmic-ray reservoir (`fire2cr`). |
| `fire2` | Pandya et al. (2023) as published: thermal and turbulent CGM energy with the paper's closures and its fits to the FIRE-2 simulations for the depletion time, wind mass loading and specific energy, inflow metallicity, preventive feedback, thermal fractions and eddy scale. Ignores the `eta_*` loadings. |

Select with `params={"model": "baseline" | "hybrid" | "fire2"}`; `enable_turbulence=True`
and `enable_cosmic_rays=True` select `turb` and `turbcr`.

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

### How `fire2` compares with the paper

- **Equilibrium test (their Section 3.1).** For the paper's z = 0 Milky Way example
  (`M_vir = 1e12` M☉, `R_vir = 275` kpc, `c = 15`, `M_CGM = 5e10` M☉, `Z = 0.3` Z☉,
  `R_turb = 0.5 R_vir`, thermal fractions 0.5, `η_M = 0.5`, `v_B = 300` km/s) the
  thermal and turbulent energies are both stationary at `T_0 = 7.1e5` K and
  `v_turb = 120` km/s; the paper reads `≈ 8e5` K and `≈ 130` km/s off its Fig. 2.
  This holds with the cooling rate as printed, `n² Λ` with `n` the total particle
  density; with `n_H² Λ` the equilibrium moves to `6.3e5` K and 78 km/s.
- **Not reproducible from the text.** The paper runs on the assembly histories and
  concentrations of individual FIRE-2 halos. Here the halo grows by the accretion
  law of the other models and has a constant `c_NFW`, so the time-dependent results
  can only be compared qualitatively.
- **Two choices the paper leaves open.** There is no cooling flow while turbulent
  dissipation exceeds cooling (`t_cool,eff` would be negative). The UV-background
  suppression uses the characteristic mass of Okamoto et al. (2008): the paper cites
  the filtering mass of Kravtsov et al. (2004) but quotes values (1e8 M☉ at z = 4,
  8e9 M☉ at z = 0) that are Okamoto's and 5 to 60 times lower than that fit gives.
- **Start redshift.** For 1e11 and 1e12 M☉ halos the final stellar mass changes by
  3% and under 1% between starts at z = 6 and z = 10 (with the full cooling tables).

## Fountain

Neither paper has a galactic fountain: all wind mass joins a well-mixed CGM. Here a
share of the wind can instead be held in a fountain reservoir (`M_fount`, with its
metals in `M_Z_fount`) and return to the ISM after `tau_fountain` halo dynamical
times `r_vir / V_vir` (default 0.3, about 0.4 Gyr at z = 0). It is available in
every model and off by default, so the models above are unchanged.

- `f_fountain`: a constant share.
- `f_fountain_wind`: weight (0 to 1) of a share taken from a wind model,
  `1 / (1 + (x / 4.68)^2.46)` with `x = v_B / V_vir`, the wind's Bernoulli velocity
  `sqrt(eta_E e_SN / eta_M)` over the virial velocity. It is a logistic fit to a
  grid of 1280 two-phase winds from
  [CC85_turbulence](https://github.com/Ulli1991/CC85_turbulence) (SFR 0.01 to 100
  M☉/yr, `eta_M` 0.1 to 3, `eta_E` 0.03 to 1, `eta_turb` 0 to 0.5, `v_circ` 30 to
  200 km/s): the share of winds that do not reach 0.1 r_vir. Of the 1131 winds
  with a usable solution it classifies 82% correctly; the winds that fail stop at a
  median of 3 kpc. The grid and the script that made it are in `tools/wind_grid/`.
- `fountain_energy_share`: the share of that gas's wind energy lost with it
  (default 1: the energy reaching the CGM falls in proportion to the mass).

With the baseline loadings the wind-model share is 0.25 at 1e10 M☉, 0.77 at 1e11 M☉
and 0.97 at 1e12 M☉: dwarfs vent, Milky Way-mass halos recycle. Limits of the fit:
the winds were launched from 300 pc at solar metallicity into an isothermal
potential with no CGM to run into, and the cold-cloud closure was left at its
defaults.

## Cosmic rays

`enable_cosmic_rays=True` adds a cosmic-ray (CR) energy reservoir in the CGM to the
`turb` model. A share `eta_CR` (default 0.1) of the supernova energy goes into CRs,
separate from `eta_E`. A fraction `Σ_gas / (Σ_gas + Sigma_crit_CR)` of it is lost to
collisions inside the galaxy and never reaches the CGM; `Σ_gas` is the mean gas
surface density of the gas disc (see Galaxy below), and the flux `L_gamma` is the
γ-ray luminosity of those losses. In the CGM the CRs are taken to follow the steady
profile of diffusion from a central source and lose energy by

- diffusive escape; the diffusivity is `kappa_CR (r / kappa_CR_radius)^kappa_CR_slope`,
  by default a constant 3e29 cm²/s, for which the escape time is `r_vir² / (2 κ)`;
- streaming out of the halo at the Alfvén speed, set by `beta_plasma` (default 100,
  about 17 km/s at 1e6 K) and `f_CR_stream`;
- streaming heating of the gas, which goes into the thermal energy;
- hadronic and Coulomb collisions (negligible at CGM densities), part of which
  heats the gas;
- venting with the gas when the CGM is over-pressurised.

CR pressure lengthens the infall time of the cooling flow, and a CR erg counts half
of a thermal one towards unbinding the CGM (virial theorem for relativistic gas).

From z = 6 with the default loadings and the full cooling tables, the change in
stellar mass at z = 0 relative to the same model without CRs is

| | 1e10 M☉ | 1e11 M☉ | 1e12 M☉ |
|---|---|---|---|
| default | −2.0% | +0.8% | −7.2% |
| `kappa_CR_slope = 1` | −1.9% | +0.3% | −2.1% |
| no losses in the galaxy | −2.8% | −6.7% | −22.5% |

Only the 1e12 M☉ halo becomes CR-dominated (`P_cr / P_th` = 13 by default, 2.8 with
slope 1, 22 without losses in the galaxy; the last two rows were measured with a
fixed disc size of 3% of `r_vir`, before the disc model below). The losses in the galaxy matter most:
the model's ISM is gas-rich (6e10 M☉ at 1e12 M☉, several times the Milky Way's), so
more than half of the CR energy is lost there at z = 0 and over 80% at z > 2, and
`L_gamma / SFR` comes out near 5e39 erg/s per M☉/yr, about ten times the Milky Way's.
Treat the CR results at this mass as bounded by the last two rows.

On the `fire2` closures (`model="fire2", enable_cosmic_rays=True`) the same reservoir
lowers the z = 0 stellar mass by 4%, 16% and 26% at 1e10, 1e11 and 1e12 M☉. There the
1e12 M☉ halo ends with `P_cr / P_th` = 1.1, loses 8% of its CR energy in the galaxy
and has `L_gamma / SFR` = 7e38 erg/s per M☉/yr, close to the Milky Way's.

Not included: adiabatic work on the growing halo, and CRs from structure
formation. There is no published
one-zone result to validate the whole module against; each term is tested against
its definition. `docs/missing_physics.md` lists the references.

## Galaxy: disc size, wind escape, black hole

Three one-zone additions are available in every model. The last two are off by
default.

- **Gas disc.** The ISM carries an angular momentum `J_ISM`. The cooling flow brings
  the halo's specific angular momentum `√2 · lambda_spin · V_vir · r_vir` (Mo, Mao &
  White 1998); stars, winds and black-hole accretion remove gas at the disc's own.
  The disc scale length is `J_ISM / (2 M_ISM V_vir)` and the gas surface density is
  taken inside its half-mass radius. Only the cosmic-ray losses use it so far.
- **Wind escape** (`wind_escape`, 0 to 1). A wind whose termination shock would lie
  outside `r_vir` leaves the halo with its mass, metals and energy instead of
  heating the CGM. The shock radius follows from the wind's momentum flux and the
  CGM pressure, cosmic rays included.
- **Black hole** (`f_BH`). A share `f_BH` of the cooling flow is accreted once the
  halo approaches `M_halo_BH` (1e12 M☉). A power `eps_AGN · Ṁ c²` heats the CGM, the
  share `f_CR_AGN` of it as cosmic rays in the model that has them.

Change in z = 0 stellar mass in the `turbcr` model (from z = 6, default loadings,
full cooling tables), relative to the same model without the addition:

| | 1e10 M☉ | 1e11 M☉ | 1e12 M☉ |
|---|---|---|---|
| `wind_escape = 1` | +36% | +0.2% | −10% |
| `f_BH = 1e-4` | 0 | −0.5% | −1.4% |
| `f_BH = 1e-3` | 0 | −4.7% | −54% |

With `f_BH = 1e-3` the 1e12 M☉ halo ends with a 7e6 M☉ black hole, 1e10 M☉ of ISM and
a star formation rate of 0.8 M☉/yr, and its CGM is no longer cosmic-ray dominated
(`P_cr / P_th` falls from 13 to 0.06). Escaping winds raise the stellar mass of
dwarfs because their energy no longer heats the CGM, and lower it at 1e12 M☉ because
the mass they carry is lost to the halo.

Not included: an Eddington limit or seed for the black hole, any effect of the
escaped wind on later accretion, and a star formation law that uses the disc's
surface density.

## Accretion histories and initial conditions

By default a halo grows by a smooth accretion law. `solve`, `run_single_halo` and
`run_halo_grid` also take `history=`, a table of halo mass (and optionally
concentration) against redshift, for example a smoothed main-progenitor branch of a
merger tree. `gas_regulator.histories` tabulates the law itself and draws histories
with a smooth random factor on the accretion rate; that scatter model is a stand-in
without calibration.

```python
from gas_regulator import histories, run_halo_grid
h = histories.sample_histories(1e11, z_start=10.0, n_halo=24, sigma=0.5)
out = run_halo_grid(history=h, params={"model": "fire2", "f_CGM_init": 1.0})
```

The z = 0 stellar mass depends on where a run starts and on what the halo holds
then. Small seeds (`f_CGM_init = 0`) and a full baryon share (`f_CGM_init = 1`)
bracket the answer and converge as the start moves earlier (full cooling tables):

| `fire2`, M★ at z = 0 from seeds / full CGM | start z = 3 | z = 6 | z = 10 | z = 15 |
|---|---|---|---|---|
| 1e10 M☉ | 1.7e6 / 2.1e7 | 3.5e6 / 1.4e7 | 4.9e6 / 9.2e6 | 5.5e6 / 7.4e6 |
| 1e11 M☉ | 5.5e8 / 1.0e9 | 6.7e8 / 7.6e8 | 6.9e8 / 7.1e8 | 6.9e8 / 7.0e8 |
| 1e12 M☉ | 4.9e10 / 5.7e10 | 5.2e10 / 5.2e10 | 5.2e10 / 5.2e10 | 5.2e10 / 5.2e10 |

So start at z ≥ 10: the result is then fixed to 1% at 1e11 M☉ and above, and to about
30% at 1e10 M☉. The `baseline` model behaves the same way (21% at 1e10 M☉ from
z = 15).

## Fitting

`gas_regulator.fit` adjusts chosen parameters so that z = 0 observables of a set of
halos match observed relations, by bounded least squares in log10 of the parameters.

```python
import numpy as np
from gas_regulator import fit
M = 10 ** np.arange(10.0, 12.6, 0.5)
targets = [fit.smhm_target(M), fit.gamma_ray_target(M[2:])]
free = {"fire_vB_scale": (0.2, 5), "fire_eta_M_scale": (0.1, 10), "eta_CR": (0.01, 0.5)}
r = fit.fit(targets, free, {"model": "fire2", "enable_cosmic_rays": True, "f_CGM_init": 1.0})
r.best, r.log10_sigma, r.correlation, r.per_target, r.at_bound
```

Built-in targets are the stellar-to-halo-mass relation of Behroozi+19 and the
γ-ray luminosity against SFR of Ackermann+12 (L = 1.85e39 erg/s (SFR / 1.34 M☉/yr)^1.16).
Any other relation, such as gas fractions or metallicities, is a `fit.Target` with
observed values that you supply; none are built in. `fit.predict` returns the
observables themselves (M★, f_gas, Z_ISM, SFR, L_γ, P_cr/P_th, M_BH, disc radius).

Example fits (start z = 10, full CGM, full cooling tables, 0.2 dex on M★ and 0.3 dex
on L_γ; six halos from 1e10 to 3e12 M☉):

| fit | free parameters, best value | χ² before → after | worst point |
|---|---|---|---|
| `fire2`, M★ only | wind speed × 1.33, mass loading × 1.55 | 23.9 → 5.7 (6 points) | 3e12 M☉: M★ 2.6× too high |
| `fire2` + cosmic rays, M★ and L_γ | × 1.05, × 1.63, `eta_CR` = 0.5 (upper bound) | 22.2 → 2.9 (10 points) | 3e12 M☉: M★ 1.8× too high |
| the same with a black hole | × 0.81, × 1.98, `eta_CR` = 0.5 (upper bound), `f_BH` = 1.8e-4 | 21.3 → 2.0 (10 points) | L_γ at 3e12 M☉ 1.9× too low |

Things to know before relying on these:

- The two wind parameters are strongly anti-correlated (−0.85 to −0.95): stellar
  masses alone fix one combination of them. Gas fractions and metallicities are what
  would separate them.
- `eta_CR` runs into its upper bound of 0.5, well above the usual 0.1. With the
  in-galaxy losses as modelled, dwarfs are too γ-ray faint otherwise. Read this as a
  shortcoming of the loss model, not as a measurement.
- Uncertainties are a local Gaussian estimate from the Jacobian and ignore model
  error. For a parameter on a bound (`at_bound`) they mean nothing.
- The Jacobian is exact, by forward-mode differentiation through the solver
  (`solve(..., forward_mode=True)`), with a central-difference fallback if it ever
  returns non-finite values; `FitResult.jacobian` says which was used. The first
  two fits above use the exact Jacobian; the third was run before the fix below and
  used the fallback.

Gradients used to fail for halos of 1e12 M☉ and above without cosmic rays. Where the
cooling tables begin (z ≈ 9), one iteration of the implicit solve diverged to states
of 1e151 M☉, at which the rates overflowed. The solver rejected that step, so results
were unaffected, but the non-finite value broke the derivatives of the whole solve.
The solver now evaluates the rates on a bounded state (`STATE_BOUND`), and forward-
and reverse-mode gradients agree with finite differences to 0.1-3% for `fire2` with
and without cosmic rays from 1e10 to 3e12 M☉.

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
