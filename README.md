# gas-regulator

A differentiable gas-regulator model of galaxies and their circumgalactic medium
(CGM), written in JAX and integrated with diffrax. It starts from the equations of
Carr et al. (2023) and adds extensions on top of them.

The model is a system of ODEs for the exchange of mass, energy and metals between
the dark-matter halo, the CGM, the interstellar medium (ISM) and stars.

**Status (December 2026):** the code is complete and tested, but the project is
paused without a settled science case. `research_notes/state_of_the_repo.md` says
what was tried, what was found and what is open.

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
| `kappa_CR_slope = 1` | −2.2% | +0.2% | −2.1% |
| no losses in the galaxy | −2.8% | −6.7% | −22.5% |

Only the 1e12 M☉ halo becomes CR-dominated (`P_cr / P_th` = 13 by default, 3.1 with
slope 1, 22 without losses in the galaxy). The losses in the galaxy matter most:
the model's ISM is gas-rich (6e10 M☉ at 1e12 M☉, several times the Milky Way's), so
more than half of the CR energy is lost there at z = 0 and over 80% at z > 2, and
`L_gamma / SFR` comes out near 4e39 erg/s per M☉/yr, about ten times the Milky Way's.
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
  CGM pressure (thermal, turbulent and cosmic-ray). The cosmic rays injected by
  supernovae are not reduced by the escaping or the fountain share.
- **Black hole** (`f_BH`). A share `f_BH` of the cooling flow is accreted once the
  halo approaches `M_halo_BH` (1e12 M☉). A power `eps_AGN · Ṁ c²` heats the CGM, the
  share `f_CR_AGN` of it as cosmic rays in the model that has them.

Change in z = 0 stellar mass in the `turbcr` model (from z = 6, default loadings,
full cooling tables), relative to the same model without the addition:

| | 1e10 M☉ | 1e11 M☉ | 1e12 M☉ |
|---|---|---|---|
| `wind_escape = 1` | +22% | −1.3% | −9% |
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

`gas_regulator.fit` adjusts chosen parameters so that observables of a set of halos
match observed relations, by bounded least squares in log10 of the parameters with
exact Jacobians (forward mode through the solver).

```python
import numpy as np
from gas_regulator import fit
M = np.array([3e10, 1e11, 3e11, 1e12, 2e12])
mid = M[1:4]
targets = [fit.smhm_target(M), *[fit.smhm_target(M[1:], z=z) for z in (0.5, 1, 2)],
           fit.main_sequence_target(mid), fit.gas_fraction_target(M[:4]),
           fit.mzr_target(mid), fit.local_group_gamma_target(mid)]
free = {"fire_vB_scale": (0.2, 5), "fire_eta_M_scale": (0.1, 10),
        "fire_tdep_scale": (0.1, 10), "y_SN": (0.004, 0.1), "Sigma_crit_CR": (0.004, 0.5)}
r = fit.fit(targets, free, {"model": "fire2", "enable_cosmic_rays": True, "f_CGM_init": 1.0},
            priors={"y_SN": 0.3, "Sigma_crit_CR": 0.48})
r.best, r.log10_sigma, r.correlation, r.offsets, r.per_target, r.reduced_chi2
```

Most relations are functions of stellar mass, so they are compared as ratios at the
model's own stellar mass (`fit.predict` returns them). Each target has an independent
error per point and a common-mode error; the latter is fitted as one offset per
target with a Gaussian prior, so a shared calibration error does not average down.

| target | data | errors (per point / common) | fit together with |
|---|---|---|---|
| `smhm_target(M, z)` | Behroozi+19 at the halo's Bryan & Norman virial mass | z = 0: 0.2 (0.45 below 3e10, 0.3 above 1e12) / none; z > 0: 0.1 / 0.3 | |
| `main_sequence_target` | Saintonge & Catinella 2022 | 0.1 / 0.25 | |
| `gas_fraction_target` | Scholte+24 HI stacks × 1.36 × (1 + H2/HI from xGASS) | 0.1 / 0.25 | `fire_tdep_scale` free |
| `mzr_target` | Curti+20 | 0.15 / none | `y_SN` free, prior 0.3 dex |
| `local_group_gamma_target` | L_γ/SFR = 10^38.5, a synthesis from SMC, LMC, M33 and the Milky Way | 0.1 / 0.3 | `Sigma_crit_CR` free, `eta_CR` fixed |
| `gamma_ray_target` | Ackermann+12 L_γ–SFR | 0.3 / none | upper envelope only: set by starbursts |

The coefficients were read from the papers' arXiv sources and re-checked
independently. The error budgets, the choice of targets and their order follow
`docs/fit_data/3_critique.md`; they are judgements, not published numbers. The
split into 0.1 dex per point plus the common-mode term is a choice made here.

### What the fits show

`fire2` with cosmic rays, start z = 10, full CGM, full cooling tables, halos of
3e10 to 2e12 M☉. Wind speed and mass loading are scale factors on the FIRE-2 fits.

| fit | wind speed × | mass loading × | their correlation | reduced χ² |
|---|---|---|---|---|
| 1. M★(z = 0) only | 1.34 ± 0.15 dex | 0.85 ± 0.32 dex | −0.93 | 0.19 |
| 2. + M★ at z = 0.5, 1, 2 | 0.57 ± 0.07 | 8.9 ± 0.39 | −0.94 | 1.25 |
| 3. + main sequence | 0.73 ± 0.12 | 4.2 ± 0.27 | −0.91 | 2.9 (not converged in 40 evaluations) |
| 4. all targets; depletion time, yield and CR loss also free | 0.73 ± 0.03 | 3.9 ± 0.10 | −0.14 | 2.1 |
| 5. fit 4 plus slopes in V_vir on depletion time and mass loading | 0.67 ± 0.04 | 3.2 ± 0.17 | −0.38 | 2.1 |
| 6. fit 5 plus powers of (1 + z) on mass loading and wind speed | 0.77 ± 0.12 | 0.48 ± 0.40 | | 1.5 |
| 7. fit 6 plus a black hole and its mass at 1e12 M☉ | 0.53 ± 0.07 | 2.7 ± 0.19 | | 0.84 |

In fit 4 the other parameters are `fire_tdep_scale` = 0.31 (± 0.17 dex), `y_SN` =
0.0175 (± 0.08 dex) and `Sigma_crit_CR` = 0.027 g/cm² (± 0.29 dex).

- **The wind degeneracy is broken only by the full set**: the correlation between
  wind speed and mass loading stays at −0.91 to −0.94 through fits 1-3 and falls
  to −0.14 in fit 4. Stellar masses at z = 0
  alone prefer fast winds with the FIRE-2 loading; the history of stellar mass
  prefers winds 0.7× as fast carrying 4× the mass.
- **Cosmic rays need no tuning against normal galaxies.** With `eta_CR` = 0.1 the
  loss surface density comes out 0.22 dex below its default, inside its error. The
  earlier result that `eta_CR` runs to 0.5 came from fitting the starburst-dominated
  Ackermann+12 relation.
- **A reduced χ² of 2 says the model is wrong in shape**, in ways scale factors
  cannot fix, so the quoted errors are lower bounds:
  - specific SFR rises too fast with mass: 3.3σ below the main sequence at 1e11 M☉
    and 2.8σ above at 1e12 M☉;
  - progenitors of low-mass halos have too many stars at z = 1-2 and those of
    massive halos too few (+1.7σ to −1.5σ), with an overall +0.3 dex at z = 2;
  - the mass-metallicity relation is too steep (−1.8σ at 1e11 M☉, +1.1σ at 1e12);
  - gas fractions are 0.3-0.5 dex below the data at every mass, which the fit
    absorbs as a −0.42 dex offset, 1.7 times that target's common-mode error.
- **Slopes in V_vir do not repair the shape** (fit 5). `fire_tdep_slope` = 0.36 ±
  0.37 is consistent with zero and `fire_eta_M_slope` = −0.60 ± 0.31 steepens the
  loading mildly; χ² falls only from 52.9 to 47.8 for two more parameters, and the
  main-sequence, metallicity and gas-fraction residuals stay where they were (the
  gas-fraction offset grows to −0.50 dex). The specific SFR of a regulator follows
  its inflow and winds, not its depletion time, so the misfit is one of timing:
  dwarfs form their stars too early and massive halos are not quenched.
- **Redshift dependence alone helps but is not the answer** (fit 6): χ² falls to
  30.8 with the mass loading rising as (1 + z)^3.4±1.1, but the main sequence is
  still 2.2σ low at 1e11 M☉ and 2.4σ high at 1e12 M☉.
- **With a black hole everything fits** (fit 7): χ² = 16.9 over 31 points and 11
  parameters, no residual beyond 1.5σ. The extra redshift powers then go to zero
  (0.9 ± 0.9 on the mass loading, 0.0 ± 0.2 on the wind speed): the black hole, not
  redshift evolution, was what the data asked for. What remains significant is a
  flatter depletion time, t_dep ∝ V_vir^(−3 + 1.6±0.4) relative to FIRE-2, and a
  steeper mass loading (slope −1.4 ± 0.7). The fitted values:

  | parameter | value | 1σ |
  |---|---|---|
  | `fire_vB_scale` | 0.53 | 0.07 dex |
  | `fire_eta_M_scale` | 2.7 | 0.19 dex |
  | `fire_tdep_scale` | 0.71 | 0.22 dex |
  | `fire_tdep_slope` | 1.59 | 0.37 |
  | `fire_eta_M_slope` | −1.41 | 0.71 |
  | `fire_eta_M_zslope` | 0.92 | 0.92 |
  | `fire_vB_zslope` | 0.00 | 0.24 |
  | `y_SN` | 0.022 | 0.12 dex |
  | `Sigma_crit_CR` | 0.031 | 0.30 dex |
  | `f_BH` | 1.8e-4 | 0.72 dex |
  | `eps_AGN` | 0.0099 | 0.72 dex |

  It gives black holes of 10^6.0, 10^7.1 and 10^7.5 M☉ at 3e11, 1e12 and 2e12 M☉
  (target: 10^6.7±0.7 at 1e12 M☉, the late-type relation of Greene+20 at M★ = 3e10
  M☉), P_cr/P_th of 0.1 in the CGM at 1e12 M☉ and above and 1-2 at 1e11-3e11 M☉, and
  a yield and CR loss surface density within their priors of the defaults.
- Caveats on fit 7: `f_BH` and `eps_AGN` are each uncertain by 0.7 dex (their product
  sets the heating; one black-hole mass barely separates them); gas fractions still
  sit 0.2-0.3 dex below the data (offset −0.27 dex, at its prior width); the main
  sequence is fitted at 1e11-1e12 M☉ only and the 2e12 M☉ halo is 0.5 dex above it;
  the 3e10 M☉ halo is 1.2σ low in M★ and 0.7 dex low in metallicity (not a target
  there). Errors are local Gaussian estimates.
- The CGM stays light: 1e10 M☉ at 1e12 M☉, against roughly 1e11 observed. It is not
  a target.

### How robust fit 7 is

Fit 7 is stored as `presets.FIRE2CR_FIT`, with its targets in
`presets.fit_targets()`; `fit.evaluate` scores any parameter set against them.

**It is the best minimum found, not the only one.** Four fits from random starting
points (0.35 dex scatter on the scales, slopes drawn between −1.5 and 1.5) all
converged, on exact Jacobians, to a different solution:

| | χ² | mass loading | wind speed | depletion time | yield | `f_BH` | `eps_AGN` |
|---|---|---|---|---|---|---|---|
| fit 7 (from the defaults) | 16.9 | × 2.7 | × 0.52 | × 0.71 | 0.022 | 1.8e-4 | 0.0099 |
| two random starts | 20.5 | × 0.1 (bound) | × 0.46 | × 0.47 | 0.010 | 7.7e-4 | 0.0030 |
| two random starts | 23.3 | × 0.1 (bound) | × 0.65 | × 0.40 | 0.010 | 6e-4 | 0.0031 |

The alternative has almost no mass loading, half the metal yield and a black hole
four times more massive, for Δχ² of 4 to 6. The data therefore do not decide between
"metals are ejected" and "fewer metals are made", nor between feedback from winds and
from the black hole; the parameter values of fit 7 are one consistent set, not a
measurement. A fifth start did not finish (its solves failed and it fell back to
finite differences).

**Leave one relation out, refit, predict it** (χ² of the held-out relation with its
own best offset; in brackets, its χ² in fit 7; three of the five refits stopped at
the limit of 80 evaluations instead of converging):

| held out | χ² | residuals [dex] | predicted? |
|---|---|---|---|
| mass-metallicity | 4.3 (3.0) | −0.30, −0.05, +0.08 | yes |
| main sequence | 4.5 (2.3) | +0.04, +0.22, +0.32 | yes, within the 0.25 dex common-mode error |
| gas fractions | 10.8 (2.7) | −0.15, −0.42, −0.52, −0.47 | no: too gas-poor by 0.4 dex |
| stellar masses at z = 0.5, 1, 2 | 52 (4.2) | up to +0.7 at z = 2 | no: stars form too early |
| γ-rays | 3.0 (2.2) | −0.09, +0.15, +0.02 | yes |

The z = 0 relations alone do not fix the star-formation history, which is what
sapphire reports as well; the stellar masses at z > 0 are the constraint that does.

**Assumptions held fixed** (fit 7 parameters, no refit; χ² over the same 31 points):

| change | χ² |
|---|---|
| none | 16.7 |
| start at z = 8 / z = 15 | 16.3 / 17.7 |
| start from seeds instead of a full CGM | 19.6 |
| `c_NFW` = 7 / 13 (default 10) | 19.9 / 38.3 |
| `eta_CR` = 0.05 / 0.2 (default 0.1) | 16.5 / 38.3 |
| `kappa_CR` × 10 / ÷ 10 | 24.7 / 27.4 |
| seven halos between the fitted ones (40 points) | 17.4 |

The fit does not depend on the start redshift or on which five halos were used, and
only weakly on the initial CGM. It does depend on the halo concentration and on the
cosmic-ray injection and diffusivity, none of which was fitted; the gas fraction and
the main sequence are what respond. Whether the data prefer a model with cosmic rays
needs a refit without them, which has not been run.

Earlier black-hole fits (before the anchor correction, to M★(z = 0) only, over 1e10
to 3e12 M☉): `f_BH` = 1.8e-4 (± 0.44 dex) with cosmic rays and 2.6e-4 (± 0.28 dex)
without, giving 5e6 and 7e6 M☉ black holes at 1e12 M☉.

### Gradients

Forward- and reverse-mode gradients agree with finite differences to 0.1-3% for
`fire2` with and without cosmic rays from 1e10 to 3e12 M☉. The solver evaluates the
rates on a bounded state (`STATE_BOUND`): where the cooling tables begin (z ≈ 9) an
iteration of the implicit solve can diverge to states of 1e151 M☉, and although such
a step is rejected, a non-finite rate in it would break the derivatives of the whole
solve. Where the solver still cannot differentiate a point, the fit takes that one
Jacobian by central differences, warns, and reports it in `FitResult.jacobian`; fits
1 to 7 above used the exact Jacobian throughout.

## Install

```bash
pip install -e .            # numpy, scipy, jax, diffrax, h5py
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

All parameters and their defaults are in `gas_regulator/parameters.py`. Unknown
keys, values outside a parameter's hard range, and switches that the chosen model
could only ignore raise an error. `model` is one of `baseline`, `hybrid`, `turb`,
`turbcr`, `fire2`, `fire2cr`; `enable_turbulence` and `enable_cosmic_rays` extend
`hybrid` and `fire2` to the same models. Every model returns the same keys; a
reservoir a model does not have is zero.

Without the full Wiersma+09 table set (the directory `data/cooling_tables/CoolingTables`
or `GAS_REGULATOR_COOLING_TABLES`), cooling uses the bundled z = 0 table at every
redshift, and a run from z > 0 says so in a warning. Every number in this README
was computed with the full set. Set `JAX_REGULATOR_MAX_CORES` to cap the CPU threads.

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

`tests/test_golden.py` pins every exchange term and time derivative of all six
models, with and without the optional physics, to 1e-9; a refactor must leave them
unchanged. `tools/mutate_gate.py` breaks the model's right-hand side one line at a
time and checks that the equation tests fail; CI requires at least 80% of the
breaks to be caught:

```bash
python tools/mutate_gate.py --file gas_regulator/physics.py \
    --functions derivatives,floor_state --max-mutants 50 \
    --cmd "pytest -q -x tests/test_equations.py -m 'not slow'"
```

## References

- Carr et al. 2023 (the baseline model)
- Pandya et al. 2023, ApJ 956, 118 (turbulent CGM)
- Wiersma, Schaye & Smith 2009, MNRAS 393, 99 (cooling tables)
- Behroozi et al. 2019 (stellar-to-halo mass relation)
