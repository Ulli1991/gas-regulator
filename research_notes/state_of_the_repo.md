# State of the repository (December 2026)

The project was paused here on purpose. The code is in good shape and does more
than the two papers it started from, but there is no settled science case yet. This
note records what exists, what was learned, and where the open question lies, so
the work can be picked up without re-deriving any of it.

The original motivation was the role of high-specific-energy winds in galaxy
formation; the narrower question that emerged at the end is **the role of the energy
loading in a more complete bathtub model** (section 4).

## 1. What the code is

One-zone ("bathtub") models of a galaxy and its CGM in a growing halo, in JAX and
diffrax, differentiable and batched over halos. Six models share one solver, one
state and one assembly of the exchange terms (`physics.SPECS`, `physics.assemble`):

| model | what it is |
|---|---|
| `baseline` | Carr+23 as published |
| `hybrid` | Carr+23 with an ISM metal reservoir |
| `turb` | hybrid with thermal and turbulent CGM energy |
| `turbcr` | turb with a cosmic-ray reservoir |
| `fire2` | Pandya+23 as published, with its FIRE-2 fits |
| `fire2cr` | fire2 with the cosmic-ray reservoir |

Available in every model, off by default: a fountain reservoir, a gas disc from
angular momentum (always on; sets the surface density), wind escape from the halo,
a central black hole. Also: tabulated accretion histories, a fitting layer
(`fit.py`) with exact Jacobians, and a stored fit (`presets.py`).

Testing: every exchange term is tested against its definition; conservation budgets
over integrated runs; golden values of all fluxes; a mutation gate in CI (at least
80% of deliberate breaks must be caught). `docs/code_review_plan.md` lists what a
code review asked for and what was done.

## 2. What reproduces

- Carr+23 Fig. 2, and their fitted energy loading to within a factor 1.0 to 1.65
  when started at z = 3. The paper states its start redshift only for Fig. 2.
- Pandya+23's z = 0 Milky Way-mass equilibrium (7.1e5 K and 120 km/s against about
  8e5 K and 130 km/s).

Not reproduced: Carr's fitted energy loading for dwarfs from an early start. The
recovered value depends on the start redshift by factors of 2 to 7 below about
5e10 Msun in the Carr-family models.

## 3. What was tried and found

### 3.1 Fit to scaling relations (README, "Fitting")

`fire2cr` with a black hole, 11 free parameters, fitted to 31 points: stellar masses
at z = 0, 0.5, 1, 2 (Behroozi+19), main sequence, cold-gas fractions,
mass-metallicity, L_gamma / SFR of Local Group galaxies, one black-hole mass.
Reduced chi2 0.84, no residual beyond 1.5 sigma. Stored as `presets.FIRE2CR_FIT`.

What it does not establish:

- **It is not unique.** Random starts converge to a second solution at chi2 20.5
  (against 16.9) with the mass loading at its lower bound, half the metal yield, a
  black hole four times more massive, and wind speeds rising as (1 + z)^3.
- **Both solutions appear to exceed the supernova energy budget in dwarfs.** From
  the wind speeds and mass loadings, eta_M (v_B / 709 km/s)^2 is about 3 at z = 2
  in the 3e10 Msun halo for both, and about 1.2 at z = 0 in the stored fit. This was
  worked out by hand from printed values, not checked in the code. No energy cap
  was part of the fit.
- **The stored fit's winds are odd:** speeds of about V_vir with mass loadings of
  several hundred in dwarfs.
- Leaving out the z > 0 stellar masses and refitting, the model forms its stars too
  early (up to +0.7 dex at z = 2): the z = 0 relations do not fix the history.
- Gas fractions sit 0.2 to 0.4 dex low; the CGM at 1e12 Msun is about ten times
  lighter than observed.
- Sensitive to assumptions that were not fitted: halo concentration, cosmic-ray
  injection efficiency and diffusivity.
- Errors are local Gaussian estimates from a least-squares fit; no sampler was run.

### 3.2 Coupling to CC85_turbulence: set aside

CC85_turbulence takes the loadings as inputs; it does not predict them. What it
gives is how much of a launched wind arrives at 0.1 r_vir. On the existing grid
(1131 usable winds), winds with a Bernoulli speed below 2 v_circ never arrive; above
1200 km/s, 91% arrive with all their energy in hot gas.

Scored with the grid's fountain share switched on, without refitting
(`cc85_fountain/`): the stored fit goes from chi2 16.7 to 74.8, the second solution
from 19.5 to 24.9.

Why this was judged a dead end: the regulator's wind speed is defined at 0.1 to 0.2
r_vir and the grid's at launch from 300 pc (FIRE-2 itself, at 1.8 V_vir, would be
91% fountain); the grid winds run into no CGM; the share is a logistic fit in one
variable that classifies 82% of the winds. The `f_fountain_wind` option remains in
the code, off by default.

### 3.3 Cosmic rays

Implemented with transport, streaming and collisional heating, losses in the
galaxy and a gamma-ray output, on both closures. With the fitted parameters the
Local Group L_gamma / SFR is matched with the default injection efficiency. In the
unfitted `turbcr` model only the 1e12 Msun halo becomes cosmic-ray dominated. The
module is tested term by term but has no published end-to-end result to compare to.

## 4. The last experiment: energy loading across the model ladder

Question: Carr+23 found that the energy loading, not the mass loading, sets the
stellar mass. Does that hold as the bathtub is made more complete?

Setup (`ladder/`): six halos from 1e10 to 3e12 Msun, started at z = 6, full cooling
tables. Carr-family rungs use Carr's own loadings (their Eqs. 21 and 22, the
defaults); the FIRE-2 rungs use the FIRE-2 fits, where the energy loading is
eta_M v_B^2 / 2. Each rung adds one ingredient. Two outputs: the local logarithmic
response of M_star(z = 0) to each loading (exact derivatives), and M_star along a
scan of each loading over three decades.

Local response d ln M_star / d ln eta_E (at fixed eta_M):

| rung | 1e10 | 3e10 | 1e11 | 3e11 | 1e12 | 3e12 |
|---|---|---|---|---|---|---|
| baseline (Carr+23) | -0.80 | -0.71 | -1.27 | -1.02 | 0.00 | 0.00 |
| + ISM metals | -0.87 | -0.74 | 0.00 | 0.01 | 0.00 | 0.00 |
| + turbulence | -0.93 | -0.82 | -1.35 | -0.15 | 0.00 | 0.00 |
| + cosmic rays | -0.91 | -0.78 | -1.31 | -0.13 | -0.01 | 0.00 |
| + fountain (share 0.5) | -0.74 | -0.71 | -0.68 | -0.06 | -0.01 | 0.00 |
| + wind escape | -0.67 | -0.65 | -0.60 | -0.07 | -0.02 | -0.01 |
| + black hole (f_BH 1e-3) | -0.66 | -0.65 | -0.60 | -0.26 | -0.12 | -0.03 |
| fire2 (Pandya+23) | -0.06 | -0.48 | -0.72 | -0.86 | -0.72 | -0.29 |
| fire2 + cosmic rays | 0.00 | -0.35 | -0.52 | -0.67 | -0.51 | -0.32 |
| fire2 + CR + fountain | -0.05 | -0.25 | -0.31 | -0.40 | -0.35 | -0.22 |
| fire2 + CR + fountain + BH | -0.06 | -0.26 | -0.39 | -0.49 | -0.35 | -0.22 |

The response to the mass loading at fixed energy loading is within +-0.25 in the
Carr-family rungs except near the knee described below (up to 0.46), and reaches
-0.8 to -1.0 at 1e10 Msun in the FIRE-2 rungs. Full tables: `ladder/sensitivities_z6.txt`.

What the scans show (`ladder/scan_z6.txt`):

1. **In the Carr-family models the energy loading is a switch, not a dial.** M_star
   against eta_E is flat up to a critical value and falls roughly as 1 / eta_E above
   it. On the flat part the CGM cools whatever the wind does. The critical value
   rises with halo mass. Carr's fitted eta_E(M_halo) is within a factor of about 3
   of the knee at every mass in these runs: above it at 1e10 and 3e10 Msun, on it at
   1e11 to 3e11 Msun, a factor 2 to 3 below it at 1e12 Msun and above. That is why the local response is either about
   -1 or exactly 0, and why it flips between rungs at 1e11 to 3e11 Msun: a small
   change in the model moves the knee across the fitted value.
2. **Added physics moves the knee more than it changes the slope.** ISM metals move
   it up by about a factor 2 to 3; a fountain softens it (the response at 1e11 Msun
   halves, from -1.3 to -0.7); the black hole is the only ingredient that makes
   1e12 Msun and above respond at Carr's loadings, and it lowers M_star there (by 0.3
   dex at 1e12 and 0.9 dex at 3e12 Msun) whatever eta_E is.
3. **The FIRE-2 closure has a soft knee.** M_star still saturates at low eta_E, but
   the fitted loadings sit on the falling part and the response is smooth, between
   -0.3 and -0.9 from 3e10 to 1e12 Msun. At 1e10 Msun it is the mass loading, not the
   energy loading, that controls M_star (response -1.0 against 0.0), and in the scan
   M_star there first rises with eta_E (by 0.8 dex up to a third of the fitted
   value) before it falls; this was not looked into. Cosmic rays and
   the fountain each reduce the response to the energy loading by roughly a third.

Read with care: these are single runs from z = 6 with seeds as the initial CGM. The
Carr-family dwarfs are known to depend on the start redshift, and the position of
the knee may too; that was not tested. The fountain share (0.5) and f_BH (1e-3) are
arbitrary single values. No figure was made.

A possible statement of the subtle point, not yet a result: *the claim that the
energy loading regulates star formation is a property of the thermal one-zone
closure, where it acts as a threshold; in a closure with turbulent support and
fitted wind speeds the control is shared with the mass loading and weakens with
each additional energy channel.*

## 5. Open, in rough order of usefulness

1. Decide the science case. Candidates: the statement at the end of section 4; or
   the redshift-dependent role of fast and slow winds suggested by the two fitted
   solutions (3.1).
2. Repeat the ladder from z = 3 and z = 10 and with a full initial CGM, and plot
   M_star(eta_E) per rung, to see whether the knee is robust.
3. Impose the supernova energy budget on the fit and check it in the code.
4. A sampler on the existing gradients, to map the two minima.
5. Tabulated halo histories with scatter (merger-tree main branches); deferred, the
   owner has MultiDark, TNG and MTNG trees.
6. Physics still missing: a multiphase, radially structured CGM; delayed stellar
   return and SN Ia; satellites (`docs/missing_physics.md`).
7. Code: renames (`fire_*`, `log10_sigma`), splitting `fit.py`, one accretion-law
   integrator, shared test helpers (`docs/code_review_plan.md`).

## 6. Practical notes

- Every number in the README and here was computed with the full Wiersma+09 table
  set (49 files), which is not in the repository; without it the bundled z = 0 table
  is used at every redshift and a warning says so.
- The tables begin at z = 8.989; above that the last table is used, so runs from
  z = 10 or 15 work but apply a UV background before reionisation.
- The fit targets are points read off published relations, with common-mode errors;
  `docs/fit_data/` has the sources, a check of the transcribed values and a critique.
- Relation to sapphire (arXiv:2604.06318): same family of model. This code has more
  physics and more kinds of constraint; sapphire has about 1e5 TNG halo histories
  and HMC inference, which this code lacks.
