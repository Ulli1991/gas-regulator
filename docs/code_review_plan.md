> Written by an AI reviewer at commit 81bd1b5. Line numbers refer to that commit.

## Status

| Step | State |
|---|---|
| 0 golden fluxes | done (`tests/test_golden.py`, JSON; compared at 1e-9, because library versions differ at 1e-12) |
| 1 dead code | done (the `jax_regulator` shim is gone) |
| 2 docstrings, README, comments | done |
| 3 `SolverError` message | done |
| 4 fit start values | done |
| 5 wind-escape pressure | done: P_th V = E_th in the Carr-family models |
| 6 singular `alpha` | done (`physics.power_integral`, smooth through the limit) |
| 7 `solve` input validation | done |
| 8 parameter value checks | done: conflicting switches are errors; all six model names are accepted |
| 9 fit failure handling | (a) and (c) done. (b) not needed: forward-mode `where` selects tangents, so a failed halo does not poison the Jacobian; what fails is the solve itself, which (a) handles |
| 10 cooling-table transparency | done, except that the fire2 cut stays at the literal z = 8.989 (the published model's choice); it no longer applies to `cooling="simple"` |
| 11 model table | done as `physics.SPECS`; model names stay strings in signatures |
| 12 state layout | done: one state for all models, `state_units`, `cgs_state` |
| 13 `Halo` tuple | done at the level of the closures; the `*_terms` functions keep (M_halo, r_vir) |
| 14 one flux tail | done (`physics.assemble`, `physics.venting`); golden values unchanged to 1e-12 |
| 15 `solve` returns its diagnostics | done; `predict` no longer rebuilds states |
| 16 one accretion-law integrator | not done |
| 17 uniform return keys | done (every model returns the same keys) |
| 18-19 `fit` split, renames (`fire_*`, `log10_sigma`) | not done |
| 20-22 tests and CI | mutation gate addressed by function name: done. Shared test helpers, one parametrised budget test, version pins: not done |

# gas-regulator: code review and refactoring plan

Reviewed at commit `81bd1b5` (working tree clean at the time), 2,234 lines in
`gas_regulator/`, 2,488 in `tests/`. All `file:line` references are to that commit; the
main session was editing the checkout, so lines may have drifted by a few.
Nothing in the repository was modified. Checks run: `ruff check` (clean), `vulture`,
`radon cc`, `pytest --collect-only` (312 tests, 253 not slow), one run of
`pytest -m "not slow"` (253 passed, 64 s on a loaded 4-core machine), and one short
in-process probe of edge cases (results quoted where used).

Severity: **bug** (wrong result or wrong message on a reachable path), **risk** (can
silently give wrong or non-reproducible results, or hides errors), **maint**
(maintainability), **style**. Confidence is my confidence that the finding is real.

---

## (a) Verdict

The physics layer is better than its history suggests: every exchange term is
named, budgets are tested term by term, the mutation gate is a real asset, and
ruff is clean. What accretion has cost is structure. The same model is described by
three overlapping vocabularies (user flags, six internal model strings, and
`startswith("fire2")` checks), the two closures (`physics.fluxes`, `fire2.closure`)
share about fifty lines of copy-pasted wiring, the state/unit conversion is written
out in seven places, and the thermal-energy convention (P V = E_th vs (2/3) E_th) is
patched per call site, which has already produced one inconsistency
(`wind_escape_terms`). The fitting layer hides solver failures behind a bare
`except`, a `jnp.where` that cannot protect gradients, and a one-way switch to finite
differences. Input validation at the `solve` boundary is thin. None of this needs a
rewrite: a `ModelSpec` record, a state-layout helper, one shared flux tail, and
letting `solve` return its own diagnostics would remove roughly 250-300 source lines
and 250-350 test lines while making the conventions single-sourced. Five small
bug fixes should go first.

---

## (b) Findings

### B1. Correctness

| # | Where | Finding | Sev. | Conf. |
|---|---|---|---|---|
| C1 | `physics.py:289` (`wind_escape_terms`), called from `physics.py:403` | CGM pressure uses `PV = (2/3)(E_th + E_kin) + E_CR/3` for every model. In the Carr-family models `E_th` is `M k T / mu` (`physics.py:337`, `T_CGM = (MU/K_B) E_th/M_CGM`), i.e. P_th V = E_th, which is what `cosmic_ray_terms` assumes (`physics.py:191-196`), what `fire2.py:225-226` explicitly corrects for, and what `fit.py:174-175` uses. So for baseline/hybrid/turb/turbcr the thermal pressure in the termination-shock radius is low by 1.5. `tests/test_galaxy.py:95-104` pins the same formula for all models, so the tests agree with the code, not with the convention. Only matters when `wind_escape > 0` (README table `README.md:164` is affected). Confirm: decide the convention, then compare `r_ts` with `sqrt(pdot / (4 pi P))` using `P = n k T_CGM` from the flux dict's own `T_CGM`. | bug | high that it is inconsistent; the intended convention is the owner's call |
| C2 | `fit.py:415` | Start values (and therefore the centres of `priors`, `fit.py:437`) are read from `{**default_params, **params}`, bypassing the per-model defaults applied in `parameters.py:178-181`. Fitting `alpha` or `f_b` under `fire2` starts at 1.4 / 0.16 instead of 1.5 / 0.158; `y_SN` under `hybrid` starts at 0.02 instead of 0.033. The stored preset is unaffected (none of those three were free without being set). Confirm: `fit.fit(..., free={"f_b": ...}, params={"model": "fire2"})` and inspect `x0`. Fix: `split_params(params)[0][n]`. | bug | high |
| C3 | `model.py:273-276` | `SolverError` reports `out['M_halo'][-1]`, which is `inf` after a failed solve. Probe output: `integration to M_halo = inf Msun from z = 3.0 stopped after 5 steps`. The test only matches `max_steps` (`tests/test_solution.py:164`). | bug (message) | certain (observed) |
| C4 | `physics.py:117` (`cooling_rate`), `physics.py:102` (`rho_0`) | `alpha = 1.5` gives 0/0 in the profile factor `(x^(3-2a) - 1)/(3 - 2a)`; `alpha = 3` does the same in `rho_0`. Probe: `cooling_rate(..., alpha=1.5)` -> `nan`. 1.5 is not exotic: it is `FIRE2_DEFAULTS["alpha"]` (`parameters.py:145`), so "hybrid with the fire2 slope" is a NaN run, and a fit with `alpha` free can step onto it. `cosmic_ray_terms` already shows the right pattern for the same kind of limit (`physics.py:204-207`). | bug (reachable singularity) | certain (observed) |
| C5 | `model.py:173-228` | `z_end` is ignored when `save_z` is given: `t1 = ts[-1]` (`model.py:115`). Probe: `solve(1e11, 3.0, 0.0, save_z=[2.0, 1.0])` returns `redshift[-1] == 1.0`, `success=True`. Documented obliquely ("ending at the final redshift", `model.py:183-184`) but not enforced; `tests/test_solution.py:175-176` relies on it. | risk | certain (observed) |
| C6 | `fire2.py:154-159` | `lam = jnp.where(z > Z_TABLE_MAX, 0.0, lam)` is applied after both branches, so `cooling="simple"` is also zeroed above z = 8.989, and so is the bundled single-z table (which has no redshift range at all). `Z_TABLE_MAX` is a literal (`fire2.py:58`), not taken from `get_table(...).redshifts[-1]`. | risk | high |
| C7 | `fire2.py:153,160` vs `cooling.py:116-120` | The tables are `Lambda / n_H^2`; `fire2.cooling_rate` multiplies by total `n^2` (factor (n/n_H)^2 = 5.1). This is deliberate and documented in `README.md:51-52` ("as printed"), but nothing in `fire2.py` says so, and `tests/test_fire2.py:103-105` builds the reference the same way. Not a bug; it needs one comment at `fire2.py:160` because every reader who knows the table normalisation will "fix" it. | maint | high |
| C8 | `fire2.py:208-209,237` | Wind energy is `Mdot_wind v_B^2` (no 1/2), and the Carr-family `v_B = sqrt(eta_E e_SN / eta_M)` (`physics.py:400`) matches that definition, as does the fountain fit variable (`README.md:75-76`). If Pandya+23's Bernoulli velocity is defined with specific energy `v_B^2 / 2`, the fire2 wind energy and the fountain `x` are both off by a factor 2 / sqrt(2). I could not check the paper. Confirm against the paper's equation for Edot_wind. | unverified | low (about 20%) |
| C9 | `model.py:141-160` + `physics.py:343` | With a tabulated history the solver integrates `M_halo` from interpolated centred-difference rates clipped at zero (`model.py:157`), while `M_halo_z0` (used for the Carr loadings) is the table's last entry (`model.py:160`). They agree to 1e-4 for the smooth law (`tests/test_histories.py:91`) and 1e-3 for sigma = 0.5 (`:101`), but for a merger-tree branch with mass loss the integrated halo will end above the table and nothing reports it. | risk | medium |
| C10 | `fit.py:316-337` vs `fit.py:340-366` | Two implementations of the same score. They differ for failed halos: `residuals` returns a flat 10 regardless of the offset (`fit.py:335`); `evaluate` sets the residual to `10 sigma` *before* solving for the offset (`fit.py:356-358`), so the offset absorbs part of the failure. `evaluate`'s docstring (`fit.py:346-347`) promises agreement with `fit`. | risk | high |
| C11 | `fit.py:484` | `reduced_chi2 = chi2 / (n_points - n_par)` with `chi2` including the parameter-prior and offset-prior terms (`fit.py:478`, `377`) but `n_points` excluding them. Each parameter prior adds a term without adding a point. Small, but the README quotes this number per fit. | style/risk | medium |
| C12 | `physics.py:415`, `fire2.py:229` | CR injection `eta_CR (1 - f_cal) dE_SN` is neither reduced by the fountain share nor by `wind_escape`, while the docstring of `wind_escape_terms` says the escaping wind "takes its mass, metals and energy with it" (`physics.py:283-284`). A modelling decision, not a slip, but it is undocumented. | maint | high |
| C13 | `fit.py:166-168` | `predict` re-evaluates the fluxes without `halo=`, and without the `clip`/`floor_state` the solver applies (`model.py:84-85`). If `history=` is passed through `**solve_kwargs` the observables are computed with the accretion law and the constant `c_NFW`, not the table. `predict` does not reject `history`. | risk | high (path is reachable, probably unused) |

### B2. Architecture and duplication

| # | Where | Finding | Sev. |
|---|---|---|---|
| A1 | `physics.py:400-423` vs `fire2.py:201-232` | Same wiring twice: `fountain_terms` -> `wind_escape_terms` -> `dE_wind` -> `agn_terms` -> `disc_terms` -> CR block (`calorimetric_fraction`, `dE_wind_CR`, `L_gamma`, `cosmic_ray_terms`). The argument expressions are character-for-character the same in `physics.py:409-411` and `fire2.py:211-213`. The two copies have already diverged in small ways: `fire2.py:221` divides by `E_total` unfloored where `physics.py:396-397` floors at 1e-30; `physics.py:421` uses the Python-float `NO_COSMIC_RAYS` where `fire2.py:232` uses traced zeros; `physics.py:444` strips `Sigma_gas` from the disc dict where `fire2.py:253` splats it. |maint |
| A2 | `physics.py:373-382` vs `fire2.py:215-221` | Venting is the same expression with a different timescale (`sound_speed(T)/rvir` vs `v_vir/rvir`) and a different `e_vir` (1/2 vs 3/4 `v_vir^2`). Same for the output dict (`physics.py:424-445`, `fire2.py:233-254`), 22 lines each. | maint |
| A3 | `physics.py:44-57`, `model.py:72,240,250-257`, `fit.py:175`, `parameters.py:178`, `physics.py:332-334`, `fire2.py:281` | Model identity is spread over: a 6-entry `STATE_KEYS` table in which `turb == fire2` and `turbcr == fire2cr`, redefined under the same name two lines later (`physics.py:46`, `57`); five `startswith("fire2")` / tuple-membership tests; `_to_numpy` deleting keys per model; `flux_function`. One frozen record per model (`closure`, `turbulent`, `cosmic_rays`, `ism_metals`, `pv_factor`, `mu`) would replace all of them. | maint |
| A4 | `parameters.py:165-177` | Two namespaces. The user says `model in {baseline, hybrid, fire2}` plus two booleans; the code runs on six names the user cannot pass (`split_params({"model": "turb"})` raises). Silent consequences, each observed or pinned by a test: `{"model": "baseline", "enable_turbulence": True}` -> `turb` on *hybrid* defaults; `enable_turbulence` under `fire2` is ignored (`tests/test_parameters.py:83`); `use_nfw_timescales` without turbulence is accepted, does nothing (`physics.py:363`) and still makes a separate jit cache entry. | risk |
| A5 | `model.py:55-67,94,106-107,230-244`; `fit.py:49-50,163-165`; `tests/test_solution.py:47-55`, `tests/test_equations.py:350-352`, `tests/test_histories.py:55-57`, `tests/test_fit.py:113-115` | State <-> units is written out seven times. J_ISM alone has two units (`J_UNIT = Msun kpc 100 km/s` in the solver, `physics.py:58`; `Msun kpc km/s` in the output, `model.py:235`) and the factor `M_SUN * KPC * 1e5` is retyped in `fit.py:165` and three tests. `_units` is rebuilt on every call (`model.py:63,94,106`). | maint |
| A6 | `model.py:65-66`, `physics.py:240-241,266` | `_unpack` zero-fills `FOUNTAIN_KEYS` and `EXTRA_KEYS`, which are in every `STATE_KEYS` entry (`physics.py:57`), so those `setdefault`s never fire; the `s.get("M_fount", 0.0)` / `s.get("J_ISM", 0.0)` defaults exist only so that tests can pass partial states (`tests/test_solution.py:47-55` omits `M_fount`, `M_BH`). | maint |
| A7 | `physics.py:328-329`, `fire2.py:262-263`, `model.py:86-89` | The tabulated concentration is smuggled in by rebuilding `theta` (`{**theta, "c_NFW": halo[1]}`); the halo is a bare 2-tuple. `v_vir = sqrt(G M / r)` is recomputed in seven places (`physics.py:87,231,262,368,498`, `fire2.py:179,265`). A `Halo(M, r_vir, v_vir, c_NFW, dM_dt)` tuple computed once would remove both. | maint |
| A8 | `physics.py:320-321`, `fire2.py:257-258`, `model.py:78-79,98-100,128-134` | Five string/boolean kwargs (`model`, `use_nfw_ts`, `cooling`, `cooling_table`, `tabulated`, later `forward_mode`) are threaded by hand through four layers; `fire2.fluxes` swallows the ones it does not use with `**_` (`fire2.py:258`), so a misspelt keyword there is silently ignored. Three spellings of one flag: `use_nfw_timescales` (`parameters.py:93`), `use_nfw_ts` (`physics.py:320`), `use_ts` (`model.py:164`, `fit.py:151`). | maint |
| A9 | `physics.py:78-82`, `histories.py:17-20`, `model.py:39-52`, `histories.py:54-60` | The accretion law is implemented twice (JAX and NumPy) and integrated backwards twice (diffrax in `halo_mass_at`, SciPy in `sample_histories`). `histories.py:56` calls the JAX `hubble` inside a SciPy RHS (`float(hubble(zz))`), one JAX dispatch per RHS evaluation. | maint |
| A10 | `model.py:268,287` + `model.py:206`; `fit.py:151` + `fit.py:158` | `_prepare` (and so `split_params`, table resolution) runs twice per call in `run_single_halo`, `run_halo_grid` and `predict`. `fit.py:46` imports the private `_prepare` across modules. | maint |
| A11 | dict `theta` | A dict of scalars is a fine JAX pytree and I would keep it (see (d)). What is missing is not types but a per-model list of active keys: `tests/test_parameters.py:10-23` already holds that table (`ACTIVE_IN`); it belongs in `parameters.py`, where it could warn when a user sets a key the selected model never reads (today `fire_vB_scale` under `hybrid` is silently inert). | maint |

### B3. Readability

| # | Where | Finding | Sev. |
|---|---|---|---|
| R1 | `fit.py:391-492` | `fit` is 100 lines, cyclomatic complexity 22 (radon D): validation, parametrisation, residual closure, Jacobian with fallback, SciPy call, covariance, result assembly. Three nested closures (`to_x`, `res`, `jac`) share state through `used`. | maint |
| R2 | `physics.py:320-445` | `fluxes` is 125 lines (radon C 13) with three interleaved concerns. See A1. | maint |
| R3 | `fit.py:373`, `README.md:225` | `FitResult.log10_sigma` holds linear sigmas for parameters in `linear`; the comment admits it. Call it `sigma`. | style |
| R4 | `parameters.py:76-85` | `fire_*` parameters belong to the `fire2` model; `fire_slope_pivot` is a velocity in km/s that duplicates `fire2.V_PIVOT` (`fire2.py:57`, both 125); `fire_Rturb_pivot` is a time in Gyr; `fire_Rturb_slope` is a rate. Suggested: `fire2_*`, `fire2_tilt_pivot_kms`, `fire2_Rturb_t_gyr`, `fire2_Rturb_rate`. | style |
| R5 | `fire2.py:268`, `fire2.py:111,126`, `fire2.py:267` | `tilt` is `V_vir / pivot`, not a tilt; `fire2_fits(..., r_vir_, r_max)` passes two inputs straight through as `R_turb_early`/`R_turb_late`/`t_gyr`, so the caller gets its own arguments back from a function named "fits"; local `fit` shadows the name of the fitting module. | style |
| R6 | `fit.py:325,333`, `fit.py:332`, `behroozi19.py:29`, `physics.py:105-116` | `sys` as a local list (stdlib name); `model` for a log10 array where everywhere else `model` is the variant string; module-level `P`; `cooling` is at once a module, a kwarg and a parameter key. | style |
| R7 | magic numbers | The literal `1e-20` means a velocity-squared floor in `physics.py:135` and a rate in 1/s in `physics.py:370` / `fire2.py:198`. `1e-30` is a mass in Msun (`physics.py:480`), an energy in erg (`physics.py:481`, `396-397`, `419`) and a dimensionless loading (`physics.py:400`). `1e-300` guards a product (`physics.py:288`), a rate (`physics.py:388`) and a log (`fit.py:332,353`). Others without a name: 10-sigma penalty (`fit.py:335,356`), FD step `1e-3` (`fit.py:442`), bracket 0.2-5 and 60 bisections (`fit.py:120-121`), `dt0 = 1e-3` of the span (`model.py:117`), helium index `-3` (`cooling.py:79`), `1e-3` in `log10(z + 1e-3)` (`cooling.py:87,113`), `1e5` where `KM` exists (`fire2.py:268`, `model.py:235`, `fit.py:165`), `M_P / 0.75` where `MU_H` exists (`fire2.py:157`), mass thresholds `2.9e10 / 1.01e12` (`fit.py:242`) and `0.9e11 / 1.1e12` (`presets.py:49,52,56`). | maint |
| R8 | history comments | `parameters.py:141-142` ("the yield this code used before..."), `jax_regulator.py:1-5`, `tests/test_solution.py:12-16` (refers to commit `ebacea5` and "recomputed when..."), `tests/test_parameters.py:95`, `README.md:327-329` and `333-341` (what used to fail), `README.md:124-125` (two table rows measured with a model that no longer exists). | style |
| R9 | docstring / README statements the code contradicts | (1) `physics.py:21-23`: "E_kin is evolved by turb, turbcr and fire2, E_CR by turbcr only" — `fire2cr` evolves both (`physics.py:53-54`); the Models list (`physics.py:3-14`) omits `fire2cr`. (2) `parameters.py:106`: "Sigma_gas is taken inside r_disc_fraction * r_vir" — no such parameter; it is the half-mass radius from `disc_terms`. (3) `fire2.py:168`: "Returns the same keys as physics.fluxes" — it adds `n_0` and `R_turb` (`fire2.py:235,238`). (4) `model.py:3-4`: "`solve` is pure JAX ... and vmapped" — it runs `split_params`, file resolution, and `float()`/`bool()` on history values (`model.py:151,209`). (5) `model.py:200-204`: return list omits `v_turb` (`model.py:243`). (6) `fit.py:406-408`: says the fit falls back "if that ever returns non-finite values"; it also falls back on any exception and never returns (`fit.py:444-452`). (7) `fit.py:346-347`: see C10. (8) `README.md:346`: lists `numpy, jax, diffrax, h5py`; `scipy` is a dependency (`pyproject.toml:16`). (9) `README.md:385-389`: "currently all 101 are" and `--lines 38-268`; CI uses `162-446`, `448-486`, `164-256` with up to 220 mutants (`tests.yml:66-68`). (10) `make_figures.py:71-72`: `--z-start` help says "default: 3"; `figures/_common.py:69-71` sets 6 for fig2/3/5. (11) `figures/_common.py:4`: "three supported model variants", lists five. (12) `__init__.py:1-2` and `pyproject.toml:8`: describe Carr+23 with two extensions; no mention of `fire2` or fitting. (13) `behroozi19.py:22-25`: tells the reader to treat the halo-mass definition as a caveat; `fit.py:176` now converts to the Bryan & Norman mass. (14) `physics.py:448` vs `:320`: `derivatives` defaults to `model="hybrid"`, `fluxes` to `"baseline"`. (15) `tools/mutate_gate.py:32`: usage example with `--lines 118-240`. | maint |
| R10 | dead code and leftovers | `jax_regulator.py` (shim; only `tests/test_solution.py:190-192` imports it); `physics.MODELS` (`physics.py:44`, unused in the package; `tests/conftest.py:32` defines a *different* 4-entry `MODELS`); `WiersmaTable.T_max`/`nH_max` (`cooling.py:92-93`); `model.py:217-218` (`if history is not None: pass`); `fit.py:172` (`f.get("L_gamma", ...) + 0.0 * sfr`, both flux functions always return it); `physics.py:468` (`0.0 * f["dMZ_cool"]` for a key baseline never integrates); `behroozi19.py:71-75` (`__main__` check); double clamp in `cooling.py:111-112` (`maximum` then `clip`); `build/` and `gas_regulator.egg-info/` in the tree (ignored, but stale copies of old modules are greppable); `.gitignore:35` `core.raven01.*`. `fire2.filtering_mass` (`fire2.py:66-88`) is used only by its own test; it is documented as the road not taken, so keep or move to the test (owner's call). | style |

### B4. Robustness

| # | Where | Finding | Sev. | Conf. |
|---|---|---|---|---|
| N1 | `fit.py:444-452` | `except Exception` around the exact Jacobian catches programming errors (shape, key, type) as well as solver failures, with no log; and `if not used["finite differences"]` makes the switch permanent: one bad point early in a fit puts all later iterations on central differences with `h = 1e-3`, 2 n_par extra solves each. The only trace is `FitResult.jacobian`. No test covers the fallback (`tests/test_fit.py:180` asserts `"exact"` only). | risk | high |
| N2 | `fit.py:335` | `jnp.where(success & isfinite(r), r, 10.0)` selects the value but not the tangent: a failed halo has `inf`/`nan` states (probe: `M_star = [1e6, inf, inf]`, `T_CGM = nan`), the JVP of the untaken branch is `nan * 0 = nan`, so the exact Jacobian is non-finite and N1 fires. The 10-sigma constant also has zero gradient, so the optimiser sees a cliff with a flat top. Standard fix: sanitise the *inputs* (replace failed states before computing observables), not the output. | risk | high |
| N3 | `model.py:173-228` | No validation at the boundary. Probes: ascending `save_z` -> `JaxRuntimeError: INTERNAL: CpuCallback error ... saveat.ts must be increasing or decreasing` after a full compile; `solve(None, 3.0)` -> `ValueError: None is not a valid value for jnp.array`; `save_z` above `z_start`, 2-D `M_halo_z0`, `z_start <= z_end` are unchecked. All defaults are `None` (`model.py:173`) to make room for `history=`. | risk | certain |
| N4 | `parameters.py:152-186` | Keys are validated, values are not: `alpha` (C4), `kappa_CR_slope` outside [0, 2) (the docstring's stated range, `physics.py:175`), `r0_fraction` outside (0, 1), `f_rec >= 1`, negative loadings, `fountain_energy_share > 1`. `default_params` is a mutable module global (`parameters.py:16`); a user mutation changes defaults process-wide while `THETA_KEYS` stays frozen. | risk | high |
| N5 | `cooling.py:36-53` | Which table set is used depends on whether `data/cooling_tables/CoolingTables/` exists next to the package (`cooling.py:23-24,48-50`); the fallback to the single z = 0 table is silent. Every README number and the preset are "with the full cooling tables"; `tests/conftest.py:17` pins the bundled table for exactly this reason. `solve` and `predict` do not return which table they used (only `run_*` does, `model.py:258`). A different user gets different numbers with no message. | risk | high |
| N6 | `cooling.py:74-82` | `T_bins`/`nH_bins` are taken from the last file read; no check that all files share a grid. The redshift-duplicate check exists (`cooling.py:85-86`). | risk | medium |
| N7 | `cooling.py:123-126` | `get_table(None)` and `get_table(resolved_path)` are separate cache entries (probe: `misses=2`), so a direct `physics.fluxes(...)` call with the default `cooling_table=None` loads a second copy of the 49-file table set, and the `None` entry freezes whatever the environment variable was at first call. | maint | certain |
| N8 | `model.py:127-138` | Cache key is hashable in all paths I traced (strings, bools, `int(max_steps)`, resolved `str` path). It is unbounded: each distinct `max_steps` or table path adds a compiled function that is never released, and `use_nfw_ts=True` on a non-turbulent model is a distinct key for identical code (A4). Small leak, not a bug. `rtol`, `atol`, `dtmax` are correctly traced arguments. | maint | high |
| N9 | `physics.py:267` | `jnp.where(J_ISM > 0.0, J_ISM / M_ISM, j_halo)`: safe for gradients because `M_ISM` is floored (`physics.py:479-480`), but it is a discontinuity in the right-hand side at `J_ISM = 0` (the disc jumps to the halo's `j`), reachable because `floor_state` clips `J_ISM` at 0 (`physics.py:482-484`). | risk | medium |
| N10 | `fire2.py:219-221` | `E_total / E_eff`, `/ E_total` rely on `E_th >= 1e-30` erg from `floor_state`; `fire2.closure` is also the public "explicit" entry point (`fire2.py:21-22`), where nothing floors the state. `physics.py:396-397` guards the same divisions. | risk | medium |
| N11 | `_threads.py:9-20` | `int(cap)` on a non-numeric `JAX_REGULATOR_MAX_CORES` raises `ValueError` at `import gas_regulator` (the `try` only covers `AttributeError`/`OSError`, and `int(cap)` is inside it at line 17 but not caught). Opt-in, so acceptable as a side effect; the env name is the old package name while the other variable is `GAS_REGULATOR_COOLING_TABLES` (`cooling.py:42`). `jax_enable_x64` is set process-wide at import (`__init__.py:16`), documented. | risk | high |
| N12 | reproducibility | `histories.sample_histories(seed=0)` is deterministic. Tests share module-level generators (`tests/test_fire2.py:16`, `tests/test_equations.py` `RNG`, `tests/test_galaxy.py`), so the states a test sees depend on which tests ran before it: `-k`, `-x` reordering or xdist changes the draws. | risk | high |
| N13 | `histories.py:58-60` | `solve_ivp` result is used without checking `sol.success`. | risk | medium |
| N14 | `model.py:47-52` | `halo_mass_at` uses diffrax's default `throw=True` inside an eager, un-jitted call per `solve`; in a fit it is re-traced under `jacfwd` on every evaluation, as is `predict`'s `jax.vmap(final_fluxes)` (`fit.py:170`). Not wrong, but the residual function is not jitted as a whole, so each iteration pays Python tracing of the cooling interpolation n_z times. | maint (perf) | medium |
| N15 | float on traced values | `model.py:151` (`bool(jnp.all(...))`), `model.py:209` (`float(history["z"][-1])`): a history cannot be traced in `z`. `fit.py:153-159`: `predict` cannot be differentiated in the observation redshifts (not claimed). `histories.py:41`: NumPy by design. None of these is hit by the current tests or fits. | maint | high |

### B5. API surface

| # | Where | Finding | Sev. |
|---|---|---|---|
| P1 | `__init__.py:38-41`, `model.py:44` | `halo_mass_at(M_halo_z0 [g], z, theta)` is exported at top level and takes grams and an internal `theta`; everything else at top level takes Msun and `params`. | maint |
| P2 | `model.py:173,262,280` | Three entry points, three signatures: `solve` has `save_z`, `forward_mode` keyword-only; `run_single_halo` has neither; `run_halo_grid` also lacks `M_halo_init`; default `n_save` is 60, 60, 2. | maint |
| P3 | `model.py:248-259,296-300` | `run_*` return one dict mixing arrays with metadata (`model`, `params`, `cooling_table`), so `run_halo_grid` has to sniff types to NaN-fill (`model.py:298`). Keys differ per model: `E_th` is deleted for baseline/hybrid although it is an evolved state there (`model.py:250-252`, pinned by `tests/test_solution.py:138`), which forces `r.get("E_th", r["E_CGM"])` in `tests/test_solution.py:49` and `if "E_th" in r` in `figures/fig2_evolution.py:46`. `solve` returns JAX arrays with all keys, `run_*` NumPy with a subset, `predict` JAX, `evaluate` a nested dict, `fit` a dataclass. | maint |
| P4 | `model.py:70`, `fit.py:46` | `flux_function` is public only because `fit` needs it; `_prepare` is private and imported by `fit`. `fire2` and `parameters` are importable but not in `__all__`. `physics.fluxes`/`derivatives` are the de-facto public RHS (tests, README) with string-kwarg signatures (A8). | maint |
| P5 | `fit.py:130` | `predict(M_halo_z0, params, z_start, z=0.0, **solve_kwargs)`: the observation redshift is called `z`, the start `z_start`, and `**solve_kwargs` accepts arguments that break it (`history`, `save_z`, `M_halo_init`). | maint |

### B6. Tests and CI

| # | Where | Finding | Sev. |
|---|---|---|---|
| T1 | `tests/test_equations.py:48-58`, `test_cosmic_rays.py:15-25`, `test_fountain.py:28-43`, `test_galaxy.py:24-37`, `test_fire2.py:30-39,312-315` | Six private `evaluate`/`draws` helpers that do the same thing (call fluxes, cast to float, call derivatives). About 70 lines. | maint |
| T2 | `test_equations.py:63`, `test_fountain.py:89`, `test_galaxy.py:165`, `test_fire2.py:46,374`, `test_cosmic_rays.py:154` | Six budget tests of the same statement (sum of derivatives = external sources - sinks) with features toggled. One parametrised test over (model x feature set) says it once. | maint |
| T3 | definition tests vs pins | Good: most tests rebuild the definition independently (`conftest.py:19-30` restates the constants on purpose). Pins: `tests/test_solution.py:15-21` (four models, 2e-3), `tests/test_fire2.py:290` ("this code's values"). Mirrors, which cannot catch a wrong convention: `tests/test_galaxy.py:104` (C1), `tests/test_fire2.py:105` (C7). | maint |
| T4 | gaps | Not tested: the FD fallback and failed-halo residual path of `fit` (N1, N2); `solve` input validation (N3); singular `alpha` (C4); any integrated run with redshift-dependent tables (every test uses the bundled table, every published number uses the full set); that `presets.FIRE2CR_FIT` reproduces chi^2 = 16.9 (could be a `skipif` on the full tables); a history with mass loss (C9); `_threads`; gradients of `fire2cr` through `predict` at more than one redshift. | risk |
| T5 | slow "fast" tests | `test_fire2.py::test_cooling_uses_the_local_density...` 19 s (SciPy `quad` with `limit=400` calling the JAX table per point); `test_equations.py::test_vector_field_stays_finite...` 8 s; `test_mutate_gate.py` 9 s in total. These are 36 of the fast suite's 64 s, and the mutation job reruns the fire2 one for each of up to 60 mutants. | maint |
| T6 | `tests.yml:66-68` | Mutation ranges are line numbers (`162-446`, `448-486`, `164-256`). They are correct today (they cover `calorimetric_fraction`..`fluxes`, `derivatives`+`floor_state`, `fire2.closure`) and have already needed one fix (`171bb38 CI: update mutation line ranges for moved code`). Any edit above line 162 of `physics.py` silently shifts what is mutated; the gate still passes. Up to 220 mutants, each a fresh pytest process importing JAX: likely the longest job by far. | risk |
| T7 | `tests.yml:14`, `pyproject.toml:11-17,38` | `ruff-action@v3` with no pinned ruff version and `select` including `RUF`/`PL`/`UP`: a new ruff release can fail CI with no code change. No lower bounds on `jax`/`diffrax` although `diffrax.ForwardMode` (`model.py:121`) and `setuptools>=77` are recent. `target-version = "py310"` with `requires-python = ">=3.11"`. `test` extra repeats `scipy`. | risk |
| T8 | `tests/conftest.py:32` vs `physics.py:44` | Two tuples called `MODELS` with different contents; `tests/test_galaxy.py:10` imports the 6-entry one, the others the 4-entry one, `tests/test_fountain.py:24` builds a third (`ALL`). | maint |

---

## (c) Refactoring plan

Each step is independently mergeable. "Proof" names what shows behaviour is
unchanged. Unless stated, the proof for a pure refactor is: full `pytest` (slow
included) green, the four pins in `tests/test_solution.py:15-21` at their present
2e-3, and a **golden-flux check** added in step 0. Line counts are estimates for
`gas_regulator/` (src) and `tests/`.

### Phase 0 — safety net

**0. Golden fluxes.** Goal: make every later refactor provably neutral.
Add `tests/test_golden.py` + a small `.npz`: for each of the 6 models x {features
off, everything on} x 4 seeded states, store every key of the flux dict and of
`derivatives`. Compare at `rtol = 1e-13`. Give each test its own
`np.random.default_rng(seed)` (fixes N12 for this file). Files: tests only.
Lines: +45 tests. Risk: none.

### Phase 1 — deletions and bug fixes (no structural change)

**1. Delete dead code.** `jax_regulator.py` and `tests/test_solution.py:190-192`;
`model.py:217-218`; `cooling.py:92-93`; `fit.py:172` -> `f["L_gamma"]`;
`behroozi19.py:71-75`; `physics.py:468` branch; the `setdefault` for
`FOUNTAIN_KEYS`/`EXTRA_KEYS` in `model.py:65`; `physics.MODELS` or the conftest
duplicate (keep one, T8). Proof: step 0 + fast suite. Lines: -25 src, -8 tests.
Risk: the shim is an import-compatibility promise; drop it only if no external
script uses `gas_regulator.jax_regulator` (bump to 0.4.0).

**2. Fix docstrings, README and comments (R9, R8, C7, C12).** All fifteen items of
R9; add the `n^2` vs `n_H^2` sentence at `fire2.py:160`; state at
`physics.py:415` that CR injection ignores fountain and escape; remove history
comments. No code. Lines: about 0 net. Risk: none.

**3. `SolverError` message (C3).** `model.py:273-276`: report the requested
`M_halo_z0` (or the history's last mass) and the last finite saved redshift.
Proof: extend `tests/test_solution.py:163` to assert `"inf" not in str(err)`.
Lines: +4. Risk: none.

**4. Fit start values (C2).** `fit.py:415`: `theta0 = split_params(params)[0]`;
`start = [float(theta0[n]) ...]`. Proof: new fast test — `fit` validation with
`params={"model": "fire2"}`, `free={"f_b": (0.158, 0.2)}` must raise (start on
bound), which it does not today. Preset unaffected. Lines: +2 src, +6 tests.
Risk: none for existing fits.

**5. Wind-escape pressure (C1).** Needs the owner's decision first. If the Carr
family keeps P_th V = E_th: `wind_escape_terms(s, ...)` takes `PV` as an argument;
`physics.py:403` passes `E_th + (2/3) E_kin + E_CR/3`, `fire2.py:205` passes
`(2/3)(E_th + E_kin) + E_CR/3`. Update `tests/test_galaxy.py:104,124` to compute P
from `n k T_CGM` (so the test no longer mirrors the code). Proof: fire2/fire2cr
golden fluxes unchanged; Carr-family goldens change only in `r_ts`,
`f_wind_escape`, `*_esc` and what follows, and only when `wind_escape > 0`.
Regenerate the README table at `README.md:164`. Lines: +3. Risk: changes
published numbers for `wind_escape > 0` in turbcr.

**6. Singular `alpha` (C4).** `physics.py:117` and `physics.py:102`: write both
profile integrals with the `expm1`/`where` pattern already used at
`physics.py:204-207` (a helper `_powint(x, p) = (x^p - 1)/p` with its `ln x`
limit; `cosmic_ray_terms` then uses it too). Proof: golden fluxes at 1e-13 for
existing alphas; new test `alpha in (1.5, 3.0)` against SciPy `quad`, and
`jax.grad` finite there. Lines: +8 src, +8 tests. Risk: low.

**7. `solve` input validation (C5, N3, C13).** One `_check_inputs` in `model.py`:
`M_halo_z0`/`z_start` required without `history`; `save_z` strictly descending,
`<= z_start`; if both `save_z` and a non-default `z_end` are given they must agree
(or drop `z_end` when `save_z` is given and say so); `M_halo_z0.ndim <= 1`;
`predict` rejects `history`, `save_z`, `M_halo_init` in `solve_kwargs`
(`fit.py:130`). Skip the checks on tracers (`isinstance(x, jax.core.Tracer)`) so
gradients with respect to `z_start` keep working
(`tests/test_gradients.py:36`). Proof: full suite; new fast tests for each
message. Lines: +25 src, +15 tests. Risk: low; `tests/test_solution.py:175`
passes `save_z` ending at 0.5 with default `z_end=0.0`, so the rule must allow
"z_end left at default".

**8. Parameter value checks (N4, A4, N11).** In `split_params`: raise on
`use_nfw_timescales` without turbulence, on `enable_turbulence`/`model="baseline"`
combinations that today silently change model (or at least `warnings.warn`),
range checks for the handful in N4 (skipped for tracers). `_threads.py:17`:
catch `ValueError` with a clear message. Proof: `tests/test_parameters.py:77-86`
— the `fire2 + enable_turbulence` row becomes an expected error; decide with the
owner. Lines: +20 src, +10 tests. Risk: behaviour change for users relying on
silent acceptance.

**9. Fit failure handling (N1, N2, C10).**
(a) `fit.py:444-452`: catch only the JAX runtime error type the solver raises;
`warnings.warn` with the message and the parameter vector; retry the exact
Jacobian at the next call instead of latching.
(b) `fit.py:160-190`: before computing observables, replace the state of failed
halos with a finite dummy (`jnp.where(success, x, 1.0)` on the *inputs*), so the
selected-away branch has finite tangents; keep the 10-sigma penalty.
(c) One `_score(obs, targets, offsets)` used by both `residuals` and `evaluate`.
Proof: `tests/test_fit.py:150,231` unchanged (1e-9 on residuals); new test that
forces a failure with `max_steps=5` and asserts a finite exact Jacobian and
`FitResult.jacobian == "exact"`; new test that monkeypatches `predict` to raise
`KeyError` and asserts it propagates. Lines: -10 src, +25 tests. Risk: medium —
re-run `fit.evaluate(presets.fit_targets(), presets.FIRE2CR_FIT)` with the full
tables and confirm chi^2 = 16.9 to 0.1.

**10. Cooling-table transparency (N5, N6, N7, C6).** `get_table` resolves before
caching (cache on the resolved path only); `WiersmaTable` asserts identical bins
across files; `solve` output gains `cooling_table`; one `warnings.warn` (once per
process) when a run starts at `z_start > 0` on a single-redshift table;
`fire2.py:159` takes the cut from the table (`redshifts[-1]`, only if
`redshift_dependent`) and stops applying it to `"simple"`. Proof: full suite on
the bundled table; `tests/test_fire2.py:110-111` needs its expectation moved to
a multi-file `table_dir` fixture (as in `tests/test_cooling.py:70-82`), because
with the single bundled table the cut would no longer apply. Lines: +15 src,
+10 tests. Risk: the fire2 change alters runs above z = 8.989 on the bundled
table only (full-table results unchanged); pins in the slow suite use z_start <=
6 except `tests/test_fire2.py:298` (z = 10, 5% tolerance).

### Phase 2 — single-sourcing (behaviour-neutral)

**11. `ModelSpec` registry (A3, A4 internals).** New in `physics.py` (or a small
`models.py`):
```python
class ModelSpec(NamedTuple):
    name: str; family: str          # "carr" | "fire2"
    turbulent: bool; cosmic_rays: bool; ism_metals: bool
    pv_factor: float                # P_th V / E_th: 1 (carr), 2/3 (fire2)
    mu: float
```
`SPECS = {name: ModelSpec(...)}`; `STATE_KEYS` becomes a function of the three
flags (12-line table gone); `flux_function`, the five `startswith("fire2")`,
`model in (...)` tests, `fire2.py:281`, `model.py:240`, `fit.py:175` and
`_to_numpy` read the spec. `split_params` returns a spec instead of a string;
the jit cache keys on `spec.name`. Proof: golden fluxes 1e-13, pins, full suite.
Lines: +25, -50 src. Risk: low.

**12. State layout (A5, A6).** One object owning `keys`, `pack(s, e_unit)`,
`unpack(y, e_unit)`, `to_solar(s)`, `from_solar(out)`, with a single J unit
constant pair. Used by `model._vector_field`, `model._solve`, `model.solve`,
`fit.predict` and the four tests listed in A5; remove the `.get(..., 0.0)`
defaults in `physics.py:240-241,266`. Proof: `tests/test_equations.py:339`
(vector field equals scaled derivative, 1e-8) and golden fluxes. Lines: +30,
-40 src; -35 tests. Risk: low.

**13. `Halo` tuple (A7).** `Halo(M, r_vir, v_vir, c_NFW, dM_dt)` built once in
`fluxes` (from the law or from `halo=`); pass it to `fountain_terms`,
`disc_terms`, `agn_terms`, `nfw_vmax`; delete both `theta = {**theta, "c_NFW":
...}` lines. Proof: golden fluxes 1e-13; `tests/test_histories.py:46`. Lines:
-15 src; unit tests of the `*_terms` functions need their call sites updated
(about 20 lines touched). Risk: low.

**14. One flux tail (A1, A2).** Split each closure into (i) a model-specific
"inputs" function returning a small record — `t_dep, eta_M, e_wind, f_th_acc,
f_th_wind, R_turb, e_vir, dE_cool, t_ff, t_vent, f_prevent (value or rule),
Z_in, yield_to_cgm, yield_to_ism` — and (ii) one shared
`assemble(s, halo, inputs, spec, theta)` that does cooling flow, SFR/wind,
fountain, escape, AGN, disc, CR block, venting split and the output dict.
`physics.fluxes` and `fire2.closure` become thin: inputs + `assemble`.
`fire2.closure` keeps its explicit-argument signature (the paper's Section 3
test uses it, `tests/test_fire2.py:20-33`). Fold in: one floor policy for
`E_total` (N10), traced zeros instead of `NO_COSMIC_RAYS`, `KM`/`MU_H` instead
of literals. Proof: golden fluxes at 1e-12 (one reordering of floating-point
operations is likely in the venting line; anything above 1e-12 is a change in
physics, not a refactor), pins at 2e-3, mutation gate >= 0.80 on the new
function. Lines: +45, -110 src. Risk: medium; this is the step the golden file
exists for. Do it after 11-13 so the diff is only the merge.

**15. `solve` returns its diagnostics (A10, C13, P3).** After `diffeqsolve`,
evaluate the flux function at the save points inside the jitted `_solve`
(`jax.vmap` over `ts`, with the same `clip`/`floor_state` and the same `halo`),
and return `SFR`, `L_gamma`, `r_disc`, `Sigma_gas`, `T_CGM`, `Z_CGM`, `Z_ISM`,
`P_cr_over_P_th` from it. Then: `model.py:230-244` shrinks to unit conversion;
`fit.py:160-175` (`final_fluxes`, the PV branch) disappears; `predict` becomes
pure ratio arithmetic and is jitted with the solve (N14);
`tests/test_solution.py:39-58` no longer rebuilds states. `_prepare` runs once.
Proof: `tests/test_fit.py:105-147` (predict vs a single run, 1e-3) and the T_CGM
pins; add `assert T_CGM == f["T_CGM"]` at 1e-12 to the golden test. Cost: one
extra RHS evaluation per save point (negligible against the implicit solve).
Lines: +20, -45 src; -30 tests. Risk: low-medium (forward-mode JVP through the
extra vmap; covered by `tests/test_fit.py:150`).

**16. One accretion-law integrator (A9, N13).** `histories.sample_histories`
uses a NumPy `hubble` and checks `sol.success`; `halo_mass_at` becomes private
to `model` (P1) or is implemented via `histories` for the non-traced case. Keep
the diffrax version for the differentiable path. Proof:
`tests/test_cosmology.py:27-42`, `tests/test_histories.py:12-25` (2e-3 and
1e-9). Lines: -8 src. Risk: low.

### Phase 3 — interface cleanup (visible changes; bump the version)

**17. Uniform entry points (P2, P3, A8).** A single keyword set for `solve`,
`run_single_halo`, `run_halo_grid` (the wrappers take `**kwargs` and forward);
`run_*` return `{"model": ..., "params": ..., "cooling_table": ..., **arrays}`
with the same array keys for every model (zeros where a reservoir is not
evolved) — or move the metadata under one `"meta"` key. Remove `_to_numpy`'s
deletions; update `tests/test_solution.py:136-139`, `figures/fig2_evolution.py:46,52`.
Replace `**_` in `fire2.fluxes` with the explicit shared signature. Proof: full
suite with those two edits. Lines: -30 src, -5 tests. Risk: API change.

**18. `fit.fit` decomposition and names (R1, R3, R6, C11).** Extract
`_Parametrisation` (names, linear mask, bounds, `to_x`/`from_x`), `_jacobian`
(step 9a), `_covariance`; rename `log10_sigma` -> `sigma` (keep a deprecated
property for one release); rename local `sys`/`model`; decide and document the
`reduced_chi2` denominator. Collapse the five target constructors' shared
boilerplate (`fit.py:232-297`) into a private `_ratio_target(name, observable,
M_halo, sigma, sigma_sys, z=0, value=0)`. Proof: `tests/test_fit.py` unchanged
except the attribute name; best-fit `x` of `tests/test_fit.py:150` identical to
1e-10. Lines: -30 src. Risk: low.

**19. Parameter names and model selection (R4, A4, A11).** Rename `fire_*` ->
`fire2_*` with an alias table in `split_params` that maps old names and warns;
accept `model in ("baseline", "hybrid", "turb", "turbcr", "fire2", "fire2cr")`
directly, keeping the two booleans as deprecated aliases; move `ACTIVE_IN` from
`tests/test_parameters.py:10-23` into `parameters.py` and warn on parameters the
selected model does not read; rename `JAX_REGULATOR_MAX_CORES` ->
`GAS_REGULATOR_MAX_CORES` (accept both). Update `presets.py`, README, figures.
Proof: `tests/test_parameters.py:38` (every parameter moves the RHS) runs off
the moved table; preset evaluates to the same chi^2 through the alias path.
Lines: +25 src, -15 tests. Risk: user-visible; do last.

### Phase 4 — tests and CI

**20. Test helpers (T1, T2, T8, N12).** One `evaluate(model, z, s, **params)` and
one seeded `draws(model, seed, n, hot)` in `conftest.py`; one parametrised
budget test over model x feature set replacing the six; a single `MODELS`.
Proof: mutation score before and after must not fall (run the three gate
commands locally once). Lines: -150 to -200 tests. Risk: low, guarded by the
mutation score.

**21. Mutation gate by function name (T6, T5).** Add `--functions name[,name]`
to `tools/mutate_gate.py` (resolve to line ranges with `ast`), use it in
`tests.yml:66-68`; mark the 19 s `quad` test and the 8 s vector-field test
`slow` or cut `limit=400`/tolerance so the per-mutant command drops to a few
seconds. Proof: same mutants discovered as with today's line ranges (print and
diff the lists once). Lines: +20 tools. Risk: none.

**22. CI hygiene (T7, T4).** Pin ruff (`version:` input of the action, or a dev
extra); lower bounds for `jax`, `diffrax`; `target-version = "py311"`; drop
`scipy` from the `test` extra; add a `skipif`-guarded test that the preset
reproduces its chi^2 with the full tables, and one integrated run on a 2-file
table directory so redshift interpolation is exercised end to end. Lines: +25.
Risk: none.

### Expected totals

| | now | after | change |
|---|---|---|---|
| `gas_regulator/` | 2,234 | about 1,950-2,000 | -230 to -280 |
| `tests/` | 2,488 | about 2,200-2,300 | -200 to -300 (after adding about 130 new lines of tests) |

Largest single savings: step 14 (-65 net), step 20 (-150 to -200 tests), step 15
(-25 src, -30 tests), step 11 (-25), step 17 (-30), step 18 (-30).

---

## (d) What I recommend not changing

- **`theta` as a dict of JAX scalars.** It is a valid pytree, differentiates per
  key, and the fit addresses parameters by name. A typed dataclass would need
  pytree registration and would make `{**params, name: value}` in
  `fit.residuals` (`fit.py:327`) clumsier. Add validation and the active-key
  table instead (steps 8, 19).
- **Named flux dicts and the `fluxes` / `derivatives` split.** Term-by-term
  budgets and the mutation gate depend on it. Merge the wiring (step 14), keep
  the names.
- **`fire2.closure` with explicit arguments.** It is the form of the paper's
  equilibrium test and the cleanest thing in the file.
- **The independent constants in `tests/conftest.py:19-30`.** Deliberate
  duplication; it is what makes the definition tests independent.
- **`behroozi19.py`.** Verbatim port of an external reference; do not restyle
  (only drop the `__main__` block).
- **`STATE_BOUND` clip and `floor_state` in the vector field** (`model.py:84-85`).
  They are tested for the failure they prevent
  (`tests/test_equations.py:360-386`). Name the remaining literals, do not
  remove the guards.
- **Integrating `M_BH`, `M_fount`, `M_Z_fount`, `J_ISM` in every model.** Four
  inert components cost little in a 13-state implicit solve and keep one state
  layout. Revisit only if profiling says the Jacobian matters.
- **x64 at import and opt-in thread pinning.** Both documented; the model needs
  float64.
- **The `n^2 Lambda` choice in `fire2`.** Documented as "as printed"; just say
  so in the code (step 2).
- **Kvaerno5 + PID controller + `throw=False` + `success` flag.** The failure
  reporting design is right; only the consumers of the flag need work (steps 3,
  9).

---

## (e) What I did not review

- The physics against the papers. I checked internal consistency and algebra
  that can be derived from the code (the CR profile integrals in
  `physics.py:171-213`, the termination-shock radius, the disc relations, the
  fire2 profile normalisation, the offset estimator in `fit.evaluate`); I did not
  open Carr+23, Pandya+23, Okamoto+08, Kravtsov+04 or the observational papers,
  so the coefficients in `fire2.py:118-125`, `fit.py:51-66` and
  `behroozi19.py:30-37` are unverified (C8 in particular).
- The slow tests, any fit, and CI itself were not run (machine busy, as
  instructed). The fast suite was run once.
- `tools/wind_grid/`, `docs/missing_physics.md`, `docs/fit_data/*`: not read
  beyond confirming the files the docstrings cite exist.
- `tools/mutate_gate.py`: read the header, rule table and CLI only.
- `figures/fig3_shmr.py`, `fig5_cgm.py`, `fig6_eta_e.py`: skimmed for API use
  only.
- Performance was not profiled; N14 and the cost estimate in T6 are from
  reading, not measurement.
- Stated from memory of diffrax, not re-checked in its source: that unsaved
  outputs after a failed solve are `inf` (consistent with the probe), and that
  the exception raised for non-finite tangents is a JAX runtime error (step 9a
  should confirm the exact type before narrowing the `except`).
