# Critique of the proposed fitting targets (fit_data_report.md)

Scope: scientific like-for-like assessment only. Transcription of numbers was not re-checked.
Nothing in `gas-regulator` was modified; the model was only run (read-only) from
`crit_tools/` (`run.py`, `jac.py`, `cmp.py`).

Evidence tags used below:
- **[code]** read in the repository (file:line).
- **[run]** output of my own model runs (`fit.predict`, start z = 10, bundled z = 0 cooling table only, six halos 1e10–3e12 Msun).
- **[src]** read in a paper's arXiv source (file:line; `data_*` are the data agent's downloads, `crit_*` are mine).
- **[J]** my judgement or a derivation from the above. **[R]** recollection, not checked against a source.

---

## 0. Summary

1. **The report's ranking rests on a premise that the code does not support.** It says the MZR pins the mass loading, the gas fraction pins the wind energy and gamma rays pin `eta_CR`. In the model as coded, each of those observables is at least as sensitive to a *fixed, uncalibrated* constant as to the free parameter it is supposed to constrain (yield for the MZR; depletion-time law and return fraction for f_gas; `Sigma_crit_CR` and `lambda_spin` for L_gamma). Fitting naively transfers the error of those constants into the wind and CR parameters, with amplification factors of 2–5 (§2).
2. **A third of the halo grid (1e10 and 3e10 Msun, M_star ≈ 10^6.6–10^7.5) has essentially no like-for-like data**, and the model is on a UV-background cliff there (logarithmic derivatives of 10–20, f_gas = 10^-2.5 at 1e10). With the ratio approach these two halos would dominate chi² (§3.1).
3. **The MZR normalisation must not be fitted** (yield, abundance scale and aperture are jointly uncertain by ≥ 0.3 dex and the model's high-mass plateau is fixed at y/(1−R) by construction). Only its shape over M_star = 10^8–10^10.3 is usable, and the report's dwarf extension uses the sample the source paper itself calls biased (§4.2).
4. **f_gas and the main sequence are one constraint, not two, unless the depletion time is freed**: in the code sSFR ≡ f_gas / t_dep(v_vir). The SFR itself is independent of t_dep (supply-limited); f_gas is proportional to it. So f_gas calibrates t_dep; the sSFR is what constrains the winds (§4.1, §4.3).
5. **The L_gamma–SFR power laws are the wrong comparison for this model.** They are set by starbursts and AGN hosts; the only like-for-like objects are the Local Group galaxies, which have a roughly constant L_gamma/SFR. And L_gamma does not constrain `eta_CR` separately from `Sigma_crit_CR`·`lambda_spin`² (§4.4).
6. **The synthesised CGM targets (log M_CGM = 11.0 ± 0.4, log Z_CGM = −0.5 ± 0.3) are not defensible as fit targets**; keep them as a range check (§4.5).
7. **The SMHM anchor itself has an uncorrected halo-mass-definition offset** (≈ +0.13 dex in M_star for dwarfs) and is an extrapolation below the simulation's resolution at 1e10 Msun (§3.2).
8. Revised order (§6): fix the anchor and grid → progenitor SMHM at z > 0 → sSFR → f_gas with t_dep free → MZR shape with yield free → Local Group L_gamma/SFR with the loss surface density free. Everything else is a sanity check.

---

## 1. What the model quantities are (as coded)

- `M_star` = ∫(1 − f_rec) SFR dt, f_rec = 0.4, in situ only, one smooth accretion history per halo. [code physics.py:458, parameters.py:25]
- `SFR` = M_ISM / t_dep, instantaneous. In `fire2`, t_dep = 10^0.46 Gyr (v_vir/125 km/s)^(−3+2.4 log(1+z)) (1+z)^−0.7 × `fire_tdep_scale`: a function of halo virial velocity only. [code fire2.py:111, 176, 273] In the Carr-type models t_dep = norm · M_star^−0.37 (1+z)^−1.5. [code physics.py:126-130]
- `f_gas` = M_ISM/M_star; M_ISM is everything that has cooled and not formed stars or been ejected. No HI/H2/ionised split, no radial extent limit. [code fit.py:72]
- `Z_ISM` = M_Z_ISM/M_ISM / 0.0134; one yield `y_SN` per unit mass of stars *formed* (0.02 in `fire2`, 0.033 in `hybrid`/`turb*`), instantaneous; (1 − f_rec) Z_ISM locked in stars; winds carry Z_ISM. [code physics.py:440-443, fire2.py:238-240, parameters.py:135-137]
- `M_CGM`, `T_CGM`, `Z_CGM`: one phase between 0.1 r_vir and r_vir, with r_vir = r_200c (Delta_vir = 200 × critical, H0 = 70). [code parameters.py:19-21, physics.py:63-64, constants.py]
- `L_gamma` = GAMMA_SHARE · f_cal · eta_CR · E_SN · SFR with GAMMA_SHARE = (1/3)/(1 + 0.28·0.875) = 0.268, f_cal = Σ_gas/(Σ_gas + Sigma_crit_CR), Σ_gas = 0.5 M_ISM/(π r_half²), r_half = 1.678 · j_ISM/(2 V_vir). It is the *bolometric* pion-decay luminosity of in-galaxy losses, not a 0.1–100 GeV band luminosity. [code physics.py:153-168, 245-272, 414-417; fire2.py:216-219]
- `r_disc` = gas half-mass radius ∝ `lambda_spin`; used only for Σ_gas. [code physics.py:268; README "Only the cosmic-ray losses use it so far"]
- `M_BH` = ∫ f_BH · S(M_halo) · Mdot_cool (1 − eps_r): linear in `f_BH`, zero by default. [code physics.py:310-315, parameters.py:114]
- `Target` has a single `sigma` per relation, no per-point errors, priors, limits or correlated terms; residuals are uncapped; the returned covariance is (JᵀJ)⁻¹ and "ignores model error and any parameter held fixed". [code fit.py:81-94, 118-130, 156-158]

State of the model the report wants to fit (README "fit 2": `fire2` + CR, wind speed ×1.05, mass loading ×1.63, eta_CR = 0.5) [run]:

| log M_h | log M_star (B19) | log f_gas | Z_ISM/Z_sun | log SFR | t_dep [Gyr] | log M_CGM (f_CGM) | Z_CGM | T_CGM [K] | r_disc [kpc] | Σ_gas [Msun/pc²] | L_γ/SFR [erg/s per Msun/yr] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10.00 | 6.71 (6.58) | −2.46 | 0.018 | −7.02 | 187 | 7.78 (0.04) | 0.010 | 4e4 | 1.8 | 0.00 | 1.7e35 |
| 10.48 | 7.43 (7.52) | +0.19 | 0.077 | −3.17 | 62 | 8.12 (0.03) | 0.046 | 1e5 | 2.6 | 1.0 | 2.0e38 |
| 11.00 | 8.48 (8.55) | +0.01 | 0.26 | −1.79 | 19 | 8.78 (0.04) | 0.14 | 2e5 | 3.8 | 3.4 | 6.6e38 |
| 11.48 | 9.39 (9.47) | −0.38 | 0.69 | −0.78 | 6.2 | 9.43 (0.06) | 0.29 | 4e5 | 5.4 | 5.7 | 1.1e39 |
| 12.00 | 10.29 (10.34) | −0.76 | 1.65 | +0.26 | 1.9 | 10.04 (0.07) | 0.54 | 7e5 | 8.1 | 8.4 | 1.6e39 |
| 12.48 | 11.02 (10.78) | −1.19 | 2.89 | +1.04 | 0.62 | 10.56 (0.08) | 0.88 | 1.3e6 | 11.9 | 7.7 | 1.5e39 |

---

## 2. Is each constraint informative for the free parameters? (measured sensitivities)

Logarithmic derivatives d log(observable)/d log(parameter) at the README fit-2 point, one-sided steps of 0.05 dex, for halos 3e10 / 1e11 / 3e11 / 1e12 / 3e12 Msun [run, `crit_tools/jac.py`]. The 1e10 halo is omitted from the table: its derivatives are 10–20 (see §3.1).

| observable | wind speed `fire_vB_scale` | mass loading `fire_eta_M_scale` | `fire_tdep_scale` | yield `y_SN` | return `f_rec` | `eta_CR` | `Sigma_crit_CR` | `lambda_spin` | `kappa_CR` |
|---|---|---|---|---|---|---|---|---|---|
| M_star | −0.6/−1.3/−1.9/−1.7/−1.2 | −0.9/−0.8/−0.8/−0.6/−0.4 | ≈ 0 (−0.03…−0.08) | +0.1…+0.4 | −0.7…−0.3 | −0.1…−0.3 | 0 | 0 | +0.02…+0.08 |
| f_gas | −1.2/−0.8/+0.3/+1.1/+0.9 | +0.1…+0.3 | **+1.1** | ±0.2 | **+0.75** | −0.15…−0.26 | 0 | 0 | ≤ 0.1 |
| SFR | −1.7/−2.1/−1.6/−0.7/−0.3 | −0.7/−0.7/−0.6/−0.3/−0.1 | **≈ 0** (+0.02…+0.10) | +0.1…+0.4 | 0…+0.5 | −0.4…−0.5 | 0 | 0 | ≤ 0.2 |
| Z_ISM | −0.2/−0.7/−0.8/−0.4/−0.1 | −0.6/−0.7/−0.6/−0.4/−0.15 | −0.1 | **+0.8…+1.0** | 0…+0.5 | −0.03…−0.10 | 0 | 0 | ≤ 0.04 |
| L_gamma | −3.5/−4.2/−3.3/−1.3/−0.6 | −1.5/−1.5/−1.4/−0.7/−0.2 | **+1.1…+1.25** | +0.1…+0.7 | 0…+1.0 | **+0.25/+0.07/−0.03/+0.09/+0.15** | **−1.0** | **−2.0** | +0.03…+0.36 |
| M_CGM | −0.5/+0.4/+0.6/+0.5/+0.4 | +0.1…+0.3 | ≈ 0 | −0.04…−0.2 | 0 | −0.06…−0.14 | 0 | 0 | ≤ 0.07 |
| r_disc | 0 | 0 | −0.05 | 0 | 0 | 0 | 0 | **+1.0** | 0 |

Consequences [J, from the table]:

- **MZR.** The ratio "Z_ISM over the relation at the model's M_star" responds to the mass loading with ≈ −0.4 (after subtracting 0.28 × d log M_star), to the wind speed with −0.1…−0.3, and to the yield with +0.8…+0.95. So the yield enters twice as strongly as the mass loading, with opposite sign: an error of 0.2 dex in y_SN is absorbed as ≈ 0.4 dex in mass loading; 0.3 dex ↔ ≈ 0.7 dex (a factor 5). The published range of IMF-averaged net yields is at least that wide ([R] Vincenzo+16: a factor 2–3 between Kroupa-like and Chabrier IMFs and with the upper mass cut). The repository itself uses two different values, 0.02 and 0.033 [code parameters.py:135-137]. The report's claim that Z_ISM is "nearly independent of wind energy" is roughly right at 3e10 and 3e12 but not at 1e11–3e11 (−0.7…−0.8), because re-accreted CGM metals matter (Z_CGM/Z_ISM = 0.3–0.6 [run]).
- **f_gas.** The ratio responds to t_dep with +1.1 and to f_rec with +0.5…+0.65; to the mass loading with ≈ 0; to the wind speed with −1.25/−1.0/−0.9/−0.4/−0.15. So the report is right that f_gas feels wind energy, not mass loading — but only with t_dep held fixed, and t_dep is a FIRE-2 simulation fit (or Carr's empirical law), not calibrated on the data being fitted. A factor 2 error in the t_dep law is absorbed as 0.3–0.8 dex in wind speed, which then moves M_star by 0.4–1.5 dex and has to be bought back with the mass loading. `docs/missing_physics.md` l.217 already records that in Carr+23 "the gas-fraction relation is set almost entirely by that choice".
- **SFR / main sequence.** d log SFR / d log t_dep ≈ 0: the SFR is supply-limited, as in any regulator. The sSFR ratio responds to the wind speed (−1.3/−1.2/−0.3/+0.5) and hardly to the mass loading (≈ −0.1). So the sSFR is the cleaner handle on the wind-speed/mass-loading degeneracy: it compares late with integrated star formation without passing through t_dep. The report ranks it fourth as "less new information"; the Jacobian says it carries the wind information that the report attributes to f_gas.
- **L_gamma.** In all fitted halos Σ_gas = 1–8 Msun/pc² against Sigma_crit_CR = 215 Msun/pc², so f_cal = 0.5–4% and the model is entirely in the linear regime L_gamma ∝ eta_CR · SFR · M_ISM / (lambda_spin² r_vir² Sigma_crit_CR) [run + code]. Hence exact slopes −1 in Sigma_crit_CR and −2 in lambda_spin. The response to eta_CR is only +0.07…+0.25 (because at eta_CR = 0.5 CR feedback lowers the SFR and the gas mass); for the ratio to the L–SFR relation it is ≈ +0.6. The same ratio responds to the wind speed with ≈ −1.5 and to t_dep with +1.1. **Gamma rays therefore constrain the product eta_CR/(Sigma_crit_CR · lambda_spin²) times the gas mass, not the injection efficiency.** Sigma_crit_CR is built from κ_ISM = 3e28 cm²/s and H = 1 kpc [code parameters.py:95-99], each uncertain by a factor ≥ 3. The README already shows the symptom: eta_CR runs to its bound of 0.5 and "read this as a shortcoming of the loss model".
- **`kappa_CR`** (the CGM diffusivity) changes L_gamma by ≤ 0.36 and only through feedback on the SFR. No proposed target constrains it. The only quantity that does is P_cr/P_th in dwarfs (−0.4…−0.8), for which there is no measurement (the report is right not to fit it).
- **M_CGM** responds to every wind parameter with |slope| ≤ 0.6. Closing the 1-dex gap between the model (1.1e10 Msun at 1e12 [run]) and the proposed target (1e11) would need a factor ~60 in wind speed. The target can only add a constant pull, not information.
- **r_disc** is ∝ lambda_spin and nothing else: a size target fits lambda_spin.
- **M_BH** is ∝ f_BH [code]; a target fits f_BH (see §4.6).

---

## 3. Cross-cutting issues

### 3.1 The mass range: most of the grid is below the data

Calibrated ranges of the proposed relations against the six grid halos (M_star 10^6.6, 7.5, 8.5, 9.5, 10.3, 10.8):

| relation | calibrated M_star range | grid halos covered |
|---|---|---|
| xGASS total gas, R_mol | ≥ 10^9 [src] | 3 (3e11, 1e12, 3e12) |
| Scholte+24 HI, mass-complete stack | 10^6.8–10^11 [src] | 5–6 |
| Curti+20 MZR | > 10^7.95 [report, src l.575] | 4 |
| Scholte+24 MZR, representative SF sample | 10^7.8–10^10.2 [src main.tex:653-666] | 3 |
| main-sequence fits | 10^8.7–10^11.3 at best (Popesso), ≥ 10^9 for xGASS/z0MGS [report] | 3 |
| M_BH–M_star | ≳ 10^9.5–10^10 | 2 |
| L_gamma (normal galaxies) | SMC to MW | 3 |

At the two lowest halos only the HI stack exists. Evaluating fitted functional forms there is extrapolation, and the choice of form matters at the 1-dex level: at M_star = 10^7.43 the Saintonge & Catinella form extrapolates to log SFR = −1.86 while McGaugh, Schombert & Lelli 2017 (log SFR = 1.04 log M_star − 10.75, fitted on 5e6–7e9 Msun LSB dwarfs, Kroupa IMF) give −3.02 [src crit_mcgaugh17/arxiv_sfms.tex:113, 212, 352, 553]. The model gives −3.17 [run]: "1.3 dex below the main sequence" or "on it", depending on the extrapolation.

The 1e10 halo additionally sits on the UV-suppression cliff: in the fitted model it has f_gas = 10^−2.46 and SFR = 10^−7 Msun/yr [run], and d log f_gas/d log v_B = +10.5, d log L_gamma/d log v_B = +21 [run]. With a ratio target at σ = 0.3 dex its f_gas residual alone is −3.1 dex = 10σ (chi² ≈ 100) [run, `cmp.py`], which would dominate the fit and be "repaired" by wind parameters that have nothing to do with photo-heating. The README also says M_star at 1e10 is converged only to ~30% in start redshift.

Recommendation [J]: restrict every non-SMHM target to halos whose model M_star lies inside the calibrated range (give zero weight outside; do not extrapolate), and move the grid to where data exist (e.g. 3e10, 1e11, 2e11, 4e11, 1e12, 2e12). Treat 1e10 as a prediction to be inspected, not fitted.

### 3.2 The SMHM anchor

- **Halo-mass definition.** Behroozi+19 use peak virial mass with the Bryan & Norman overdensity [src crit_behroozi19/paper.tex:275, 486; repo behroozi19.py:22-25]; the model's M_halo is M_200c [code parameters.py:21]. For NFW with c_200c = 7–13, M_vir/M_200c = 1.14–1.18 (0.056–0.073 dex) at Δ_vir = 102 [my calculation]. The SMHM slope is 1.9–2.0 below 3e11 Msun and 0.9 at 1e12–3e12 (from the report's §0 values). So evaluating Behroozi at the model's M_200c puts the target **0.11–0.14 dex too low in M_star for dwarfs** and 0.06 dex at 3e12. That is not negligible against σ = 0.2 dex and it is a coherent tilt, i.e. it biases the mass dependence of the loadings. Fix: evaluate `behroozi19.Mstar` at 1.15 M_200c (or with a concentration-dependent conversion). The module's docstring mentions the definition difference but only quantifies peak-vs-current ("a few %").
- **Resolution.** Bolshoi-Planck has a particle mass of 1.6e8/h Msun [src paper.tex:170], i.e. 2.4e8 Msun: a 1e10 Msun halo has ≈ 42 particles and 3e10 has ≈ 130. The SMHM at 1e10 is an extrapolation of the fitted form (and of the SMF data). σ = 0.2 dex there is not defensible; use ≥ 0.4–0.5 dex or drop the point.
- **"True" versus observed stellar masses.** The repo uses the "true intrinsic median" parameters [repo behroozi19.py:5-7]. Behroozi's model has an explicit offset μ = SM_obs − SM_true with a prior of width 0.14 dex at z = 0 [src paper.tex:250, 428-430]. Every observed scaling relation is in *observed* stellar masses. So there is a ≥ 0.14 dex common-mode uncertainty between the anchor and all M_star-based relations, on top of the usual 0.1–0.2 dex between stellar-mass catalogues (Scholte's CIGALE masses are 0.06 dex above GSWLC [report §1.2]).
- **Population.** The repo uses the all-galaxy relation (centrals + satellites, star-forming + quenched). For centrals at z = 0 the difference is small [J, src l.521-523 discuss it qualitatively], but at 3e12 Msun the median central is frequently quenched, so the main-sequence, gas and gamma-ray relations of star-forming galaxies do not describe "the" galaxy of that halo. Behroozi state most mass forms in situ for M_h ≤ 1e12 [src l.928]; at 3e12 ex-situ mass is no longer negligible and the model (in situ only) already overshoots (11.02 vs 10.78) [run].
- IMF (Chabrier) and h = 0.678 are verified [src l.136]; the h difference from the samples' h = 0.7 is 0.03 dex in luminosity-based masses, negligible.

### 3.3 The "ratio at the model's own M_star" approach

Sound in principle and better than fixed values at the Behroozi M_star [J]: the model galaxy is compared with observed galaxies of its own stellar mass, and fit.py differentiates through M_star. It is not double counting of *data* with the SMHM target. But four things go wrong if done naively:

1. **Common-mode errors treated as independent.** Each relation's dominant uncertainty is a calibration/definition offset shared by all halo masses (abundance scale, H2 and helium, stack statistic, t_dep law, stellar-mass scale). `Target` gives every point the same independent σ [code fit.py:88, 128]. With N points the fit believes the normalisation to σ/√N: for the proposed MZR (σ = 0.1 dex, 4–6 points) that is 0.04–0.05 dex, against a real systematic of ≥ 0.25 dex. The report's "plus a 0.15 dex calibration floor" cannot be expressed with the current class, and added in quadrature per point it would still average down. Defensible implementations: (a) a free offset (nuisance) parameter per relation with a Gaussian prior of the systematic width, implemented as one extra pseudo-residual; or (b) the crude but safe σ_point² = σ_int² + N σ_sys².
2. **M_star-scale error leaks into every ratio with the relation's slope.** A 0.15–0.2 dex stellar-mass systematic (§3.2) is 0.13–0.17 dex in f_gas above 10^9 (slope −0.85), 0.05 dex in Z, 0.05–0.15 dex in sSFR, 0.2–0.3 dex in M_BH (slope 1–1.6). These are coherent across targets, so the targets' residuals are correlated with each other and with the SMHM residual.
3. **Which σ?** The model predicts one galaxy per halo, to be read as the median galaxy. The right σ is then the uncertainty of the *median relation* plus model inadequacy, not the population scatter and not the error on the mean. The report mixes them (0.3 dex "scatter" for f_gas, 0.07–0.1 for the MZR). Population scatter matters only through mean-versus-median conversions (item 4). In practice the systematic floors below are all larger than the errors on the medians, so the σ's are systematic floors and the (JᵀJ)⁻¹ covariance will be over-confident; check that reduced chi² ≈ 1 and inflate otherwise.
4. **Mean, median, log-of-mean, limits.** xGASS tabulates weighted means of the log with non-detections set to their upper limits, and medians [src xgass.tex:674-680]; the interquartile range of log f_HI at fixed M_star is 0.96 dex [src xgass.tex:684-687], i.e. σ ≈ 0.7 dex if Gaussian — much larger than the "0.4–0.5 dex" the report guessed. For a lognormal of that width the log of the mean is 0.56 dex above the median; the distribution is in fact bimodal (star-forming plus gas-poor), so the offset depends on the quenched fraction. Scholte+24 do **not** mean-stack: they take the weighted *median* of the channel luminosities [src main.tex:315, 322]. The report's caveat "(i) stacking gives the log of the mean" is therefore wrong for this dataset; a median stack of mostly undetected spectra lies between the population median and mean ([R] White+07), which is an irreducible ≈ 0.1–0.2 dex ambiguity rather than a known +0.18 dex correction.

### 3.4 IMF, H0, solar scale

- IMF: Chabrier in Behroozi, xGASS, Scholte, Bradford, Curti, Lange, Kornecki; Kroupa elsewhere. Kroupa–Chabrier is 0.03 dex: negligible, agreed. The model's own constants are Chabrier-consistent (f_rec = 0.4, one SN per 100 Msun).
- Ackermann's 1.7e-10 × 0.79 conversion is already in fit.py:35.
- H0: all 0.70 except Behroozi (0.678) and Guo+20 (h⁻¹ units); the report's flag that M_HI should scale as h⁻² in Guo+20 stands (0.17 dex ambiguity) and should be resolved before any use.
- Solar: 12 + log(O/H) = 8.69 with Z_sun = 0.0134 is consistent (Asplund+09). But see §4.2 for why this does not make O/H a measurement of the model's Z.

---

## 4. Relation by relation

### 4.1 Cold-gas fraction

Like-for-like problems:
- **Population.** xGASS and the Scholte mass-complete sample include satellites and quenched galaxies. Scholte's "representative SF" column removes only Hα non-detections (9% below 10^9, 15% above) [src main.tex:434] and is 0.05–0.2 dex higher than the mass-complete one. Isolated dwarfs (Bradford+15; fitted to HI detections only) are a further 0.2–0.4 dex higher at 10^7–10^8 [report §1.3]. For a central-halo model the right population is star-forming centrals, bracketed by "representative SF" (below) and Bradford (above): a 0.2–0.3 dex bracket at M_star < 10^9.
- **Statistic.** See §3.3 item 4.
- **What is counted.** HI only → × 1.33–1.4 (He) × (1 + R_mol). R_mol is measured only above 10^9; below, CO-dark H2 is unknown (0 to +0.1 dex [J]). Arecibo's beam is 50–250 kpc at these distances [src main.tex:309], so the stack is the total HI including gas far outside the star-forming disc, and confused neighbours. The model's single M_ISM, with SFR = M_ISM/t_dep, has no "inert outer HI" reservoir — `docs/missing_physics.md` l.233 lists "an outer HI disc reservoir" as missing. This is the main definitional mismatch: the observed f_gas of dwarfs is dominated by gas that is not forming stars on any relevant timescale, and the model can match it only through a long global t_dep.
- **Degeneracy.** In the code sSFR = f_gas / t_dep exactly, with t_dep a fixed function of v_vir (`fire2`) or M_star (Carr). The implied observed depletion time, (1.36 M_HI(1+R_mol))/SFR_MS, is 3–8 Gyr over M_star = 10^8.5–10^11 [`cmp.py`], against the model's 19, 6.2, 1.9, 0.62 Gyr at the corresponding halos [run]: too long by a factor ≈ 2 at 1e11 and too short by a factor ≈ 4–5 at 3e12. FIRE's t_dep ∝ v^−3 is much steeper than the data imply. A naive joint fit of f_gas and the main sequence with t_dep fixed therefore asks for two incompatible things; a fit of f_gas alone converts the t_dep-law error into wind speed (§2).

Verdict: **fit with corrections.** Free `fire_tdep_scale` (or the Carr t_dep parameters) whenever f_gas is a target, and read the result as a calibration of t_dep, not of winds. One scale factor cannot fix the slope mismatch, so expect ±0.3 dex residuals at the ends unless a slope multiplier is added to `fire2`. Use the Scholte representative-SF binned values × 1.36 × (1 + R_mol) for 10^7.5 ≤ M_star ≤ 10^10.5, cross-checked with xGASS medians above 10^9. Error budget [J]: stack statistic 0.15, population (centrals vs all) 0.15, H2/He 0.05–0.1, stellar-mass scale × slope 0.03 (dwarfs) to 0.15 (L*), added in quadrature ≈ **0.25 dex at 10^7.5–10^9, 0.3 dex above, treated as common-mode**. Do not use Maddox+15 or Huang+12 (HI-selected; agreed with the report). Do not use the Guo+20 central HI–halo relation as a target: the authors themselves say the central stacks "can be deemed as upper limits of the total HI mass content" because of confusion (0.1–0.3 dex) [src data_guo20/main.tex:172-176], halo masses carry 0.2 dex errors [src l.178], and the h-scaling is unresolved. It is usable as a one-sided check at 3e11–3e12.

### 4.2 Gas-phase mass–metallicity relation (the report's first priority)

Like-for-like problems:
- **Normalisation is unconstrained on the model side.** With no outflow the model's ISM metallicity tends to y/(1 − f_rec) = 0.033 = 2.5 Z_sun for `fire2` (plus re-accreted CGM metals) [J from code]; the run gives 1.65 and 2.9 Z_sun at 1e12 and 3e12 against an observed plateau of 1.27 Z_sun [src Curti fmr_new_paper.tex:457]. The model is 0.15–0.36 dex high at the top and 0.25–0.5 dex low at M_star < 10^8.5, i.e. too steep by ≈ 0.9 dex over 3.6 dex in M_star [`cmp.py`]. At 1e12–3e12 the sensitivity to mass loading is only −0.15…−0.4, so the fit cannot remove the overshoot with winds; with σ = 0.1 dex it becomes a 2–4σ residual per point that drags the other targets.
- **Normalisation is unconstrained on the data side.** Direct-method versus photoionisation-model calibrations differ by 0.25–0.35 dex (the report's own Tremonti comparison); the three dwarf relations in the report differ by 0.3 dex at 10^8; Scholte's strong-line scale agrees with direct abundances with 0.3 dex scatter [report §2.3]. Oxygen depletion onto dust (≈ 0.1 dex [R]) and temperature-fluctuation biases of the direct method (up to ≈ 0.2 dex [R]) go the same way (true O/H higher).
- **O/H is not Z.** The conversion Z/Z_sun = 10^(12+log(O/H)−8.69) assumes a solar abundance pattern. The model's single instantaneous yield is physically an oxygen-like (core-collapse) yield, so the cleanest reading is "model Z tracks oxygen", with the O share of the yield absorbed into y_SN. That is a pure normalisation choice — one more reason the normalisation carries no information. (Instantaneous recycling is adequate for oxygen; it would not be for iron.)
- **Aperture and weighting.** SDSS 3″ fibres (Curti require ≥ 10% covering fraction [src l.187-189]) and DESI 1.5″ fibres sample central, SFR-weighted HII regions. The model's Z_ISM is mass-weighted over all cold gas including the extended HI. With typical gradients the observed value should exceed the model's definition by ≈ 0.1–0.2 dex in L* discs [J], making the high-mass overshoot worse, not better.
- **Selection at the dwarf end.** The report recommends "Scholte+24 (same form) down to 10^6.5". That fit is to the *emission-line flux-limited* sample [src main.tex:347-348]. Scholte+24 state that the mass-complete, representative star-forming stacks give "a significantly shallower slope of the MZR at masses < 10^9" because the flux-limited sample is biased to high-SFR, gas-rich, metal-poor galaxies [src main.tex:434, 437, 509]. Their representative table reads 12 + log(O/H) = 8.37 at 10^7.8 and 8.40 at 10^8.0 [src main.tex:653-655], against ≈ 8.20 and 8.25 from the flux-limited bins the report tabulates: a 0.15–0.17 dex bias at 10^7.8 that grows downward, and the representative table stops at 10^7.8. Curti is valid only above 10^7.95. **There is no representative gas-phase MZR below M_star ≈ 10^7.8**, i.e. for the 1e10 and 3e10 halos.
- **Informative for what?** §2: the yield enters twice as strongly as the mass loading. With only scale factors free in `fire2`, the *slope* of the MZR tests FIRE's fixed eta_M ∝ v^−3.7; it cannot be fitted by `fire_eta_M_scale`.

Verdict: **fit the shape only, with corrections.** (i) Free `y_SN` with a log-normal prior of 0.3 dex (or an equivalent free offset); never hold it fixed when Z is a target. (ii) Use M_star = 10^8–10^10.3 only: Curti+20 (median, star-forming, Chabrier) and the Scholte representative-SF table as a cross-check; nothing below 10^7.8; drop the 3e12 halo (AGN contamination above 10^10.3 in the stacks [src main.tex:434], likely-quenched central, model overshoots M_star). (iii) σ per point **0.15 dex** (shape differences between Curti, Andrews & Martini and Scholte representative over this range are ≈ 0.1 dex; aperture/weighting 0.1), with the common-mode ±0.3 dex carried by the y_SN prior. (iv) Expect the fit to say that the model's MZR is too steep; that is a finding about eta_M(v) and metal recycling, and needs a slope parameter to act on. The report's σ = 0.1 dex "above 10^9" with a fixed yield would produce confident, wrong mass loadings.

### 4.3 Star-forming main sequence

- Like-for-like in quantity: instantaneous SFR of a smooth model versus Hα/UV+IR averages over 10–100 Myr is fine [J]. Like-for-like in population only where the halo's central is normally star-forming: not at 3e12.
- The relations agree to ≈ 0.1 dex over 10^9–10^10.5 (the report's computed table); below 10^8.5 they are extrapolations that differ by 1 dex (§3.1).
- Behroozi's SMHM was itself fitted to specific SFRs and cosmic SFRs [src crit_behroozi19/paper.tex:181], so the main sequence and the SMHM are not fully independent; and the model's sSFR is tied to how recently M_star was built. This is a mild double use of information, acceptable [J].
- Information content: high for the wind speed, ≈ none for t_dep (§2).

Verdict: **fit as a ratio, moved up to second place.** Saintonge & Catinella 2022 or xGASS form, only for model M_star in 10^8.7–10^10.6 (halos ≈ 1e11–1e12), σ = **0.25 dex** (0.1 calibration spread, 0.1–0.15 stellar-mass scale and SFR-tracer systematics, 0.15 for a single smooth history standing in for the median), common-mode. Below 10^8.7 use the McGaugh+17 and extrapolated-SC22 lines as a bracket for inspection only. Fit it *together with* f_gas only if t_dep is free.

### 4.4 Gamma rays (the report's third priority)

- **Sample.** Ackermann+12 selected from the HCN survey, i.e. dense-gas-rich, IR-bright galaxies [src data_ackermann12/sec_candidate_selection.tex:8-21]; the detections that set slope and normalisation are starbursts and Seyferts (M82, NGC 253, NGC 4945, NGC 1068, Arp 220, Circinus). Their central gas surface densities are hundreds to thousands of Msun/pc² over sub-kpc regions [R]. The model's halos have Σ_gas ≤ 8–20 Msun/pc² averaged over a 4–12 kpc half-mass radius [run] and no burst mode. The power laws describe a population the model does not contain. Ackermann+12 themselves conclude the starbursts "have substantially higher calorimetric efficiencies relative to the Milky Way" [src subsec_cr.tex:456-459].
- **The like-for-like objects** are the Local Group galaxies. With SFRs from non-IR tracers (Kornecki+20 values as transcribed in the report) log(L_γ/SFR) = 38.67 (SMC), 38.47 (LMC), 38.84 (M33), 38.80 (M31), 38.63 (MW): mean 38.68, rms 0.15 dex, **no trend with SFR over a factor 70** [`cmp.py`]. Against these the Ackermann relation as coded is high by 0.2–0.55 dex [`cmp.py`], which is what the report found; the consequence is not "use a steeper power law" (Kornecki's m = 1.35–1.43 is again set by the starbursts) but "fit the normal galaxies directly".
- **Pion-only versus total.** The observed luminosities include inverse Compton, bremsstrahlung and discrete sources. For the Milky Way, Strong+10's table gives pion-decay 4.8–6.75 out of 6.7–10.3 ×10^38 erg/s in 0.1–100 GeV, i.e. 64–76% [src data_strong10/ms.tex:632-633]; Ackermann+12 quote leptonic 30–40% [src subsec_cr.tex:55-58]. So the MW pion-decay L_γ/SFR is ≈ 10^38.45–10^38.5, i.e. 0.65–0.75 dex below the relation in fit.py at the MW's SFR — not the 0.4–0.5 dex the report states for the total. In the LMC and M31 discrete or non-disc sources are important ([R]: pulsars in 30 Dor; M31's emission is concentrated in the bulge and does not follow the gas), so M31 should not be used as a CR calorimetry datum at all.
- **Band.** The model's L_gamma is the bolometric pion-decay luminosity of all injected CR energy [code physics.py:157-159]; the data are 0.1–100 GeV (0.1–800 GeV in Ajello+20). For proton spectra with index 2.2–2.7 roughly 70–90% of the pion-decay photon energy is in band [J, not computed], a −0.05 to −0.15 dex model-side correction that partly cancels the pion-share correction on the data side. Net uncertainty of the comparison ≈ ±0.2 dex.
- **SFR tracer.** Agreed with the report: IR-based SFRs under-estimate dwarfs; the model's SFR is a true SFR, so use non-IR SFRs.
- **What it constrains.** §2: eta_CR/(Sigma_crit_CR lambda_spin²) × gas mass. With the pion-only MW value and the model's f_cal ≈ 3–4% at 1e12 (which matches the ≈ 2.5–3% implied by Strong+10's CR power, 6–7e40 erg/s [src ms.tex:613-614], and pion luminosity [J]), the implied eta_CR is ≈ 0.1–0.15 — the canonical value — whereas the Ackermann power law forces it to the 0.5 bound [README]. This alone removes the README's "eta_CR at its upper bound" problem. Note also that the model's L_γ/SFR *rises* with halo mass (2e38 → 1.6e39 [run]) because Σ_gas does, while the Local Group values are flat: the trend tests the Σ_gas-based loss model (and the use of the whole HI disc's mean surface density rather than the star-forming region's), not the injection efficiency.

Verdict: **replace the built-in power-law target.** Fit log(L_γ,pion/SFR) = **38.5 ± 0.3** [erg/s per Msun/yr] for halos ≈ 1e11–1e12 (SMC/LMC/M33 to MW), built from SMC, LMC, M33 and MW (drop M31), total values lowered by 0.15 ± 0.1 dex for the non-pion share; the ±0.3 covers the rms (0.15), the pion share (0.1), the band mismatch (0.1) and distance/SFR errors, and is common-mode. Free `Sigma_crit_CR` (prior: a factor 3) with `eta_CR` fixed at 0.1, or free both and report only the product. Keep the Ackermann/Ajello/Kornecki power laws as an *upper envelope* check (the model must not exceed them) and do not apply any of them to M_h = 3e12. No gamma-ray target constrains `kappa_CR`.

### 4.5 CGM (the report's synthesised targets)

- **M_CGM = 10^11.0 ± 0.4 at 1–2e12.** The inputs are not measurements of one quantity: (i) cool-phase masses from photoionisation modelling, where the same COS-Halos data give (9.2 ± 4.3)e10 (Prochaska+17, to 160 kpc, "appears … converged although this should be confirmed" [src coshalos_patchup_astroph.tex:1471-1477], with a minimum 0.3 dex systematic on metallicities from the modelling [src l.680]) or 1.3e10 (Stern+16, quoted in the report) — a factor 7; (ii) an SZ stack whose mass is ∝ 1/T with T = 3e6 K *assumed* ("hope that future work will lead to a more accurate treatment"), for M_h ≈ 2e12 from abundance matching, inside 250 kpc [src data_bregman22 l.582-588]; (iii) MW hot-halo masses that assume Z = 0.3 Z_sun and a β-profile extrapolated to 250 kpc; (iv) a model (Faerman+17). The radii (160–250 kpc) differ from the model's r_200c = 206 kpc at 1e12 (BN98 r_vir is 1.31× larger [my calculation]). The report itself says "do not add them blindly" and then picks a centre that is essentially cool (Prochaska) + hot (SZ). An honest range for M_h = 1e12 is 2e10–1.5e11 Msun [J], i.e. flat in log over 0.9 dex, not a Gaussian at 11.0.
- **Single phase.** The model holds all CGM gas at one temperature (7e5 K at 1e12 [run]) and cools it as n²Λ(T). Observationally a large share is 10^4 K gas in photoionisation equilibrium that does not cool further. Forcing the model to hold 1e11 Msun in its one phase would drive a cooling flow that real halos do not have; the fit would compensate with wind energy. This is a structural mismatch, not a calibration issue.
- **Sensitivity.** §2: the target cannot be met by the wind parameters (|slope| ≤ 0.6; the gap is 1 dex). In `fire2` the CGM mass is governed mainly by the prescribed preventive factor f_prev and the venting closure, which are fixed [code fire2.py:117, 185, 207-211].
- **Z_CGM = −0.5 ± 0.3.** The median is of cool, low-ion absorbers with a spread of more than a dex, anti-correlated with N_HI [report §5]; the hot-phase value is assumed, not measured. The model gives mass-weighted 0.54 Z_sun at 1e12 [run], inside the band, and inherits the full yield degeneracy (d log Z_CGM/d log y = 0.7–0.9 [run]). Uninformative.
- **T_CGM.** Agreed with the report: not a target.

Verdict: **sanity check only**, as bounds: 2e10 ≲ M_CGM ≲ 1.5e11 Msun and 0.1 ≲ Z_CGM/Z_sun ≲ 1 at M_h = 1–2e12. The model's 1.1e10 (f_CGM = 0.07) falls below the lower bound, which is worth reporting as a model deficiency; it is not something to hand to the optimiser. If a CGM constraint is wanted in the fit, a one-sided penalty on the lower bound with σ = 0.3 dex is the most that is defensible.

### 4.6 Black-hole mass

- Off by default (`f_BH = 0`); when on, M_BH ∝ f_BH, and only halos ≳ 1e12 grow one (switch at `M_halo_BH`) [code physics.py:310-311]. On the grid that is two points.
- The candidate relations differ by more than their scatter at fixed total M_star: at 10^10.5, broad-line AGN (Reines & Volonteri) 6.92, late types with limits (Greene+20) 6.74, all with limits 7.47, bulge relation applied to total mass (Kormendy & Ho) 8.11 [report §4]. At 3e12 the central is as likely early as late type, where the Greene relations differ by ≈ 1.1 dex. AGN-selected samples carry virial-mass and selection systematics of ≈ 0.3–0.5 dex ([src] RV15 adopt 0.5 dex measurement errors per the report). Upper limits must stay limits (use the "with limits" fits).
- No seed, no Eddington limit, no mergers: the model's M_BH is an accreted-mass integral, comparable at best to the late-type relation at 1e12.
- Useful side effect [J]: M_BH ∝ f_BH while AGN heating ∝ eps_AGN · f_BH. The README's SMHM-driven f_BH = 1.8e-4 implies M_BH ≈ 1e6 Msun at 1e12 (7e6 for f_BH = 1e-3), below every relation. So an M_BH prior does carry information — on eps_AGN, provided eps_AGN is freed. With eps_AGN fixed it simply fights the SMHM target.

Verdict: **prior, not target**: log M_BH = 6.7 ± 0.7 at the 1e12 halo only (Greene+20 late type with limits; the MW's 4e6 Msun is inside), and only in runs with the black hole on and `eps_AGN` free. Never Kormendy & Ho with total stellar mass.

### 4.7 Disc sizes

- Stellar half-light radii (Shen+03, Lange+15) versus the model's gas half-mass radius is not like-for-like; agreed with the report's low priority. Do not fit.
- The HI size–mass relation (Wang+16) can be compared properly: for the model's exponential disc, D_HI = 2 R_d ln[M_HI/(2π R_d² · 1 Msun/pc²)]. With the fitted model's M_ISM (÷ 1.36, ÷ (1 + R_mol)) and r_disc this gives D_HI = 2.2, 8.8, 15.0, 25.6, 35.5 kpc at 3e10–3e12 against 3.1, 8.6, 14.8, 26.4, 36.2 kpc from Wang+16 [`cmp.py`]. The default `lambda_spin` = 0.035 already passes (within the 0.06 dex rms above 1e11). So the relation is a good **check on lambda_spin**, and worth turning into a prior (σ = 0.1 dex) if lambda_spin is ever freed for the gamma-ray fit. It tells nothing about winds (§2).
- Caveat [J]: the same check shows that the model's Σ_gas is the mean surface density of the whole HI disc. CR losses happen in the star-forming disc, a factor ~2–3 smaller in radius. Sigma_crit_CR therefore absorbs a geometric factor of several.

---

## 5. Missing constraints, and things that should not be fitted

Should be added [J unless tagged]:
1. **SMHM at z > 0 along the main progenitor.** `behroozi19.Mstar(M, z)` already exists in the repo [code behroozi19.py]; `predict` only returns z = 0 [code fit.py:54]. The wind-speed/mass-loading degeneracy is largely a degeneracy in *when* stars form (the two loadings have different redshift scalings in `fire2_fits`), and M_star(z)/M_halo(z) at z = 0.5, 1, 2 addresses it in the same stellar-mass system as the z = 0 anchor, with no new definitional mismatch. Caveats: the median relation at fixed halo mass at redshift z versus the main progenitor of a z = 0 halo (progenitor bias, ≈ 0.1 dex); μ(z) offset prior grows to 0.24 dex [src paper.tex:430]. σ ≈ 0.3 dex.
2. **Average SFR(M_halo, z) from UniverseMachine** rather than an observed main sequence would be self-consistent with the anchor (same IMF, masses, quenched fractions included). Not in the repo; the data release is not on a host reachable from here, so not checked.
3. **Direct outflow measurements** as a loose prior on the mass loading (σ ≈ 0.5 dex): more direct than the MZR and independent of the yield. [R] values of order 0.1–10 with a declining trend in circular velocity (Chisholm+17, McQuinn+19); not downloaded or verified.
4. **Stellar metallicities** (dwarfs: [R] Kirby+13; massive: Gallazzi+05) reach the M_star < 10^8 regime where the gas-phase MZR has no representative data. The model has no stellar metal reservoir yet (`docs/missing_physics.md` l.247) and iron needs delayed SN Ia, so this is future work, not a target now.
5. **Retained-metal budget** ([R] Peeples+14: galaxies retain only ≈ 20–25% of the metals they produced) as a check on eta_Z-type parameters; yield-dependent like the MZR.

Not independent / not worth adding: baryonic Tully–Fisher (it is M_star + M_ISM against a velocity the model does not predict beyond V_vir; duplicates SMHM + f_gas). Quenched fractions cannot be predicted by one deterministic galaxy per halo, but they decide where the star-forming relations stop applying (≈ 2e12).

Should **not** be fitted at all: T_CGM; P_cr/P_th (no data; agreed); HI-selected ALFALFA medians (Maddox, Huang); Tremonti+04 normalisation; M_BH–M_bulge with total stellar mass; stellar half-light radii; the Ackermann/Ajello/Kornecki power laws below SFR ≈ 0.1 Msun/yr or at 3e12; any relation at the 1e10 halo; Guo+20 central HI as a two-sided target; the synthesised M_CGM and Z_CGM values.

---

## 6. Revised recommendation

Free parameters must grow with the targets; otherwise each new target is absorbed by the wrong parameter (§2). Proposed order, each step adding its own nuisance parameter:

| step | target | halos (model M_star range) | σ (dex) and its nature | extra free / prior | what it constrains |
|---|---|---|---|---|---|
| 0 | Fix the anchor: Behroozi at 1.15 × M_200c; SMHM σ = 0.2 at 3e10–1e12, 0.3 at 2–3e12, ≥ 0.45 at 1e10; re-grid to 3e10–2e12; per-point σ and a common-mode term in `Target` | all | — | — | removes a 0.06–0.14 dex tilt; stops 1e10 dominating |
| 1 | SMHM along the progenitor at z = 0.5, 1, 2 | 1e11–2e12 at z = 0 | 0.3, common-mode per redshift | none | timing of star formation → wind speed vs mass loading |
| 2 | sSFR over the main sequence (SC22 or xGASS form) | 10^8.7–10^10.6 | 0.25, common-mode | none | late vs integrated star formation → wind speed |
| 3 | f_gas over Scholte representative-SF × 1.36 × (1 + R_mol), xGASS medians as cross-check | 10^7.5–10^10.5 | 0.25 (dwarfs) to 0.3 (L*), common-mode | `fire_tdep_scale` free (ideally also a slope) | the depletion time; not winds |
| 4 | MZR shape (Curti+20; Scholte representative table as cross-check) | 10^8–10^10.3 | 0.15 per point | `y_SN` free, prior 0.3 dex | mass dependence of the mass loading and metal recycling |
| 5 | log(L_γ,pion/SFR) = 38.5 from SMC, LMC, M33, MW | 1e11–1e12 | 0.3, common-mode | `Sigma_crit_CR` free (prior ×3), `eta_CR` = 0.1 or product only | in-galaxy loss model; eta_CR only as a product |
| check | M_CGM in 2e10–1.5e11, Z_CGM in 0.1–1 Z_sun at 1–2e12; Wang+16 D_HI; M_BH = 10^6.7±0.7 at 1e12 (BH runs, `eps_AGN` free); power-law L_γ relations as upper envelope; Guo+20 as upper limit | — | not in chi² | — | — |

Why this order rather than the report's (MZR → f_gas → gamma → MS → CGM) [J]:
- Steps 1–2 use quantities the model predicts without any fixed conversion constant, live in the anchor's own stellar-mass system, and have the largest measured leverage on the degenerate wind pair. They should come before anything that needs a nuisance parameter.
- f_gas (step 3) comes with its nuisance parameter and is honest about what it calibrates. Together with step 2 it adds one net constraint.
- The MZR drops from first to fourth because its precision is illusory for this model (yield, abundance scale, aperture, selection), its dwarf end has no representative data, and with scale-only wind parameters only its normalisation could be "fitted" — the one aspect that carries no information.
- Gamma rays stay, but against normal galaxies and with the loss surface density free.
- CGM numbers are checks. They are also where the fitted `fire2` model most clearly fails (f_CGM = 0.07), which should be reported rather than optimised away.

Expected outcome, to set expectations: with the error budgets above the fit will not give precise wind parameters. It should (a) show whether the SMHM(z) + sSFR pair breaks the −0.85…−0.95 correlation reported in the README, (b) return a t_dep scale (and probably evidence that FIRE's v^−3 slope is too steep), (c) show that the model MZR is too steep, and (d) return a loss surface density consistent or not with 215 Msun/pc² at eta_CR ≈ 0.1. Report reduced chi² and the nuisance-parameter posteriors alongside; the (JᵀJ)⁻¹ errors are lower bounds.

---

## 7. Points where the report is right, and factual corrections to it

Right: HI-selected samples only as an envelope; Tremonti only for slope; no P_cr/P_th target; IR-based SFRs bias the dwarf end of L_γ–SFR; main sequence should be loosened at 3e12; ratio observables are preferable to fixed values at the Behroozi M_star; BH relations only above 10^9.5; IMF conversions.

Corrections:
1. Scholte+24's HI stack is a weighted **median** stack, not a mean stack [src main.tex:315, 322]; the "+0.18 dex mean-vs-median" correction in §1.2/§9 of the report is not applicable as stated.
2. The xGASS population scatter the report "could not verify" is in the source: interquartile range of log f_HI at fixed M_star = 0.96 dex [src xgass.tex:684-687].
3. The Scholte MZR parameters the report recommends for dwarfs are the emission-line flux-limited fit; the paper's representative-SF table (to 10^7.8 only) is higher by ≈ 0.15–0.17 dex at the low end [src main.tex:347-348, 434, 653-666].
4. Guo+20's central HI masses are upper limits by the authors' own statement [src main.tex:176].
5. The Milky Way's offset from the L_γ–SFR relation is ≈ 0.65–0.75 dex once only pion decay is counted [src data_strong10/ms.tex:632-633], not 0.4–0.5.
6. Behroozi+19 halo masses are verified as Bryan & Norman virial peak masses, Chabrier, h = 0.678 [src crit_behroozi19/paper.tex:136, 275, 486] (the report had these as not verified), and the difference from the model's M_200c is not negligible for the anchor (§3.2).
7. "Z_ISM … nearly independently of wind energy" and "f_gas … less to eta_M" are confirmed only partly by the model's own Jacobian (§2), and both statements omit the dominant dependence on the fixed yield and depletion-time law.

## 8. Limits of this critique

- Sensitivities are one-sided finite differences at a single parameter point (README fit 2, `fire2` + CR), with the bundled z = 0 cooling table only; the README's fits used the full tables. Signs and orders of magnitude should hold; values will shift. The Carr-type models were run once at defaults only (they give M_star 0.4–0.6 dex above Behroozi and Σ_gas up to 240 Msun/pc², so their gamma-ray regime is different: f_cal ≈ 0.2–0.5).
- Items tagged [R] (yield range, depletion and temperature-fluctuation corrections, starburst surface densities, M31/LMC source composition, White+07, outflow loadings, Kirby+13, Peeples+14) are from memory and were not checked against sources.
- The pion-decay in-band fraction was estimated, not computed.
- I did not re-derive any number the report transcribed; where I use them (Local Group L_γ and SFR, relation coefficients) they are taken from the report as given.
