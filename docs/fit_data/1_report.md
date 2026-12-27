# Observational z≈0 scaling relations for fitting the gas-regulator model

All numbers flagged **VERIFIED** were read in the paper's arXiv LaTeX source (file and line quoted). Anything flagged **NOT VERIFIED** is recalled or inferred and must be checked before use. Sources are in `papers/data_<shortname>/`. Values in "computed" tables are my own evaluations of the verified formulae (script: `tools/evalrel.py`).

## 0. Context: what the model spans, and how to attach M_star-based relations

- The repo's Behroozi+19 module gives, at z=0, log M_star = 6.58, 7.52, 8.55, 9.47, 10.34, 10.78 for M_halo = 1e10, 3e10, 1e11, 3e11, 1e12, 3e12 Msun (computed by importing `gas_regulator.behroozi19`, read-only). So the relations must cover **M_star ≈ 10^6.6–10^10.8**; most of the halo-mass grid sits in the dwarf regime, where xGASS (M_star > 10^9) has no data.
- `Target` takes fixed log10 values per halo mass. Nearly every relation below is a function of M_star (or SFR), not M_halo. Two options:
  1. **Ratio observable at the model's own M_star** (recommended; same pattern as `L_gamma_over_relation`): add to `predict` e.g. `f_gas_over_relation = f_gas / f_gas_obs(M_star)`, `Z_ISM_over_MZR`, `SFR_over_MS`, `M_BH_over_relation`, `r_disc_over_relation`, each with target 0.0. This keeps the constraint correct when the model's M_star is off the SMHM, and it is differentiable through M_star.
  2. Fixed values at the Behroozi M_star(M_halo). Only valid when the SMHM target is fitted simultaneously and tightly; otherwise SMHM residuals leak into every other residual (slopes of −0.85 in f_gas and +0.3 in Z make this a real effect).
- The only relation found that is natively a function of **halo mass** is the HI–halo mass relation (Guo+20, §1.5); it can go straight into `Target`.

## 1. Cold gas fraction vs stellar mass

Model quantity: f_gas = M_ISM/M_star, with M_ISM = all cold gas (HI + H2 + He).

### 1.1 xGASS total cold gas (Catinella+18, arXiv:1802.02373) — representative, M_star = 10^9–10^11.5
- **VERIFIED** (`data_catinella18/xgass.tex` l.804): "total gas (where $M_{\rm gas}=1.3(M_{\rm HI}+M_{\rm H2})$, including the Helium contribution)". l.248: "$H_0 = 70$ ... We assume a \citet{chabrier03} initial mass function".
- **VERIFIED** table (`table_totgas_avgs.tex`, xGASS-CO sample; bin counts sum to 476): log(M_gas/M_star) weighted average of the log, ± error on the mean, and weighted median; HI non-detections set to their upper limits.

| ⟨log M_star⟩ | ⟨log M_gas/M_star⟩ | weighted median | N |
|---|---|---|---|
| 9.16 | +0.098 ± 0.064 | +0.148 | 41 |
| 9.44 | −0.136 ± 0.077 | +0.040 | 43 |
| 9.75 | −0.509 ± 0.076 | −0.511 | 54 |
| 10.05 | −0.518 ± 0.062 | −0.485 | 69 |
| 10.34 | −0.817 ± 0.055 | −0.785 | 75 |
| 10.65 | −0.958 ± 0.048 | −0.965 | 89 |
| 10.95 | −1.190 ± 0.048 | −1.238 | 74 |
| 11.21 | −1.328 ± 0.064 | −1.496 | 31 |

- HI only, full xGASS (bin counts sum to 1177), **VERIFIED** (`table_hi_avgs.tex`): log M_star = 9.14, 9.44, 9.74, 10.07, 10.34, 10.65, 10.95, 11.20 → ⟨log M_HI/M_star⟩ = −0.242, −0.459, −0.748, −0.869, −1.175, −1.231, −1.475, −1.589 (medians −0.092, −0.320, −0.656, −0.854, −1.278, −1.223, −1.707, −1.785).
- Molecular-to-atomic ratio, **VERIFIED** (`table_rmol_avgs.tex`): ⟨log M_H2/M_HI⟩ = −0.903, −0.865, −0.660, −0.704, −0.662, −0.530, −0.578 at log M_star = 9.18, 9.53, 9.88, 10.22, 10.59, 10.91, 11.20 (H2 without helium, l.603–604).
- Scatter: the ± values are errors on the mean, not population scatter. Population scatter is not tabulated; from the text it is large (≈0.4–0.5 dex in f_HI at fixed M_star is typical — **NOT VERIFIED** as a number in this paper). Use sigma ≈ 0.3 dex for a median-galaxy target unless you intend to weight by the error on the mean.
- Caveats: includes quenched/red-sequence galaxies and satellites (the sample is representative of all galaxies, not of star-forming centrals); upper limits enter as detections, so averages above 10^10.5 are upper bounds; total-gas sample is the CO-observed subset.

### 1.2 Scholte+24 DESI × ALFALFA stacking (arXiv:2408.03996) — best dwarf coverage, M_star = 10^6.7–10^11.8
- **VERIFIED** functional form (`data_scholte24/main.tex` l.372–377): log f_HI = log f_HI,7 + γ0 log(M_star/10^7) + ((γ1−γ0)/β) log(1 + (M_star/M_0)^β), with f_HI = M_HI/M_star (l.371). Chabrier IMF, CIGALE masses (l.216); masses are on average 0.06 dex higher than GSWLC (l.221).
- **VERIFIED** fit parameters (l.343–345):

| sample | N | log f_HI,7 | γ0 | γ1 | β | log M_0 |
|---|---|---|---|---|---|---|
| r-band flux limited | 69,238 | 0.85 ± 0.04 | −0.06 (+0.04/−0.07) | −0.811 (+0.016/−0.018) | 1.10 (+0.34/−0.21) | 8.17 (+0.10/−0.07) |
| line flux limited | 24,508 | 0.92 ± 0.05 | −0.34 (+0.08/−0.05) | −0.88 (+0.09/−0.08) | 1.1 (+1.0/−0.4) | 9.50 (+0.17/−0.19) |
| **mass complete** | 39,869 | 0.45 (+0.04/−0.03) | −0.14 (+0.07/−0.06) | −0.854 (+0.025/−0.033) | 1.2 (+0.4/−0.3) | 8.98 ± 0.11 |

- **VERIFIED** binned values (appendix table, l.566–600; columns flux-limited / line-flux-limited / mass-complete / representative SF), log f_HI in 0.15-dex bins. Mass-complete and representative-SF columns (the ones to use):

| log M_star | mass complete | representative SF |
|---|---|---|
| 6.825 | 0.62 ± 0.11 | 0.70 ± 0.08 |
| 7.125 | 0.37 ± 0.06 | 0.38 ± 0.07 |
| 7.425 | 0.37 ± 0.08 | 0.39 ± 0.07 |
| 7.725 | 0.22 ± 0.08 | 0.28 ± 0.08 |
| 8.025 | 0.32 ± 0.05 | 0.34 ± 0.05 |
| 8.325 | 0.28 ± 0.03 | 0.31 ± 0.03 |
| 8.625 | 0.14 ± 0.03 | 0.19 ± 0.03 |
| 8.925 | −0.06 ± 0.04 | 0.04 ± 0.03 |
| 9.225 | −0.14 ± 0.03 | −0.016 ± 0.023 |
| 9.525 | −0.33 ± 0.03 | −0.23 ± 0.03 |
| 9.825 | −0.53 ± 0.03 | −0.39 ± 0.03 |
| 10.125 | −0.86 ± 0.04 | −0.70 ± 0.03 |
| 10.425 | −1.09 ± 0.04 | −0.90 ± 0.03 |
| 10.725 | −1.36 ± 0.04 | −1.18 ± 0.03 |
| 11.025 | −1.51 ± 0.03 | −1.43 ± 0.03 |

  (full table with every 0.15-dex bin is in the source.)
- Computed from the mass-complete fit: log f_HI = 0.59, 0.45, 0.29, −0.02, −0.33, −0.71, −1.13, −1.55 at log M_star = 6, 7, 8, 9, 9.5, 10, 10.5, 11.
- Caveats: (i) stacking gives the **log of the mean** f_HI, not the median of the log; for lognormal scatter σ≈0.4 dex the mean is ≈0.18 dex above the median (my estimate, not from the paper). (ii) HI only, no helium, no H2. (iii) Errors are stack uncertainties, not scatter. (iv) H0 not found by grep in the source — **NOT VERIFIED**. (v) Includes satellites.
- Agreement with xGASS: mass-complete −0.71 at 10^10 vs xGASS HI −0.87 (mean of log, limits as detections): consistent given mean-vs-median.

### 1.3 Bradford+15 isolated low-mass galaxies (arXiv:1505.04819) — M_star = 10^7–10^9.5 (+ high-mass extension)
- **VERIFIED** (`paper_hilmd.tex` l.250): "$M_{\rm gas} = 1.4 M_{\rm HI}$ where the factor of 1.4 corrects for helium"; f_gas defined there as M_gas/(M_gas+M_star) — different from the model's M_ISM/M_star. Chabrier IMF (l.90), H0 = 70 (l.75).
- **VERIFIED** broken power law, isolated galaxies only, log M_gas = α log M_star + β ± ε (`m_hi_m_star_fits.tex`; table header l.1193 "log y = α log x + β ± ε"):
  - M_star < 10^8.6: α = 1.052 ± 0.058, β = 0.236 ± 0.476, scatter 0.285 ± 0.019 dex
  - M_star ≥ 10^8.6: α = 0.461 ± 0.011, β = 5.329 ± 0.112, scatter 0.221 ± 0.006 dex
- Computed: log(M_gas/M_star) = 0.55, 0.60, 0.65, 0.48, 0.21, −0.06 at log M_star = 6, 7, 8, 9, 9.5, 10.
- Caveats: fit to HI **detections** of isolated, mostly star-forming galaxies, so biased gas-rich relative to a mass-complete sample (≈0.2–0.4 dex above Scholte's mass-complete stack at 10^7–10^8; partly helium ×1.4 = +0.15 dex, partly detections). Isolated centrals are, however, the right population for a single-halo model. Scatter values are the only intrinsic-scatter numbers I found for dwarfs.

### 1.4 HI-selected ALFALFA (Maddox+15, arXiv:1412.0852; Huang+12, arXiv:1203.3226; Papastergis+12, arXiv:1208.5229)
- Maddox+15 **VERIFIED** medians (`nmaddox.tex` l.318–332), ALFALFA×SDSS spectroscopic: log M_star = 6.8, 7.2, 7.6, 8.0, 8.4, 8.8, 9.2, 9.6, 10.0, 10.4, 10.8, 11.2 → median log M_HI = 7.73, 8.12, 8.35, 8.81, 9.17, 9.41, 9.64, 9.78, 9.87, 9.95, 10.05, 10.14, with 1σ = 0.51, 0.55, 0.44, 0.38, 0.31, 0.28, 0.29, 0.27, 0.28, 0.28, 0.28, 0.34. IMF not found by grep — **NOT VERIFIED**.
- These are HI-selected: f_HI is ≈0.5–0.8 dex above the mass-complete stack at 10^10 (−0.13 vs −0.71). Use only as an **upper envelope**, not as a target.
- Huang+12 (Chabrier, H0=70, verified l.163) and Papastergis+12 (M_b = M_star + 1.4 M_HI, verified l.171) were downloaded; neither gives a closed-form f_gas(M_star) fit I could verify, so no numbers are quoted. Papastergis gives M_b/M_h vs M_h by abundance matching only as a figure.

### 1.5 HI–halo mass relation, centrals (Guo+20, arXiv:2004.04762) — native M_halo target
- **VERIFIED** (`data_guo20/main.tex` l.290–298), ALFALFA stacking on SDSS group-catalogue (Lim+17) centrals; ⟨log M_HI,cen⟩ for N_g ≥ 1:

| log M_h range | ⟨log M_HI,cen⟩ |
|---|---|
| 11.0–11.25 | 8.936 ± 0.020 |
| 11.25–11.5 | 9.200 ± 0.010 |
| 11.5–11.75 | 9.402 ± 0.008 |
| 11.75–12.0 | 9.450 ± 0.007 |
| 12.0–12.25 | 9.550 ± 0.010 |
| 12.25–12.5 | 9.612 ± 0.013 |
| 12.5–12.75 | 9.649 ± 0.017 |

- Units, **VERIFIED** quote (l.286): "All masses are in units of $h^{-1}M_\odot$", cosmology h = 0.678 (l.56). Add 0.169 dex to both columns to get Msun. (HI masses from fluxes normally scale as h^-2; the paper says h^-1 for all — if it is really h^-2 the HI shift is 0.34 dex. Check before use.)
- Caveats: stacked mean (log of mean); group-catalogue halo masses carry ≈0.2–0.3 dex error and Eddington bias (**NOT VERIFIED** numerically); halo-mass definition not checked; covers only the top of the model's range (M_h ≥ 10^11.2 Msun). HI only: multiply by ≈1.36 × (1 + M_H2/M_HI) for M_ISM.
- Newer alternatives exist (Saraf+24 arXiv:2404.02793, xGASS scatter of the HIHM relation for centrals; Dev+26 arXiv:2604.26389, DINGO/GAMA, 10^10.5–10^14.5 Msun, double power law with turnover near 10^11.2 Msun per its abstract). Downloaded but numbers not extracted.

### 1.6 Converting to the model's f_gas
- M_ISM = X_He × M_HI × (1 + R_mol), with X_He = 1.3 (xGASS), 1.36 (Saintonge & Catinella 2022, verified `ARAA_ISMReview.tex` l.231) or 1.4 (Bradford, Papastergis). Difference ≤ 0.03 dex.
- R_mol = M_H2/M_HI ≈ 0.12–0.3 for M_star = 10^9.2–10^11 (xGASS table above), i.e. +0.05 to +0.11 dex. Below 10^9 there is no representative CO measurement; H2 is assumed negligible (**NOT VERIFIED**, CO-dark gas uncertain).
- Practical recipe for a single built-in curve: Scholte mass-complete (or representative-SF) fit × 1.36 × (1 + R_mol(M_star)), with R_mol from xGASS above 10^9 and 0 below; sigma ≈ 0.3 dex.
- Saintonge & Catinella 2022 (arXiv:2202.00690), main-sequence galaxies: **VERIFIED** qualitative statements (l.513–517): M_H2 ∝ M_star^0.79 up to 10^10.3 then flattens; M_HI ∝ M_star^0.37 with σ = 0.47 dex. The full equations are only in a figure caption/graphic, not in the TeX — normalisations **NOT VERIFIED**.

## 2. Gas-phase mass–metallicity relation

Conversion: Z/Z_sun = 10^(12+log(O/H) − 8.69). 8.69 is the solar value used by Curti+20 and Tremonti+04 (verified below; both cite Allende Prieto+01, numerically the same as Asplund+09, which goes with Z_sun = 0.0134). This assumes O/Z scales as solar. Andrews & Martini quote metallicities relative to 8.86 (verified `ms.tex` l.317–318) — ignore that and use 8.69 for consistency with the model.

### 2.1 Andrews & Martini 2013 (arXiv:1211.3418) — direct (T_e) method, stacked SDSS
- **VERIFIED** (`ms.tex` l.1126–1127 and `tab4.tex` l.27): 12+log(O/H) = 12+log(O/H)_asm − log(1 + (M_TO/M_star)^γ), with log M_TO = 8.901, 12+log(O/H)_asm = 8.798, γ = 0.640, fit range log M_star = 7.4–10.5.
- Scatter: stacks have σ = 0.05 dex about the fit (l.1188) but "not directly comparable" to galaxy-to-galaxy scatter; use ≈0.1 dex above 10^9 and ≈0.15–0.2 dex below.
- Stellar masses: MPA-JHU (l.337). IMF of those masses (Kroupa) — **NOT VERIFIED** in source.
- Computed Z/Z_sun: 0.073, 0.27, 0.69, 0.91, 1.07, 1.17 at log M_star = 7, 8, 9, 9.5, 10, 10.5.

### 2.2 Curti+20 (arXiv:1910.00597) — T_e-anchored strong-line calibrations, SDSS
- **VERIFIED** (`fmr_new_paper.tex` l.433, l.457, l.495): 12+log(O/H) = Z_0 − (γ/β) log(1 + (M/M_0)^−β), Z_0 = 8.793 ± 0.005, log M_0 = 10.02 ± 0.09, γ = 0.28 ± 0.02, β = 1.2 ± 0.2. Scatter of individual galaxies 0.07 dex (l.443). Chabrier IMF (l.227). Solar 8.69 ± 0.05 (l.456). Valid for log M_star > 7.95 (l.575).
- Computed Z/Z_sun: 0.34, 0.65, 0.86, 1.07, 1.20, 1.25 at log M_star = 8, 9, 9.5, 10, 10.5, 11.

### 2.3 Scholte+24 (arXiv:2408.03996) — DESI, extends to 10^6.4
- **VERIFIED** same functional form (l.403–405); parameters (l.348): Z_0 = 8.854 (+0.009/−0.008), β = 1.20 (+0.10/−0.09), log M_0 = 10.49 ± 0.03, γ = 0.2439 ± 0.0014. Calibration: R23 (Curti-type polynomial, x = 12+log(O/H) − 8.69) plus N2 of Denicoló+02 (l.274–280); agrees with direct-method metallicities with ≈0.3 dex scatter (l.283). Chabrier IMF.
- **VERIFIED** binned means and standard deviations (l.612–640), e.g.:

| log M_star | 12+log(O/H) | std dev |
|---|---|---|
| 6.40 | 7.955 | 0.252 |
| 7.00 | 7.974 | 0.207 |
| 7.60 | 8.151 | 0.171 |
| 8.20 | 8.297 | 0.120 |
| 8.80 | 8.441 | 0.089 |
| 9.40 | 8.584 | 0.082 |
| 10.00 | 8.714 | 0.080 |
| 10.60 | 8.805 | 0.073 |

- Caveats: emission-line flux-limited sample (star-forming, biased to high sSFR at low mass); 1.5″ fibres sample central regions.

### 2.4 Dwarfs with direct abundances
- Berg+12 (arXiv:1205.6782), **VERIFIED** (`Berg0109.v7.tex` l.731, l.1080): 12+log(O/H) = (5.61 ± 0.24) + (0.29 ± 0.03) log M_star, σ = 0.15 dex; Local Volume dwarfs, masses from 4.5 μm + K-band colour following Lee+06. Mass range not verified (≈10^6–10^9.5, **NOT VERIFIED**).
- Lee+06 (arXiv:astro-ph/0605036), **VERIFIED** (`paper.tex` l.624, l.628): 12+log(O/H) = (5.65 ± 0.23) + (0.298 ± 0.030) log M_star, dispersion 0.117 dex; masses scaled to Chabrier (l.604–606: "subtracted 0.25 dex ... to scale ... from the Salpeter IMF to the Chabrier IMF"). 27 dwarf irregulars.
- Computed Berg Z/Z_sun: 0.046, 0.089, 0.17, 0.34 at log M_star = 6, 7, 8, 9. Note the offset from AM13/Scholte at 10^8–10^9 (Berg 0.17 vs AM13 0.27 vs Scholte 0.36 at 10^8): this ≈0.3 dex spread is the real systematic at the dwarf end.

### 2.5 Tremonti+04 (arXiv:astro-ph/0405537) — do not use as the absolute scale
- **VERIFIED** (`ms.tex` l.823–824): 12+log(O/H) = −1.492 + 1.847 log M_star − 0.08026 (log M_star)^2, valid 8.5 < log M_star < 11.5, 1σ spread ±0.10 dex (l.819); Kroupa IMF (l.640); solar 8.69 (l.452).
- Photoionisation-model calibration: gives Z/Z_sun = 1.8 at 10^10 and 2.7 at 10^11 (computed), ≈0.25–0.35 dex above the T_e-based relations. Use only for the slope/scatter.

### 2.6 Recommendation for the MZR target
Use Curti+20 above 10^8 and Scholte+24 (same form) down to 10^6.5, with sigma = 0.1 dex above 10^9 and 0.2 dex below; treat ±0.15 dex as an irreducible calibration systematic (do not let the fit chase the normalisation to better than that). Gas-phase O/H in HII regions vs the model's mass-weighted ISM Z: no depletion correction applied (O depletion onto dust ≈0.1 dex, **NOT VERIFIED**).

## 3. Star-forming main sequence at z≈0

| Reference | Verified form (source line) | IMF | Range, scatter |
|---|---|---|---|
| Saintonge & Catinella 2022, arXiv:2202.00690 | log SFR_MS = 0.412 − log(1 + [M_star/10^10.59]^−0.718) (`ARAA_ISMReview.tex` l.490) | GSWLC-2 masses/SFRs (Chabrier — **NOT VERIFIED** in source) | SDSS 0.01<z<0.05; scatter "∼0.2–0.3 dex" (l.484) |
| Catinella+18 (xGASS), arXiv:1802.02373 | log sSFR_MS = −0.344 (log M_star − 9) − 9.822; σ_MS = 0.088 (log M_star − 9) + 0.188 (`xgass.tex` l.790, l.798) | Chabrier | 10^9–10^11.5 |
| Leroy+19 (z0MGS), arXiv:1910.13470 | log(SFR/M_star [yr^-1]) = −0.32 log(M_star/10^10) − 10.17 (`main.tex` l.922) | Kroupa SFR calibrations (l.269) | fit over 10^9.5–10^11; "∼±0.36 dex scatter", includes noise (l.925) |
| Saintonge+16, arXiv:1607.05289 | log SFR = −2.332x + 0.4156x^2 − 0.01828x^3, x = log M_star (l.246) | Kroupa-calibrated UV+IR SFRs | shown for M_star > 10^10; MS galaxies within ±0.4 dex |
| Speagle+14, arXiv:1405.2041 | log SFR = (0.84 ± 0.02 − 0.026 ± 0.003 t) log M_star − (6.51 ± 0.24 − 0.11 ± 0.03 t), t = cosmic age in Gyr (`ms_emulateapj.tex` l.614–615) | Kroupa | fitted range log M_star = 9.7–11.1; true scatter ∼0.2 dex (l.786); fit excludes z∼0 data, so z=0 is an extrapolation (stated in Popesso+23 l.219) |
| Popesso+23, arXiv:2203.10487 | log SFR = a0 + a1 t − log(1 + (M_star/10^(a2+a3 t))^−a4), a0 = 2.693 ± 0.012, a1 = −0.186 ± 0.009, a2 = 10.85 ± 0.05, a3 = −0.0729 ± 0.0024, a4 = 0.99 ± 0.01 (`mnras_template.tex` l.413, l.432–436) | Kroupa; H0 = 70 (l.141) | fitted over 10^8.7–10^11.3 (l.383); inter-publication scatter 0.09 dex |

Computed log SFR [Msun/yr] at log M_star = 8, 9, 10, 10.5, 11 (t = 13.47 Gyr for H0=70, Ωm=0.3):
- Saintonge & Catinella 22: −1.45, −0.76, −0.15, +0.08, +0.23
- xGASS: −1.48, −0.82, −0.17, +0.16, +0.49
- Leroy+19: −1.53, −0.85, −0.17, +0.17, +0.51
- Popesso+23: −1.67, −0.73, −0.05, +0.10, +0.16
- Speagle+14 (extrapolated): −1.11, −0.62, −0.13, +0.11, +0.36

They agree to ≈0.1 dex at 10^9–10^10.5 and diverge below 10^9 (no fit is calibrated there) and above 10^10.5 (bending). Recommended: Saintonge & Catinella 2022 form, sigma 0.3 dex, applied only for M_star > 10^8.5; below that it is an extrapolation. The MS describes star-forming galaxies; a halo of 3e12 Msun often hosts a quenched central, so loosen or drop the highest-mass point.

## 4. Black-hole mass vs stellar mass

- **Reines & Volonteri 2015** (arXiv:1508.06274), total stellar mass — **VERIFIED** (l.382–405): log(M_BH/Msun) = α + β log(M_stellar/10^11 Msun). Local broad-line AGN: α = 7.45 ± 0.08, β = 1.05 ± 0.11, rms 0.55 dex (intrinsic 0.24 dex with adopted 0.5 dex measurement errors). Ellipticals + classical bulges: α = 8.95 ± 0.09, β = 1.40 ± 0.21, intrinsic scatter 0.47 dex. Stellar masses from Zibetti+09 colour–M/L (l.198); IMF Chabrier — **NOT VERIFIED** in source.
- **Greene, Strader & Ho 2020** (arXiv:1911.09678), dynamical masses — **VERIFIED** (`ARAA.tex` l.3815–3824): log M_BH = α + β log(M_star/3×10^10 Msun) + ε:
  - all, with upper limits: α = 7.43 ± 0.09, β = 1.61 ± 0.12, ε = 0.81 ± 0.06
  - all, no limits: 7.56 ± 0.09, 1.39 ± 0.13, 0.79 ± 0.05
  - early type: 7.89 ± 0.09, 1.33 ± 0.12, 0.65 ± 0.05
  - late type, with limits: 6.70 ± 0.13, 1.61 ± 0.24, 0.65 ± 0.09
  - late type, no limits: 6.94 ± 0.13, 0.98 ± 0.27, 0.60 ± 0.08
  Stellar masses from Bell+03 colour–M/L (l.707); that is a "diet Salpeter" scale, ≈0.1–0.15 dex heavier than Chabrier — **NOT VERIFIED** in source.
- **Kormendy & Ho 2013** (arXiv:1304.7762), bulge mass — **VERIFIED** (`ar4.tex` l.3717–3720): M_BH/10^9 Msun = 0.49 (+0.06/−0.05) (M_bulge/10^11 Msun)^(1.16 ± 0.08), intrinsic scatter 0.29 dex. Applies to classical bulges and ellipticals only; the model has no bulge mass, so this is an upper envelope when applied to total M_star.
- Computed log M_BH at log M_star = 9, 10, 10.5, 11: RV15 AGN 5.35, 6.40, 6.92, 7.45; Greene late (limits) 4.32, 5.93, 6.74, 7.54; Greene all (limits) 5.05, 6.66, 7.47, 8.27; KH13 (M_bulge = M_star) 6.37, 7.53, 8.11, 8.69.
- Use: Greene+20 late-type-with-limits or RV15 AGN for the model's star-forming centrals, sigma ≈ 0.6 dex; valid only for M_star ≳ 10^9.5 (very few dynamical measurements below 3×10^10, verified l.709). Below that the occupation fraction is unknown, so no target.

## 5. CGM constraints (L* halos, M_halo ≈ 1–2×10^12 Msun only)

| Quantity | Value | Source (verified line) |
|---|---|---|
| Cool (∼10^4 K) CGM mass, L* galaxies | > 6.5×10^10 Msun within R_vir (lower limit) | Werk+14, arXiv:1403.0947, `cgm_mass.tex` l.209 |
| Cool CGM mass, revised | (9.2 ± 4.3)×10^10 Msun within 160 kpc | Prochaska+17, arXiv:1702.02618, `coshalos_patchup_astroph.tex` l.17–18, l.1473–1474 |
| Cool CGM metallicity | median [Z/H] = −0.51 dex (≈0.31 Z_sun), broad distribution, anti-correlated with N_HI | Prochaska+17, l.26, l.685 |
| Cool+warm CGM, alternative | (1.3 ± 0.4)×10^10 Msun (Stern+16 "universal" density profile) | quoted in Tumlinson, Peeples & Werk 2017, arXiv:1709.09180, l.413 |
| OVI-traced warm phase | > 2×10^9 Msun (lower limit; solar Z, max f_OVI = 0.2, r < 150 kpc) | Tumlinson+17 l.424 |
| MW hot halo mass | 2.7–4.7×10^10 Msun within 250 kpc (OVIII best fits); 2.7–9.1×10^10 over all fitting procedures; assumes Z = 0.3 Z_sun, log T = 6.3 | Miller & Bregman 2015, arXiv:1412.3116, l.457, l.1052, l.316, l.156 |
| MW hot halo mass (opt. depth corrected) | M(<250 kpc) = (2.8 ± 0.5)×10^10 Msun, β ≈ 0.5 | Bregman+18, arXiv:1803.08963, l.676 |
| MW/L* warm-hot corona model | M_gas(r_vir) = 1.2×10^11 Msun with Z′ = 0.5 (fit to OVI + OVII/OVIII jointly) | Faerman+17, arXiv:1602.00689, l.587, l.358 |
| Hot gas from stacked SZ, 11 nearby L* spirals | M_gas(250 kpc) = (0.98 ± 0.28)×10^11 Msun for T_avg = 3×10^6 K (M ∝ 1/T); M_h ≈ 2×10^12 Msun; baryons within 250 kpc ≈ 50–60% of cosmic | Bregman+22, arXiv:2107.14281, l.582, l.588, l.633, l.640 |
| MW hot gas, older limit | ≲ 0.5–1.5×10^10 Msun (NFW-like profile) | Anderson & Bregman 2010 as quoted in Tumlinson+17 l.446 |

How to use in a one-zone model:
- M_CGM at M_halo ≈ 1–2×10^12 Msun: sum of phases spans ≈ 4×10^10 (MW hot only + small cool) to ≈ 2×10^11 Msun (Prochaska cool + SZ hot). A defensible single target is **log M_CGM = 11.0 ± 0.4** at M_halo = 1–2×10^12 Msun, i.e. f_CGM = M_CGM/(f_b M_halo) ≈ 0.3–0.6. This is a broad prior, not a precision constraint. Phases overlap in the modelling, so do not add them blindly.
- T_CGM: ≈ 2×10^6 K for the MW hot phase (Miller & Bregman assume log T = 6.3; it is an input there, constrained by X-ray spectra) — comparable to T_vir, weakly constraining. The model's single T_CGM is mass-weighted over phases that observationally include large 10^4 K masses, so treat as a sanity check.
- Z_CGM: 0.3 Z_sun (cool, COS-Halos median; also the value assumed for the MW hot halo), ≥0.3–0.5 Z_sun in hot-halo models. Target log Z_CGM = −0.5 ± 0.3 at L*.
- No verified CGM numbers for dwarf halos were extracted (Bordoloi+14 COS-Dwarfs carbon masses exist; not downloaded).

### Cosmic-ray pressure in the CGM
- **There is no direct measurement of P_cr/P_th in the CGM.** Butsky+23 (arXiv:2210.14232, abstract verified) turn COS-Halos column densities, SFR and V_c into a **lower limit on the effective CR transport rate**, κ_min ≳ 10^30–10^31 cm^2/s at impact parameters > 50–100 kpc (v_stream,eff ≳ 1000 km/s), via κ_min/10^30 ∼ (10^18 cm^-2/N_H)(SFR/Msun yr^-1)(200 km/s / V_c)^2 (l.214). This constrains transport, and equivalently an upper limit on CR pressure (l.229), not an injection efficiency.
- Predictions that P_cr/P_th ≫ 1 in L* halos (Ji+20, FIRE) are simulation results, not data. Do not add a P_cr_over_P_th target; at most a one-sided penalty. The CR injection efficiency is constrained observationally only through gamma rays (§6), where it is degenerate with the calorimetric fraction (escape/transport).

## 6. Gamma rays

### 6.1 Ackermann+12 (arXiv:1206.1346) — what the repo already uses
- **VERIFIED** (`subsec_cr.tex` l.376–397): L_0.1–100 GeV = N (SFR/(1.7 ε))^α, N = 1.85 (+0.37/−0.31)×10^39 erg/s, α = 1.16 ± 0.07, ε = 0.79 (Chabrier) → ≈ (1.3 ± 0.3)×10^39 (SFR)^1.16. This matches the repo constants exactly (`fit.py` l.33–35).
- **VERIFIED** table (`table_regression.tex`), log L_γ = β + α log(L_8–1000μm/10^10 Lsun): full sample EM α = 1.17 ± 0.07, β = 39.28 ± 0.08, √var = 0.24; excluding Swift-BAT AGN α = 1.09 ± 0.10, β = 39.19 ± 0.10, √var = 0.25. SFR = ε 1.7×10^-10 L_IR/Lsun (`subsec_multiwavelength.tex` l.28).
- **VERIFIED** Local Group values (`table_local_group.tex`), L_0.1–100 GeV in 10^38 erg/s and L_IR in 10^9 Lsun: SMC 0.11 ± 0.03 (0.07 ± 0.01); LMC 0.47 ± 0.05 (0.7 ± 0.1); M33 < 3.5 (1.2 ± 0.2); M31 4.6 ± 1.0 (2.4 ± 0.4); **Milky Way 8.2 ± 2.4 (14 ± 7)**, the MW values from the GALPROP modelling of Strong+10.

### 6.2 Ajello+20 (arXiv:2003.05493) — 10 yr of LAT data
- **VERIFIED** (`sfg.tex` l.739, l.929–943): same form in L_IR(8–1000 μm)/10^10 Lsun.
  - Detected, bona fide (11 galaxies): α = 1.27 ± 0.06, β = 39.47 ± 0.08; residual dispersion 0.30 dex (l.767)
  - Detected, all (13): α = 1.23 ± 0.06, β = 39.55 ± 0.07
  - Unresolved stack (574): α = 1.30 ± 0.10, β = 38.85 (+0.15/−0.11)
  - **Detected + unresolved (587): α = 1.15 (+0.08/−0.03), β = 39.20 (+0.06/−0.05)**
- Band is 0.1–800 GeV (l.282–283), not 0.1–100 GeV; the difference is a few per cent for typical spectra (**NOT VERIFIED** numerically).
- Detected-galaxy luminosities, **VERIFIED** (l.430–441): log L_IR, log L_γ = M31 9.39, 38.66; NGC 253 10.44, 40.05; SMC 7.86, 37.14; M33 9.07, 38.25; NGC 1068 11.27, 40.92; LMC 8.82, 37.50; NGC 2146 11.07, 40.95; M82 10.77, 40.27; Arp 299 11.88, 41.55; NGC 4945 10.48, 40.30; Arp 220 12.21, 42.42.
- The combined fit (1.15, 39.20) is nearly identical to Ackermann's no-AGN fit and to the repo's relation (computed difference ≤ 0.06 dex over SFR = 0.03–10 Msun/yr). The detected-only fit is biased high by ≈0.3 dex at L_IR = 10^10 Lsun (flux-limited detections).

### 6.3 Kornecki+20 (arXiv:2007.07430) — L_γ vs SFR measured independently of L_IR
- **VERIFIED** (`aa.tex` l.213), L_γ = A SFR^m, 0.1–100 GeV, Chabrier-consistent SFRs (l.186):
  - full sample (excl. MW): m = 1.43 ± 0.15, log A = 39.32 ± 0.17, dispersion 0.65 dex
  - excl. NGC 3424 and MW: m = 1.38 ± 0.12, log A = 39.22 ± 0.13, dispersion 0.45 dex
  - "best followers" (drops 5 galaxies at −0.5 < log SFR < 0.5): m = 1.35 ± 0.05, log A = 39.02 ± 0.07, dispersion 0.21 dex
- Reason (l.209–217): L_IR underestimates the SFR of low-SFR galaxies (incomplete obscuration), so the L_IR-based relation is too shallow by 0.14 in index and "largely overestimates the γ-ray luminosity of low-SFR galaxies".
- **VERIFIED** per-galaxy data (l.113–127; SFR in Msun/yr, log L_γ in erg/s): M31 0.26 ± 0.02, 38.21 ± 0.14; SMC 0.027 ± 0.003, 37.10 ± 0.05; M33 0.29 ± 0.02, 38.30 ± 0.09; LMC 0.20 ± 0.03, 37.77 ± 0.06; NGC 2403 0.37 ± 0.03, 39.17 ± 0.11; NGC 4945 1.22 ± 0.16, 40.28 ± 0.07; NGC 3424 1.59 ± 0.23, 41.10 ± 0.11; Circinus 2.05 ± 0.63, 40.18 ± 0.16; NGC 253 5.03 ± 0.76, 40.12 ± 0.07; M82 10.4 ± 1.6, 40.19 ± 0.07; NGC 2146 14.0 ± 5.2, 40.81 ± 0.18; NGC 1068 22.7 ± 8.1, 40.96 ± 0.16; Arp 299 97 ± 14, 41.46 ± 0.14; Arp 220 214 ± 32, 42.36 ± 0.09; **Milky Way 1.90 ± 0.04 (sic; Chomiuk & Povich), 38.91 ± 0.13**.
- Kornecki+22 (arXiv:2107.00823), **VERIFIED** (l.208): refit m = 1.42 ± 0.17, log A = 39.21 ± 0.15.
- For the model's dwarfs (SFR ≈ 0.003–0.3 Msun/yr) the choice matters: at SFR = 0.027 (SMC) the repo relation gives log L_γ ≈ 37.3 (computed), Kornecki BF gives 36.9, observed 37.10–37.14. At SFR = 0.2 (LMC): 38.3 vs 38.1, observed 37.5–37.8. So, at these non-IR SFRs, the Ackermann relation over-predicts the SMC by ≈0.2 dex and the LMC by ≈0.5–0.8 dex; the SFR-based relation is closer. (With IR-based SFRs the Clouds sit on the Ackermann relation by construction; the model's SFR is a true SFR, so the non-IR values are the right comparison.)

### 6.4 Milky Way anchor
- L_γ(0.1–100 GeV): Strong+10 (arXiv:1008.4330) **VERIFIED** (`ms.tex` l.632): 6.72–10.3 ×10^38 erg/s across their six propagation models; Ackermann adopts 8.2 ± 2.4 ×10^38.
- SFR: Licquia & Newman 2015 (arXiv:1407.1078) 1.65 ± 0.19 Msun/yr (**VERIFIED** l.251; Kroupa IMF, l.284); Chomiuk & Povich 2011 (arXiv:1110.4105) 1.9 ± 0.4 Msun/yr (**VERIFIED** abstract l.20; Kroupa).
- The MW lies ≈0.4–0.5 dex **below** all the relations at its SFR (relations give 39.3–39.4 at SFR 1.65–1.9; MW is 38.91). A natural extra target: log L_γ = 38.91 ± 0.15 at SFR ≈ 1.65–1.9 for the M_halo ≈ 1–1.5×10^12 Msun halo.

## 7. Disc sizes

- **Wang+16 HI size–mass** (arXiv:1605.01489) — **VERIFIED** (`MDHI.tex` l.232, l.235, l.237): log D_HI[kpc] = (0.506 ± 0.003) log M_HI[Msun] − (3.293 ± 0.009), rms scatter ≈0.06 dex; D_HI is the diameter at Σ_HI = 1 Msun/pc^2; characteristic Σ_HI,c = 4 M_HI/(π D_HI^2) = 5.07 Msun/pc^2. 500+ galaxies from dwarfs to spirals. Computed D_HI = 1.8, 5.7, 18, 58 kpc at M_HI = 10^7, 10^8, 10^9, 10^10.
  - Mapping: the model predicts a gas half-mass radius, not an isophotal diameter. A profile is needed (for an exponential disc with scale length R_d the half-mass radius is 1.68 R_d; D_HI/2 depends on central Σ). Because the relation is essentially "constant mean Σ_HI", it mostly tests M_HI, and adds little beyond the gas-fraction target unless the model's r_disc feeds back into star formation.
- **Shen+03 stellar size** (arXiv:astro-ph/0301527) — **VERIFIED** (`paper.tex` l.990–995, l.955–956): late types, R̄[kpc] = γ (M/Msun)^α (1 + M/M_0)^(β−α), α = 0.14, β = 0.39, γ = 0.10, M_0 = 3.98×10^10 Msun; σ_lnR = σ_2 + (σ_1 − σ_2)/(1 + (M/M_0)^2), σ_1 = 0.47, σ_2 = 0.34 (natural log; 0.20 and 0.15 dex). h = 0.7 (l.601); z-band Sérsic half-light radius, circularised; established for log M_star ≳ 8.8 for late types (per Lange+15 l.684). IMF (Kroupa, via Kauffmann+03 masses) — **NOT VERIFIED** in source.
- **Lange+15 GAMA** (arXiv:1411.6355) — **VERIFIED** (l.365, table l.482): late types (Sérsic cut), r band, R_e = a (M_star/Msun)^b with a = 27.72 ± 3.93 ×10^-3 kpc, b = 0.21 ± 0.02; (u−r) colour cut: a = 13.63 ± 1.65 ×10^-3, b = 0.25 ± 0.02. Elliptical semi-major-axis half-light radii (l.59); Chabrier IMF (l.202), H0 = 70 (l.163). Mass range of the fit not verified (≈10^7.5–10^11, **NOT VERIFIED**).
- Computed R_e at log M_star = 8, 9, 10, 10.5: Shen 1.3, 1.8, 2.7, 3.4 kpc; Lange (Sérsic cut) 1.3, 2.2, 3.5, 4.4 kpc. The difference at high mass is semi-major vs circularised radii.
- Mapping stellar half-light to the model's gas-disc half-mass radius needs a gas/stellar size ratio (HI discs are typically larger than the stellar disc by a factor ≈1.5–2 — **NOT VERIFIED**). Low priority; use sigma ≥ 0.25 dex.

## 8. IMF and unit conversions (target system: Chabrier, as in Behroozi+19)

- Stellar mass: M_Kroupa = 1.06 M_Chabrier = 0.62 M_Salpeter (**VERIFIED**, Popesso+23 l.277; same in Speagle+14 l.183, offsets +0.03 and −0.21 dex). So Kroupa → Chabrier: subtract 0.03 dex (negligible); Salpeter → Chabrier: subtract ≈0.24 dex (Lee+06 used 0.25 dex).
- SFR: SFR_Chabrier = 0.79 SFR_Salpeter (**VERIFIED**, Ackermann+12 footnote, `subsec_multiwavelength.tex` l.41). Kroupa vs Chabrier SFR differ by ≈0.03 dex; ignore.
- For a Kroupa-based MS (Speagle, Popesso) used with Chabrier masses: shift log M_star by +0.03 when evaluating and log SFR by ≈−0.03; both are far below the 0.2–0.3 dex scatter.
- Black holes: Greene+20 (Bell+03 M/L) masses are probably ≈0.1–0.15 dex heavier than Chabrier (**NOT VERIFIED**); irrelevant against 0.6–0.8 dex scatter.
- H0: all listed galaxy samples use h = 0.7 (verified for xGASS, xCOLD GASS, Bradford, Huang, Lange, Speagle, Popesso). Guo+20 uses h^-1 units with h = 0.678 (+0.169 dex). Behroozi+19 uses h = 0.678 (**NOT VERIFIED** here); the effect on M_star is < 0.03 dex.
- Helium: multiply M_HI and helium-free M_H2 by 1.36 (or 1.3 to match xGASS). xCOLD GASS catalogue M_H2 already includes helium (verified `xCOLDGASS.tex` l.291), xGASS R_mol does not.
- Metallicity: Z/Z_sun = 10^(12+log(O/H) − 8.69); model Z_sun = 0.0134 is consistent with this.
- Halo masses: Behroozi+19 uses Bryan & Norman virial masses (**NOT VERIFIED** here); the CGM numbers above are quoted for "M_h ≈ 1–2×10^12" in mixed definitions (M_200, abundance matching), a ≈0.1 dex ambiguity that is negligible next to the CGM mass uncertainty.

## 9. Ranked recommendation: what to implement first

Aim: break the wind-speed vs mass-loading degeneracy and pin the CR injection efficiency. With SMHM alone, a higher mass loading (eta_M) with gas that returns quickly, or a lower eta_M with fast/energetic winds that escape or heat the CGM (eta_E, i.e. wind speed v ∝ sqrt(eta_E/eta_M)), give the same M_star(M_halo). The targets below respond differently to the two.

1. **Gas-phase MZR as a ratio observable at the model's M_star** (Curti+20 above 10^8, Scholte+24 form to 10^6.5; sigma 0.1 dex high mass, 0.2 dex dwarfs, plus a 0.15 dex calibration floor). Z_ISM is set mainly by the mass loading and by what fraction of ejected metals comes back (metal-enriched outflow share eta_Z, recycling/fountain share), nearly independently of wind energy. This is the most direct handle on eta_M across the whole halo-mass grid and the most precise dataset.
2. **Cold-gas fraction f_gas(M_star) as a ratio observable** (Scholte+24 mass-complete or representative-SF curve × 1.36 × (1 + R_mol), R_mol from xGASS above 10^9; sigma 0.3 dex; cross-check against the xGASS total-gas table above 10^9 and Bradford+15 isolated dwarfs below). f_gas is sensitive to the depletion time and to preventive feedback/CGM heating (wind energy), and less to eta_M at fixed M_star. Together with (1) it separates "eject mass" from "heat the halo". Apply the mean-vs-median caveat (≈0.15–0.2 dex).
3. **L_γ–SFR with an SFR-based relation and the Milky Way point** (keep the Ackermann/Ajello combined relation as default, α = 1.15–1.16, since it matches the repo; add Kornecki+20 "best followers", m = 1.35, log A = 39.02, as an alternative, and/or fit the individual Local Group points: SMC, LMC, M33, M31, MW). The low-SFR end is where the CR injection efficiency and the calorimetric fraction separate: dwarfs are far from calorimetric, so their L_γ/SFR depends on CR escape (transport, gas density) while the normalisation at high SFR approaches injection efficiency × calorimetric limit. The existing Ackermann target over-predicts the SMC by ≈0.2 dex, the LMC by ≈0.5–0.8 dex and the MW by ≈0.45 dex (at their measured, non-IR SFRs), so with it the fit will be pulled to too high an efficiency or too little escape in low-mass halos.
4. **SFR main sequence as a ratio observable** (Saintonge & Catinella 2022 form, sigma 0.3 dex, M_star > 10^8.5). Cheap to add; it fixes the present-day SFR that enters (3) and, with (2), the depletion time. It adds less new information than (1)–(2) because SMHM already constrains the integral of the SFR.
5. **CGM mass and metallicity at M_halo ≈ 1–2×10^12 Msun** (log M_CGM = 11.0 ± 0.4; log Z_CGM/Z_sun = −0.5 ± 0.3) as plain `Target`s at fixed halo mass. Loose, but it is the only check on where ejected mass and metals end up (inside vs beyond the halo), which is the other half of the wind-speed question. Optionally the Guo+20 HI–halo relation as a native halo-mass target for M_h ≥ 10^11.2 Msun.

Lower priority: M_BH–M_star (Greene+20 late types or RV15, sigma 0.6 dex, only M_star > 10^9.5; constrains the BH module, not the winds); disc size (needs a profile assumption); P_cr/P_th in the CGM (no data — do not fit).

## 10. Things I could not verify or did not find

- Population scatter of f_gas at fixed M_star in xGASS (only errors on the mean are tabulated).
- Normalisations of the Saintonge & Catinella 2022 M_HI(M_star) and M_H2(M_star) main-sequence fits (in a figure, not in the TeX).
- IMF of the stellar masses in Andrews & Martini 2013, Shen+03, Maddox+15, Reines & Volonteri 2015, Greene+20 (stated above as recalled).
- H0 in Scholte+24; halo-mass definition and the h-scaling of M_HI in Guo+20.
- Mass ranges of the Berg+12, Lee+06 and Lange+15 fits.
- Any observational P_cr/P_th in the CGM (none exists to my knowledge; Butsky+23 give transport lower limits only).
- Dwarf-halo CGM masses/metallicities; the molecular gas content of galaxies below M_star = 10^9.
- Journal versions were not accessible; all numbers are from arXiv sources, which can differ from the published versions (I did not check arXiv version numbers against the journal).
