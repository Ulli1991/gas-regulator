# Independent check of fit_data_report.md

Method: every number was looked up again in the TeX under `papers/data_<shortname>/` (paths below are relative to `papers/`). Each arXiv id in the report was checked against the arXiv API (`tools_check/arxiv_meta.xml`): all 40 ids return the title/first author the report cites, and the `\title` in each downloaded source matches. Fits were re-evaluated with `tools_check/evalcheck.py`. No source was re-downloaded (none looked wrong). Nothing in `gas-regulator` was modified.

Overall: all transcribed coefficients, table values, pivots, signs and units that I checked are correct. The errors are in interpretation/metadata (stacking statistic, two IMF attributions, one calibration attribution), not in the numbers.

## Discrepancies, most serious first

1. **Scholte+24 HI stacks are weighted-median stacks, not mean stacks** (WRONG caveat). `data_scholte24/main.tex` l.315: "We perform median stacking, i.e. we take the weighted median of the luminosity in each velocity channel"; l.322: "We use a weighted median to derive our stacked measurements". The report's §1.2 caveat (i) ("stacking gives the log of the mean f_HI ... mean ≈0.18 dex above the median"), the "consistent given mean-vs-median" remark, and recommendation 2 ("Apply the mean-vs-median caveat (≈0.15–0.2 dex)") are therefore unsupported. Applying a −0.18 dex correction would bias the f_gas target low. (The 0.18 dex arithmetic for a 0.4 dex lognormal is itself right; it just does not apply.) The paper does not say how M_star enters f_HI of a stack (not found).
2. **Berg+12 stellar masses are Salpeter-scale; the report does not flag this.** `data_berg12/Berg0109.v7.tex` l.685 "M/L_K ... Bruzual & Charlot model with a Salpeter IMF", l.702–706: SED (Chabrier) masses are 0.23 dex smaller, "accounted for by the use of different IMFs". Berg do not apply Lee+06's −0.25 dex shift. On a Chabrier mass scale the relation becomes ≈ 5.68 + 0.29 log M_star (+0.07 dex in O/H at fixed mass); Berg Z/Z_sun at 10^8 becomes ≈0.20 instead of 0.17.
3. **Saintonge+16 IMF is Chabrier, not Kroupa.** `data_saintonge16/ms.tex` l.103 "All rest-frame and derived quantities assume a Chabrier IMF"; l.134 applies a 6% correction from Kroupa to Chabrier. Report §3 table says "Kroupa-calibrated UV+IR SFRs". Effect ≈0.03 dex.
4. **Scholte+24 R23 calibration is Nakajima+22, not "Curti-type".** `data_scholte24/main.tex` l.274 "We use the calibration from \cite{nakajima2022} for the R23 diagnostic". N2 from Denicoló+02 is right. No numerical effect.
5. **Gamma-ray comparison statements slightly loose.** Ajello combined fit minus repo relation is −0.05 to −0.08 dex over SFR 0.03–10 (report: "≤ 0.06"); minus Ackermann no-AGN it is −0.09 to +0.06. "Relations give 39.3–39.4 at SFR 1.65–1.9" holds for repo (39.37–39.44), Ajello combined (39.30–39.37) and Kornecki BF (39.31–39.40) but Kornecki full/reduced/K22 fits give 39.5–39.7, so the MW is 0.4–0.8 dex below, not 0.4–0.5 below "all".
6. **Lee+06 sample size.** Sample is 27 dwarfs but the relation is built from 25 "with secure distance and interstellar medium oxygen abundance" (`data_lee06/paper.tex` l.119; this line refers to the L–Z relation, I did not find a separate N for the M–Z fit).
7. **Faerman+17 line citation.** Value right (M_gas(r_vir) = 1.2e11, l.587; Z' = 0.5 in the fiducial-parameter table, l.561), but the cited l.358 belongs to a different estimate (uniform-density upper limit 3.0e11 Msun).
8. Trivia: Scholte γ error is +0.0014/−0.0013, not ±0.0014 (l.348). Bradford table header is l.1197, not l.1193.

Things the report marked NOT VERIFIED that the sources do settle:
- Reines & Volonteri masses are Chabrier: `data_reines15/ms.tex` l.231 "the Chabrier initial mass function (IMF) used in Zibetti et al. 2009". Same line: Bell+03 uses a "scaled Salpeter IMF", nominal offset 0.093 dex, and Bell masses are a median 0.21 dex higher than Zibetti masses in their sample. So Greene+20 (Bell+03) masses are ≈0.1–0.2 dex heavier than RV15-type Chabrier masses.
- Guo+20 halo mass definition: M_h = 200 × mean matter density (M_200m), `data_guo20/main.tex` l.68–70; "typical scatter is less than 0.2 dex" (l.74). This differs from Behroozi's Bryan & Norman virial mass (repo `behroozi19.py` l.21–22 confirms B&N).
- Speagle+14: h = 0.7, Kroupa IMF (`ms_emulateapj.tex` l.85). Maddox+15: H0 = 70 (l.171), MPA-JHU stellar masses (l.209–229; IMF not stated in the paper).
- Still unresolved: Guo+20 h-scaling of M_HI. Table comment (l.281, inherited by the centrals table via l.302) says "All masses are in units of h^-1 Msun"; the paper defines an h^-2 Msun macro and uses it only for a stellar-mass threshold (l.147). No M_HI formula is given. The 0.169 vs 0.338 dex ambiguity stands.

## Status table

| # | Claim | Status | Evidence |
|---|---|---|---|
| 1 | xGASS M_gas = 1.3(M_HI+M_H2); H0 = 70; Chabrier | CONFIRMED | catinella18/xgass.tex:804, :248 |
| 2 | xGASS total-gas table (8 bins, means, errors, medians, N; sum 476) | CONFIRMED | catinella18/table_totgas_avgs.tex:10–17; weighted average of log, limits as detections (:41–42) |
| 3 | xGASS HI table (8 bins; sum 1177) | CONFIRMED | table_hi_avgs.tex:10–17 |
| 4 | xGASS R_mol table (7 bins); H2 without He | CONFIRMED | table_rmol_avgs.tex:10–16; xgass.tex:603–604. Note: both HI and H2 non-detections set to upper limits (:28) |
| 5 | xGASS MS: log sSFR = −0.344(logM−9) − 9.822; σ = 0.088(logM−9)+0.188 | CONFIRMED | xgass.tex:791, :798 |
| 6 | Scholte HI functional form; f_HI = M_HI/M_star; Chabrier; +0.06 dex vs GSWLC | CONFIRMED | scholte24/main.tex:372–377, :371, :216, :221 |
| 7 | Scholte HI fit parameters, 3 samples | CONFIRMED | main.tex:343–345 |
| 8 | Scholte binned f_HI (15 rows quoted) | CONFIRMED | main.tex:566–600; fit reproduces bins to ≲0.05 dex except 6.825 (fit 0.47 vs 0.62±0.11) |
| 9 | Scholte "computed" f_HI values | CONFIRMED | recomputed 0.59, 0.45, 0.29, −0.02, −0.33, −0.71, −1.13, −1.55 |
| 10 | Scholte stacks give log of the mean | WRONG | weighted-median stacking, main.tex:315, :322 |
| 11 | Scholte H0 not in source | CONFIRMED (absent) | no cosmology statement found by grep |
| 12 | Bradford M_gas = 1.4 M_HI; f_gas = M_gas/M_baryon; Chabrier; H0 = 70 | CONFIRMED | bradford15/paper_hilmd.tex:250, :253, :90, :75 |
| 13 | Bradford broken power law (slopes, constants, scatters, break 8.6, isolated only, y = M_gas) | CONFIRMED | m_hi_m_star_fits.tex:3–16; paper_hilmd.tex:1210–1211, :339 |
| 14 | Bradford computed values | CONFIRMED | 0.55, 0.60, 0.65, 0.48, 0.21, −0.06 |
| 15 | Maddox medians and 1σ (12 bins, spectroscopic columns) | CONFIRMED | maddox15/nmaddox.tex:321–332 |
| 16 | Huang Chabrier, H0 = 70; Papastergis M_b = M_star + 1.4 M_HI | CONFIRMED | huang12/r3.tex:163; papastergis12/bmf_20sep12.tex:171 |
| 17 | Guo+20 central HI table, 7 bins, N_g ≥ 1 | CONFIRMED | guo20/main.tex:290–296 (three more bins to 10^14 exist, :297–299) |
| 18 | Guo h = 0.678; "all masses h^-1 Msun"; +0.169 dex | CONFIRMED as quoted; HI h-scaling COULD NOT CHECK | main.tex:56–57, :281, :302; log10(1/0.678) = 0.1688 |
| 19 | Dev+26 abstract (10^10.5–10^14.5, turnover 10^11.2) | CONFIRMED | dev26/HIGroups_final.tex:175 |
| 20 | Saintonge & Catinella 22: 36% He; slopes 0.79, 0.37; σ = 0.47; knee 10^10.3 | CONFIRMED | saintonge22/ARAA_ISMReview.tex:231, :513, :517 |
| 21 | AM13 form and parameters (8.901, 8.798, 0.640, range 7.4–10.5); σ = 0.05; solar 8.86; MPA-JHU | CONFIRMED | andrews13/ms.tex:1124–1127, tab4.tex:27, ms.tex:1188, :318, :337 |
| 22 | AM13 computed Z/Z_sun | CONFIRMED | 0.073, 0.27, 0.69, 0.91, 1.07, 1.17 |
| 23 | Curti+20 form, Z0, M0, γ, β, scatter 0.07, Chabrier, solar 8.69, range > 7.95 | CONFIRMED | curti20/fmr_new_paper.tex:433, :457, :495, :443, :227, :456, :575. It is a fit to the median MZR |
| 24 | Curti computed Z/Z_sun | CONFIRMED | 0.34, 0.65, 0.86, 1.07, 1.20, 1.25 |
| 25 | Scholte MZR parameters | CONFIRMED (γ error trivia) | main.tex:348, :403–405 |
| 26 | Scholte MZR calibration "Curti-type R23" | WRONG | Nakajima+22, main.tex:274; scatter 0.3 dex vs direct (:283) correct |
| 27 | Scholte MZR binned table (8 rows) | CONFIRMED | main.tex:612–640; fit reproduces all to ≤0.003 dex except 6.40 (7.856 vs 7.955) |
| 28 | Berg+12 5.61 + 0.29 logM, σ = 0.15 | CONFIRMED | berg12/Berg0109.v7.tex:731, :734, :1080 |
| 29 | Berg mass scale | WRONG by omission | Salpeter, :685, :705–706 |
| 30 | Lee+06 5.65 + 0.298 logM, 0.117 dex, −0.25 dex Salpeter→Chabrier | CONFIRMED (N: see item 6) | lee06/paper.tex:625, :628, :604–606 |
| 31 | Tremonti polynomial, range 8.5–11.5, ±0.10, Kroupa, solar 8.69; Z = 1.8, 2.7 Z_sun | CONFIRMED | tremonti04/ms.tex:823–824, :827–828, :819, :640, :452; recomputed 1.83, 2.65 |
| 32 | Berg/AM13/Scholte at 10^8 = 0.17/0.27/0.36 | CONFIRMED | recomputed |
| 33 | SC22 MS equation | CONFIRMED | saintonge22/ARAA_ISMReview.tex:490; scatter 0.2–0.3 (:484) |
| 34 | Leroy+19 MS, range 9.5–11, ±0.36 dex, Kroupa | CONFIRMED | leroy19/main.tex:922, :919, :925, :269 |
| 35 | Saintonge+16 cubic, ±0.4 dex | CONFIRMED | saintonge16/ms.tex:246, :249 |
| 36 | Saintonge+16 IMF Kroupa | WRONG | Chabrier, ms.tex:103, :134 |
| 37 | Speagle+14 equation, range 9.7–11.1, scatter 0.2, Kroupa | CONFIRMED | speagle14/ms_emulateapj.tex:614–615, :619, :786, :85 |
| 38 | Popesso+23 equation and a0–a4, H0 = 70, Kroupa, range 8.7–11.3, 0.09 dex | CONFIRMED | popesso23/mnras_template.tex:413, :432–436, :141, :249, :383, :417 |
| 39 | MS computed values (5 relations), t = 13.47 Gyr | CONFIRMED | all reproduced to 0.01; S16 (not tabulated in report) gives −1.42, −0.65, −0.04, 0.17, 0.30 |
| 40 | RV15 AGN and E+classical-bulge fits, pivots, scatters, Zibetti masses | CONFIRMED | reines15/ms.tex:382–405, :198 |
| 41 | Greene+20 five M_BH–M_star fits, pivot 3e10, Bell+03 masses | CONFIRMED | greene20/ARAA.tex:3815–3819, :3823, :707, :709 |
| 42 | Kormendy & Ho eq. 10 | CONFIRMED | kormendy13/ar4.tex:3717–3720 |
| 43 | BH computed values | CONFIRMED | all reproduced |
| 44 | Werk+14 > 6.5e10 within R_vir | CONFIRMED | werk14/cgm_mass.tex:209–210 |
| 45 | Prochaska+17 (9.2 ± 4.3)e10 to 160 kpc; median [Z/H] = −0.51; anti-correlation with N_HI | CONFIRMED | prochaska17/coshalos_patchup_astroph.tex:17–18, :1473–1474, :26, :685, :752 |
| 46 | Tumlinson+17 quotes (Stern 1.3 ± 0.4e10; OVI > 2e9; Anderson & Bregman) | CONFIRMED as secondary quotes | tumlinson17/circumgalactic-medium.tex:413, :424, :446; originals not checked |
| 47 | Miller & Bregman 2.7–4.7e10 (<250 kpc), 2.7–9.1e10 (within R_vir, all fits), Z = 0.3, log T = 6.3 | CONFIRMED | miller15/xray_line_emission_fin_astroph.tex:457, :1052, :316, :156 |
| 48 | Bregman+18 (2.8 ± 0.5)e10, β ≈ 0.5 | CONFIRMED | bregman18/ms_March2018_emulateApJ2.tex:674–676 |
| 49 | Faerman+17 1.2e11, Z' = 0.5 | CONFIRMED (line citation wrong) | faerman17/hot_halo_s4.tex:587, :561 |
| 50 | Bregman+22 (0.98 ± 0.28)e11 at 3e6 K, M_h ≈ 2e12, 50–60%, 11 galaxies | CONFIRMED | bregman22/SZ_galaxies_ApJ.tex:582, :588, :633, :640, :424 |
| 51 | Butsky+23 κ_min formula and 10^30–31, >50–100 kpc, 1000 km/s | CONFIRMED | butsky23/main.tex:214, :139, :318, :229 |
| 52 | Ackermann N, α, ε, (1.3 ± 0.3)e39 | CONFIRMED | ackermann12/subsec_cr.tex:376–397; 1.85e39/1.343^1.16 = 1.31e39 |
| 53 | Repo constants match Ackermann | CONFIRMED | gas_regulator/fit.py:33–35 (1.85e39, 1.16, 1.7*0.79). Note the paper's table gives β = 39.28, α = 1.17 (N = 1.91e39), 0.013 dex from the text values the repo uses |
| 54 | Ackermann regression table (full and no-AGN), SFR–L_IR conversion, 0.79 factor | CONFIRMED | table_regression.tex (EM columns); subsec_multiwavelength.tex:28, :41 |
| 55 | Ackermann Local Group table incl. MW 8.2 ± 2.4, 14 ± 7 | CONFIRMED | table_local_group.tex |
| 56 | Ajello+20 four fits, dispersion 0.30, band 0.1–800 GeV | CONFIRMED | ajello20/sfg.tex:739, :929–940, :767, :282–283 |
| 57 | Ajello detected-galaxy table (11 galaxies) | CONFIRMED | sfg.tex:430–440 |
| 58 | Kornecki+20 three fits and dispersions; Chabrier ε = 0.79; index difference 0.14 | CONFIRMED | kornecki20b/aa.tex:213, :186, :217 |
| 59 | Kornecki+20 per-galaxy table (15 rows incl. MW 1.90 ± 0.04, 38.91 ± 0.13) | CONFIRMED | aa.tex:113–127 |
| 60 | Kornecki+22 refit 1.42 ± 0.17, 39.21 ± 0.15 | CONFIRMED | kornecki22/aa.tex:208 |
| 61 | Repo vs Kornecki vs observed at SMC/LMC SFRs | CONFIRMED | SFR 0.027: repo 37.30, BF 36.90; SFR 0.2: 38.31, 38.08 |
| 62 | "Ajello combined within 0.06 dex of repo"; "MW 0.4–0.5 below all relations" | PARTLY WRONG | see discrepancy 5 |
| 63 | Strong+10 6.72–10.3e38 | CONFIRMED | strong10/ms.tex:632 |
| 64 | Licquia & Newman 1.65 ± 0.19, Kroupa; Chomiuk & Povich 1.9 ± 0.4 | CONFIRMED | licquia15/mstar_sfr_paper.tex:251, :284; chomiuk11/ms.tex:20 |
| 65 | Wang+16 D_HI–M_HI fit, rms 0.06, diameter at 1 Msun/pc^2, Σ_c = 5.07; D in kpc | CONFIRMED | wang16/MDHI.tex:232, :235, :237, :77, :81, :95. Note 5.07 follows only for slope exactly 0.5; the fit as written gives 4 M/(π D^2) ≈ 3.8 at 10^9 |
| 66 | Wang computed D_HI | CONFIRMED | 1.8, 5.7, 18.2, 58.5 kpc |
| 67 | Shen+03 late-type fit (α, β, γ, M0, σ1, σ2), h = 0.7, z-band Sérsic R50 | CONFIRMED | shen03/paper.tex:955–956, :990–995, :601, :967 |
| 68 | Lange+15 a, b for Sérsic and (u−r) cuts (r band), semi-major radii, Chabrier, H0 = 70; S03 range ≳ 8.8 | CONFIRMED | lange15/GAMA_MSR_subv03.tex:482, :493, :365, :59, :202, :163, :684 |
| 69 | Size computed values; σ_lnR → 0.20, 0.15 dex | CONFIRMED | Shen 1.32, 1.83, 2.66, 3.42; Lange 1.33, 2.15, 3.49, 4.44 |
| 70 | IMF mass factors M_K = 1.06 M_C = 0.62 M_S (+0.03, −0.21 dex) | CONFIRMED | popesso23:277–279; speagle14:181–183; Salpeter→Chabrier = 0.233 dex |
| 71 | xCOLD GASS catalogue M_H2 includes He; H0 = 70 | CONFIRMED | saintonge17/xCOLDGASS.tex:291, :91 |
| 72 | Helium factors, R_mol 0.12–0.3 (+0.05 to +0.11 dex), f_CGM 0.3–0.6 | CONFIRMED | arithmetic reproduced |
| 73 | Behroozi log M_star at 6 halo masses | CONFIRMED | re-ran repo module read-only: 6.58, 7.52, 8.55, 9.47, 10.34, 10.78 |
| 74 | Repo Z_sun = 0.0134 | CONFIRMED | gas_regulator/constants.py:24 |

## Cross-checks between relations
- MZR at 10^9 / 10^10 (12+log O/H): AM13 8.53/8.72, Curti 8.50/8.72, Scholte 8.49/8.71, Lee 8.33/8.63, Berg 8.22/8.51, Tremonti 8.63/8.95. The three T_e-anchored SDSS/DESI relations agree to 0.04 dex; the dwarf linear fits are 0.2–0.3 dex lower at 10^9 (outside their calibrated range there); Tremonti is 0.1–0.23 dex higher. No sign of a transcription error.
- Main sequences at 10^10: −0.15, −0.17, −0.17, −0.04 (S16), −0.13, −0.05; all within 0.13 dex, SFR ≈ 0.7–0.9 Msun/yr.
- Per-galaxy gamma-ray luminosities differ between papers although each is transcribed correctly: M31 38.66 (Ackermann, Ajello) vs 38.21 (Kornecki, from its own flux and distance: 2.29e-12 at 0.77 Mpc gives 38.21); LMC 37.67 / 37.50 / 37.77. Pick one source if individual Local Group points are fitted.

## Not checked
- Journal versions, and whether each downloaded source is the latest arXiv version (identity checked by title and id only).
- Original papers behind secondary quotes (Stern+16, Anderson & Bregman 2010, Tumlinson+11).
- Items the report itself marks NOT VERIFIED and which the sources do not state: xGASS population scatter; IMF of AM13, Shen+03 and Maddox+15 masses; H2 below 10^9; HI/stellar size ratio; O depletion; Lange+15 and Berg+12 fitted mass ranges; normalisations of the SC22 gas fits.
- Saraf+24 and the body of Dev+26 (the report extracts no numbers from them); Huang+12 and Papastergis+12 beyond the two quoted lines.
- Whether Shen+03 radii are "circularised" and the report's explanation of the Shen–Lange offset.
- The report's section 9 ranking and physical reasoning (judgement, not data).
