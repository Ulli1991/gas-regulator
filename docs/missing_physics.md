# Missing physics in the CGM gas-regulator: assessment

> A literature survey written by an AI research agent in December 2026, before the
> `fire2` model, the fountain and the revised cosmic-ray terms were added; the
> statements about "the baseline code" describe the code at that time. Each claim
> carries an evidence tag (Section 0). References tagged [V] or [V-abs] were checked
> against arXiv titles or abstracts only, not the full papers, and [M] items are from
> memory and unverified. Check a number against its source before relying on it.

## 0. Scope, sources and evidence tags

Read in full for this survey: `gas_regulator/physics.py`, `parameters.py`, `cooling.py` and `README.md` of this repository, the Carr+23 and Pandya+23 LaTeX sources, and the `README.md` and `docs/model.md` of CC85_turbulence.

Evidence tags:
- **[V]** arXiv number and title checked against the arXiv API in this session.
- **[V-abs]** number or claim taken from the abstract fetched in this session.
- **[V-src]** read directly in the code or the two paper sources.
- **[M]** from my memory, not verified here; treat as a pointer.
- **[E]** my own order-of-magnitude estimate (flat LCDM, h = 0.7, Δ = 200c, the code's Dekel+09 accretion fit integrated backwards).

Reference numbers for the two target halos [E]:

| M_halo(z=0) | r_vir | V_vir | T_vir (code convention) | R_vir/V_vir | M at z = 2 / 4 / 6 |
|---|---|---|---|---|---|
| 1e10 | 44 kpc | 31 km/s | 3.5e4 K | 1.4 Gyr | 5.1e9 / 2.8e9 / 1.7e9 |
| 1e12 | 206 kpc | 144 km/s | 7.6e5 K | 1.4 Gyr | 2.7e11 / 9.4e10 / 4.0e10 |

- R_vir/V_vir is about 0.1 t_H at every redshift: 0.47 Gyr at z = 2, 0.14 Gyr at z = 6.
- SN energy over binding energy, E_SN / (f_b M V²/2), with E_SN = 1e49 erg per Msun formed and Behroozi-like M*: about 3 at 1e10 (M* = 3e6), about 12 at 1e11, about 25 at 1e12 [E].
- This ratio is why Carr needs η_E of order 1 in dwarfs. It also means dwarf predictions depend on every order-unity factor in how wind energy couples to the CGM.

### Three new papers you should know about
- **Pandya et al. 2026, "Introducing sapphire", arXiv:2604.06318 [V-abs].** A public, differentiable, GPU JAX SAM that implements the Pandya+23 ODE system. It finds SN energy loading is the key parameter and that the z = 0 SMHM relation alone cannot constrain most parameters. The abstract names missing satellites, black holes and multiphase atmosphere physics as the main caveats. It is the natural cross-check for your full Pandya mode. I did not inspect its repository.
- **Voit et al. 2024, "Equilibrium States of Galactic Atmospheres" I and II, arXiv:2406.07631 and 2406.07632 [V-abs]** (Carr, Pandya and Bryan are co-authors). A "minimalist regulator" that tracks all mass and energy of a halo's baryons, including gravitational potential energy and gas pushed beyond r_vir. Self-regulation is by atmospheric expansion, not unbinding. SN feedback fails to expand atmospheres in high-mass halos ("contraction crisis"), which motivates AGN.
- **Sipma et al. 2026, arXiv:2611.37499 [V-abs].** A semi-analytic evolving hot Milky Way CGM. Without feedback the cooling inflow is 0.1–0.7 Msun/yr, and 1e41–1e41.75 erg/s of mechanical heating balances it. A useful z = 0 benchmark at 1e12.

### What I found in the baseline code [V-src]
1. **Net photoheating is discarded.** `cooling_rate` clips net heating to zero (`physics.py` line 95). Λ is evaluated at one density (0.3 r_vir) and applied to an n² integral.
2. **No UVB accretion suppression** (no f_UV).
3. **Loadings are acausal.** η_M and η_E depend on M_halo(z = 0), not on the instantaneous state (`loadings`, lines 115–121).
4. **Halo growth** is the mean net Dekel+09 rate, with fixed `c_NFW = 10`.
5. **No fountain.** Wind mass enters a well-mixed CGM instantly.
6. **Halo outflow never returns.** Z_IGM is a constant.
7. **Cosmic rays** (lines 194–199): the only loss is E_CR κ / r_vir². At κ = 3e28 and r_vir = 206 kpc that is a 430 Gyr timescale [E], so CRs only leave by venting in `dE_out`. There is no hadronic, streaming or adiabatic term, no gas heating, and CR pressure enters only through `use_nfw_ts`.
8. **Energies are summed unweighted.** The overpressure test uses E_th + E_kin + E_CR, and `v_CR = sqrt(2 E_CR / M)`.
9. **Chemistry** is instantaneous recycling (f_rec = 0.4), with one yield and no stellar metal reservoir.
10. **Star formation** uses all ISM gas, with t_dep(M*, z).
11. **Only the z = 0 cooling table is bundled.** Without the full tables the UVB evolution is absent. The default tables are the ones that are not the `nocompton` variants, so Compton cooling is also absent at high z unless the full set is installed.

## 1–2. Missing processes

Each entry gives why it matters, references, how it enters the ODEs, and a test.

### A. Accretion and halo growth

**A1. Gross versus net accretion, pseudo-evolution, assembly scatter.**
- Why: the code feeds f_b × (mean net dM/dt). At z < 1 a large part of the growth of 1e10–1e12 halos at fixed Δρ_crit is pseudo-evolution, meaning the boundary moves but no matter flows (Diemer, More & Kravtsov 2013, arXiv:1207.0816 [V]; the size of the effect is [M]). The model nevertheless injects that mass with specific energy e_vir.
- Mitchell & Schaye 2022 (arXiv:2103.10966 [V-abs]) show that the evolution of the SMHM relation nearly vanishes if first-infall mass replaces M200.
- Pandya+23 use gross inflow from merger trees for this reason [V-src].
- Scatter in mass accretion history at fixed mass is the main source of SMHM scatter in dwarfs (Rey+19 EDGE, arXiv:1909.04664 [V title]).
- ODE: replace `halo_accretion` with a parametric history per halo. Diffmah (Hearin+21, arXiv:2105.05859 [V-abs]) is JAX, has 3 parameters per halo, is accurate to 0.1 dex for M0 > 1e11, and has a population model. Split dM/dt into physical inflow and boundary motion. Draw c(M, z) from Diemer & Joyce 2019 (arXiv:1809.07326 [V]) or Correa+15 (arXiv:1502.00391 [V]).
- Parameters: none are free if histories are sampled.
- Test: reproduce the Behroozi+19 scatter (arXiv:1806.07893 [V]). Check that M*(z) tracks become insensitive to start redshift once the early history is right. This bears directly on your η_E start-redshift result.
- Cost: cheap to moderate.

**A2. UV background and reionisation suppression of accretion.**
- Why: Okamoto, Gao & Theuns 2008 (arXiv:0806.0378 [V-abs]) find the characteristic mass at which halos have lost half their baryons is M_c = 6.5e9 Msun/h at z = 0 (V_c = 25 km/s).
- With their fitting form f_UV = [1 + (2^(α/3) − 1)(M/M_c)^(−α)]^(−3/α), α = 2 [M for the form], a 1e10 halo has f_UV of about 0.5 at z = 0, and 0.8 at M = 2 M_c [E].
- Pandya+23 quote a filtering mass rising from about 1e8 at z = 4 to about 8e9 at z = 0 [V-src]. So the 1e10 progenitor (2.8e9 at z = 4) is unaffected early and loses up to half of its late accretion.
- At 1e12 the effect is nil.
- Other references: Gnedin 2000 (astro-ph/0002151 [V]); Noh & McQuinn 2014 (arXiv:1401.0737 [V]); Benitez-Llambay & Frenk 2020 (arXiv:2004.06124 [V-abs]: full occupation above 5e9, gas below in thermal equilibrium with the UVB); Katz+20 (arXiv:1905.11414 [V]).
- ODE: `dM_in = f_b f_UV(M, z) f_prevent dM_halo`. Better is Okamoto's criterion: no accretion when T_eq(ρ at r_vir) > T_vir.
- Parameters: z_reion and the M_c(z) table. No free parameters once a UVB is chosen.
- Test: baryon fractions against M at z = 0 in Okamoto+08. The limit M ≫ M_c gives f_UV → 1.
- Cost: cheap.

**A3. Cold-mode (filament) accretion that bypasses the CGM.**
- Why: below about 1e11.5, and for all masses at z ≳ 2, much gas never shocks. References: Birnboim & Dekel 2003 (astro-ph/0302161 [V]); Kereš+05 (astro-ph/0407095 [V]); Dekel & Birnboim 2006 (astro-ph/0412300 [V]); Dekel+09 (arXiv:0808.0553 [V]); stream survival in Mandelker+20 (arXiv:1910.05344 [V]).
- Stern+20 (arXiv:1909.07402 [V-abs]) move the criterion to the galaxy scale. A hot mode exists only if t_cool > t_ff at R_circ, with a maximum hot accretion rate Mdot_crit ≈ 0.7 (v_c/100 km/s)^5.4 (R_circ/10 kpc)(Z/Zsun)^(−0.9) Msun/yr.
- The one-zone model mimics cold mode only through a short t_cool. It still thermalises the inflow energy and mixes the metals.
- ODE: route a fraction f_stream of dM_in directly to M_ISM or to a cold CGM reservoir (B2), carrying Z_IGM and no thermal energy. Take f_stream = S(Mdot_in / Mdot_crit), a smooth step.
- Parameters: the step width and R_circ (needs J).
- Test: hot and cold accretion fractions against M and z in van de Voort+11 (arXiv:1011.2491 [V]), Nelson+13 (arXiv:1301.6753 [V]), Faucher-Giguère+11 (arXiv:1103.0001 [V]).
- Cost: moderate.

**A4. A physical preventive-feedback model with memory.**
- Why: `f_prevent` is an instantaneous ratio of two energy fluxes (lines 180–184) and has no state. Pandya+23 abandoned it for a fitted logistic in V_vir, because matching FIRE would need an unknown coupling parameter [V-src].
- Simulations: Tollet+19 (arXiv:1902.03888 [V-abs]) find winds divert inflow out to about 6 r_vir, the main reason for the low baryon content of the smallest dwarfs. Mitchell & Schaye 2022 (arXiv:2112.08244 [V-abs]) find prevented gas is about half the baryon budget below 1e11 and absent above 1e12. Wright+24 (arXiv:2402.08408 [V-abs]) find outflows reach 2–3 R200 in EAGLE and SIMBA but recycle inside R200 in TNG, and that outflow reach sets inflow prevention.
- Theory: pre-heating entropy models in Oh & Benson 2003 (astro-ph/0212309 [V]) and Lu, Mo & Wechsler 2015 (arXiv:1402.2036 [V-abs]).
- ODE: add a circum-halo reservoir between r_vir and about 2–3 r_vir, with states M_ext and E_ext. It receives the halo outflow and the cosmic inflow, and feeds the CGM at a rate suppressed when its specific entropy or energy exceeds the virial value. This replaces α_prevent with a coupling efficiency and a shell extent. It also gives outflows a place to return from (see section 4, formulation D).
- Test: f_prevent(M) from Pandya+20 (arXiv:2006.16317 [V]) and Mitchell & Schaye; the closure radius in Ayromlou+23 (arXiv:2211.07659 [V]).
- Cost: moderate. High impact for dwarfs.

**A5. Thermalisation of accretion energy.**
- Why: Pandya's f_thermal^accretion is a FIRE fit. Ji+21 (arXiv:2011.04706 [V-abs]) show CR-dominated halos have no virial shock, so this must couple to the CR state.
- ODE: a physical version follows from A3: the stream fraction is kinetic, the shocked fraction thermal.
- Cost: cheap once A3 exists.

### B. CGM structure and multiphase gas

**B1. Radial structure (two or three zones).**
- Why: Pandya's own leading explanation for the too-abrupt thermalisation transition [V-src]. Stern+21 (arXiv:2006.13976 [V]) find outside-in virialisation of the inner CGM, finishing at about z = 0.5 at 1e12, and tie it to disc settling and the end of bursty star formation (Gurvich+23, arXiv:2203.04321 [V]; Hafen+22, arXiv:2201.07235 [V]; Hopkins+23, arXiv:2301.08263 [V]). Lochhaas+23 (arXiv:2206.09925 [V-abs]) find thermal pressure dominates only beyond about 0.25 R200, with turbulence and rotation supporting the inside.
- ODE: duplicate (M, E_th, E_kin, M_Z) for inner (0.1–0.3 r_vir) and outer zones, with exchange fluxes. Alternatively embed a steady cooling-flow profile (Stern+19, arXiv:1906.07737 [V-abs]: a one-parameter family fixed by Mdot or M_CGM).
- Parameters: zone boundary, mixing time.
- Test: FIRE f_thermal(r, t); Stern+19 for the Milky Way (t_cool/t_ff about 10 at Mdot = SFR).
- Cost: expensive. Top impact at 1e12.

**B2. A cold CGM phase.**
- Why: COS-Halos finds a cool (1e4 K) CGM mass of order 1e10–1e11 Msun around L* galaxies (Werk+14, arXiv:1403.0947 [V]; value [M]). Cold gas changes the hot-phase density and therefore the cooling.
- Physics: precipitation at t_cool/t_ff ≲ 10 (McCourt+12, arXiv:1105.2563 [V]; Sharma+12, arXiv:1106.4816 [V]; Voit+17, arXiv:1607.02212 [V]); mixing-layer growth and destruction (Gronke & Oh 2018, arXiv:1806.02728 [V]; Fielding+20, arXiv:2003.08390 [V]; Tan+21, arXiv:2008.12302 [V]; Gronke+22, arXiv:2107.13012 [V]); infall braking (Tan+23, arXiv:2210.06493 [V]).
- Reservoir models: Maller & Bullock 2004 (astro-ph/0406632 [V]); Faerman & Werk 2023 (arXiv:2302.00692 [V]).
- ODE: new state M_cold (with M_Z,cold).
- Sources: precipitation M_CGM g(t_cool/t_ff) / t_cool, the cold stream fraction (A3), the cold wind flux from the CC85 closure, satellite stripping (H).
- Sinks: infall to the ISM on a drag-limited time of a few t_ff; destruction to the hot phase at 1/t_destroy; growth by mixing, which draws hot mass and is the same t_grow / t_destroy algebra as `docs/model.md`.
- The hot-phase n² cooling then uses M_hot only.
- Parameters: cloud size or t_grow prefactor, precipitation threshold, drag factor.
- Test: cool mass fractions in Faerman & Werk; SMAUG comparisons (Fielding+20, arXiv:2006.16316 [V]).
- Cost: moderate to expensive. It is also the home for fountain formulation C.

**B3. Gravitational potential energy and expansion instead of unbinding.**
- Why: the model tracks thermal energy only. Everything above e_vir M is vented in a sound-crossing time and lost forever. Carr's own footnote says returning gas would need a smaller f_prevent, and that the specific energy of halo outflows is uncertain and could move dwarfs toward t_cool/t_ff of about 10 [V-src]. Voit+24 is the analytic treatment.
- ODE: track E_grav, or equivalently a CGM outer radius r_CGM as a state. Heating does P dV work and lifts gas, and gas beyond r_vir is kept (A4). At the least, expose e_out = ξ_out e_CGM (Pandya's fixed parameter [V-src]).
- Parameters: ξ_out.
- Test: Voit+24 algebraic equilibria, in which the SFR becomes insensitive to η_M and rises with η_M when it matters.
- Cost: cheap for ξ_out, moderate for the full treatment. High impact in dwarfs.

**B4. Cooling-flow energetics and the angular-momentum barrier.**
- Why: the model takes Mdot_cool = M / (E / L_cool + t_ff). In a steady cooling flow, radiative losses are balanced by compressive heating and the drop in potential (Stern+19), so Mdot ≈ L_cool / (enthalpy + Δφ). For gas flowing from about r_vir to 0.1 r_vir in a near-isothermal potential, Δφ is of order one to two times the thermal energy, so the present formula overestimates Mdot per unit L_cool by about a factor 2 [E].
- Rotating hot inflows cool only at R_circ, about 15 kpc for the Milky Way (Stern+24, arXiv:2306.00092 [V-abs]).
- ODE: add a gravitational work source to E_th proportional to Mdot_cool Δφ, or equivalently divide by (h + Δφ).
- Parameters: none.
- Test: Stern+19 solutions; the Sipma+26 Milky Way inflow of 0.1–0.7 Msun/yr.
- Cost: cheap.

**B5. Turbulence physics.**
- Why: Pandya list as open the scaling of R_turb with M and z (their logistic with a 7 Gyr pivot is arbitrary), faster dissipation when supersonic, and bulk flows counted as turbulence [V-src].
- Further drivers they name: satellite motions and dynamical-friction heating. Rotation and bulk inflow are support terms distinct from turbulence.
- ODE: tie R_turb to the dominant driver. Use r_vir when accretion dominates the kinetic input, R_max when winds dominate, weighted by the two kinetic input rates. This removes the explicit time dependence.
- Test: FIRE E_kin(t); FOGGIE structure functions.
- Cost: cheap.

### C. Cooling and heating

**C1. Photoheating, updated UVB, local radiation.**
- Why: clipping net heating removes the mechanism Pandya+23 credit for the early thermalisation of 1e10 halos [V-src]. For a 1e10 halo T_vir = 3.5e4 K is within a factor 2–3 of the photoionisation equilibrium temperature at n_H of 1e-5 to 1e-4 [M], so net Λ goes to zero and the cooling flow should stall.
- Updates: Faucher-Giguère 2020 UVB (arXiv:1903.08657 [V]); Ploeckinger & Schaye 2020 tables with self-shielding (arXiv:2006.14322 [V]); Haardt & Madau 2012 (arXiv:1105.2039 [V]).
- Local sources: Kannan+16 (arXiv:1505.06202 [V]); Obreja+19 (arXiv:1909.00832 [V]); Cantalupo 2010 [M, ID not verified].
- ODE: allow dE_cool < 0. Integrate cooling (n²) and heating separately over the profile rather than at one radius. Optionally add J_local proportional to SFR / r².
- Parameters: an escape fraction, only if local sources are added.
- Test: equilibrium T(n) of the tables; the Benitez-Llambay & Frenk hydrostatic halos.
- Cost: cheap. High impact in dwarfs.

**C2. Compton cooling.**
- Why: t_Compton ≈ 2.2e12 yr (1+z)^(−4) for ionised gas, which is 0.9 Gyr at z = 6 (equal to t_H) and 0.2 Gyr at z = 9 [E].
- It is included only if the z-dependent Wiersma tables are installed. Pandya set Λ = 0 above z = 8.99 [V-src].
- Relevant only for starts at z > 6.
- Cost: cheap (ship the tables or add the analytic term).

**C3. Non-equilibrium ionisation and AGN fossil zones.**
- References: Gnat & Sternberg 2007 (astro-ph/0608181 [V]); Oppenheimer & Schaye 2013 (arXiv:1302.5710 and 1303.0019 [V]); Oppenheimer+18 (arXiv:1705.07897 [V]).
- Why: changes Λ by factors of a few at 1e4–1e5.5 K. That is second order for masses, and matters for O VI predictions.
- Low priority.

**C4. Thermal conduction and viscosity.**
- Why: Spitzer conduction scales as T^(5/2), so it matters for T ≳ 3e6 K halos (groups) and for cloud evaporation (Brüggen & Scannapieco 2016, arXiv:1602.01843 [V]; Armillotta+17, arXiv:1608.05416 [V]). Hopkins+20 (arXiv:1905.04321 [V-abs]) find small effects on bulk galaxy properties from dwarfs to the Milky Way.
- Low priority. It enters B2 through t_destroy.

**C5. Late-time stellar heating.**
- Why: with a t^(−1.1) delay-time distribution and 1.3 SNe Ia per 1000 Msun formed (Maoz & Graur 2017, arXiv:1703.04540 [V-abs]), a Milky Way with 8e10 Msun formed has about 2e-3 Ia per year, or 7e40 erg/s [E]. Core-collapse input at SFR = 2 is η_E × 6e41 = 3–6e40 erg/s for η_E = 0.05–0.1 [E]. The two are comparable today, and Ia explode in low-density gas so they couple well.
- AGB ejecta thermalisation scales as Mdot* σ² and is about 1e40 erg/s [E] (Conroy+15, arXiv:1406.3026 [V-abs], show it matters above 1e12.5).
- ODE: see G1.
- Cost: cheap. Matters at 1e12 for z < 1. Negligible relative to η_E of order 1 in dwarfs.

### D. Feedback channels

**D1. Causal SN loadings.**
- Why: loadings should depend on local state (Σ_SFR, Σ_gas, Z, V_esc), not on M_halo(z = 0).
- Evidence: TIGRESS (Kim+20, arXiv:2006.16315 [V-abs]): cool mass loading of 1–100 at launch, decreasing with Σ_SFR, most of it falling back in massive galaxies; the hot phase carries about 10% of the SFR in mass and most of the energy. Li & Bryan 2020 (arXiv:1910.09554 [V-abs]): hot specific energy nearly invariant over 4 dex of Σ_SFR, η_E,h / η_Z,h about 0.5, hot outflows unable to escape halos above about 1e12. Others: Fielding+18 (arXiv:1807.08758 [V]); Hu 2019 (arXiv:1805.06614 [V]); Steinwandel+24 (arXiv:2212.03898 [V]); Kim+20 TWIND (arXiv:2010.09090 [V]).
- Observations favour low mass loading: McQuinn+19 (arXiv:1910.04167 [V]); Marasco+23 (arXiv:2209.02726 [V-abs]: about 0.02 at M* = 1e8); Chisholm+17 (arXiv:1702.07351 [V]); Xu+22 (arXiv:2204.09181 [V]).
- This is the job of the CC85 closure (section 3).

**D2. SN delay and pre-SN feedback.**
- Why: SNe arrive 3–40 Myr after star formation. At z > 6 that exceeds galactic dynamical times and gives overshoot and bursts, with time-averaged star formation efficiency up to 10 times higher (Furlanetto & Mirocha 2022, arXiv:2109.04488 [V-abs]). Early feedback reduces SN clustering and therefore outflow loading (Smith+21, arXiv:2009.11309 [V]; Stinson+13, arXiv:1208.0002 [V]).
- ODE: a "pending energy" reservoir, dE_pend/dt = e_SN SFR − E_pend / τ_SN, with wind power proportional to E_pend / τ_SN. This is the linear-chain trick: no delay differential equation is needed and it stays differentiable. Use two or three stages for a sharper kernel.
- Parameters: τ_SN of about 10–20 Myr.
- Cost: cheap. Matters at high z and in dwarfs, and is directly relevant to the start-redshift sensitivity.

**D3. Does wind energy couple, or punch through?**
- Why: Carr and Pandya deposit all of η_E into a well-mixed CGM. Fielding+17 (arXiv:1606.06734 [V]), the bubble models of Lochhaas+18 (arXiv:1804.00741 [V]) and Sarkar+15 (arXiv:1409.4874 [V]) show the outcome depends on wind ram pressure against CGM pressure. For a dwarf, v_B of 500–1000 km/s against V_vir of 31 km/s means the wind can leave carrying its energy, heating little.
- ODE: compute the termination-shock radius r_ts = sqrt(pdot_wind / (4π P_CGM)). The energy thermalised in the CGM is f_couple(r_ts / r_vir) × Edot_wind. The rest goes to the external reservoir (A4).
- Parameters: one shape parameter.
- Test: Fielding+17 idealised halos; Voit+24, in which the coupled fraction is the controlling quantity.
- Cost: moderate. The top uncertainty for dwarfs.

**D4. AGN.**
- Why: E_BH = 0.1 M_BH c² is 7e59 erg for 4e6 Msun and 6e60 erg for 1e7.5 Msun, against a baryon binding energy of 3e58 erg at 1e12 [E]. Even at 5% coupling it is of order one or more.
- Evidence: EAGLE halo gas fractions at L* anticorrelate with M_BH (Davies+19, arXiv:1810.07696 [V-abs]; Davies+20, arXiv:1908.11380 [V]; Oppenheimer+20, arXiv:1904.05904 [V]). TNG: Zinger+20 (arXiv:2004.06132 [V]); Terrazas+20 (arXiv:1906.02747 [V]).
- Analytic: Bower+17 (arXiv:1607.07445 [V-abs]) trigger black-hole growth when the SN outflow stops being buoyant, at about 1e12; Voit+20 (arXiv:2006.09381 [V]). In SAMs: Croton+06 (astro-ph/0508046 [V]); Bower+06 (astro-ph/0511338 [V]); Somerville+08 (arXiv:0808.1227 [V]).
- Dwarfs: still debated (Dashyan+18, arXiv:1710.05900 [V]; Sharma+20, arXiv:1912.06646 [V]).
- ODE: new state M_BH. Growth is ε_acc × Mdot_cool (or the cold-phase infall of B2) × S(M_halo or t_cool/t_ff), which is the Bower switch. Heating is ε_r ε_c Mdot_BH c², split into thermal, kinetic and CR parts.
- Parameters: seed mass, ε_acc, ε_c, switch scale.
- Test: M_BH–M_halo relation; f_gas(M_halo) from eROSITA stacks (Zhang+24, arXiv:2401.17308 [V]) and SZ (Bregman+22, arXiv:2107.14281 [V]); FRB baryon partition (Connor+24, arXiv:2409.16952 [V]).
- Cost: moderate. Needed to interpret anything at or above 1e12.

**D5. Cosmic rays.** See section 5.

**D6. Magnetic fields.**
- Why: negligible for bulk masses (Hopkins+20 [V-abs]), but they set v_A for CR streaming, suppress conduction and mixing, and change the outcome of thermal instability (Ji+18, arXiv:1710.00822 [V]). CGM field strengths: Pakmor+20 (arXiv:1911.11163 [V]); van de Voort+21 (arXiv:2008.07537 [V]).
- ODE: no state. Parameterise β or B(n) for use in section 5.

### E. Recycling and fountains
See section 4.

### F. ISM and star formation

**F1. Molecular or pressure-regulated star formation.**
- Why: Carr use all ISM gas and an empirical t_dep(M*, z), and their Appendix A shows the gas-fraction relation is set almost entirely by that choice [V-src]. At low Z and low Σ, H2 formation fails and t_dep reaches tens of Gyr.
- References: Krumholz, McKee & Tumlinson 2009 (arXiv:0811.0004 [V]); Krumholz 2013 (arXiv:1309.5100 [V]); Krumholz & Dekel 2012 (arXiv:1106.0301 [V]: metallicity-dependent quenching in small high-z galaxies); Gnedin & Kravtsov 2011 (arXiv:1004.0003 [V]); Blitz & Rosolowsky 2006 (astro-ph/0605035 [V]); Ostriker+10 (arXiv:1008.0410 [V]); Ostriker & Kim 2022 (arXiv:2206.00681 [V]); Semenov+17 (arXiv:1704.04239 [V]).
- ODE: SFR = f_H2(Σ_gas, Z_ISM) M_ISM / t_dep,H2 with t_dep,H2 of about 1–2 Gyr [M] (Bigiel+08, arXiv:0810.2541 [V]; Saintonge+17, arXiv:1710.02157 [V]; Tacconi+18, arXiv:1702.01140 [V]). Needs Σ_gas, so needs a disc size (J).
- Parameters: clumping factor.
- Test: HI and H2 fractions against M*; the mass–metallicity relation.
- Cost: moderate. Changes dwarf gas fractions by factors of several.

**F2. Bursty star formation.**
- Why: bursty at all masses at z ≳ 1 and in dwarfs always (Faucher-Giguère 2018, arXiv:1701.04824 [V-abs]; Sparre+17, arXiv:1510.03869 [V]; Muratov+15, arXiv:1501.03155 [V-abs]: loading of about 10 at high z falling well below 1 at low z in L* progenitors; El-Badry+16, arXiv:1512.01235 [V]). Cooling, venting and coupling are nonlinear in SFR, so a smooth model with the same mean gives different answers. Pandya list this [V-src].
- ODE: either D2 (deterministic overshoot), or an SDE (diffrax supports SDEs) with Ornstein–Uhlenbeck noise on ln SFR, with power spectra from Caplar & Tacchella 2019 (arXiv:1901.07556 [V]) and Tacchella+20 (arXiv:2006.09382 [V]). The burst amplitude should switch off when the inner CGM virialises.
- Parameters: σ_burst, τ_burst.
- Test: Hα/UV ratios; main-sequence scatter.
- Cost: moderate.

**F3. ISM energy and turbulence, and a non-star-forming HI reservoir.**
- References: Krumholz+18 (arXiv:1706.00106 [V]); Ginzburg+22 (arXiv:2202.12331 [V]); Forbes+14 (arXiv:1311.1509 [V]); Forbes+19 (arXiv:1810.12919 [V]).
- Lower priority. An outer HI disc reservoir fixes dwarf gas fractions more cheaply.

### G. Chemical evolution

**G1. Non-instantaneous return, SN Ia, AGB.**
- Why: instantaneous recycling returns 40% at once. In reality about 25–30% returns in 100 Myr and the rest over Gyr [M, from the Leitner & Kravtsov fit]. Leitner & Kravtsov 2011 (arXiv:1011.1252 [V-abs]) show late return can supply most of the fuel for present-day star formation in discs. Segers+16 (arXiv:1507.08281 [V]) is related. Pandya attribute their high-z dwarf metallicity excess to the breakdown of instantaneous recycling [V-src].
- ODE: linear-chain "delay reservoirs" again. Split newly formed mass into a prompt return and 2–3 exponential components fitted to the mass-loss curve and to the t^(−1.1) Ia kernel. Each returns mass, metals (Fe from Ia, C and N from AGB) and energy (1e51 erg per Ia into E_th of the CGM or ISM).
- Yields: Kobayashi+20 (arXiv:2008.04660 [V]); Karakas 2010 (arXiv:0912.2142 [V]). SAM implementation: Yates+13 (arXiv:1305.7231 [V]). One-zone analytics: Weinberg+17 (arXiv:1604.07435 [V]).
- Parameters: none free (DTD and yields fixed).
- Test: [α/Fe]–[Fe/H]; closed-box and Weinberg+17 analytic solutions.
- Cost: cheap to moderate.

**G2. Metal loading different from Z_ISM, and a stellar metal reservoir.**
- Why: hot winds are enriched by ejecta (Li & Bryan; Kim+20). Dwarfs lose most of their metals (Muratov+17, arXiv:1606.09252 [V]; Christensen+18, arXiv:1808.07872 [V]; Chisholm+18, arXiv:1808.10453 [V]; Peeples & Shankar 2011, arXiv:1007.3743 [V]; Peeples+14, arXiv:1310.2253 [V]). Metal-rich gas cools preferentially.
- `hybrid` already has η_Z. Missing: M_Z,star (Pandya has it [V-src]), and separate hot and cold wind metallicities from the closure.
- Test: mass–metallicity relation; CGM metals (Prochaska+17, arXiv:1702.02618 [V]; Bordoloi+14, arXiv:1406.0509 [V]; Zheng+24, arXiv:2301.12233 [V]; Johnson+17, arXiv:1710.06441 [V]).
- Cost: cheap.

**G3. Element-by-element cooling.** The Wiersma tables are per element. Needed only after G1.

**G4. Dust.**
- Why: depletion removes roughly 30–50% of ISM metals from the gas phase at solar Z, and much less in dwarfs (Rémy-Ruyer+14, arXiv:1312.3442 [V]; fraction [M]). The CGM holds dust (Ménard+10, arXiv:0902.4240 [V]; Peek+15, arXiv:1411.3333 [V]). Dust affects cooling and H2 formation (Vogelsberger+19, arXiv:1811.05477 [V]).
- Models: Feldmann 2015 (arXiv:1412.2755 [V]); Popping+17 (arXiv:1609.08622 [V]); McKinnon+16/17 (arXiv:1505.04792 and 1606.02714 [V]).
- ODE: M_dust in the ISM (and CGM), with production, growth, SN destruction and sputtering.
- Low priority, moderate cost.

### H. Satellites, mergers, environment
- Why at 1e12: Grand+19 (arXiv:1909.04038 [V-abs]) find about half of the z = 0 stellar material comes from satellites. Anglés-Alcázar+17 (arXiv:1610.08523 [V-abs]) find intergalactic wind transfer can dominate late accretion onto L* galaxies. Hafen+19 (arXiv:1811.11753 [V-abs]) find satellite gas contributes to the L* CGM comparably to central winds. Roy+24 (arXiv:2310.04404 [V]) and Saeedzadeh+23 (arXiv:2304.03798 [V]) cover cold gas from satellites. Satellites also stir turbulence [V-src]. Borrow+20 (arXiv:1910.00594 [V-abs]) find up to 20% of the gas in a Milky Way halo comes from another halo's Lagrangian region.
- Why at 1e10: internal satellites are negligible, but environment matters (pre-enriched or pre-heated inflow; stripping if the dwarf is itself a satellite or backsplash; Fillingham+15, arXiv:1503.06803 [V]; Wetzel+13, arXiv:1206.3571 [V]).
- ODE:
- Minimal: an "ex-situ" inflow carrying stars, cold gas and metals, f_sat(M, z) × dM_halo using a subhalo accretion fraction, plus a kinetic term for E_kin.
- Full: run the same ODEs on merger-tree branches (Parkinson+08, arXiv:0708.1382 [V]). vmap makes this natural.
- Test: ex-situ fractions against M; Z_in,halo(V, z) from Pandya [V-src].
- Cost: moderate (minimal) to expensive (trees).

### I. Halo assembly scatter and concentration
Covered in A1. Also note that t_ff,eff = R_max/V_max changes by about a factor 2 as c goes from about 4 to 12 [E], which acts directly on Mdot_cool in the Pandya mode.

### J. Angular momentum and disc sizes
- Why: gives Σ_gas and Σ_SFR, which are the inputs to F1 and to the wind closure. Gives R_circ for A3 and B4. Gives the launch potential for fountains.
- References: Mo, Mao & White 1998 (astro-ph/9707093 [V]); Kravtsov 2013 (arXiv:1212.2980 [V]; r_1/2 ≈ 0.015 R200 [M]); Somerville+18 (arXiv:1701.03526 [V]); Stevens+16/17 (arXiv:1605.00647 and 1608.04389 [V]); Stewart+17 (arXiv:1606.08542 [V]); Danovich+15 (arXiv:1407.7129 [V]); DeFelippis+17 (arXiv:1703.03806 [V]).
- Feedback and recycling raise disc angular momentum by 2–3 times on re-accretion (Christensen+16 [V-abs]; Übler+14, arXiv:1403.6124 [V-abs]).
- ODE: states J_ISM and J_CGM. Inflow carries λ V_vir r_vir, winds remove low-j gas, fountain return gains j. r_d = J_ISM / (2 M_ISM V_c).
- Parameters: λ (sampled), fountain j-gain.
- Test: size–mass relation and its evolution.
- Cost: moderate. An enabler, not a direct effect.

### K. Structural issues
- **Virial weighting of energies.** The virial theorem for a mixture is 2 E_kin + 2 E_th + E_CR + W = 0 (γ = 5/3 gas, γ = 4/3 CRs). The overpressure test should use E_th + E_kin + E_CR/2, and support terms should use P/ρ with P V = (2/3)E_th + (2/3)E_kin + (1/3)E_CR. Cost: one line.
- **Identifiability.** sapphire shows the SMHM relation alone does not constrain these models. Every addition should come with an observable that isolates it.

## 3. What the four planned items must contain

**(1) Full Pandya+23 mode.** All from the paper [V-src]:
- Accretion energy (3/2) k T_vir / μ m_p per unit mass. The code's e_vir is k T_vir / μ.
- E_bind = (3/2) k T_vir M / μ m_p.
- Venting on t_dyn = R_vir / V_vir, not r_vir / c_s.
- T0 from E_th = ∫ (3/2) n k T dV, with α_n = −1.5 and α_T = 0.
- t_cool,eff = E_th / (Edot_cool − Edot_diss), going to infinity when dissipation exceeds cooling.
- t_ff,eff = (R_max/V_max) sqrt(1 + v_turb²/V_max²), with time-dependent c.
- f_UV (Kravtsov+04 filtering mass, astro-ph/0401088 [V], with the Okamoto form) times the logistic f_prev(V_vir), replacing the energy-ratio f_prevent.
- FIRE-2 fits for t_dep(V_vir, z), η_M(V_vir, z), v_B(V_vir, z), with Edot_wind = Mdot_wind v_B².
- Fits for f_thermal^accretion and f_thermal^wind, R_turb(t), Z_in,halo(V_vir, z).
- All yield into the ISM with (1 − f_rec) y_Z = 0.02, and Z_wind = Z_ISM.
- A stellar metal reservoir.
- Λ = 0 above z = 8.989.
- Gross inflow from trees, Bryan & Norman overdensity, Planck15.
- Validate against their Fig. 2 equilibrium (T0 ≈ 8e5 K and v_turb ≈ 130 km/s for the z = 0 Milky Way parameter list) and against sapphire.

**(2) Fountain.** See section 4. It must have:
- A mass split at the base (fountain, CGM-mixed, direct escape).
- Energy accounting: fountain kinetic energy is radiated or drives E_kin and must not be double counted in η_E.
- Metals carried at Z_ISM and returned with mixing.
- A return-time distribution that is not a single exponential.
- Optionally condensation and angular-momentum gain.

**(3) Cosmic rays.** See section 5.

**(4) CC85_turbulence wind closure.** What I read [V-src]: a steady spherical wind with thermal and turbulent sectors, cooling with the z = 0 Wiersma table, a cold mist with growth and Klein–McKee–Colella-type destruction, optional isothermal gravity v_circ² ln(r/R), and outputs Mdot and Edot for the hot and cold phases, T_h, σ_turb and `r_stall` for the mist. The inputs are SFR, η_M, η_E, η_turb, R, cloud scale and f_grow. To serve as a regulator closure it needs:
- **A base-loading model.** The code takes η_M and η_E as inputs, so it transports and re-partitions; it does not predict the loadings. Pair it with TIGRESS/TWIND or Li & Bryan scalings in Σ_SFR, which needs disc size (J).
- **An outer boundary on CGM pressure.** Termination shock at ρv² = P_CGM, which decides D3 and delivers f_thermal^wind, kinetic energy (to E_kin) and cold mass (to M_cold or the fountain).
- **A realistic potential** (NFW plus disc) with ballistic fall-back of the stalled mist. `r_stall` is already the fountain turn-around radius, and the fallen-back flux is the fountain source.
- **Redshift-dependent cooling and UVB.**
- **Separate metallicities for hot and cold phases.**
- **A validity test.** The steady state holds only if the SFR varies more slowly than r/v, about 30 Myr at 30 kpc and 1000 km/s. That is marginal in bursty dwarfs.
- **A differentiable emulator.** A solve takes about 1 s in scipy, so the RHS needs a JAX-interpolated table over roughly (Σ_SFR or SFR/R², η_M, η_E, η_turb, v_c, Z, P_CGM), with the "mist fills the volume" and "seed destroyed" regimes as explicit flags.
- **Geometry.** A biconical solid-angle factor.
- Calibration: Fielding & Bryan 2022 (arXiv:2108.05355 [V]); Arkenstone I and II (arXiv:2301.07116 and 2408.15321 [V]); Schneider+20 (arXiv:2002.10468 [V]).

## 4. The galactic fountain

### What the literature says

| Source | Recycled fraction | Timescale | Note |
|---|---|---|---|
| Oppenheimer+10, arXiv:0912.0519 [V-abs] | Recycled wind accretion dominates infall at z < 1 | Shorter in higher-mass systems (t_rec ∝ M^(−1/2) is [M]) | Differential recycling, not ejection, shapes the stellar mass function |
| Christensen+16, arXiv:1508.00007 [V-abs] | About half, at all masses 10^9.5–10^12 | About 1 Gyr, nearly mass-independent | Returns with 2–3× more angular momentum; η ∝ v_c^(−2.2) |
| Anglés-Alcázar+17, arXiv:1610.08523 [V-abs] | More than 50% at all masses; repeated recycling common | Median 100–350 Myr, broad distribution | Recycling occurs at about the halo scale radius, independent of M and z |
| Übler+14, arXiv:1403.6124 [V-abs] | 25–30% of all accreted gas ejected for good before z ≈ 1 | — | 50% of stars form from recycled disc gas |
| Tollet+19 (NIHAO), arXiv:1902.03888 [V-abs] | 20–70% of ejecta escape the halo; most of the rest falls back | About 1 Gyr | Gas spends 1/2–3/4 of its time in the fountain; under 10% mixes with the hot CGM, and that gas is usually not reaccreted; lowers galaxy masses 2–4× |
| Grand+19 (Auriga), arXiv:1909.04038 [V-abs] | About 90% of z = 0 stellar material ejected at least once | Median about 500 Myr | Median fountain reach about 20 kpc; gains j by mixing with the CGM |
| Mitchell+20 (EAGLE), arXiv:2005.10262 [V-abs] | Most accretion is first-time | Galaxy-scale return time at or above a Hubble time; efficiency peaks at 1e12 | Their galaxy-scale definition excludes fountains inside 0.1 r_vir; halo-scale recycling differs from SAMs by orders of magnitude |
| Mitchell+20 outflows, arXiv:1910.09566 [V-abs] | — | — | More gas leaves through r_vir than leaves the ISM (entrainment in the CGM) |
| Hafen+19/20, arXiv:1811.11753, 1910.01123 [V-abs] | Over 60% of CGM mass is IGM accretion; wind is second | Gas persists for Gyr | Of the z = 2 CGM, about half ends in the central galaxy for 5e11 halos, mostly in the IGM for lower masses; CGM well mixed |
| Fraternali & Binney 2006/2008, astro-ph/0511334, arXiv:0802.0496 [V-abs]; Marinacci+10, arXiv:1001.2446 [V-abs]; Fraternali 2017, arXiv:1612.00477 [V-abs] | Fountain makes most extraplanar gas; 10–20% is accreted | Orbit about 100 Myr [M], kpc heights | Mixing triggers coronal condensation at about the SFR; efficiency falls for hot coronae |
| Kim+20 TIGRESS, arXiv:2006.16315 [V-abs] | Cool loading 1–100 at launch, most falls back in massive galaxies | — | Hot phase about 0.1 SFR |
| Pandya+20/21, arXiv:2006.16317, 2103.06891 [V] | The SAM's cooling and recycling assumptions cause its largest errors | — | A v_B cut misses up to half of the outflow into the inner CGM [V-src] |

Two regimes come out of this:
- A **fast inner fountain**: 0.1–0.5 Gyr, reach of about r_s to 20 kpc, mostly cold, carrying most of the ISM-scale mass loading.
- A **slow halo-scale return**: 1 Gyr up to more than t_H, strongly dependent on the simulation.

The SAM conventions differ by orders of magnitude:
- Henriques+13 (arXiv:1212.1717 [V-abs]): t_reinc ∝ 1/M_halo, independent of z. The normalisation of about 1.8e10 yr × (1e10 Msun / M) is [M]; it gives 18 Gyr at 1e10 and 0.18 Gyr at 1e12.
- Guo+11 (arXiv:1006.0106 [V]) and GALFORM (Mitchell+14, arXiv:1403.1585 [V]): of order t_dyn / α [M].
- Santa Cruz: χ M_ej / t_dyn with χ about 0.1 [M].

### Candidate formulations

**A. Single delayed-return reservoir (cheapest).**
- New states: M_f and M_Z,f.
- Equations:
- dM_f/dt = f_f η_M SFR − M_f / t_ret
- dM_ISM/dt gains + M_f / t_ret
- dM_CGM/dt gains (1 − f_f) η_M SFR
- t_ret = τ_f R_max / V_max, following the Anglés-Alcázar scale-radius finding. That is about 0.1–0.3 Gyr at z = 0 [E]. The alternative is τ_f t_dyn (M/1e12)^(−β_f) to interpolate towards Oppenheimer and Henriques.
- Energy: the fountain's kinetic energy does not enter E_th. A fraction ε_f goes to E_kin of the (inner) CGM.
- For a broad delay distribution, use two reservoirs (fast, about 0.2 Gyr; slow, about 1–2 Gyr) with a split weight.
- Parameters: f_f (about 0.5–0.9), τ_f, optionally β_f and ε_f.
- Test: with constant SFR, M_f → f_f η_M SFR t_ret. Check the recycled fraction of accretion against time versus Anglés-Alcázar and Christensen. Check ISM gas fractions and the mass–metallicity relation.

**B. Ballistic velocity-distribution split (ties to the wind closure).**
- Give the wind a distribution p(v) at the base, from TWIND or from the cc85 hot/cold split and `r_stall`.
- In a logarithmic potential r_max = r_0 exp(v² / 2V_c²): 1.6 r_0 for v = V_c, 7.4 r_0 for 2 V_c, 10 r_0 for 2.15 V_c, 90 r_0 for 3 V_c [E].
- Three channels:
- v < v_1 = V_c sqrt(2 ln(r_CGM,0 / r_d)): fountain, returning in about 2 r_max / v.
- v_1 < v < v_2 ≈ 2.1 V_c: deposited and mixed in the CGM.
- v > v_2 and r_ts > r_vir: direct escape to the external reservoir.
- Because the split is exponential in (v/V_c)², this produces a mass-dependent recycling fraction with no fitted mass scaling.
- Parameters: width of p(v), a drag factor.
- Test: the analytic r_max; fall-back fractions against Σ_SFR in Kim+20; the Tollet 20–70% halo-escape range.

**C. Condensation fountain (Fraternali–Binney), needs B2 or an inner zone.**
- The returning fountain drags coronal gas with it: Mdot_cond = α_c (M_f / t_ret) g(T_CGM, Z_mix, n). g falls for hot coronae (Armillotta+16, arXiv:1608.06290 [V title]; a threshold of a few 1e6 K is [M]).
- The condensed mass is taken from M_CGM with its metals and its share of thermal energy, which is radiated.
- Angular momentum: the return has j_f = (M_f j_ISM + M_cond j_CGM) / (M_f + M_cond). This is the Marinacci+11 (arXiv:1103.5358 [V]) coronal-lag physics.
- Parameters: α_c (about 0.1–0.2 per cycle, from the 10–20% accretion fraction [V-abs]) and the temperature cutoff.
- Test: Milky Way accretion of order 1 Msun/yr; shut-off above about 1e12.5 gives a quenching scale.

**D. Halo-scale ejected reservoir (complements A–C, see A4).**
- dM_ext/dt = Mdot_out + (1 − f_prevent) f_b dM_halo − M_ext / t_reinc, with the return entering M_CGM at Z_ext. This makes Z_in,halo a prediction instead of the fixed Z_IGM.
- t_reinc is either Henriques-like (∝ 1/M_halo) or ξ t_H (the EAGLE result).
- Test: ejected and prevented budgets in Mitchell & Schaye 2022; baryon fractions against M.

Expected effect: A–C mainly change M_ISM, Z_ISM and the SFR history. Carr show M* is insensitive to η_M when ejecta go to a well-mixed CGM [V-src]; a fountain makes that statement exact by keeping most ejecta out of the CGM. D changes M* and M_CGM in dwarfs, because it controls whether η_E removes baryons for good.

## 5. Cosmic rays in the CGM

### What a one-zone equation needs

dE_CR/dt = S_inj − L_diff − L_stream,esc − L_had − L_Coul − L_ad − H_stream − (E_CR/E_tot) Edot_out + S_other

**Injection.** S_inj = ε_CR e_SN SFR (1 − f_cal), plus SN Ia.
- ε_CR ≈ 0.1 (1e50 erg per SN): the standard choice in Pfrommer+17 (arXiv:1604.07399 [V]), Chan+19 and Hopkins+20 [M for the value]. Shock acceleration gives 10–20% (Caprioli & Spitkovsky 2014, arXiv:1310.2943 [V]; number [M]). The code's `eta_CR = 0.1` is consistent, but it is added on top of η_E; it should be taken from the same SN budget.
- f_cal is the fraction lost to pions inside the ISM, f_cal ≈ 1 / (1 + t_esc / t_pp) with t_pp ≈ 55 Myr / n [E, coefficient M] and t_esc ≈ H² / κ. Dwarfs and L* galaxies are not calorimeters, starbursts are (Chan+19, arXiv:1812.10496 [V-abs]; Lacki+10, arXiv:0907.4161 [V]; Crocker+21, arXiv:2006.15819 [V]). Needs Σ_gas, hence J.

**Diffusive escape.** L_diff = E_CR / t_diff.
- A steady spherical solution with constant κ has e_cr = Edot / (4π κ r), so E_CR(<R) = Edot R² / (2κ) and t_diff = R² / (2κ). The code omits the factor 2.
- Values of t_diff [E]: 2.5 Gyr for r = 50 kpc and κ = 3e29; 63 Gyr for r = 250 kpc and κ = 3e29; 6 Gyr for 250 kpc and κ = 3e30.
- κ:
- 3e28 cm²/s: classic Milky Way ISM value (Strong+07, astro-ph/0701517 [V]; value [M]); Salem+16 (arXiv:1511.05144 [V-abs]) need at least 3e28 to avoid overproducing γ-rays in the CGM.
- 3e29: FIRE, required by γ-rays with an extended halo (Chan+19; Hopkins+20; Ji+20 [V-abs]).
- At least 1e30–1e31 beyond 50–100 kpc: lower limit from COS-Halos columns (Butsky+23, arXiv:2210.14232 [V-abs]).
- So κ should rise with radius or fall with density. The code's 3e28 with r_vir² means there is effectively no escape.

**Streaming.** Transport at about v_A down the gradient.
- Escape at 4π r² v_A (e_cr + P_cr).
- Gas heating H_stream = |v_A · ∇P_cr|, about v_A E_CR / (3 L), which is a loss for CRs and a source for E_th.
- v_A ≈ 20 km/s for B = 0.1 μG and n = 1e-4, giving r / v_A ≈ 2.5 Gyr at 50 kpc [E].
- Wiener+17 (arXiv:1608.02585 [V-abs]): in 1e10 halos diffusion gives more than 10 times larger mass loss than streaming, because streaming losses are radiated.
- Ruszkowski+17 (arXiv:1602.04856 [V-abs]): moderately super-Alfvénic streaming helps winds.
- Thomas+23 (arXiv:2203.12029 [V-abs]): real transport is neither pure streaming nor pure diffusion.
- Theory: Wiener+13 (arXiv:1303.4746 [V]); Jiang & Oh 2018 (arXiv:1712.07117 [V]); Thomas & Pfrommer 2019 (arXiv:1805.11092 [V]); Hopkins+21 (arXiv:2002.06211 [V-abs]: standard self-confinement over-confines by more than 100 times).
- Parameters: B or β, and a streaming boost f_st of 1–4.

**Hadronic and Coulomb losses.** L = Λ n e_cr V, with Λ_had ≈ 5.8e-16 cm³/s and Coulomb about 0.28 of that per electron [M: Guo & Oh 2008, arXiv:0706.1274 [V title]; Enßlin+07, astro-ph/0603484 [V]; Mannheim & Schlickeiser 1994, astro-ph/9402042 [V]].
- About 1/6 of the hadronic loss and all of the Coulomb loss heat the gas [M].
- In the CGM t_had ≈ 550 Gyr at n = 1e-4 [E], so this is negligible there. It matters in the ISM (through f_cal) and in a cold phase.

**Adiabatic work.** L_ad = (γ_cr − 1) E_CR d ln V/dt with γ_cr = 4/3.
- For V ∝ r_vir³ this is E_CR d ln r_vir/dt, plus work done pushing the vented gas.
- Chan+19: important only after CRs leave the galaxy [V-abs].
- The work done on the gas should reappear as lift (B3) or E_kin.

**Pressure support.** P_cr = E_CR / (3V). Use the virial weighting of K.
- CR-supported gas can be cool (a few 1e4 K) and still not fall in (Ji+20, arXiv:1909.00003 [V-abs]; Butsky+20, arXiv:2008.04915 [V-abs]: CRs lower cold-gas density and inflow rates).
- So multiply t_ff by sqrt(1 + (P_cr + P_turb) / (ρ V_max²)) in all modes, and let CR pressure decelerate inflow at the virial shock (Ji+21: no virial shock when CR-dominated), which ties f_thermal^accretion to P_cr / P_th.

**Other sources.** AGN CRs; structure-formation shocks (Pfrommer+17: minor towards halo centres).

### Where it matters
- Steady-state pressure is P_cr(r) ≈ Edot_cr / (12π κ r).
- For SFR = 2 Msun/yr, ε_CR = 0.1, κ = 3e29: P_cr/k ≈ 260 K cm⁻³ at 50 kpc [E], comparable to Milky Way CGM thermal pressure (about 1e2 K cm⁻³ [M]).
- For a 1e10 dwarf (SFR about 3e-4): about 0.2 K cm⁻³ at 10 kpc, against a thermal pressure of several [E].
- This matches Hopkins+20 [V-abs]: weak effects below 1e11 or at z ≳ 1–2 for any reasonable parameters; a factor 2–4 suppression of star formation above 1e11 at z ≲ 1–2 for κ ≳ 3e29; CR heating never dominant.
- Hopkins+21 (arXiv:2002.02462 [V-abs]): CR halos let outflows escape that thermal pressure would have trapped.
- Counter-evidence: Buck+20 (Auriga, arXiv:1911.00019 [V-abs]) find stellar mass and SFR barely change with CR transport model, while CGM and disc size do, and only the Alfvén-cooling model matches γ-rays. Butsky & Quinn 2018 (arXiv:1803.06345 [V-abs]) find the CGM phase structure depends on the transport mode. Dashyan & Dubois 2020 (arXiv:2003.09900 [V title]) report effects in dwarfs.
- The CR effect on M* is therefore transport-model dependent. Expose κ(r) and v_st as sampled parameters; do not fix them.

### Template and tests
- Hopkins+23, "A simple sub-grid model for cosmic ray effects on galactic scales" (arXiv:2211.05811 [V-abs]) is written for SAMs and interpolates between the escape and calorimetric limits. It is the natural starting point.
- Analytic steady winds for the launch side: Quataert+22 (arXiv:2102.05696 [V-abs]: mass loss of order the SFR for diffusion in dwarfs and discs; arXiv:2106.08404 [V] for streaming).
- Tests:
1. e_cr ∝ 1/r and E_CR = Edot R² / (2κ) in a static halo.
2. L_γ/SFR against Σ_gas (Fermi LAT 2012, arXiv:1206.1346 [V]) to fix f_cal.
3. P_cr / P_th against M and z in Ji+20.
4. The Butsky+23 lower limit on κ_eff.
5. CR-dominated halos should cool but not accrete: check Mdot_cool falls while T stays below T_vir.
- Reviews: Ruszkowski & Pfrommer 2023 (arXiv:2306.03141 [V]); Faucher-Giguère & Oh 2023 (arXiv:2301.10253 [V]).

## 6. Ranking

### Dwarfs (1e10)
The baseline requires η_E ≈ 1 with E_SN / E_bind ≈ 3.

1. **Wind–CGM energy coupling, expansion and return of vented gas** (D3, B3, A4, fountain D). Decides whether η_E of order 1 is needed at all. Moderate cost.
2. **UVB: f_UV plus unclipped photoheating** (A2, C1). Up to a factor 2 in late accretion, and stalled cooling near 2–4e4 K. Cheap.
3. **Causal loadings, SN delay and burstiness** (D1, D2, F2, and the CC85 closure with Σ_SFR). Controls the high-z phase when dwarfs form most of their stars. Cheap for delay reservoirs, moderate for the rest.
4. **Assembly histories with scatter and gross inflow** (A1). Cheap to moderate. Likely fixes the start-redshift sensitivity.
5. **Fountain and metal loading** (formulations A/B, G2), with metallicity-dependent star formation (F1). Large changes in gas fractions and the mass–metallicity relation, smaller in M*. Cheap to moderate.

Cosmic rays and AGN are low priority here.

### Milky-Way mass (1e12)

1. **Radial and multiphase CGM structure with cold-mode accretion** (B1, B2, A3, B4). Sets the timing of thermalisation and the star formation history. Expensive for the full version; B4 is cheap, and a cold reservoir with a stream fraction is moderate.
2. **AGN** (D4). E_BH is 20–200 times E_bind before coupling. Moderate.
3. **Fountain and recycling with condensation** (formulations A/C). Recycled gas dominates the late supply. Moderate.
4. **Cosmic rays done properly** (section 5). Potentially a factor 2–4 in SFR and a cool CR-supported CGM, but transport-dependent. Moderate.
5. **Delayed return and SN Ia** (G1, C5). Ia heating is comparable to η_E × core-collapse today, and late mass return is comparable to the SFR. Cheap.
6. **Satellites and ex-situ gas and stars, external reservoir** (H, A4). Moderate to expensive.

### Cost summary

| Cost | Items |
|---|---|
| Cheap | Virial weighting of energies; unclip photoheating; f_UV; full z tables and Compton; ξ_out; cooling-flow work term; SN delay reservoir; delayed return, Ia and AGB via linear-chain reservoirs; stellar metal reservoir; Diffmah histories and c(M, z); fountain formulation A |
| Moderate | External or ejected reservoir with preventive memory; termination-shock coupling; fountain B and C; cosmic-ray equation; AGN; H2 star formation with disc size and angular momentum; stochastic star formation; cold-stream fraction; cold CGM reservoir |
| Expensive | Multi-zone radial CGM; merger trees with satellites; dust; multi-element non-equilibrium cooling; a differentiable CC85 emulator including the base-loading model |

## 7. Caveats on this report
- Simulation numbers tagged [V-abs] come from abstracts only; I did not read the full papers.
- All [M] items need checking before use. The main ones are the Henriques normalisation, the hadronic and Coulomb coefficients, the Okamoto functional form and M_c(z), and the Leitner–Kravtsov return curve.
- IDs that failed verification and are therefore not given: Cantalupo 2010; White, Somerville & Ferguson 2015; Lu+17.
- The [E] estimates use the mean Dekel+09 history and simple profiles. They are good to a factor of about 2.
