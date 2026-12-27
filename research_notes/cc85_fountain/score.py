"""The stored fit and the low-mass-loading minimum, scored with the CC85 fountain share on."""
import numpy as np

from gas_regulator import fit, presets, run_halo_grid

# the second minimum found by the multi-start fits (README, "How robust fit 7 is")
alt = {"fire_vB_scale": 0.459932, "fire_eta_M_scale": 0.1, "fire_tdep_scale": 0.465608,
       "y_SN": 0.010116, "Sigma_crit_CR": 0.0359585, "fire_tdep_slope": 0.719801,
       "fire_eta_M_slope": -1.77481, "fire_eta_M_zslope": -1.98951,
       "fire_vB_zslope": 2.99988, "f_BH": 0.000767664, "eps_AGN": 0.00296707}
sets = {"fit 7": dict(presets.FIRE2CR_FIT), "low mass loading": {**presets.FIRE2CR_FIT, **alt}}
targets = list(presets.fit_targets().values())
for name, p in sets.items():
    for label, extra in (("as fitted", {}), ("CC85 fountain share", {"f_fountain_wind": 1.0}),
                         ("CC85 share, energy kept", {"f_fountain_wind": 1.0, "fountain_energy_share": 0.0})):
        q = {**p, **extra}
        ev = fit.evaluate(targets, q, presets.FIT_Z_START)
        r = run_halo_grid(list(presets.FIT_HALOS), presets.FIT_Z_START, params=q)
        print("%-17s %-24s chi2 %7.1f | %s" % (name, label, ev["chi2"], " ".join("%s %.1f" % (k[:8], v["chi2"]) for k, v in ev["per_target"].items())), flush=True)
        print("      log M*  %s | log M_ISM %s | log M_CGM %s | log M_fount %s" % tuple(np.round(np.log10(np.maximum(r[k][:, -1], 1.0)), 2) for k in ("M_star", "M_ISM", "M_CGM", "M_fount")), flush=True)
