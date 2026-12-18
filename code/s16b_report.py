"""Step 16b: report the s16 sensitivity re-runs (psi prior; size-only photos) next to v3: convergence (T19a) and accuracy (T19b).
Reads outputs/cv_revision/<origin>__kfold__LGS_MV_<variant>.csv and outputs/logs/nuts_diagnostics_s16.csv; writes T19a/T19b only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import OUT, OUT_CV, OUT_LOG, OUT_TAB
from lgs_metrics import dm_test, point_metrics
from s06_evaluate import avg_over_repeats, boot_cis_repeat, pval, save

VAR = {"psiLN": "LGS-MV + psi prior", "sizeonly": "LGS-MV size-only photos"}
ORIG = {"May": "May (M1+M2 -> M3)", "April": "April (birth+M1 -> M2)", "Apr2m": "Apr2m (birth+M1 -> M3, 61 d)"}


def main():
    dg = pd.read_csv(OUT_LOG / "nuts_diagnostics_s16.csv")
    rows = []
    for (meth, full), d in dg.groupby(["method", "origin"], sort=False):
        o = [k for k, v in ORIG.items() if v == full][0]
        rows.append({"Variant": meth, "Origin": o, "Fits": len(d), "Median max R-hat": round(d.max_rhat.median(), 3),
                     "Worst R-hat": round(d.max_rhat.max(), 3), "Fits R-hat > 1.05": int((d.max_rhat > 1.05).sum()),
                     "Fits R-hat > 1.2": int((d.max_rhat > 1.2).sum()), "Min ESS": int(d.min_ess.min()),
                     "Divergences (total)": int(d.divergences.sum()),
                     "Fits needing a retry": int((d.attempts > 1).sum())})
    save(pd.DataFrame(rows), "T19a_psiLN_convergence",
         "NUTS diagnostics of LGS-MV with the boundary-avoiding photo-score prior (s16; same splits, seeds, sampler "
         "and retry rule as v3). Population parameters as in T14.")
    rows, tests = [], []
    for o, var in [(o, v) for o in ORIG for v in VAR]:
        p = OUT / "cv_revision" / f"{o}__kfold__LGS_MV_{var}.csv"
        if not p.exists():
            continue
        new = pd.read_csv(p, dtype={"animal_id": str})
        v3 = pd.read_csv(OUT_CV / f"{o}__kfold__LGS_MV.csv", dtype={"animal_id": str})
        b1 = pd.read_csv(OUT_CV / f"{o}__kfold__B1_Mean_gain.csv", dtype={"animal_id": str})
        reps = sorted(new.repeat.unique())
        for name, d in (("B1 Mean gain", b1), ("LGS-MV v3", v3), (VAR[var], new)):
            if name != VAR[var] and any(r["Origin"] == o and r["Method"] == name for r in rows):
                continue
            d = d[d.repeat.isin(reps)]
            per = []
            for rep, g in d.groupby("repeat"):
                r1 = b1[b1.repeat == rep]
                per.append(point_metrics(g.reset_index(drop=True),
                                         ref_mse_adg=float(np.mean((r1.pred_adg - r1.y_adg) ** 2))))
            pr = pd.DataFrame(per).mean()
            ci = boot_cis_repeat(d)
            rows.append({"Origin": o, "Method": name, "Repeats": len(reps), "MAE ADG (kg/d)": f"{pr.MAE_ADG:.4f}",
                         "MAE W (kg)": f"{pr.MAE_W:.2f}",
                         "R²Δ [95% CI]": f"{pr.R2_Delta:.3f} [{ci['R2_Delta'][0]:.3f}, {ci['R2_Delta'][1]:.3f}]",
                         "Skill vs B1": f"{pr.Skill_MSE_ADG:+.3f}", "CRPS ADG": f"{pr.CRPS_ADG:.4f}",
                         "Cov 80/95": f"{pr.Cov80_ADG:.2f}/{pr.Cov95_ADG:.2f}",
                         "AUROC": f"{pr.get('AUROC', np.nan):.2f}", "Spearman": f"{pr.Spearman_ADG:.2f}"})
        A = avg_over_repeats(new[new.repeat.isin(reps)]).set_index("animal_id")
        for ref_name, ref in (("B1 Mean gain", b1), ("LGS-MV v3", v3)):
            B = avg_over_repeats(ref[ref.repeat.isin(reps)]).set_index("animal_id").loc[A.index]
            ea, eb = A.pred_adg - A.y_adg, B.pred_adg - B.y_adg
            st, pv = dm_test((ea ** 2).values, (eb ** 2).values)
            dd = (np.abs(ea) - np.abs(eb)).values
            ix = np.random.default_rng(7).integers(0, len(dd), (4000, len(dd)))
            lo, hi = np.quantile(dd[ix].mean(1), [0.025, 0.975])
            tests.append({"Origin": o, "Comparison": f"{VAR[var]} vs {ref_name}", "dMAE ADG": f"{dd.mean():+.4f}",
                          "95% CI": f"[{lo:+.4f}, {hi:+.4f}]", "DM": f"{st:+.2f}", "p": pval(pv),
                          "Max |forecast change| vs v3 (kg/d)": f"{np.abs(A.pred_adg - B.pred_adg).max():.4f}"
                          if ref_name == "LGS-MV v3" else "--"})
    save(pd.DataFrame(rows), "T19b_psiLN_accuracy",
         "Accuracy of LGS-MV with the boundary-avoiding photo-score prior, against v3 and B1 on the same repeats.")
    save(pd.DataFrame(tests), "T19c_psiLN_tests",
         "Paired comparisons (per-animal errors averaged over shared repeats; DM on squared error, unadjusted; "
         "animal-bootstrap CI of the MAE difference).")
    for n in ("T19a_psiLN_convergence", "T19b_psiLN_accuracy", "T19c_psiLN_tests"):
        print(pd.read_csv(OUT_TAB / f"{n}.csv").to_string())


if __name__ == "__main__":
    main()
