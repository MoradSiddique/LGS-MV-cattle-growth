"""Step 10: model versions side by side (T12) and paired tests against the mean-gain baseline (T13).

v2 was chosen after inspecting held-out May results of v1, so v1 vs v2 on the real data is exploratory.
v3 (final) = v2 + weighing-error floor + fixed-scale link + target_accept 0.98, chosen on convergence diagnostics only.
All methods are compared on the three CV repeats they share (identical splits).
"""
import numpy as np
import pandas as pd

from config import OUT, OUT_CV
from lgs_metrics import dm_test, point_metrics
from s06_evaluate import avg_over_repeats, holm, pval, save

SRC = [("B1 Mean gain", "B1_Mean_gain", OUT_CV), ("B5 v1", "B5_Bayes_no_images", OUT / "v1_archive" / "cv"),
       ("B5 v2", "B5_Bayes_no_images", OUT / "v2_archive" / "cv"), ("B5 v3", "B5_Bayes_no_images", OUT_CV),
       ("LGS-MV v1", "LGS_MV", OUT / "v1_archive" / "cv"), ("LGS-MV v2", "LGS_MV", OUT / "v2_archive" / "cv"),
       ("LGS-MV v3", "LGS_MV", OUT_CV)]
rows, tests = [], []
for o in ("May", "April", "Apr2m"):
    D = {}
    for name, f, root in SRC:
        d = pd.read_csv(root / f"{o}__kfold__{f}.csv", dtype={"animal_id": str})
        D[name] = d[d.repeat < 3]
    for name, d in D.items():
        pm = pd.DataFrame([point_metrics(g.reset_index(drop=True)) for _, g in d.groupby("repeat")]).mean()
        rows.append({"Origin": o, "Method": name, "MAE ADG": f"{pm.MAE_ADG:.4f}", "R\u00b2\u0394": f"{pm.R2_Delta:.3f}",
                     "MAE W": f"{pm.MAE_W:.2f}", "CRPS ADG": f"{pm.CRPS_ADG:.4f}",
                     "Cov 80/95": f"{pm.Cov80_ADG:.2f}/{pm.Cov95_ADG:.2f}"})
    A = {k: avg_over_repeats(v).set_index("animal_id") for k, v in D.items()}
    b = A["B1 Mean gain"]
    for name in ("B5 v3", "LGS-MV v3"):
        a = A[name].loc[b.index]
        ea, eb = a.pred_adg - a.y_adg, b.pred_adg - b.y_adg
        s_, p_ = dm_test((ea ** 2).values, (eb ** 2).values)
        sc, pc = dm_test(a.crps_adg.values, b.crps_adg.values)
        d = np.abs(ea) - np.abs(eb)
        ix = np.random.default_rng(7).integers(0, len(d), (4000, len(d)))
        lo, hi = np.quantile(d.values[ix].mean(1), [0.025, 0.975])
        tests.append({"Origin": o, "Comparison": f"{name} vs B1", "dMAE": d.mean(), "lo": lo, "hi": hi,
                      "DM": s_, "p": p_, "p_crps": pc})
save(pd.DataFrame(rows), "T12_versions", "Model versions on the same three CV repeats. v2 was selected after inspecting "
     "held-out May results of v1; v3 (final) was selected on convergence diagnostics only. The comparison on real data "
     "is exploratory.")
t = pd.DataFrame(tests)
h, hc = holm(t.p), holm(t.p_crps)
save(pd.DataFrame({"Origin": t.Origin, "Comparison": t.Comparison, "dMAE ADG (kg/d)": t.dMAE.map("{:+.4f}".format),
                   "95% CI": [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(t.lo, t.hi)], "DM": t.DM.map("{:+.2f}".format),
                   "p": t.p.map(pval), "p (Holm)": [pval(x) for x in h], "p CRPS (Holm)": [pval(x) for x in hc]}),
     "T13_vs_mean_gain", "Paired comparison with the mean-gain baseline B1 (negative = better than B1): MAE difference "
     "with animal-bootstrap CI, Diebold-Mariano test on squared error; Holm over the six comparisons. Final model v3. "
     "The model was revised after inspecting held-out data (v1 to v2), so these p-values are exploratory.")
for n in ("T12_versions", "T13_vs_mean_gain"):
    from config import OUT_TAB
    print(pd.read_csv(OUT_TAB / f"{n}.csv").to_string())
