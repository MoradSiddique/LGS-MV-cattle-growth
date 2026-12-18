"""Step 11: sensitivity to six animals reported ill in May-June (T15).

The illness was reported by the data owner AFTER these animals had been flagged because of their near-zero ADG23, so
this exclusion depends on the outcome: all 98 animals stay in the primary analysis. (a) evaluation-only exclusion of
existing out-of-fold predictions; (b) tabular baselines refitted without the six.
"""
import numpy as np
import pandas as pd

from config import OUT_CV
from lgs_baselines import BASELINES
from lgs_data import ORIGIN_MAY, load_wide, repeated_folds, truths
from lgs_metrics import point_metrics, summarize
from s06_evaluate import save

ILL = ["9681", "F-771", "9574", "9729", "9600", "9775"]
w = load_wide()
w["animal_id"] = w.animal_id.astype(str)
assert w.animal_id.isin(ILL).sum() == 6
rows = []


def add(label, d):
    pm = pd.DataFrame([point_metrics(g.reset_index(drop=True)) for _, g in d.groupby("repeat")]).mean()
    rows.append({"Method / analysis": label, "n": d.animal_id.nunique(), "MAE ADG": f"{pm.MAE_ADG:.4f}",
                 "R\u00b2\u0394": f"{pm.R2_Delta:.3f}", "MAE W": f"{pm.MAE_W:.2f}",
                 "Cov 80/95": f"{pm.Cov80_ADG:.2f}/{pm.Cov95_ADG:.2f}"})


for name, f in (("B1 Mean gain", "B1_Mean_gain"), ("B3 Ridge", "B3_Ridge"), ("B3 SVR", "B3_SVR"),
                ("B5 v3", "B5_Bayes_no_images"), ("LGS-MV v3", "LGS_MV")):
    d = pd.read_csv(OUT_CV / f"May__kfold__{f}.csv", dtype={"animal_id": str})
    d = d[d.repeat < 3]
    add(f"{name}: all animals (primary)", d)
    add(f"{name}: evaluated without ill", d[~d.animal_id.isin(ILL)])
v = w[~w.animal_id.isin(ILL)].reset_index(drop=True)
for name in ("B1 Mean gain", "B3 Ridge", "B3 SVR"):
    out = []
    rng = np.random.default_rng(15)
    for r, f, tr, te in repeated_folds(len(v), 3):
        ws, bs = BASELINES[name](v, tr, te, ORIGIN_MAY, None, rng)
        s = summarize(ws, bs, truths(v, ORIGIN_MAY).iloc[te].reset_index(drop=True))
        s["repeat"], s["animal_id"] = r, v.animal_id.values[te]
        out.append(s)
    add(f"{name}: refitted without ill", pd.concat(out, ignore_index=True))
for lab, x in (("all", w), ("without ill", v)):
    r = np.corrcoef(x.adg12, x.adg23)[0, 1]
    ix = np.random.default_rng(3).integers(0, len(x), (4000, len(x)))
    b = [np.corrcoef(x.adg12.values[i], x.adg23.values[i])[0, 1] for i in ix]
    print("corr", lab, round(r, 3), np.round(np.quantile(b, [.025, .975]), 3))
t = pd.DataFrame(rows)
save(t, "T15_illness_sensitivity", "Post hoc sensitivity analysis (May origin, three repeats): six animals reported ill "
     "in May-June, identified after inspection of the outcome. Excluding them is outcome-dependent and not available at "
     "forecast time; all 98 animals form the primary analysis.")
print(t.to_string())
