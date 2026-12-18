"""Step 9: direct classifiers for the under-performer label (ADG < 0.25 kg/d), nested CV.

The regression methods give P(ADG < 0.25) from their predictive distributions (column p_risk in the
CV files). Here the label is modelled directly, with hyper-parameters tuned inside each training fold:
  - L2 logistic regression (C chosen by inner 5-fold CV on log-loss)
  - random-forest classifier (min_samples_leaf chosen by inner CV)
  - class-prior baseline (predicts the training prevalence)
Both are compared with the regression-derived risks of B1, B5 and LGS-MV on the same splits.
Output: outputs/tables/T11_risk.(csv|tex)
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import N_REPEATS, OUT_CV, RISK_THRESHOLD, SEED
from lgs_baselines import tab_features
from lgs_data import ORIGIN_APR, ORIGIN_APR2, ORIGIN_MAY, load_wide, repeated_folds
from s06_evaluate import save


def prec20(y, p):
    k = max(1, int(round(0.2 * len(y))))
    return float(np.mean(y[np.argsort(-p)[:k]]))      # share of truly under-performing among the top 20 %


def scores(y, p):
    return {"AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
            "BalAcc": balanced_accuracy_score(y, (p >= 0.5).astype(int)), "Prec@20 (true <0.25)": prec20(y, p)}


def main():
    w = load_wide()
    rows = []
    for o in (ORIGIN_MAY, ORIGIN_APR, ORIGIN_APR2):
        x = tab_features(w, o).values
        y = (w[o.adg_col].values < RISK_THRESHOLD).astype(int)
        print(o.name, "under-performers:", int(y.sum()))
        if y.sum() < 10:   # too few events for a nested classifier (inner folds would lack positives)
            rows.append({"Origin": o.name, "Method": "not estimable", "Prevalence": round(y.mean(), 3),
                         "Repeats": 0, "AUROC": f"only {int(y.sum())} under-performers"})
            continue
        preds ={"Class prior": np.zeros((N_REPEATS, len(w))), "Logistic L2 (nested CV)": np.zeros((N_REPEATS, len(w))),
                 "RF classifier (nested CV)": np.zeros((N_REPEATS, len(w)))}
        for r, f, tr, te in repeated_folds(len(w), N_REPEATS):
            if y[tr].sum() < 3:
                continue
            inner = StratifiedKFold(5, shuffle=True, random_state=SEED + r)
            preds["Class prior"][r, te] = y[tr].mean()
            lr = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-3, 2, 12), cv=inner,
                                                                      scoring="neg_log_loss", max_iter=5000))
            preds["Logistic L2 (nested CV)"][r, te] = lr.fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
            rf = GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=4),
                              {"min_samples_leaf": [3, 8, 15]}, cv=inner, scoring="neg_log_loss")
            preds["RF classifier (nested CV)"][r, te] = rf.fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
        for m, P in preds.items():
            sc = pd.DataFrame([scores(y, P[r]) for r in range(N_REPEATS)])
            rows.append({"Origin": o.name, "Method": m, "Prevalence": round(y.mean(), 3), "Repeats": N_REPEATS,
                         **{k: f"{v:.3f} ± {sc[k].std(ddof=1):.3f}" for k, v in sc.mean().items()}})
        tag = o.name.split()[0]
        for m in ("B1 Mean gain", "B3 Ridge", "B5 Bayes, no images", "LGS-MV"):
            f = OUT_CV / f"{tag}__kfold__{re.sub(r'[^A-Za-z0-9]+', '_', m).strip('_')}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f, dtype={"animal_id": str})
            yy = (d.y_adg < RISK_THRESHOLD).astype(int)
            sc = pd.DataFrame([scores(yy[d.repeat == r].values, d.p_risk[d.repeat == r].values)
                               for r in sorted(d.repeat.unique())])
            rows.append({"Origin": o.name, "Method": f"{m} (P from predictive dist.)", "Prevalence": round(yy.mean(), 3),
                         "Repeats": d.repeat.nunique(),
                         **{k: f"{v:.3f} ± {sc[k].std(ddof=1):.3f}" for k, v in sc.mean().items()}})
        print(pd.DataFrame(rows).tail(7).to_string())
    save(pd.DataFrame(rows), "T11_risk", f"Under-performer detection (ADG < {RISK_THRESHOLD} kg/d): direct nested-CV "
         "classifiers vs risks derived from regression predictive distributions. Mean ± SD over CV repeats.")


if __name__ == "__main__":
    main()
