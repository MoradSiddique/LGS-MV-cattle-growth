"""Step 6: aggregate cross-validated predictions into metrics, CIs, tests and tables.

Outputs (outputs/tables/, each as .csv and .tex)
  T2_main_<origin>          per-method metrics, mean +/- SD over 10 repeats, with animal-bootstrap 95 % CIs
  T3_tests_<origin>         Diebold-Mariano and TOST of LGS-MV vs every other method
  T4_ablation               ablations vs full LGS-MV on the same splits (repeats 0-1)
  T5_strata                 MAE / R2 of ADG23 by age tertile, sex and breed group (repeat-averaged predictions)
  T6_lobo                   leave-one-breed-group-out
  T1_ceiling                noise ceiling (rho, R2_max) with bootstrap CI
  reweigh_list.csv          decision support: animals ranked by out-of-fold P(ADG23 < 0.25)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import (OUT_CV, OUT_TAB, RISK_THRESHOLD, TOST_MARGIN_ADG, TOST_MARGIN_BCS, TOST_MARGIN_W)
from lgs_data import load_wide
from lgs_metrics import bootstrap_ci, dm_test, point_metrics, tost

PROPOSED = "LGS-MV"
ORDER = ["B0 Carry-forward", "B1 Mean gain", "B2 Linear trend", "B2s Shrunk trend", "B3 Ridge", "B3 RF",
         "B3 GBM", "B3 SVR", "E1 Elastic net (nested CV)", "E2 Huber robust (nested CV)", "E3 Gaussian process (ARD)",
         "E4 Random forest (nested CV)", "E5 Gradient boosting (nested CV)", "E6 Stacked ensemble (nested CV)",
         "B4 Brody NLME", "B5 Bayes, no images", "B6 CNN fusion", "B7 Image-weight trend",
         "LGS-MV"]
MAIN_METRICS = ["MAE_W", "RMSE_W", "R2_W", "MAE_ADG", "RMSE_ADG", "R2_Delta", "MASE_ADG", "Skill_MSE_ADG",
                "CeilingRel_R2", "MAE_BCS", "RMSE_BCS", "R2_BCS", "CRPS_ADG", "LogS_ADG", "Cov80_ADG", "Cov95_ADG",
                "Cov80_W", "Cov95_W", "AUROC", "AUPRC", "BalAcc", "Brier", "Spearman_ADG", "Prec@20"]
BOOT_METRICS = ["MAE_ADG", "R2_Delta", "MAE_W", "MAE_BCS", "CRPS_ADG", "AUROC", "Spearman_ADG"]


# ----------------------------------------------------------------------------------------
def to_latex(df: pd.DataFrame, path, caption: str, label: str, index=False):
    cols = ([df.index.name or ""] if index else []) + list(df.columns)
    align = "l" + "r" * (len(cols) - 1)
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("@", "@")
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(esc(c) for c in cols) + r" \\", r"\midrule"]
    for idx, row in df.iterrows():
        vals = ([esc(idx)] if index else []) + [esc(v) for v in row.values]
        lines.append(" & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.with_suffix(".tex").write_text("\n".join(lines) + "\n", encoding="utf8")


def save(df, name, caption, index=False):
    df.to_csv(OUT_TAB / f"{name}.csv", index=index)
    to_latex(df, OUT_TAB / name, caption, f"tab:{name}", index=index)


def load_cv(scheme="kfold") -> pd.DataFrame:
    files = sorted(f for f in OUT_CV.glob(f"*__{scheme}__*.csv") if not f.name.endswith(".partial.csv"))
    return pd.concat([pd.read_csv(f, dtype={"animal_id": str}) for f in files], ignore_index=True)


def ceiling(w: pd.DataFrame, n_boot=4000):
    r = float(np.corrcoef(w.adg12, w.adg23)[0, 1])
    rng = np.random.default_rng(3)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(w), len(w))
        bs.append(np.corrcoef(w.adg12.values[i], w.adg23.values[i])[0, 1])
    lo, hi = np.quantile(bs, [0.025, 0.975])
    sp = stats.spearmanr(w.adg12, w.adg23)
    # 2-month horizon: with gain_t = g + e_t, var(g) = cov(ADG12, ADG23) and ADG13 averages the two months,
    # so R2max(ADG13) = cov(ADG12, ADG23) / var(ADG13).
    cov = float(np.cov(w.adg12, w.adg23)[0, 1])
    r2_13 = max(cov, 0.0) / float(np.var(w.adg13, ddof=1))
    bs13 = []
    for _ in range(n_boot):
        i = rng.integers(0, len(w), len(w))
        bs13.append(max(np.cov(w.adg12.values[i], w.adg23.values[i])[0, 1], 0) / np.var(w.adg13.values[i], ddof=1))
    return {"rho": r, "rho_lo": lo, "rho_hi": hi, "R2max": max(r, 0.0), "R2max_hi": max(hi, 0.0),
            "spearman": sp.statistic, "spearman_p": sp.pvalue, "pearson_p": stats.pearsonr(w.adg12, w.adg23).pvalue,
            "R2_one_interval": max(r, 0) ** 2, "R2max_2month": r2_13,
            "R2max_2month_lo": float(np.quantile(bs13, 0.025)), "R2max_2month_hi": float(np.quantile(bs13, 0.975))}


def boot_cis(avg: pd.DataFrame, keys, n_boot=1000, seed=11):
    """Animal-level bootstrap: resample animals, recompute all metrics once per resample."""
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in keys}
    n = len(avg)
    for _ in range(n_boot):
        x = avg.iloc[rng.integers(0, n, n)].reset_index(drop=True)
        pm = point_metrics(x)
        for k in keys:
            vals[k].append(pm.get(k, np.nan))
    out = {}
    for k, v in vals.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        out[k] = (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if len(v) else (np.nan, np.nan)
    return out


def boot_cis_repeat(dm: pd.DataFrame, n_boot=1000, seed=11):
    """Animal-level bootstrap of the mean-over-repeats metric (same estimand as the point estimate).
    Squared/absolute errors are averaged over repeats within animal (predictions are NOT averaged)."""
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({"a": dm.animal_id, "y": dm.y_adg, "se": (dm.pred_adg - dm.y_adg) ** 2,
                      "MAE_ADG": (dm.pred_adg - dm.y_adg).abs(), "MAE_W": (dm.pred_w - dm.y_w).abs(),
                      "MAE_BCS": (dm.pred_bcs - dm.y_bcs).abs(), "CRPS_ADG": dm.crps_adg}).groupby("a").mean()
    ix = rng.integers(0, len(t), (n_boot, len(t)))
    out = {}
    for k in ("MAE_ADG", "MAE_W", "MAE_BCS", "CRPS_ADG"):
        v = t[k].values[ix].mean(1)
        out[k] = (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))
    y = t.y.values[ix]
    v = 1 - t.se.values[ix].sum(1) / ((y - y.mean(1, keepdims=True)) ** 2).sum(1)
    out["R2_Delta"] = (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))
    return out


def ceiling_sensitivity(w: pd.DataFrame):
    """corr(ADG12, ADG23) is biased downwards because the May weighing error enters both intervals with opposite
    sign: cov(ADG12, ADG23) = var(g) - sigma2^2 / (d12 d23). Reliability of ADG23 for assumed error SDs sigma2."""
    cov = float(np.cov(w.adg12, w.adg23)[0, 1])
    v23, v13 = float(np.var(w.adg23, ddof=1)), float(np.var(w.adg13, ddof=1))
    d2 = float((w.days12 * w.days23).mean())
    rows = []
    for sd in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        g = max(cov + sd ** 2 / d2, 0.0)
        rows.append({"Assumed May error SD (kg)": sd, "var(g)": round(g, 5), "Reliability ADG23": round(min(g / v23, 1), 3),
                     "Reliability ADG13": round(min(g / v13, 1), 3)})
    t = pd.DataFrame(rows)
    save(t, "T1b_ceiling_sensitivity", "Sensitivity of the forecastability ceiling to the (unmeasured) May weighing "
         "error, which biases the raw test-retest correlation downwards. The raw correlation (0 kg) is therefore "
         "not a strict upper bound.")
    return t


def avg_over_repeats(d: pd.DataFrame) -> pd.DataFrame:
    num = [c for c in d.columns if c not in ("method", "origin", "scheme", "animal_id", "repeat", "fold")]
    return d.groupby("animal_id", as_index=False)[num].mean()


def fmt(m, s=None, lo=None, hi=None, nd=3):
    if not np.isfinite(m):
        return "--"
    out = f"{m:.{nd}f}"
    if s is not None and np.isfinite(s):
        out += f" ± {s:.{nd}f}"
    if lo is not None:
        out += f" [{lo:.{nd}f}, {hi:.{nd}f}]"
    return out


# ----------------------------------------------------------------------------------------
def main_table(cv: pd.DataFrame, origin: str, ceil: dict):
    sub = cv[cv.origin == origin]
    ref = sub[sub.method == "B1 Mean gain"]
    rows, long_rows = [], []
    methods = [m for m in ORDER if m in sub.method.unique()] + \
              [m for m in sub.method.unique() if m not in ORDER and not m.startswith("A")]
    for m in methods:
        dm = sub[sub.method == m]
        per_rep = []
        for rep, g in dm.groupby("repeat"):
            rg = ref[ref.repeat == rep]
            per_rep.append(point_metrics(g.reset_index(drop=True),
                                         ref_mae_adg=np.mean(np.abs(rg.pred_adg - rg.y_adg)),
                                         ref_mse_adg=np.mean((rg.pred_adg - rg.y_adg) ** 2),
                                         r2max=ceil["R2max"]))
        pr = pd.DataFrame(per_rep)
        avg = avg_over_repeats(dm)
        row = {"Method": m, "n_repeats": len(pr)}
        for k in MAIN_METRICS:
            if k in pr:
                row[k] = pr[k].mean()
                row[k + "_sd"] = pr[k].std(ddof=1) if len(pr) > 1 else np.nan
        for k, (lo, hi) in {**boot_cis(avg, ["AUROC", "Spearman_ADG"], n_boot=1000), **boot_cis_repeat(dm)}.items():
            row[k + "_lo"], row[k + "_hi"] = lo, hi
        rows.append(row)
    full = pd.DataFrame(rows)
    full.to_csv(OUT_TAB / f"T2_main_{origin.split()[0]}_full.csv", index=False)
    # compact publication table
    show = pd.DataFrame({"Method": full.Method})
    show["MAE W (kg)"] = [fmt(r.MAE_W, r.MAE_W_sd, nd=2) for r in full.itertuples()]
    show["MAE ADG (kg/d)"] = [fmt(r.MAE_ADG, r.MAE_ADG_sd) for r in full.itertuples()]
    show["R²Δ [95% CI]"] = [fmt(r.R2_Delta, None, r.R2_Delta_lo, r.R2_Delta_hi) for r in full.itertuples()]
    show["R²Δ/R²max"] = [fmt(getattr(r, "CeilingRel_R2", np.nan), nd=2) for r in full.itertuples()]
    show["Skill vs B1"] = [fmt(r.Skill_MSE_ADG) for r in full.itertuples()]
    show["MAE BCS"] = [fmt(r.MAE_BCS, r.MAE_BCS_sd) for r in full.itertuples()]
    show["CRPS ADG"] = [fmt(r.CRPS_ADG, nd=4) for r in full.itertuples()]
    show["Cov 80/95 ADG"] = [f"{r.Cov80_ADG:.2f}/{r.Cov95_ADG:.2f}" for r in full.itertuples()]
    show["AUROC"] = [fmt(getattr(r, "AUROC", np.nan), nd=2) for r in full.itertuples()]
    show["Spearman"] = [fmt(r.Spearman_ADG, nd=2) for r in full.itertuples()]
    tag = origin.split()[0]
    save(show, f"T2_main_{tag}",
         f"Animal-level 5-fold CV ({full.n_repeats.min()}-{full.n_repeats.max()} repeats depending on method; see "
         f"n_repeats in the full CSV), forecast origin {origin}. Mean ± SD over repeats; 95 % CI from an "
         f"animal-level bootstrap. R²max = {ceil['R2max']:.3f} (uncorrected test-retest ceiling of May-June "
         f"ADG, or of April-June ADG at the 2-month horizon; see Table T1b for its bias).")
    return full


def tests_table(cv: pd.DataFrame, origin: str):
    sub = cv[cv.origin == origin]
    # pair on the repeats (identical splits) that the proposed model was run on
    reps = sorted(sub[sub.method == PROPOSED].repeat.unique())
    sub = sub[sub.repeat.isin(reps)]
    ref = avg_over_repeats(sub[sub.method == PROPOSED]).set_index("animal_id")
    rows = []
    for m in [x for x in ORDER if x in sub.method.unique() and x != PROPOSED]:
        oth = avg_over_repeats(sub[sub.method == m]).set_index("animal_id").loc[ref.index]
        row = {"Comparison": f"LGS-MV vs {m}"}
        for tgt, margin in (("adg", TOST_MARGIN_ADG), ("w", TOST_MARGIN_W), ("bcs", TOST_MARGIN_BCS)):
            e_a = ref[f"pred_{tgt}"] - ref[f"y_{tgt}"]
            e_b = oth[f"pred_{tgt}"] - oth[f"y_{tgt}"]
            st, p = dm_test(e_a.values ** 2, e_b.values ** 2)
            dmae, p_tost, _ = tost(np.abs(e_a.values), np.abs(e_b.values), margin)
            row[f"DM_{tgt}"] = st
            row[f"p_DM_{tgt}"] = p
            row[f"dMAE_{tgt}"] = dmae
            row[f"p_TOST_{tgt}"] = p_tost
        st, p = dm_test(ref.crps_adg.values, oth.crps_adg.values)
        row["DM_CRPS_adg"], row["p_DM_CRPS_adg"] = st, p
        rows.append(row)
    t = pd.DataFrame(rows)
    # Holm correction within each family of DM tests
    for c in [c for c in t.columns if c.startswith("p_DM")]:
        t[c + "_holm"] = holm(t[c].values)
    tag = origin.split()[0]
    t.to_csv(OUT_TAB / f"T3_tests_{tag}_full.csv", index=False)
    show = pd.DataFrame({
        "Comparison": t.Comparison,
        "ΔMAE ADG": t.dMAE_adg.map(lambda v: f"{v:+.4f}"),
        "DM (SE) ADG": t.DM_adg.map(lambda v: f"{v:+.2f}"),
        "p (Holm)": t.p_DM_adg_holm.map(pval),
        "p TOST ADG": t.p_TOST_adg.map(pval),
        "ΔMAE W": t.dMAE_w.map(lambda v: f"{v:+.3f}"),
        "p W (Holm)": t.p_DM_w_holm.map(pval),
        "ΔMAE BCS": t.dMAE_bcs.map(lambda v: f"{v:+.3f}"),
        "p BCS (Holm)": t.p_DM_bcs_holm.map(pval),
        "p CRPS (Holm)": t.p_DM_CRPS_adg_holm.map(pval),
    })
    save(show, f"T3_tests_{tag}",
         f"Paired Diebold--Mariano tests (HLN-corrected, squared error; negative = LGS-MV better) and TOST "
         f"equivalence of MAE (margins {TOST_MARGIN_ADG} kg/d, {TOST_MARGIN_W} kg, {TOST_MARGIN_BCS} BCS), "
         f"origin {origin}; per-animal errors averaged over the {len(reps)} shared CV repeats (identical "
         f"splits). Holm-adjusted within each family.")
    return t


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def pval(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ablation_table(cv: pd.DataFrame):
    sub = cv[cv.origin.str.startswith("May")]
    ref_name = "A0 Full model"
    abl = sorted(m for m in sub.method.unique() if m.startswith("A") and m != ref_name)
    if not abl or ref_name not in sub.method.unique():
        return None
    base = sub[sub.method == ref_name]
    b_avg = avg_over_repeats(base).set_index("animal_id")
    rows = []
    for m in [ref_name] + abl:
        d = sub[sub.method == m]
        if d.pred_adg.isna().any():      # failed fits must not be averaged away
            rows.append({"Variant": m + f" [FAILED: {int(d.pred_adg.isna().sum())}/{len(d)} predictions NaN]", "MAE W": "--",
                         "MAE ADG": "--", "R²Δ": "--", "MAE BCS": "--", "CRPS ADG": "--", "Cov95 ADG": "--",
                         "p DM ADG vs full": "--", "p DM BCS vs full": "--"})
            continue
        pm = pd.DataFrame([point_metrics(g.reset_index(drop=True)) for _, g in d.groupby("repeat")]).mean()
        a = avg_over_repeats(d).set_index("animal_id").loc[b_avg.index]
        st, p = dm_test(((a.pred_adg - a.y_adg) ** 2).values, ((b_avg.pred_adg - b_avg.y_adg) ** 2).values)
        stb, pb = dm_test(((a.pred_bcs - a.y_bcs) ** 2).values, ((b_avg.pred_bcs - b_avg.y_bcs) ** 2).values)
        rows.append({"Variant": m, "MAE W": f"{pm.MAE_W:.2f}", "MAE ADG": f"{pm.MAE_ADG:.4f}",
                     "R²Δ": f"{pm.R2_Delta:.3f}", "MAE BCS": f"{pm.MAE_BCS:.3f}", "CRPS ADG": f"{pm.CRPS_ADG:.4f}",
                     "Cov95 ADG": f"{pm.Cov95_ADG:.2f}",
                     "p DM ADG vs full": "--" if m == ref_name else pval(p),
                     "p DM BCS vs full": "--" if m == ref_name else pval(pb)})
    t = pd.DataFrame(rows)
    save(t, "T4_ablation", "Ablations of LGS-MV (May origin, one 5-fold repeat, NUTS 4 × 1500 draws after 1500 "
                           "warm-up for every variant incl. the reference full model; identical splits). DM p-values "
                           "are paired against the full model.")
    return t


def convergence_table():
    """Per-method NUTS diagnostics over all CV fits (columns by position: the retry count was added later)."""
    import csv
    from config import OUT_LOG
    with open(OUT_LOG / "nuts_diagnostics_cv.csv", encoding="utf8") as fh:
        r = list(csv.reader(fh))[1:]
    d = pd.DataFrame([(x[0], x[1].split()[0], x[2], float(x[5]), float(x[6]), float(x[7])) for x in r],
                     columns=["Method", "Origin", "Scheme", "div", "rhat", "ess"])
    rows = []
    for (m, o, sc), g in d.groupby(["Method", "Origin", "Scheme"]):
        rows.append({"Method": m, "Origin": o, "Scheme": sc, "Fits": len(g), "Median max R-hat": f"{g.rhat.median():.3f}",
                     "Worst R-hat": f"{g.rhat.max():.2f}", "Fits R-hat > 1.05": int((g.rhat > 1.05).sum()),
                     "Fits R-hat > 1.2": int((g.rhat > 1.2).sum()), "Min ESS": f"{g.ess.min():.0f}",
                     "Divergences": int(g["div"].sum())})
    t = pd.DataFrame(rows)
    save(t, "T14_cv_convergence", "NUTS diagnostics of the cross-validation fits (population parameters, after the retry "
         "rule). Fits with R-hat > 1.05 or low ESS are not converged by usual standards.")
    return t


def strata_table(cv: pd.DataFrame, w: pd.DataFrame):
    sub = cv[cv.origin.str.startswith("May")]
    w = w.copy()
    w["age_tertile"] = pd.qcut(w.age_days_m2, 3, labels=["Youngest third", "Middle third", "Oldest third"])
    rows = []
    for m in ["B1 Mean gain", "B2 Linear trend", "B3 Ridge", "B5 Bayes, no images", PROPOSED]:
        if m not in sub.method.unique():
            continue
        a = avg_over_repeats(sub[sub.method == m]).merge(w[["animal_id", "age_tertile", "sex", "breed_group"]],
                                                         on="animal_id")
        for var in ("age_tertile", "sex", "breed_group"):
            for lvl, g in a.groupby(var, observed=True):
                e = g.pred_adg - g.y_adg
                rows.append({"Method": m, "Stratum": var.replace("_", " "), "Level": lvl, "n": len(g),
                             "MAE ADG": round(float(np.mean(np.abs(e))), 4),
                             "R²Δ": round(float(1 - np.sum(e ** 2) / np.sum((g.y_adg - g.y_adg.mean()) ** 2)), 3),
                             "MAE BCS": round(float(np.mean(np.abs(g.pred_bcs - g.y_bcs))), 3)})
    t = pd.DataFrame(rows)
    save(t, "T5_strata", "Descriptive accuracy by age tertile, sex and breed group (May origin, repeat-averaged "
                         "out-of-fold predictions). Strata are small; not confirmatory.")
    return t


def lobo_table():
    files = sorted(OUT_CV.glob("*__lobo__*.csv"))
    if not files:
        return None
    d = pd.concat([pd.read_csv(f, dtype={"animal_id": str}) for f in files])
    w = load_wide()[["animal_id", "breed_group"]]
    d = d.merge(w, on="animal_id")
    rows = []
    for (m, g), x in d.groupby(["method", "breed_group"]):
        e = x.pred_adg - x.y_adg
        rows.append({"Method": m, "Held-out group": g, "n": len(x), "MAE ADG": round(float(np.mean(np.abs(e))), 4),
                     "MAE W": round(float(np.mean(np.abs(x.pred_w - x.y_w))), 2),
                     "MAE BCS": round(float(np.mean(np.abs(x.pred_bcs - x.y_bcs))), 3),
                     "Cov95 ADG": round(float(x.cov95_adg.mean()), 2)})
    t = pd.DataFrame(rows).sort_values(["Held-out group", "Method"])
    save(t, "T6_lobo", "Leave-one-breed-group-out validation (May origin): every animal of the held-out group is "
                       "forecast by a model fitted without that group.")
    return t


def reweigh_list(cv: pd.DataFrame):
    sub = cv[(cv.origin.str.startswith("May")) & (cv.method == PROPOSED)]
    if sub.empty:
        return
    a = avg_over_repeats(sub).sort_values("p_risk", ascending=False)
    a["rank"] = np.arange(1, len(a) + 1)
    a["observed_underperformer"] = (a.y_adg < RISK_THRESHOLD).astype(int)
    cols = ["rank", "animal_id", "p_risk", "pred_adg", "adg_lo80", "adg_hi80", "y_adg", "observed_underperformer"]
    a[cols].round(4).to_csv(OUT_TAB / "reweigh_list.csv", index=False)


def main():
    w = load_wide()
    ceil = ceiling(w)
    c = pd.DataFrame([{k: round(v, 4) if isinstance(v, float) else v for k, v in ceil.items()}])
    save(c, "T1_ceiling", "Forecastability (noise) ceiling: test-retest correlation of monthly ADG "
                          "(April-May vs May-June), bootstrap 95 % CI, R²max = max(ρ, 0) and the R² attainable from "
                          "one past interval (ρ²).")
    print(ceiling_sensitivity(w).to_string())
    cv = load_cv("kfold")
    for origin in cv.origin.unique():
        c_o = dict(ceil)
        if origin.startswith("Apr2m"):
            c_o["R2max"] = ceil["R2max_2month"]
        main_table(cv, origin, c_o)
        if PROPOSED in cv[cv.origin == origin].method.unique():
            tests_table(cv, origin)
    ablation_table(cv)
    convergence_table()
    strata_table(cv, w)
    lobo_table()
    reweigh_list(cv)
    print(c.T)
    print(pd.read_csv(OUT_TAB / "T2_main_May.csv").to_string())


if __name__ == "__main__":
    main()
