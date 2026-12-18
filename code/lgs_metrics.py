"""Per-animal predictive summaries and aggregate metrics.

Every method (Bayesian or point) hands back predictive *samples* for the target
weight and BCS of each test animal; point methods get a Gaussian predictive
whose SD is their out-of-fold residual SD on the training animals. ADG is
derived from weight samples as (W_target - W_last_observed) / days, exactly
how the observed ADG is defined, so all methods are scored on equal terms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

from config import RISK_THRESHOLD


def crps_samples(x: np.ndarray, y: float) -> float:
    """CRPS = E|X-y| - 0.5 E|X-X'| using the sorted-sample identity (O(S log S))."""
    x = np.sort(np.asarray(x, float))
    s = len(x)
    term1 = np.mean(np.abs(x - y))
    i = np.arange(1, s + 1)
    term2 = np.sum((2 * i - s - 1) * x) / (s * s)
    return float(term1 - term2)


def log_score(x: np.ndarray, y: float) -> float:
    """Log predictive density at y from a Gaussian KDE of the samples (Silverman)."""
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    if sd <= 0:
        sd = 1e-6
    h = 1.06 * sd * len(x) ** (-1 / 5)
    dens = np.mean(stats.norm.pdf((y - x) / h)) / h
    return float(np.log(max(dens, 1e-300)))


def summarize(w_s: np.ndarray, bcs_s: np.ndarray, t: pd.DataFrame) -> pd.DataFrame:
    """w_s, bcs_s: [n_test, S] samples. t: truths rows aligned with test animals."""
    rows = []
    for j in range(len(t)):
        r = t.iloc[j]
        ws = w_s[j]
        adg = (ws - r.w_last) / r.days
        bs = bcs_s[j]
        q_adg = np.quantile(adg, [0.025, 0.10, 0.90, 0.975])
        q_w = np.quantile(ws, [0.025, 0.10, 0.90, 0.975])
        q_b = np.quantile(bs, [0.025, 0.10, 0.90, 0.975])
        rows.append({
            "animal_id": r.animal_id,
            "y_w": r.y_w, "y_adg": r.y_adg, "y_bcs": r.y_bcs,
            "pred_w": ws.mean(), "pred_adg": adg.mean(), "pred_bcs": bs.mean(),
            "sd_adg": adg.std(ddof=1), "sd_w": ws.std(ddof=1), "sd_bcs": bs.std(ddof=1),
            "adg_lo95": q_adg[0], "adg_lo80": q_adg[1], "adg_hi80": q_adg[2], "adg_hi95": q_adg[3],
            "w_lo95": q_w[0], "w_lo80": q_w[1], "w_hi80": q_w[2], "w_hi95": q_w[3],
            "cov80_adg": float(q_adg[1] <= r.y_adg <= q_adg[2]),
            "cov95_adg": float(q_adg[0] <= r.y_adg <= q_adg[3]),
            "cov80_w": float(q_w[1] <= r.y_w <= q_w[2]),
            "cov95_w": float(q_w[0] <= r.y_w <= q_w[3]),
            "cov80_bcs": float(q_b[1] <= r.y_bcs <= q_b[2]),
            "cov95_bcs": float(q_b[0] <= r.y_bcs <= q_b[3]),
            "crps_adg": crps_samples(adg, r.y_adg),
            "crps_w": crps_samples(ws, r.y_w),
            "crps_bcs": crps_samples(bs, r.y_bcs),
            "logs_adg": log_score(adg, r.y_adg),
            "p_risk": float(np.mean(adg < RISK_THRESHOLD)),
        })
    return pd.DataFrame(rows)


def gaussian_samples(mu: np.ndarray, sd: float | np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    mu = np.asarray(mu, float)[:, None]
    sd = np.broadcast_to(np.asarray(sd, float), mu.shape[:1])[:, None]
    return mu + sd * rng.standard_normal((mu.shape[0], n))


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def point_metrics(d: pd.DataFrame, ref_mae_adg: float | None = None, ref_mse_adg: float | None = None,
                  r2max: float | None = None) -> dict:
    """Aggregate metrics over a set of per-animal predictions (one prediction per animal)."""
    e_adg = d.pred_adg - d.y_adg
    e_w = d.pred_w - d.y_w
    e_b = d.pred_bcs - d.y_bcs
    out = {
        "MAE_W": np.mean(np.abs(e_w)), "RMSE_W": np.sqrt(np.mean(e_w ** 2)), "R2_W": r2(d.y_w, d.pred_w),
        "MAE_ADG": np.mean(np.abs(e_adg)), "RMSE_ADG": np.sqrt(np.mean(e_adg ** 2)),
        "R2_Delta": r2(d.y_adg, d.pred_adg),
        "MAE_BCS": np.mean(np.abs(e_b)), "RMSE_BCS": np.sqrt(np.mean(e_b ** 2)), "R2_BCS": r2(d.y_bcs, d.pred_bcs),
        "CRPS_ADG": d.crps_adg.mean(), "CRPS_W": d.crps_w.mean(), "CRPS_BCS": d.crps_bcs.mean(),
        "LogS_ADG": d.logs_adg.mean(),
        "Cov80_ADG": d.cov80_adg.mean(), "Cov95_ADG": d.cov95_adg.mean(),
        "Cov80_W": d.cov80_w.mean(), "Cov95_W": d.cov95_w.mean(),
        "Cov80_BCS": d.cov80_bcs.mean(), "Cov95_BCS": d.cov95_bcs.mean(),
        "Spearman_ADG": stats.spearmanr(d.pred_adg, d.y_adg).statistic,
    }
    if ref_mae_adg is not None:
        out["MASE_ADG"] = out["MAE_ADG"] / ref_mae_adg
    if ref_mse_adg is not None:
        out["Skill_MSE_ADG"] = 1 - np.mean(e_adg ** 2) / ref_mse_adg
    if r2max is not None and r2max > 0:
        out["CeilingRel_R2"] = out["R2_Delta"] / r2max
    # Risk of underperformance.
    y_risk = (d.y_adg < RISK_THRESHOLD).astype(int)
    if y_risk.nunique() == 2:
        out["AUROC"] = roc_auc_score(y_risk, d.p_risk)
        out["AUPRC"] = average_precision_score(y_risk, d.p_risk)
        out["BalAcc"] = balanced_accuracy_score(y_risk, (d.p_risk >= 0.5).astype(int))
        out["Brier"] = np.mean((d.p_risk - y_risk) ** 2)
        out["Prevalence"] = y_risk.mean()
    # Precision@top 20 %: of the 20 % of animals ranked most at risk, the share that are truly
    # in the bottom 20 % of observed ADG.
    k = max(1, int(round(0.2 * len(d))))
    flagged = d.sort_values(["p_risk", "pred_adg"], ascending=[False, True]).head(k).index
    truly_low = d.sort_values("y_adg").head(k).index
    out["Prec@20"] = len(set(flagged) & set(truly_low)) / k
    return {k: float(v) for k, v in out.items()}


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray) -> tuple[float, float]:
    """Paired Diebold-Mariano test (cross-sectional, h=1) with the Harvey-Leybourne-Newbold
    small-sample correction. Positive statistic = method A has larger loss."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    s = d.std(ddof=1)
    if s == 0:
        return 0.0, 1.0
    dm = d.mean() / (s / np.sqrt(n))
    hln = dm * np.sqrt((n + 1 - 2 + 0) / n)   # h = 1 -> sqrt((n-1)/n)
    p = 2 * stats.t.sf(abs(hln), df=n - 1)
    return float(hln), float(p)


def tost(loss_a: np.ndarray, loss_b: np.ndarray, margin: float) -> tuple[float, float, float]:
    """Two one-sided t-tests for equivalence of mean absolute errors within +/- margin.
    Returns (mean difference, p_TOST, 90 % CI half-width)."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return float(m), 0.0 if abs(m) < margin else 1.0, 0.0
    p_lo = stats.t.sf((m + margin) / se, n - 1)
    p_hi = stats.t.cdf((m - margin) / se, n - 1)
    return float(m), float(max(p_lo, p_hi)), float(stats.t.ppf(0.95, n - 1) * se)


def bootstrap_ci(d: pd.DataFrame, fn, n_boot: int = 2000, seed: int = 1) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(d)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals.append(fn(d.iloc[idx].reset_index(drop=True)))
        except Exception:
            continue
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
