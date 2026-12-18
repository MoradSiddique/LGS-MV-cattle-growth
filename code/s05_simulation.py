"""Step 5: simulation study with known truth.

Synthetic herds keep the real animals' covariates, ages, birth weights and April weights; afterwards each
animal grows at the herd-mean monthly rates plus a persistent individual gain deviation g_i, weighings carry
Student-t error and BCS is ordinal on a condition linked to g_i. The nominal reliability rho of the ADG
May-Jun signal is set to 0.1, 0.3 or 0.6 by choosing var(g); the realised value is reported per herd.
R2_oracle knows the true June weight but also the May weighing error, so it is an upper bound that no
forecast from the data can reach. A plain cross-validated OLS of ADG23 on ADG12 is reported as a simple feasible benchmark.
For each herd we (i) fit the full-data model and compare the estimated rho_model with the truth and
(ii) run one 5-fold animal-level CV and compare R2_Delta with the oracle R2 (the R2 obtained by
predicting with the true latent growth).
Outputs: outputs/tables/simulation_results.csv (+ T10_simulation .csv/.tex)
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd

import lgs_model as M
from config import OUT_TAB, SEED
from lgs_data import ORIGIN_MAY, repeated_folds, load_wide, truths
from lgs_metrics import point_metrics, summarize
from s04_full_fit import rho_model
from s06_evaluate import save as save_table

CFG = replace(M.BASE, views=())   # same sampler as the main model
RHOS = (0.1, 0.3, 0.6)     # nominal share from g; realised reliability is reported per herd
N_REP = 2          # synthetic herds per rho (laptop compute budget); increase for a larger study


def simulate(w0: pd.DataFrame, rho: float, rng) -> tuple[pd.DataFrame, np.ndarray]:
    """Returns the synthetic herd and the oracle ADG23 forecast. The realised reliability (share of
    observed ADG23 variance carried by the true signal, the quantity rho_model estimates) is stored in
    w.attrs['rho_realised'] (close to the nominal rho by construction)."""
    w = w0.copy()
    n = len(w)
    k, sig = 0.4, np.array([1.5, 1.8, 2.2])
    nu = 6.0
    a = np.stack([w[f"age_days_m{t}"].values for t in (1, 2, 3)], 1) / 365.25
    days = (a - a[:, :1]) * 365.25
    # True trajectories: each animal keeps its real April weight; afterwards it grows at the herd's mean
    # April->May / May->June rates plus its persistent deviation g_i (the only persistent component, so the
    # realised reliability is close to the nominal rho). Birth weight and ages are the real ones.
    real = np.stack([w0[f"weight_m{t}"].values for t in (1, 2, 3)], 1)
    mean_inc = (real - real[:, :1]).mean(0)                     # herd-mean cumulative gain since April
    # tau_g such that var(g) / (var(g) + noise var of ADG23) = rho
    noise = (nu / (nu - 2)) * (sig[1] ** 2 + sig[2] ** 2) / 31.0 ** 2
    tau_g = max(np.sqrt(rho * noise / (1 - rho)), 1e-4)
    g = tau_g * rng.standard_normal(n)
    mu = real[:, :1] + mean_inc + g[:, None] * days
    y = mu + sig * rng.standard_t(nu, size=mu.shape)
    for t in (1, 2, 3):
        w[f"weight_m{t}"] = y[:, t - 1]
    # BCS: ordinal on condition linked to g
    cut = np.array([-4.0, -1.5, 0.8, 2.8, 4.5, 6.0])
    c = 1.2 * rng.standard_normal(n)
    kappa = np.array([0.0, 1.2, 2.4])
    C = c[:, None] + kappa + 0.5 * (g / tau_g)[:, None]
    u = rng.logistic(size=C.shape)
    cat = ((C + u)[..., None] > cut).sum(-1)
    for t in (1, 2, 3):
        w[f"bcs_m{t}"] = 2.25 + 0.25 * cat[:, t - 1]
    w["adg12"] = (w.weight_m2 - w.weight_m1) / w.days12
    w["adg23"] = (w.weight_m3 - w.weight_m2) / w.days23
    true_adg23 = (mu[:, 2] - w.weight_m2.values) / w.days23.values     # best possible forecast of ADG23
    sig_part = np.var((mu[:, 2] - mu[:, 1]) / w.days23.values)
    w.attrs["rho_realised"] = float(sig_part / np.var(w.adg23.values))
    return w, true_adg23


def main():
    import sys
    if (OUT_TAB / "T10_simulation.csv").exists() and "--force" not in sys.argv:
        print("simulation already done (use --force to redo)")
        return
    from config import OUT_LOG
    lock = OUT_LOG / "s05.lock"
    if lock.exists() and "--force" not in sys.argv:
        print("another simulation run holds the lock; exiting")
        return
    lock.write_text("running")
    w0 = load_wide()
    rows = []
    method = M.make_method(CFG)
    for rho in RHOS:
        for rep in range(N_REP):
            t0 = time.time()
            # Fresh herds: v2 was chosen after inspecting herds from seed SEED + ..., so those are not reused here.
            rng = np.random.default_rng(SEED + 500000 + int(rho * 100) * 10 + rep)
            w, oracle = simulate(w0, rho, rng)
            d = M.build_fold(w, np.arange(len(w)), np.array([], int), ORIGIN_MAY, None, CFG)
            post, _ = M.fit(d, CFG, seed=rep)
            r_hat = rho_model(post, d, CFG)
            parts = []
            for r_, f, tr, te in repeated_folds(len(w), 1, seed=SEED + rep):
                ws, bs = method(w, tr, te, ORIGIN_MAY, None, rng)
                parts.append(summarize(ws, bs, truths(w, ORIGIN_MAY).iloc[te].reset_index(drop=True)))
            cvd = pd.concat(parts, ignore_index=True)
            pm = point_metrics(cvd)
            y = w.adg23.values
            r2_oracle = 1 - np.sum((y - oracle) ** 2) / np.sum((y - y.mean()) ** 2)
            from sklearn.linear_model import LinearRegression
            p_ols = np.full(len(w), np.nan)      # same folds as the model
            for r_, f, tr, te in repeated_folds(len(w), 1, seed=SEED + rep):
                p_ols[te] = LinearRegression().fit(w[["adg12"]].values[tr], y[tr]).predict(w[["adg12"]].values[te])
            r2_ols = 1 - np.sum((y - p_ols) ** 2) / np.sum((y - y.mean()) ** 2)
            rr = w.attrs["rho_realised"]
            rows.append({"rho_nominal": rho, "rho_true": round(rr, 3), "replicate": rep,
                         "rho_hat": float(r_hat.mean()),
                         "rho_lo": float(np.quantile(r_hat, 0.05)), "rho_hi": float(np.quantile(r_hat, 0.95)),
                         "rho_covered": float(np.quantile(r_hat, 0.05) <= rr <= np.quantile(r_hat, 0.95)),
                         "R2_oracle": r2_oracle, "R2_OLS_adg12": r2_ols, "R2_Delta": pm["R2_Delta"], "MAE_ADG": pm["MAE_ADG"],
                         "cov80_adg": pm["Cov80_ADG"], "cov95_adg": pm["Cov95_ADG"], "AUROC": pm.get("AUROC", np.nan)})
            print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(OUT_TAB / "simulation_results.csv", index=False)
    s = pd.DataFrame(rows)
    g = s.groupby("rho_nominal").agg(rho_true=("rho_true", "mean"), rho_hat=("rho_hat", "mean"), rho_covered=("rho_covered", "mean"),
                                  R2_oracle=("R2_oracle", "mean"), R2_OLS=("R2_OLS_adg12", "mean"), R2_Delta=("R2_Delta", "mean"),
                                  cov80=("cov80_adg", "mean"), cov95=("cov95_adg", "mean")).round(3).reset_index()
    save_table(g, "T10_simulation", f"Simulation study with known truth ({N_REP} synthetic herds per \u03c1, n = 98): "
               "recovery of \u03c1, 90 % CrI coverage of \u03c1, oracle, simple OLS and LGS-MV R\u00b2\u0394 and interval coverage (5-fold CV).")


if __name__ == "__main__":
    main()
