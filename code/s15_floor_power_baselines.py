"""Step 15 (added after v3, reviewer-strength analyses; reads v3 outputs, never rewrites them).

(a) Two further baselines under the same animal-level repeated 5-fold CV and identical splits as B1:
      B8 Animal BLUP shrinkage  - random-effects (compound-symmetry) model of all interval gains of an animal,
                                  adg_ij = mu_j + g_i + e_ij; variance components by moments on training animals;
                                  the test animal's g_i is the BLUP from its own past intervals.
      B9 Group mean (EB)        - sex x breed-group mean gain, partially pooled towards the herd mean
                                  (empirical-Bayes shrinkage, method-of-moments between-group variance).
    Last-gain persistence (ADG_next = last observed ADG) is already in the benchmark as B2.
(b) T16 noise floor: the smallest MAE any forecaster could reach if it knew every animal's persistent gain
    exactly, for a range of reliabilities of the target gain (raw test-retest, shared-weighing corrected,
    model-based), and the largest possible improvement over the mean-gain baseline B1.
(c) T17 power: minimum detectable MAE difference (80 % power) of the paired comparisons with n = 98 animals,
    the power to detect the largest achievable improvement from (b), and the TOST power at the 0.01 kg/d margin.
(d) T18: B8/B9 accuracy and paired tests against B1 and LGS-MV.

Usage: python s15_floor_power_baselines.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import OUT_CV, OUT_TAB, TOST_MARGIN_ADG
from lgs_baselines import _rms, _to_samples, targets
from lgs_data import ORIGIN_APR, ORIGIN_APR2, ORIGIN_MAY, load_wide
from lgs_metrics import dm_test, point_metrics, tost
from s03_cv import run_method, slug
from s06_evaluate import MAIN_METRICS, avg_over_repeats, boot_cis, boot_cis_repeat, fmt, holm, pval, save

ORIGINS = {"May": ORIGIN_MAY, "April": ORIGIN_APR, "Apr2m": ORIGIN_APR2}
N_REP = {"May": 10, "April": 10, "Apr2m": 5}          # same repeats as B0-B3 at each origin
# Interval gains available per animal, in time order; at each origin the target interval and the intervals
# observed before the origin.
PAST = {2: ["adg_b1", "adg12"], 1: ["adg_b1"]}
TARGET = {(2, 3): "adg23", (1, 2): "adg12", (1, 3): "adg13"}


# ----------------------------------------------------------------------------------------
# (a) baselines
# ----------------------------------------------------------------------------------------
def b8_animal_blup(w, tr, te, o, img, rng):
    """Compound-symmetry random-effects model of interval gains. On training animals, sigma_g^2 is the mean of
    the off-diagonal covariances among [past intervals..., target] (clipped at 0) and each interval's noise
    variance is its variance minus sigma_g^2. The test animal's deviation g_i is the BLUP from its past
    intervals; the forecast is the training mean of the target interval plus g_i."""
    adg, db = targets(w, o)
    cols = PAST[o.last]
    X = w[cols].values.astype(float)
    Y = np.column_stack([X, adg])
    C = np.cov(Y[tr], rowvar=False)
    k = C.shape[0]
    off = C[~np.eye(k, dtype=bool)]
    s2g = max(float(off.mean()), 0.0)
    noise = np.maximum(np.diag(C)[:-1] - s2g, 1e-8)
    Spp = s2g * np.ones((len(cols), len(cols))) + np.diag(noise)
    wts = s2g * np.linalg.solve(Spp, np.ones(len(cols)))        # BLUP weights
    g_hat = (X - X[tr].mean(0)) @ wts
    pred = adg[tr].mean() + g_hat
    sd = _rms(adg[tr] - pred[tr])
    return _to_samples(w, te, o, pred[te], np.full(len(te), db[tr].mean()), sd, db[tr].std(ddof=1), rng)


def b9_group_mean_eb(w, tr, te, o, img, rng):
    """Sex x breed-group mean gain, shrunk towards the herd mean by n_g tau^2 / (n_g tau^2 + s^2)."""
    adg, db = targets(w, o)
    grp = (w.sex.astype(str) + "|" + w.breed_group.astype(str)).values
    y, gt = adg[tr], grp[tr]
    mu = y.mean()
    s2 = float(np.var(y, ddof=1))
    stats_g = pd.DataFrame({"g": gt, "y": y}).groupby("g").y.agg(["mean", "count", "var"])
    s2w = float(np.nansum((stats_g["count"] - 1) * stats_g["var"]) / max((stats_g["count"] - 1).sum(), 1))
    # method-of-moments between-group variance
    ng = stats_g["count"].values
    tau2 = max(float(np.sum(ng * (stats_g["mean"].values - mu) ** 2) - (len(ng) - 1) * s2w) /
               float(ng.sum() - np.sum(ng ** 2) / ng.sum()), 0.0)
    shrink = (ng * tau2) / (ng * tau2 + s2w) if tau2 > 0 else np.zeros(len(ng))
    eff = dict(zip(stats_g.index, shrink * (stats_g["mean"].values - mu)))
    pred = mu + np.array([eff.get(g, 0.0) for g in grp])
    sd = _rms(y - pred[tr])
    return _to_samples(w, te, o, pred[te], np.full(len(te), db[tr].mean()), sd if s2 > 0 else 0.1,
                       db[tr].std(ddof=1), rng)


NEW = {"B8 Animal BLUP shrinkage": b8_animal_blup, "B9 Group mean (EB)": b9_group_mean_eb}


def load(origin, method):
    p = OUT_CV / f"{origin}__kfold__{slug(method)}.csv"
    return pd.read_csv(p, dtype={"animal_id": str})


# ----------------------------------------------------------------------------------------
# (b) noise floor
# ----------------------------------------------------------------------------------------
def var_g(w, sd_may):
    """Persistent-gain variance from cov(ADG12, ADG23) corrected for the shared May weighing (as T1b)."""
    cov = float(np.cov(w.adg12, w.adg23)[0, 1])
    d2 = float((w.days12 * w.days23).mean())
    return max(cov + sd_may ** 2 / d2, 0.0)


def noise_floor(w, b1, lgs, best):
    rho_model = pd.read_csv(OUT_TAB / "T9_loo.csv").set_index("Model").loc["LGS-MV"]
    lo_hi = [float(x) for x in rho_model["rho_model 90% CrI"].strip("[]").split(",")]
    ceil = pd.read_csv(OUT_TAB / "T1_ceiling.csv").iloc[0]
    rows = []
    for o, tgt in (("May", "adg23"), ("April", "adg12"), ("Apr2m", "adg13")):
        V = float(np.var(w[tgt], ddof=1))
        days = float(w[ORIGINS[o].days_col].mean())
        scen = [("Raw test-retest r (no May error)", var_g(w, 0.0) / V)]
        for sd in (1.0, 1.5, 2.0):
            scen.append((f"Shared-weighing corrected, May error SD {sd} kg", var_g(w, sd) / V))
        if o == "May":
            scen += [("Model-based rho_model (LGS-MV) mean", float(rho_model["rho_model mean"])),
                     ("Model-based rho_model, upper 90% CrI", lo_hi[1]),
                     ("Raw r, upper 95% bootstrap CI", float(ceil.rho_hi))]
        e1 = (b1[o].pred_adg - b1[o].y_adg).values
        mse1, mae1 = float(np.mean(e1 ** 2)), float(np.mean(np.abs(e1)))
        for name, rel in scen:
            rel = min(max(rel, 0.0), 1.0)
            # Oracle: knows each animal's persistent gain exactly but, like B1, estimates the herd mean from the
            # training animals. Its MSE is B1's MSE minus the persistent-signal variance; MAE scaled with the
            # empirical MAE/RMSE ratio of B1 (shape of the error distribution kept).
            mse_f = max(mse1 - rel * V, 0.0)
            mae_f = mae1 * np.sqrt(mse_f / mse1)
            rows.append({"Origin": o, "Target": tgt.upper(), "Reliability scenario": name, "Reliability": round(rel, 3),
                         "SD target (kg/d)": round(np.sqrt(V), 4), "MAE B1 (kg/d)": round(mae1, 4),
                         "MAE floor (kg/d)": round(mae_f, 4), "Max gain vs B1 (kg/d)": round(mae1 - mae_f, 4),
                         "Max gain vs B1 (kg, target weight)": round((mae1 - mae_f) * days, 2),
                         "Max gain vs B1 (%)": round(100 * (mae1 - mae_f) / mae1, 1),
                         "MAE LGS-MV (kg/d)": round(lgs[o], 4), "Best observed MAE (kg/d)": round(best[o][1], 4),
                         "Best observed method": best[o][0]})
    t = pd.DataFrame(rows)
    save(t, "T16_noise_floor",
         "Noise floor: smallest ADG MAE reachable by an oracle that knows each animal's persistent gain exactly "
         "(but estimates the herd mean from training animals, as B1 does), for a range of reliabilities of the target "
         "gain. MSE_floor = MSE_B1 - reliability x Var(target); MAE scaled by B1's MAE/RMSE ratio. 'Max gain vs B1' "
         "is the largest MAE improvement over the mean-gain baseline that any forecaster could achieve. MAEs are per "
         "animal, pooled over B1's CV repeats.")
    return t


# ----------------------------------------------------------------------------------------
# (c) power
# ----------------------------------------------------------------------------------------
def paired(a, b):
    reps = sorted(set(a.repeat) & set(b.repeat))
    A = avg_over_repeats(a[a.repeat.isin(reps)]).set_index("animal_id")
    B = avg_over_repeats(b[b.repeat.isin(reps)]).set_index("animal_id").loc[A.index]
    ea, eb = A.pred_adg - A.y_adg, B.pred_adg - B.y_adg
    return ea.values, eb.values, len(reps), A


def mde(sd, n, alpha=0.05, power=0.8):
    df = n - 1
    return (stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)) * sd / np.sqrt(n)


def tost_power(sd, n, margin, true_diff=0.0, sims=20000, seed=5):
    """Probability that TOST declares equivalence within +/-margin when the true MAE difference is true_diff."""
    rng = np.random.default_rng(seed)
    se = sd / np.sqrt(n)
    m = true_diff + se * rng.standard_normal(sims)
    s = se * np.sqrt(rng.chisquare(n - 1, sims) / (n - 1))
    tcrit = stats.t.ppf(0.95, n - 1)
    return float(np.mean((m - tcrit * s > -margin) & (m + tcrit * s < margin)))


def sim_power(rel, V, n, frac=1.0, alpha=0.05, sims=4000, seed=9):
    """Power of the paired DM test (squared error, HLN) and of a paired t-test on absolute errors, for a
    forecaster that captures a share `frac` of the persistent signal (frac = 1: oracle that knows g_i), against
    the herd mean, with n animals. Gaussian signal g ~ N(0, rel V) and noise e ~ N(0, (1 - rel) V)."""
    rng = np.random.default_rng(seed)
    hit_dm = hit_abs = 0
    dmae = []
    for _ in range(sims):
        g = rng.normal(0, np.sqrt(rel * V), n)
        e = rng.normal(0, np.sqrt((1 - rel) * V), n)
        y = g + e
        if frac >= 1:
            p = g
        else:   # noisy proxy of g whose best linear predictor explains frac of var(g)
            u = rng.normal(0, np.sqrt(rel * V * (1 - frac) / frac), n)
            p = frac * (g + u)
        ea, eb = y - p, y
        _, pd_ = dm_test(ea ** 2, eb ** 2)
        d = np.abs(ea) - np.abs(eb)
        pa = 2 * stats.t.sf(abs(d.mean() / (d.std(ddof=1) / np.sqrt(n))), n - 1)
        hit_dm += pd_ < alpha
        hit_abs += pa < alpha
        dmae.append(d.mean())
    return hit_dm / sims, hit_abs / sims, float(np.mean(dmae))


def n_needed(rel, V, frac=1.0, target=0.8):
    for n in (98, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 5000):
        if sim_power(rel, V, n, frac, sims=1000)[0] >= target:
            return n
    return ">5000"


def power_table(cv, floor, w):
    rows = []
    n_family = {"May": 18, "April": 18, "Apr2m": 17}          # DM comparisons per family in T3
    for o in ORIGINS:
        b1 = cv[(o, "B1 Mean gain")]
        for m in ("LGS-MV", "B5 Bayes, no images", "B2s Shrunk trend", "B3 SVR",
                  "B8 Animal BLUP shrinkage", "B9 Group mean (EB)"):
            if (o, m) not in cv:
                continue
            ea, eb, nrep, A = paired(cv[(o, m)], b1)
            dabs = np.abs(ea) - np.abs(eb)
            n = len(dabs)
            sd = float(dabs.std(ddof=1))
            st, p = dm_test(ea ** 2, eb ** 2)
            _, p_tost, _ = tost(np.abs(ea), np.abs(eb), TOST_MARGIN_ADG)
            h = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
            rows.append({
                "Origin": o, "Comparison": f"{m} vs B1", "n animals": n, "Shared repeats": nrep,
                "dMAE (kg/d)": round(float(dabs.mean()), 4), "95% CI dMAE": f"[{dabs.mean() - h:+.4f}, {dabs.mean() + h:+.4f}]",
                "SD per-animal |e| diff": round(sd, 4),
                "MDE 80% (alpha 0.05)": round(float(mde(sd, n)), 4),
                "MDE 80% (Holm worst case)": round(float(mde(sd, n, alpha=0.05 / n_family[o])), 4),
                "p DM (unadjusted)": round(p, 3), "p TOST 0.01": round(p_tost, 3),
                "TOST power at 0.01 if true diff 0": round(tost_power(sd, n, TOST_MARGIN_ADG), 3),
            })
    t = pd.DataFrame(rows)
    save(t, "T17_power",
         "Sample size and power of the paired comparisons with B1. n = animals (the independent unit; CV repeats "
         "re-split the same animals and add no independent information). Per-animal errors are averaged over the "
         "shared repeats, as in T3. MDE = minimum MAE difference detectable with 80 % power by a paired test "
         "(two-sided alpha 0.05, or alpha/m for the Holm worst case) given the observed SD of per-animal differences. "
         "TOST power = probability of declaring equivalence within +/-0.01 kg/d if the true difference were 0.")
    # Power to detect a forecaster that reaches (or reaches half of) the noise floor
    rows = []
    for o, tgt in (("May", "adg23"), ("April", "adg12"), ("Apr2m", "adg13")):
        V = float(np.var(w[tgt], ddof=1))
        fl = floor[floor.Origin == o]
        for _, r in fl.iterrows():
            if r["Reliability scenario"].startswith("Raw r, upper") or "SD 1.0" in r["Reliability scenario"]:
                continue
            for frac, lab in ((1.0, "Oracle (knows g_i)"), (0.5, "Captures half of the signal")):
                pdm, pabs, dm_ = sim_power(r.Reliability, V, 98, frac)
                rows.append({"Origin": o, "Reliability scenario": r["Reliability scenario"],
                             "Reliability": r.Reliability, "Forecaster": lab,
                             "Expected dMAE vs B1 (kg/d)": round(dm_, 4),
                             "Power, DM squared error (n=98)": round(pdm, 2),
                             "Power, paired t on |error| (n=98)": round(pabs, 2),
                             "Animals for 80% power (DM)": n_needed(r.Reliability, V, frac)})
    t2 = pd.DataFrame(rows)
    save(t2, "T17b_power_vs_floor",
         "Simulated power (4,000 Gaussian replicates, alpha 0.05 unadjusted) to detect, with the paired DM test used "
         "in the paper, a forecaster that knows each animal's persistent gain (oracle) or captures half of its "
         "variance, against the herd-mean forecast. Signal variance = reliability x Var(target), from T16. Animals "
         "for 80 % power from 1,000 replicates per candidate n.")
    return t, t2


# ----------------------------------------------------------------------------------------
def new_baseline_table(cv, w):
    rows, tests = [], []
    for o in ORIGINS:
        b1 = cv[(o, "B1 Mean gain")]
        for m in ("B1 Mean gain", "B2 Linear trend", "B2s Shrunk trend", *NEW):
            d = cv[(o, m)]
            per = []
            for rep, g in d.groupby("repeat"):
                r1 = b1[b1.repeat == rep]
                per.append(point_metrics(g.reset_index(drop=True),
                                         ref_mse_adg=float(np.mean((r1.pred_adg - r1.y_adg) ** 2))))
            pr = pd.DataFrame(per)
            rows.append({"Origin": o, "Method": m, "Repeats": len(pr),
                         "MAE ADG (kg/d)": f"{pr.MAE_ADG.mean():.4f} ± {pr.MAE_ADG.std(ddof=1):.4f}",
                         "MAE W (kg)": f"{pr.MAE_W.mean():.2f}", "R²Δ": f"{pr.R2_Delta.mean():.3f}",
                         "Skill vs B1": f"{pr.Skill_MSE_ADG.mean():+.3f}", "CRPS ADG": f"{pr.CRPS_ADG.mean():.4f}",
                         "Cov 80/95": f"{pr.Cov80_ADG.mean():.2f}/{pr.Cov95_ADG.mean():.2f}",
                         "Spearman": f"{pr.Spearman_ADG.mean():.2f}"})
        for m in NEW:
            for ref in ("B1 Mean gain", "LGS-MV"):
                ea, eb, nrep, _ = paired(cv[(o, m)], cv[(o, ref)])
                st, p = dm_test(ea ** 2, eb ** 2)
                dmae, p_tost, _ = tost(np.abs(ea), np.abs(eb), TOST_MARGIN_ADG)
                tests.append({"Origin": o, "Comparison": f"{m} vs {ref}", "Shared repeats": nrep,
                              "dMAE ADG": dmae, "DM": st, "p": p, "p TOST": p_tost})
    t = pd.DataFrame(tests)
    t["p (Holm)"] = holm(t.p.values)
    t = t.assign(**{"dMAE ADG": t["dMAE ADG"].map(lambda v: f"{v:+.4f}"), "DM": t.DM.map(lambda v: f"{v:+.2f}"),
                    "p": t.p.map(pval), "p (Holm)": t["p (Holm)"].map(pval), "p TOST": t["p TOST"].map(pval)})
    save(pd.DataFrame(rows), "T18_new_baselines",
         "Added baselines (same splits as B1; 10 repeats at May and April origins, 5 at the two-month horizon). B2 is "
         "last-gain persistence. B8 = animal-level BLUP shrinkage of past interval gains; B9 = sex x breed-group mean "
         "gain, empirical-Bayes shrunk to the herd mean.")
    save(t, "T18b_new_baseline_tests",
         "Paired DM tests (squared error, HLN-corrected; negative = first method better) and TOST (0.01 kg/d) for the "
         "added baselines; Holm over the 12 comparisons. Paired on shared repeats (3 with LGS-MV).")


def t2_rows(cv):
    """Rows for the new baselines in exactly the format of T2_main_<origin> (same code path as s06.main_table),
    written to T18c so that the v3 T2 tables are not touched."""
    ceil = pd.read_csv(OUT_TAB / "T1_ceiling.csv").iloc[0]
    out = []
    for o in ORIGINS:
        r2max = float(ceil.R2max_2month if o == "Apr2m" else ceil.R2max)
        ref = cv[(o, "B1 Mean gain")]
        for m in NEW:
            dm = cv[(o, m)]
            per = []
            for rep, g in dm.groupby("repeat"):
                rg = ref[ref.repeat == rep]
                per.append(point_metrics(g.reset_index(drop=True), ref_mae_adg=np.mean(np.abs(rg.pred_adg - rg.y_adg)),
                                         ref_mse_adg=np.mean((rg.pred_adg - rg.y_adg) ** 2), r2max=r2max))
            pr = pd.DataFrame(per)
            r = {k: pr[k].mean() for k in MAIN_METRICS if k in pr}
            sd = {k: pr[k].std(ddof=1) for k in MAIN_METRICS if k in pr}
            ci = {**boot_cis(avg_over_repeats(dm), ["AUROC", "Spearman_ADG"], n_boot=1000), **boot_cis_repeat(dm)}
            out.append({"Origin": o, "Method": m,
                        "MAE W (kg)": fmt(r["MAE_W"], sd["MAE_W"], nd=2), "MAE ADG (kg/d)": fmt(r["MAE_ADG"], sd["MAE_ADG"]),
                        "R²Δ [95% CI]": fmt(r["R2_Delta"], None, *ci["R2_Delta"]),
                        "R²Δ/R²max": fmt(r.get("CeilingRel_R2", np.nan), nd=2), "Skill vs B1": fmt(r["Skill_MSE_ADG"]),
                        "MAE BCS": fmt(r["MAE_BCS"], sd["MAE_BCS"]), "CRPS ADG": fmt(r["CRPS_ADG"], nd=4),
                        "Cov 80/95 ADG": f"{r['Cov80_ADG']:.2f}/{r['Cov95_ADG']:.2f}",
                        "AUROC": fmt(r.get("AUROC", np.nan), nd=2), "Spearman": fmt(r["Spearman_ADG"], nd=2),
                        "MAE ADG 95% CI": f"[{ci['MAE_ADG'][0]:.3f}, {ci['MAE_ADG'][1]:.3f}]"})
    save(pd.DataFrame(out), "T18c_new_baselines_T2format",
         "Added baselines B8 and B9 in the layout of Table 2 / S1 / S2 (same code path as s06).")


def main():
    w = load_wide()
    cv = {}
    for o, org in ORIGINS.items():
        for m, fn in NEW.items():
            cv[(o, m)] = run_method(m, fn, w, None, org, N_REP[o])
        for m in ("B1 Mean gain", "B2 Linear trend", "B2s Shrunk trend", "B3 SVR", "B5 Bayes, no images", "LGS-MV"):
            cv[(o, m)] = load(o, m)
    b1 = {o: avg_over_repeats(cv[(o, "B1 Mean gain")]) for o in ORIGINS}
    lgs = {o: float(np.mean([np.mean(np.abs(g.pred_adg - g.y_adg)) for _, g in cv[(o, "LGS-MV")].groupby("repeat")]))
           for o in ORIGINS}
    best = {}
    for o in ORIGINS:
        t2 = pd.read_csv(OUT_TAB / f"T2_main_{o}_full.csv")
        r = t2.loc[t2.MAE_ADG.idxmin()]
        best[o] = (r.Method, float(r.MAE_ADG))
    # B1 errors pooled over all its repeats (per animal, per repeat)
    b1_all = {o: cv[(o, "B1 Mean gain")] for o in ORIGINS}
    floor = noise_floor(w, b1_all, lgs, best)
    pw, pw2 = power_table(cv, floor, w)
    new_baseline_table(cv, w)
    t2_rows(cv)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(floor.to_string())
        print(pw.to_string())
        print(pw2.to_string())
        for n in ("T18_new_baselines", "T18b_new_baseline_tests", "T18c_new_baselines_T2format"):
            print(pd.read_csv(OUT_TAB / f"{n}.csv").to_string())


if __name__ == "__main__":
    main()
