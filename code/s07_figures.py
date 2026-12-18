"""Step 7: publication figures (600-dpi PNG + PDF + SVG in outputs/figures)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

from config import OUT_CV, OUT_DATA, OUT_FEAT, OUT_TAB, RISK_THRESHOLD, VIEWS
from lgs_data import load_wide
from lgs_plot import CAT, DOUBLE, GRID, INK2, NEUTRAL, PROPOSED_C, SINGLE, panel_label, save, setup

setup()
SHORT = {"B0 Carry-forward": "B0 Carry-forward", "B1 Mean gain": "B1 Mean gain", "B2 Linear trend": "B2 Linear trend",
         "B2s Shrunk trend": "B2s Shrunk trend", "B3 Ridge": "B3 Ridge", "B3 RF": "B3 Random forest",
         "B3 GBM": "B3 Gradient boosting", "B3 SVR": "B3 SVR", "B4 Brody NLME": "B4 Brody NLME",
         "B5 Bayes, no images": "B5 Bayes, no images", "B6 CNN fusion": "B6 Image fusion (M7)",
         "B7 Image-weight trend": "B7 Image weight → trend", "LGS-MV": "LGS-MV (proposed)",
         "E1 Elastic net (nested CV)": "E1 Elastic net", "E2 Huber robust (nested CV)": "E2 Huber robust",
         "E3 Gaussian process (ARD)": "E3 Gaussian process", "E4 Random forest (nested CV)": "E4 RF (tuned)",
         "E5 Gradient boosting (nested CV)": "E5 GBM (tuned)", "E6 Stacked ensemble (nested CV)": "E6 Stacked ensemble"}


# ----------------------------------------------------------------------------------------
# Data-processing figures
# ----------------------------------------------------------------------------------------
def fig_data_overview(w: pd.DataFrame):
    fig, axs = plt.subplots(2, 2, figsize=(DOUBLE, 4.9))
    ax = axs[0, 0]
    for _, r in w.iterrows():
        ages = [0, r.age_days_m1, r.age_days_m2]
        wts = [r.birth_weight, r.weight_m1, r.weight_m2]
        ax.plot(ages, wts, color=NEUTRAL, lw=0.4, alpha=0.6, zorder=1)
        ax.plot([r.age_days_m2, r.age_days_m3], [r.weight_m2, r.weight_m3], color=CAT[1], lw=0.4, alpha=0.6,
                ls=(0, (2, 1.5)), zorder=1)
    ax.scatter(np.zeros(len(w)), w.birth_weight, s=4, color=INK2, zorder=2, lw=0)
    for t, c in ((1, INK2), (2, INK2), (3, CAT[1])):
        ax.scatter(w[f"age_days_m{t}"], w[f"weight_m{t}"], s=4, color=c, zorder=2, lw=0)
    ax.set_xlabel("Age (days)")
    ax.set_ylabel("Live weight (kg)")
    ax.legend(handles=[Line2D([], [], color=NEUTRAL, lw=1, label="Birth → Apr → May (inputs)"),
                       Line2D([], [], color=CAT[1], lw=1, ls=(0, (2, 1.5)), label="May → Jun (target, held out)")],
              loc="lower right")
    panel_label(ax, "a")

    ax = axs[0, 1]
    lv = np.round(np.arange(2.25, 3.76, 0.25), 2)
    bottom = np.zeros(3)
    shades = plt.cm.Blues(np.linspace(0.25, 0.95, len(lv)))
    for i, l in enumerate(lv):
        h = np.array([(w[f"bcs_m{t}"].round(2) == l).sum() for t in (1, 2, 3)])
        ax.bar([1, 2, 3], h, bottom=bottom, color=shades[i], edgecolor="white", lw=0.8, width=0.62, label=f"{l:.2f}")
        bottom += h
    ax.set_xticks([1, 2, 3], ["9 Apr", "9 May", "9 Jun\n(target)"])
    ax.set_ylabel("Animals")
    ax.legend(title="BCS", ncol=1, loc="upper left", bbox_to_anchor=(1.0, 1.0), title_fontsize=7)
    panel_label(ax, "b")

    ax = axs[1, 0]
    ax.scatter(w.adg12, w.adg23, s=10, color=PROPOSED_C, alpha=0.8, lw=0)
    lim = [min(w.adg12.min(), w.adg23.min()) - 0.03, max(w.adg12.max(), w.adg23.max()) + 0.03]
    ax.plot(lim, lim, color=GRID, lw=0.8, zorder=0)
    b = np.polyfit(w.adg12, w.adg23, 1)
    xs = np.linspace(*lim, 10)
    ax.plot(xs, np.polyval(b, xs), color=INK2, lw=1)
    ax.axhline(RISK_THRESHOLD, color=CAT[7], lw=0.7, ls=(0, (3, 2)))
    ax.text(lim[0] + 0.01, RISK_THRESHOLD - 0.012, f"risk threshold {RISK_THRESHOLD} kg/d", ha="left", va="top",
            fontsize=6.5, color=INK2)
    r = np.corrcoef(w.adg12, w.adg23)[0, 1]
    ax.text(0.03, 0.97, f"r = {r:.3f}\nR²max ≈ {max(r, 0):.3f}", transform=ax.transAxes, va="top")
    ax.set_xlabel("ADG Apr–May (kg/d)")
    ax.set_ylabel("ADG May–Jun (kg/d)")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    panel_label(ax, "c")

    ax = axs[1, 1]
    bins = np.linspace(-0.1, 0.75, 30)
    ax.hist(w.adg_b1, bins=bins, color=NEUTRAL, alpha=0.35, label="Birth–Apr", lw=0)
    ax.hist(w.adg12, bins=bins, histtype="step", color=PROPOSED_C, lw=1.3, label="Apr–May")
    ax.hist(w.adg23, bins=bins, histtype="step", color=CAT[1], lw=1.3, ls=(0, (3, 1.5)), label="May–Jun (target)")
    ax.set_xlabel("Average daily gain (kg/d)")
    ax.set_ylabel("Animals")
    ax.legend()
    panel_label(ax, "d")
    fig.tight_layout(w_pad=2.5, h_pad=1.5)
    save(fig, "Fig1_data_overview")


def fig_image_pipeline(w: pd.DataFrame):
    qc_p = OUT_FEAT / "image_qc.csv"
    if not qc_p.exists():
        return
    qc = pd.read_csv(qc_p, dtype={"animal_id": str})
    ids = [w.animal_id.iloc[0], w.animal_id.iloc[len(w) // 2]]
    fig = plt.figure(figsize=(DOUBLE, 6.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[2.0, 1.0], hspace=0.28)
    gs = outer[0].subgridspec(2, 4, wspace=0.05, hspace=0.08)
    gb = outer[1].subgridspec(1, 3, wspace=0.55)
    for ri, aid in enumerate(ids):
        for ci, v in enumerate(VIEWS):
            ax = fig.add_subplot(gs[ri, ci])
            img = np.asarray(Image.open(OUT_DATA / "images" / "M1" / f"{aid}_{v}.jpg").convert("RGB")).astype(float) / 255
            m = np.asarray(Image.open(OUT_FEAT / "masks" / "M1" / f"{aid}_{v}.png")) > 0
            over = img.copy()
            over[~m] = over[~m] * 0.35 + 0.65                      # fade background
            ax.imshow(over)                      # true aspect ratio (no stretching)
            ax.set_anchor("C")
            ax.contour(m, levels=[0.5], colors=[CAT[1]], linewidths=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if ri == 0:
                ax.set_title(v, fontsize=8)
            if ci == 0:
                ax.set_ylabel(f"Animal {aid}", fontsize=7)
    panel_label(fig.axes[0], "a", x=-0.12, y=1.08)
    ax = fig.add_subplot(gb[0, 0])
    rate = qc.groupby(["view", "visit"]).qc_pass.mean().unstack().reindex(VIEWS)
    y = np.arange(len(VIEWS))
    ax.barh(y - 0.18, rate[1] * 100, height=0.34, color=NEUTRAL, label="9 Apr")
    ax.barh(y + 0.18, rate[2] * 100, height=0.34, color=PROPOSED_C, label="9 May")
    ax.set_yticks(y, VIEWS)
    ax.invert_yaxis()
    ax.set_xlabel("Photos passing QC (%)")
    ax.set_xlim(0, 100)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6)
    panel_label(ax, "b", x=-0.38, y=1.1)
    # silhouette trait vs tape / weight
    z = np.load(OUT_FEAT / "image_features.npz", allow_pickle=True)
    idx = [list(z["animal_id"]).index(a) for a in w.animal_id]
    names = list(z["silnames_Side"])
    depth = z["sil_Side"][idx][:, :, names.index("depth_cm")]
    area = z["sil_Side"][idx][:, :, names.index("area_cm2")]
    ax = fig.add_subplot(gb[0, 1])
    for t, c in ((0, NEUTRAL), (1, PROPOSED_C)):
        ax.scatter(w[f"weight_m{t + 1}"], area[:, t] / 1e3, s=5, color=c, lw=0, label=["9 Apr", "9 May"][t])
    rr = np.corrcoef(np.r_[w.weight_m1, w.weight_m2], np.r_[area[:, 0], area[:, 1]])[0, 1]
    ax.text(0.03, 0.95, f"r = {rr:.2f}", transform=ax.transAxes, va="top")
    ax.set_xlabel("Scale weight (kg)")
    ax.set_ylabel("Side silhouette area\n(10³ cm², tape-scaled)")
    panel_label(ax, "c", x=-0.38)
    ax = fig.add_subplot(gb[0, 2])
    for t, c in ((0, NEUTRAL), (1, PROPOSED_C)):
        jit = np.random.default_rng(t).uniform(-0.06, 0.06, len(w))
        ax.scatter(w[f"bcs_m{t + 1}"] + jit, depth[:, t], s=5, color=c, lw=0)
    rr = np.corrcoef(np.r_[w.bcs_m1, w.bcs_m2], np.r_[depth[:, 0], depth[:, 1]])[0, 1]
    ax.text(0.03, 0.95, f"r = {rr:.2f}", transform=ax.transAxes, va="top")
    ax.set_xlabel("Body condition score")
    ax.set_ylabel("Side torso depth (cm)")
    panel_label(ax, "d", x=-0.38)
    save(fig, "Fig2_image_pipeline")


# ----------------------------------------------------------------------------------------
# Performance figures
# ----------------------------------------------------------------------------------------
def _main(tag):
    p = OUT_TAB / f"T2_main_{tag}_full.csv"
    return pd.read_csv(p) if p.exists() else None


def fig_main_performance(ceil, tag="May", name="Fig3_main_performance"):
    HZ = {"May": "May–Jun", "April": "Apr–May", "Apr2m": "Apr–Jun"}[tag]
    t = _main(tag)
    if t is None:
        return
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 0.2 * len(t) + 0.9), sharey=True)
    t = t.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(t))
    cols = [PROPOSED_C if m == "LGS-MV" else (CAT[2] if m.startswith(("B4", "B5")) else NEUTRAL) for m in t.Method]
    specs = [("MAE_ADG", f"MAE of ADG {HZ} (kg/d)", None), ("R2_Delta", f"R²Δ (ADG {HZ})", ceil),
             ("CRPS_ADG", "CRPS of ADG (kg/d)", None)]
    for ax, (k, lab, ref) in zip(axs, specs):
        has_ci = f"{k}_lo" in t
        for i, r in t.iterrows():
            v = r[k]
            if k == "R2_Delta" and v < -0.6:
                ax.annotate(f"{v:.2f} →", (-0.6, i), xytext=(2, 0), textcoords="offset points", va="center",
                            fontsize=6, color=INK2)
                continue
            if has_ci and np.isfinite(r.get(f"{k}_lo", np.nan)):
                ax.plot([max(r[f"{k}_lo"], -0.6 if k == "R2_Delta" else -1), r[f"{k}_hi"]], [i, i], color=cols[i], lw=1)
            ax.plot(v, i, "o", ms=4.5, color=cols[i], mec="white", mew=0.6)
        if ref is not None:
            ax.axvspan(ref["rho_lo"] if False else 0, ref["R2max"], color=PROPOSED_C, alpha=0.08, lw=0)
            ax.axvline(ref["R2max"], color=PROPOSED_C, lw=0.8, ls=(0, (3, 2)))
            ax.text(ref["R2max"], len(t) - 0.4, " R²max", color=PROPOSED_C, fontsize=6.5, va="bottom")
            ax.axvline(0, color=INK2, lw=0.6)
            ax.set_xlim(-0.6, max(0.2, ref["R2max"] + 0.05))
        if k == "MAE_ADG":
            b1 = t.loc[t.Method == "B1 Mean gain", k]
            if len(b1):
                ax.axvline(float(b1.iloc[0]), color=GRID, lw=0.8, zorder=0)
            ax.set_xlim(right=min(0.2, t[k].max() * 1.05 if t[k].max() < 0.2 else 0.2))
            for i, r in t.iterrows():
                if r[k] > 0.2:
                    ax.annotate(f"{r[k]:.2f} →", (0.2, i), xytext=(-24, 0), textcoords="offset points",
                                va="center", fontsize=6, color=INK2)
        if k == "CRPS_ADG":
            ax.set_xlim(right=min(0.15, t[k].max() * 1.05 if t[k].max() < 0.15 else 0.15))
            for i, r in t.iterrows():
                if r[k] > 0.15:
                    ax.annotate(f"{r[k]:.2f} →", (0.15, i), xytext=(-24, 0), textcoords="offset points",
                                va="center", fontsize=6, color=INK2)
        ax.set_xlabel(lab)
        ax.grid(axis="x", lw=0.4)
    axs[0].set_yticks(y, [SHORT.get(m, m) for m in t.Method])
    for ax, l in zip(axs, "abc"):
        panel_label(ax, l, x=-0.08 if l != "a" else -0.55)
    fig.tight_layout(w_pad=1.2)
    save(fig, name)


def fig_horizons(ceil):
    """Achieved R2_Delta vs the noise ceiling at the three forecast horizons (key methods)."""
    tags = [("April", "Apr→May\n(1 month)", ceil["R2max"]), ("May", "May→Jun\n(1 month)", ceil["R2max"]),
            ("Apr2m", "Apr→Jun\n(2 months)", ceil["R2max_2month"])]
    methods = ["B1 Mean gain", "B3 Ridge", "E6 Stacked ensemble (nested CV)", "B5 Bayes, no images", "LGS-MV"]
    fig, ax = plt.subplots(figsize=(DOUBLE * 0.62, 2.8))
    width = 0.15
    for i, (tag, lab, r2m) in enumerate(tags):
        t = _main(tag)
        ax.add_patch(plt.Rectangle((i - 0.42, 0), 0.84, r2m, color=PROPOSED_C, alpha=0.08, lw=0))
        ax.hlines(r2m, i - 0.42, i + 0.42, color=PROPOSED_C, lw=0.9, ls=(0, (3, 2)))
        if t is None:
            continue
        for j, m in enumerate(methods):
            r = t[t.Method == m]
            if r.empty:
                continue
            x = i + (j - 2) * width
            c = PROPOSED_C if m == "LGS-MV" else [NEUTRAL, CAT[3], CAT[1], CAT[2]][j % 4]
            v = float(r.R2_Delta.iloc[0])
            ax.plot([x, x], [r.R2_Delta_lo.iloc[0], r.R2_Delta_hi.iloc[0]], color=c, lw=1)
            ax.plot(x, v, "o", color=c, ms=4.5, mec="white", mew=0.6, label=SHORT.get(m, m) if i == 0 else None)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(range(3), [t[1] for t in tags])
    ax.set_ylabel("R²Δ of average daily gain")
    ax.set_ylim(-0.55, 0.3)
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.text(2, tags[2][2] + 0.012, "uncorrected test–retest R²max", color=PROPOSED_C, fontsize=5.5, va="bottom", ha="center")
    fig.tight_layout()
    save(fig, "Fig12_horizons_vs_ceiling")


def _load(method, origin="May", scheme="kfold"):
    import re
    f = OUT_CV / f"{origin}__{scheme}__{re.sub(r'[^A-Za-z0-9]+', '_', method).strip('_')}.csv"
    return pd.read_csv(f, dtype={"animal_id": str}) if f.exists() else None


def fig_pred_vs_obs():
    d = _load("LGS-MV")
    if d is None:
        return
    a = d.groupby("animal_id").mean(numeric_only=True).reset_index()
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.5))
    for ax, (k, lo, hi, lab) in zip(axs, [("w", "w_lo80", "w_hi80", "June weight (kg)"),
                                          ("adg", "adg_lo80", "adg_hi80", "ADG May–Jun (kg/d)"),
                                          ("bcs", None, None, "June BCS")]):
        x, y = a[f"y_{k}"], a[f"pred_{k}"]
        if lo:
            ax.vlines(x, a[lo], a[hi], color=PROPOSED_C, alpha=0.25, lw=0.7)
        jit = np.random.default_rng(0).uniform(-0.04, 0.04, len(x)) if k == "bcs" else 0
        ax.scatter(x + jit, y, s=7, color=PROPOSED_C, lw=0, zorder=3)
        lim = [min(x.min(), y.min()), max(x.max(), y.max())]
        pad = 0.05 * (lim[1] - lim[0])
        lim = [lim[0] - pad, lim[1] + pad]
        ax.plot(lim, lim, color=INK2, lw=0.6, ls=(0, (3, 2)))
        ax.set_xlim(lim)
        ax.set_ylim(lim if k != "adg" else (min(lim[0], a[lo].min()), max(lim[1], a[hi].max())))
        ax.set_xlabel(f"Observed {lab}")
        ax.set_ylabel(f"Forecast {lab}")
        mae = np.mean(np.abs(d[f"pred_{k}"] - d[f"y_{k}"]))     # mean over repeats, as in Table 2
        ax.text(0.03, 0.97, f"MAE = {mae:.3f}" if k != "w" else f"MAE = {mae:.2f} kg", transform=ax.transAxes,
                va="top")
    for ax, l in zip(axs, "abc"):
        panel_label(ax, l, x=-0.3)
    fig.tight_layout(w_pad=1.6)
    save(fig, "Fig4_forecast_vs_observed")


def fig_calibration():
    methods = ["LGS-MV", "B5 Bayes, no images", "B3 Ridge", "B1 Mean gain", "B2 Linear trend"]
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.5))
    nominal = np.array([0.8, 0.95])
    for i, m in enumerate(methods):
        d = _load(m)
        if d is None:
            continue
        c = PROPOSED_C if m == "LGS-MV" else CAT[(i + 1) % len(CAT)]
        emp = [d.cov80_adg.mean(), d.cov95_adg.mean()]
        axs[0].plot(nominal * 100, np.array(emp) * 100, "o-", color=c, ms=3.5, lw=1, label=SHORT[m])
        # (weight intervals are an exact linear map of the ADG intervals, so panel b shows BCS instead)
        empb = [d.cov80_bcs.mean(), d.cov95_bcs.mean()]
        axs[1].plot(nominal * 100, np.array(empb) * 100, "o-", color=c, ms=3.5, lw=1)
        # risk reliability (pooled over repeats)
        yb = (d.y_adg < RISK_THRESHOLD).astype(float)
        bins = np.array([0, 0.1, 0.2, 0.35, 0.5, 1.0001])
        g = pd.cut(d.p_risk, bins, include_lowest=True)
        rel = pd.DataFrame({"p": d.p_risk, "y": yb, "g": g}).groupby("g", observed=True).agg(p=("p", "mean"), y=("y", "mean"),
                                                                                             n=("y", "size"))
        rel = rel[rel.n >= 10]
        axs[2].plot(rel.p, rel.y, "o-", color=c, ms=3.5, lw=1)
    for ax, t in zip(axs[:2], ["ADG May–Jun (and June weight)", "June BCS"]):
        ax.plot([75, 100], [75, 100], color=INK2, lw=0.6, ls=(0, (3, 2)))
        ax.set_xlabel("Nominal interval coverage (%)")
        ax.set_ylabel("Empirical coverage (%)")
        ax.set_title(t)
        ax.set_xlim(75, 100)
        ax.set_ylim(40, 101)
    axs[2].plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=(0, (3, 2)))
    axs[2].set_xlabel("Forecast P(ADG < 0.25 kg/d)")
    axs[2].set_ylabel("Observed frequency")
    axs[2].set_title("Underperformance risk")
    axs[2].set_xlim(0, 0.8)
    axs[2].set_ylim(0, 0.8)
    axs[0].legend(loc="lower right", fontsize=6)
    for ax, l in zip(axs, "abc"):
        panel_label(ax, l, x=-0.28)
    fig.tight_layout(w_pad=1.6)
    save(fig, "Fig5_calibration")


def fig_ablation():
    p = OUT_TAB / "T4_ablation.csv"
    if not p.exists():
        return
    t = pd.read_csv(p)
    full = _load("A0 Full model")
    rows = []
    for m in t.Variant:
        if m.startswith("A0") or "[FAILED" in m:
            continue
        d = _load(m)
        if d is None:
            continue
        reps = sorted(d.repeat.unique())
        f = full[full.repeat.isin(reps)].groupby("animal_id").mean(numeric_only=True)
        a = d.groupby("animal_id").mean(numeric_only=True).loc[f.index]
        for k in ("adg", "bcs"):
            diff = np.abs(a[f"pred_{k}"] - a[f"y_{k}"]) - np.abs(f[f"pred_{k}"] - f[f"y_{k}"])
            se = diff.std(ddof=1) / np.sqrt(len(diff))
            rows.append({"variant": m, "target": k, "d": diff.mean(), "lo": diff.mean() - 1.96 * se,
                         "hi": diff.mean() + 1.96 * se})
    r = pd.DataFrame(rows)
    if r.empty:
        return
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 0.32 * r.variant.nunique() + 1.0), sharey=True)
    vs = list(dict.fromkeys(r.variant))[::-1]
    for ax, k, lab in zip(axs, ("adg", "bcs"), ("Δ MAE of ADG May–Jun (kg/d)", "Δ MAE of June BCS")):
        s = r[r.target == k].set_index("variant").loc[vs]
        y = np.arange(len(vs))
        ax.hlines(y, s.lo, s.hi, color=NEUTRAL, lw=1)
        ax.plot(s.d, y, "o", color=PROPOSED_C, ms=4, mec="white", mew=0.6)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlabel(lab + "\n(variant − full; > 0 = component helps)")
        ax.grid(axis="x", lw=0.4)
    axs[0].set_yticks(np.arange(len(vs)), vs)
    panel_label(axs[0], "a", x=-0.6)
    panel_label(axs[1], "b", x=-0.08)
    fig.tight_layout()
    save(fig, "Fig6_ablation")


def fig_loadings():
    p = OUT_TAB / "view_loadings.csv"
    if not p.exists():
        return
    L = pd.read_csv(p)
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 2.9), sharey=True)
    L = L.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(L))
    for ax, k, lab in zip(axs, ("size", "condition"), ("Loading on latent size", "Loading on latent condition")):
        cols = [CAT[VIEWS.index(v)] for v in L.view]
        ax.hlines(y, L[f"{k}_lo"], L[f"{k}_hi"], color=cols, lw=1)
        ax.scatter(L[f"{k}_mean"], y, c=cols, s=12, zorder=3, edgecolor="white", linewidth=0.5)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlabel(lab + " (posterior mean, 90 % CrI)")
        ax.grid(axis="x", lw=0.4)
    axs[0].set_yticks(y, [f"{v}: {f}" for v, f in zip(L.view, L.feature)], fontsize=6)
    panel_label(axs[0], "a", x=-0.5)
    panel_label(axs[1], "b", x=-0.08)
    fig.tight_layout()
    save(fig, "Fig7_view_loadings")


def fig_visit_design(ceil):
    """R² attainable for next-month ADG from the mean of m past monthly gains, given reliability rho:
    R²(m) = rho² / (rho + (1 - rho)/m); m -> inf gives rho."""
    m = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.5))
    for rho, c, lab in ((ceil["rho"], PROPOSED_C, f"ρ = {ceil['rho']:.2f} (this herd)"),
                        (ceil["rho_hi"], CAT[2], f"ρ = {ceil['rho_hi']:.2f} (upper 95 % CI)"),
                        (0.5, NEUTRAL, "ρ = 0.50 (reference)")):
        rho = max(rho, 1e-6)
        ax.plot(m, rho ** 2 / (rho + (1 - rho) / m), "o-", ms=3, color=c, label=lab)
        ax.axhline(rho, color=c, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlabel("Past monthly weighings averaged (m)")
    ax.set_ylabel("Attainable R² for next-month ADG")
    ax.set_ylim(0, 0.55)
    ax.legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    save(fig, "Fig8_visit_design")


def fig_simulation():
    p = OUT_TAB / "simulation_results.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE * 0.75, 2.5))
    ax = axs[0]
    for i, (tr, g) in enumerate(s.groupby("rho_true")):
        ax.scatter(np.full(len(g), tr) + np.random.default_rng(i).uniform(-0.01, 0.01, len(g)), g.rho_hat, s=10,
                   color=PROPOSED_C, lw=0)
    lim = [0, max(s.rho_true.max(), s.rho_hat.max()) + 0.05]
    ax.plot(lim, lim, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.set_xlabel("True reliability ρ")
    ax.set_ylabel("Estimated ρ (posterior mean)")
    ax = axs[1]
    g = s.groupby("rho_true")[["cov95_adg", "R2_Delta", "R2_oracle", "R2_OLS_adg12"]].mean()
    ax.axhline(0, color=INK2, lw=0.6)
    ax.plot(g.index, g.R2_oracle, "o", color=NEUTRAL, ms=3.5, label="Oracle (knows May error; unreachable)")
    ax.plot(g.index, g.R2_OLS_adg12, "s", color=CAT[3], ms=3.5, label="OLS on past gain")
    ax.plot(g.index, g.R2_Delta, "o", color=PROPOSED_C, ms=3.5, label="LGS-MV without photos")
    ax.set_xlabel("True reliability ρ")
    ax.set_ylabel("R² of next-month ADG")
    ax.set_ylim(-0.12, 1.1)
    ax.legend(fontsize=6, loc="upper left")
    panel_label(axs[0], "a", x=-0.3)
    panel_label(axs[1], "b", x=-0.3)
    fig.tight_layout()
    save(fig, "Fig9_simulation")


def fig_risk_ranking():
    p = OUT_TAB / "reweigh_list.csv"
    if not p.exists():
        return
    r = pd.read_csv(p, dtype={"animal_id": str})
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.3))
    c = np.where(r.observed_underperformer == 1, CAT[7], NEUTRAL)
    ax.bar(r["rank"], r.p_risk, color=c, width=0.8)
    k = int(round(0.2 * len(r)))
    ax.axvline(k + 0.5, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.text(k + 1, ax.get_ylim()[1] * 0.95, "top 20 % → re-weigh list", fontsize=6.5, va="top")
    ax.set_xlabel("Animals ranked by forecast risk")
    ax.set_ylabel("P(ADG May–Jun < 0.25 kg/d)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CAT[7], label="Observed underperformer"),
                       plt.Rectangle((0, 0), 1, 1, color=NEUTRAL, label="Observed ≥ 0.25 kg/d")], loc="upper right")
    ax.set_xlim(0, len(r) + 1)
    fig.tight_layout()
    save(fig, "Fig10_risk_ranking")


def main():
    from s06_evaluate import ceiling
    w = load_wide()
    ceil = ceiling(w, n_boot=2000)
    c2 = dict(ceil, R2max=ceil["R2max_2month"])
    for f in (lambda: fig_data_overview(w), lambda: fig_image_pipeline(w), lambda: fig_main_performance(ceil),
              lambda: fig_main_performance(ceil, "April", "FigS1_performance_April_origin"),
              lambda: fig_main_performance(c2, "Apr2m", "FigS2_performance_2month_horizon"),
              lambda: fig_horizons(ceil),
              fig_pred_vs_obs, fig_calibration, fig_ablation, fig_loadings, lambda: fig_visit_design(ceil),
              fig_simulation, fig_risk_ranking):
        try:
            f()
        except Exception as e:     # keep going; report which figure failed
            import traceback
            traceback.print_exc()
            print("FIGURE FAILED:", e)


if __name__ == "__main__":
    main()
