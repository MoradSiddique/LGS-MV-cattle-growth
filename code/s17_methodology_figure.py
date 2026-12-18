"""Step 17: study-methodology figure (Fig. 1 of the v5 manuscript), drawn to match what the code does.

Segmentation is a frozen torchvision Mask R-CNN with automated QC flags (s02_image_features.py), applied to the 784
April and May photos; flagged photos are kept and no mask was corrected by hand. The model boxes follow lgs_model.BASE
(v3), the validation/baseline boxes follow s03, s06, s15 and s16.
Writes outputs/figures/Fig0_study_methodology.{svg,png,pdf}.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config import OUT_FIG

W, H = 1440, 907.2
INK, MUTED = "#1f2933", "#52606d"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "svg.fonttype": "path"})

fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def box(x, y, w, h, fc, ec, lw=1.0, r=6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def text(x, y, s, size=9.5, color=MUTED, weight="normal", style="normal", ha="left"):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, style=style, ha=ha, va="center")


def panel(x, y, w, h, title, col, fill):
    box(x, y, w, h, fill, col, lw=1.6, r=8)
    box(x, y, w, 33, col, col, lw=1.6, r=8)
    ax.add_patch(plt.Rectangle((x, y + 18), w, 15, fc=col, ec="none"))
    text(x + 11, y + 17, title, size=12.5, color="white", weight="bold")


def card(x, y, w, h, title, lines, ec, fc="white", lh=20, size=9.5, tsize=10.5):
    box(x, y, w, h, fc, ec, lw=1.2)
    text(x + 9, y + 18, title, size=tsize, color=INK, weight="bold")
    for i, ln in enumerate(lines):
        text(x + 10, y + 43 + i * lh, ln, size=size, color=INK if ln.startswith("$") else MUTED)


def arrow(x0, y0, x1, y1, col="#7b8794", lw=2.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=col, lw=lw))


def bullets(x, y, items, col, lh=24.5, size=10):
    for i, it in enumerate(items):
        text(x, y + i * lh, "•", size=11, color=col)
        text(x + 16, y + i * lh, it, size=size, color=INK)


# ---- title and facts ----
text(21.6, 25, "LGS-MV: a measurement-aware latent growth-state model with multi-view RGB evidence",
     size=17, color=INK, weight="bold")
text(21.6, 57, "Goal: forecast May–June gain (ADG$_{23}$), June weight and BCS from records up to 9 May, with "
               "calibrated uncertainty, scored against an explicit noise ceiling", size=11.5)
facts = [("98 cattle", "50 female, 48 male; Savar, Bangladesh"), ("3 visits", "9 Apr, 9 May, 9 Jun 2026 (30 + 31 d)"),
         ("4 RGB views per visit", "Front, Back, Side, Upper"),
         ("1,176 images", "784 (Apr, May) used by models; June never read"),
         ("+ birth record", "birth weight and DOB = 4th time point")]
for i, (a, b) in enumerate(facts):
    x = 24.48 + i * 279.36
    box(x, 73.44, 270.72, 43.2, "#f3f5f7", "#cbd2d9")
    text(x + 10, 87, a, size=11, color=INK, weight="bold")
    text(x + 10, 105, b, size=9)

# ---- panel 1: data ----
C1, C2, C3, C4 = "#2f6f9f", "#3d8b6e", "#b4572e", "#7b4fa0"
top, ph = 133.2, 511.2
panel(21.6, top, 277.2, ph, "1  Data and leakage control", C1, "#f3f6f9")
card(32.4, 176.4, 255.6, 105, "Static (per animal)", ["Sex, date of birth, birth weight", "Sire breed, dam breed",
                                                      "Breed type (11 labels)"], C1)
card(32.4, 290, 255.6, 125, "Inputs: visits M1, M2", ["Live weight (scale)", "Body length, leg length (tape)",
                                                       "BCS (ordinal, quarter points)", "4 photos per visit"], C1)
card(32.4, 424, 255.6, 85, "Held out: visit M3", ["Weight, ADG$_{23}$, BCS$_3$ = targets only",
                                                  "M3 photos and lengths never used"], C1)
card(32.4, 518, 255.6, 118, "Excluded or re-coded", ["Ration and feed amount: constant",
                                                     "Weather label: visit effect only",
                                                     "Interpretation label: outcome-derived"], "#9b3d5a")

# ---- panel 2: pre-processing ----
panel(320.4, top, 277.2, ph, "2  Pre-processing and features", C2, "#f3f8f6")
card(331.2, 176.4, 255.6, 98, "Breed composition", ["Parse sire and dam strings", "Offspring = mean of parents",
                                                    "Friesian, Local, Sahiwal, Brahman"], C2, lh=19)
card(331.2, 282, 255.6, 150, "Segmentation and automated QC",
     ["Frozen Mask R-CNN (R50-FPN v2, COCO)", "Target: cow mask, score × area × centre",
      "Flags: score < 0.7, ≥ 2 borders, 2nd animal,", "tiny mask; 527 of 784 photos unflagged",
      "Flagged photos kept; no manual correction"], C2, lh=19, size=9)
card(331.2, 440, 255.6, 88, "Silhouette traits", ["Area, fill, aspect, view-specific ratios",
                                                  "Side: pixel scale from tape body length", "→ torso depth (cm), area (cm²)"],
     C2, lh=17, size=9)
card(331.2, 536, 255.6, 100, "Masked DINOv2 embedding + photo scores",
     ["Frozen ViT-S/14, mask-weighted patch mean", "PCA (8 per view), fitted on training animals",
      "Stage 1: per-view ridge → size score,", "condition score (cross-fitted in fold)"], C2, lh=16, size=8.8,
     tsize=10)

# ---- panel 3: model ----
panel(619.2, top, 471.6, ph, "3  LGS-MV joint Bayesian model (v3)", C3, "#faf5f2")
card(630, 176.4, 450, 82, "Hierarchical birth-anchored Brody prior (98 animals)",
     [r"$B_i(a)=BW_i+(r_i/k)(1-e^{-ka}),\ \ \log r_i\sim\mathcal{N}(m_r+x_i^\top\beta,\ \tau_r^2)$",
      "k pooled; x = sex, breed fractions, birth weight"], C3, lh=19)
arrow(855, 258.4, 855, 272, C3, 1.4)
card(630, 272, 450, 108, "Latent growth state and condition",
     [r"$g_i=x_i^\top\gamma+\tau_g z_i\ $ (persistent gain deviation, kg/d)",
      r"$\mu_{it}=B_i(a_{i1})+\Delta\bar B_i(a_{it})+\delta_t+g_i\,d_{it}$",
      r"$C_{it}=c_i+\kappa_t+\phi\,g_i/0.1$  (condition)"], C3, fc="#f3e4dc", lh=20)
for k, xx in enumerate((690, 800, 910, 1020)):
    arrow(xx, 380, xx, 418, C3, 1.4)
mw, mx = 106, [630 + i * 114.7 for i in range(4)]
card(mx[0], 418, mw, 120, "Weight", [r"$y_{it}\sim t_\nu(\mu_{it},\sigma_t)$", r"$\sigma_t\geq 0.5$ kg, per visit"],
     C3, lh=20, size=8.6)
card(mx[1], 418, mw, 120, "Lengths", [r"$L\sim\mathcal{N}(\lambda_0+\lambda_1 s_{it}$", r"$+f_{ik},\ \sigma_L)$",
                                      "body, leg; ≤ origin"], C3, lh=20, size=8.6)
card(mx[2], 418, mw, 120, "BCS", ["ordered logit", r"on $C_{it}$", "7 categories"], C3, lh=20, size=8.6)
card(mx[3], 418, mw, 120, "4 photo views", [r"size: $\Lambda_{v1}s_{it}$", r"cond.: $\Lambda_{v2}(c_i+\kappa_t)$",
                                            "stage-2 scores,", "≤ origin"], C3, lh=20, size=8.6)
text(855, 560, "Measurement models: every channel is a noisy reading of the same latent state", size=9.5,
     color=C3, style="italic", ha="center")
text(855, 584, "NUTS in NumPyro: 4 chains × 1,500 draws after 1,500 warm-up, target acceptance 0.98", size=9,
     ha="center")
text(855, 604, "Retry rule (new seed, longer warm-up) if R-hat > 1.2 or > 2.5% divergent", size=9, ha="center")
text(855, 624, "Test animals: target visit masked from every likelihood term", size=9, ha="center")

# ---- panel 4: outputs ----
panel(1112.4, top, 306, ph, "4  Outputs and decisions", C4, "#f7f4f9")
card(1123.2, 176.4, 284.4, 82, "Posterior predictive forecasts",
     [r"$\hat W_3,\ \widehat{ADG}_{23},\ \widehat{BCS}_3$", "with 80% and 95% intervals"], C4)
card(1123.2, 268, 284.4, 82, "Under-performance risk", [r"$P(ADG_{23}<0.25$ kg/d$)$", "ranking of animals"], C4)
card(1123.2, 360, 284.4, 148, "Forecastability ceiling and noise floor",
     [r"$\rho=\sigma^2_{g}/\mathrm{Var}(ADG)$, test–retest and shared-", "weighing corrected; model-based $\\rho_{model}$",
      r"$R^2_{max}$; MAE floor of an oracle knowing $g_i$",
      r"Nested baselines: $\rho$=0 mean gain, $\rho$=1 trend"], C4, lh=22, size=9.2)
card(1123.2, 518, 284.4, 118, "Decision support", ["Re-weigh list", "Visit-design guidance",
                                                   "(weighings needed for a reliable gain)"], C4)

for xa, xb in ((298.8, 320.4), (597.6, 619.2), (1090.8, 1112.4)):
    arrow(xa + 1, 388.8, xb - 1, 388.8)

# ---- bottom row ----
by, bh = 678, 215
cols = [("5  Validation protocol", "#8a6d1f", "#f7f5ef"), ("6  Baselines and ablations", "#4a5868", "#f3f4f6"),
        ("7  Evaluation metrics", "#2e7d82", "#f1f7f7"), ("8  Statistics and reporting", "#9b3d5a", "#f8f2f4")]
items = [
    ["Animal-level 5-fold CV, repeated: 10× baselines,", "5× E1–E6 and B4, 3× Bayesian models",
     "PCA, photo scores, scaling inside training folds", "Origins: May → ADG$_{23}$; birth+M1 → ADG$_{12}$, ADG$_{13}$",
     "Leave-one-breed-group-out; strata", "Simulation with known truth; convergence re-fits"],
    ["B0 carry-forward  B1 mean gain  B2 persistence", "B2s shrunk trend  B3 Ridge/RF/GBM/SVR",
     "E1–E6 nested-CV learners and ensemble", "B4 Brody NLME  B5 Bayes, no images",
     "B6 image fusion  B7 image weight → trend", "B8 animal BLUP  B9 group mean (EB); ablations"],
    ["Weight and increment: MAE, RMSE, R$^2$, R$^2_\\Delta$", "Skill vs mean-gain baseline",
     "Ceiling-relative skill R$^2_\\Delta$/R$^2_{max}$; noise floor", "Probabilistic: CRPS, log score, coverage",
     "Risk: AUROC, AUPRC, bal. acc., Brier", "Ranking: Spearman, precision@top 20%"],
    ["Paired Diebold–Mariano tests (HLN), Holm", "TOST ±0.01 kg/d, margin fixed before analysis",
     "Animal-level bootstrap 95% CIs", "Power: minimum detectable difference, n = 98",
     "Posterior predictive checks; NUTS diagnostics", "No causal or feed-efficiency claims"],
]
bw, gap = 338.8, 13.8
for i, ((t, c, f), it) in enumerate(zip(cols, items)):
    x = 21.6 + i * (bw + gap)
    panel(x, by, bw, bh, t, c, f)
    bullets(x + 14, by + 52, it, c, lh=27, size=9.6)
    if i < 3:
        arrow(x + bw + 1, by + 110, x + bw + gap - 1, by + 110)
ax.plot([855, 855], [644.4, 664], color="#7b8794", lw=2)
ax.plot([194, 855], [664, 664], color="#7b8794", lw=2)
arrow(194, 663, 194, by - 1)
text(862, 657, "evaluate", size=9.5)

for ext in ("svg", "png", "pdf"):
    fig.savefig(OUT_FIG / f"Fig0_study_methodology.{ext}", dpi=300 if ext == "png" else None, facecolor="white")
print("saved", OUT_FIG / "Fig0_study_methodology.*")
