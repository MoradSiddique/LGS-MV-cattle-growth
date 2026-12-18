"""Step 4: full-data posterior of LGS-MV and B5 (all 98 animals, all three visits observed).

Used only for model criticism and interpretation, never for the CV accuracy numbers:
  - convergence diagnostics (R-hat, bulk ESS, divergences)               -> T7_convergence
  - posterior summaries of the population parameters                      -> T8_posterior
  - LOO-PSIS on the shared weight + BCS likelihood (per animal)           -> T9_loo
  - model-based reliability rho_model of the ADG23 signal                 -> T9_loo (columns)
  - posterior predictive checks of gains and June BCS                     -> Fig11_ppc
  - photo view loadings Lambda_v (size, condition), 90 % CrI              -> view_loadings.csv, Fig7
"""
from __future__ import annotations

from dataclasses import replace

import arviz as az
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from numpyro.diagnostics import summary
from scipy import special, stats

import lgs_model as M
from config import OUT_FEAT, OUT_TAB, VIEWS
from lgs_data import ORIGIN_MAY, load_image_features, load_wide
from lgs_plot import CAT, DOUBLE, INK2, NEUTRAL, PROPOSED_C, panel_label, save, setup
from s06_evaluate import save as save_table

GLOBALS = ["m0", "B", "tau_r", "delta", "gamma", "tau_g", "sigma_w", "nu", "eta", "tau_c", "kappa", "phi", "cut",
           "lam0", "lam1", "sigma_L", "tau_f"]


def _idata(ll3):
    return az.from_dict(posterior={"_d": np.zeros(ll3.shape[:2])}, log_likelihood={"y": ll3})


def pointwise_loglik(post, d: M.FoldData, cfg: M.Cfg) -> np.ndarray:
    """log p(y_i, bcs_i | theta) per animal and draw (weights + BCS only, so models with and without photos
    are compared on the same data). Returns [S, n]."""
    mu = np.asarray(post["mu"])
    sw = np.asarray(post["sigma_w"])[:, None, :]
    if cfg.student:
        nu = np.asarray(post["nu"])[:, None, None] + 2.0
        ll = stats.t.logpdf(d.y[None], df=nu, loc=mu, scale=sw)
    else:
        ll = stats.norm.logpdf(d.y[None], loc=mu, scale=sw)
    ll = (ll * d.my[None]).sum(-1)
    C = np.asarray(post["C"])
    cut = np.asarray(post["cut"])[:, None, None, :]
    cdf = special.expit(cut - C[..., None])                                   # S n T K-1
    cdf = np.concatenate([np.zeros(cdf.shape[:-1] + (1,)), cdf, np.ones(cdf.shape[:-1] + (1,))], -1)
    p = np.take_along_axis(cdf, d.b[None, :, :, None] + 1, -1)[..., 0] - \
        np.take_along_axis(cdf, d.b[None, :, :, None], -1)[..., 0]
    ll += (np.log(np.clip(p, 1e-300, None)) * d.mb[None]).sum(-1)
    return ll


def rho_model(post, d: M.FoldData, cfg: M.Cfg) -> np.ndarray:
    """Share of between-animal variance in observed ADG23 carried by the latent signal (mu3 - mu2)/31,
    per posterior draw."""
    mu = np.asarray(post["mu"])
    days = (d.age[:, 2] - d.age[:, 1]) * 365.25
    sig = np.var((mu[:, :, 2] - mu[:, :, 1]) / days, axis=1)
    sw = np.asarray(post["sigma_w"])
    vfac = (np.asarray(post["nu"]) + 2) / np.asarray(post["nu"]) if cfg.student else 1.0
    noise = vfac * (sw[:, 1] ** 2 + sw[:, 2] ** 2) / days.mean() ** 2
    return sig / (sig + noise)


def fit_full(cfg, w, img):
    tr = np.arange(len(w))
    te = np.array([], int)
    d = M.build_fold(w, tr, te, ORIGIN_MAY, img, cfg)
    cfg = replace(cfg, warmup=2000, samples=2000)
    post, info = M.fit(d, cfg, seed=2026)
    return d, cfg, post, info


def main():
    import sys
    if (OUT_TAB / "T9_loo.csv").exists() and "--force" not in sys.argv:
        print("full fit already done (use --force to redo)")
        return
    setup()
    w = load_wide()
    img = load_image_features(w)
    variants = {"B5 Bayes, no images": replace(M.BASE, views=())}
    if img is not None:
        variants["LGS-MV"] = M.BASE
    conv_rows, post_rows, loo_rows, ll_store, ppc = [], [], [], {}, {}
    for name, cfg in variants.items():
        print("full fit:", name, flush=True)
        d, cfg, post, info = fit_full(cfg, w, img)
        grouped = info["mcmc"].get_samples(group_by_chain=True)
        sm = summary({k: v for k, v in grouped.items() if k in GLOBALS or k.startswith(("Lambda_", "psi_", "a_"))},
                     prob=0.9)
        for k, s in sm.items():
            flat = {f: np.ravel(s[f]) for f in ("mean", "std", "5.0%", "95.0%", "r_hat", "n_eff")}
            for j in range(len(flat["mean"])):
                post_rows.append({"model": name, "parameter": k + (f"[{j}]" if len(flat["mean"]) > 1 else ""),
                                  **{f: float(flat[f][j]) for f in flat}})
        rh = np.concatenate([np.ravel(s["r_hat"]) for s in sm.values()])
        ess = np.concatenate([np.ravel(s["n_eff"]) for s in sm.values()])
        conv_rows.append({"Model": name, "Chains x draws": f"{cfg.chains} x {cfg.samples}",
                          "Divergences": info["divergences"], "Max R-hat": round(float(np.nanmax(rh)), 3),
                          "Min bulk ESS": round(float(np.nanmin(ess)), 0),
                          "Share R-hat < 1.01": round(float(np.mean(rh < 1.01)), 3)})
        ll = pointwise_loglik(post, d, cfg)
        ll_store[name] = ll
        idata = _idata(ll.reshape(cfg.chains, cfg.samples, -1))
        lo = az.loo(idata, pointwise=True)
        rho = rho_model(post, d, cfg)
        loo_rows.append({"Model": name, "elpd_loo": round(float(lo.elpd_loo), 2), "SE": round(float(lo.se), 2),
                         "p_loo": round(float(lo.p_loo), 2), "Pareto k > 0.7": int(np.sum(lo.pareto_k.values > 0.7)),
                         "rho_model mean": round(float(rho.mean()), 3),
                         "rho_model 90% CrI": f"[{np.quantile(rho, 0.05):.3f}, {np.quantile(rho, 0.95):.3f}]"})
        ppc[name] = (post, d, cfg)
        if name == "LGS-MV":
            loadings(post, img)
    save_table(pd.DataFrame(conv_rows), "T7_convergence", "NUTS convergence diagnostics of the full-data fits "
               "(global parameters and photo loadings).")
    pd.DataFrame(post_rows).round(4).to_csv(OUT_TAB / "T8_posterior_full.csv", index=False)
    keep = pd.DataFrame(post_rows)
    keep = keep[keep.parameter.str.match(r"^(tau_g|sigma_w|nu|delta|m0|tau_r|phi|tau_c)")]
    keep = keep.assign(**{"Posterior mean [90% CrI]": [f"{r['mean']:.3f} [{r['5.0%']:.3f}, {r['95.0%']:.3f}]"
                                                       for _, r in keep.iterrows()]})
    save_table(keep[["model", "parameter", "Posterior mean [90% CrI]"]].rename(columns={"model": "Model",
                                                                                       "parameter": "Parameter"}),
               "T8_posterior", "Posterior summaries of key population parameters (full-data fits).")
    loo = pd.DataFrame(loo_rows)
    if len(ll_store) == 2:
        a, b = ll_store["LGS-MV"], ll_store["B5 Bayes, no images"]
        ia = az.loo(_idata(a[None]), pointwise=True).loo_i.values
        ib = az.loo(_idata(b[None]), pointwise=True).loo_i.values
        diff = ia - ib
        loo["elpd_diff (LGS-MV - B5)"] = [round(float(diff.sum()), 2) if m == "LGS-MV" else 0.0 for m in loo.Model]
        loo["SE diff"] = [round(float(diff.std(ddof=1) * np.sqrt(len(diff))), 2) if m == "LGS-MV" else 0.0
                          for m in loo.Model]
    save_table(loo, "T9_loo", "PSIS-LOO (leave-one-animal-out) on the shared weight + BCS likelihood and the "
               "model-based reliability of the ADG May-Jun signal (rho_model). NOTE: most Pareto k exceed 0.7 "
               "because each animal carries its own latent parameters, so PSIS-LOO is unreliable here; the "
               "exact animal-level K-fold CV (Tables 2-3) is the primary model comparison.")
    worst = pd.DataFrame(post_rows).sort_values("r_hat", ascending=False).head(25)
    print(worst[["model", "parameter", "mean", "r_hat", "n_eff"]].to_string())
    fig_ppc(ppc, w)


def loadings(post, img):
    rows = []
    for v in VIEWS:
        if f"Lambda_{v}" not in post:
            continue
        L = np.asarray(post[f"Lambda_{v}"])            # S x 2 (size-score, condition-score loadings)
        ps = np.asarray(post[f"psi_{v}"])              # S x 2 residual SDs
        snr = L / ps                                    # loading-to-noise ratio: informativeness of the view
        rows.append({"view": v, "feature": "photo scores",
                     "size_mean": L[:, 0].mean(), "size_lo": np.quantile(L[:, 0], 0.05),
                     "size_hi": np.quantile(L[:, 0], 0.95), "condition_mean": L[:, 1].mean(),
                     "condition_lo": np.quantile(L[:, 1], 0.05), "condition_hi": np.quantile(L[:, 1], 0.95),
                     "size_snr": snr[:, 0].mean(), "condition_snr": snr[:, 1].mean()})
    pd.DataFrame(rows).round(4).to_csv(OUT_TAB / "view_loadings.csv", index=False)


def fig_ppc(ppc, w):
    rng = np.random.default_rng(5)
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.4))
    obs23 = w.adg23.values
    obs_r = np.corrcoef(w.adg12, w.adg23)[0, 1]
    for i, (name, (post, d, cfg)) in enumerate(ppc.items()):
        c = PROPOSED_C if name == "LGS-MV" else CAT[2]
        mu = np.asarray(post["mu"])
        sw = np.asarray(post["sigma_w"])
        S = mu.shape[0]
        sel = rng.choice(S, min(400, S), replace=False)
        eps = rng.standard_t((np.asarray(post["nu"])[sel] + 2)[:, None, None], size=(len(sel),) + mu.shape[1:]) \
            if cfg.student else rng.standard_normal((len(sel),) + mu.shape[1:])
        yrep = mu[sel] + sw[sel][:, None, :] * eps
        a12 = (yrep[:, :, 1] - yrep[:, :, 0]) / w.days12.values
        a23 = (yrep[:, :, 2] - yrep[:, :, 1]) / w.days23.values
        sds = a23.std(1)
        rs = np.array([np.corrcoef(a12[s], a23[s])[0, 1] for s in range(len(sel))])
        axs[0].hist(sds, bins=30, color=c, alpha=0.5, label=name)
        axs[1].hist(rs, bins=30, color=c, alpha=0.5)
        if i == 0:
            for s in range(60):
                axs[2].plot(np.sort(a23[s]), np.linspace(0, 1, len(obs23)), color=c, alpha=0.08, lw=0.6)
    axs[0].axvline(obs23.std(), color=INK2, lw=1.2)
    axs[0].set_xlabel("SD of ADG May–Jun (kg/d)")
    axs[0].set_ylabel("Replicated datasets")
    axs[0].legend(fontsize=6)
    axs[1].axvline(obs_r, color=INK2, lw=1.2)
    axs[1].set_xlabel("r(ADG Apr–May, ADG May–Jun)")
    axs[2].plot(np.sort(obs23), np.linspace(0, 1, len(obs23)), color=INK2, lw=1.2)
    axs[2].set_xlabel("ADG May–Jun (kg/d)")
    axs[2].set_ylabel("Empirical CDF")
    for ax, l in zip(axs, "abc"):
        panel_label(ax, l, x=-0.25)
    fig.tight_layout()
    save(fig, "Fig11_posterior_predictive")


if __name__ == "__main__":
    main()
