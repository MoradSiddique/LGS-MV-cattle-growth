"""Step 16a: re-fit one v3 CV fold (same split and seed as s03) and log per-chain means of the condition and photo blocks.
Usage: python s16a_diagnose_fit.py April 0 3 [base|psiln|psifloor|noimg|nobcs]"""
import sys, zlib, json, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from dataclasses import replace
import numpy as np, jax, numpyro
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS
import lgs_model as M
from lgs_data import ORIGIN_APR, ORIGIN_APR2, ORIGIN_MAY, load_image_features, load_wide, repeated_folds
from config import SEED

origin = {"April": ORIGIN_APR, "Apr2m": ORIGIN_APR2, "May": ORIGIN_MAY}[sys.argv[1]]
rep, fold = int(sys.argv[2]), int(sys.argv[3])
variant = sys.argv[4] if len(sys.argv) > 4 else "base"
w = load_wide(); img = load_image_features(w)
splits = {(r, f): (tr, te) for r, f, tr, te in repeated_folds(len(w), rep + 1)}
tr, te = splits[(rep, fold)]
cfg = M.BASE
if variant == "noimg": cfg = replace(cfg, views=())
if variant == "psiln": cfg = replace(cfg, psi_prior="lognormal")
if variant == "psifloor": cfg = replace(cfg, psi_floor=0.2)
if variant == "nocond": cfg = replace(cfg, photo_cond=False)
if variant == "nocond_psiln": cfg = replace(cfg, photo_cond=False, psi_prior="lognormal")
if variant == "nobcs": cfg = replace(cfg, bcs=False)
rng = np.random.default_rng(SEED + 7919 * (zlib.crc32(f"LGS-MV|{rep}".encode()) % 1000) + fold)
seed = int(rng.integers(0, 2 ** 31 - 1))
d = M.build_fold(w, tr, te, origin, img if cfg.views else None, cfg)
t0 = time.time()
k = NUTS(M.model, target_accept_prob=cfg.target_accept, max_tree_depth=10,
         init_strategy=numpyro.infer.init_to_value(values=M.init_values(d, cfg)))
mc = MCMC(k, num_warmup=cfg.warmup, num_samples=cfg.samples, num_chains=4, chain_method="parallel", progress_bar=False)
mc.run(jax.random.PRNGKey(seed), d=d, cfg=cfg)
g = mc.get_samples(group_by_chain=True)
div = np.asarray(mc.get_extra_fields(group_by_chain=True)["diverging"]).sum(1)
out = {"origin": sys.argv[1], "rep": rep, "fold": fold, "variant": variant, "seed": seed, "minutes": (time.time()-t0)/60,
       "div_per_chain": div.tolist()}
pop = [x for x in ("sigma_w", "tau_g", "delta", "m0", "tau_r", "tau_c", "cut", "phi", "nu") if x in g]
sm = summary({x: g[x] for x in pop}, prob=0.9)
out["rhat"] = {x: float(np.nanmax(v["r_hat"])) for x, v in sm.items()}
out["max_rhat"] = max(out["rhat"].values())
mt = summary({"mu_test": g["mu"][:, :, te, -1]}, prob=0.9)["mu_test"]
out["forecast_rhat"] = float(np.nanmax(mt["r_hat"]))
cm = {}
for x in ("tau_c", "phi", "tau_g", "sigma_w", "cut", "eta", "kappa"):
    if x in g:
        cm[x] = np.round(np.asarray(g[x]).mean(1), 3).tolist()
for v in cfg.views:
    cm[f"Lambda_{v}"] = np.round(np.asarray(g[f"Lambda_{v}"]).mean(1), 3).tolist()
    cm[f"psi_{v}"] = np.round(np.asarray(g[f"psi_{v}"]).mean(1) + cfg.psi_floor, 3).tolist()
if "z_c" in g:
    zc = np.asarray(g["z_c"]); cm["sd_c_i"] = np.round((zc * np.asarray(g["tau_c"])[..., None]).std(-1).mean(1), 3).tolist()
    C = np.asarray(g["C"]); cm["C_range"] = np.round(C.max((-1, -2)).mean(1) - C.min((-1, -2)).mean(1), 2).tolist()
out["chain_means"] = cm
# training-animal BCS pattern
b = d.b[tr][:, :d.T]
out["train_bcs_change_share"] = float(np.mean(b[:, 1:] != b[:, :-1])) if d.T > 1 else None
print(json.dumps(out))
from config import OUT_LOG
with open(OUT_LOG / "s16_diagnosis.jsonl", "a") as fh: fh.write(json.dumps(out) + "\n")
