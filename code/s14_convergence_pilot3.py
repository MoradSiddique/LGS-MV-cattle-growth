"""Step 12: convergence pilot. Compares sampler settings / identifiability on diagnostics ONLY (no forecast accuracy
is computed), so the choice of fix cannot be tuned to held-out results.Pass rule fixed before running: R-hat <= 1.05, ESS >= 100, divergences <= 0.5 %, forecast R-hat <= 1.01 in all fits;
if both floors pass, the weaker (0.5 kg) is used.
"""
import json
import time
from dataclasses import replace

import jax
import numpy as np
import numpyro
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS

import lgs_model as M
from config import OUT_LOG
from lgs_data import ORIGIN_APR, ORIGIN_MAY, load_image_features, load_wide, repeated_folds

w = load_wide()
img = load_image_features(w)
OUT = OUT_LOG / "convergence_pilot3.jsonl"
done = set()
if OUT.exists():
    done = {tuple(json.loads(l)["key"]) for l in OUT.read_text().splitlines()}
splits = {(r, f): (tr, te) for r, f, tr, te in repeated_folds(len(w), 1)}
for fold in (0, 1):  # pilot 3: April origin only, growth state removed
    tr, te = splits[(0, fold)]
    for oname, o in (("April", ORIGIN_APR),):
        for mname, base in (("B5", replace(M.BASE, views=())), ("LGS-MV", M.BASE)):
            for vname, cfg in (("v3 floor 0.5, no growth state", replace(base, sigma_floor=0.5, phi_ref=0.1, growth_state=False)),):
                key = (mname, oname, fold, vname)
                if key in done:
                    continue
                t0 = time.time()
                d = M.build_fold(w, tr, te, o, img if base.views else None, cfg)
                iv = M.init_values(d, cfg)
                if not cfg.visit_sigma:
                    iv.pop("sigma_w")
                    iv["sigma_w1"] = jax.numpy.asarray(1.5)
                k = NUTS(M.model, target_accept_prob=0.98, max_tree_depth=10,
                         init_strategy=numpyro.infer.init_to_value(values=iv))
                mc = MCMC(k, num_warmup=1500, num_samples=1500, num_chains=4, chain_method="parallel", progress_bar=False)
                mc.run(jax.random.PRNGKey(77 + fold), d=d, cfg=cfg)
                g = mc.get_samples(group_by_chain=True)
                pop = [x for x in ("sigma_w", "sigma_w1", "tau_g", "delta", "m0", "tau_r", "tau_c", "cut", "phi", "nu") if x in g]
                sm = summary({x: g[x] for x in pop if not (x == "sigma_w" and not cfg.visit_sigma)}, prob=0.9)
                rh = {x: float(np.nanmax(v["r_hat"])) for x, v in sm.items()}
                es = {x: float(np.nanmin(v["n_eff"])) for x, v in sm.items()}
                mt = summary({"mu_test": g["mu"][:, :, te, -1]}, prob=0.9)["mu_test"]
                rec = {"key": key, "divergences": int(mc.get_extra_fields()["diverging"].sum()), "max_rhat": max(rh.values()),
                       "worst": max(rh, key=rh.get), "min_ess": min(es.values()), "rhat": rh, "ess": es,
                       "forecast_rhat": float(np.nanmax(mt["r_hat"])), "forecast_min_ess": float(np.nanmin(mt["n_eff"])),
                       "minutes": (time.time() - t0) / 60}
                with open(OUT, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(key, {a: rec[a] for a in ("divergences", "max_rhat", "worst", "min_ess", "forecast_rhat", "minutes")}, flush=True)

