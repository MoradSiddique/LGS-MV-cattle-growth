"""Step 16: sensitivity re-run of LGS-MV at the April origin and two-month horizon (and one May repeat as a check)
with a boundary-avoiding prior on the photo-score unique SDs (Cfg.psi_prior = "lognormal").

Diagnosis (outputs/logs/s16_diagnosis.jsonl): in the non-converged v3 fits one chain drives the unique SD psi of the
Side/Upper condition score towards 0, so that score pins each animal's condition level exactly (a Heywood case).
With photos from a single visit (April origin) there is no within-animal replication to stop this; the photo-free
B5 fits at the same origins converge. The fix was chosen on diagnostics only (pass rule as for v3: R-hat <= 1.05,
ESS >= 100, divergences <= 0.5 %, forecast R-hat <= 1.01). v3 results are not modified: this run writes
outputs/cv_revision/<origin>__kfold__LGS_MV_<variant>.csv and its own diagnostics log. Same splits AND same random seeds as the v3 LGS-MV run.

Second variant ("sizeonly"): at the two-month horizon the psi prior did not remove a second failure mode, in which
chains switch between "photos read a low-variance condition level and BCS change is carried by phi*g" and "photos do
not read condition" (per-chain means in s16_diagnosis.jsonl). Dropping the photo condition score removes that mode.

Usage: python s16_psi_prior_cv.py --variant psiLN --origins April --repeats 3
       python s16_psi_prior_cv.py --variant sizeonly --origins Apr2m --repeats 3
"""
from __future__ import annotations

import argparse
import time
import zlib
from dataclasses import replace

import numpy as np
import pandas as pd

import lgs_model as M
from config import OUT, OUT_LOG, SEED
from lgs_data import ORIGIN_APR, ORIGIN_APR2, ORIGIN_MAY, load_image_features, load_wide, repeated_folds, truths
from lgs_metrics import summarize

VARIANTS = {"psiLN": replace(M.BASE, psi_prior="lognormal"),      # boundary-avoiding prior on photo-score unique SDs
            "sizeonly": replace(M.BASE, photo_cond=False)}       # photos read latent size only (no condition score)
CV_REV = OUT / "cv_revision"      # kept out of outputs/cv so that s06 never mixes these variants into the v3 tables
CV_REV.mkdir(exist_ok=True)
ORG = {"May": ORIGIN_MAY, "April": ORIGIN_APR, "Apr2m": ORIGIN_APR2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="psiLN", choices=list(VARIANTS))
    ap.add_argument("--origins", nargs="*", default=["April", "Apr2m", "May"])
    ap.add_argument("--repeats", type=int, nargs="*", default=None, help="repeats per origin (default 3,3,1)")
    a = ap.parse_args()
    reps = dict(zip(a.origins, a.repeats)) if a.repeats else {"April": 3, "Apr2m": 3, "May": 1}
    w = load_wide()
    img = load_image_features(w)
    fn = M.make_method(VARIANTS[a.variant])
    for oname in a.origins:
        o = ORG[oname]
        path = CV_REV / f"{oname}__kfold__LGS_MV_{a.variant}.csv"
        part = path.with_suffix(".partial.csv")
        done = set()
        if part.exists():
            prev = pd.read_csv(part, dtype={"animal_id": str})
            done = set(zip(prev["repeat"], prev["fold"]))
        t = truths(w, o)
        for rep, fold, tr, te in repeated_folds(len(w), reps[oname]):
            if (rep, fold) in done:
                continue
            t0 = time.time()
            # identical seed stream to the v3 "LGS-MV" run (s03_cv.run_method)
            rng = np.random.default_rng(SEED + 7919 * (zlib.crc32(f"LGS-MV|{rep}".encode()) % 1000) + fold)
            w_s, b_s = fn(w, tr, te, o, img, rng)
            d = summarize(w_s, b_s, t.iloc[te].reset_index(drop=True))
            d.insert(0, "fold", fold)
            d.insert(0, "repeat", rep)
            d.to_csv(part, mode="a", header=not part.exists(), index=False)
            rec = {"method": f"LGS-MV {a.variant}", "origin": o.name, "scheme": "kfold", "repeat": rep, "fold": fold,
                   **M.FIT_LOG[-1], "minutes": (time.time() - t0) / 60}
            dp = OUT_LOG / "nuts_diagnostics_s16.csv"
            pd.DataFrame([rec]).to_csv(dp, mode="a", header=not dp.exists(), index=False)
            print(oname, rep, fold, {k: rec[k] for k in ("max_rhat", "min_ess", "divergences", "attempts")},
                  f"MAE_ADG={np.mean(np.abs(d.pred_adg - d.y_adg)):.4f}", flush=True)
        out = pd.read_csv(part, dtype={"animal_id": str})
        out.insert(0, "method", f"LGS-MV {a.variant}")
        out.insert(1, "origin", o.name)
        out.insert(2, "scheme", "kfold")
        out.to_csv(path, index=False)
        part.unlink()


if __name__ == "__main__":
    main()
