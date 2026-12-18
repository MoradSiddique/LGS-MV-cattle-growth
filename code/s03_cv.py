"""Step 3: animal-level repeated cross-validation of every method at both forecast origins,
plus leave-one-breed-group-out. Results are cached per method in outputs/cv/ so the run
can be resumed.

Usage:
  python s03_cv.py                 # everything
  python s03_cv.py --only baselines
  python s03_cv.py --only bayes --repeats 10
  python s03_cv.py --only ablations
"""
from __future__ import annotations

import argparse
import re
import time
import zlib

import numpy as np
import pandas as pd

from config import N_REPEATS, N_REPEATS_ABLATION, OUT_CV, OUT_LOG, SEED
from lgs_baselines import BASELINES, IMAGE_BASELINES
from lgs_data import ORIGIN_APR, ORIGIN_APR2, ORIGIN_MAY, group_folds, load_image_features, load_wide, repeated_folds, truths
from lgs_metrics import summarize


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def run_method(name, fn, w, img, origin, n_repeats, scheme="kfold", log=None):
    path = OUT_CV / f"{slug(origin.name.split()[0])}__{scheme}__{slug(name)}.csv"
    if path.exists():
        print(f"  [cached] {name} / {origin.name} / {scheme}")
        return pd.read_csv(path, dtype={"animal_id": str})
    t = truths(w, origin)
    rows = []
    t0 = time.time()
    # per-fold checkpoint so a long Bayesian run survives an interruption
    part = path.with_suffix(".partial.csv")
    done = set()
    if part.exists():
        prev = pd.read_csv(part, dtype={"animal_id": str, "repeat": str})
        rows.append(prev)
        done = set(zip(prev["repeat"].astype(str), prev["fold"]))
    splits = repeated_folds(len(w), n_repeats) if scheme == "kfold" else \
        ((g, 0, tr, te) for g, tr, te in group_folds(w))
    for rep, fold, tr, te in splits:
        if (str(rep), fold) in done:
            continue
        rng = np.random.default_rng(SEED + 7919 * (zlib.crc32(f"{name}|{rep}".encode()) % 1000) + fold)
        w_s, b_s = fn(w, tr, te, origin, img, rng)
        d = summarize(w_s, b_s, t.iloc[te].reset_index(drop=True))
        d.insert(0, "fold", fold)
        d.insert(0, "repeat", rep)
        rows.append(d)
        d.to_csv(part, mode="a", header=not part.exists(), index=False)
        import sys
        lm = sys.modules.get("lgs_model")
        if lm is not None and lm.FIT_LOG and lm.FIT_LOG[-1].get("_logged") is None:
            lm.FIT_LOG[-1]["_logged"] = True
            diag = {"method": name, "origin": origin.name, "scheme": scheme, "repeat": rep, "fold": fold,
                    **{k: v for k, v in lm.FIT_LOG[-1].items() if k != "_logged"}}
            dp = OUT_LOG / "nuts_diagnostics_cv.csv"
            pd.DataFrame([diag]).to_csv(dp, mode="a", header=not dp.exists(), index=False)
    out = pd.concat(rows, ignore_index=True)
    if scheme == "kfold":
        out["repeat"] = out["repeat"].astype(int)
    out.insert(0, "method", name)
    out.insert(1, "origin", origin.name)
    out.insert(2, "scheme", scheme)
    out.to_csv(path, index=False)
    part.unlink(missing_ok=True)
    msg = f"  {name:28s} {origin.name:24s} {scheme:6s} {time.time() - t0:7.1f}s  " \
          f"MAE_ADG={np.mean(np.abs(out.pred_adg - out.y_adg)):.4f}"
    print(msg)
    if log is not None:
        log.write(msg + "\n")
        log.flush()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", choices=["all", "baselines", "bayes", "ablations", "lobo", "extended"])
    ap.add_argument("--repeats", type=int, default=N_REPEATS)
    ap.add_argument("--methods", nargs="*", default=None, help="restrict to these method names")
    ap.add_argument("--origins", nargs="*", default=["May", "April"])
    args = ap.parse_args()
    keep = (lambda m: args.methods is None or m in args.methods)

    w = load_wide()
    img = load_image_features(w)
    log = open(OUT_LOG / "cv_log.txt", "a", encoding="utf8")
    origins = [o for o in (ORIGIN_MAY, ORIGIN_APR, ORIGIN_APR2) if o.name.split()[0] in args.origins]

    if args.only == "extended":
        from lgs_baselines import EXTENDED
        for o in origins:
            for name, fn in {**EXTENDED, **BASELINES, **IMAGE_BASELINES}.items():
                if keep(name):
                    run_method(name, fn, w, img, o, args.repeats, log=log)

    if args.only in ("all", "baselines"):
        for o in origins:
            for name, fn in BASELINES.items():
                if keep(name):
                    run_method(name, fn, w, img, o, args.repeats, log=log)
            if img is not None:
                for name, fn in IMAGE_BASELINES.items():
                    if keep(name):
                        run_method(name, fn, w, img, o, args.repeats, log=log)
            else:
                print("  image features missing -> B6/B7 skipped (run s02_image_features.py)")

    if args.only in ("all", "bayes", "ablations", "lobo"):
        from lgs_model import ABLATIONS, BAYES_METHODS   # needs JAX/NumPyro
        if args.only in ("all", "bayes"):
            for o in origins:
                for name, fn in BAYES_METHODS.items():
                    if (name == "LGS-MV" and img is None) or not keep(name):
                        continue
                    run_method(name, fn, w, img, o, args.repeats, log=log)
        if args.only in ("all", "ablations"):
            for name, fn in ABLATIONS.items():
                if not keep(name):
                    continue
                # Repeats 0..N_REPEATS_ABLATION-1 use the same splits as the main run, so
                # ablations are compared with the full model on those repeats (paired).
                run_method(name, fn, w, img, ORIGIN_MAY, N_REPEATS_ABLATION, log=log)
        if args.only in ("all", "lobo"):
            for name, fn in {**{k: BASELINES[k] for k in ("B1 Mean gain", "B2 Linear trend", "B3 Ridge")},
                             **BAYES_METHODS}.items():
                run_method(name, fn, w, img, ORIGIN_MAY, 1, scheme="lobo", log=log)
    log.close()


if __name__ == "__main__":
    main()
