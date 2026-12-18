"""Data access, forecast-origin definitions and leakage-safe fold generation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from config import N_FOLDS, OUT_DATA, OUT_FEAT, SEED

FRACS = ["frac_friesian", "frac_local", "frac_sahiwal", "frac_brahman"]


def load_wide() -> pd.DataFrame:
    w = pd.read_csv(OUT_DATA / "wide.csv", dtype={"animal_id": str})
    w = w.sort_values("animal_id").reset_index(drop=True)
    assert "Interpretation" not in w.columns
    w["male"] = (w["sex"].str.lower() == "male").astype(float)
    w["breed_group"] = w["breed_type"].map(breed_group)
    w["days13"] = w.age_days_m3 - w.age_days_m1
    w["adg13"] = (w.weight_m3 - w.weight_m1) / w.days13
    return w


def breed_group(bt: str) -> str:
    b = str(bt).upper().replace(" ", "")
    if b == "L":
        return "Local"
    if b == "F":
        return "Friesian"
    if "SL" in b or "BR" in b:
        return "Sahiwal/Brahman cross"
    return "Local x Friesian"


@dataclass(frozen=True)
class Origin:
    """A forecast origin: what is known (visits <= last) and what is forecast (target)."""
    name: str
    last: int        # last observed visit for test animals
    target: int      # visit being forecast

    @property
    def days_col(self) -> str:
        return f"days{self.last}{self.target}"

    @property
    def adg_col(self) -> str:
        return f"adg{self.last}{self.target}"


ORIGIN_MAY = Origin("May (M1+M2 -> M3)", last=2, target=3)
ORIGIN_APR = Origin("April (birth+M1 -> M2)", last=1, target=2)
# 2-month horizon: forecast the April->June gain from what is known on 9 April (birth + M1).
ORIGIN_APR2 = Origin("Apr2m (birth+M1 -> M3, 61 d)", last=1, target=3)


def truths(w: pd.DataFrame, o: Origin) -> pd.DataFrame:
    t = o.target
    return pd.DataFrame({
        "animal_id": w.animal_id,
        "y_w": w[f"weight_m{t}"],
        "y_adg": w[o.adg_col],
        "y_bcs": w[f"bcs_m{t}"],
        "w_last": w[f"weight_m{o.last}"],
        "bcs_last": w[f"bcs_m{o.last}"],
        "days": w[o.days_col],
    })


def repeated_folds(n: int, n_repeats: int, seed: int = SEED):
    """Animal-level K-fold, repeated with different shuffles. One row = one animal,
    so every animal's whole record sits in exactly one fold (grouped CV)."""
    for r in range(n_repeats):
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed + 1000 * r)
        for f, (tr, te) in enumerate(kf.split(np.arange(n))):
            assert len(set(tr) & set(te)) == 0
            yield r, f, tr, te


def group_folds(w: pd.DataFrame):
    """Leave-one-breed-group-out splits."""
    for g in sorted(w.breed_group.unique()):
        te = np.where(w.breed_group.values == g)[0]
        tr = np.where(w.breed_group.values != g)[0]
        yield g, tr, te


def load_image_features(w: pd.DataFrame, views=("Front", "Back", "Side", "Upper")):
    """Return dict view -> (emb[n, 2, d], sil[n, 2, s], sil_names) for visits 1 and 2.
    Visit-3 photos are never loaded."""
    p = OUT_FEAT / "image_features.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    ids = list(z["animal_id"])
    idx = [ids.index(a) for a in w.animal_id]
    out = {}
    for v in views:
        emb = z[f"emb_{v}"][idx]           # n x 2 x d
        sil = z[f"sil_{v}"][idx]           # n x 2 x s
        out[v] = (emb, sil, list(z[f"silnames_{v}"]))
    assert z["visits"].tolist() == [1, 2]
    return out
