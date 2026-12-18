"""Step 1: read the three monthly workbooks (read-only), build a tidy long table,
parse breed composition, and extract the embedded photos to outputs/data/images.

Outputs
  outputs/data/animals.csv        one row per animal (static covariates)
  outputs/data/visits_long.csv    one row per animal x visit (incl. birth as visit 0)
  outputs/data/wide.csv           one row per animal, M1/M2/M3 side by side
  outputs/data/image_index.csv    one row per extracted photo
  outputs/logs/data_qc.txt        quality-control report
"""
from __future__ import annotations

import io
import re
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

from config import (ANNOTATION_FILES, METADATA_FILES, OUT_DATA, OUT_IMG, OUT_LOG, VIEW_COLS,
                    VISIT_DATES, VISIT_PREFIX)

# Breed code -> composition. Codes seen in the sheets: L (Local), F (Friesian),
# SL (Sahiwal), B (Brahman) and crosses written "AxB" (= 50:50 of A and B).
BREED_CODES = {"L": "local", "F": "friesian", "SL": "sahiwal", "S": "sahiwal", "B": "brahman", "BR": "brahman"}
FRACTIONS = ["friesian", "local", "sahiwal", "brahman"]


def _split_top(code: str) -> list[str]:
    """Split on 'X' at parenthesis depth 0."""
    parts, depth, cur = [], 0, ""
    for ch in code:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "X" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p for p in parts if p]


def parse_breed(code: str) -> dict[str, float]:
    """Breed composition of a sire/dam string.

    Notation: 'AxB' = sire A x dam B (50:50); '(AxB)2', '(AxB)3' = later inter-se
    generations of that cross (composition unchanged); a chain 'AxBxC' is read
    right-associatively as A x (B x C). These rules are documented in the README.
    """
    code = str(code).strip().upper().replace(" ", "").replace("×", "X")
    # Remove a generation suffix after a closing parenthesis, e.g. '(LXF)2' -> '(LXF)'.
    code = re.sub(r"\)\d+", ")", code)
    while code.startswith("(") and code.endswith(")") and len(_split_top(code)) == 1:
        code = code[1:-1]
    parts = _split_top(code)
    if len(parts) == 1:
        if code not in BREED_CODES:
            raise ValueError(f"Unknown breed code '{code}'")
        out = dict.fromkeys(FRACTIONS, 0.0)
        out[BREED_CODES[code]] = 1.0
        return out
    sire = parse_breed(parts[0])
    dam = parse_breed("X".join(f"({p})" for p in parts[1:]) if len(parts) > 2 else parts[1])
    return {k: 0.5 * (sire[k] + dam[k]) for k in FRACTIONS}


def read_visit(month: int) -> pd.DataFrame:
    f = ANNOTATION_FILES[month]
    d = pd.read_excel(f, dtype={"ID": str})
    p = VISIT_PREFIX[month]
    d = d.rename(columns={
        "ID": "animal_id", "Gender": "sex", "Date Of Birth": "dob", "Breed type": "breed_type",
        "Sire breed": "sire_breed", "Dam breed": "dam_breed", "Birthweight": "birth_weight",
        f"{p} Weight": "weight", f"{p} Leg length": "leg_length", f"{p} Body length": "body_length",
        f"{p} BCS-{month}": "bcs", "Temperature": "weather_label",
        "Food taken(per kg)": "feed_amount", "Food Taken(Daily)": "feed_freq",
    })
    d["animal_id"] = d["animal_id"].astype(str).str.strip()
    d["visit"] = month
    d["sheet_row"] = np.arange(1, len(d) + 1)       # 0-based drawing row of the data line
    d["dob"] = pd.to_datetime(d["dob"])
    d["date"] = VISIT_DATES[month]
    d["age_days"] = (d["date"] - d["dob"]).dt.days
    keep = ["animal_id", "sex", "dob", "breed_type", "sire_breed", "dam_breed", "birth_weight", "visit",
            "date", "age_days", "weight", "body_length", "leg_length", "bcs", "weather_label",
            "feed_amount", "feed_freq", "sheet_row"]
    return d[keep]


def extract_images(month: int, ids_by_row: dict[int, str]) -> list[dict]:
    """Map every embedded picture to (row, column) through drawing1.xml and save it."""
    z = zipfile.ZipFile(ANNOTATION_FILES[month])
    drawing = z.read("xl/drawings/drawing1.xml").decode("utf8")
    rels = z.read("xl/drawings/_rels/drawing1.xml.rels").decode("utf8")
    rid_to_media = {m.group(2): m.group(1).lstrip("/") for m in re.finditer(r'Target="([^"]+)" Id="([^"]+)"', rels)}
    anchors = re.findall(r"<from><col>(\d+)</col><colOff>\d+</colOff><row>(\d+)</row>.*?r:embed=\"(rId\d+)\"",
                         drawing, flags=re.S)
    rows = []
    out_dir = OUT_IMG / f"M{month}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for col, row, rid in anchors:
        view = VIEW_COLS.get(int(col))
        aid = ids_by_row.get(int(row))
        if view is None or aid is None:
            raise ValueError(f"Unexpected anchor month {month} col {col} row {row}")
        raw = z.read(rid_to_media[rid])
        img = Image.open(io.BytesIO(raw))
        img = img.convert("RGB")
        path = out_dir / f"{aid}_{view}.jpg"
        img.save(path, quality=95)
        rows.append({"animal_id": aid, "visit": month, "view": view, "path": str(path.relative_to(OUT_DATA)),
                     "width": img.width, "height": img.height, "media": rid_to_media[rid]})
    return rows


def main() -> None:
    log = ["LGS-MV DATA QC REPORT", "=" * 22, ""]
    visits = [read_visit(m) for m in (1, 2, 3)]

    # Cross-check against the plain metadata workbooks.
    for m, v in zip((1, 2, 3), visits):
        meta = pd.read_excel(METADATA_FILES[m], dtype={"ID": str})
        meta["ID"] = meta["ID"].astype(str).str.strip()
        p = VISIT_PREFIX[m]
        mm = meta.set_index("ID")[f"{p} Weight"]
        diff = (v.set_index("animal_id")["weight"] - mm.reindex(v["animal_id"]).values).abs().max()
        log.append(f"Visit {m}: {len(v)} rows, {v.animal_id.nunique()} unique IDs; "
                   f"max |weight diff| vs metadata workbook = {diff:.4f} kg")

    ids = [set(v.animal_id) for v in visits]
    common = sorted(set.intersection(*ids))
    log.append(f"Animals present at all three visits: {len(common)}")

    long = pd.concat(visits, ignore_index=True)
    long = long[long.animal_id.isin(common)]

    # Static attributes must agree across visits.
    static_cols = ["sex", "dob", "breed_type", "sire_breed", "dam_breed", "birth_weight"]
    nuniq = long.groupby("animal_id")[static_cols].nunique().max()
    log.append("Max distinct values of static fields across visits: " + nuniq.to_dict().__repr__())

    animals = long[long.visit == 1][["animal_id"] + static_cols].reset_index(drop=True)
    animals["sex"] = animals["sex"].str.strip().str.capitalize()
    for side in ("sire", "dam"):
        comp = animals[f"{side}_breed"].apply(parse_breed).apply(pd.Series)
        comp.columns = [f"{side}_{c}" for c in comp.columns]
        animals = pd.concat([animals, comp], axis=1)
    for c in FRACTIONS:
        animals[f"frac_{c}"] = 0.5 * (animals[f"sire_{c}"] + animals[f"dam_{c}"])
    animals = animals.drop(columns=[f"{s}_{c}" for s in ("sire", "dam") for c in FRACTIONS])
    animals.to_csv(OUT_DATA / "animals.csv", index=False)

    log.append("")
    log.append("Breed type counts: " + animals.breed_type.value_counts().to_dict().__repr__())
    log.append("Sex counts: " + animals.sex.value_counts().to_dict().__repr__())
    log.append("Mean breed fractions: " + animals[[f"frac_{c}" for c in FRACTIONS]].mean().round(3).to_dict().__repr__())

    # Constant / non-informative fields (excluded or re-coded as visit effect).
    for c in ("feed_amount", "feed_freq", "weather_label"):
        log.append(f"{c}: values per visit = " +
                   long.groupby("visit")[c].agg(lambda s: sorted(s.astype(str).unique())).to_dict().__repr__())

    # Birth as visit 0.
    birth = animals[["animal_id", "birth_weight", "dob"]].copy()
    birth = birth.rename(columns={"birth_weight": "weight"})
    birth["visit"] = 0
    birth["age_days"] = 0
    birth["date"] = birth["dob"]
    meas = long[["animal_id", "visit", "date", "age_days", "weight", "body_length", "leg_length", "bcs", "weather_label"]]
    visits_long = pd.concat([birth[["animal_id", "visit", "date", "age_days", "weight"]], meas], ignore_index=True)
    visits_long = visits_long.sort_values(["animal_id", "visit"]).reset_index(drop=True)
    visits_long.to_csv(OUT_DATA / "visits_long.csv", index=False)

    wide = animals.copy()
    for m in (1, 2, 3):
        part = long[long.visit == m].set_index("animal_id")[["age_days", "weight", "body_length", "leg_length", "bcs"]]
        part.columns = [f"{c}_m{m}" for c in part.columns]
        wide = wide.join(part, on="animal_id")
    wide["days12"] = wide.age_days_m2 - wide.age_days_m1
    wide["days23"] = wide.age_days_m3 - wide.age_days_m2
    wide["adg_b1"] = (wide.weight_m1 - wide.birth_weight) / wide.age_days_m1
    wide["adg12"] = (wide.weight_m2 - wide.weight_m1) / wide.days12
    wide["adg23"] = (wide.weight_m3 - wide.weight_m2) / wide.days23
    wide.to_csv(OUT_DATA / "wide.csv", index=False)

    # Range checks.
    log.append("")
    for c in ["weight", "body_length", "leg_length", "bcs", "age_days"]:
        s = long[c]
        log.append(f"{c}: n_missing={int(s.isna().sum())}, min={s.min()}, max={s.max()}")
    log.append(f"BCS levels: {sorted(long.bcs.dropna().unique())}")
    for c in ("adg_b1", "adg12", "adg23"):
        log.append(f"{c}: mean={wide[c].mean():.3f}, sd={wide[c].std():.3f}, min={wide[c].min():.3f}, max={wide[c].max():.3f}")
    r = wide[["adg12", "adg23"]].corr().iloc[0, 1]
    log.append(f"Pearson r(ADG12, ADG23) = {r:.3f}  (noise ceiling input)")
    neg = wide[(wide.adg12 < 0) | (wide.adg23 < 0)]
    log.append(f"Animals with a negative monthly gain: {len(neg)} -> {neg.animal_id.tolist()}")

    # Photos.
    img_rows = []
    for m, v in zip((1, 2, 3), visits):
        ids_by_row = dict(zip(v.sheet_row, v.animal_id))
        img_rows += extract_images(m, ids_by_row)
    img = pd.DataFrame(img_rows)
    img.to_csv(OUT_DATA / "image_index.csv", index=False)
    log.append("")
    log.append(f"Photos extracted: {len(img)} (expected {3 * 4 * len(common)})")
    log.append("Photos per visit x view:\n" + img.pivot_table(index="visit", columns="view", values="animal_id", aggfunc="count").to_string())
    log.append(f"Image sizes (w x h) most common: {img.groupby(['width', 'height']).size().sort_values(ascending=False).head(5).to_dict()}")
    log.append("NOTE: visit-3 photos are extracted for documentation only and are never read by any model.")
    log.append("NOTE: the 'Interpretation' column of the June workbook is outcome-derived and is never read.")

    (OUT_LOG / "data_qc.txt").write_text("\n".join(log) + "\n", encoding="utf8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
