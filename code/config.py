"""Shared configuration for the LGS-MV pipeline.

All paths are resolved relative to this file so the pipeline can be run from
anywhere. The original data files are opened read-only and never written to;
everything produced by the pipeline goes under ``Code/outputs``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent                     # .../Time Series/Code
RAW = PROJECT_DIR / "data" / "raw"               # byte-identical copies of the source workbooks
OUT = PROJECT_DIR / "outputs"
OUT_DATA = PROJECT_DIR / "data" / "processed"     # tidy tables + extracted photos used by the code
OUT_IMG = OUT_DATA / "images"
OUT_FEAT = OUT / "features"
OUT_CV = OUT / "cv"
OUT_FIG = OUT / "figures"
OUT_TAB = OUT / "tables"
OUT_LOG = OUT / "logs"
for _d in (OUT, OUT_DATA, OUT_IMG, OUT_FEAT, OUT_CV, OUT_FIG, OUT_TAB, OUT_LOG):
    _d.mkdir(parents=True, exist_ok=True)

# Source workbooks (photos are embedded in these; the tabular columns are identical
# to the plain metadata workbooks, which are used only as a cross-check).
ANNOTATION_FILES = {
    1: RAW / "Cattle_Month_01_Annotation_Online.xlsx",
    2: RAW / "Cattle_Month_02_Metadata_Annotation_Large_Images.xlsx",
    3: RAW / "Cattle_Month_03_Metadata_Annotation_Large_Images.xlsx",
}
METADATA_FILES = {
    1: RAW / "Cattle_Month_01_Metadata.xlsm",
    2: RAW / "Cattle_Month_02_Metadata.xlsx",
    3: RAW / "Cattle_Month_03_Metadata.xlsx",
}
VISIT_DATES = {1: pd.Timestamp("2026-04-09"), 2: pd.Timestamp("2026-05-09"), 3: pd.Timestamp("2026-06-09")}
VISIT_PREFIX = {1: "09 April", 2: "09 May", 3: "09 June"}
VIEWS = ["Front", "Back", "Side", "Upper"]
VIEW_COLS = {17: "Front", 18: "Back", 19: "Side", 20: "Upper"}   # 0-based sheet column of each photo anchor

# Columns that must never enter a model as an input.
FORBIDDEN_INPUTS = ("Interpretation",)          # outcome-derived, circular
RISK_THRESHOLD = 0.25                           # kg/day, underperformance threshold for ADG23
# TOST equivalence margins on the difference in MAE between two methods. Fixed
# before any model was run: 0.01 kg/d is ~2.5 % of mean ADG23 and below the
# resolution a farm scale gives over one month (0.3 kg / 31 d).
TOST_MARGIN_ADG = 0.01                          # kg/day
TOST_MARGIN_W = 0.31                            # kg (= 31 d x 0.01 kg/d)
TOST_MARGIN_BCS = 0.05                          # BCS units (1/5 of the 0.25 scoring step)

SEED = 20260509
N_FOLDS = 5
N_REPEATS = 10
N_REPEATS_BAYES = 5          # NUTS fits are ~3-5 min each on a laptop CPU; 5 x 5-fold per Bayesian method
N_REPEATS_ABLATION = 1
