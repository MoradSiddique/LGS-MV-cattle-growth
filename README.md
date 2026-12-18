# LGS-MV-cattle-growth

**LGS-MV** (Latent Growth-State model with Multi-View images) is a hierarchical Bayesian model that
treats scale weight, tape lengths, body condition score (BCS) and segmented photo embeddings as
noisy readings of one growth trajectory per animal. This repository holds the code, data and
results of the study:

> Time series forecasting of individual cattle growth: a benchmark of hierarchical Bayesian and
> baseline models with a noise-ceiling analysis (manuscript under review).

Repository: https://github.com/MoradSiddique/LGS-MV-cattle-growth
Companion study (deep multimodal network on the same animals and folds):
https://github.com/MoradSiddique/BIG-Net-cattle-growth

## Main result: next-month gain is close to unforecastable on this panel

On 98 calves (Central Cattle Breeding and Dairy Farm, Savar, Bangladesh; weighed, tape-measured,
condition-scored and photographed from four views on 9 April, 9 May and 9 June 2026), **none of
21 forecasters beat the training-mean gain (B1)** for next-month average daily gain (ADG) under
repeated animal-level cross-validation. This includes tuned machine-learning models, a Brody growth
model, image fusion and LGS-MV.

| Forecast origin | B1 mean gain: MAE ADG (kg/d) | LGS-MV: MAE ADG (kg/d) | LGS-MV: MAE weight (kg) | LGS-MV coverage 80/95 |
|---|---|---|---|---|
| May → June | 0.116 | 0.121 | 3.75 (B1 3.61) | 0.78 / 0.94 |
| April → May | 0.089 | 0.092 | 2.76 (B1 2.68) | 0.79 / 0.98 |
| April → June | 0.078 | 0.075 | 4.58 (B1 4.76) | 0.80 / 0.95 |

Why: April–May and May–June gains of the same animals correlated at only r = 0.093
(95% CI −0.12 to 0.30). After allowing for the shared May weighing, the reliability of one monthly
ADG was 0.06–0.25, and LGS-MV estimated 0.16 (90% CrI 0.08–0.25). So 75–94% of one 30-day gain is
weighing and short-term noise. An oracle that knew each animal's persistent gain could lower the
May–June MAE by only about 0.010 kg/d (8%), a difference a 98-animal panel would detect with about
54% power. The photos added no forecast skill to scale and tape records.

Things to know when reading the results (also stated in the paper):
- The model was revised twice after seeing results: v1 to v2 on held-out data, then v2 to v3 on
  convergence diagnostics only (`outputs/v1_archive`, `outputs/v2_archive`).
- Bayesian fits at the April origin did not all converge (table T14).
- Six animals reported ill in May–June were identified from the outcome, so they stay in the
  primary analysis; T15 shows results without them.

## Repository layout

```
code/                   LGS-MV pipeline (run in this folder)
  config.py             paths, seed (20260509), repeats, TOST margins
  lgs_data.py           data access, forecast origins, leakage-safe animal-level folds
  lgs_model.py          LGS-MV (NumPyro); final model v3 = lgs_model.BASE
  lgs_baselines.py      baselines B0-B3, B6, B7 and fold-safe image preprocessing
  lgs_metrics.py        predictive summaries, MAE, R2 of the increment, CRPS, coverage,
                        Diebold-Mariano, TOST, bootstrap
  lgs_plot.py           figure style (600-dpi PNG + PDF + SVG)
  s01_extract_data.py   step 1: workbooks -> tidy tables and photos
  s02_image_features.py step 2: photo QC, Mask R-CNN segmentation, silhouette traits, DINOv2 embeddings
  s03_cv.py             step 3: repeated 5-fold CV of every method, ablations, leave-one-breed-group-out
  s04_full_fit.py       step 4: full-data posterior (model criticism only)
  s05_simulation.py     step 5: simulation study with known truth
  s06_evaluate.py       step 6: metrics, tests and tables T1-T9
  s07_figures.py        step 7: figures
  s09-s11               risk classifiers (T11), model versions (T12, T13), illness sensitivity (T15)
  s12-s14               convergence pilots (diagnostics only, no accuracy computed)
  s15, s16, s16a, s16b  revision analyses: noise floor, power, B8/B9 baselines, prior sensitivity
                        (T16-T19; see README_revision.md)
  s17_methodology_figure.py   Fig. 0
  run_v3_w1.ps1, run_v3_w2.ps1, start_run.ps1   Bayesian CV runs (two workers, resumable)
data/raw/               the farm's three monthly workbooks and metadata workbooks
data/processed/         wide.csv (one row per animal), visits_long.csv, animals.csv,
                        image_index.csv, images/M1-M3 (98 animals x 4 views per visit)
outputs/features/       segmentation masks, cached image features, quality flags
outputs/cv/             saved cross-validation forecasts of every method
outputs/tables/         tables T1-T19 (.csv and .tex)
outputs/figures/        Fig0-Fig12, FigS1, FigS2 (PNG, PDF, SVG)
outputs/logs/           run logs and NUTS diagnostics
outputs/v1_archive, v2_archive   earlier model versions
RESUME.md, README_revision.md    run status and revision notes
```

Not included: the Python environment (`.venv`) and downloaded model weights (`.cache`).

## Setup (Windows, CPU only)

Install Python 3.10 (64-bit, "Add python.exe to PATH"), then from the repository root:

```
powershell -ExecutionPolicy Bypass -File setup_pc.ps1
```

This creates `.venv` with the pinned versions in `requirements-run.txt` (JAX 0.6.2, NumPyro
0.19.0, NumPy 2.2.6, scikit-learn 1.7.2 and others) and checks that the data load. No GPU is needed.
Steps 1 and 2 (reading the workbooks, segmenting the photos) are only needed to rebuild
`data/processed` and `outputs/features`, which are already included. Step 2 also needs PyTorch and
torchvision (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`).

## Reproducing the results

**Rebuild the tables and figures from the saved forecasts (minutes), from `code`:**

```
..\.venv\Scripts\python.exe s06_evaluate.py             # T1-T9
..\.venv\Scripts\python.exe s09_risk_classifiers.py     # T11
..\.venv\Scripts\python.exe s10_version_compare.py      # T12, T13
..\.venv\Scripts\python.exe s11_illness_sensitivity.py  # T15
..\.venv\Scripts\python.exe s15_floor_power_baselines.py   # T16-T18
..\.venv\Scripts\python.exe s16b_report.py              # T19
..\.venv\Scripts\python.exe s07_figures.py              # figures
```

**Re-run the cross-validation (many hours on a 4-core laptop CPU; every step is resumable):**

```
..\.venv\Scripts\python.exe s03_cv.py --only extended --origins May April Apr2m
                                                         # baselines and E1-E6 (nested CV), 10 x 5-fold
powershell -ExecutionPolicy Bypass -File start_run.ps1   # LGS-MV and B5 (3 x 5-fold), ablations,
                                                         # breed groups, full fit, simulation
```

Finished folds in `outputs/cv` are skipped; delete them first to force a fresh run. The
revision re-runs are listed in `README_revision.md`.

| Table | Content |
|---|---|
| T1, T1b | noise ceiling from test-retest correlation of monthly gains |
| T2_main_{May,April,Apr2m} | accuracy of all methods (MAE, R²Δ, CRPS, coverage, AUROC) |
| T3_tests_{...} | Diebold-Mariano (Holm) and TOST tests against B1 |
| T4 | ablations of LGS-MV |
| T5, T6 | strata, leave-one-breed-group-out |
| T7, T14 | convergence (full fit, CV fits) |
| T8, T9 | posterior summaries, LOO |
| T10 | simulation |
| T11 | under-performer risk (ADG < 0.25 kg/d) |
| T12, T13 | model versions, paired tests against the mean gain |
| T15 | illness sensitivity |
| T16-T18 | noise floor, power, further baselines (B8 BLUP, B9 group mean) |
| T19 | prior and size-only sensitivity re-runs |

## Data

98 growing cattle (50 female, 48 male; age 63–380 days at the first visit) recorded on three
visits 30 and 31 days apart: scale weight, body length, leg length, visual BCS (1–5, quarter
points) and front, back, side and upper photographs (1,176 images); birth date, birth weight, sex
and breed from farm records. All records were taken by farm staff during routine husbandry. The
study was approved by the Ethical Review Committee, Faculty of Biological Science and Technology,
Jashore University of Science and Technology (ERC/FBST/JUST/2025-210), and data collection was
permitted by the Department of Livestock Services, Bangladesh. June records are used only as
forecast targets; June photographs never enter any model.

## Licence

Code: MIT. Data and derived outputs: shared for research and reproduction; please cite the article.

## Citation

F. Chowdhury, M.M. Siddique, S.M. Galib, M.N. Adnan, M.R. Karim, Time series forecasting of
individual cattle growth: a benchmark of hierarchical Bayesian and baseline models with a
noise-ceiling analysis (under review).
