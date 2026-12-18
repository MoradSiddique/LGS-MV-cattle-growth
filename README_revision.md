# LGS-MV revision analyses (v4 manuscript)

Added after v3 was final. No v3 output file was changed.

| Script | What it does | Outputs |
|---|---|---|
| `s15_floor_power_baselines.py` | B8 animal-level BLUP shrinkage and B9 sex x breed-group EB mean (same splits as B1); noise floor; power | `outputs/cv/*B8*`, `*B9*`; tables T16, T17, T17b, T18, T18b, T18c |
| `s16a_diagnose_fit.py` | Re-fits one v3 CV fold with its original seed and logs per-chain means | `outputs/logs/s16_diagnosis.jsonl` |
| `s16_psi_prior_cv.py` | Sensitivity re-runs of LGS-MV at April / Apr2m: `--variant psiLN` (LogNormal prior on photo-score unique SDs) or `--variant sizeonly` (photos read size only) | `outputs/cv_revision/`, `outputs/logs/nuts_diagnostics_s16.csv` |
| `s16b_report.py` | Convergence and accuracy of the re-runs next to v3 | tables T19a, T19b, T19c |

`lgs_model.py` gained three `Cfg` fields (`psi_prior`, `psi_floor`, `photo_cond`) whose defaults reproduce v3 exactly.

Re-run (from `Code\code`):
```
..\.venv\Scripts\python.exe s15_floor_power_baselines.py
..\.venv\Scripts\python.exe s16_psi_prior_cv.py --variant psiLN --origins April --repeats 3
..\.venv\Scripts\python.exe s16_psi_prior_cv.py --variant sizeonly --origins April Apr2m --repeats 3 3
..\.venv\Scripts\python.exe s16b_report.py
```
These were run in a Linux container with jax 0.6.2, numpyro 0.19.0, numpy 2.2.6, scikit-learn 1.7.2 (as requirements-run.txt).
Note: re-running s06 now also lists B8 and B9 in the T2 tables (they sit in outputs/cv); all v3 rows are unchanged.
The s16 variants are kept in outputs/cv_revision so that s06 never picks them up.
