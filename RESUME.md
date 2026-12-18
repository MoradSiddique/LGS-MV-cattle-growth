# LGS-MV pipeline - status (13 Dec 2026)

Model v3 is final (`lgs_model.BASE`): v2 + weighing-error floor 0.5 kg + growth-condition link on a fixed
kg/d scale + NUTS target_accept 0.98, 4 x 1500 draws. It was chosen on convergence diagnostics only
(pilots s12-s14, logs in `outputs/logs/convergence_pilot*.jsonl`). It passes all May-origin pilot fits;
April-origin fits still fail (report as not converged). Earlier versions: `outputs/v1_archive`, `outputs/v2_archive`.

## Re-run (from `Code\code`, two workers side by side; both resumable)
```
powershell -ExecutionPolicy Bypass -File run_v3_w1.ps1
powershell -ExecutionPolicy Bypass -File run_v3_w2.ps1
```
Check first that no worker is still running (Task Manager: python.exe running s03/s04/s05).

## Then rebuild tables and figures
```
..\.venv\Scripts\python.exe s06_evaluate.py
..\.venv\Scripts\python.exe s09_risk_classifiers.py
..\.venv\Scripts\python.exe s10_version_compare.py
..\.venv\Scripts\python.exe s11_illness_sensitivity.py
..\.venv\Scripts\python.exe s07_figures.py
```
s10 still compares v1 with v2 and must be updated to add v3.

## Must be disclosed
- The model was revised twice after seeing results (v1 to v2 on held-out data; v2 to v3 on convergence only).
- April-origin Bayesian fits are not converged (T14).
- Six animals were ill in May-June. They were identified from the outcome, so they stay in the primary analysis (T15).
- The raw test-retest correlation is not a strict ceiling (T1b). LOO is unreliable.
