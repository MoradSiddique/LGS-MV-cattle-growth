# One-time setup on a new Windows PC. Run from the Code folder:  powershell -ExecutionPolicy Bypass -File setup_pc.ps1
# Needs Python 3.10 (python.org, 64-bit, "Add python.exe to PATH" ticked). Creates Code\.venv with the exact versions used so far.
$ErrorActionPreference = "Stop"
py -3.10 --version
if (-not (Test-Path .venv)) { py -3.10 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-run.txt
.\.venv\Scripts\python.exe -c "import jax, numpyro, sklearn, pandas, arviz, matplotlib; print('OK  jax', jax.__version__, 'numpyro', numpyro.__version__, 'devices', jax.devices())"
Push-Location code
..\.venv\Scripts\python.exe -c "from lgs_data import load_wide, load_image_features; w = load_wide(); f = load_image_features(w); print('OK  data:', len(w), 'animals; image features loaded')"
Pop-Location
"Setup finished."
