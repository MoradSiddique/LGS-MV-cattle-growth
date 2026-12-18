# v3 worker 1: LGS-MV May -> B5 May -> ablations (A0-A9) -> leave-one-breed-group-out. Resumable.
$py = "..\.venv\Scripts\python.exe"; $log = "..\outputs\logs"; $env:PYTHONIOENCODING = "utf-8"
& $py s03_cv.py --only bayes --repeats 3 --methods LGS-MV --origins May > "$log\v3w1_lgs_may.log" 2> "$log\v3w1_lgs_may.err"
& $py s03_cv.py --only bayes --repeats 3 --methods "B5 Bayes, no images" --origins May > "$log\v3w1_b5_may.log" 2> "$log\v3w1_b5_may.err"
& $py s03_cv.py --only ablations > "$log\v3w1_abl.log" 2> "$log\v3w1_abl.err"
& $py s03_cv.py --only lobo > "$log\v3w1_lobo.log" 2> "$log\v3w1_lobo.err"
"done" | Out-File "$log\v3w1.done"
