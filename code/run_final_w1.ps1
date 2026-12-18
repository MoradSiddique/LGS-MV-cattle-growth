# Worker 1 (final model): LGS-MV May -> ablations -> leave-one-breed-group-out. Resumable.
$py = "..\.venv\Scripts\python.exe"; $log = "..\outputs\logs"
& $py s03_cv.py --only bayes --repeats 3 --methods LGS-MV --origins May > "$log\w1_lgs_may.log" 2> "$log\w1_lgs_may.err"
& $py s03_cv.py --only ablations > "$log\w1_abl.log" 2> "$log\w1_abl.err"
& $py s03_cv.py --only lobo > "$log\w1_lobo.log" 2> "$log\w1_lobo.err"
"done" | Out-File "$log\w1.done"
