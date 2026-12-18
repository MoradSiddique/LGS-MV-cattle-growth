# v2 worker 1: LGS-MV May -> ablations (A0-A8) -> leave-one-breed-group-out. Resumable.
$py = "..\.venv\Scripts\python.exe"; $log = "..\outputs\logs"
& $py s03_cv.py --only bayes --repeats 3 --methods LGS-MV --origins May > "$log\v2w1_lgs_may.log" 2> "$log\v2w1_lgs_may.err"
& $py s03_cv.py --only ablations > "$log\v2w1_abl.log" 2> "$log\v2w1_abl.err"
& $py s03_cv.py --only lobo > "$log\v2w1_lobo.log" 2> "$log\v2w1_lobo.err"
"done" | Out-File "$log\v2w1.done"
