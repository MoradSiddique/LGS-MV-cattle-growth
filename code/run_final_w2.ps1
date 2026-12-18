# Worker 2 (final model): LGS-MV April -> 2-month horizon (B5, LGS-MV) -> full-data fit -> simulation. Resumable.
$py = "..\.venv\Scripts\python.exe"; $log = "..\outputs\logs"
& $py s03_cv.py --only bayes --repeats 3 --methods LGS-MV --origins April > "$log\w2_lgs_apr.log" 2> "$log\w2_lgs_apr.err"
& $py s03_cv.py --only bayes --repeats 3 --methods "B5 Bayes, no images" LGS-MV --origins Apr2m > "$log\w2_apr2m.log" 2> "$log\w2_apr2m.err"
& $py s04_full_fit.py --force > "$log\w2_full.log" 2> "$log\w2_full.err"
& $py s05_simulation.py > "$log\w2_sim.log" 2> "$log\w2_sim.err"
"done" | Out-File "$log\w2.done"
