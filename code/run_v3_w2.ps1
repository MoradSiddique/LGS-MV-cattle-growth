# v3 worker 2: B5 + LGS-MV April -> 2-month horizon -> full-data fit -> simulation. Resumable.
$py = "..\.venv\Scripts\python.exe"; $log = "..\outputs\logs"; $env:PYTHONIOENCODING = "utf-8"
& $py s03_cv.py --only bayes --repeats 3 --methods "B5 Bayes, no images" LGS-MV --origins April > "$log\v3w2_apr.log" 2> "$log\v3w2_apr.err"
& $py s03_cv.py --only bayes --repeats 3 --methods "B5 Bayes, no images" LGS-MV --origins Apr2m > "$log\v3w2_apr2m.log" 2> "$log\v3w2_apr2m.err"
& $py s04_full_fit.py --force > "$log\v3w2_full.log" 2> "$log\v3w2_full.err"
& $py s05_simulation.py --force > "$log\v3w2_sim.log" 2> "$log\v3w2_sim.err"
"done" | Out-File "$log\v3w2.done"
