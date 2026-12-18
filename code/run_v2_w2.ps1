# v2 worker 2: B5 May/April -> LGS-MV April -> 2-month horizon -> full-data fit -> simulation. Resumable.
$py = "..\.venv\Scripts\python.exe"; $log = "..\outputs\logs"
& $py s03_cv.py --only bayes --repeats 3 --methods "B5 Bayes, no images" --origins May April > "$log\v2w2_b5.log" 2> "$log\v2w2_b5.err"
& $py s03_cv.py --only bayes --repeats 3 --methods LGS-MV --origins April > "$log\v2w2_lgs_apr.log" 2> "$log\v2w2_lgs_apr.err"
& $py s03_cv.py --only bayes --repeats 3 --methods "B5 Bayes, no images" LGS-MV --origins Apr2m > "$log\v2w2_apr2m.log" 2> "$log\v2w2_apr2m.err"
& $py s04_full_fit.py --force > "$log\v2w2_full.log" 2> "$log\v2w2_full.err"
& $py s05_simulation.py --force > "$log\v2w2_sim.log" 2> "$log\v2w2_sim.err"
"done" | Out-File "$log\v2w2.done"
