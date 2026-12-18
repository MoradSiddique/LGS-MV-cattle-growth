# Second worker chain: ablations -> leave-one-breed-group-out -> full-data fit -> simulation.
# Every step is resumable (cached per method / per fold), so this script can simply be re-run.
$py = "..\.venv\Scripts\python.exe"
$log = "..\outputs\logs"
& $py s03_cv.py --only bayes --repeats 5 --methods "B4 Brody NLME" > "$log\chain_b4.log" 2> "$log\chain_b4.err"
& $py s03_cv.py --only ablations  > "$log\chain_ablations.log" 2> "$log\chain_ablations.err"
& $py s03_cv.py --only lobo        > "$log\chain_lobo.log"      2> "$log\chain_lobo.err"
& $py s04_full_fit.py              > "$log\chain_fullfit.log"   2> "$log\chain_fullfit.err"
& $py s05_simulation.py            > "$log\chain_sim.log"       2> "$log\chain_sim.err"
"done" | Out-File "$log\chain_b.done"
