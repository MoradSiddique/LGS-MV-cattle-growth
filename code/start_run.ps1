# Resume the v3 re-run on any PC. Run from Code\code. Each worker skips folds that are already saved.
# Worker 1: ablations -> breed groups.  Worker 2: 2-month LGS-MV -> full-data fit -> simulation.
Start-Process powershell -ArgumentList "-ExecutionPolicy","Bypass","-NoExit","-File","run_v3_w1.ps1" -WorkingDirectory $PSScriptRoot
Start-Process powershell -ArgumentList "-ExecutionPolicy","Bypass","-NoExit","-File","run_v3_w2.ps1" -WorkingDirectory $PSScriptRoot
"Two worker windows started. Keep them open. Progress: ..\outputs\logs\cv_log.txt"
