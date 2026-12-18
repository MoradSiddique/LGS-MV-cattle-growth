# Stops each LGS-MV CV worker once 3 repeats (15 folds) are checkpointed, then finalises the result
# file with --repeats 3 (which reads the checkpoint and only writes the final csv).
param([string]$Origin)
$py = "..\.venv\Scripts\python.exe"
$part = "..\outputs\cv\${Origin}__kfold__LGS_MV.partial.csv"
while ($true) {
    if (Test-Path $part) {
        $n = (Import-Csv $part | ForEach-Object { "$($_.repeat)-$($_.fold)" } | Sort-Object -Unique | Measure-Object).Count
        if ($n -ge 15) { break }
    }
    if (Test-Path "..\outputs\cv\${Origin}__kfold__LGS_MV.csv") { exit }
    Start-Sleep 60
}
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "methods LGS-MV --origins $Origin" -and $_.CommandLine -notmatch "repeats 3" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep 5
# keep only repeats 0-2 in the checkpoint (a 4th-repeat fold may have been written meanwhile)
$rows = Import-Csv $part | Where-Object { [int]$_.repeat -lt 3 }
$rows | Export-Csv $part -NoTypeInformation
& $py s03_cv.py --only bayes --repeats 3 --methods LGS-MV --origins $Origin > "..\outputs\logs\lgsmv_$Origin.final.log" 2>&1
