$py = "d:\AI_Unlearning_Project\venv\Scripts\python.exe"
$root = "E:\AI_Unlearning_Project\experiments\stage11c_full_validation"
$scripts = Join-Path $root "scripts"
$logs = Join-Path $root "logs"
$env:TEMP = Join-Path $root "temp"
$env:TMP = Join-Path $root "temp"

foreach ($sd in @(42, 123, 456)) {
    Write-Host "[Stage 11C] Training C1 seed=$sd (150 steps)..."
    $p1 = Start-Process -FilePath $py -ArgumentList "-u `"$scripts\run_stage11c_train.py`" --seed $sd" -RedirectStandardOutput (Join-Path $logs "c1_seed${sd}_train_stdout.log") -RedirectStandardError (Join-Path $logs "c1_seed${sd}_train_stderr.log") -NoNewWindow -Wait -PassThru
    if ($p1.ExitCode -ne 0) { Write-Error "Train failed on seed=$sd"; exit $p1.ExitCode }

    Write-Host "[Stage 11C] Evaluating C1 seed=$sd (TOFU + MMLU + GenStability)..."
    $p2 = Start-Process -FilePath $py -ArgumentList "-u `"$scripts\eval_stage11c.py`" --seed $sd" -RedirectStandardOutput (Join-Path $logs "c1_seed${sd}_eval_stdout.log") -RedirectStandardError (Join-Path $logs "c1_seed${sd}_eval_stderr.log") -NoNewWindow -Wait -PassThru
    if ($p2.ExitCode -ne 0) { Write-Error "Eval failed on seed=$sd"; exit $p2.ExitCode }
}

$freeE = [math]::Round((Get-PSDrive E).Free / 1GB, 2)
Write-Host "[Stage 11C] ALL 3 SEEDS COMPLETE! E: free space = $freeE GB"
