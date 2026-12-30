param(
    [Parameter(Mandatory=$true)][ValidateSet(123, 456)][int]$Seed
)

$py = "d:\AI_Unlearning_Project\venv\Scripts\python.exe"
$root = "E:\AI_Unlearning_Project\experiments\stage10b_independent_seed_validation"
$scripts = Join-Path $root "scripts"
$logs = Join-Path $root "logs"
$env:TEMP = Join-Path $root "temp"
$env:TMP = Join-Path $root "temp"

function Run-Py($argList, $logBase) {
    $out = Join-Path $logs "${logBase}_stdout.log"
    $err = Join-Path $logs "${logBase}_stderr.log"
    $p = Start-Process -FilePath $py -ArgumentList $argList -RedirectStandardOutput $out -RedirectStandardError $err -NoNewWindow -Wait -PassThru
    if ($p.ExitCode -ne 0) {
        Write-Error "Failed: $logBase (exit=$($p.ExitCode))"
        exit $p.ExitCode
    }
}

foreach ($m in @("graddiff", "npo", "drtu_v3")) {
    Write-Host "[Seed $Seed] Unlearning: $m ..."
    Run-Py "-u `"$scripts\run_stage10b_unlearn.py`" --seed $Seed --method $m" "seed${Seed}_unlearn_${m}"

    Write-Host "[Seed $Seed] Initial TOFU+MMLU Eval: $m ..."
    Run-Py "-u `"$scripts\eval_stage10b_initial.py`" --seed $Seed --method $m" "seed${Seed}_initial_eval_${m}"
}

foreach ($atk in @("partial_forget_100", "retain_control_400")) {
    foreach ($m in @("original", "graddiff", "npo", "drtu_v3")) {
        Write-Host "[Seed $Seed] Relearning ($atk): $m ..."
        Run-Py "-u `"$scripts\run_stage10b_relearning.py`" --seed $Seed --model_name $m --attack_type $atk" "seed${Seed}_relearn_${atk}_${m}"
    }
}

$freeE = [math]::Round((Get-PSDrive E).Free / 1GB, 2)
Write-Host "[Seed $Seed] COMPLETE! E: free space = $freeE GB"
