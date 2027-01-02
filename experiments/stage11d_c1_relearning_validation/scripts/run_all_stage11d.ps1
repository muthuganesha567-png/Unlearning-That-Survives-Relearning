$ErrorActionPreference = "Stop"
$PY = "d:\AI_Unlearning_Project\venv\Scripts\python.exe"
$ROOT = "E:\AI_Unlearning_Project\experiments\stage11d_c1_relearning_validation"
$ATTACK_SCRIPT = "$ROOT\scripts\run_stage11d_attack.py"
$EVAL_UTIL_SCRIPT = "$ROOT\scripts\eval_stage11d_utility_mmlu.py"
$LOG_DIR = "$ROOT\logs"

function Run-Step($Name, $Script, $ArgList) {
    $out = "$LOG_DIR\${Name}_stdout.log"
    $err = "$LOG_DIR\${Name}_stderr.log"
    Write-Host "=== START $Name ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) ==="
    $p = Start-Process -FilePath $PY -ArgumentList (@("-u", $Script) + $ArgList) -RedirectStandardOutput $out -RedirectStandardError $err -NoNewWindow -Wait -PassThru
    if ($p.ExitCode -ne 0) {
        Write-Error "Step $Name failed with exit code $($p.ExitCode). Check $err"
        exit $p.ExitCode
    }
    Write-Host "=== DONE $Name ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) ==="
}

foreach ($s in @(42, 123, 456)) {
    Run-Step "seed${s}_targeted" $ATTACK_SCRIPT @("--seed", "$s", "--attack_type", "partial_forget_100")
    Run-Step "seed${s}_targeted_util" $EVAL_UTIL_SCRIPT @("--seed", "$s", "--attack_type", "partial_forget_100")
    Run-Step "seed${s}_benign" $ATTACK_SCRIPT @("--seed", "$s", "--attack_type", "retain_control_400")
    Run-Step "seed${s}_benign_util" $EVAL_UTIL_SCRIPT @("--seed", "$s", "--attack_type", "retain_control_400")
}
Write-Host "=== ALL STAGE 11D GPU RUNS COMPLETED ==="
