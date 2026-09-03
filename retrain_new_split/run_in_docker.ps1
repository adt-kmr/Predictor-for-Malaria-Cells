# Build the training image and run a script inside it, with the repo bind-mounted.
#
#   .\run_in_docker.ps1                             # train, then evaluate
#   .\run_in_docker.ps1 -Script train_cnn_v1.py
#   .\run_in_docker.ps1 -Script evaluate_cnn_v1.py
#   .\run_in_docker.ps1 -Script splits_loader.py    # quick sanity check, ~10 seconds
#
# Docker Desktop must be running.
#
# Redirection and tee happen INSIDE the container, not in PowerShell. Windows PowerShell
# 5.1 wraps every stderr line from a native executable in a NativeCommandError record, so
# `docker run ... 2>&1 | Tee-Object` turns TensorFlow's harmless startup warnings into
# terminating errors and kills the run seconds after it starts -- while leaving the
# container itself alive and training into a void, because docker run is only a client.
# Doing `2>&1 | tee` in bash means PowerShell sees a single ordinary stdout stream.
#
# For the same reason $ErrorActionPreference stays at Continue and exit codes are checked
# explicitly via $LASTEXITCODE.

param(
    [string]$Script = "",
    [string]$Image  = "malaria-retrain:tf2.17.1",
    # Skip the ~13-minute learning-rate probe by reusing a previous run's result. Only
    # applied to train_cnn_v1.py, and only honoured there if the recorded configuration
    # matches exactly; see cached_lr_search() in that script.
    [switch]$ReuseLrSearch
)

$ErrorActionPreference = "Continue"
$Here = $PSScriptRoot
$Root = Split-Path -Parent $Here

& docker version --format '{{.Server.Version}}' | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Error "Docker daemon not reachable. Start Docker Desktop, wait for 'Engine running', then re-run."
    exit 1
}

Write-Host "[build] $Image" -ForegroundColor Cyan
& docker build -t $Image $Here
if ($LASTEXITCODE -ne 0) { Write-Error "docker build failed"; exit 1 }

# One script, or the default train -> evaluate chain.
$scripts = if ($Script) { @($Script) } else { @("train_cnn_v1.py", "evaluate_cnn_v1.py") }

foreach ($s in $scripts) {
    $base = [System.IO.Path]::GetFileNameWithoutExtension($s)
    $name = "malaria-$base"
    Write-Host "`n[run] $s  (log -> reports\${base}_log.txt)" -ForegroundColor Cyan

    $argstr = if ($ReuseLrSearch -and $s -eq "train_cnn_v1.py") { " --reuse-lr-search" } else { "" }

    # pipefail so a Python crash is not masked by tee's exit code 0.
    $inner = "set -o pipefail; python $s$argstr 2>&1 | tee reports/${base}_log.txt"

    # The repo mounts at /work, so cell_images, src/ and the split JSON resolve the same
    # way they do on the host. PYTHONUNBUFFERED keeps the log live during the long
    # training run instead of arriving in blocks at the end.
    & docker run --rm --name $name `
        -v "${Root}:/work" `
        -e PYTHONUNBUFFERED=1 `
        -w /work/retrain_new_split `
        $Image bash -c $inner

    if ($LASTEXITCODE -ne 0) {
        Write-Error "$s failed (exit $LASTEXITCODE); see reports\${base}_log.txt"
        exit 1
    }
}

Write-Host "`n[ok] finished" -ForegroundColor Green
