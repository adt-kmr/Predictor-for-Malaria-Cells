# Build the `final/` pipeline image and run a script inside it, repo bind-mounted.
#
#   .\run.ps1                          # the whole pipeline, in order
#   .\run.ps1 -Script step2_evaluate.py
#   .\run.ps1 -Script common.py        # split sanity check, ~10 seconds
#   .\run.ps1 -BuildOnly
#
# Docker Desktop must be running.
#
# Redirection and tee happen INSIDE the container, not in PowerShell. Windows PowerShell
# 5.1 wraps every stderr line from a native executable in a NativeCommandError record, so
# `docker run ... 2>&1 | Tee-Object` turns TensorFlow's harmless startup warnings into
# terminating errors and kills the run seconds after it starts -- while leaving the
# container itself alive and working into a void, because `docker run` is only a client.
# Doing `2>&1 | tee` in bash means PowerShell sees a single ordinary stdout stream.
#
# For the same reason $ErrorActionPreference stays at Continue and exit codes are checked
# explicitly via $LASTEXITCODE.

param(
    [string]$Script = "",
    [string]$Image  = "malaria-final:tf2.17.1",
    [switch]$BuildOnly,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Continue"
$Here = $PSScriptRoot
$Root = Split-Path -Parent $Here

& docker version --format '{{.Server.Version}}' | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Error "Docker daemon not reachable. Start Docker Desktop, wait for 'Engine running', then re-run."
    exit 1
}

if (-not $SkipBuild) {
    Write-Host "[build] $Image" -ForegroundColor Cyan
    & docker build -t $Image $Here
    if ($LASTEXITCODE -ne 0) { Write-Error "docker build failed"; exit 1 }
}
if ($BuildOnly) { Write-Host "[ok] image built" -ForegroundColor Green; exit 0 }

# One script, or the full pipeline in dependency order. train_resnet50.py is deliberately
# NOT in the default chain: it is a 2-3 hour training run, and every other step only reads
# the model it produces.
$scripts = if ($Script) { @($Script) } else {
    @("check_format_strings.py",
      "step1_collect_models.py",
      "step2_evaluate.py",
      "step3_mcdropout.py",
      "step4_xai.py",
      "step5_tinyml.py",
      "step5b_int8_diagnosis.py",
      "step6_figures.py",
      "make_readme.py")
}

foreach ($s in $scripts) {
    $base = [System.IO.Path]::GetFileNameWithoutExtension($s)
    Write-Host "`n[run] $s  (log -> reports\${base}_log.txt)" -ForegroundColor Cyan

    # pipefail so a Python crash is not masked by tee's exit code 0.
    $inner = "set -o pipefail; python $s 2>&1 | tee reports/${base}_log.txt"

    # The repo mounts at /work so cell_images and the split JSON resolve exactly as they
    # do on the host. PYTHONUNBUFFERED keeps long runs live in the log rather than
    # arriving in blocks at the end.
    & docker run --rm --name "malaria-final-$base" `
        -v "${Root}:/work" `
        -e PYTHONUNBUFFERED=1 `
        -w /work/final `
        $Image bash -c $inner

    if ($LASTEXITCODE -ne 0) {
        Write-Error "$s failed (exit $LASTEXITCODE); see reports\${base}_log.txt"
        exit 1
    }
}

Write-Host "`n[ok] finished" -ForegroundColor Green
