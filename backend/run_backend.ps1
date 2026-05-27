param(
    [int]$Port = 8765,
    [switch]$DirectML,
    [switch]$AllowCpu
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root ".venv-upscale"
$Python = Join-Path $Venv "Scripts\python.exe"

if (!(Test-Path $Python)) {
    python -m venv $Venv
}

& $Python -m pip install --upgrade pip
if ($DirectML) {
    & $Python -m pip install -r (Join-Path $PSScriptRoot "requirements-directml.txt")
} else {
    & $Python -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
}

if ($AllowCpu) {
    $env:ALLOW_CPU_UPSCALE = "1"
}

& $Python -m uvicorn backend.upscale_server:app --host 127.0.0.1 --port $Port
