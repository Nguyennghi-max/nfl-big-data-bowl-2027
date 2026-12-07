param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$MainArgs
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "[1/3] Creating virtual environment (.venv)..." -ForegroundColor Cyan
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3 -m venv .venv
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        python -m venv .venv
    } else {
        Write-Error "Python 3.11+ not found. Please install Python 3.13 or use Docker."
        exit 1
    }
}

Write-Host "[2/3] Installing dependencies..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip --quiet
& $VenvPython -m pip install -r requirements.txt --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Host "Pinned requirements.txt failed on this Python version; falling back to packaging/requirements-portable.txt..." -ForegroundColor Yellow
    & $VenvPython -m pip install -r packaging/requirements-portable.txt
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Dependency installation failed."
        exit 1
    }
}

Write-Host "[3/3] Verifying environment and running main.py..." -ForegroundColor Cyan
& $VenvPython packaging/verify_env.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $VenvPython main.py @MainArgs
exit $LASTEXITCODE
