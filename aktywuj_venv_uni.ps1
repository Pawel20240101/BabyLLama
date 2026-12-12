# Aktywuje środowisko venv_uni w bieżącej sesji PowerShell.
# Użycie (z katalogu projektu):  .\aktywuj_venv_uni.ps1
# Zakończenie pracy:              .\dezaktywuj_venv_uni.ps1   (albo polecenie: deactivate)

$venv = Join-Path $PSScriptRoot "venv_uni"
$activate = Join-Path $venv "Scripts\Activate.ps1"

if (-not (Test-Path $activate)) {
    Write-Host "Nie znaleziono środowiska: $venv" -ForegroundColor Red
    Write-Host "Utwórz je skryptem: .\instaluj_venv_uni.ps1" -ForegroundColor Yellow
    return
}

if ($env:VIRTUAL_ENV -and ((Resolve-Path $env:VIRTUAL_ENV).Path -eq (Resolve-Path $venv).Path)) {
    Write-Host "Środowisko venv_uni jest już aktywne." -ForegroundColor Yellow
    return
}

# Jeśli aktywne jest inne środowisko - najpierw je zamknij.
if ($env:VIRTUAL_ENV -and (Get-Command deactivate -ErrorAction SilentlyContinue)) {
    deactivate
}

& $activate
Set-Location $PSScriptRoot

Write-Host "Aktywne środowisko: venv_uni ($(python --version))" -ForegroundColor Green
Write-Host "PyTorch: CUDA (domyślnie) + Intel Arc XPU (venv_uni\torch_xpu)"
Write-Host "Test urządzeń:   python -m babyllama --probe-only"
Write-Host "Trening:         python -m babyllama            albo notebook BabyLLaMA.ipynb"
Write-Host "Jupyter:         jupyter lab"
