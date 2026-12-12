# Tworzy od zera środowisko venv_uni: PyTorch dla NVIDIA (CUDA) i Intel Arc (XPU) w jednym środowisku.
#
# PyTorch nie ma jednej wersji dla CUDA i XPU, więc:
#   * venv_uni\Lib\site-packages  - torch 2.14.1+cu130 (CUDA 13.0 + CPU) - wersja domyślna,
#   * venv_uni\torch_xpu          - torch 2.14.1+xpu (Intel Arc), ładowany przez babyllama.backend.
#
# Użycie:   .\instaluj_venv_uni.ps1            (cu130 - wymaga sterownika NVIDIA 580 lub nowszego)
#           .\instaluj_venv_uni.ps1 -Cuda cu128 (starszy sterownik; wtedy torch 2.11.0 dla obu wersji)
#           .\instaluj_venv_uni.ps1 -Python C:\sciezka\do\python.exe   (konkretny Python 3.11)
param(
    [ValidateSet("cu130", "cu128")] [string]$Cuda = "cu130",
    [string]$Python = ""
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Python 3.11: podany parametrem, albo z launchera `py -3.11`, albo `python` z PATH.
if (-not $Python) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $Python = (& py -3.11 -c "import sys; print(sys.executable)" 2>$null)
    }
    if (-not $Python -and (Get-Command python -ErrorAction SilentlyContinue)) {
        $Python = (Get-Command python).Source
    }
    if (-not $Python) { throw "Nie znaleziono Pythona 3.11. Zainstaluj go z python.org albo podaj -Python <ścieżka>." }
}
$ver = & $Python -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"
if ($ver -ne "3.11") { Write-Host "Uwaga: Python $ver - projekt był testowany na 3.11." -ForegroundColor Yellow }

$torchVersion = if ($Cuda -eq "cu130") { "2.14.1" } else { "2.11.0" }
$venv = Join-Path $PSScriptRoot "venv_uni"
$py = Join-Path $venv "Scripts\python.exe"
$xpuDir = Join-Path $venv "torch_xpu"

function Invoke-Pip([string[]]$PipArgs) {
    & $py -m pip @PipArgs
    if ($LASTEXITCODE -ne 0) { throw "pip zakończył się błędem: pip $($PipArgs -join ' ')" }
}

if (Test-Path $venv) {
    throw "Katalog $venv już istnieje. Usuń go ręcznie, jeśli chcesz zbudować środowisko od nowa."
}

Write-Host "1/6 Tworzę środowisko ($Python)" -ForegroundColor Cyan
& $Python -m venv $venv
Invoke-Pip @("install", "-q", "--upgrade", "pip")

Write-Host "2/6 PyTorch $torchVersion dla CUDA ($Cuda)" -ForegroundColor Cyan
Invoke-Pip @("install", "-q", "torch==$torchVersion", "--index-url", "https://download.pytorch.org/whl/$Cuda")

Write-Host "3/6 PyTorch $torchVersion dla Intel Arc (XPU) -> venv_uni\torch_xpu" -ForegroundColor Cyan
Invoke-Pip @("install", "-q", "torch==$torchVersion", "--no-deps", "--target", $xpuDir,
             "--index-url", "https://download.pytorch.org/whl/xpu")
# Zależności wersji XPU: biblioteki oneAPI (DLL) do głównego środowiska, triton-xpu obok torch XPU.
$meta = Get-ChildItem $xpuDir -Filter "torch-*.dist-info" -Directory | Select-Object -First 1
$intelDeps = Get-Content (Join-Path $meta.FullName "METADATA") |
    Where-Object { $_ -match "^Requires-Dist: ([A-Za-z0-9_.-]+==[0-9.]+)\s*$" } |
    ForEach-Object { $Matches[1] }
$triton = Get-Content (Join-Path $meta.FullName "METADATA") |
    Where-Object { $_ -match "^Requires-Dist: (triton-xpu[^;]*)" } | ForEach-Object { $Matches[1].Trim() }
Invoke-Pip (@("install", "-q") + $intelDeps)
if ($triton) {
    Invoke-Pip @("install", "-q", $triton, "--no-deps", "--target", $xpuDir,
                 "--index-url", "https://download.pytorch.org/whl/xpu")
}

Write-Host "4/6 Pozostałe pakiety (torch zablokowany na wersji CUDA)" -ForegroundColor Cyan
Set-Content -Encoding utf8 (Join-Path $PSScriptRoot "constraints_uni.txt") "torch==$torchVersion+$Cuda"
Invoke-Pip @("install", "-q", "-r", "requirements_uni.txt", "-c", "constraints_uni.txt",
             "--extra-index-url", "https://download.pytorch.org/whl/$Cuda")

Write-Host "5/6 Kernel Jupyter 'venv_uni'" -ForegroundColor Cyan
& $py -m ipykernel install --user --name venv_uni --display-name "venv_uni (Python 3.11)" | Out-Null

Write-Host "6/6 Sprawdzenie" -ForegroundColor Cyan
& $py -m pip check
& $py -m babyllama --probe-only
Write-Host "`nGotowe. Aktywacja: .\aktywuj_venv_uni.ps1" -ForegroundColor Green
