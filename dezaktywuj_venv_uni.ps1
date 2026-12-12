# Dezaktywuje środowisko venv_uni w bieżącej sesji PowerShell.
# Użycie:  .\dezaktywuj_venv_uni.ps1

if (-not $env:VIRTUAL_ENV) {
    Write-Host "Żadne środowisko wirtualne nie jest aktywne." -ForegroundColor Yellow
    return
}

if (-not (Get-Command deactivate -ErrorAction SilentlyContinue)) {
    Write-Host "Brak polecenia deactivate - środowisko zostało aktywowane w innej sesji." -ForegroundColor Yellow
    return
}

$name = Split-Path $env:VIRTUAL_ENV -Leaf
deactivate
Remove-Item Env:BABYLLAMA_BACKEND -ErrorAction SilentlyContinue
Write-Host "Środowisko $name zostało dezaktywowane." -ForegroundColor Green
