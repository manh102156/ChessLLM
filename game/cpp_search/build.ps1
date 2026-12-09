$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Src = Join-Path $ScriptDir "search_core.cpp"
$Out = Join-Path $ScriptDir "search_core.dll"

Write-Host "Dang bien dich $Src -> $Out ..." -ForegroundColor Cyan
& g++ -O3 -std=c++17 -Wall -Wextra -shared -static-libgcc -static-libstdc++ -static "$Src" -o "$Out"

if ($LASTEXITCODE -ne 0) {
    Write-Error "Bien dich that bai (exit code $LASTEXITCODE)."
    exit $LASTEXITCODE
}

Write-Host "Bien dich thanh cong: $Out" -ForegroundColor Green
