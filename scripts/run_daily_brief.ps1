param(
    [switch]$Publish
)

# Daily automated verification + daylight forecast runner for ThermalForecast
$ErrorActionPreference = "Continue"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Log = Join-Path $RepoRoot "outputs\daily_run.log"
New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "outputs") | Out-Null

$Stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
"=== [$Stamp] ThermalForecast Daily Run ===" | Tee-Object -FilePath $Log -Append

& $Py -m thermal_forecast.cli 2>&1 | Tee-Object -FilePath $Log -Append
& $Py -m thermal_forecast.cli --forecast 2>&1 | Tee-Object -FilePath $Log -Append

if ($Publish) {
    & (Join-Path $PSScriptRoot "publish_map.ps1") -Target local 2>&1 | Tee-Object -FilePath $Log -Append
}
