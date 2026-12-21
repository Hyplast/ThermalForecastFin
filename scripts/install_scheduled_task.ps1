# Helper to register a daily 06:30 Windows Task Scheduler job (run manually when ready)
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Runner = Join-Path $RepoRoot "scripts\run_daily_brief.ps1"

$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$Runner`""
$Trigger = New-ScheduledTaskTrigger -Daily -At "06:30"
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries

Register-ScheduledTask `
    -TaskName "ThermalForecastDaily" `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Daily Jokioinen sounding/AWS bias logging and daylight thermal forecast map" `
    -Force

Write-Host "Registered scheduled task 'ThermalForecastDaily' at 06:30 daily."
Write-Host "To remove later: Unregister-ScheduledTask -TaskName 'ThermalForecastDaily' -Confirm:`$false"
