param(
    [ValidateSet("local", "cloudflare")]
    [string]$Target = "local",
    [string]$ProjectName = "ennuste-dronehinaus-eu"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Src = Join-Path $RepoRoot "outputs\thermal_map.html"
$SiteDir = Join-Path $RepoRoot "site"
$Dst = Join-Path $SiteDir "index.html"

if (-not (Test-Path $Src)) {
    throw "Missing $Src. Run 'python -m thermal_forecast.cli --forecast' first."
}

New-Item -ItemType Directory -Force -Path $SiteDir | Out-Null
Copy-Item -Path $Src -Destination $Dst -Force
Write-Host "Staged mobile-ready thermal map -> $Dst ($(([math]::Round((Get-Item $Dst).Length / 1KB))) KB)"

if ($Target -eq "cloudflare") {
    Write-Host "Deploying to Cloudflare Pages project '$ProjectName'..."
    npx wrangler pages deploy $SiteDir --project-name $ProjectName
} else {
    Write-Host "Ready for any static host (GitHub Pages / Cloudflare Pages / Netlify)."
    Write-Host "To deploy to Cloudflare Pages: .\scripts\publish_map.ps1 -Target cloudflare -ProjectName $ProjectName"
}
