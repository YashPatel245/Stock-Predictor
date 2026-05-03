# Build dist/stock-predictor.zip with source + docs only (no charts, no secrets).
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$dist = Join-Path $root "dist"
if (-not (Test-Path $dist)) {
    New-Item -ItemType Directory -Path $dist | Out-Null
}
$zip = Join-Path $dist "stock-predictor.zip"
$files = @(
    "predict.py",
    "alpaca_exec.py",
    "requirements.txt",
    ".gitignore",
    "README.md",
    "LICENSE",
    "export.ps1"
)
$paths = @()
foreach ($f in $files) {
    $p = Join-Path $root $f
    if (-not (Test-Path -LiteralPath $p)) {
        throw "Missing required file: $p"
    }
    $paths += $p
}
if (Test-Path -LiteralPath $zip) {
    Remove-Item -LiteralPath $zip -Force
}
Compress-Archive -LiteralPath $paths -DestinationPath $zip -CompressionLevel Optimal
Write-Host "Created: $zip"
