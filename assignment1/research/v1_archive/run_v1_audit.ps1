$ErrorActionPreference = 'Stop'
$python = if ($env:GOMOKU_PYTHON) { $env:GOMOKU_PYTHON } else { 'python' }
$output = Join-Path $PSScriptRoot 'results\verification_v1_local.json'
if (Test-Path -LiteralPath $output) { throw 'Choose a fresh output filename; preserve old audit records.' }
Push-Location -LiteralPath $PSScriptRoot
try {
    & $python -B -S .\verify_results.py --output $output
} finally {
    Pop-Location
}
if ($LASTEXITCODE -ne 0) { throw 'Frozen v1 audit failed.' }
