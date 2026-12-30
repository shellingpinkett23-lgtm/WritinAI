# Pass arguments unchanged. With no arguments start the local annotation UI.
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Run install.ps1 first.'
}
$entry = Join-Path $PSScriptRoot 'app.py'
if ($args.Count -eq 0) {
    if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'dataset\strokes.jsonl.gz')) {
        & $python -X utf8 $entry annotate
    } else {
        & $python -X utf8 $entry annotate --demo
    }
} else {
    & $python -X utf8 $entry @args
}
if ($LASTEXITCODE -ne 0) { throw 'Command failed. See the message above.' }
