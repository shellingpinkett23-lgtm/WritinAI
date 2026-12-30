# Windows PowerShell 5.1+ or PowerShell 7. No elevation or policy changes.
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $local = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $local -PathType Leaf) {
        & $local -X utf8 install.py
    } elseif (Get-Command py.exe -ErrorAction SilentlyContinue) {
        & py.exe -3.12 -X utf8 install.py
    } elseif (Get-Command python.exe -ErrorAction SilentlyContinue) {
        & python.exe -X utf8 install.py
    } else {
        throw 'Install CPython 3.12 x64 for this user, then run install.ps1 again.'
    }
    if ($LASTEXITCODE -ne 0) { throw 'Installation failed. Check messages above. CPython 3.12 x64 is required.' }
} finally {
    Pop-Location
}
