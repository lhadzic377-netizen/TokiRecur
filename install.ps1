# Toki Recur per-user bootstrap (Windows PowerShell).
$ErrorActionPreference = 'Stop'
$PythonExe = $null
$PythonArgs = @()
foreach ($candidate in @('py', 'python', 'python3')) {
    if (-not (Get-Command $candidate -ErrorAction SilentlyContinue)) { continue }
    $argsForCandidate = @()
    if ($candidate -eq 'py') { $argsForCandidate = @('-3') }
    try {
        & $candidate @argsForCandidate -c 'import sys, venv; sys.exit(sys.version_info < (3, 10))' 2>$null
        if ($LASTEXITCODE -eq 0) {
            $PythonExe = $candidate
            $PythonArgs = $argsForCandidate
            break
        }
    } catch { continue }
}
if (-not $PythonExe) { throw 'Install Python 3.10+ from https://www.python.org/downloads/windows/, then rerun this command.' }
$Checkout = $null
if ($PSScriptRoot) {
    if (Test-Path (Join-Path $PSScriptRoot 'scripts\install-user.py')) { $Checkout = $PSScriptRoot }
    elseif (Test-Path (Join-Path $PSScriptRoot 'install-user.py')) { $Checkout = Split-Path -Parent $PSScriptRoot }
}
$Work = $null
try {
    if (-not $Checkout) {
        $Ref = $env:TOKI_INSTALL_REF
        if (-not $Ref) { $Ref = 'main' }
        if ($Ref -notmatch '\A[a-zA-Z0-9._/-]+\z') { throw 'Invalid TOKI_INSTALL_REF' }
        $Work = Join-Path ([IO.Path]::GetTempPath()) ('toki-' + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $Work | Out-Null
        $Archive = Join-Path $Work 'source.zip'
        Invoke-WebRequest -UseBasicParsing -Uri "https://codeload.github.com/lhadzic377-netizen/TokiRecur/zip/$Ref" -OutFile $Archive
        Expand-Archive -LiteralPath $Archive -DestinationPath $Work
        $Checkout = (Get-ChildItem -LiteralPath $Work -Directory | Select-Object -First 1).FullName
    }
    & $PythonExe @PythonArgs (Join-Path $Checkout 'scripts\install-user.py') $Checkout
    if ($LASTEXITCODE -ne 0) { throw "Toki Recur installer exited with code $LASTEXITCODE." }
    $Base = $env:TOKI_BASE
    if (-not $Base) { $Base = $env:TOKI_VENV_DIR }
    if (-not $Base) { $Base = Join-Path $env:LOCALAPPDATA 'tokirecur' }
    $Bin = (Get-Item -LiteralPath (Join-Path $Base 'bin')).FullName
    if (($env:Path -split ';') -notcontains $Bin) { $env:Path = "$Bin;$env:Path" }
} finally {
    if ($Work) { Remove-Item -LiteralPath $Work -Recurse -Force }
}
