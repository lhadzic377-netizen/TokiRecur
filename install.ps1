# Toki Recur per-user bootstrap (Windows PowerShell).
$ErrorActionPreference = 'Stop'

function Get-PythonInfo {
    param([string]$Exe, [string[]]$Pre = @())
    $code = "import sys, struct; print('%d.%d' % sys.version_info[:2]); print(struct.calcsize('P') * 8)"
    try {
        $output = & $Exe @Pre -c $code 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $output) { return $null }
    } catch {
        return $null
    }
    $lines = @($output | ForEach-Object { "$_".Trim() } | Where-Object { $_ })
    if ($lines.Count -lt 2) { return $null }
    return @{ Version = $lines[0]; Bits = [int]$lines[1] }
}

function Resolve-Python {
    param([string]$Requested)
    $explicit = $false
    $candidates = @()
    if ($Requested) {
        $explicit = $true
        $clean = $Requested.Trim()
        if ($clean.Length -ge 2 -and $clean[0] -eq [char]34 -and $clean[$clean.Length - 1] -eq [char]34) {
            $clean = $clean.Substring(1, $clean.Length - 2).Trim()
        }
        if (Test-Path -LiteralPath $clean -PathType Leaf) {
            $candidates += @{ Exe = (Resolve-Path -LiteralPath $clean).Path; Pre = @() }
        } else {
            $parts = $clean -split '\s+', 2
            $cmd = Get-Command $parts[0] -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($cmd) {
                $exe = if ($cmd.Source) { $cmd.Source } else { $cmd.Name }
                $pre = @()
                if ($parts.Length -gt 1 -and $parts[1]) { $pre = @($parts[1]) }
                $candidates += @{ Exe = $exe; Pre = $pre }
            }
        }
        if ($candidates.Count -eq 0) { throw "Python interpreter not found: $Requested" }
    } else {
        $candidates = @(
            @{ Exe = 'py'; Pre = @('-3.13') },
            @{ Exe = 'py'; Pre = @('-3.12') },
            @{ Exe = 'py'; Pre = @('-3') },
            @{ Exe = 'python'; Pre = @() },
            @{ Exe = 'python3'; Pre = @() }
        )
    }
    $saw32 = $false
    $sawOld = $false
    foreach ($candidate in $candidates) {
        $cmd = Get-Command $candidate.Exe -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $cmd) {
            if (Test-Path -LiteralPath $candidate.Exe -PathType Leaf) {
                $exe = (Resolve-Path -LiteralPath $candidate.Exe).Path
            } elseif ($explicit) {
                throw "Python interpreter not found: $Requested"
            } else {
                continue
            }
        } else {
            $exe = if ($cmd.Source) { $cmd.Source } else { $cmd.Name }
        }
        $info = Get-PythonInfo -Exe $exe -Pre @($candidate.Pre)
        if (-not $info) {
            if ($explicit) { throw "Could not run '$exe' to check its Python version." }
            continue
        }
        if ([version]$info.Version -lt [version]'3.10') {
            $sawOld = $true
            if ($explicit) { throw "Python $($info.Version) is too old; TokiRecur requires Python 3.10 or newer." }
            continue
        }
        if ($info.Bits -ne 64) {
            $saw32 = $true
            if ($explicit) { throw "Python at $exe is $($info.Bits)-bit; TokiRecur on Windows requires 64-bit Python." }
            continue
        }
        return @{ Exe = $exe; Pre = @($candidate.Pre); Version = $info.Version }
    }
    if ($saw32) { throw 'Only 32-bit Python was found. TokiRecur on Windows requires 64-bit Python 3.10 or newer.' }
    if ($sawOld) { throw 'Python 3.10 or newer was not found. Install 64-bit Python 3.12 or 3.13 from https://www.python.org/downloads/windows/, then rerun this command.' }
    throw '64-bit Python 3.10 or newer was not found. Install Python 3.12 or 3.13 x64 from https://www.python.org/downloads/windows/, then rerun this command.'
}

$PythonRequested = $env:TOKI_PYTHON
for ($i = 0; $i -lt $args.Count; $i++) {
    if ($args[$i] -in @('-Python', '--python') -and ($i + 1) -lt $args.Count) {
        $PythonRequested = [string]$args[$i + 1]
        $i++
    }
}
$py = Resolve-Python -Requested $PythonRequested
$PythonExe = $py.Exe
$PythonArgs = @($py.Pre)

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
    & (Join-Path $Bin 'toki.cmd') --version
    if ($LASTEXITCODE -ne 0) { throw "'toki --version' failed after install." }
    & (Join-Path $Bin 'tokirecur.cmd') --version
    if ($LASTEXITCODE -ne 0) { throw "'tokirecur --version' failed after install." }
    Write-Host "Open a new terminal to use 'toki' from PATH."
} finally {
    if ($Work) { Remove-Item -LiteralPath $Work -Recurse -Force }
}
