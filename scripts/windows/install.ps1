<#
.SYNOPSIS
    Install TokiRecur for the current Windows user from this folder.

.DESCRIPTION
    Creates a private virtual environment under
    %LOCALAPPDATA%\TokiRecur, installs the bundled wheel into it, writes
    `toki` and `tokirecur` commands into %LOCALAPPDATA%\TokiRecur\bin,
    and adds that folder to the front of the user PATH.

    No administrator rights are needed. The registry PATH value keeps its
    original type (REG_SZ or REG_EXPAND_SZ), and existing quotes/duplicates
    are normalized. A 64-bit Python 3.10+ is required.

.PARAMETER Python
    Optional Python launcher or full path, e.g. "py -3.12" or
    "C:\Program Files\Python312\python.exe". Paths with spaces are accepted.

.PARAMETER InstallDir
    Where to install. Default: %LOCALAPPDATA%\TokiRecur

.PARAMETER Wheelhouse
    Folder with dependency wheels for an offline install. When a
    `wheelhouse` folder sits next to this script it is used automatically.

.PARAMETER Online
    Ignore a bundled `wheelhouse` folder and fetch dependencies from PyPI.

.PARAMETER NoPath
    Do not add the bin folder to the user PATH.

.PARAMETER NoDoctor
    Do not run `toki doctor` at the end.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\install.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\install.ps1 -Python "C:\Program Files\Python312\python.exe" -NoDoctor
#>
[CmdletBinding()]
param(
    [string]$Python = "",
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "TokiRecur"),
    [string]$Wheelhouse = "",
    [switch]$Online,
    [switch]$NoPath,
    [switch]$NoDoctor
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Get-PythonVersionInfo {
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

function Find-Python {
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
        if ($candidates.Count -eq 0) {
            throw "Python interpreter not found: $Requested"
        }
    } else {
        $candidates = @(
            @{ Exe = "py"; Pre = @("-3.13") },
            @{ Exe = "py"; Pre = @("-3.12") },
            @{ Exe = "py"; Pre = @("-3.11") },
            @{ Exe = "py"; Pre = @("-3.10") },
            @{ Exe = "py"; Pre = @("-3") },
            @{ Exe = "python"; Pre = @() },
            @{ Exe = "python3"; Pre = @() }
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
        $info = Get-PythonVersionInfo -Exe $exe -Pre @($candidate.Pre)
        if (-not $info) {
            if ($explicit) {
                throw "Could not run '$exe' to check its Python version."
            }
            continue
        }
        if ([version]$info.Version -lt [version]"3.10") {
            $sawOld = $true
            if ($explicit) {
                throw "Python $($info.Version) is too old; TokiRecur requires Python 3.10 or newer."
            }
            continue
        }
        if ($info.Bits -ne 64) {
            $saw32 = $true
            if ($explicit) {
                throw "Python at $exe is $($info.Bits)-bit; TokiRecur on Windows requires 64-bit Python."
            }
            continue
        }
        return @{ Exe = $exe; Pre = @($candidate.Pre); Version = $info.Version; Bits = $info.Bits }
    }
    if ($saw32) {
        throw "Only 32-bit Python was found. TokiRecur on Windows requires 64-bit Python 3.10 or newer."
    }
    if ($sawOld) {
        throw "Python 3.10 or newer was not found. Install 64-bit Python 3.12 or 3.13 from https://www.python.org/downloads/windows/ and run this script again."
    }
    throw "64-bit Python 3.10 or newer was not found. Install Python 3.12 or 3.13 x64 from https://www.python.org/downloads/windows/ and run this script again."
}

function Get-WheelParts {
    param([System.IO.FileInfo]$File)
    $base = $File.Name.Substring(0, $File.Name.Length - 4)
    $parts = $base -split '-'
    if ($parts.Length -lt 5) { return $null }
    return @{
        Python = $parts[-3]
        Abi = $parts[-2]
        Platform = $parts[-1]
    }
}

function Get-NormalizedPathKey {
    param([string]$Entry)
    $trimmed = $Entry.Trim().Trim([char]34).Trim()
    if (-not $trimmed) { return "" }
    try {
        $expanded = [Environment]::ExpandEnvironmentVariables($trimmed)
        return [IO.Path]::GetFullPath($expanded).TrimEnd('\').ToLowerInvariant()
    } catch {
        return $trimmed.ToLowerInvariant()
    }
}

function Get-UserPathInfo {
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $false)
    if (-not $key) {
        return @{ Exists = $false; Value = ""; Kind = [Microsoft.Win32.RegistryValueKind]::ExpandString }
    }
    try {
        if ($key.GetValueNames() -contains 'Path') {
            $value = $key.GetValue('Path', $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
            $kind = $key.GetValueKind('Path')
            return @{ Exists = $true; Value = [string]$value; Kind = $kind }
        }
        return @{ Exists = $false; Value = ""; Kind = [Microsoft.Win32.RegistryValueKind]::ExpandString }
    } finally {
        $key.Close()
    }
}

function Get-MachinePathValue {
    $key = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey(
        'SYSTEM\CurrentControlSet\Control\Session Manager\Environment', $false)
    if (-not $key) { return "" }
    try {
        $value = $key.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
        return [string]$value
    } finally {
        $key.Close()
    }
}

function Install-UserPath {
    param([string]$BinDirectory)
    $targetKey = Get-NormalizedPathKey $BinDirectory
    $pathext = @(($env:PATHEXT -split ';') | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    if ($pathext.Count -eq 0) { $pathext = @('.COM', '.EXE', '.BAT', '.CMD') }

    foreach ($part in ((Get-MachinePathValue) -split ';')) {
        $clean = $part.Trim().Trim([char]34).Trim()
        if (-not $clean) { continue }
        if ((Get-NormalizedPathKey $clean) -eq $targetKey) { continue }
        $expanded = [Environment]::ExpandEnvironmentVariables($clean)
        foreach ($base in @('toki', 'tokirecur')) {
            foreach ($ext in $pathext) {
                $candidate = Join-Path $expanded ($base + $ext)
                if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                    throw "$base is shadowed by a machine PATH launcher at $candidate; user PATH cannot outrank machine PATH. Remove or replace that machine PATH entry as an administrator, then rerun."
                }
            }
        }
    }

    $info = Get-UserPathInfo
    $newParts = New-Object System.Collections.Generic.List[string]
    $seen = New-Object 'System.Collections.Generic.HashSet[string]'
    foreach ($item in ($info.Value -split ';')) {
        $clean = $item.Trim()
        if ($clean.Length -ge 2 -and $clean[0] -eq [char]34 -and $clean[$clean.Length - 1] -eq [char]34) {
            $clean = $clean.Substring(1, $clean.Length - 2).Trim()
        }
        if (-not $clean) { continue }
        $key = Get-NormalizedPathKey $clean
        if ($key -eq $targetKey) { continue }
        if (-not $seen.Add($key)) { continue }
        $newParts.Add($clean) | Out-Null
    }
    $newValue = (@($BinDirectory) + $newParts.ToArray()) -join ';'
    if ($info.Exists -and $newValue -eq $info.Value) {
        return @{ Changed = $false; Previous = $info }
    }

    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    if (-not $key) {
        $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
    }
    try {
        $kind = if ($info.Exists) { $info.Kind } else { [Microsoft.Win32.RegistryValueKind]::ExpandString }
        $key.SetValue('Path', $newValue, $kind)
    } finally {
        $key.Close()
    }
    return @{ Changed = $true; Previous = $info; NewValue = $newValue }
}

function Restore-UserPath {
    param($Previous)
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    if (-not $key) { return }
    try {
        if ($Previous.Exists) {
            $key.SetValue('Path', $Previous.Value, $Previous.Kind)
        } else {
            $key.DeleteValue('Path', $false)
        }
    } finally {
        $key.Close()
    }
}

function Write-AsciiFile {
    param([string]$Path, [string]$Content)
    [System.IO.File]::WriteAllText($Path, $Content, [System.Text.Encoding]::ASCII)
}

Write-Host "TokiRecur - Windows installer" -ForegroundColor Green
Write-Host "install folder: $InstallDir"

$py = Find-Python -Requested $Python
Write-Host "python: $($py.Exe) $($py.Pre -join ' ') (version $($py.Version), 64-bit)"

$venv = Join-Path $InstallDir "venv"
$bin = Join-Path $InstallDir "bin"

function Get-VenvPython([string]$Root) {
    $candidate = Join-Path $Root "Scripts\python.exe"
    if (Test-Path -LiteralPath $candidate) { return $candidate }
    $posix = Join-Path $Root "bin/python"
    if (Test-Path -LiteralPath $posix) { return $posix }
    return $candidate
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
New-Item -ItemType Directory -Force -Path $bin | Out-Null

$venvPython = Get-VenvPython $venv
if (Test-Path -LiteralPath $venvPython) {
    $venvInfo = Get-PythonVersionInfo -Exe $venvPython
    if (-not $venvInfo -or $venvInfo.Version -ne $py.Version -or $venvInfo.Bits -ne 64) {
        Write-Step "Recreating virtual environment for Python $($py.Version)"
        Remove-Item -LiteralPath $venv -Recurse -Force
        $venvPython = Get-VenvPython $venv
    }
}

if (-not (Test-Path -LiteralPath $venvPython)) {
    Write-Step "Creating virtual environment"
    $venvArgs = @()
    if ($py.Pre) { $venvArgs += @($py.Pre) }
    $venvArgs += @("-m", "venv", $venv)
    & $py.Exe @venvArgs
    if ($LASTEXITCODE -ne 0) { throw "python -m venv failed." }
    $venvPython = Get-VenvPython $venv
    if (-not (Test-Path -LiteralPath $venvPython)) { throw "The virtual environment was created but has no python." }
}

$wheel = Get-ChildItem -Path (Join-Path $PSScriptRoot "wheel") -Filter "tokirecur-*.whl" -ErrorAction SilentlyContinue |
    Select-Object -First 1
if (-not $wheel) { throw "No tokirecur wheel found in $(Join-Path $PSScriptRoot 'wheel')." }

if (-not $Wheelhouse -and -not $Online) {
    $localWheelhouse = Join-Path $PSScriptRoot "wheelhouse"
    if (Test-Path -LiteralPath $localWheelhouse) { $Wheelhouse = $localWheelhouse }
}

if ($Wheelhouse) {
    if (-not (Test-Path -LiteralPath $Wheelhouse -PathType Container)) {
        throw "Wheelhouse folder not found: $Wheelhouse"
    }
    $wheels = @(Get-ChildItem -LiteralPath $Wheelhouse -Filter *.whl)
    if ($wheels.Count -eq 0) { throw "No wheel files found in wheelhouse: $Wheelhouse" }
    $pyTag = "cp" + ($py.Version -replace '\.', '')
    $badPlatform = $null
    $badPython = $null
    foreach ($candidateWheel in $wheels) {
        $parts = Get-WheelParts -File $candidateWheel
        if (-not $parts) { continue }
        if ($parts.Platform -ne 'any' -and $parts.Platform -notmatch 'win_amd64') {
            if (-not $badPlatform) { $badPlatform = $candidateWheel.Name }
            continue
        }
        if ($parts.Abi -ne 'abi3' -and $parts.Python -match '^cp(\d+)$') {
            if ($parts.Python -ne $pyTag) {
                if (-not $badPython) { $badPython = $candidateWheel.Name }
            }
        }
    }
    if ($badPlatform) {
        throw "This wheelhouse is not for 64-bit Windows (win_amd64). First mismatch: $badPlatform. Build the offline package for 64-bit Windows, or run install.ps1 -Online."
    }
    if ($badPython) {
        throw "This wheelhouse does not match Python $($py.Version). Install a matching Python, or run install.ps1 -Online. First mismatch: $badPython"
    }
}

Write-Step "Installing TokiRecur"
if (-not $Wheelhouse) {
    & $venvPython -m pip install --upgrade pip --quiet
    if ($LASTEXITCODE -ne 0) { throw "pip could not be upgraded (is there network access?)." }
}

$pipArgs = @("-m", "pip", "install", "--force-reinstall", "--no-warn-script-location", $wheel.FullName)
if ($Wheelhouse) {
    Write-Host "offline wheelhouse: $Wheelhouse"
    $pipArgs += @("--no-index", "--find-links", $Wheelhouse)
}
& $venvPython @pipArgs
if ($LASTEXITCODE -ne 0) { throw "pip install failed. See the messages above." }

Write-Step "Writing the toki and tokirecur commands"
$cmdArgs = "-m tokirecur.cli"
$cmdBody = "@echo off`r`n" +
    "setlocal DisableDelayedExpansion`r`n" +
    "start `"`" /b /wait `"%~dp0..\venv\Scripts\python.exe`" $cmdArgs %*`r`n" +
    "exit /b %ERRORLEVEL%`r`n"

# Only .cmd wrappers are installed: PowerShell resolves a sibling .ps1
# first, and default client machines have a Restricted execution policy.
$wrapperFiles = @(
    @{ Path = (Join-Path $bin "toki.cmd"); Body = $cmdBody },
    @{ Path = (Join-Path $bin "tokirecur.cmd"); Body = $cmdBody }
)
# Older installers wrote .ps1 shims; remove them so an upgrade resolves to
# the .cmd launcher instead of a script the default policy blocks.
$staleWrappers = @(
    (Join-Path $bin "toki.ps1"),
    (Join-Path $bin "tokirecur.ps1")
)
$oldWrappers = @{}
foreach ($wrapper in $wrapperFiles) {
    if (Test-Path -LiteralPath $wrapper.Path) {
        $oldWrappers[$wrapper.Path] = [System.IO.File]::ReadAllBytes($wrapper.Path)
    } else {
        $oldWrappers[$wrapper.Path] = $null
    }
}
$oldStale = @{}
foreach ($stale in $staleWrappers) {
    if (Test-Path -LiteralPath $stale -PathType Leaf) {
        $oldStale[$stale] = [System.IO.File]::ReadAllBytes($stale)
    } else {
        $oldStale[$stale] = $null
    }
}
$pathChange = $null
try {
    foreach ($wrapper in $wrapperFiles) {
        Write-AsciiFile -Path $wrapper.Path -Content $wrapper.Body
    }
    foreach ($stale in $staleWrappers) {
        if (Test-Path -LiteralPath $stale -PathType Leaf) {
            Remove-Item -LiteralPath $stale -Force
        }
    }
    & (Join-Path $bin "toki.cmd") --version
    if ($LASTEXITCODE -ne 0) { throw "'toki --version' failed after writing the launcher." }
    & (Join-Path $bin "tokirecur.cmd") --version
    if ($LASTEXITCODE -ne 0) { throw "'tokirecur --version' failed after writing the launcher." }

    if (-not $NoPath) {
        $pathChange = Install-UserPath -BinDirectory $bin
        $infoAfter = Get-UserPathInfo
        $first = @($infoAfter.Value -split ';' | ForEach-Object { $_.Trim().Trim([char]34).Trim() } | Where-Object { $_ }) | Select-Object -First 1
        if (-not $first -or (Get-NormalizedPathKey $first) -ne (Get-NormalizedPathKey $bin)) {
            throw "User PATH verification failed after update."
        }
        if ($pathChange.Changed) {
            Write-Host "added $bin to the front of the user PATH - open a new terminal to use 'toki'"
        } else {
            Write-Host "$bin is already first on the user PATH - open a new terminal if your shell has an old PATH"
        }
        if (($env:Path -split ';') -notcontains $bin) {
            $env:Path = "$bin;$env:Path"
        }
    }
} catch {
    foreach ($wrapper in $wrapperFiles) {
        $previous = $oldWrappers[$wrapper.Path]
        if ($null -ne $previous) {
            [System.IO.File]::WriteAllBytes($wrapper.Path, $previous)
        } elseif (Test-Path -LiteralPath $wrapper.Path) {
            Remove-Item -LiteralPath $wrapper.Path -Force
        }
    }
    foreach ($stale in $staleWrappers) {
        $previous = $oldStale[$stale]
        if ($null -ne $previous) {
            [System.IO.File]::WriteAllBytes($stale, $previous)
        } elseif (Test-Path -LiteralPath $stale) {
            Remove-Item -LiteralPath $stale -Force
        }
    }
    if ($pathChange -and $pathChange.Changed) {
        Restore-UserPath -Previous $pathChange.Previous
    }
    throw
}

Write-Step "Verifying"
& $venvPython -m tokirecur.cli --version
if ($LASTEXITCODE -ne 0) { throw "The install finished but 'toki --version' failed." }

if (-not $NoDoctor) {
    Write-Step "Doctor"
    & $venvPython -m tokirecur.cli doctor
}

Write-Host ""
Write-Host "TokiRecur is installed." -ForegroundColor Green
Write-Host ""
Write-Host "Open a NEW terminal, then:"
Write-Host "  toki                          # full-screen launcher"
Write-Host "  tokirecur                     # alias for the same command"
Write-Host "  toki model install-llama      # fetch the llama-server build"
Write-Host "  toki model pull <repo> --name <name>"
Write-Host "  toki model use <name>"
Write-Host "  toki tui                      # chat"
Write-Host ""
Write-Host "No full-screen terminal? Set TOKI_CLI=1 for the plain menu,"
Write-Host "or install Windows Terminal (winget install Microsoft.WindowsTerminal)."
