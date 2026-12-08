# Compatibility entry point. Prefer install.ps1 for the user-facing command.
if ($PSScriptRoot -and (Test-Path (Join-Path $PSScriptRoot '..\install.ps1'))) {
    & (Join-Path $PSScriptRoot '..\install.ps1')
} else {
    & ([scriptblock]::Create((Invoke-RestMethod -ErrorAction Stop 'https://raw.githubusercontent.com/lhadzic377-netizen/TokiRecur/main/install.ps1')))
}
