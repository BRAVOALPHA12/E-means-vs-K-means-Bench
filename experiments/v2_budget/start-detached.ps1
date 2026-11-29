param(
    [string]$ResultsDirectory = '',
    [ValidateSet('full','smoke')][string]$Profile = 'full',
    [string]$Dataset = 'all', [string]$Precision = 'all', [string]$Python = 'python'
)
$workspaceRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
& (Join-Path $workspaceRoot 'scripts\reproduce.ps1') -Experiment budget -Stage all -Profile $Profile -Dataset $Dataset -Precision $Precision -ResultsDirectory $ResultsDirectory -Python $Python -Detached
exit $LASTEXITCODE
