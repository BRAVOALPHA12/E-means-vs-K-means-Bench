param(
    [string]$Stage = 'all',
    [ValidateSet('full','smoke')][string]$Profile = 'full',
    [string]$Dataset = 'all', [string]$Encoder = 'all', [string]$Precision = 'all',
    [string]$ResultsDirectory = '', [string]$Python = 'python'
)
$workspaceRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
& (Join-Path $workspaceRoot 'scripts\reproduce.ps1') -Experiment v2_1 -Stage $Stage -Profile $Profile -Dataset $Dataset -Encoder $Encoder -Precision $Precision -ResultsDirectory $ResultsDirectory -Python $Python -Detached
exit $LASTEXITCODE
