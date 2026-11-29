param(
    [ValidateSet('v1','v2','budget','v2_1')][string]$Experiment = 'v2_1',
    [ValidateSet('plan','check','fixture','assets','data','gpu-check','features','train','select','score','search','report','all')][string]$Stage = 'check',
    [ValidateSet('smoke','full')][string]$Profile = 'smoke',
    [ValidateSet('all','sop','sop_long_tail','flowers102')][string]$Dataset = 'all',
    [ValidateSet('all','resnet18','dinov2_s14')][string]$Encoder = 'all',
    [ValidateSet('all','fp16','bf16','fp32')][string]$Precision = 'all',
    [string]$ResultsDirectory = '',
    [string]$Python = 'python',
    [switch]$Detached
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runName = "$Experiment-$Profile-$Dataset-$Encoder-$Precision"
if ($Stage -eq 'fixture') { $runName = 'fixture-' + $runName }
if (-not $ResultsDirectory) { $ResultsDirectory = 'results\reproductions\' + $runName }
if ([IO.Path]::IsPathRooted($ResultsDirectory)) {
    $resultRoot = [IO.Path]::GetFullPath($ResultsDirectory)
} else {
    $resultRoot = [IO.Path]::GetFullPath((Join-Path $projectRoot $ResultsDirectory))
}
if (-not $resultRoot.StartsWith($projectRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Output must stay within this project.' }
if ($Detached) {
    New-Item -ItemType Directory -Force -Path $resultRoot | Out-Null
    $scriptPath = Join-Path $PSScriptRoot 'reproduce.ps1'
    $arguments = @('-NoProfile','-ExecutionPolicy','Bypass','-File',('"'+$scriptPath+'"'),'-Experiment',$Experiment,'-Stage',$Stage,'-Profile',$Profile,'-Dataset',$Dataset,'-Encoder',$Encoder,'-Precision',$Precision,'-ResultsDirectory',('"'+$ResultsDirectory+'"'),'-Python',('"'+$Python+'"'))
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $worker = Start-Process -FilePath 'powershell.exe' -ArgumentList $arguments -WindowStyle Hidden -WorkingDirectory $projectRoot -RedirectStandardOutput (Join-Path $resultRoot "$stamp.stdout.log") -RedirectStandardError (Join-Path $resultRoot "$stamp.stderr.log") -PassThru
    [pscustomobject]@{LauncherPid=$worker.Id; Experiment=$Experiment; Stage=$Stage; Status=(Join-Path $resultRoot 'status.json')} | ConvertTo-Json
    exit 0
}
if ($Experiment -eq 'v1') {
    if (-not (Test-Path -LiteralPath (Join-Path $projectRoot '.venv\Scripts\python.exe'))) {
        & (Join-Path $PSScriptRoot 'bootstrap.ps1') -Python $Python
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    if ($Stage -eq 'check') { & (Join-Path $PSScriptRoot 'uv.ps1') run --offline --no-sync python -m pytest -q; exit $LASTEXITCODE }
    if ($Stage -notin @('all','fixture')) { throw 'V1 supports check/all/fixture; use its documented CLI for individual suites.' }
    $suite = if ($Profile -eq 'full' -and $Stage -ne 'fixture') { 'all' } else { 'smoke' }
    $seedCount = if ($suite -eq 'all') { 5 } else { 1 }
    if ($suite -eq 'all') {
        & (Join-Path $PSScriptRoot 'uv.ps1') run --offline --no-sync python -m emeans_bench prepare-images
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & (Join-Path $PSScriptRoot 'uv.ps1') run --offline --no-sync python -m emeans_bench run --suite $suite --seeds $seedCount --include-oracle --output $resultRoot
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if ($suite -eq 'all') { & (Join-Path $PSScriptRoot 'uv.ps1') run --offline --no-sync python -m emeans_bench curate --seeds 5 --output (Join-Path $resultRoot 'curation') }
    exit $LASTEXITCODE
}
. (Join-Path $PSScriptRoot 'repro-env.ps1')
if (-not (Test-Path -LiteralPath $reproPython)) {
    & (Join-Path $PSScriptRoot 'bootstrap-repro.ps1') -Python $Python
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$env:EMEANS_EXPERIMENT = $Experiment
$env:EMEANS_PROFILE = $Profile
$env:EMEANS_DATASET = $Dataset
$env:EMEANS_ENCODER = $Encoder
$env:EMEANS_PRECISION = $Precision
$env:EMEANS_RESULTS = $resultRoot
$env:EMEANS_DATA = 'data/reproduce/' + $runName
$env:EMEANS_FIXTURE = if ($Stage -eq 'fixture') { '1' } else { '0' }
& $uvExecutable run --offline --no-sync --project $reproRoot --python $reproPython python (Join-Path $reproRoot 'run.py') --stage $Stage
exit $LASTEXITCODE
