param(
    [int]$PreparationProcessId = 0,
    [int]$ScaleProcessId = 0
)

# Detached worker: use only the already provisioned uv virtual environments.
# Start with Start-Process -WindowStyle Hidden and redirect both output streams.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path $projectRoot '.cache\pycache'
$env:TEMP = Join-Path $projectRoot '.cache\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$resultsDirectory = Join-Path $projectRoot 'results'
$statusFile = Join-Path $resultsDirectory 'background-status.json'
$startedAt = [DateTime]::UtcNow.ToString('o')
$completedPhases = [System.Collections.Generic.List[string]]::new()
$currentPhase = 'starting'

function Write-StudyStatus([string]$State, [string]$Message = '') {
    $status = [ordered]@{
        status = $State
        phase = $script:currentPhase
        worker_pid = $PID
        started_at_utc = $script:startedAt
        updated_at_utc = [DateTime]::UtcNow.ToString('o')
        completed_phases = @($script:completedPhases.ToArray())
        message = $Message
        stdout_log = 'results/background.stdout.log'
        stderr_log = 'results/background.stderr.log'
    }
    $status | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $script:statusFile -Encoding UTF8
}

function Wait-ExistingWorker([int]$ExistingProcessId, [string]$Label) {
    if ($ExistingProcessId -le 0) { return }
    $deadline = [DateTime]::UtcNow.AddHours(6)
    while (Get-Process -Id $ExistingProcessId -ErrorAction SilentlyContinue) {
        Write-StudyStatus 'waiting' ('Waiting for existing ' + $Label + ' process ' + $ExistingProcessId)
        if ([DateTime]::UtcNow -gt $deadline) { throw ('Timed out waiting for ' + $Label) }
        Start-Sleep -Seconds 5
    }
}

function Invoke-StudyPython([string]$EnvironmentName, [string[]]$PythonArguments) {
    $pythonExecutable = Join-Path $script:projectRoot ($EnvironmentName + '\Scripts\python.exe')
    if (-not (Test-Path -LiteralPath $pythonExecutable)) {
        throw ('Missing uv environment executable: ' + $pythonExecutable)
    }
    Write-StudyStatus 'running'
    Write-Output ('[' + [DateTime]::UtcNow.ToString('o') + '] ' + $script:currentPhase)
    & $pythonExecutable -m emeans_bench @PythonArguments
    if ($LASTEXITCODE -ne 0) { throw ($script:currentPhase + ' exited with code ' + $LASTEXITCODE) }
    $script:completedPhases.Add($script:currentPhase)
    Write-StudyStatus 'running' 'Phase completed'
}

function Invoke-BenchmarkPhase([string]$EnvironmentName, [string]$OutputName, [string[]]$RunArguments) {
    $reportPath = Join-Path $script:resultsDirectory ($OutputName + '\summary.json')
    if (Test-Path -LiteralPath $reportPath) {
        $script:completedPhases.Add($script:currentPhase)
        return
    }
    $arguments = @('run') + $RunArguments + @('--output', ('results/' + $OutputName))
    if (Test-Path -LiteralPath (Join-Path $script:resultsDirectory ($OutputName + '\config.json'))) {
        $arguments += '--resume'
    }
    Invoke-StudyPython $EnvironmentName $arguments
}

try {
    $currentPhase = 'image_embedding_preparation'
    Wait-ExistingWorker $PreparationProcessId 'image preparation'
    $embeddingFile = Join-Path $projectRoot 'data\cifar10_resnet18.npz'
    $embeddingMetadata = Join-Path $projectRoot 'data\cifar10_resnet18.json'
    if ((Test-Path -LiteralPath $embeddingFile) -and (Test-Path -LiteralPath $embeddingMetadata)) {
        $completedPhases.Add($currentPhase)
    } else {
        Invoke-StudyPython '.venv' @('prepare-images')
    }

    $currentPhase = 'gpu_scale_extension'
    Wait-ExistingWorker $ScaleProcessId 'GPU scale benchmark'
    Invoke-BenchmarkPhase '.venv-gpu' 'gpu-triton-scale' @(
        '--device', 'cuda', '--gpu-backend', 'triton', '--suite', 'scale',
        '--seeds', '5', '--initializations', 'random'
    )

    $imageCases = @('cifar10_resnet18', 'cifar10_resnet18_longtail',
                    'cifar10_resnet18_longtail_balanced_test')
    $currentPhase = 'cpu_image_benchmark'
    Invoke-BenchmarkPhase '.venv' 'cpu-images' (@(
        '--suite', 'all', '--seeds', '10', '--datasets'
    ) + $imageCases)

    $currentPhase = 'gpu_image_benchmark'
    Invoke-BenchmarkPhase '.venv-gpu' 'gpu-triton-images' (@(
        '--device', 'cuda', '--gpu-backend', 'triton', '--suite', 'all',
        '--seeds', '5', '--datasets'
    ) + $imageCases)

    $currentPhase = 'image_dataset_curation'
    $curationSummary = Join-Path $resultsDirectory 'curation\summary.json'
    if (Test-Path -LiteralPath $curationSummary) {
        $completedPhases.Add($currentPhase)
    } else {
        $curationRuns = Join-Path $resultsDirectory 'curation\runs.jsonl'
        if (Test-Path -LiteralPath $curationRuns) {
            throw 'An incomplete curation run exists. Preserve it and use a new output directory.'
        }
        Invoke-StudyPython '.venv-gpu' @('curate', '--device', 'cuda', '--gpu-backend', 'triton',
                                        '--seeds', '5', '--output', 'results/curation')
    }
    $currentPhase = 'finished'
    Write-StudyStatus 'completed' 'All queued benchmark and curation phases completed successfully.'
    Write-Output 'All queued benchmark and curation phases completed successfully.'
} catch {
    Write-StudyStatus 'failed' $_.Exception.Message
    Write-Error $_
    exit 1
}
