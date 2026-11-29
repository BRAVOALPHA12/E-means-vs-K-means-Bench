# Invoke uv without installing tools, packages, or caches outside this project.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:UV_CACHE_DIR = Join-Path $projectRoot '.uv-cache'
$env:UV_PROJECT_ENVIRONMENT = Join-Path $projectRoot '.venv'
if ($env:EMEANS_GPU_ENV -eq '1') {
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $projectRoot '.venv-gpu'
}
$env:UV_PYTHON_DOWNLOADS = 'never'
$env:UV_PYTHON_NO_REGISTRY = '1'
$env:UV_TOOL_DIR = Join-Path $projectRoot '.tools\environments'
$env:UV_TOOL_BIN_DIR = Join-Path $projectRoot '.tools\bin'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $projectRoot '.tools\python'
$env:UV_PYTHON_BIN_DIR = Join-Path $projectRoot '.tools\python-bin'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path $projectRoot '.cache\pycache'
$env:HF_HOME = Join-Path $projectRoot '.cache\huggingface'
$env:TORCH_HOME = Join-Path $projectRoot '.cache\torch'
$env:MPLCONFIGDIR = Join-Path $projectRoot '.cache\matplotlib'
$env:XDG_CACHE_HOME = Join-Path $projectRoot '.cache'
$env:TRITON_CACHE_DIR = Join-Path $projectRoot '.cache\triton'
$env:TRITON_DUMP_DIR = Join-Path $projectRoot '.cache\triton-dump'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $projectRoot '.cache\torchinductor'
$env:CUDA_CACHE_PATH = Join-Path $projectRoot '.cache\cuda'
$env:TEMP = Join-Path $projectRoot '.cache\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$uvExecutable = Join-Path $projectRoot '.tools\uv\uv.exe'
if (-not (Test-Path -LiteralPath $uvExecutable)) {
    throw 'Run scripts\bootstrap.ps1 first to download the project-local uv executable.'
}
Push-Location $projectRoot
try {
    & $uvExecutable @args
    $uvExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $uvExitCode
