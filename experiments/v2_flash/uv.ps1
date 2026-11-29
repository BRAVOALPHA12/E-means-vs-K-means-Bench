$ErrorActionPreference = 'Stop'
$studyRoot = $PSScriptRoot
$workspaceRoot = Split-Path -Parent (Split-Path -Parent $studyRoot)
$env:UV_CACHE_DIR = Join-Path $workspaceRoot '.uv-cache'
$env:UV_PROJECT_ENVIRONMENT = Join-Path $studyRoot '.venv'
$env:UV_PYTHON_DOWNLOADS = 'never'
$env:UV_PYTHON_NO_REGISTRY = '1'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $studyRoot '.tools\python'
$env:UV_PYTHON_BIN_DIR = Join-Path $studyRoot '.tools\python-bin'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path $studyRoot '.cache\pycache'
$env:TEMP = Join-Path $studyRoot '.cache\tmp'
$env:TMP = $env:TEMP
$env:XDG_CACHE_HOME = Join-Path $studyRoot '.cache'
$env:TORCH_HOME = Join-Path $workspaceRoot '.cache\torch'
$env:TRITON_CACHE_DIR = Join-Path $studyRoot '.cache\triton'
$env:TRITON_DUMP_DIR = Join-Path $studyRoot '.cache\triton-dump'
$env:CUDA_CACHE_PATH = Join-Path $studyRoot '.cache\cuda'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $studyRoot '.cache\torchinductor'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$uvExecutable = Join-Path $workspaceRoot '.tools\uv\uv.exe'
Push-Location $studyRoot
try {
    & $uvExecutable --project $studyRoot @args
    $studyUvExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $studyUvExitCode
