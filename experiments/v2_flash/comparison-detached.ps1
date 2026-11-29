$ErrorActionPreference = 'Stop'
$studyRoot = $PSScriptRoot
$workspaceRoot = Split-Path -Parent (Split-Path -Parent $studyRoot)
Set-Location -LiteralPath $studyRoot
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
$env:TRITON_F32_DEFAULT = 'ieee'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
& (Join-Path $studyRoot '.venv\Scripts\python.exe') -u run_comparison.py
exit $LASTEXITCODE
