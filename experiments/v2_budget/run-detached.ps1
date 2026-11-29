$ErrorActionPreference = 'Stop'
$studyRoot = $PSScriptRoot
$workspaceRoot = Split-Path -Parent (Split-Path -Parent $studyRoot)
Set-Location -LiteralPath $studyRoot
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path $studyRoot '.cache\pycache'
$env:TEMP = Join-Path $studyRoot '.cache\tmp'
$env:TMP = $env:TEMP
$env:XDG_CACHE_HOME = Join-Path $studyRoot '.cache'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$studyPython = Join-Path $workspaceRoot 'experiments\v2_flash\.venv\Scripts\python.exe'
& $studyPython -u run.py
exit $LASTEXITCODE
