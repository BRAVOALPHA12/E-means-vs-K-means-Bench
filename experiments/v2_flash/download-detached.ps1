$ErrorActionPreference = 'Stop'
$studyRoot = $PSScriptRoot
Set-Location -LiteralPath $studyRoot
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path $studyRoot '.cache\pycache'
$env:TEMP = Join-Path $studyRoot '.cache\tmp'
$env:TMP = $env:TEMP
$env:XDG_CACHE_HOME = Join-Path $studyRoot '.cache'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
& (Join-Path $studyRoot '.venv\Scripts\python.exe') download_sop.py
exit $LASTEXITCODE
