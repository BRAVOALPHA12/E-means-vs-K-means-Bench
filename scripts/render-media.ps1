$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPYCACHEPREFIX = Join-Path $projectRoot '.cache\pycache'
$env:TEMP = Join-Path $projectRoot '.cache\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$pythonExecutable = Join-Path $projectRoot '.venv\Scripts\python.exe'
& $pythonExecutable scripts/build_animations.py
if ($LASTEXITCODE -ne 0) { throw 'Animation rendering failed; inspect results/animation-status.json.' }
& $pythonExecutable scripts/build_publication.py
if ($LASTEXITCODE -ne 0) { throw 'Publication packaging failed after rendering.' }
Write-Output 'Animations, posts and upload bundles refreshed successfully.'
