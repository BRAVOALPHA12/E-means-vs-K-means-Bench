$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
& (Join-Path $PSScriptRoot 'uv.ps1') run --offline --no-sync python (Join-Path $PSScriptRoot 'build_animations_v21.py')
exit $LASTEXITCODE
