$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'uv.ps1') run --offline --no-sync python (Join-Path $PSScriptRoot 'refresh_animation_copy.py')
exit $LASTEXITCODE
