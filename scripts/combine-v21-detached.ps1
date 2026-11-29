$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'uv.ps1') run --offline --no-sync python (Join-Path $PSScriptRoot 'combine_v21_media.py')
exit $LASTEXITCODE
