$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'uv.ps1') run --offline --no-sync python (Join-Path $PSScriptRoot 'validate_release.py')
exit $LASTEXITCODE
