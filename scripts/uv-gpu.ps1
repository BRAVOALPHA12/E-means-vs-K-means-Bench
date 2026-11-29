# A second uv environment avoids replacing CPU packages used by existing runs.
$env:EMEANS_GPU_ENV = '1'
& (Join-Path $PSScriptRoot 'uv.ps1') --project gpu @args
$gpuUvExitCode = $LASTEXITCODE
Remove-Item Env:\EMEANS_GPU_ENV
exit $gpuUvExitCode
