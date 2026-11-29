param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$toolsDirectory = Join-Path $projectRoot '.tools'
$uvDirectory = Join-Path $toolsDirectory 'uv'
$uvExecutable = Join-Path $uvDirectory 'uv.exe'
if (-not (Test-Path -LiteralPath $uvExecutable)) {
    New-Item -ItemType Directory -Force -Path $toolsDirectory | Out-Null
    $archive = Join-Path $toolsDirectory 'uv.zip'
    $release = 'https://github.com/astral-sh/uv/releases/download/0.13.9/'
    Invoke-WebRequest -Uri ($release + 'uv-x86_64-pc-windows-msvc.zip') -OutFile $archive
    Expand-Archive -LiteralPath $archive -DestinationPath $uvDirectory -Force
}
& $uvExecutable --version
& (Join-Path $PSScriptRoot 'uv.ps1') sync --extra vision --group dev --python $Python
