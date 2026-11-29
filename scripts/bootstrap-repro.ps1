param([string]$Python = 'python')
. (Join-Path $PSScriptRoot 'repro-env.ps1')
if (-not (Test-Path -LiteralPath $uvExecutable)) {
    $uvRoot = Split-Path -Parent $uvExecutable
    New-Item -ItemType Directory -Force -Path $uvRoot | Out-Null
    $uvArchive = Join-Path $projectRoot '.tools\uv.zip'
    Invoke-WebRequest -Uri 'https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-pc-windows-msvc.zip' -OutFile $uvArchive
    Expand-Archive -LiteralPath $uvArchive -DestinationPath $uvRoot -Force
}
& $uvExecutable sync --frozen --project $reproRoot --python $Python
if ($LASTEXITCODE -ne 0) { throw 'Project-local reproduction environment setup failed.' }
Write-Output ('Standalone environment ready: ' + $reproPython)
