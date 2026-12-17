[CmdletBinding()]
param(
    [string]$Config = 'configs/full.yaml',
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')][string]$Run
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
    $yaml = (Resolve-Path -LiteralPath $Config).Path
    $folder = Join-Path $root "runs\$Run"
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
    $log = Join-Path $folder 'train.log'
    $pidFile = Join-Path $folder 'train.pid'
    if (Test-Path -LiteralPath $pidFile) {
        $oldId = [int](Get-Content -LiteralPath $pidFile -Raw)
        if (Get-Process -Id $oldId -ErrorAction SilentlyContinue) {
            throw "Process $oldId still exists. Check $pidFile before restarting."
        }
    }
    $arguments = '-u -m catan.rl.train --config "{0}" --run {1} --resume --log "{2}"' -f $yaml,$Run,$log
    $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru
    $process.Id | Set-Content -LiteralPath $pidFile -Encoding ASCII
    Write-Output "Started PID $($process.Id). Log at $log"
} finally {
    Pop-Location
}
