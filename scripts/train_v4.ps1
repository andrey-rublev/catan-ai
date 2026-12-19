[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')][string]$Run,
    [string]$Config = 'configs/v4.yaml'
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if (-not $Run) {
        $Run = & .\.venv\Scripts\python.exe -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['run'])" $Config
        if ($LASTEXITCODE -or $Run -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]*$') { throw "Supply -Run or a named preset" }
    }
    $folder = New-Item -ItemType Directory -Path "runs\$Run" -Force
    $log = Join-Path $folder.FullName 'train.log'
    $lockFile = Join-Path $folder.FullName 'pipeline.lock'
    $lock = [System.IO.File]::Open($lockFile, 'OpenOrCreate', 'Write', 'None')
    try {
        Write-Output "Running $Run in the foreground. Log at $log"
        & .\.venv\Scripts\python.exe -u -m catan.rl.v4 --config $Config --run $Run --log $log
        if ($LASTEXITCODE) { throw "Pipeline failed. See $log" }
        Write-Output "Completed $Run. Results in runs\$Run\summary.json"
    } finally {
        $lock.Dispose()
    }
} finally {
    Pop-Location
}
