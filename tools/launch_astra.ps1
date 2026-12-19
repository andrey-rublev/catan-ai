# Start an Astra (Codex) agent through Windows Task Scheduler, so it is fully independent of the Claude
# session that launched it (processes started directly from a session can be torn down with it).
# Usage: powershell -File tools\launch_astra.ps1 -Brief tasks\11_x.md -Name x [-Resume <thread>] [-Message <file>]
param([Parameter(Mandatory)][string]$Brief, [Parameter(Mandatory)][string]$Name,
      [string]$Resume = "", [string]$Message = "")
$root = Split-Path $PSScriptRoot -Parent
New-Item -ItemType Directory -Force "$root\logs\agents" | Out-Null
$extra = ""
if ($Resume) { $extra += " --resume $Resume" }
if ($Message) { $extra += " --message `"$Message`"" }
$cmd = "/c cd /d `"$root`" && python -u tools\astra.py run $Brief --name $Name$extra >> logs\agents\$Name.runner.log 2>&1"
$task = "catan-astra-$Name"
$action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument $cmd -WorkingDirectory $root
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Days 3) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $task -Action $action -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $task
"launched $Name via Task Scheduler task '$task'"
