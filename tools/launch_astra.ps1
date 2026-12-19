# Start an Astra (Codex) agent fully detached, so it outlives the Claude session that launched it.
# Usage: powershell -File tools\launch_astra.ps1 -Brief tasks\11_x.md -Name x
param([Parameter(Mandatory)][string]$Brief, [Parameter(Mandatory)][string]$Name)
$root = Split-Path $PSScriptRoot -Parent
New-Item -ItemType Directory -Force "$root\logs\agents" | Out-Null
$cmd = "cd /d `"$root`" && python -u tools\astra.py run $Brief --name $Name > logs\agents\$Name.runner.log 2>&1"
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "cmd /c $cmd"; CurrentDirectory = $root }
"launched $Name pid=$($r.ProcessId) rc=$($r.ReturnValue)"
