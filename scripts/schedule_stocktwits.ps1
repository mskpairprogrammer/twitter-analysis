[CmdletBinding()]
param(
    # Defaults come from config.toml ([stocktwits] auto_*); pass a parameter to override it.
    [Nullable[int]]$IntervalMinutes,
    [string]$TaskName,
    [switch]$Unregister,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot  # this script lives in scripts/
$python = Join-Path $project '.venv\Scripts\python.exe'
# pythonw has no console window, so scheduled runs never flash a terminal.
$pythonw = Join-Path $project '.venv\Scripts\pythonw.exe'

if (-not (Test-Path $python)) { throw "Missing $python. Create the virtual environment first (see README)." }

# Single source of defaults: config.toml, read through settings.py.
$rawConfig = & $python (Join-Path $project 'trade_ideas/core/settings.py') stocktwits
if ($LASTEXITCODE -ne 0) { throw "Failed to load Stocktwits defaults from settings.py (exit code $LASTEXITCODE)." }
$config = $rawConfig | ConvertFrom-Json
if ($null -eq $IntervalMinutes) { $IntervalMinutes = [int]$config.auto_interval_minutes }
if (-not $TaskName) { $TaskName = $config.auto_task_name }

if ($TaskName -notmatch '^[A-Za-z0-9_-]+$') {
    throw "TaskName '$TaskName' may only contain letters, digits, '_' and '-'."
}
if ($IntervalMinutes -lt 5 -or $IntervalMinutes -gt 1440) { throw 'IntervalMinutes must be between 5 and 1440.' }

if ($Unregister) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "Removed scheduled task '$TaskName'."
    return
}

New-Item -ItemType Directory -Force -Path (Join-Path $project 'logs') | Out-Null
$executable = if (Test-Path $pythonw) { $pythonw } else { $python }
$arguments = '-m trade_ideas.stocktwits.stocktwits_auto'
$action = New-ScheduledTaskAction -Execute $executable -Argument $arguments -WorkingDirectory $project

# Starts one minute from now, then repeats every $IntervalMinutes for years.
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes) -RepetitionDuration (New-TimeSpan -Days 3650)
# IgnoreNew: a run that is still going never overlaps the next one.
$taskSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1.5) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
# Interactive: runs only while you are logged on, hidden (pythonw), using your saved Stocktwits sign-in.
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

Write-Output "Task '$TaskName' in $project"
Write-Output "  every   : $IntervalMinutes minutes"
Write-Output "  command : $executable $arguments"

if ($DryRun) { Write-Output 'Dry run only; nothing registered.'; return }

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $taskSettings `
    -Principal $principal -Description 'Sync, classify and review the Stocktwits feed' -Force | Out-Null
Write-Output "Registered. Run now with: Start-ScheduledTask -TaskName $TaskName"
