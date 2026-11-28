[CmdletBinding()]
param(
    # Defaults come from config.toml ([schedule]); pass a parameter to override it.
    [string[]]$WeekdayTimes,
    [string[]]$WeekendTimes,
    [Nullable[int]]$MaxPosts,
    [Nullable[int]]$MaxScrolls,
    [string]$TaskName,
    # Force a visible or hidden browser regardless of config.toml's schedule.headless.
    [switch]$Visible,
    [switch]$Headless,
    [switch]$Unregister,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$python = Join-Path $project '.venv\Scripts\python.exe'
# pythonw has no console window, so scheduled runs never flash a terminal.
$pythonw = Join-Path $project '.venv\Scripts\pythonw.exe'

if (-not (Test-Path $python)) { throw "Missing $python. Create the virtual environment first (see README)." }
if ($Visible -and $Headless) { throw 'Use only one of -Visible and -Headless.' }

# Single source of defaults: config.toml, read through settings.py.
$config = (& $python (Join-Path $project 'settings.py') schedule) | ConvertFrom-Json
if (-not $PSBoundParameters.ContainsKey('WeekdayTimes')) { $WeekdayTimes = @($config.weekday_times) }
if (-not $PSBoundParameters.ContainsKey('WeekendTimes')) { $WeekendTimes = @($config.weekend_times) }
if ($null -eq $MaxPosts) { $MaxPosts = [int]$config.max_posts }
if ($null -eq $MaxScrolls) { $MaxScrolls = [int]$config.max_scrolls }
if (-not $TaskName) { $TaskName = $config.task_name }
$runHeadless = if ($Visible) { $false } elseif ($Headless) { $true } else { [bool]$config.headless }

# Accept both "a","b" and "a,b" (the latter is how -File passes arrays).
$WeekdayTimes = @($WeekdayTimes | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$WeekendTimes = @($WeekendTimes | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

if ($Unregister) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "Removed scheduled task '$TaskName'."
    return
}

if ($WeekdayTimes.Count + $WeekendTimes.Count -eq 0) { throw 'Provide at least one run time.' }
New-Item -ItemType Directory -Force -Path (Join-Path $project 'logs') | Out-Null

$executable = if (Test-Path $pythonw) { $pythonw } else { $python }
$mode = if ($runHeadless) { '--headless' } else { '--no-headless' }
$arguments = "x_trade_scraper.py --max-posts $MaxPosts --max-scrolls $MaxScrolls $mode --log-file logs\scrape.log"
$action = New-ScheduledTaskAction -Execute $executable -Argument $arguments -WorkingDirectory $project

$weekdays = 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'
$triggers = @()
foreach ($time in $WeekdayTimes) { $triggers += New-ScheduledTaskTrigger -Weekly -DaysOfWeek $weekdays -At $time }
foreach ($time in $WeekendTimes) { $triggers += New-ScheduledTaskTrigger -Weekly -DaysOfWeek Saturday, Sunday -At $time }

$taskSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
# Interactive: runs only while you are logged on (the saved X login in the Chrome profile
# is encrypted for your user account). Headless runs show no window.
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

Write-Output "Task '$TaskName' in $project"
Write-Output "  weekdays: $($WeekdayTimes -join ', ')   weekends: $($WeekendTimes -join ', ')"
Write-Output "  command : $executable $arguments"

if ($DryRun) { Write-Output 'Dry run only; nothing registered.'; return }

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers -Settings $taskSettings `
    -Principal $principal -Description 'Scrape X feed for trading tips' -Force | Out-Null
Write-Output "Registered. Run now with: Start-ScheduledTask -TaskName $TaskName"
