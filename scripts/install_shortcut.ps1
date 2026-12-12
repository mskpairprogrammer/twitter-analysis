[CmdletBinding()]
param(
    [string]$Name = 'X Trading Tips',
    [int]$Port = 8501,
    [switch]$KeepRunning,
    [bool]$Desktop = $true,
    [bool]$StartMenu = $true,
    [switch]$Remove,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot  # this script lives in scripts/
$pythonw = Join-Path $project '.venv\Scripts\pythonw.exe'
$launcher = Join-Path $project 'launch_app.py'

if (-not $Remove) {
    if (-not (Test-Path $pythonw)) { throw "Missing $pythonw. Create the virtual environment first (see README)." }
    if (-not (Test-Path $launcher)) { throw "Missing $launcher." }
}
if ($Port -lt 1 -or $Port -gt 65535) { throw 'Port must be between 1 and 65535.' }

$targets = @()
if ($Desktop) {
    $desktopDir = [Environment]::GetFolderPath('Desktop')
    if (-not $desktopDir -and $env:USERPROFILE) { $desktopDir = Join-Path $env:USERPROFILE 'Desktop' }
    if ($desktopDir) { $targets += Join-Path $desktopDir "$Name.lnk" }
}
if ($StartMenu) {
    $programsDir = [Environment]::GetFolderPath('Programs')
    if (-not $programsDir -and $env:APPDATA) { $programsDir = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs' }
    if ($programsDir) { $targets += Join-Path $programsDir "$Name.lnk" }
}
if ($targets.Count -eq 0) { throw 'Could not resolve Desktop or Start Menu folder path.' }

if ($Remove) {
    foreach ($lnk in $targets) {
        if (Test-Path $lnk) {
            if ($DryRun) {
                Write-Output "Would remove $lnk"
            } else {
                Remove-Item -LiteralPath $lnk -Force
                Write-Output "Removed $lnk"
            }
        }
    }
    return
}

$argsList = @('launch_app.py')
if ($Port -ne 8501) { $argsList += @('--port', $Port) }
if ($KeepRunning) { $argsList += '--keep-running' }
$arguments = $argsList -join ' '

$icon = "$env:SystemRoot\System32\shell32.dll,14"
foreach ($chrome in @(
    "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
    "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
    "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
)) {
    if ($chrome -and (Test-Path $chrome)) { $icon = "$chrome,0"; break }
}
$appIcon = Join-Path $project 'assets\app.ico'  # drawn by scripts/make_icon.py
if (Test-Path $appIcon) { $icon = "$appIcon,0" }

if ($DryRun) {
    foreach ($lnk in $targets) {
        Write-Output "Would create $lnk -> $pythonw $arguments (cwd: $project)"
    }
    return
}

$shell = New-Object -ComObject WScript.Shell
foreach ($lnk in $targets) {
    $shortcut = $shell.CreateShortcut($lnk)
    $shortcut.TargetPath = $pythonw
    $shortcut.Arguments = $arguments
    $shortcut.WorkingDirectory = $project
    $shortcut.Description = 'Launch X Trading Tips dashboard as a standalone app'
    $shortcut.IconLocation = $icon
    $shortcut.Save()
    Write-Output "Created $lnk"
}
Write-Output 'Done. Double-click the shortcut or search Start Menu for "X Trading Tips" (right-click to Pin to taskbar).'
