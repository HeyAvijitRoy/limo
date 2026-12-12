# install_limo.ps1
# Native Windows Installer Script for LIMO

$AppName = "LIMO"
$AppVersion = "1.4.1"
$AppDir = "$env:LOCALAPPDATA\LIMO"
$ExeName = "LIMO.exe"
$IconName = "logo.ico"
$PortableName = "LIMO-$AppVersion.exe"
$SrcExe = Join-Path $PSScriptRoot $PortableName
$SrcIcon = Join-Path $PSScriptRoot $IconName
$DestExe = Join-Path $AppDir $ExeName
$DestIcon = Join-Path $AppDir $IconName

# Make sure console output is visible and clean
Clear-Host
Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "   Installing Local Intelligent Media Organizer   " -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Create App Directory
if (-not (Test-Path $AppDir)) {
    New-Item -ItemType Directory -Path $AppDir -Force | Out-Null
}

# 2. Copy Executable
if (-not (Test-Path $SrcExe)) {
    Write-Host "Error: $PortableName not found in source directory." -ForegroundColor Red
    Write-Host "Please make sure $PortableName is in the same folder as this installer script." -ForegroundColor Red
    Read-Host "Press Enter to exit..."
    Exit 1
}

Write-Host "Copying application files..." -ForegroundColor Gray
Copy-Item -Path $SrcExe -Destination $DestExe -Force
if (Test-Path $SrcIcon) {
    Copy-Item -Path $SrcIcon -Destination $DestIcon -Force
}
$ShortcutIcon = if (Test-Path $DestIcon) { $DestIcon } else { $DestExe }

# 3. Create Uninstaller Script inside the AppDir
Write-Host "Setting up uninstaller registry hooks..." -ForegroundColor Gray
$UninstallScriptPath = Join-Path $AppDir "uninstall.ps1"
$UninstallContent = @"
# uninstall_limo.ps1
Clear-Host
Write-Host "==================================================" -ForegroundColor Red
Write-Host "          Uninstalling LIMO Organizer            " -ForegroundColor Red
Write-Host "==================================================" -ForegroundColor Red
Write-Host ""

# Remove Start Menu shortcut
`$StartMenuLnk = "`$env:APPDATA\Microsoft\Windows\Start Menu\Programs\LIMO.lnk"
if (Test-Path `$StartMenuLnk) {
    Write-Host "Removing Start Menu shortcut..." -ForegroundColor Gray
    Remove-Item `$StartMenuLnk -Force
}

# Remove Desktop shortcut
`$DesktopLnk = Join-Path ([System.Environment]::GetFolderPath("Desktop")) "LIMO.lnk"
if (Test-Path `$DesktopLnk) {
    Write-Host "Removing Desktop shortcut..." -ForegroundColor Gray
    Remove-Item `$DesktopLnk -Force
}

# Delete Registry Entries
`$RegPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\LIMO"
if (Test-Path `$RegPath) {
    Write-Host "Cleaning Windows registry entries..." -ForegroundColor Gray
    Remove-Item `$RegPath -Force
}

Remove-ItemProperty -LiteralPath "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name "LIMO" -ErrorAction SilentlyContinue

Write-Host "Removing application files..." -ForegroundColor Gray
`$AppDir = "`$env:LOCALAPPDATA\LIMO"
if (Test-Path `$AppDir) {
    foreach (`$Name in @("LIMO.exe", "logo.ico", "uninstall.ps1")) {
        `$InstalledFile = Join-Path `$AppDir `$Name
        if (Test-Path -LiteralPath `$InstalledFile) {
            Remove-Item -LiteralPath `$InstalledFile -Force
        }
    }
}

Write-Host ""
Write-Host "LIMO has been successfully uninstalled from your computer." -ForegroundColor Green
Write-Host ""
Read-Host "Press Enter to close this window..."
"@
Set-Content -Path $UninstallScriptPath -Value $UninstallContent -Force

# 4. Create Shortcuts (Desktop & Start Menu)
Write-Host "Creating Start Menu and Desktop shortcuts..." -ForegroundColor Gray
$WshShell = New-Object -ComObject WScript.Shell

# Start Menu Shortcut
$StartMenuDir = "$env:APPDATA\Microsoft\Windows\Start Menu\Programs"
$StartMenuLnk = Join-Path $StartMenuDir "LIMO.lnk"
$Shortcut = $WshShell.CreateShortcut($StartMenuLnk)
$Shortcut.TargetPath = $DestExe
$Shortcut.WorkingDirectory = $AppDir
$Shortcut.IconLocation = $ShortcutIcon
$Shortcut.Description = "Local Intelligent Media Organizer"
$Shortcut.Save()

# Desktop Shortcut
$DesktopDir = [System.Environment]::GetFolderPath("Desktop")
$DesktopLnk = Join-Path $DesktopDir "LIMO.lnk"
$ShortcutDesktop = $WshShell.CreateShortcut($DesktopLnk)
$ShortcutDesktop.TargetPath = $DestExe
$ShortcutDesktop.WorkingDirectory = $AppDir
$ShortcutDesktop.IconLocation = $ShortcutIcon
$ShortcutDesktop.Description = "Local Intelligent Media Organizer"
$ShortcutDesktop.Save()

# 5. Register in Windows Add/Remove Programs (Registry)
$RegPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\LIMO"
if (-not (Test-Path $RegPath)) {
    New-Item -Path $RegPath -Force | Out-Null
}

Set-ItemProperty -Path $RegPath -Name "DisplayName" -Value "Local Intelligent Media Organizer (LIMO)" -Force
Set-ItemProperty -Path $RegPath -Name "UninstallString" -Value "powershell.exe -ExecutionPolicy Bypass -File `"$UninstallScriptPath`"" -Force
Set-ItemProperty -Path $RegPath -Name "DisplayIcon" -Value $ShortcutIcon -Force
Set-ItemProperty -Path $RegPath -Name "Publisher" -Value "Avijit Roy" -Force
Set-ItemProperty -Path $RegPath -Name "DisplayVersion" -Value $AppVersion -Force
Set-ItemProperty -Path $RegPath -Name "HelpLink" -Value "https://limo.avijitroy.com" -Force

Write-Host ""
Write-Host "SUCCESS: LIMO has been successfully installed!" -ForegroundColor Green
Write-Host "You can find shortcuts on your Desktop and in the Start Menu." -ForegroundColor Green
Write-Host ""
Read-Host "Press Enter to close this installer..."
