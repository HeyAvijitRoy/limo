$ErrorActionPreference = 'Stop'

$productCode = '{D1C083BE-2D12-4AB5-AA04-170BF1AE1CFD}_is1'
$uninstall = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall'
$uninstall32 = 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall'
$registryPaths = @((Join-Path $uninstall $productCode), (Join-Path $uninstall32 $productCode))

function Get-LimoInstallation {
    Get-ItemProperty -LiteralPath $registryPaths -ErrorAction SilentlyContinue
}

if (Get-LimoInstallation) { throw 'Expected a clean Windows runner.' }
$library = Join-Path $env:LOCALAPPDATA 'LIMO\Library'
if (Test-Path -LiteralPath $library) { throw 'Expected an empty user library on the runner.' }
New-Item -ItemType Directory -Path $library -Force | Out-Null
$indexFile = Join-Path $library 'face_index.db'
python -c 'import sqlite3, sys; db = sqlite3.connect(sys.argv[1]); db.execute("CREATE TABLE test_marker (value TEXT)"); db.execute("INSERT INTO test_marker VALUES (?)", ("user library",)); db.commit(); db.close()' $indexFile
if ($LASTEXITCODE -ne 0) { throw 'Could not create the test database.' }
$indexHash = (Get-FileHash -LiteralPath $indexFile -Algorithm SHA256).Hash

if ($env:SCENARIO -eq 'upgrade-from-1.0.0') {
    $oldInstaller = Join-Path $env:RUNNER_TEMP 'LIMO_Setup_1.0.0.exe'
    Invoke-WebRequest -Uri 'https://github.com/HeyAvijitRoy/limo/releases/download/v1.0.0/LIMO_Setup.exe' -OutFile $oldInstaller
    $oldHash = '6F6782D5AD509D841A6449A0A813FA7E1985579FB3C1C6928D76890E15AF5B52'
    if ((Get-FileHash -LiteralPath $oldInstaller -Algorithm SHA256).Hash -ne $oldHash) { throw 'Old installer hash mismatch.' }
    $result = Start-Process -FilePath $oldInstaller -ArgumentList '/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART' -PassThru -Wait
    if ($result.ExitCode -ne 0 -or (Get-LimoInstallation).DisplayVersion -ne '1.0.0') {
        throw "Could not install v1.0.0 (exit $($result.ExitCode))."
    }
}
$installer = Join-Path $env:RUNNER_TEMP 'LIMO_Setup_1.4.1.exe'
Invoke-WebRequest -Uri 'https://github.com/HeyAvijitRoy/limo/releases/download/v1.4.1/LIMO_Setup-1.4.1.exe' -OutFile $installer -TimeoutSec 90
$expectedInstaller = '66F14B3A95C61BD51C030EDC2A56E0764A2A89812C7D04D3A78A5E856BDE91EC'
if ((Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash -ne $expectedInstaller) { throw 'Release installer hash mismatch.' }
$installerLog=Join-Path $env:RUNNER_TEMP 'limo-setup.log'
$result = Start-Process -FilePath $installer -ArgumentList '/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART',"/LOG=$installerLog" -PassThru
if (!$result.WaitForExit(120000) -or $result.ExitCode -ne 0) {
    if (Test-Path -LiteralPath $installerLog) { Get-Content -LiteralPath $installerLog | Select-Object -Last 35 }
    throw "LIMO setup failed or timed out (exit $($result.ExitCode))."
}

$installations = @(Get-LimoInstallation)
if ($installations.Count -ne 1 -or $installations[0].DisplayVersion -ne '1.4.1' -or $installations[0].Publisher -ne 'Avijit Roy') {
    throw 'Expected one registered LIMO 1.4.1 installation.'
}
$exe = Join-Path $installations[0].InstallLocation 'LIMO.exe'
$exeHash = 'D3F6E6388927D54A50E7B82E4D62E0DA058ED288CC8D99B2F7361BAD45C31820'
if ((Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash -ne $exeHash) { throw 'Installed binary hash mismatch.' }
if ((Get-FileHash -LiteralPath $indexFile -Algorithm SHA256).Hash -ne $indexHash) { throw 'The installer modified the existing user library.' }
Write-Output "Verified $env:SCENARIO and preserved the existing test database."

$quiet = $installations[0].QuietUninstallString
if ($quiet -notmatch '^"([^"]+)"\s*(.*)$') { throw 'Uninstall command is missing or malformed.' }
$uninstaller = $Matches[1]
$uninstallArgs = $Matches[2] + ' /SUPPRESSMSGBOXES /NORESTART'
$result = Start-Process -FilePath $uninstaller -ArgumentList $uninstallArgs -PassThru
if (!$result.WaitForExit(120000) -or $result.ExitCode -ne 0) { throw "Uninstall failed or timed out (exit $($result.ExitCode))." }
if ((Get-LimoInstallation) -or (Test-Path -LiteralPath $exe)) { throw 'LIMO remained installed after uninstalling.' }
if ((Get-FileHash -LiteralPath $indexFile -Algorithm SHA256).Hash -ne $indexHash) { throw 'Uninstall modified the existing user library.' }
Write-Output 'Verified silent uninstall and user database preservation.'
