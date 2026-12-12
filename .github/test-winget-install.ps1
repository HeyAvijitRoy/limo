$ErrorActionPreference = 'Stop'

function Get-WinGetPath {
    $package = Get-AppxPackage -Name Microsoft.DesktopAppInstaller
    if ($package) { return Join-Path $package.InstallLocation 'winget.exe' }
    $command = Get-Command winget.exe -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
}

function Invoke-WinGet {
    & $script:wingetPath @args
    if ($LASTEXITCODE -ne 0) {
        throw "WinGet failed with exit code $LASTEXITCODE for: $($args -join ' ')"
    }
}

$productCode = '{D1C083BE-2D12-4AB5-AA04-170BF1AE1CFD}_is1'
$uninstall = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall'
$uninstall32 = 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall'
$registryPaths = @((Join-Path $uninstall $productCode), (Join-Path $uninstall32 $productCode))

function Get-LimoInstallation {
    Get-ItemProperty -LiteralPath $registryPaths -ErrorAction SilentlyContinue
}

if (Get-LimoInstallation) { throw 'Expected a clean Windows runner.' }
$wingetPath = Get-WinGetPath
if (!$wingetPath) {
    Install-Module -Name Microsoft.WinGet.Client -Repository PSGallery -Scope CurrentUser -Force
    Import-Module Microsoft.WinGet.Client
    Repair-WinGetPackageManager -AllUsers
    $wingetPath = Get-WinGetPath
}
if (!$wingetPath) { throw 'WinGet is unavailable on this runner.' }
Invoke-WinGet --version
# The current WinGet client checks the full schema locally. Older runner clients warn about the new schema header.
Invoke-WinGet validate --manifest $env:WINGET_MANIFEST --ignore-warnings --disable-interactivity
Invoke-WinGet settings --enable LocalManifestFiles
# Limit this disposable runner to the community package source.
Invoke-WinGet source remove --name msstore --disable-interactivity
$settingsDir = Join-Path $env:LOCALAPPDATA 'Packages\Microsoft.DesktopAppInstaller_8wekyb3d8bbwe\LocalState'
New-Item -ItemType Directory -Path $settingsDir -Force | Out-Null
@{network=@{downloader='wininet'}; visual=@{progressBar='disabled'}} |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $settingsDir 'settings.json') -Encoding utf8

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
# Before catalog publication, install from the local manifest to exercise the same Inno upgrade in place.
Invoke-WinGet install --manifest $env:WINGET_MANIFEST --silent --disable-interactivity

$installations = @(Get-LimoInstallation)
if ($installations.Count -ne 1 -or $installations[0].DisplayVersion -ne '1.4.1' -or $installations[0].Publisher -ne 'Avijit Roy') {
    throw 'Expected one registered LIMO 1.4.1 installation.'
}
$exe = Join-Path $installations[0].InstallLocation 'LIMO.exe'
$exeHash = 'D3F6E6388927D54A50E7B82E4D62E0DA058ED288CC8D99B2F7361BAD45C31820'
if ((Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash -ne $exeHash) { throw 'Installed binary hash mismatch.' }
if ((Get-FileHash -LiteralPath $indexFile -Algorithm SHA256).Hash -ne $indexHash) { throw 'The installer modified the existing user library.' }
Write-Output "Verified $env:SCENARIO and preserved the existing test database."

Invoke-WinGet uninstall --product-code $productCode --silent --disable-interactivity
if ((Get-LimoInstallation) -or (Test-Path -LiteralPath $exe)) { throw 'LIMO remained installed after uninstalling.' }
if ((Get-FileHash -LiteralPath $indexFile -Algorithm SHA256).Hash -ne $indexHash) { throw 'Uninstall modified the existing user library.' }
Write-Output 'Verified silent uninstall and user database preservation.'
