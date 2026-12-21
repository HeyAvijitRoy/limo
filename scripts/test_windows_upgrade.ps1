param(
    [Parameter(Mandatory)][ValidateSet('1.4.1', '1.5.0', '1.7.0', '1.7.1', '1.7.2')][string]$PriorVersion,
    [string]$OutputDirectory = 'dist'
)

$ErrorActionPreference = 'Stop'
if ($env:GITHUB_ACTIONS -ne 'true' -or $env:RUNNER_ENVIRONMENT -ne 'github-hosted') {
    throw 'Run this machine-scope installation test on a disposable GitHub-hosted Windows runner.'
}

$registryName = '{D1C083BE-2D12-4AB5-AA04-170BF1AE1CFD}_is1'
$records = @(
    "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\$registryName",
    "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\$registryName"
)

function Get-Installation {
    Get-ItemProperty -LiteralPath $records -ErrorAction SilentlyContinue
}

function Install-Version($installer, $version) {
    $log = Join-Path $env:RUNNER_TEMP "limo-setup-$version.log"
    $process = Start-Process -FilePath $installer -ArgumentList '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', "/LOG=`"$log`"" -PassThru -WindowStyle Hidden
    if (!$process.WaitForExit(120000) -or $process.ExitCode -ne 0) {
        if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log -Tail 35 | Write-Host }
        throw "Setup for $version failed or timed out."
    }
    $found = @(Get-Installation)
    if ($found.Count -ne 1 -or $found[0].DisplayVersion -ne $version) {
        throw "Expected one registered installation of LIMO $version."
    }
    return $found[0]
}

$libraryDirectory = Join-Path $env:LOCALAPPDATA 'LIMO\Library'
if ((Get-Installation) -or (Test-Path -LiteralPath $libraryDirectory)) { throw 'Expected a clean runner.' }
$version = python -c 'from limo_project import __version__; print(__version__)'
if ($LASTEXITCODE -ne 0 -or $version -notmatch '^\d+\.\d+\.\d+$') { throw 'Invalid LIMO version.' }

$hashes = @{
    '1.4.1' = '66f14b3a95c61bd51c030edc2a56e0764a2a89812c7d04d3a78a5e856bde91ec'
    '1.7.0' = '18d992975dfea34ec3225411afd2888b4622c6bdf93b9e777432fd187a970849'
    '1.7.1' = '764f4e1a7b87223b1464b4950698e0de88cf85efddbb9d1e9b322c727170651f'
    '1.7.2' = 'c662cd13c7091acbe6b574dbd3d83f7e2f8841b7c3a5450b36957219274ba4ac'
    '1.5.0' = '49f4b88262b915bd215218f151e4eddab21aab47175f3a3e36c3cb3bd8762977'
}
$prior = Join-Path $env:RUNNER_TEMP "LIMO_Setup-$PriorVersion.exe"
Invoke-WebRequest -Uri "https://github.com/HeyAvijitRoy/limo/releases/download/v$PriorVersion/LIMO_Setup-$PriorVersion.exe" -OutFile $prior
if ((Get-FileHash -LiteralPath $prior -Algorithm SHA256).Hash -ne $hashes[$PriorVersion]) {
    throw "Published LIMO $PriorVersion installer hash mismatch."
}
$old = Install-Version $prior $PriorVersion

New-Item -ItemType Directory -Path $libraryDirectory -Force | Out-Null
$env:LIMO_TEST_INDEX = Join-Path $libraryDirectory 'face_index.db'
python scripts/check_library_upgrade.py seed prior $env:LIMO_TEST_INDEX $PriorVersion
if ($LASTEXITCODE -ne 0) { throw 'Could not prepare the test library.' }
$databaseHash = (Get-FileHash -LiteralPath $env:LIMO_TEST_INDEX -Algorithm SHA256).Hash

$dist = (Resolve-Path -LiteralPath $OutputDirectory).Path
$current = Install-Version (Join-Path $dist "LIMO_Setup-$version.exe") $version
if ($current.InstallLocation -ne $old.InstallLocation) { throw 'Expected setup to upgrade in place.' }
foreach ($license in @('LICENSE.txt', 'licenses\PyQt6\LICENSE', 'THIRD-PARTY-NOTICES.md')) {
    if (!(Test-Path -LiteralPath (Join-Path $current.InstallLocation $license) -PathType Leaf)) {
        throw "Setup did not install $license."
    }
}
$installed = Join-Path $current.InstallLocation 'LIMO.exe'
if ((Get-FileHash -LiteralPath $installed -Algorithm SHA256).Hash -ne
    (Get-FileHash -LiteralPath (Join-Path $dist "LIMO-$version.exe") -Algorithm SHA256).Hash) {
    throw 'The installed application differs from the packaged executable.'
}
if ((Get-FileHash -LiteralPath $env:LIMO_TEST_INDEX -Algorithm SHA256).Hash -ne $databaseHash) {
    throw 'Setup modified the user library database.'
}

$process = Start-Process -FilePath $installed -ArgumentList '--help' -PassThru -WindowStyle Hidden
if (!$process.WaitForExit(90000) -or $process.ExitCode -ne 0) { throw 'Installed LIMO did not pass the startup check.' }
python scripts/check_library_upgrade.py verify . $env:LIMO_TEST_INDEX $version
if ($LASTEXITCODE -ne 0) { throw 'Library migration failed.' }
Write-Output "Verified the upgrade from $PriorVersion to $version, the installed executable, and the preserved library."
