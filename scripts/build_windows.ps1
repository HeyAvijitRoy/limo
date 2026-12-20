param(
    [string]$OutputDirectory = 'dist',
    [string]$Python = 'python',
    [string]$Iscc
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $version = & $Python -c 'from limo_project import __version__; print(__version__)'
    if ($LASTEXITCODE -ne 0 -or $version -notmatch '^\d+\.\d+\.\d+$') { throw 'Invalid LIMO version.' }
    $setup = Get-Content -LiteralPath 'installer/limo.iss' -Raw
    if ($setup -notmatch '(?m)^#define LimoVersion "([\d.]+)"\s*$' -or $Matches[1] -ne $version) {
        throw 'The app and Inno Setup versions must match.'
    }
    if (!$Iscc) {
        $command = Get-Command ISCC.exe -ErrorAction SilentlyContinue
        $Iscc = @($command.Source, "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
                  "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe") |
            Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -First 1
    }
    if (!$Iscc) { throw 'Inno Setup 6 was not found. Set -Iscc to the compiler path.' }

    $dist = (New-Item -Path $OutputDirectory -ItemType Directory -Force).FullName
    $work = New-Item -ItemType Directory -Force -Path 'build/windows-release'
    $stage = New-Item -ItemType Directory -Force -Path (Join-Path $work.FullName 'installer')
    $env:PYINSTALLER_CONFIG_DIR = Join-Path $work.FullName 'pyinstaller-cache'
    & $Python scratch/create_icons.py
    if ($LASTEXITCODE -ne 0) { throw 'Could not generate installer artwork.' }
    & $Python -m PyInstaller --noconfirm --distpath $dist --workpath (Join-Path $work.FullName 'pyinstaller') LIMO.spec
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed.' }

    $exeName = "LIMO-$version.exe"
    $setupName = "LIMO_Setup-$version.exe"
    foreach ($asset in @('limo.iss', 'setup-notice.txt', 'logo.ico', 'wizard.bmp', 'wizard_small.bmp')) {
        Copy-Item -LiteralPath "installer/$asset" -Destination $stage.FullName -Force
    }
    Copy-Item -LiteralPath (Join-Path $dist $exeName) -Destination $stage.FullName -Force
    Copy-Item -LiteralPath 'LICENSE' -Destination (Join-Path $stage.FullName 'LICENSE.txt') -Force
    Copy-Item -LiteralPath 'THIRD-PARTY-NOTICES.md' -Destination $stage.FullName -Force
    $stagedLicenses = Join-Path $stage.FullName 'licenses'
    if (Test-Path -LiteralPath $stagedLicenses) { Remove-Item -LiteralPath $stagedLicenses -Recurse -Force }
    Copy-Item -LiteralPath 'licenses' -Destination $stagedLicenses -Recurse
    & $Iscc /Qp "/O$dist" (Join-Path $stage.FullName 'limo.iss')
    if ($LASTEXITCODE -ne 0) { throw 'Inno Setup failed.' }

    @($exeName, $setupName) | ForEach-Object {
        $hash = (Get-FileHash -LiteralPath (Join-Path $dist $_) -Algorithm SHA256).Hash.ToLowerInvariant()
        "$hash  $_"
    } | Set-Content -LiteralPath (Join-Path $dist 'SHA256SUMS.txt') -Encoding ascii
}
finally {
    Pop-Location
}
