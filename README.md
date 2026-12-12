<p align="center">
  <img src="docs/assets/limo-mark.webp" width="88" height="88" alt="">
</p>

<h1 align="center">LIMO</h1>
<p align="center"><strong>Free, open-source photo organizer with offline face search for Windows.</strong></p>

<p align="center">
  <a href="https://github.com/HeyAvijitRoy/limo/releases/download/v1.4.1/LIMO_Setup-1.4.1.exe"><img alt="Get LIMO 1.4.1 for Windows" src="https://img.shields.io/badge/Windows%20installer-1.4.1-15599B?style=for-the-badge"></a>
  <a href="https://github.com/HeyAvijitRoy/limo/releases/download/v1.4.1/LIMO-1.4.1.exe"><img alt="Standalone EXE" src="https://img.shields.io/badge/Standalone%20EXE-15599B?style=for-the-badge"></a>
</p>

<p align="center">
  <a href="https://avijitroy.com/limo/"><img alt="Website" src="https://img.shields.io/badge/Website-36475A?style=for-the-badge"></a>
  <a href="https://avijitroy.com/limo/guide/"><img alt="User guide" src="https://img.shields.io/badge/User%20guide-36475A?style=for-the-badge"></a>
  <a href="CHANGELOG.md"><img alt="Changelog" src="https://img.shields.io/badge/Changelog-36475A?style=for-the-badge"></a>
</p>

<p align="center">
  <img src="docs/assets/limo-library.jpg" width="820" alt="LIMO browsing a sample photo library with Face Search and the scan status bar visible">
</p>

## What LIMO does

- **Browse while indexing.** Open a folder and start viewing photos immediately.
- **Find photos by face.** Start with a reference photo and adjust the match tolerance. [See the walkthrough](https://avijitroy.com/limo/#face-search).
- **Resume scans.** Keep your index across restarts and retry problem files from Scan Report.
- **View EXIF.** Check the camera, lens, capture date, and exposure settings when available.

## Quick start

1. Run the installer or open the standalone EXE on 64-bit Windows. [Verify your download](https://github.com/HeyAvijitRoy/limo/releases/download/v1.4.1/SHA256SUMS.txt).
2. Select **Choose Folder**. LIMO browses and indexes JPEG, PNG, BMP, and WebP photos.
3. Double-click a photo to open it. Press **I** for Photo Info or use **Face Search** to find matches.

Photo processing and the search index stay on your PC. [Privacy and local storage](https://avijitroy.com/limo/privacy/)

## Help

If LIMO 1.0.0 lost your index, install the current version and select your folder again once. [Original restart issue](https://github.com/HeyAvijitRoy/limo/issues/1)

For other problems, include your LIMO version, Windows version, and the steps to reproduce the issue. [Report a problem](https://github.com/HeyAvijitRoy/limo/issues)

<details>
<summary>Build, test, and benchmark LIMO</summary>

### Run from source

The desktop app and tests are in [limo_project/](limo_project/). The Windows installer sources are in [installer/](installer/).

From the repository root, use Python 3.12 and the Windows C++ build tools required by `dlib`.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe limo_project\main.py
```

Use `--data-dir PATH` with the source or packaged executable to open a separate local library.

### Build and test

Install [Inno Setup 6](https://jrsoftware.org/isinfo.php) on Windows and make `ISCC.exe` available on your PATH. Regenerate the installer graphics from `installer/logo.png` before building if the generated files are missing.

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m pip install pyinstaller
.venv\Scripts\python.exe scratch\create_icons.py
.venv\Scripts\python.exe -m PyInstaller --noconfirm LIMO.spec

$LimoVersion = & .venv\Scripts\python.exe -c "from limo_project import __version__; print(__version__)"
Copy-Item "dist\LIMO-$LimoVersion.exe" installer\ -Force
& ISCC.exe installer\limo.iss
```

The versioned executable is built as `dist\LIMO-<version>.exe`. Inno Setup writes `installer\LIMO_Setup-<version>.exe` and uses `LIMO.exe` as the installed filename for Windows shortcuts and startup settings.

### Reproduce performance measurements

Compare fresh and cached scans on the same folder with the production scanner. The benchmark creates a separate temporary database.

```powershell
.venv\Scripts\python.exe scripts\benchmark_library.py "D:\Photos\Benchmark" --workers 1
.venv\Scripts\python.exe scripts\benchmark_library.py "D:\Photos\Benchmark" --workers 4
```

The [reproducibility guide](research/reproducibility/README.md) covers the benchmark datasets, analysis notebook, and historical run artifacts.

</details>

Built by [Avijit Roy](https://avijitroy.com/) · [MIT License](LICENSE) · [Screenshot credits](https://avijitroy.com/limo/guide/#screenshot-credits)
