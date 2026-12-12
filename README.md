# LIMO

**Free, open-source offline photo organizer and face search for Windows.**

[Get LIMO 1.4.1 for Windows](https://github.com/HeyAvijitRoy/limo/releases/download/v1.4.1/LIMO_Setup-1.4.1.exe) · [Standalone EXE](https://github.com/HeyAvijitRoy/limo/releases/download/v1.4.1/LIMO-1.4.1.exe) · [Website](https://avijitroy.com/limo/) · [User guide](https://avijitroy.com/limo/guide/) · [Changelog](CHANGELOG.md)

![LIMO showing a sample indexed photo library with gallery filters, face-search controls, and a status bar](docs/assets/limo-library.jpg)

LIMO stands for Local Intelligent Media Organizer. It runs on 64-bit Windows and uses local computer vision to organize photos, suggest categories, and find likely face matches from a reference photo. Your photo folders stay on your PC.

## What you can do

- **Browse while LIMO indexes.** Browse Disk shows photos and subfolders directly. Library and Folders show indexed results, with continuous scrolling and on-demand thumbnails.
- **Find photos by face.** Drop a reference photo into Face Search, adjust the tolerance, and confirm or reject results. Feedback refreshes the matches at the current scroll position.
- **Keep scan progress.** LIMO saves your folder and completed index across restarts. Scan Report lists problem files and lets you retry failed items.
- **View photos and EXIF.** Open a photo to see its dimensions and available camera settings, capture date, and lens details. Embedded GPS coordinates appear when you select **Show location**.
- **Work from the tray.** Settings let you choose close-to-tray behavior, a scan interval, and optional launch at Windows sign-in.

Photo credits are listed in the [website user guide](https://avijitroy.com/limo/guide/#screenshot-credits).

## Download and start

1. Run the [Windows installer](https://github.com/HeyAvijitRoy/limo/releases/download/v1.4.1/LIMO_Setup-1.4.1.exe) or open the [standalone EXE](https://github.com/HeyAvijitRoy/limo/releases/download/v1.4.1/LIMO-1.4.1.exe). Both downloads are listed with [SHA-256 checksums](https://github.com/HeyAvijitRoy/limo/releases/download/v1.4.1/SHA256SUMS.txt).
2. Select **Choose Folder** to browse your photos and start indexing. LIMO supports JPEG, PNG, BMP, and WebP.
3. Double-click a photo to open the viewer. Press **I** for Photo Info, or use **Face Search** to find likely matches from a reference photo.

### Upgrade from 1.0.0

Quit LIMO before running the current installer. The [index persistence bug](https://github.com/HeyAvijitRoy/limo/issues/1) is fixed in the current release. If 1.0.0 already lost its temporary index, select your folder again once after upgrading.

### Where your library lives

LIMO stores the index, thumbnails, face embeddings, categories, and feedback in `%LOCALAPPDATA%\LIMO\Library\face_index.db`. Photo processing takes place on your device. See [privacy and local storage](https://avijitroy.com/limo/privacy/) for details.

## Run from source

Use Python 3.12 and the Windows C++ build tools required by `dlib`.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe limo_project\main.py
```

Use `--data-dir PATH` with the source or packaged executable to open a separate local library. Before sending a bug report, check [GitHub Issues](https://github.com/HeyAvijitRoy/limo/issues) and include the app version, Windows version, and reproduction steps.

## Build and test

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

## Project files

- [`limo_project/`](limo_project/) contains the desktop app, indexing engine, UI, and tests.
- [`installer/`](installer/) contains Windows installer sources.
- [`docs/`](docs/) contains the static project website published via GitHub Pages.
- [`research/reproducibility/`](research/reproducibility/) contains the benchmark guide and analysis.
- [`CHANGELOG.md`](CHANGELOG.md) records tagged version history.

Built by [Avijit Roy](https://avijitroy.com/) · [MIT License](LICENSE)
