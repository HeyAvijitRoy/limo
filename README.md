<p align="center">
  <img src="docs/assets/limo-mark.webp" width="88" height="88" alt="">
</p>

<h1 align="center">LIMO</h1>
<p align="center"><strong>Local Intelligent Media Organizer</strong></p>
<p align="center">Free, open-source photo organizer and offline face search for Windows.</p>
<p align="center">Picasa’s local browsing and face search inspired LIMO. This independent project is unaffiliated with Google.</p>

<p align="center">
  <a href="https://github.com/HeyAvijitRoy/limo/releases/download/v1.7.3/LIMO_Setup-1.7.3.exe"><img alt="Windows installer, version 1.7.3" src="https://img.shields.io/badge/Windows%20installer-1.7.3-15599B?style=for-the-badge"></a>
  <a href="https://github.com/HeyAvijitRoy/limo/releases/download/v1.7.3/LIMO-1.7.3.exe"><img alt="Standalone EXE" src="https://img.shields.io/badge/Standalone%20EXE-15599B?style=for-the-badge"></a>
</p>

<p align="center">
  <a href="https://avijitroy.com/limo/"><img alt="Website" src="https://img.shields.io/badge/Website-36475A?style=for-the-badge"></a>
  <a href="https://avijitroy.com/limo/guide/"><img alt="User guide" src="https://img.shields.io/badge/User%20guide-36475A?style=for-the-badge"></a>
  <a href="CHANGELOG.md"><img alt="Changelog" src="https://img.shields.io/badge/Changelog-36475A?style=for-the-badge"></a>
  <a href="#support-and-license"><img alt="Support LIMO" src="https://img.shields.io/badge/Support%20LIMO-36475A?style=for-the-badge"></a>
</p>

<p align="center">
  <a href="https://github.com/HeyAvijitRoy/limo/releases"><img alt="Total downloads" src="https://img.shields.io/github/downloads/HeyAvijitRoy/limo/total?label=Downloads&color=15599B"></a>
  <a href="https://opensource.org/license/mit"><img alt="OSI Approved License" src="https://img.shields.io/badge/OSI-MIT%20License-green"></a>
</p>

<p align="center">
  <img src="docs/assets/limo-library.jpg" width="820" alt="LIMO browsing a sample photo library with Face Search and the scan status bar visible">
</p>

## 🌟 Key Features

- **Browse while indexing.** Open photos and subfolders immediately in **Browse Disk**. In the indexed views, use **Library** for a flat gallery or **Folders** for folder-by-folder navigation.
- **Offline face search.** Drop in a reference photo and move **Matching** between strict and relaxed to control which likely matches appear. [Read the face-search guide](https://avijitroy.com/limo/face-search/).
- **Face search that learns from your answers.** Confirm or reject any result, answer many selected photos at once, or choose **Wrong face…** when LIMO marked someone else in a photo. Rejected faces hide their lookalikes, matching tunes itself for each person, and **Review matches** asks about the faces LIMO is least sure of. [How it works](https://avijitroy.com/limo/face-search/#faq).
- **Automatic categories.** LIMO suggests Portrait, Couple, Group, Landscape, and Documents categories. Select multiple photos to change their category together, and LIMO can apply saved corrections to similar photos. Selected tiles stay highlighted while you work.
- **Persistent library and resumable scans.** The selected folder, index, and feedback survive restarts. Scans reuse completed work, skip unchanged files, and preserve saved results if a drive is unavailable.
- **Continuous scrolling.** Thumbnails load on demand as you move through folders and face-search results. New photos can appear in the gallery while face analysis is still running.
- **Progress, pause, and retry.** The status bar shows counts and scan progress. Pause or stop a scan, or open **Scan Report** to see the affected path, stage, and reason and retry failed items.
- **Photo viewer with EXIF.** Use the arrow keys to move through results. Open **Info** to see image dimensions, capture date, camera, lens, and exposure settings when available. **Show location** reveals embedded GPS coordinates on your device.
- **Windows desktop controls.** Use **Ctrl+F** to focus the filename filter. LIMO remembers the window layout and Face Search panel visibility. Settings include automatic scan intervals, close-to-tray behavior, and optional launch at Windows sign-in.
- **Windows filename support.** Browse and index photos in paths with spaces, accented characters, and other Unicode text.
- **Local processing.** Indexing, face comparisons, category suggestions, and metadata reads happen on your PC. [Privacy and local storage](https://avijitroy.com/limo/privacy/).

## Latest release 1.7.3

**Library → Reset Library Index** now erases face data from the library database file. Earlier versions deleted the index entries but left face encodings and thumbnails readable in the file until the space was reused. LIMO now overwrites everything it deletes from the index and compacts the database when you reset it. [1.7.3 release notes](https://github.com/HeyAvijitRoy/limo/releases/tag/v1.7.3)

### Setup notice in 1.7.2

Windows Setup now introduces LIMO and explains its licenses, warranty, and privacy. It installs the license texts and third-party notices alongside the app. [1.7.2 release notes](https://github.com/HeyAvijitRoy/limo/releases/tag/v1.7.2)

### Face review fix in 1.7.1

**Review matches** now prevents you from saving feedback for a different face when an edited or replaced photo no longer contains the indexed face. If LIMO asks you to skip the photo, scan its folder again to refresh the index. [1.7.1 release notes](https://github.com/HeyAvijitRoy/limo/releases/tag/v1.7.1)

### Highlights from 1.7.0

- **Camera RAW, iPhone HEIC and TIFF.** Index, search and view DNG, CR2, CR3, NEF, NRW, ARW, RAF, ORF, RW2, PEF, and SRW, HEIC and HEIF (including Canon HIF), and TIFF scans.
- **Face search that learns from your answers**, with the matched face marked on every result and **Wrong face…** to pick the right one.
- **Filter by file type.** Show only JPEG, HEIC, RAW, TIFF or another type of photo.
- **Lighter and smoother.** About 77 MB less memory per process, a 40% smaller download, and smooth scrolling while LIMO scans.

Every change, version by version, is in the [changelog](CHANGELOG.md). Downloads and notes for each release are on [GitHub Releases](https://github.com/HeyAvijitRoy/limo/releases).

## Getting started

1. Run the Windows installer or open the standalone EXE on 64-bit Windows. [SHA-256 checksums](https://github.com/HeyAvijitRoy/limo/releases/download/v1.7.3/SHA256SUMS.txt) You can also install with winget: `winget install AvijitRoy.LIMO`
2. Select **Choose Folder**. LIMO opens **Browse Disk** and starts indexing JPEG, PNG, BMP, WebP, TIFF, HEIC, HEIF (including Canon HIF), and camera RAW photos (DNG, CR2, CR3, NEF, NRW, ARW, RAF, ORF, RW2, PEF, and SRW).
3. Double-click a photo to open the viewer. Press **I** for Photo Info, or open **Face Search** and choose a reference photo to look for matches in the index.
4. If you close the window with close-to-tray enabled, double-click the tray icon to return. Choose **Quit LIMO** from the tray or Library menu to exit.

If LIMO is already installed, choose **Help → Check for Updates** to upgrade in place. LIMO verifies the release signature and installer hash before installing an update you approve.

## Photo workflows

- **Save people.** In Face Search, choose a face from a reference photo and select **Save as Person**. Pick a saved name to reopen its matches, or use the adjacent menu to rename or remove it.
- **Inspect and compare.** Select a photo and use **Info** beside the gallery controls. Select two photos and choose **Compare** for side-by-side review with optional synchronized zoom and pan.
- **Group and save views.** Use **Views** to group indexed photos by capture month, filter to favorites, or save the current category, folder, filename filter, and sort. Right-click a photo to mark it as a favorite.
- **Find duplicates.** Click **Find Duplicates** for byte-identical copies or visually similar candidates in the current folder and its subfolders. Select two rows to compare them. The review leaves the photo files untouched.

## Architecture and technical highlights

~~~mermaid
flowchart LR
    A["Selected photo folder"] --> B["Browse Disk"]
    A --> C["Background scanner"]
    C --> D{"Completed index entry still current?"}
    D -->|Yes| E["Reuse stored result"]
    D -->|No| F["Decode and create preview"]
    F --> G["Analyze faces and suggest categories"]
    G --> H[("Local SQLite index")]
    E --> H
    H --> I["Library, Folders, and Face Search"]
    I -->|Feedback and category corrections| H
~~~

### Face matching

LIMO compares 128-dimensional face embeddings with Euclidean distance in bounded NumPy batches. For a given reference, confirmed faces become additional comparison examples, and rejected faces are excluded from that search.

### Photo categories and large libraries

The indexer combines detected face counts with image features such as aspect ratio, edge patterns, and color cues. Saved manual category corrections can influence later suggestions. The scanner bounds parallel analysis, and the gallery renders only the rows near the current scroll position.

### Local database

LIMO saves the folder selection, thumbnails, face embeddings, categories, and feedback in `%LOCALAPPDATA%\LIMO\Library\face_index.db`. Completed analysis is committed per photo so restarting an interrupted scan can reuse its progress. Source launches also support importing an earlier source-run index into the default data directory.

## Run from source

The desktop app and tests are in [limo_project/](limo_project/). The Windows installer sources are in [installer/](installer/).

Use Python 3.12 and the Windows C++ build tools required by `dlib`. Run these commands from the repository root.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe limo_project\main.py
```

Use `--data-dir PATH` with the source or packaged executable to open a separate local library.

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

The versioned executable is built as `dist\LIMO-<version>.exe`. Inno Setup writes `installer\LIMO_Setup-<version>.exe` and uses `LIMO.exe` as the installed filename for Windows shortcuts and startup settings. **Launch LIMO** is checked by default on the final setup screen.

## Benchmark indexing

Compare fresh and cached scans on the same folder with the production scanner. The benchmark creates a separate temporary database.

```powershell
.venv\Scripts\python.exe scripts\benchmark_library.py "D:\Photos\Benchmark" --workers 1
.venv\Scripts\python.exe scripts\benchmark_library.py "D:\Photos\Benchmark" --workers 4
```

The [reproducibility guide](research/reproducibility/README.md) covers the benchmark datasets, analysis notebook, and historical run artifacts.

## Support and license

LIMO's own source code is MIT-licensed. The Windows installer and standalone EXE are distributed under GPLv3 because they include PyQt6. See the [MIT License](LICENSE) and [third-party notices](THIRD-PARTY-NOTICES.md) for details.

[Report security vulnerabilities privately](SECURITY.md).

For a bug report, include the LIMO version, Windows version, and steps to reproduce it. If you include Scan Report details, remove personal paths first. [GitHub Issues](https://github.com/HeyAvijitRoy/limo/issues)

<h3 align="center">Support LIMO</h3>
<p align="center">LIMO is free, open source, and ad-free. If it’s saved you time, buying me a coffee helps me keep improving it.</p>

<p align="center">
  <a href="https://ko-fi.com/heyavijitroy"><img alt="Support LIMO on Ko-fi" src="https://img.shields.io/badge/Ko--fi-99423D?style=for-the-badge&amp;logo=kofi&amp;logoColor=white"></a>
  <a href="https://www.paypal.com/donate/?business=BH8LPC5J78KAQ&amp;no_recurring=0&amp;item_name=LIMO+is+free%2C+open+source%2C+and+ad-free.+If+it%E2%80%99s+saved+you+time%2C+buying+me+a+coffee+helps+me+keep+improving+it.&amp;currency_code=USD"><img alt="Support LIMO with PayPal" src="https://img.shields.io/badge/PayPal-273B66?style=for-the-badge&amp;logo=paypal&amp;logoColor=white"></a>
</p>

<p align="center">
  <a href="https://avropi.com/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/images/by-avropi-labs-for-dark.svg">
      <img src=".github/images/by-avropi-labs-for-light.svg" alt="by AvroPi Labs" width="234" height="44">
    </picture>
  </a>
</p>

<p align="center">
  Built by <a href="https://avijitroy.com/">Avijit Roy</a> · <a href="LICENSE">MIT License</a> · <a href="THIRD-PARTY-NOTICES.md">Third-party notices</a> · <a href="https://avijitroy.com/limo/guide/#screenshot-credits">Screenshot credits</a>
</p>
