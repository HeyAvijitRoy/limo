# 🔮 LIMO — Local Intelligent Media Organizer

[![OS - Windows](https://img.shields.io/badge/OS-Windows-blue?style=for-the-badge&logo=windows)](https://microsoft.com)
[![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)](https://python.org)
[![PyQt6](https://img.shields.io/badge/GUI-PyQt6-darkgreen?style=for-the-badge&logo=qt)](https://www.riverbankcomputing.com/software/pyqt/)
[![License - MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![Offline](https://img.shields.io/badge/Privacy-100%25%20Offline-brightgreen?style=for-the-badge)](https://github.com)
[![Download LIMO](https://img.shields.io/badge/Download-LIMO%20v1.0.0-brightgreen?style=for-the-badge&logo=github)](https://github.com/HeyAvijitRoy/limo/releases/tag/v1.0.0)

A premium, privacy-focused desktop utility designed to index, organize, filter, and search your personal photo library entirely offline. LIMO leverages local computer vision models, heuristics, and reinforcement learning loops to cluster faces and auto-categorize media without ever connecting to the internet.

Built by <a href="https://avijitroy.com" target="_blank" rel="noopener noreferrer">Avijit Roy</a>.

See the [changelog](CHANGELOG.md) for version history.

---

## 🌟 Key Features

*   **🧠 Local Face Recognition**: Extracts and compares $128$-dimensional face embeddings using local HOG-based models ($0\%$ cloud footprint).
*   **👍 Reinforcement Feedback Loops**: Rating a low-confidence match (👍/👎) expands the reference template cluster dynamically or blacklists the face from results.
*   **👥 Face-Count Auto-Categorization**: Heuristically classifies photos into Portrait ($1$ face), Couple ($2$ faces), Group ($3+$ faces), and Landscape ($0$ faces, with sky/nature color profile checks).
*   **🔄 Reinforcement Override Learning**: Remembers manual category corrections and normalizes features (aspect ratio, face count, skin percentages, line/text counts, and sky/nature percent) to dynamically override future classifications of similar photos.
*   **🧠 Explorer Multi-Selection**: Left-click to select multiple image tiles with a beautiful glowing highlight. Right-click to change the category for all selected photos in bulk.
*   **📂 Yellow Directory Navigation**: Switch between flat library grids and yellow grouped folder cards showing file counts. Navigate directories with natural double-clicks.
*   **🎨 Tactile Hover highlights**: Interactive color-shifted hover animations for Pills, folder tiles (gold), navigation buttons (grey), and image tiles (purple).
*   **⚡ Continuous Gallery**: Scroll through photos and search results. LIMO loads nearby thumbnails in the background and renders only the visible rows and a small buffer.
*   **🔄 Live Scan Refreshing**: Autosync and live refresh during folder scans showing photos in the grid in real-time.
*   **📥 System Tray Minimization**: Minimizing LIMO docks it safely to your Windows system tray, displaying notification bubbles for auto-index completions.
*   **⚡ Windows Unicode Resilient**: Fully supports spaces, non-ASCII characters, and emojis in system paths via memory buffer encoding.
*   **🔒 Resource Constrained**: Bounds memory use with downscaled images, a limited number of analysis workers, and paged thumbnails.

---

## ⚙️ Architecture & Technical Highlights

```mermaid
graph TD
    A[Local Media Folder] -->|Scan / os.scandir| B[Background Sync Engine]
    B -->|Compare modification times| C{Cached in DB?}
    C -->|Yes: Skip| D[Ready to Display]
    C -->|No: Read & Decode| E[Vision Pipeline]
    E -->|HOG Face Detector| F[128-d Embedding Extractor]
    E -->|Edge Density Heuristics| G[Category Classifier]
    E -->|Downscale PIL| H[JPEG Thumbnail Blob]
    F & G & H -->|Save| I[(SQLite Local Database)]
    I -->|Query| J[Interactive PyQt6 GUI]
    J -->|👍/👎 feedback| I
```

### 1. Vectorized Search Matching (Reinforced Clustering)
When a user clicks 👍 (Thumbs Up) on a low-confidence match (< 60% confidence), that face's vector is appended as an additional search template. Distance queries calculate the minimum Euclidean distance between the target and all active templates in a single broadcasted NumPy pass:
$$\text{Distance}_{i} = \min_{j} \left( \sqrt{\sum (V_{i} - T_{j})^2} \right)$$
When a user clicks 👎 (Thumbs Down), the face is blacklisted, immediately excluding it from results.

### 2. Auto-Categorization Heuristics
Media files are classified dynamically based on a multi-feature computer vision pipeline:
-   **Portrait**: Triggered when $1$ or more faces are detected. Also includes a skin-tone fallback detector (operating in HSV space) looking at the central concentration of skin pixels, helping to capture people photos even if faces are tilted, turned away, or partially obscured.
-   **Documents**: Scanned for substantial blocks of text. Edge contours are extracted via Canny filtering and then horizontally closed with a wide morphological kernel to merge characters into lines. If 5 or more text-like contours are found, it is classified as a Document.
-   **Landscape**: Triggered for wide aspect ratio images ($w/h \ge 1.2$). It divides the top $30\%$ of the image into three horizontal segments and checks for continuous sky smoothness (low edge density) and blue/white sky color profile. If there are continuous sky columns and nature colors (green/brown) in the bottom $70\%$, it classifies as a Landscape. This prevents people standing in the frame from triggering false landscapes.

### 3. Persistent indexing and large libraries

LIMO stores its per-user index, selected media folder, manual categories, and face-match feedback in `%LOCALAPPDATA%\LIMO\Library\face_index.db`. The library opens from disk on launch and checks for changes in the background. Unchanged photos skip image decoding and face analysis. If you stop a scan, the next scan resumes from results already committed. If a folder is unavailable, its saved results are kept.

New and changed photos show their thumbnails before face analysis completes. **Browse Disk** lists the selected folder directly and reads thumbnails on demand, so you can open photos while indexing runs. Double-click a photo to open the viewer. Use Left and Right to move between photos in the current view. Open **Info** or press **I** to view dimensions, date taken, camera, lens, and exposure settings when available. If the photo contains GPS information, **Show location** displays the coordinates locally.

The gallery loads thumbnails as you scroll. Face-match feedback updates the results where you are. LIMO opens maximized on first launch and remembers your window layout. Use the Face Search button to hide or show that panel and Ctrl+F to focus the filename filter.

The bottom status bar shows gallery and scan counts, progress, Pause, Stop, and Scan Report. The progress bar shows a percentage after discovery and holds its position when paused. Open **Scan Report** for elapsed time, counts, and unresolved issues with their path, stage, and reason. Reports survive restart. **Retry Failed Items** retries failed photos and checks previously inaccessible subfolders.

In **Settings**, you can choose the background scan interval, turn close-to-tray on or off, open local storage, and enable Windows sign-in launch. Sign-in launch is off by default and is available in the packaged app with the default library. Use **Quit LIMO** from the Library menu or tray icon to fully exit. Local diagnostic logs are kept beside the database.

When running from source, LIMO imports an existing `limo_project/face_index.db` into the default data directory on first launch. Source and packaged builds also accept `--data-dir PATH` to open a separate local library.

Use the production scanner to compare fresh and cached indexing on the same folder.

```powershell
python scripts/benchmark_library.py "D:\Photos\Benchmark" --workers 1
python scripts/benchmark_library.py "D:\Photos\Benchmark" --workers 4
```

---

## 🚀 Getting Started

### 📋 Prerequisites
-   **Python 3.12+**
-   **Windows C++ Build Tools** (Required to compile `dlib` during installation)

### 🔧 Installation

1.  **Clone this repository** (or download the source directory).
2.  **Create and activate a virtual environment**:
    ```powershell
    python -m venv .venv
    .venv\Scripts\activate
    ```
3.  **Install dependencies**:
    ```powershell
    pip install -r requirements.txt
    ```

### 💻 Running the Application
Launch LIMO from your active shell:
```powershell
python limo_project/main.py
```

### 📦 Building the Windows Installer

Requires [Inno Setup 6](https://jrsoftware.org/isinfo.php) installed, plus the venv from above with `pyinstaller` installed (`pip install pyinstaller`).

Install Inno Setup 6 from PowerShell if it is not already installed:
```powershell
winget install --id JRSoftware.InnoSetup -e --source winget --accept-package-agreements --accept-source-agreements
```

Before compiling the installer, locate `ISCC.exe`. Inno Setup may install system-wide under `Program Files` or per-user under `%LOCALAPPDATA%`:
```powershell
$ISCC = (Get-Command ISCC.exe -ErrorAction SilentlyContinue).Source
if (-not $ISCC) {
    $ISCC = @(
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $ISCC) {
    throw "ISCC.exe not found. Install Inno Setup 6 or set `$ISCC to the full compiler path."
}
```

From the project root, in PowerShell:
```powershell
# 1. Build the app exe via the project venv (use the venv's python, not a global
#    install — a global Python environment with unrelated heavy packages can
#    bloat the build by bundling things LIMO doesn't need)
Remove-Item -Recurse -Force build, dist -ErrorAction SilentlyContinue
.venv\Scripts\python.exe -m PyInstaller --noconfirm LIMO.spec

# 2. Copy the freshly built exe into the installer folder
$LimoVersion = & .venv\Scripts\python.exe -c "from limo_project import __version__; print(__version__)"
Copy-Item "dist\LIMO-$LimoVersion.exe" installer\ -Force

# 3. Compile the installer with Inno Setup
& $ISCC installer\limo.iss
```
The build produces `dist\LIMO-<version>.exe` and `installer\LIMO_Setup-<version>.exe`. The installer uses `LIMO.exe` as the installed filename so Windows shortcuts and startup entries continue working. The final setup screen has **Launch LIMO** checked by default. Clear the checkbox before choosing **Finish** to close setup without opening the app.

If `installer/logo.png` changes, regenerate the derived icon/wizard images first:
```powershell
.venv\Scripts\python.exe scratch\create_icons.py
```
This produces `logo.ico`, `wizard.bmp`, and `wizard_small.bmp` in `installer/`, which `limo.iss` and `LIMO.spec` reference.

### 🖱️ User Instructions
1.  **Select Media Folder**: Click **Choose Folder** to open the folder in Browse Disk and start indexing.
2.  **Toggle Views**: Use the **Library** pill for a flat view of all images, or **Folders** for relative subdirectory browsing.
3.  **Perform Face Searches**: Drag & drop or click the face drop zone to select a reference profile image. Adjust the **Strictness Tolerance** slider to expand/refine results.
4.  **Refine Search Models**: Press 👍 or 👎 on images with lower confidence scores to train the local multi-reference cluster.
5.  **Run in the Tray**: Closing the window keeps LIMO running in the Windows system tray by default. Double-click the tray icon to reopen it, or choose Quit LIMO to exit.

---

## 📁 Repository Structure

*   `limo_project/`
    *   `engine/`
        *   `database.py` — Local SQLite relational DB manager with Cascade-Delete logic.
        *   `vision_core.py` — Traversal generator, downscaling calculations, and face distance models.
    *   `ui/`
        *   `main_window.py` — Main PyQt6 application UI, layouts, pills, sorting, and event filters.
    *   `tests/`
        *   `test_vision_core.py` — Pytest suite covering categorizations, caching, sorting, and reinforcement feedback.
    *   `main.py` — App bootstrap file.
*   `LICENSE` — MIT License.

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
