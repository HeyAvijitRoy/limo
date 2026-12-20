# Third-party notices

LIMO's own source code is released under the [MIT License](LICENSE). The Windows installer and the
standalone executable also contain the third-party software listed below. Their full license texts
are in the [`licenses/`](licenses/) folder of this repository, and installed copies of LIMO place
the same folder next to `LIMO.exe`.

## How the Windows build is licensed

The Windows build includes **PyQt6, which is licensed under the GNU General Public License,
version 3 (GPLv3) only.** The installer and the standalone executable are therefore distributed
under the terms of the GPLv3. LIMO's own code remains MIT-licensed; the MIT License is compatible
with the GPLv3. The complete corresponding source for a release is the LIMO repository at that
release's tag together with the sources of the components below.

## Components

| Component | Version | License | Source |
|---|---|---|---|
| PyQt6 | 6.11.0 | GPL-3.0-only | https://pypi.org/project/PyQt6/6.11.0/ |
| Qt (via PyQt6-Qt6) | 6.11.1 | LGPL-3.0 | https://download.qt.io/official_releases/qt/6.11/6.11.1/ |
| PyQt6-sip | 13.11.1 | BSD-2-Clause | https://pypi.org/project/PyQt6-sip/13.11.1/ |
| libheif (via pi-heif) | 1.23.0 | LGPL-3.0 | https://github.com/strukturag/libheif/tree/v1.23.0 |
| libde265 (via pi-heif) | 1.1.1 | LGPL-3.0 | https://github.com/strukturag/libde265/tree/v1.1.1 |
| pi-heif | 1.4.0 | BSD-3-Clause (Python code) | https://github.com/bigcat88/pillow_heif |
| LibRaw (via rawpy) | 0.22.2 | LGPL-2.1 (or CDDL-1.0, at the user's choice) | https://github.com/LibRaw/LibRaw/tree/0.22.2 |
| rawpy | 0.28.0 | MIT | https://github.com/letmaik/rawpy/tree/v0.28.0 |
| Pillow | 13.0.0 | MIT-CMU | https://github.com/python-pillow/Pillow |
| OpenCV (opencv-python-headless) | 4.13.0.92 | Apache-2.0, plus the bundled libraries in its third-party notice | https://github.com/opencv/opencv-python |
| NumPy | 2.5.0 | BSD-3-Clause and others listed in its notices | https://github.com/numpy/numpy |
| dlib | 20.0.1 | Boost Software License 1.0 | https://github.com/davisking/dlib |
| face_recognition_models | 0.3.0 | CC0-1.0 | https://github.com/ageitgey/face_recognition_models |
| cryptography | 51.0.1 | Apache-2.0 or BSD-3-Clause | https://github.com/pyca/cryptography |
| cffi | 2.0.0 | MIT | https://github.com/python-cffi/cffi |
| psutil | 7.2.2 | BSD-3-Clause | https://github.com/giampaolo/psutil |
| Python runtime | 3.12.10 | PSF License | https://www.python.org/downloads/release/python-31210/ |
| PyInstaller bootloader | 6.21.0 | GPL-2.0-or-later with the bootloader exception | https://github.com/pyinstaller/pyinstaller |

The GCC runtime libraries bundled with pi-heif (`libgcc_s_seh`, `libstdc++`, `libwinpthread`)
are covered by the GCC Runtime Library Exception. rawpy bundles Microsoft's OpenMP runtime
(`vcomp140.dll`), which Microsoft permits to be redistributed with applications.

rawpy's LibRaw is built without LibRaw's optional GPL demosaic packs.

## LGPL libraries

Qt, libheif, libde265 and LibRaw are used as separate dynamic libraries (DLLs). You may replace them
with modified versions by building LIMO from source with your own builds of these libraries; the
standalone executable unpacks them to a temporary folder when it starts. Their source code is
available at the links above, and on request from the LIMO project.

## Not included

OpenCV's Python package normally contains an FFmpeg library for reading video. LIMO does not use
video, so the Windows build leaves that library out.

## Face model data

The face models come from face_recognition_models and are dedicated to the public domain (CC0).
LIMO ships two of them: the 5-point landmark model and the face recognition model. It does not
ship dlib's 68-point landmark model, which was trained on the iBUG 300-W dataset, whose terms
restrict commercial use.
