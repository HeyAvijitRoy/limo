# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from runpy import run_path

from importlib.metadata import distribution

version = run_path(str(Path(SPECPATH) / "limo_project" / "__init__.py"))["__version__"]

# Windows version resource: the same product and publisher names as the installer, so that Windows
# and code-signing services see consistent product metadata on both downloads.
from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable,
                                                 VarFileInfo, VarStruct, VSVersionInfo)
_numbers = tuple(int(part) for part in version.split(".")) + (0,)
version_info = VSVersionInfo(
    ffi=FixedFileInfo(filevers=_numbers, prodvers=_numbers),
    kids=[
        StringFileInfo([StringTable("040904B0", [
            StringStruct("CompanyName", "Avijit Roy"),
            StringStruct("FileDescription", "Local Intelligent Media Organizer (LIMO)"),
            StringStruct("FileVersion", version),
            StringStruct("InternalName", "LIMO"),
            StringStruct("LegalCopyright", "Copyright (c) 2026 Avijit Roy. MIT License; Windows build GPLv3."),
            StringStruct("OriginalFilename", f"LIMO-{version}.exe"),
            StringStruct("ProductName", "Local Intelligent Media Organizer (LIMO)"),
            StringStruct("ProductVersion", version),
        ])]),
        VarFileInfo([VarStruct("Translation", [0x0409, 1200])]),
    ],
)

datas = [
    # only the face models LIMO loads (see limo_project/engine/faces.py), not the 100 MB 68-point model
    (str(distribution('face_recognition_models').locate_file('face_recognition_models/models') / name), 'models')
    for name in ('shape_predictor_5_face_landmarks.dat', 'dlib_face_recognition_resnet_model_v1.dat')
]
datas += [
    ('installer\\logo.png', 'installer'),
    ('installer\\logo.ico', 'installer'),
    # third-party license texts and notices, shown from Help > About and required by the LGPL and GPL
    ('licenses', 'licenses'),
    ('THIRD-PARTY-NOTICES.md', '.'),
    ('LICENSE', '.'),
]


a = Analysis(
    ['limo_project\\main.py'],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["face_recognition"],  # LIMO calls dlib directly; see limo_project/engine/faces.py
    noarchive=False,
    optimize=0,
)
# OpenCV's FFmpeg library only reads video, which LIMO never does; leaving it out saves about
# 28 MB and an LGPL component. tests/test_licenses.py checks it stays out.
a.binaries = [entry for entry in a.binaries if "opencv_videoio_ffmpeg" not in entry[0].lower()]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name=f"LIMO-{version}",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='installer\\logo.ico',
    version=version_info,
)
