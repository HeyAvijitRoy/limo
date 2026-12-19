# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from runpy import run_path

from PyInstaller.utils.hooks import collect_data_files

version = run_path(str(Path(SPECPATH) / "limo_project" / "__init__.py"))["__version__"]

datas = []
datas += collect_data_files('face_recognition_models')
datas += collect_data_files('face_recognition')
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
    excludes=[],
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
)
