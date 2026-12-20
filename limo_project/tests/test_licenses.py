"""Third-party notices stay accurate, complete and bundled."""

import re
from importlib.metadata import version
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTICES = (ROOT / "THIRD-PARTY-NOTICES.md").read_text(encoding="utf-8")
SPEC = (ROOT / "LIMO.spec").read_text(encoding="utf-8")
INSTALLER = (ROOT / "installer" / "limo.iss").read_text(encoding="utf-8")


def notice_version(component):
    row = next(line for line in NOTICES.splitlines() if line.startswith(f"| {component} "))
    return row.split("|")[2].strip()


@pytest.mark.parametrize("component, installed", [
    ("PyQt6", lambda: version("PyQt6")),
    ("Qt (via PyQt6-Qt6)", lambda: version("PyQt6-Qt6")),
    ("PyQt6-sip", lambda: version("PyQt6-sip")),
    ("pi-heif", lambda: version("pi-heif")),
    ("rawpy", lambda: version("rawpy")),
    ("Pillow", lambda: version("pillow")),
    ("OpenCV (opencv-python-headless)", lambda: version("opencv-python-headless")),
    ("NumPy", lambda: version("numpy")),
    ("dlib", lambda: version("dlib")),
    ("face_recognition_models", lambda: version("face_recognition_models")),
    ("cryptography", lambda: version("cryptography")),
    ("cffi", lambda: version("cffi")),
    ("psutil", lambda: version("psutil")),
    ("PyInstaller bootloader", lambda: version("pyinstaller")),
])
def test_notices_name_the_installed_versions(component, installed):
    assert notice_version(component) == installed(), \
        f"Update THIRD-PARTY-NOTICES.md and run scripts/collect_licenses.py for {component}"


def test_notices_name_the_heic_libraries_actually_bundled():
    import pi_heif

    info = pi_heif.libheif_info()
    libde265 = info["decoders"]["libde265"].rsplit(" ", 1)[-1]
    assert notice_version("libheif (via pi-heif)") == info["libheif"]
    assert notice_version("libde265 (via pi-heif)") == libde265
    assert f"libheif/tree/v{info['libheif']}" in NOTICES
    assert f"libde265/tree/v{libde265}" in NOTICES


def test_notices_name_the_libraw_actually_bundled():
    rawpy = pytest.importorskip("rawpy")

    libraw = ".".join(map(str, rawpy.libraw_version))
    assert notice_version("LibRaw (via rawpy)") == libraw
    assert f"LibRaw/tree/{libraw}" in NOTICES
    assert not rawpy.flags["DEMOSAIC_PACK_GPL2"] and not rawpy.flags["DEMOSAIC_PACK_GPL3"]


def test_notices_state_how_the_windows_build_is_licensed():
    assert "GPLv3" in NOTICES and "PyQt6" in NOTICES
    assert "MIT" in NOTICES


@pytest.mark.parametrize("folder", ["PyQt6", "Qt6", "PyQt6-sip", "numpy", "opencv", "Pillow", "pi-heif", "rawpy",
                                    "dlib", "face_recognition_models", "cryptography",
                                    "cffi", "psutil", "PyInstaller", "Python", "libheif", "libde265"])
def test_every_component_has_its_license_text(folder):
    files = [path for path in (ROOT / "licenses" / folder).rglob("*") if path.is_file()]
    assert files, f"licenses/{folder} is empty; run scripts/collect_licenses.py"


@pytest.mark.parametrize("folder", ["libheif", "libde265", "Qt6", "rawpy"])
def test_lgpl_libraries_include_the_lgpl_text(folder):
    text = "\n".join(path.read_text(encoding="utf-8", errors="replace")
                     for path in (ROOT / "licenses" / folder).rglob("*") if path.is_file())
    assert "GNU LESSER GENERAL PUBLIC LICENSE" in text


def test_the_build_bundles_the_notices_and_leaves_out_ffmpeg():
    for entry in ("('licenses', 'licenses')", "('THIRD-PARTY-NOTICES.md', '.')", "('LICENSE', '.')"):
        assert entry in SPEC
    assert re.search(r'a\.binaries = \[.*"opencv_videoio_ffmpeg" not in', SPEC)


def test_the_installer_installs_the_notices():
    assert r'Source: "THIRD-PARTY-NOTICES.md"; DestDir: "{app}"' in INSTALLER
    assert r'Source: "licenses\*"; DestDir: "{app}\licenses"' in INSTALLER
    assert "recursesubdirs" in INSTALLER
    # Inno Setup compiles a staged copy of limo.iss, so the build script must stage these beside it
    build = (ROOT / "scripts" / "build_windows.ps1").read_text(encoding="utf-8")
    assert "Copy-Item -LiteralPath 'THIRD-PARTY-NOTICES.md' -Destination $stage.FullName" in build
    assert "Copy-Item -LiteralPath 'licenses' -Destination $stagedLicenses -Recurse" in build


def test_licenses_dialog_shows_the_notices_and_opens_bundled_files(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import QUrl
    from PyQt6.QtWidgets import QApplication
    from limo_project.ui import licenses

    app = QApplication.instance() or QApplication([])  # keep a reference or Qt tears it down
    opened = []
    monkeypatch.setattr(licenses.QDesktopServices, "openUrl", lambda url: opened.append(url))
    dialog = licenses.LicensesDialog()

    assert "Third-party notices" in dialog.view.toPlainText()
    assert dialog.open_folder.isEnabled()
    dialog.open_link(QUrl("licenses/"))
    dialog.open_link(QUrl("https://github.com/strukturag/libheif"))
    assert Path(opened[0].toLocalFile()) == ROOT / "licenses"
    assert opened[1].toString() == "https://github.com/strukturag/libheif"


def test_about_dialog_offers_the_licenses(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from limo_project.ui.main_window import AboutDialog

    app = QApplication.instance() or QApplication([])  # keep a reference or Qt tears it down
    assert AboutDialog().btn_licenses.text() == "Third-party licenses"
