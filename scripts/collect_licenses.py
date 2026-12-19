"""Copy the license texts of everything LIMO's Windows build bundles into licenses/.

Run it from the repository root with LIMO's virtual environment after changing dependencies:

    .venv\\Scripts\\python scripts\\collect_licenses.py

Texts come from the installed packages, so they match the versions that are actually built.
libheif and libde265 do not ship their COPYING files inside pi-heif, so those are fetched
from the exact release tags pi-heif reports, which needs a network connection.
THIRD-PARTY-NOTICES.md is written by hand; a test checks that it names these versions.
"""

import shutil
import sys
import urllib.request
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "licenses"

# distribution name -> folder under licenses/
PACKAGES = {
    "PyQt6": "PyQt6",
    "PyQt6-Qt6": "Qt6",
    "PyQt6-sip": "PyQt6-sip",
    "numpy": "numpy",
    "opencv-python-headless": "opencv",
    "pillow": "Pillow",
    "pi-heif": "pi-heif",
    "dlib": "dlib",
    "face-recognition": "face_recognition",
    "face_recognition_models": "face_recognition_models",
    "cryptography": "cryptography",
    "cffi": "cffi",
    "psutil": "psutil",
    "pyinstaller": "PyInstaller",
}

NAMES = ("license", "licence", "copying", "notice")


def license_files(dist):
    for entry in dist.files or ():
        name = entry.name.lower()
        if any(name.startswith(prefix) for prefix in NAMES) and entry.parts[0].endswith(".dist-info"):
            yield entry


def copy_package(name, folder):
    dist = distribution(name)
    target = OUT / folder
    target.mkdir(parents=True, exist_ok=True)
    copied = 0
    for entry in license_files(dist):
        parts = entry.parts[1:]
        if parts and parts[0] == "licenses":
            parts = parts[1:]
        destination = target.joinpath(*parts) if parts else target / entry.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dist.locate_file(entry), destination)
        copied += 1
    if not copied:
        raise SystemExit(f"No license file found for {name}")
    print(f"{name} {dist.version}: {copied} file(s)")


def fetch(url, destination):
    with urllib.request.urlopen(url, timeout=30) as response:
        destination.write_bytes(response.read())
    print(f"fetched {url}")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    for name, folder in PACKAGES.items():
        copy_package(name, folder)

    python_license = Path(sys.base_prefix) / "LICENSE.txt"
    (OUT / "Python").mkdir()
    shutil.copyfile(python_license, OUT / "Python" / "LICENSE.txt")
    print(f"Python {sys.version.split()[0]}: LICENSE.txt")

    import pi_heif
    info = pi_heif.libheif_info()
    libheif = info["libheif"]
    libde265 = info["decoders"]["libde265"].rsplit(" ", 1)[-1]
    for repo, tag in (("libheif", libheif), ("libde265", libde265)):
        (OUT / repo).mkdir()
        fetch(f"https://raw.githubusercontent.com/strukturag/{repo}/v{tag}/COPYING", OUT / repo / "COPYING")


if __name__ == "__main__":
    main()
