"""User-initiated updates from the official GitHub releases."""

import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import BinaryIO
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from limo_project.engine.signed_updates import (
    MAX_METADATA_BYTES, REPOSITORY, SIGNATURE_BYTES, SignedInstaller, verify_manifest, version_key,
)
from limo_project.engine.update_trust import TRUSTED_UPDATE_KEYS
from limo_project.engine.windows_startup import winreg


RELEASES_URL = f"https://github.com/{REPOSITORY}/releases"
LATEST_URL = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
ASSET_HOSTS = {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}
UNINSTALL_KEY = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\{D1C083BE-2D12-4AB5-AA04-170BF1AE1CFD}_is1"
MAX_RELEASE_RESPONSE_BYTES = 1024 * 1024
CHUNK_BYTES = 256 * 1024


@dataclass(frozen=True)
class Release:
    version: str
    manifest: SignedInstaller | None = None

    @property
    def assets_url(self):
        return f"{RELEASES_URL}/download/v{self.version}"

    @property
    def page_url(self):
        return f"{RELEASES_URL}/tag/v{self.version}"

    @property
    def installer_name(self):
        return f"LIMO_Setup-{self.version}.exe"

    @property
    def installer_url(self):
        return f"{self.assets_url}/{self.installer_name}"

    @property
    def metadata_url(self):
        return f"{self.assets_url}/LIMO-Update-{self.version}.json"


@dataclass
class VerifiedDownload:
    path: Path
    release: Release
    file: BinaryIO

    def discard(self):
        self.file.close()
        self.path.unlink(missing_ok=True)


def parse_release(payload, current_version, highest_verified=""):
    """GitHub advertises a candidate version. It does not authorize an installer."""
    if not isinstance(payload, dict) or payload.get("draft") is not False or payload.get("prerelease") is not False:
        raise ValueError("GitHub did not return a stable LIMO release.")
    tag = payload.get("tag_name")
    if not isinstance(tag, str) or not tag.startswith("v"):
        raise ValueError("The LIMO release version could not be recognized.")
    latest = version_key(tag[1:])
    if highest_verified and latest < version_key(highest_verified):
        raise ValueError("GitHub advertised an older release than this installation has already verified.")
    if latest <= version_key(current_version):
        return None
    return Release(tag[1:])


class OfficialRedirects(HTTPRedirectHandler):
    def __init__(self, hosts):
        super().__init__()
        self.hosts = hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        if (url.scheme != "https" or url.hostname not in self.hosts
                or url.port not in (None, 443) or url.username is not None):
            raise OSError("GitHub redirected to an unexpected download location.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_release_url(url, hosts, accept):
    request = Request(url, headers={"Accept": accept, "User-Agent": "LIMO-Update"})
    return build_opener(OfficialRedirects(hosts)).open(request, timeout=15)


def read_bounded(url, hosts, accept, limit):
    with open_release_url(url, hosts, accept) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("GitHub returned too much release information.")
    return data


def check_for_update(current_version, highest_verified=""):
    recorded_version, _, recorded_hash = highest_verified.partition(":")
    response = read_bounded(
        LATEST_URL, {"api.github.com"}, "application/vnd.github+json", MAX_RELEASE_RESPONSE_BYTES
    )
    release = parse_release(json.loads(response), current_version, recorded_version)
    if release is None or not TRUSTED_UPDATE_KEYS:
        return release
    metadata = read_bounded(release.metadata_url, ASSET_HOSTS, "application/octet-stream", MAX_METADATA_BYTES)
    signature = read_bounded(
        release.metadata_url + ".sig", ASSET_HOSTS, "application/octet-stream", SIGNATURE_BYTES
    )
    manifest = verify_manifest(metadata, signature, release.version, TRUSTED_UPDATE_KEYS)
    if release.version == recorded_version and manifest.sha256 != recorded_hash:
        raise ValueError("The signed installer hash changed for a version this installation already verified.")
    return Release(release.version, manifest)


def open_installer_read_only(path):
    if sys.platform != "win32":
        return path.open("rb")
    import msvcrt

    # Keep the staged file readable by Windows while denying write/delete sharing.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    generic_read, share_read, open_existing = 0x80000000, 1, 3
    open_reparse_point = 0x00200000
    handle = create(str(path), generic_read, share_read, None, open_existing, open_reparse_point, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle(handle)
        raise
    return os.fdopen(descriptor, "rb")


def lock_verified_installer(path, release):
    file = open_installer_read_only(path)
    try:
        size = file.seek(0, os.SEEK_END)
        file.seek(0)
        if size != release.manifest.size or hashlib.file_digest(file, "sha256").hexdigest() != release.manifest.sha256:
            raise ValueError("The staged installer no longer matches the signed release.")
        return VerifiedDownload(path, release, file)
    except Exception:
        file.close()
        raise


def download_installer(release, directory, progress, cancelled):
    manifest = release.manifest
    if manifest is None:
        raise ValueError("LIMO has no signed installer metadata for this release.")
    manifest.check_lifetime()
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total = 0
    staging = None
    try:
        with open_release_url(release.installer_url, ASSET_HOSTS, "application/octet-stream") as response:
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".partial", delete=False) as output:
                staging = Path(output.name)
                while not cancelled():
                    chunk = response.read1(CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > manifest.size:
                        raise ValueError("The installer is larger than the signed download.")
                    digest.update(chunk)
                    output.write(chunk)
                    progress(total * 100 // manifest.size)
        if cancelled():
            raise InterruptedError("Update download canceled.")
        if total != manifest.size or digest.hexdigest() != manifest.sha256:
            raise ValueError("The download does not match the SHA-256 in the signed release metadata.")
        if sys.platform == "win32":
            # Preserve Windows' Internet-download checks when opening the file.
            Path(f"{staging}:Zone.Identifier").write_bytes(
                f"[ZoneTransfer]\r\nZoneId=3\r\nHostUrl={release.installer_url}\r\n".encode("ascii")
            )
        installer = directory / release.installer_name
        os.replace(staging, installer)
        try:
            return lock_verified_installer(installer, release)
        except Exception:
            installer.unlink(missing_ok=True)
            raise
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)


def is_installed_copy(executable):
    """Match the running executable against the existing Inno installation."""
    if winreg is None or executable is None:
        return False
    executable = Path(executable).resolve()
    for view in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, UNINSTALL_KEY, 0, winreg.KEY_READ | view) as key:
                location, _ = winreg.QueryValueEx(key, "InstallLocation")
            if isinstance(location, str) and location and (Path(location) / "LIMO.exe").resolve() == executable:
                return True
        except OSError:
            continue
    return False


def remove_finished_installers(directory, current_version):
    # A restarted PyInstaller app can open just before Setup releases its file handle.
    for installer in directory.glob("LIMO_Setup-*.exe"):
        version = installer.stem.removeprefix("LIMO_Setup-")
        try:
            if version_key(version) <= version_key(current_version):
                installer.unlink(missing_ok=True)
        except (OSError, ValueError):
            continue


def launch_installer(download):
    # Keep the same, already hashed file locked until Windows opens it.
    with download.file:
        download.release.manifest.check_lifetime()
        open_inno_setup(download.path)


def open_inno_setup(installer):
    # This is called by the installed one-file build, whose parent still holds the
    # executable open while it cleans up after Python shuts down.
    bundle_dir = getattr(sys, "_MEIPASS", None)
    reset_environment = "PYINSTALLER_RESET_ENVIRONMENT"
    previous_reset = os.environ.get(reset_environment)
    if bundle_dir is not None:
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    os.environ[reset_environment] = "1"
    try:
        arguments = subprocess.list2cmdline(
            ["/SILENT", "/SP-", "/NORESTART", "/NOCLOSEAPPLICATIONS",
             "/NORESTARTAPPLICATIONS", f"/LimoUpdatePid={os.getppid()}"]
        )
        os.startfile(str(installer), "open", arguments, str(installer.parent))
    finally:
        if previous_reset is None:
            os.environ.pop(reset_environment, None)
        else:
            os.environ[reset_environment] = previous_reset
        if bundle_dir is not None:
            ctypes.windll.kernel32.SetDllDirectoryW(ctypes.c_wchar_p(bundle_dir))
