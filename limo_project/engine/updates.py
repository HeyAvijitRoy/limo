"""User-initiated updates from the official GitHub releases."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from limo_project.engine.windows_startup import winreg


REPOSITORY = "HeyAvijitRoy/limo"
RELEASES_URL = f"https://github.com/{REPOSITORY}/releases"
LATEST_URL = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
ASSET_HOSTS = {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}
UNINSTALL_KEY = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\{D1C083BE-2D12-4AB5-AA04-170BF1AE1CFD}_is1"
VERSION_PATTERN = r"(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})"
MAX_METADATA_BYTES = 1024 * 1024
MAX_INSTALLER_BYTES = 1024 * 1024 * 1024
CHUNK_BYTES = 256 * 1024


@dataclass(frozen=True)
class Release:
    version: str
    installer_digest: str | None = None
    installer_size: int = 0

    @property
    def page_url(self):
        return f"{RELEASES_URL}/tag/v{self.version}"

    @property
    def installer_name(self):
        return f"LIMO_Setup-{self.version}.exe"

    @property
    def installer_url(self):
        return f"{RELEASES_URL}/download/v{self.version}/{self.installer_name}"


def parse_release(payload, current_version):
    if not isinstance(payload, dict) or payload.get("draft") is not False or payload.get("prerelease") is not False:
        raise ValueError("GitHub did not return a stable LIMO release.")
    tag = payload.get("tag_name")
    latest = re.fullmatch("v" + VERSION_PATTERN, tag) if isinstance(tag, str) else None
    current = re.fullmatch(VERSION_PATTERN, current_version)
    if latest is None or current is None:
        raise ValueError("The LIMO release version could not be recognized.")
    if tuple(map(int, latest.groups())) <= tuple(map(int, current.groups())):
        return None

    release = Release(tag[1:])
    assets = payload.get("assets")
    if not isinstance(assets, list):
        return release
    for asset in assets:
        if not isinstance(asset, dict) or asset.get("name") != release.installer_name:
            continue
        digest = asset.get("digest")
        size = asset.get("size")
        if (asset.get("browser_download_url") == release.installer_url
                and asset.get("state") == "uploaded"
                and isinstance(digest, str) and re.fullmatch(r"sha256:[a-fA-F0-9]{64}", digest)
                and type(size) is int and 0 < size <= MAX_INSTALLER_BYTES):
            return Release(release.version, digest[7:].lower(), size)
        break
    return release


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


def check_for_update(current_version):
    with open_release_url(LATEST_URL, {"api.github.com"}, "application/vnd.github+json") as response:
        data = response.read(MAX_METADATA_BYTES + 1)
    if len(data) > MAX_METADATA_BYTES:
        raise ValueError("GitHub returned too much release information.")
    return parse_release(json.loads(data), current_version)


def download_installer(release, directory, progress, cancelled):
    if release.installer_digest is None:
        raise ValueError("GitHub has no verified installer digest for this release.")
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
                    if total > release.installer_size:
                        raise ValueError("The installer is larger than the published download.")
                    digest.update(chunk)
                    output.write(chunk)
                    progress(total * 100 // release.installer_size)
        if cancelled():
            raise InterruptedError("Update download canceled.")
        if total != release.installer_size or digest.hexdigest() != release.installer_digest:
            raise ValueError("The download does not match GitHub’s published SHA-256 checksum.")
        if sys.platform == "win32":
            # Preserve Windows' Internet-download checks when opening the file.
            Path(f"{staging}:Zone.Identifier").write_bytes(
                f"[ZoneTransfer]\r\nZoneId=3\r\nHostUrl={release.installer_url}\r\n".encode("ascii")
            )
        installer = directory / release.installer_name
        os.replace(staging, installer)
        return installer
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
        version = re.fullmatch(f"LIMO_Setup-({VERSION_PATTERN})\\.exe", installer.name)
        if version and tuple(map(int, version.groups()[1:])) <= tuple(map(int, current_version.split("."))):
            try:
                installer.unlink(missing_ok=True)
            except OSError:
                continue


def launch_installer(installer):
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
