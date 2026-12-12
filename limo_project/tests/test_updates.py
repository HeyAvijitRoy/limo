import hashlib
from io import BytesIO
from pathlib import Path
import sys
from urllib.request import Request

import pytest

from limo_project.engine import updates


def release_payload(version, content=b"installer"):
    release = updates.Release(version)
    return {
        "tag_name": f"v{version}",
        "draft": False,
        "prerelease": False,
        "assets": [{
            "name": release.installer_name,
            "browser_download_url": release.installer_url,
            "size": len(content),
            "digest": "sha256:" + hashlib.sha256(content).hexdigest(),
            "state": "uploaded",
        }],
    }


def test_updates_only_use_newer_stable_releases():
    assert updates.parse_release(release_payload("1.5.0"), "1.5.0") is None
    assert updates.parse_release(release_payload("1.9.0"), "1.10.0") is None
    assert updates.parse_release(release_payload("1.10.0"), "1.9.0").version == "1.10.0"
    payload = release_payload("1.10.0")
    payload["prerelease"] = True
    with pytest.raises(ValueError, match="stable"):
        updates.parse_release(payload, "1.9.0")


def test_update_cannot_install_an_asset_without_a_trusted_url_and_digest():
    payload = release_payload("1.5.1")
    asset = payload["assets"][0]
    url = asset["browser_download_url"]
    asset["browser_download_url"] = "https://example.com/LIMO_Setup-1.5.1.exe"
    assert updates.parse_release(payload, "1.5.0").installer_digest is None
    asset["browser_download_url"] = url
    asset["digest"] = None
    assert updates.parse_release(payload, "1.5.0").installer_digest is None


@pytest.mark.parametrize("destination", [
    "http://release-assets.githubusercontent.com/installer",
    "https://release-assets.githubusercontent.com.example/installer",
    "https://release-assets.githubusercontent.com:1234/installer",
])
def test_update_redirects_stay_on_official_https_hosts(destination):
    handler = updates.OfficialRedirects(updates.ASSET_HOSTS)
    with pytest.raises(OSError, match="unexpected"):
        handler.redirect_request(Request(updates.RELEASES_URL), None, 302, "Found", {}, destination)


def test_only_a_complete_verified_download_is_staged(tmp_path, monkeypatch):
    release = updates.parse_release(release_payload("1.5.1"), "1.5.0")
    monkeypatch.setattr(updates, "open_release_url", lambda *_: BytesIO(b"installer"))
    progress = []
    path = updates.download_installer(release, tmp_path, progress.append, lambda: False)
    assert path.read_bytes() == b"installer"
    assert progress[-1] == 100
    assert list(tmp_path.iterdir()) == [path]
    if sys.platform == "win32":
        assert "ZoneId=3" in Path(f"{path}:Zone.Identifier").read_text(encoding="ascii")

    monkeypatch.setattr(updates, "open_release_url", lambda *_: BytesIO(b"wrongfile"))
    with pytest.raises(ValueError, match="checksum"):
        updates.download_installer(release, tmp_path, progress.append, lambda: False)
    assert path.read_bytes() == b"installer"
    assert list(tmp_path.iterdir()) == [path]


def test_canceling_a_download_removes_its_partial_file(tmp_path, monkeypatch):
    release = updates.parse_release(release_payload("1.5.1"), "1.5.0")
    monkeypatch.setattr(updates, "open_release_url", lambda *_: BytesIO(b"installer"))
    progress = []
    with pytest.raises(InterruptedError):
        updates.download_installer(release, tmp_path, progress.append, lambda: bool(progress))
    assert not list(tmp_path.iterdir())


def test_approved_update_uses_the_normal_graceful_shutdown(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QApplication
    from limo_project.ui import main_window
    from limo_project.tests.test_gallery_scroll import wait_for

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = main_window.MainWindow(tmp_path / "face_index.db")
    window.show()
    installer = tmp_path / "LIMO_Setup-1.5.1.exe"
    launched = []

    def launch(path):
        assert window.closing and window.quit_requested
        assert window.gallery_thread is None and window.thumbnail_thread is None
        assert window.db.get_setting("test_setting") == "preserved"
        launched.append(path)

    monkeypatch.setattr(main_window, "launch_installer", launch)
    window.db.set_setting("test_setting", "preserved")
    try:
        window.apply_update(installer)
        wait_for(app, lambda: not window.isVisible())
        assert launched == [installer]
    finally:
        if window.isVisible():
            window.exit_application()
            wait_for(app, lambda: not window.isVisible())
