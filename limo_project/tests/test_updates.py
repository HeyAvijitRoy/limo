import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from urllib.request import Request

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from limo_project.engine import updates
from limo_project.engine.signed_updates import SignedInstaller, manifest_bytes, verify_manifest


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
    with pytest.raises(ValueError, match="older"):
        updates.parse_release(release_payload("1.5.1"), "1.5.0", highest_verified="1.5.2")


def test_github_digest_alone_cannot_authorize_installation(tmp_path, monkeypatch):
    payload = release_payload("1.5.1")
    monkeypatch.setattr(updates, "TRUSTED_UPDATE_KEYS", ())
    monkeypatch.setattr(updates, "open_release_url", lambda *_: BytesIO(json.dumps(payload).encode()))
    release = updates.check_for_update("1.5.0")
    assert release.manifest is None
    with pytest.raises(ValueError, match="no signed installer"):
        updates.download_installer(release, tmp_path, lambda _: None, lambda: False)
    assert not list(tmp_path.iterdir())


def signed_installer(content=b"installer", version="1.5.1", issued_at=None, expires_at=None):
    now = int(time.time())
    issued_at = now - 1 if issued_at is None else issued_at
    return SignedInstaller(version, hashlib.sha256(content).hexdigest(), len(content),
                           issued_at, expires_at if expires_at is not None else now + 3600)


def mock_signed_release(monkeypatch, signing_key, trusted_key, installer):
    release = updates.Release(installer.version)
    data = manifest_bytes(installer)
    responses = {
        updates.LATEST_URL: json.dumps(release_payload(installer.version)).encode(),
        release.metadata_url: data,
        release.metadata_url + ".sig": signing_key.sign(data),
    }
    monkeypatch.setattr(updates, "TRUSTED_UPDATE_KEYS", (trusted_key.public_key().public_bytes_raw().hex(),))
    monkeypatch.setattr(updates, "open_release_url", lambda url, *_: BytesIO(responses[url]))


def test_replaced_github_manifest_and_signature_are_rejected(monkeypatch):
    publisher = Ed25519PrivateKey.generate()
    replacement_key = Ed25519PrivateKey.generate()
    mock_signed_release(monkeypatch, replacement_key, publisher, signed_installer(b"replacement installer"))
    with pytest.raises(ValueError, match="does not match a LIMO key"):
        updates.check_for_update("1.5.0")


def test_signed_release_binds_installer_bytes_and_remembers_hash(monkeypatch):
    publisher = Ed25519PrivateKey.generate()
    installer = signed_installer()
    mock_signed_release(monkeypatch, publisher, publisher, installer)
    assert updates.check_for_update("1.5.0").manifest == installer
    assert updates.check_for_update("1.5.0", f"1.5.1:{installer.sha256}").manifest == installer
    mock_signed_release(monkeypatch, publisher, publisher, signed_installer(b"different signed bytes"))
    with pytest.raises(ValueError, match="hash changed"):
        updates.check_for_update("1.5.0", f"1.5.1:{installer.sha256}")


def test_signed_metadata_for_another_release_or_outside_its_validity_is_rejected():
    publisher = Ed25519PrivateKey.generate()
    public = publisher.public_key().public_bytes_raw().hex()
    now = int(time.time())
    installer = signed_installer()
    for wrong in (installer,
                  signed_installer(expires_at=now),
                  signed_installer(issued_at=now + 600),
                  signed_installer(expires_at=now + 91 * 86400)):
        data = manifest_bytes(wrong)
        requested_version = "1.5.2" if wrong is installer else "1.5.1"
        with pytest.raises(ValueError):
            verify_manifest(data, publisher.sign(data), requested_version, (public,), now)


def test_changing_signed_fields_without_the_key_fails():
    publisher = Ed25519PrivateKey.generate()
    public = publisher.public_key().public_bytes_raw().hex()
    signed = manifest_bytes(signed_installer())
    signature = publisher.sign(signed)
    replaced = manifest_bytes(signed_installer(b"changed"))
    with pytest.raises(ValueError, match="does not match a LIMO key"):
        verify_manifest(replaced, signature, "1.5.1", (public,))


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
    release = updates.Release("1.5.1", signed_installer())
    monkeypatch.setattr(updates, "open_release_url", lambda *_: BytesIO(b"installer"))
    progress = []
    download = updates.download_installer(release, tmp_path, progress.append, lambda: False)
    path = download.path
    with download.file:
        assert path.read_bytes() == b"installer"
        assert progress[-1] == 100
        assert list(tmp_path.iterdir()) == [path]
        if sys.platform == "win32":
            assert "ZoneId=3" in Path(f"{path}:Zone.Identifier").read_text(encoding="ascii")
            with pytest.raises(OSError):
                path.write_bytes(b"replacement")
            with pytest.raises(OSError):
                path.unlink()

    monkeypatch.setattr(updates, "open_release_url", lambda *_: BytesIO(b"wrongfile"))
    with pytest.raises(ValueError, match="signed release"):
        updates.download_installer(release, tmp_path, progress.append, lambda: False)
    assert path.read_bytes() == b"installer"
    assert list(tmp_path.iterdir()) == [path]


def test_canceling_a_download_removes_its_partial_file(tmp_path, monkeypatch):
    release = updates.Release("1.5.1", signed_installer())
    monkeypatch.setattr(updates, "open_release_url", lambda *_: BytesIO(b"installer"))
    progress = []
    with pytest.raises(InterruptedError):
        updates.download_installer(release, tmp_path, progress.append, lambda: bool(progress))
    assert not list(tmp_path.iterdir())


def test_staging_detects_on_disk_substitution(tmp_path):
    release = updates.Release("1.5.1", signed_installer())
    path = tmp_path / release.installer_name
    path.write_bytes(b"wrongfile")
    with pytest.raises(ValueError, match="staged installer"):
        updates.lock_verified_installer(path, release)


def test_expired_download_is_not_opened(tmp_path, monkeypatch):
    now = int(time.time())
    release = updates.Release("1.5.1", signed_installer(expires_at=now))
    path = tmp_path / release.installer_name
    path.write_bytes(b"installer")
    file = updates.open_installer_read_only(path)
    monkeypatch.setattr(updates, "open_inno_setup", lambda _: pytest.fail("Opened an expired installer"))
    with pytest.raises(ValueError, match="expired"):
        updates.launch_installer(updates.VerifiedDownload(path, release, file))
    assert file.closed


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
