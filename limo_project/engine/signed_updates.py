"""Verify the detached Ed25519 signature and the identity of a release."""

from dataclasses import dataclass
import json
import re
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


REPOSITORY = "HeyAvijitRoy/limo"
VERSION_PATTERN = r"(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})"
MAX_INSTALLER_BYTES = 1024 * 1024 * 1024
MAX_METADATA_BYTES = 8192
SIGNATURE_BYTES = 64
METADATA_LIFETIME = 90 * 24 * 60 * 60
CLOCK_SKEW = 300


@dataclass(frozen=True)
class SignedInstaller:
    version: str
    sha256: str
    size: int
    issued_at: int
    expires_at: int

    def check_lifetime(self, now=None):
        now = int(time.time()) if now is None else now
        if (self.issued_at > now + CLOCK_SKEW or self.expires_at <= now
                or not 0 < self.expires_at - self.issued_at <= METADATA_LIFETIME):
            raise ValueError("The signed update metadata is expired or outside its validity window.")


def version_key(version):
    match = re.fullmatch(VERSION_PATTERN, version) if isinstance(version, str) else None
    if match is None:
        raise ValueError("The LIMO release version could not be recognized.")
    return tuple(map(int, match.groups()))


def manifest_bytes(installer):
    return (json.dumps({
        "schema": 1,
        "repository": REPOSITORY,
        "channel": "stable",
        "version": installer.version,
        "filename": f"LIMO_Setup-{installer.version}.exe",
        "sha256": installer.sha256,
        "size": installer.size,
        "issued_at": installer.issued_at,
        "expires_at": installer.expires_at,
    }, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def verify_manifest(data, signature, expected_version, trusted_keys, now=None):
    if len(data) > MAX_METADATA_BYTES or len(signature) != SIGNATURE_BYTES:
        raise ValueError("The update metadata or signature has an invalid size.")
    for key_hex in trusted_keys:
        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(key_hex))
        try:
            key.verify(signature, data)
            break
        except InvalidSignature:
            continue
    else:
        raise ValueError("The release signature does not match a LIMO key trusted by this build.")

    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise ValueError("The signed update metadata is invalid.")
    digest = payload.get("sha256")
    size = payload.get("size")
    issued = payload.get("issued_at")
    expires = payload.get("expires_at")
    if (not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or type(size) is not int or not 0 < size <= MAX_INSTALLER_BYTES
            or type(issued) is not int or type(expires) is not int):
        raise ValueError("The signed installer hash, size or validity dates are invalid.")
    version_key(expected_version)
    installer = SignedInstaller(expected_version, digest, size, issued, expires)
    if data != manifest_bytes(installer):
        raise ValueError("The signed update metadata does not match this LIMO release.")
    installer.check_lifetime(now)
    return installer
