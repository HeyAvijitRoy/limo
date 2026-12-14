"""Prepare signed LIMO update metadata on the release-signing machine."""

from argparse import ArgumentParser
from getpass import getpass
import hashlib
import json
from pathlib import Path
import sys
import time

from cryptography.hazmat.primitives.serialization import (
    BestAvailableEncryption, Encoding, PrivateFormat, load_pem_private_key,
)
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from limo_project.engine.signed_updates import (
    MAX_INSTALLER_BYTES, METADATA_LIFETIME, SignedInstaller, manifest_bytes, verify_manifest, version_key,
)
from limo_project.engine.update_trust import TRUSTED_UPDATE_KEYS


def external_key_path(path):
    path = Path(path).resolve()
    if path.is_relative_to(ROOT):
        raise ValueError("Keep the private signing key outside the repository.")
    return path


def generate_key(path, public_out=None):
    if path.exists():
        raise FileExistsError(f"A signing key already exists at {path}.")
    if public_out is not None and (public_out.resolve() == path.resolve() or public_out.exists()):
        raise FileExistsError(f"Choose a new, separate public output file. {public_out}")
    password = getpass("New signing-key passphrase: ")
    if not password or password != getpass("Confirm passphrase: "):
        raise ValueError("Enter matching, nonempty passphrases.")
    key = Ed25519PrivateKey.generate()
    with path.open("xb") as output:
        output.write(key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8,
                                       BestAvailableEncryption(password.encode("utf-8"))))
    public = key.public_key().public_bytes_raw()
    fingerprint = hashlib.sha256(public).hexdigest()
    if public_out is not None:
        with public_out.open("x", encoding="ascii") as output:
            json.dump({"public_key": public.hex(), "sha256": fingerprint}, output)
            output.write("\n")
    print(f"Public key to pin: {public.hex()}")
    print(f"Public-key SHA-256 fingerprint: {fingerprint}")


def sign_installer(path, installer, days):
    version = installer.stem.removeprefix("LIMO_Setup-")
    version_key(version)
    if installer.name != f"LIMO_Setup-{version}.exe":
        raise ValueError("Use the final LIMO_Setup-<version>.exe from the release build.")
    if not 0 < days <= METADATA_LIFETIME // 86400:
        raise ValueError("Metadata can be valid for 1 to 90 days.")
    with installer.open("rb") as source:
        size = source.seek(0, 2)
        if not 0 < size <= MAX_INSTALLER_BYTES:
            raise ValueError("The installer size is outside the supported range.")
        source.seek(0)
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    metadata = installer.with_name(f"LIMO-Update-{version}.json")
    if metadata.exists() and json.loads(metadata.read_bytes()).get("sha256") != digest:
        raise ValueError("This version was already signed for different bytes. Build a new version.")

    key = load_pem_private_key(path.read_bytes(), password=getpass("Signing-key passphrase: ").encode("utf-8"))
    if not isinstance(key, Ed25519PrivateKey) or key.public_key().public_bytes_raw().hex() not in TRUSTED_UPDATE_KEYS:
        raise ValueError("This private key does not match a public key pinned in LIMO.")
    now = int(time.time())
    data = manifest_bytes(SignedInstaller(version, digest, size, now, now + days * 86400))
    signature = key.sign(data)
    verify_manifest(data, signature, version, TRUSTED_UPDATE_KEYS, now)
    metadata.write_bytes(data)
    signature_path = metadata.with_suffix(".json.sig")
    signature_path.write_bytes(signature)
    print(f"Upload {installer.name}, {metadata.name}, and {signature_path.name} as one release.")
    print(f"Installer SHA-256: {digest}")


def verify_installer(installer):
    version = installer.stem.removeprefix("LIMO_Setup-")
    version_key(version)
    if installer.name != f"LIMO_Setup-{version}.exe":
        raise ValueError("Use the versioned release installer.")
    metadata = installer.with_name(f"LIMO-Update-{version}.json")
    manifest = verify_manifest(metadata.read_bytes(), metadata.with_suffix(".json.sig").read_bytes(),
                               version, TRUSTED_UPDATE_KEYS)
    with installer.open("rb") as source:
        if source.seek(0, 2) != manifest.size:
            raise ValueError("The installer size differs from the signed release.")
        source.seek(0)
        if hashlib.file_digest(source, "sha256").hexdigest() != manifest.sha256:
            raise ValueError("The installer SHA-256 differs from the signed release.")
    print(f"Verified LIMO {version} against the pinned public key and signed SHA-256.")


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("keygen", help="Generate an encrypted offline Ed25519 key")
    setup.add_argument("key_file", type=external_key_path)
    setup.add_argument("--public-out", type=Path, help="Write the public key and fingerprint as JSON")
    sign = commands.add_parser("sign", help="Sign the exact installer bytes for a release")
    sign.add_argument("key_file", type=external_key_path)
    sign.add_argument("installer", type=Path)
    sign.add_argument("--days", type=int, default=90)
    verify = commands.add_parser("verify", help="Verify a signed installer without the private key")
    verify.add_argument("installer", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "keygen":
            generate_key(args.key_file, args.public_out)
        elif args.command == "sign":
            sign_installer(args.key_file, args.installer, args.days)
        else:
            verify_installer(args.installer)
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
