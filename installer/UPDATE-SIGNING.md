# Signing LIMO updates

LIMO uses GitHubâ€™s releases API to discover newer versions. The app verifies a detached Ed25519 signature against a public key bundled in the installed executable. The signature covers the repository, stable channel, version, installer filename, byte length, SHA-256 hash, and validity dates. GitHubâ€™s asset digest alone cannot authorize an installation.

The app checks the installer against the signed hash and checks the staged file again under a Windows read lock that blocks writes and deletion until the installer is opened. Windows still handles downloaded-file checks and administrator approval. LIMO remembers the newest verified version and its hash to reject older releases and a different installer published under the same version.

## Provision the release key before publishing

On a trusted machine with the project dependencies installed, generate an encrypted key outside the checkout.

```powershell
python scripts/sign_update.py keygen "X:\offline-keys\limo-release.pem"
```

Keep the private key and its backup offline. Keep the passphrase separate. Record the public-key fingerprint separately and add the printed public key to `TRUSTED_UPDATE_KEYS` in `limo_project/engine/update_trust.py`. Review the pinned key before building the first public installer with in-app updates enabled. A build with an empty key list can check GitHub for releases but blocks in-app installation.

## Build a Windows release candidate

Push the release branch to trigger **Windows release candidate**, or run it from GitHub Actions. The workflow tests the source, builds both versioned executables and `SHA256SUMS.txt`, then tests upgrades from the published 1.4.1, 1.5.0, 1.7.0, 1.7.1 and 1.7.2 installers on separate disposable Windows runners. Each job seeds a library with the corresponding release code, verifies that setup preserves it and installs the license files, and checks the migrated settings, photo, thumbnail and face embedding with the current code. Wait for all upgrade jobs to pass before signing. Download the artifact from a successful run and record its source commit. GitHub Actions has read-only repository access and does not receive the private key.

## Sign each release

Build the installer from the approved source, then sign the final artifact. If the installer is Authenticode-signed, do that before signing its update metadata.

```powershell
python scripts/sign_update.py sign "X:\offline-keys\limo-release.pem" "dist\LIMO_Setup-<version>.exe"
python scripts/sign_update.py verify "dist\LIMO_Setup-<version>.exe"
```

Attach the installer, standalone executable, `SHA256SUMS.txt`, `LIMO-Update-<version>.json`, and `LIMO-Update-<version>.json.sig` to a draft GitHub release for tag `v<version>`. Tag the commit from the successful build. Publish the stable release after verifying the signed installer against the draft assets. Leave the signed files as generated. Use a new version if the installer bytes change. To refresh expired metadata, sign the same installer again and replace only the JSON and signature together. Metadata is valid for at most 90 days.

Verify the new release from an older installed build with the public key bundled. Check that confirming the update upgrades in place and preserves the library.

If GitHub serves modified files, LIMO cannot authenticate them without the offline key. GitHub can still delay or hide a release. If the private key is compromised, distribute a replacement build with a new trust key through a separately authenticated channel. A fresh install still depends on how users obtain and verify that first installer.
