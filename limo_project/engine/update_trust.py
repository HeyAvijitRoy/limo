"""Public release-signing keys pinned into the application build."""

# Set this before publishing an updater-enabled build. Only public keys belong
# here. The application never learns a verification key from the update server.
TRUSTED_UPDATE_KEYS: tuple[str, ...] = ()
