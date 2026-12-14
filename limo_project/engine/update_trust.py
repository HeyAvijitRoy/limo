"""Public release-signing keys pinned into the application build."""

# Set this before publishing an updater-enabled build. Only public keys belong
# here. The application never learns a verification key from the update server.
TRUSTED_UPDATE_KEYS: tuple[str, ...] = (
    "08bc6ee4493293ca4248439c8eff9dec7ab39da95150bf765503d55168d995d5",
)
