"""Every way LIMO reads a photo file, in one place.

The scanner, indexer, gallery thumbnails, duplicate review and photo metadata all read files
through this module. To support a new format, add its extension here and teach these
functions to decode it; every part of the app then picks it up together.

HEIC and HEIF photos are decoded by pi-heif (libheif and libde265, LGPL), which registers
itself with Pillow. OpenCV cannot decode them, so ``decode_bgr`` falls back to Pillow for them.
The photo viewer reads through Qt first and falls back to ``read_rgb_preview`` for formats Qt
cannot decode. If pi-heif is not installed, HEIC files are simply not listed.
"""

import os

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from pi_heif import register_heif_opener
except ImportError:  # running from source without the optional HEIC decoder
    HEIF_AVAILABLE = False
else:
    register_heif_opener()
    HEIF_AVAILABLE = True

# Read through Pillow only: OpenCV has no decoder for these.
PILLOW_ONLY_EXTENSIONS = {".heic", ".heif"} if HEIF_AVAILABLE else set()

# The order is the order shown in the file dialog; lookups use the set.
_EXTENSIONS_IN_ORDER = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff") + (
    (".heic", ".heif") if HEIF_AVAILABLE else ())
IMAGE_EXTENSIONS = set(_EXTENSIONS_IN_ORDER)


def is_image_name(name):
    """True when a file name has an extension LIMO can read, in any letter case."""
    return os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS


def file_dialog_filter():
    """The filter for Qt file dialogs, such as ``Images (*.jpg *.jpeg ...)``."""
    return "Images (" + " ".join(f"*{extension}" for extension in _EXTENSIONS_IN_ORDER) + ")"


def decode_bgr(file_path):
    """Decode a photo into an OpenCV BGR array, with its EXIF orientation applied.

    The bytes are read with Python's ``open()`` so Windows paths with non-ASCII characters
    work, which ``cv2.imread`` does not handle. HEIC and HEIF go through Pillow instead.
    Raises ``OSError`` when the file cannot be read and ``ValueError`` when it is empty or
    cannot be decoded.
    """
    if os.path.splitext(str(file_path))[1].lower() in PILLOW_ONLY_EXTENSIONS:
        return _decode_bgr_with_pillow(file_path)
    with open(file_path, "rb") as source:
        file_bytes = np.frombuffer(source.read(), dtype=np.uint8)
    if not file_bytes.size:
        raise ValueError("The image file is empty.")
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The file is damaged or uses an unsupported image encoding.")
    return image


def open_image(source):
    """Open a photo with Pillow, from a path or an open binary file.

    Use it as a context manager: ``with open_image(path) as image: ...``. The image is
    opened lazily, so callers can still use ``draft()`` before the pixels are decoded.
    """
    return Image.open(source)


# Pillow modes that hold more than 8 bits per pixel. A plain convert("RGB") clips them, which
# turns a 16-bit grayscale scan into a white image, so they are scaled to 8 bits first.
_WIDE_GRAYSCALE_MODES = {"I", "I;16", "I;16B", "I;16L", "I;16N"}


def to_rgb(image):
    """Return an upright 8-bit RGB copy of a Pillow image, for thumbnails and comparisons.

    Applies the EXIF orientation, and scales 16-bit and 32-bit grayscale (common in scanned
    TIFFs) to 8 bits instead of clipping it.
    """
    image = ImageOps.exif_transpose(image)
    if image.mode in _WIDE_GRAYSCALE_MODES:
        values = np.asarray(image, dtype=np.float64)
        maximum = 65535.0 if image.mode.startswith("I;16") else max(float(values.max()), 1.0)
        scaled = np.clip(values * (255.0 / maximum), 0, 255).astype(np.uint8)
        return Image.fromarray(scaled, "L").convert("RGB")
    return image.convert("RGB")


def _decode_bgr_with_pillow(file_path):
    with open(file_path, "rb") as source:
        if not source.read(1):
            raise ValueError("The image file is empty.")
        source.seek(0)
        try:
            with open_image(source) as image:
                rgb = to_rgb(image)
        except (Image.UnidentifiedImageError, SyntaxError, EOFError) as exc:
            raise ValueError("The file is damaged or uses an unsupported image encoding.") from exc
    return np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])


def read_rgb_preview(file_path, max_edge):
    """An upright 8-bit RGB Pillow image no larger than ``max_edge``, for display.

    Used when a viewer cannot decode the format itself. Raises ``OSError`` or ``ValueError``
    when the photo cannot be read.
    """
    with open_image(file_path) as image:
        image.draft("RGB", (max_edge, max_edge))
        rgb = to_rgb(image)
    rgb.thumbnail((max_edge, max_edge))
    return rgb
