"""Every way LIMO reads a photo file, in one place.

The scanner, indexer, gallery thumbnails, duplicate review and photo metadata all read files
through this module. To support a new format, add its extension here and teach these
functions to decode it; every part of the app then picks it up together.

The photo viewer still reads full-size images through Qt (``ui/photo_viewer.py``). Qt has no
decoder for formats such as HEIC or RAW, so the viewer will need a fallback to this module
when those formats are added.
"""

import os

import cv2
import numpy as np
from PIL import Image, ImageOps

# The order is the order shown in the file dialog; lookups use the set.
_EXTENSIONS_IN_ORDER = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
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
    work, which ``cv2.imread`` does not handle. Raises ``OSError`` when the file cannot be
    read and ``ValueError`` when it is empty or cannot be decoded.
    """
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
