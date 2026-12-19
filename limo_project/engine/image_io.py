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
from PIL import Image

# The order is the order shown in the file dialog; lookups use the set.
_EXTENSIONS_IN_ORDER = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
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
