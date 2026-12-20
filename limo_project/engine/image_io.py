"""Every way LIMO reads a photo file, in one place.

The scanner, indexer, gallery thumbnails, duplicate review and photo metadata all read files
through this module. To support a new format, add its extension here and teach these
functions to decode it; every part of the app then picks it up together.

HEIC and HEIF photos are decoded by pi-heif (libheif and libde265, LGPL), which registers
itself with Pillow. OpenCV cannot decode them, so ``decode_bgr`` falls back to Pillow for them.
The photo viewer reads through Qt first and falls back to ``read_rgb_preview`` for formats Qt
cannot decode. If pi-heif is not installed, HEIC files are simply not listed.

Camera RAW files are read by rawpy (LibRaw, LGPL). LIMO is not a RAW developer: it reads the
JPEG preview the camera embeds in every RAW file, which takes a few milliseconds instead of the
hundreds a develop takes, and is what the camera showed on its screen. Only when the preview is
too small to find faces in (some phones embed a 672 px one) is the RAW developed at half size.
"""

import io
import mmap
import os
from dataclasses import dataclass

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

try:
    import rawpy
except ImportError:  # running from source without the optional RAW reader
    RAW_AVAILABLE = False
else:
    RAW_AVAILABLE = True

# Canon, Nikon, Sony, Fujifilm, Olympus/OM, Panasonic, Pentax, Samsung, and Adobe DNG (also phones)
RAW_EXTENSIONS = (".dng", ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".raf", ".orf", ".rw2", ".pef",
                  ".srw") if RAW_AVAILABLE else ()

# Read through Pillow only: OpenCV has no decoder for these.
PILLOW_ONLY_EXTENSIONS = ({".heic", ".heif", ".hif"} if HEIF_AVAILABLE else set()) | set(RAW_EXTENSIONS)

# The order is the order shown in the file dialog; lookups use the set.
_EXTENSIONS_IN_ORDER = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff") + (
    (".heic", ".heif", ".hif") if HEIF_AVAILABLE else ()) + RAW_EXTENSIONS
IMAGE_EXTENSIONS = set(_EXTENSIONS_IN_ORDER)

# Previews smaller than this are too small to find faces in; the indexer analyses at 1024 px.
RAW_PREVIEW_MIN_EDGE = 1024

# LibRaw's flip value as an EXIF orientation
_LIBRAW_FLIP_TO_ORIENTATION = {3: 3, 5: 8, 6: 6}
_ORIENTATION = 0x0112


@dataclass(frozen=True)
class RawDetails:
    """Kept in ``image.info["raw"]`` for images that came from a RAW file."""
    format: str  # such as "CR3"
    width: int  # the RAW image, upright
    height: int
    developed: bool  # False: the camera's preview; True: developed at half size


# File types people filter by, in menu order, with their extensions. Only types this copy can read.
FILE_TYPES = {name: extensions for name, extensions in (
    ("JPEG", (".jpg", ".jpeg")),
    ("HEIC", (".heic", ".heif", ".hif") if HEIF_AVAILABLE else ()),
    ("RAW", RAW_EXTENSIONS),
    ("TIFF", (".tif", ".tiff")),
    ("PNG", (".png",)),
    ("WebP", (".webp",)),
    ("BMP", (".bmp",)),
) if extensions}


def has_extension(name, extensions):
    """True when no extensions are given, or the name ends with one of them, in any letter case."""
    return not extensions or os.path.splitext(str(name))[1].lower() in extensions


def is_raw_name(name):
    return os.path.splitext(str(name))[1].lower() in RAW_EXTENSIONS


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
        size = os.fstat(source.fileno()).st_size
        if not size:
            raise ValueError("The image file is empty.")
        # Keep OpenCV's exact color and orientation handling. Large uncompressed
        # TIFFs can otherwise hold a second full copy of the file per worker.
        if size >= 16 * 1024 * 1024:
            try:
                mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
            except OSError:  # Some network filesystems cannot map files.
                mapping = None
        else:
            mapping = None
        if mapping is None:
            image = cv2.imdecode(np.frombuffer(source.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        else:
            with mapping:
                image = cv2.imdecode(np.frombuffer(mapping, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The file is damaged or uses an unsupported image encoding.")
    return image


def open_image(source, *, raw_min_edge=0):
    """Open a photo with Pillow, from a path or an open binary file.

    Use it as a context manager: ``with open_image(path) as image: ...``. The image is
    opened lazily, so callers can still use ``draft()`` before the pixels are decoded.
    A RAW path opens as its embedded preview, or as a half-size develop when the preview's
    longer edge is under ``raw_min_edge``; ``image.info["raw"]`` then holds ``RawDetails``.
    """
    path = source if isinstance(source, (str, os.PathLike)) else getattr(source, "name", "")
    if is_raw_name(path):
        return _open_raw(source, path, raw_min_edge)
    return Image.open(source)


def _read_raw(source):
    try:
        return rawpy.imread(source)
    except rawpy.LibRawError as exc:
        raise ValueError("The RAW file is damaged or from a camera LibRaw does not support.") from exc


def _open_raw(source, path, min_edge):
    if source is path:
        with open(path, "rb") as opened:  # Python's open() handles any Windows path; missing files raise OSError
            raw = _read_raw(opened)
    else:
        raw = _read_raw(source)
    with raw:
        flip = raw.sizes.flip
        width, height = raw.sizes.width, raw.sizes.height
        if flip in (5, 6):
            width, height = height, width
        try:
            thumb = raw.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError, rawpy.LibRawDataError):
            thumb = None
        preview = None
        if thumb is not None and thumb.format == rawpy.ThumbFormat.JPEG:
            preview = Image.open(io.BytesIO(thumb.data))
        elif thumb is not None and thumb.format == rawpy.ThumbFormat.BITMAP:
            preview = Image.fromarray(thumb.data)

        developed = preview is None or max(preview.size) < min_edge
        if developed:
            try:
                # postprocess turns the picture upright itself
                pixels = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
            except rawpy.LibRawError as exc:
                raise ValueError("The RAW file could not be developed.") from exc
    # Release LibRaw's working buffers before allocating the Pillow RGB copy.
    if developed:
        image = Image.fromarray(pixels)
        if preview is not None and preview.info.get("exif"):
            image.info["exif"] = preview.info["exif"]  # keep the camera details
            image.getexif()[_ORIENTATION] = 1  # already upright
    else:
        image = preview
        exif = image.getexif()
        if exif.get(_ORIENTATION, 1) == 1 and flip in _LIBRAW_FLIP_TO_ORIENTATION:
            exif[_ORIENTATION] = _LIBRAW_FLIP_TO_ORIENTATION[flip]
    image.info["raw"] = RawDetails(os.path.splitext(str(path))[1][1:].upper(), width, height, developed)
    return image


# Pillow modes that hold more than 8 bits per pixel. A plain convert("RGB") clips them, which
# turns a 16-bit grayscale scan into a white image, so they are scaled to 8 bits first.
WIDE_GRAYSCALE_MODES = {"I", "I;16", "I;16B", "I;16L", "I;16N"}


def to_rgb(image):
    """Return an upright 8-bit RGB copy of a Pillow image, for thumbnails and comparisons.

    Applies the EXIF orientation, and scales 16-bit and 32-bit grayscale (common in scanned
    TIFFs) to 8 bits instead of clipping it.
    """
    image = ImageOps.exif_transpose(image)
    if image.mode in WIDE_GRAYSCALE_MODES:
        values = np.asarray(image)
        maximum = 65535.0 if image.mode.startswith("I;16") else max(float(values.max()), 1.0)
        # Bound float64 scratch space to about 8 MiB even for large scans.
        scaled = np.empty(values.shape, dtype=np.uint8)
        rows = max(1, (1 << 20) // image.width)
        for start in range(0, image.height, rows):
            block = values[start:start + rows] * (255.0 / maximum)
            np.clip(block, 0, 255, out=block)
            scaled[start:start + rows] = block
        return Image.fromarray(scaled).convert("RGB")
    return image.convert("RGB")


def _decode_bgr_with_pillow(file_path):
    if is_raw_name(file_path):
        with open_image(file_path, raw_min_edge=RAW_PREVIEW_MIN_EDGE) as image:
            return np.ascontiguousarray(np.asarray(to_rgb(image))[:, :, ::-1])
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
    with open_image(file_path, raw_min_edge=min(max_edge, RAW_PREVIEW_MIN_EDGE)) as image:
        image.draft("RGB", (max_edge, max_edge))
        rgb = to_rgb(image)
    rgb.thumbnail((max_edge, max_edge))
    return rgb


def _scaled_size(width, height, max_edge):
    if max(width, height) <= max_edge:
        return width, height
    scale = max_edge / max(width, height)
    return max(1, int(width * scale)), max(1, int(height * scale))


def decode_bgr_downscaled(file_path, max_edge):
    """Decode a photo for analysis: ``(bgr, original_width, original_height)``.

    The array is upright and its longer edge is at most ``max_edge``. OpenCV formats are
    decoded at full size and shrunk with ``INTER_AREA``. HEIC is shrunk while it is still a
    Pillow image, so the full-size picture is never copied into NumPy: on a 12 MP iPhone
    photo that keeps about 100 MB out of each indexing process. Raises like ``decode_bgr``.
    """
    if os.path.splitext(str(file_path))[1].lower() not in PILLOW_ONLY_EXTENSIONS:
        image = decode_bgr(file_path)
        height, width = image.shape[:2]
        target = _scaled_size(width, height, max_edge)
        if target != (width, height):
            image = cv2.resize(image, target, interpolation=cv2.INTER_AREA)
        return image, width, height

    source = open(file_path, "rb")
    if not source.read(1):
        source.close()
        raise ValueError("The image file is empty.")
    source.seek(0)
    try:
        try:
            with open_image(source, raw_min_edge=RAW_PREVIEW_MIN_EDGE) as image:
                # a large JPEG (such as a RAW's preview) decodes straight at a reduced scale
                image.draft("RGB", (max_edge, max_edge))
                image.load()
                ImageOps.exif_transpose(image, in_place=True)
                width, height = image.size
                target = _scaled_size(width, height, max_edge)
                # BOX averages the covered pixels, the same idea as OpenCV's INTER_AREA
                small = image.resize(target, Image.Resampling.BOX) if target != (width, height) else image.copy()
        except (Image.UnidentifiedImageError, SyntaxError, EOFError) as exc:
            raise ValueError("The file is damaged or uses an unsupported image encoding.") from exc
    finally:
        source.close()
    if small.mode != "RGB":
        small = to_rgb(small)
    return np.ascontiguousarray(np.asarray(small)[:, :, ::-1]), width, height
