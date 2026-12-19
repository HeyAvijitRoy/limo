"""Read camera metadata locally without changing the image."""

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from struct import error as StructError

from PIL import Image
from PIL.ExifTags import Base, GPS, IFD

from limo_project.engine.image_io import open_image

METADATA_ERRORS = (OSError, ValueError, TypeError, SyntaxError, EOFError, StructError, Image.DecompressionBombError)


@dataclass(frozen=True)
class PhotoInfo:
    fields: tuple[tuple[str, str], ...] = ()
    has_location: bool = False
    note: str = ""


def _text(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value.strip("\x00 \t\r\n") if isinstance(value, str) else ""


def _name(make, model):
    make, model = _text(make), _text(model)
    if make and model and not model.casefold().startswith(make.casefold()):
        return f"{make} {model}"
    return model or make


def _positive(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return None
    return result if isfinite(result) and result > 0 else None


def _exposure(value):
    if value is None:
        return ""
    if value < 1:
        reciprocal = 1 / value
        denominator = round(reciprocal) if isfinite(reciprocal) else 0
        if denominator > 1 and abs(1 / denominator - value) <= value * .005:
            return f"1/{denominator} s"
    return f"{value:.4g} s"


def _capture_time(value, offset):
    value = _text(value)
    if not value:
        return ""
    try:
        value = datetime.strptime(value, "%Y:%m:%d %H:%M:%S").isoformat(sep=" ")
    except ValueError:
        pass
    offset = _text(offset)
    return f"{value} {offset}" if offset else value


def read_capture_month(path):
    try:
        with open_image(path) as image:
            exif = image.getexif()
            value = exif.get_ifd(IFD.Exif).get(Base.DateTimeOriginal) or exif.get(Base.DateTimeOriginal)
            if not value and "raw" in image.info:
                value = exif.get(Base.DateTime)  # LibRaw records the capture time here
    except OSError:
        return None
    except METADATA_ERRORS:
        return ""
    try:
        captured = datetime.strptime(_text(value), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return ""
    return f"{captured.year:04d}-{captured.month:02d}"


def read_photo_info(path):
    try:
        with open_image(path) as image:
            raw = image.info.get("raw")
            width, height = (raw.width, raw.height) if raw else image.size
            fields = (
                ("File type", f"{raw.format} (RAW)" if raw else image.format or ""),
                ("Dimensions", f"{width:,} x {height:,} px"),
            )
            try:
                exif = image.getexif()
                tags = dict(exif)
                tags.update(exif.get_ifd(IFD.Exif))
            except METADATA_ERRORS:
                return PhotoInfo(fields, note="Camera metadata could not be read.")
    except METADATA_ERRORS:
        return PhotoInfo(note="Photo information could not be read.")

    taken = tags.get(Base.DateTimeOriginal) or (tags.get(Base.DateTime) if raw else None)
    capture = _capture_time(taken, tags.get(Base.OffsetTimeOriginal))
    aperture = _positive(tags.get(Base.FNumber))
    focal_length = _positive(tags.get(Base.FocalLength))
    iso = _positive(tags.get(Base.ISOSpeedRatings) or tags.get(Base.ISOSpeed))
    details = (
        ("Date taken", capture),
        ("Camera", _name(tags.get(Base.Make), tags.get(Base.Model))),
        ("Lens", _name(tags.get(Base.LensMake), tags.get(Base.LensModel))),
        ("Shutter speed", _exposure(_positive(tags.get(Base.ExposureTime)))),
        ("Aperture", f"f/{aperture:g}" if aperture is not None else ""),
        ("ISO", f"{iso:g}" if iso is not None else ""),
        ("Focal length", f"{focal_length:g} mm" if focal_length is not None else ""),
    )
    details = tuple((label, value) for label, value in details if value)
    return PhotoInfo(
        fields=tuple((label, value) for label, value in fields if value) + details,
        has_location=bool(tags.get(IFD.GPSInfo)),
        note="" if details else "No camera details available.",
    )


def _coordinate(values, reference, positive, negative, limit):
    reference = _text(reference).upper()
    if reference not in (positive, negative) or not isinstance(values, (list, tuple)) or len(values) != 3:
        return None
    try:
        degrees, minutes, seconds = map(float, values)
    except (ValueError, TypeError, OverflowError, ZeroDivisionError):
        return None
    if not (0 <= degrees <= limit and 0 <= minutes < 60 and 0 <= seconds < 60):
        return None
    result = degrees + minutes / 60 + seconds / 3600
    if result > limit:
        return None
    return -result if reference == negative else result


def read_photo_location(path):
    """Read the GPS directory only when the location is explicitly requested."""
    try:
        with open_image(path) as image:
            gps = image.getexif().get_ifd(IFD.GPSInfo)
    except METADATA_ERRORS:
        return None
    latitude = _coordinate(gps.get(GPS.GPSLatitude), gps.get(GPS.GPSLatitudeRef), "N", "S", 90)
    longitude = _coordinate(gps.get(GPS.GPSLongitude), gps.get(GPS.GPSLongitudeRef), "E", "W", 180)
    if latitude is None or longitude is None:
        return None
    return f"{latitude:.6f}, {longitude:.6f}"
