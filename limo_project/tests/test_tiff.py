"""TIFF photos, including the variants scanners and cameras produce."""

from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image, TiffImagePlugin
from PIL.ExifTags import Base, IFD

from limo_project.engine import image_io, photo_metadata
from limo_project.engine.duplicates import visual_signature
from limo_project.engine.gallery import read_disk_thumbnail
from limo_project.engine.vision_core import scan_image_entries

RED, BLUE = (200, 40, 40), (20, 60, 220)


def two_tone(size=(64, 32)):
    """Blue left half, red right half, so orientation and color mistakes show up."""
    image = Image.new("RGB", size, RED)
    image.paste(BLUE, (0, 0, size[0] // 2, size[1]))
    return image


def save_variant(path, variant):
    image = two_tone()
    if variant == "plain":
        image.save(path)
    elif variant == "lzw":
        image.save(path, compression="tiff_lzw")
    elif variant == "jpeg-compressed":
        image.save(path, compression="jpeg")
    elif variant == "cmyk":
        image.convert("CMYK").save(path)
    elif variant == "multipage":
        image.save(path, save_all=True, append_images=[Image.new("RGB", (8, 8))])
    elif variant == "rgb16":
        # OpenCV writes channels as BGR; 16-bit values scaled from the 8-bit colors
        bgr = np.asarray(image)[:, :, ::-1].astype(np.uint16) * 257
        cv2.imwrite(str(path), bgr)
    else:
        raise ValueError(variant)
    return path


VARIANTS = ["plain", "lzw", "jpeg-compressed", "cmyk", "multipage", "rgb16"]


def close(actual, expected, tolerance=12):
    return all(abs(int(a) - int(e)) <= tolerance for a, e in zip(actual, expected))


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_tiff_variant_decodes_for_indexing(tmp_path, variant):
    image = image_io.decode_bgr(str(save_variant(tmp_path / f"{variant}.tif", variant)))

    assert image.shape == (32, 64, 3)
    assert close(image[16, 60][::-1], RED)  # BGR to RGB
    assert close(image[16, 4][::-1], BLUE)


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_tiff_variant_gets_a_thumbnail_and_a_duplicate_signature(tmp_path, variant):
    path = save_variant(tmp_path / f"{variant}.tiff", variant)

    thumbnail = Image.open(BytesIO(read_disk_thumbnail(str(path))))
    assert thumbnail.format == "JPEG"
    assert close(thumbnail.convert("RGB").getpixel((thumbnail.width - 2, thumbnail.height // 2)), RED, 20)
    with path.open("rb") as source:
        bits, color, ratio = visual_signature(source)
    assert ratio == 2.0


def make_gray16(path):
    ramp = np.tile(np.linspace(0, 65535, 64, dtype=np.uint16), (32, 1))
    Image.fromarray(ramp).save(path)
    return path


def test_16_bit_grayscale_is_scaled_not_clipped_to_white(tmp_path):
    path = make_gray16(tmp_path / "scan16.tif")

    with image_io.open_image(path) as image:
        assert image.mode.startswith("I;16")
        rgb = image_io.to_rgb(image)
    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0))[0] < 10
    assert 110 < rgb.getpixel((32, 0))[0] < 145
    assert rgb.getpixel((63, 0))[0] > 245

    thumbnail = Image.open(BytesIO(read_disk_thumbnail(str(path)))).convert("L")
    assert thumbnail.getpixel((0, 0)) < 30, "a 16-bit scan must not turn into a white thumbnail"


def test_to_rgb_keeps_8_bit_photos_unchanged():
    image = two_tone()
    assert np.array_equal(np.asarray(image_io.to_rgb(image)), np.asarray(image))


def test_scanner_finds_tiff_files_in_any_case(tmp_path):
    for name in ["scan.tif", "PRINT.TIFF", "notes.txt", "photo.jpg"]:
        (tmp_path / name).write_bytes(b"x")

    found = sorted(entry.name for entry in scan_image_entries(str(tmp_path)))

    assert found == ["PRINT.TIFF", "photo.jpg", "scan.tif"]


def test_tiff_metadata_is_read(tmp_path):
    exif = Image.Exif()
    exif[Base.Make] = "Example Scanner"
    exif[IFD.Exif] = {Base.DateTimeOriginal: "2009:07:04 10:15:00",
                      Base.FNumber: TiffImagePlugin.IFDRational(4)}
    # Pillow cannot write a TIFF from a freshly built Exif with a sub-IFD, so tag a JPEG first
    # and carry its EXIF over, the way converted scans and exports arrive.
    jpeg = tmp_path / "tagged.jpg"
    two_tone().save(jpeg, exif=exif)
    path = tmp_path / "tagged.tif"
    with Image.open(jpeg) as source:
        source.save(path, exif=source.getexif())

    info = dict(photo_metadata.read_photo_info(str(path)).fields)

    assert info["File type"] == "TIFF"
    assert info["Dimensions"] == "64 x 32 px"
    assert info["Date taken"] == "2009-07-04 10:15:00"
    assert photo_metadata.read_capture_month(str(path)) == "2009-07"


def test_viewer_opens_tiff_through_qt(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from limo_project.ui.photo_viewer import read_photo_preview

    app = QApplication.instance() or QApplication([])
    image, error = read_photo_preview(str(save_variant(tmp_path / "view.tif", "lzw")))

    assert not image.isNull(), error
    assert (image.width(), image.height()) == (64, 32)
    assert app is not None


def test_a_large_16_bit_scan_gets_a_duplicate_signature(tmp_path):
    # over twice 1536 px, so Pillow shrinks in two steps, and its first step rejects 16-bit images
    ramp = np.tile(np.linspace(0, 65535, 3200).astype(np.uint16), (2400, 1))
    path = tmp_path / "scan.tif"
    Image.fromarray(ramp).save(path)
    with Image.open(path) as saved:
        assert saved.mode == "I;16"
    with path.open("rb") as source:
        bits, color, ratio = visual_signature(source)
    assert ratio == pytest.approx(3200 / 2400)
    assert color.mean() > 60  # a visible ramp, not a white or black image


@pytest.mark.parametrize("fallback", [False, True])
def test_large_tiff_matches_opencv_and_releases_file(tmp_path, monkeypatch, fallback):
    path = tmp_path / "scan.tif"
    pixels = np.zeros((2048, 2800, 3), dtype=np.uint8)
    pixels[::2] = [30, 90, 240]
    Image.fromarray(pixels).save(path, compression="raw")
    assert path.stat().st_size > 16 * 1024 * 1024
    if fallback:
        def unavailable(*args, **kwargs):
            raise OSError("mapping unavailable")
        monkeypatch.setattr(image_io.mmap, "mmap", unavailable)
    result = image_io.decode_bgr(path)
    path.unlink()
    assert np.array_equal(result, pixels[:, :, ::-1])


@pytest.mark.parametrize("dtype", [np.uint16, np.int32])
def test_grayscale_blocks_match_whole_image_scaling(dtype):
    values = np.arange(1025 * 1024, dtype=np.int32).reshape(1025, 1024) - 100
    values = values.astype(dtype)
    maximum = 65535.0 if dtype == np.uint16 else float(values.max())
    expected = np.clip(values.astype(np.float64) * (255.0 / maximum), 0, 255).astype(np.uint8)
    actual = np.asarray(image_io.to_rgb(Image.fromarray(values)))
    assert np.all(actual == expected[:, :, None])
