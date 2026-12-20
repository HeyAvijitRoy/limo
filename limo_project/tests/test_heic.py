"""HEIC photos, as iPhones save them, read through pi-heif.

The fixtures in fixtures/heic are made by scripts/make_heic_fixtures.py: a 128 x 64 photo with
a blue left half and a red right half, the same photo marked as rotated (EXIF orientation 6),
and the same photo with camera EXIF data.
"""

import shutil
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from limo_project.engine import image_io, photo_metadata
from limo_project.engine.duplicates import visual_signature
from limo_project.engine.gallery import read_disk_thumbnail
from limo_project.engine.vision_core import load_and_downscale_image, scan_image_entries

FIXTURES = Path(__file__).parent / "fixtures" / "heic"
RED, BLUE = (200, 40, 40), (20, 60, 220)

pytestmark = pytest.mark.skipif(not image_io.HEIF_AVAILABLE, reason="pi-heif is not installed")


def fixture(name):
    return str(FIXTURES / name)


def close(actual, expected, tolerance=6):
    return all(abs(int(a) - int(e)) <= tolerance for a, e in zip(actual, expected))


def test_heic_decodes_for_indexing_with_correct_colors():
    image = image_io.decode_bgr(fixture("two_tone.heic"))

    assert image.shape == (64, 128, 3)
    assert image.flags["C_CONTIGUOUS"]
    assert close(image[32, 4][::-1], BLUE)
    assert close(image[32, 124][::-1], RED)


def test_a_rotated_iphone_photo_is_turned_upright_exactly_once():
    # pi-heif applies the rotation itself and resets the EXIF orientation, so
    # to_rgb's exif_transpose must not rotate it a second time.
    image = image_io.decode_bgr(fixture("rotated.heic"))

    assert image.shape[:2] == (128, 64), "portrait, rotated once"
    assert close(image[4, 32][::-1], BLUE), "the left half becomes the top after a quarter turn"
    assert close(image[124, 32][::-1], RED)


def test_heic_is_shrunk_before_it_becomes_an_array():
    # Downscaling inside Pillow keeps the full-size picture out of NumPy; the result must still
    # match a full decode shrunk the OpenCV way closely, and report the original size.
    import cv2
    import numpy as np

    small, width, height = image_io.decode_bgr_downscaled(fixture("rotated.heic"), 32)

    assert (width, height) == (64, 128), "original size, after rotation"
    assert small.shape == (32, 16, 3)
    assert small.flags["C_CONTIGUOUS"]
    reference = cv2.resize(image_io.decode_bgr(fixture("rotated.heic")), (16, 32), interpolation=cv2.INTER_AREA)
    assert np.abs(small.astype(int) - reference.astype(int)).mean() < 2
    assert close(small[1, 8][::-1], BLUE)
    assert close(small[30, 8][::-1], RED)


def test_heic_goes_through_the_indexer_entry_point():
    image, width, height = load_and_downscale_image(fixture("two_tone.heic"), strict=True)

    assert (width, height) == (128, 64)
    assert image.shape == (64, 128, 3)


def test_heic_thumbnail_and_duplicate_signature():
    thumbnail = Image.open(BytesIO(read_disk_thumbnail(fixture("rotated.heic"))))
    assert thumbnail.format == "JPEG"
    assert thumbnail.height > thumbnail.width

    with open(fixture("two_tone.heic"), "rb") as source:
        _, _, ratio = visual_signature(source)
    assert ratio == 2.0


def test_heic_camera_metadata_is_read():
    info = dict(photo_metadata.read_photo_info(fixture("tagged.heic")).fields)

    assert info["File type"] == "HEIF"
    assert info["Dimensions"] == "128 x 64 px"
    assert info["Date taken"] == "2025-08-14 18:42:07"
    assert info["Camera"] == "Example Phone 15"
    assert info["Aperture"] == "f/1.78"
    assert photo_metadata.read_capture_month(fixture("tagged.heic")) == "2025-08"


def test_scanner_and_dialog_include_heic(tmp_path):
    for name in ["IMG_0001.HEIC", "photo.heif", "clip.mov"]:
        (tmp_path / name).write_bytes(b"x")

    assert sorted(e.name for e in scan_image_entries(str(tmp_path))) == ["IMG_0001.HEIC", "photo.heif"]
    assert "*.heic" in image_io.file_dialog_filter()


def test_canon_10_bit_hif_reads_as_8_bit_with_correct_colors():
    image = image_io.decode_bgr(fixture("canon_10bit.hif"))
    assert image.shape == (64, 128, 3)
    assert image.dtype.name == "uint8"
    assert close(image[32, 4][::-1], BLUE)
    assert close(image[32, 124][::-1], RED)

    small, width, height = image_io.decode_bgr_downscaled(fixture("canon_10bit.hif"), 32)
    assert (width, height) == (128, 64) and small.shape == (16, 32, 3)
    thumbnail = Image.open(BytesIO(read_disk_thumbnail(fixture("canon_10bit.hif"))))
    assert close(thumbnail.convert("RGB").getpixel((thumbnail.width - 3, thumbnail.height // 2)), RED, 20)


def test_damaged_or_empty_heic_reports_a_value_error(tmp_path):
    empty = tmp_path / "empty.heic"
    empty.write_bytes(b"")
    damaged = tmp_path / "damaged.heic"
    damaged.write_bytes(b"\x00\x00\x00\x18ftypheic not really")

    with pytest.raises(ValueError, match="empty"):
        image_io.decode_bgr(str(empty))
    with pytest.raises(ValueError, match="damaged"):
        image_io.decode_bgr(str(damaged))
    assert load_and_downscale_image(str(damaged)) == (None, 0, 0)
    assert read_disk_thumbnail(str(damaged)) is None


def test_non_ascii_heic_path(tmp_path):
    folder = tmp_path / "Zoë's фото"
    folder.mkdir()
    path = folder / "été.heic"
    shutil.copy(fixture("two_tone.heic"), path)

    assert image_io.decode_bgr(str(path)).shape == (64, 128, 3)


def test_viewer_falls_back_when_qt_cannot_read_heic(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtGui import QImageReader
    from PyQt6.QtWidgets import QApplication
    from limo_project.ui.photo_viewer import read_photo_preview

    app = QApplication.instance() or QApplication([])  # keep a reference or Qt tears it down
    assert QImageReader(fixture("rotated.heic")).read().isNull(), "Qt itself has no HEIC decoder"

    image, error = read_photo_preview(fixture("rotated.heic"))

    assert not image.isNull(), error
    assert (image.width(), image.height()) == (64, 128)
    assert close(image.pixelColor(32, 4).getRgb()[:3], BLUE)

    small, _ = read_photo_preview(fixture("two_tone.heic"), max_edge=32)
    assert max(small.width(), small.height()) <= 32


def test_viewer_still_reports_unreadable_files(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from limo_project.ui.photo_viewer import read_photo_preview

    app = QApplication.instance() or QApplication([])  # keep a reference or Qt tears it down
    broken = tmp_path / "broken.heic"
    broken.write_bytes(b"not a photo")

    image, error = read_photo_preview(str(broken))

    assert image.isNull()
    assert error
