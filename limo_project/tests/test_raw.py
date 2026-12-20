import io
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from limo_project.engine import image_io
from limo_project.engine.duplicates import PhotoFile, find_duplicates, is_raw_pair
from limo_project.engine.image_io import (
    IMAGE_EXTENSIONS,
    decode_bgr_downscaled,
    is_image_name,
    open_image,
    read_rgb_preview,
    to_rgb,
)
from limo_project.engine.photo_metadata import read_capture_month, read_photo_info

rawpy = pytest.importorskip("rawpy")

FIXTURE = Path(__file__).parent / "fixtures" / "raw" / "linear_rotated.dng"


def test_common_raw_formats_are_listed_in_any_case():
    for extension in (".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2"):
        assert extension in IMAGE_EXTENSIONS
        assert is_image_name("IMG_0001" + extension.upper())


def is_red(bgr):
    return int(bgr[2]) > int(bgr[0]) + 80


def is_blue(bgr):
    return int(bgr[0]) > int(bgr[2]) + 80


def test_a_raw_without_a_preview_is_developed_upright():
    bgr, width, height = decode_bgr_downscaled(str(FIXTURE), 1024)
    # stored 64 x 48 with the red half on the left, and orientation 6: upright it is 48 x 64, red on top
    assert bgr.shape[:2] == (64, 48)
    assert is_red(bgr[4, 24]) and is_blue(bgr[-4, 24])
    assert (width, height) == (48, 64)


def test_a_raw_opens_from_an_open_file_too():
    # the duplicate scanner passes open files, which Pillow alone would misread
    with open(FIXTURE, "rb") as source, open_image(source) as image:
        assert image.info["raw"].format == "DNG"
        assert image.info["raw"].developed


def test_photo_info_names_the_raw_format_and_its_size():
    fields = dict(read_photo_info(str(FIXTURE)).fields)
    assert fields["File type"] == "DNG (RAW)"
    assert fields["Dimensions"] == "48 x 64 px"


def test_the_viewer_shows_raw_through_image_io(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from limo_project.ui.photo_viewer import read_photo_preview

    app = QApplication.instance() or QApplication([])  # keep a reference or Qt tears it down
    image, error = read_photo_preview(str(FIXTURE))
    assert not image.isNull() and error == ""
    assert (image.width(), image.height()) == (48, 64)


def test_damaged_and_missing_raw_files_fail_cleanly(tmp_path):
    broken = tmp_path / "broken.nef"
    broken.write_bytes(b"not a raw file" * 100)
    with pytest.raises(ValueError):
        decode_bgr_downscaled(str(broken), 1024)
    with pytest.raises(OSError):
        open_image(str(tmp_path / "missing.cr3"))
    assert read_capture_month(str(broken)) == ""


def test_a_raw_and_its_jpeg_are_not_duplicates_but_a_copy_is(tmp_path, monkeypatch):
    from limo_project.engine import duplicates

    # every file looks the same, so only the pairing rule decides; reading the DNG must still work
    read = []
    monkeypatch.setattr(duplicates, "visual_signature",
                        lambda source: read.append(open_image(source).size) or (0, np.zeros((4, 4, 3)), 1.0))
    shoot = tmp_path / "shoot"
    shoot.mkdir()
    shutil.copy(FIXTURE, shoot / "IMG_0001.DNG")
    bgr, _, _ = decode_bgr_downscaled(str(FIXTURE), 1024)
    Image.fromarray(bgr[:, :, ::-1]).save(shoot / "IMG_0001.JPG", quality=95)

    report = find_duplicates(str(shoot), True, lambda: False, lambda *_: None)
    assert report.groups == [] and report.skipped == 0
    assert (48, 64) in read

    (tmp_path / "shoot" / "export").mkdir()
    shutil.copy(shoot / "IMG_0001.JPG", shoot / "export" / "IMG_0001 copy.jpg")
    report = find_duplicates(str(shoot), True, lambda: False, lambda *_: None)
    assert len(report.groups) == 1 and len(report.groups[0]) == 3


def test_is_raw_pair_needs_one_shot_and_a_raw():
    def photos(*paths):
        return [PhotoFile(path, 1, 1) for path in paths]

    assert is_raw_pair(photos("C:/a/IMG_1.CR3", "C:/a/img_1.jpg"))
    assert not is_raw_pair(photos("C:/a/IMG_1.jpg", "C:/a/IMG_1.png"))
    assert not is_raw_pair(photos("C:/a/IMG_1.CR3", "C:/b/IMG_1.jpg"))


# The camera preview path, with LibRaw replaced: real RAW files are too large to keep in the repo.

def jpeg(size, orientation=None):
    image = Image.new("RGB", size, "white")
    image.paste((255, 0, 0), (0, 0, size[0] // 2, size[1]))  # left half red
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    exif[0x010F] = "Camera maker"
    exif[0x0132] = "2024:06:26 07:27:58"  # LibRaw records the capture time as DateTime
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


class FakeRaw:
    def __init__(self, preview, flip=0, size=(6000, 4000)):
        self.preview = preview
        self.sizes = SimpleNamespace(flip=flip, width=size[0], height=size[1])
        self.developed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_thumb(self):
        if self.preview is None:
            raise rawpy.LibRawNoThumbnailError()
        return SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=self.preview)

    def postprocess(self, **options):
        self.developed = True
        assert options["half_size"]
        return np.full((300, 200, 3), 90, np.uint8)  # already upright, as LibRaw returns it


def use_fake(monkeypatch, tmp_path, fake, name="IMG_0001.CR3"):
    monkeypatch.setattr(image_io.rawpy, "imread", lambda source: fake)
    path = tmp_path / name
    path.write_bytes(b"raw")
    return str(path)


def test_the_camera_preview_is_used_and_turned_by_libraws_flip(monkeypatch, tmp_path):
    fake = FakeRaw(jpeg((1600, 1200)), flip=6)
    path = use_fake(monkeypatch, tmp_path, fake)
    with open_image(path, raw_min_edge=1024) as image:
        details = image.info["raw"]
        upright = to_rgb(image)
    assert not fake.developed and not details.developed
    assert upright.size == (1200, 1600)
    assert upright.getpixel((600, 50))[0] > 200 and upright.getpixel((600, 1550))[0] > 200
    assert upright.getpixel((600, 50))[1] < 60  # red on top after a clockwise turn
    assert (details.width, details.height) == (4000, 6000)


def test_the_previews_own_orientation_wins(monkeypatch, tmp_path):
    path = use_fake(monkeypatch, tmp_path, FakeRaw(jpeg((1600, 1200), orientation=3), flip=6))
    with open_image(path) as image:
        assert image.getexif()[0x0112] == 3


def test_analysis_decodes_a_large_preview_at_reduced_scale(monkeypatch, tmp_path):
    path = use_fake(monkeypatch, tmp_path, FakeRaw(jpeg((6400, 4800))))
    from PIL import JpegImagePlugin

    loads = []
    original_draft = JpegImagePlugin.JpegImageFile.draft
    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "draft",
                        lambda self, mode, size: loads.append(size) or original_draft(self, mode, size))
    bgr, _, _ = decode_bgr_downscaled(path, 1024)
    assert bgr.shape[:2] == (768, 1024)
    assert loads == [(1024, 1024)]


def test_a_small_preview_is_developed_instead_keeping_the_camera_details(monkeypatch, tmp_path):
    fake = FakeRaw(jpeg((672, 504), orientation=6), flip=6)
    path = use_fake(monkeypatch, tmp_path, fake, "PXL_0001.dng")
    bgr, _, _ = decode_bgr_downscaled(path, 1024)
    assert fake.developed
    assert bgr.shape[:2] == (300, 200)  # not turned a second time
    assert read_capture_month(path) == "2024-06"
    # a small view, such as a 400 px one, can use the small preview: no develop needed
    fake.developed = False
    assert read_rgb_preview(path, 400).size == (300, 400)
    assert not fake.developed
