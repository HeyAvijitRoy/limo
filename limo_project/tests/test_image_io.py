import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from PIL.ExifTags import Base

from limo_project.engine import image_io
from limo_project.engine.vision_core import IMAGE_EXTENSIONS, load_and_downscale_image


def make_photo(path, size=(40, 20), orientation=None):
    exif = Image.Exif()
    if orientation is not None:
        exif[Base.Orientation] = orientation
    image = Image.new("RGB", size, (200, 40, 40))
    image.paste((20, 60, 220), (0, 0, size[0] // 2, size[1]))
    image.save(path, exif=exif)
    return path


@pytest.mark.parametrize("name", ["a.jpg", "b.JPEG", "c.Png", "d.bmp", "e.WEBP", "f.tif", "g.TIFF", "h.heic", "i.HEIF", "j.HIF"])
def test_supported_extensions_in_any_case(name):
    assert image_io.is_image_name(name)


@pytest.mark.parametrize("name", ["notes.txt", "photo.jpg.part", "archive.zip", "no_extension", ".jpg.bak"])
def test_other_files_are_not_images(name):
    assert not image_io.is_image_name(name)


def test_the_file_dialog_lists_every_supported_extension():
    assert image_io.file_dialog_filter() == ("Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff *.heic *.heif *.hif "
                                             "*.dng *.cr2 *.cr3 *.nef *.nrw *.arw *.raf *.orf *.rw2 *.pef *.srw)")
    listed = set(re.findall(r"\*(\.\w+)", image_io.file_dialog_filter()))
    assert listed == image_io.IMAGE_EXTENSIONS


def test_vision_core_still_exposes_the_same_extension_set():
    assert IMAGE_EXTENSIONS is image_io.IMAGE_EXTENSIONS


def test_decode_reads_paths_with_non_ascii_characters(tmp_path):
    folder = tmp_path / "Zoë's фото"
    folder.mkdir()
    path = make_photo(folder / "été 写真.jpg")

    image = image_io.decode_bgr(str(path))

    assert image.shape == (20, 40, 3)
    expected = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(image, expected)


def test_decode_applies_the_exif_orientation(tmp_path):
    # Orientation 6 means the camera was rotated; the photo should come out portrait.
    image = image_io.decode_bgr(str(make_photo(tmp_path / "rotated.jpg", orientation=6)))
    assert image.shape[:2] == (40, 20)


def test_decode_reports_empty_damaged_and_missing_files(tmp_path):
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    damaged = tmp_path / "damaged.jpg"
    damaged.write_bytes(b"\xff\xd8 not really a jpeg")

    with pytest.raises(ValueError, match="empty"):
        image_io.decode_bgr(str(empty))
    with pytest.raises(ValueError, match="damaged"):
        image_io.decode_bgr(str(damaged))
    with pytest.raises(OSError):
        image_io.decode_bgr(str(tmp_path / "missing.jpg"))


def test_load_and_downscale_keeps_its_strict_and_lenient_behavior(tmp_path):
    damaged = tmp_path / "damaged.png"
    damaged.write_bytes(b"\x89PNG broken")
    large = make_photo(tmp_path / "large.png", size=(3000, 1500))

    assert load_and_downscale_image(str(damaged)) == (None, 0, 0)
    with pytest.raises(ValueError):
        load_and_downscale_image(str(damaged), strict=True)
    image, width, height = load_and_downscale_image(str(large))
    assert (width, height) == (3000, 1500)
    assert image.shape[:2] == (512, 1024)


def test_downscaled_decode_matches_the_original_algorithm_for_opencv_formats(tmp_path):
    path = make_photo(tmp_path / "large.jpg", size=(3000, 1500))

    image, width, height = image_io.decode_bgr_downscaled(str(path), 1024)

    expected = cv2.resize(image_io.decode_bgr(str(path)), (1024, 512), interpolation=cv2.INTER_AREA)
    assert (width, height) == (3000, 1500)
    assert np.array_equal(image, expected)


def test_downscaled_decode_leaves_small_photos_alone(tmp_path):
    path = make_photo(tmp_path / "small.png", size=(40, 20))

    image, width, height = image_io.decode_bgr_downscaled(str(path), 1024)

    assert (width, height) == (40, 20)
    assert np.array_equal(image, image_io.decode_bgr(str(path)))


def test_open_image_works_from_a_path_or_an_open_file_and_stays_lazy(tmp_path):
    path = make_photo(tmp_path / "photo.jpg", size=(800, 600))

    with image_io.open_image(path) as image:
        assert image.size == (800, 600)
        image.draft("RGB", (200, 150))
        assert image.size[0] <= 400
    with path.open("rb") as source, image_io.open_image(source) as image:
        assert image.format == "JPEG"


def test_photo_files_are_only_decoded_in_image_io():
    """Keep one place to add formats: no other module may open photo files itself."""
    package = Path(image_io.__file__).resolve().parents[1]
    pattern = re.compile(r"\bImage\.open\(|\bcv2\.(imread|imdecode)\(|\brawpy\.imread\(")
    offenders = [
        f"{path.relative_to(package)}:{number}"
        for path in package.rglob("*.py")
        if "tests" not in path.parts and path.name != "image_io.py"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert not offenders, "Read photos through engine/image_io.py instead: " + ", ".join(offenders)
