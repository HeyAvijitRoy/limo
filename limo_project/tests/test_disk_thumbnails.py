"""Browse Disk reuses index thumbnails and caches the ones it makes."""

import os
from io import BytesIO

import pytest
from PIL import Image

from limo_project.engine import gallery
from limo_project.engine.database import DatabaseManager
from limo_project.engine.gallery import ThumbnailCache, disk_thumbnail


def make_photo(path, color=(200, 40, 40)):
    Image.new("RGB", (400, 300), color).save(path, quality=90)
    return path


def jpeg_bytes(color):
    buffer = BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, "JPEG")
    return buffer.getvalue()


@pytest.fixture
def no_decoding(monkeypatch):
    calls = []

    def fail(path):
        calls.append(path)
        raise AssertionError(f"decoded {path}")

    monkeypatch.setattr(gallery, "read_disk_thumbnail", fail)
    return calls


@pytest.fixture
def counted_decoding(monkeypatch):
    calls = []
    real = gallery.read_disk_thumbnail

    def counted(path):
        calls.append(path)
        return real(path)

    monkeypatch.setattr(gallery, "read_disk_thumbnail", counted)
    return calls


def index(db, path, thumbnail):
    db.save_preview(str(path), os.stat(path), thumbnail)


def test_an_unchanged_indexed_photo_uses_its_stored_thumbnail(tmp_path, no_decoding):
    db = DatabaseManager(str(tmp_path / "library.db"))
    photo = make_photo(tmp_path / "photo.jpg")
    stored = jpeg_bytes((1, 2, 3))
    index(db, photo, stored)

    indexed = db.get_indexed_thumbnails([str(photo)])

    assert disk_thumbnail(str(photo), indexed, cache=ThumbnailCache(1 << 20)) == stored
    assert no_decoding == []


def test_paths_match_whatever_the_case_and_slashes(tmp_path, no_decoding):
    db = DatabaseManager(str(tmp_path / "library.db"))
    folder = tmp_path / "Photos"
    folder.mkdir()
    photo = make_photo(folder / "Beach.jpg")
    stored = jpeg_bytes((4, 5, 6))
    index(db, photo, stored)

    variant = str(photo).replace("\\", "/").replace("Photos", "PHOTOS").replace("Beach", "beach")
    indexed = db.get_indexed_thumbnails([variant])

    assert disk_thumbnail(variant, indexed, cache=ThumbnailCache(1 << 20)) == stored


def test_an_edited_photo_is_decoded_again(tmp_path, counted_decoding):
    db = DatabaseManager(str(tmp_path / "library.db"))
    photo = make_photo(tmp_path / "photo.jpg")
    index(db, photo, jpeg_bytes((1, 2, 3)))
    make_photo(photo, color=(20, 60, 220))
    stat = os.stat(photo)
    os.utime(photo, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))

    thumbnail = disk_thumbnail(str(photo), db.get_indexed_thumbnails([str(photo)]), cache=ThumbnailCache(1 << 20))

    assert counted_decoding == [str(photo)]
    assert Image.open(BytesIO(thumbnail)).convert("RGB").getpixel((10, 10))[2] > 150


def test_photos_that_are_not_indexed_are_decoded_once_per_session(tmp_path, counted_decoding):
    photo = make_photo(tmp_path / "photo.jpg")
    cache = ThumbnailCache(1 << 20)

    first = disk_thumbnail(str(photo), {}, cache=cache)
    second = disk_thumbnail(str(photo), {}, cache=cache)

    assert first == second and first.startswith(b"\xff\xd8")
    assert counted_decoding == [str(photo)]


def test_the_session_cache_drops_the_least_recently_used_first():
    cache = ThumbnailCache(25)
    cache.put("a", b"x" * 10)
    cache.put("b", b"x" * 10)
    assert cache.get("a") is not None  # a is now the most recently used
    cache.put("c", b"x" * 10)

    assert cache.get("b") is None
    assert cache.get("a") is not None and cache.get("c") is not None
    assert cache.used <= 25
    cache.put("huge", b"x" * 100)
    assert cache.get("huge") is None


def test_missing_or_unreadable_files_give_no_thumbnail(tmp_path):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not a photo")
    cache = ThumbnailCache(1 << 20)

    assert disk_thumbnail(str(tmp_path / "missing.jpg"), {}, cache=cache) is None
    assert disk_thumbnail(str(broken), {}, cache=cache) is None
    assert cache.used == 0


def test_no_indexed_paths_means_no_query(tmp_path):
    db = DatabaseManager(str(tmp_path / "library.db"))
    assert db.get_indexed_thumbnails([]) == {}
