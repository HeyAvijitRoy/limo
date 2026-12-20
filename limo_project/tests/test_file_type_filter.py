import os
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from limo_project.engine import image_io
from limo_project.engine.database import DatabaseManager
from limo_project.engine.gallery import get_gallery_page

NAMES = ["a.jpg", "b.JPEG", "c.heic", "d.CR3", "e.nef", "f.tif", "g.png"]


@pytest.fixture
def library(tmp_path):
    db = DatabaseManager(tmp_path / "library.db")
    folder = tmp_path / "photos"
    folder.mkdir()
    with closing(sqlite3.connect(db.db_path)) as conn, conn:
        for n, name in enumerate(NAMES):
            path = folder / name
            path.write_bytes(b"x")
            file_id = conn.execute(
                "INSERT INTO media_files (absolute_path, file_name, date_modified, category_label, parent_path) "
                "VALUES (?, ?, ?, 'Portrait', ?)", (str(path), name, n, str(folder))).lastrowid
            vector = np.zeros(128)
            vector[n] = 0.2
            conn.execute("INSERT INTO face_embeddings (file_id, embedding_vector) VALUES (?, ?)", (file_id, vector.tobytes()))
    return db, folder


def names(page):
    return sorted(item["file_name"] for item in page.items)


def test_the_types_people_filter_by_are_offered():
    assert list(image_io.FILE_TYPES)[:3] == ["JPEG", "HEIC", "RAW"]
    assert ".cr3" in image_io.FILE_TYPES["RAW"] and ".tiff" in image_io.FILE_TYPES["TIFF"]
    assert image_io.has_extension("X.JPEG", image_io.FILE_TYPES["JPEG"])
    assert image_io.has_extension("anything.png", ())


@pytest.mark.parametrize("kind, expected", [("JPEG", ["a.jpg", "b.JPEG"]), ("RAW", ["d.CR3", "e.nef"]),
                                            ("HEIC", ["c.heic"]), ("TIFF", ["f.tif"])])
def test_the_library_shows_only_the_chosen_type(library, kind, expected):
    db, _ = library
    page = get_gallery_page(db, "All", False, None, 2, 0, None, None, 0.55, file_types=image_io.FILE_TYPES[kind])
    assert names(page) == expected
    assert page.total == len(expected)


def test_no_type_shows_everything_and_folders_count_the_type(library):
    db, folder = library
    assert len(get_gallery_page(db, "All", False, None, 2, 0, None, None, 0.55).items) == len(NAMES)
    folders = get_gallery_page(db, "All", True, None, 2, 0, None, None, 0.55, file_types=image_io.FILE_TYPES["RAW"])
    assert [count for _, count in folders.items] == [2]


def test_face_search_and_browse_disk_follow_the_type(library):
    db, folder = library
    matches = get_gallery_page(db, "All", False, None, 2, None, np.zeros(128), "ref", 0.9,
                               file_types=image_io.FILE_TYPES["RAW"])
    assert names(matches) == ["d.CR3", "e.nef"]
    (folder / "sub").mkdir()
    disk = get_gallery_page(db, "All", False, None, 2, 0, None, None, 0.55, disk_directory=str(folder),
                            file_types=image_io.FILE_TYPES["HEIC"])
    assert sorted(item["file_name"] for item in disk.items) == ["c.heic", "sub"]  # folders stay, to browse into
