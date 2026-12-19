import sqlite3
from contextlib import closing

import numpy as np
import pytest
from PIL import Image

from limo_project.engine import indexing, vision_core
from limo_project.engine.database import DatabaseManager, decode_face_box, encode_face_box

BOX = (0.1, 0.6, 0.5, 0.2)  # top, right, bottom, left


def test_boxes_round_trip_through_the_column():
    assert decode_face_box(encode_face_box(BOX)) == pytest.approx(BOX)
    assert decode_face_box(encode_face_box(None)) is False  # looked up, not found
    assert decode_face_box(None) is None  # never looked up


def test_indexing_stores_boxes_and_keeps_them_for_unchanged_faces(tmp_path):
    db = DatabaseManager(tmp_path / "library.db")
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"x")
    face = np.full(128, 0.1)
    db.save_indexed_file(str(photo), photo.stat(), 1, "Portrait", b"t", None, [face], [BOX])
    [stored] = db.get_all_embeddings()
    assert stored["face_box"] == pytest.approx(BOX)

    db.save_indexed_file(str(photo), photo.stat(), 1, "Portrait", b"t", None, [face])  # no boxes given
    [again] = db.get_all_embeddings()
    assert again["embedding_id"] == stored["embedding_id"] and again["face_box"] == pytest.approx(BOX)

    db.set_face_boxes({stored["embedding_id"]: None})
    assert db.get_all_embeddings()[0]["face_box"] is False


def test_a_library_from_an_older_version_gains_the_column(tmp_path):
    path = tmp_path / "library.db"
    DatabaseManager(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("ALTER TABLE face_embeddings DROP COLUMN face_box")
        conn.execute("PRAGMA user_version = 2")
    db = DatabaseManager(path)
    with closing(sqlite3.connect(path)) as conn:
        assert "face_box" in {row[1] for row in conn.execute("PRAGMA table_info(face_embeddings)")}
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
    assert db.get_all_embeddings() == []


def test_analysis_reports_boxes_as_fractions_of_the_image(monkeypatch, tmp_path):
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 200), "gray").save(photo)
    monkeypatch.setattr(indexing, "extract_faces_and_embeddings",
                        lambda image, strict: ([(20, 240, 100, 80)], [np.zeros(128)]))
    *_, boxes = indexing.analyze_photo(str(photo), on_preview=lambda *_: None)
    assert boxes == [pytest.approx((0.1, 0.6, 0.5, 0.2))]


def test_find_face_box_picks_the_same_face_or_none(monkeypatch):
    image = np.zeros((200, 400, 3), np.uint8)
    monkeypatch.setattr(vision_core, "load_and_downscale_image", lambda path, edge, strict: (image, 400, 200))
    faces = ([(20, 240, 100, 80), (0, 40, 40, 0)], [np.full(128, 0.2), np.zeros(128)])
    monkeypatch.setattr(vision_core, "extract_faces_and_embeddings", lambda img: faces)
    assert vision_core.find_face_box("x.jpg", np.full(128, 0.2)) == pytest.approx(BOX)
    assert vision_core.find_face_box("x.jpg", np.full(128, 0.5)) is None  # no face close enough
