import sqlite3
import time
from contextlib import closing
from io import BytesIO

import numpy as np
import pytest
from PIL import Image
from PyQt6.QtWidgets import QApplication

from limo_project.engine import indexing, vision_core
from limo_project.engine.database import DatabaseManager, decode_face_box, encode_face_box

BOX = (0.1, 0.6, 0.5, 0.2)  # top, right, bottom, left


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])  # keep a reference or Qt tears it down
    return app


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


def jpeg(size=(200, 100)):
    buffer = BytesIO()
    Image.new("RGB", size, "black").save(buffer, "JPEG")
    return buffer.getvalue()


def test_a_result_tile_marks_its_face(app):
    from limo_project.ui.main_window import ImageTile

    tile = ImageTile("C:/p/a.jpg", "a.jpg", "Portrait", jpeg(), distance=0.3, embedding_id=1, face_box=BOX)
    image = tile.img_label.pixmap().toImage()
    width, height = image.width(), image.height()
    edge = image.pixelColor(int(0.4 * width), int(0.1 * height) - 2)
    assert edge.blue() > 200 and edge.red() > 120  # the accent box above the face
    assert image.pixelColor(int(0.9 * width), int(0.9 * height)).blue() < 40

    plain = ImageTile("C:/p/b.jpg", "b.jpg", "Portrait", jpeg())
    assert plain.img_label.pixmap().toImage().pixelColor(int(0.4 * width), int(0.1 * height) - 2).blue() < 40
    plain.set_face_box(BOX)  # a box found later is drawn on the thumbnail already shown
    assert plain.img_label.pixmap().toImage().pixelColor(int(0.4 * width), int(0.1 * height) - 2).blue() > 200


def test_face_search_finds_missing_boxes_in_the_background(app, tmp_path, monkeypatch):
    from limo_project.ui import main_window

    from concurrent.futures import ThreadPoolExecutor

    # the real lookup runs in a helper process; a thread lets the test count the calls
    monkeypatch.setattr(main_window, "ProcessPoolExecutor", lambda **options: ThreadPoolExecutor(1))
    looked_up = []
    monkeypatch.setattr(main_window, "find_face_box",
                        lambda path, vector: looked_up.append(path) or (BOX if path.endswith("0.jpg") else None))
    window = main_window.MainWindow(tmp_path / "library.db")
    window.show()
    try:
        with closing(sqlite3.connect(window.db.db_path)) as conn, conn:
            for n in range(2):
                file_id = conn.execute(
                    "INSERT INTO media_files (absolute_path, file_name, date_modified, category_label, thumbnail_blob) "
                    "VALUES (?, ?, ?, 'Portrait', ?)", (str(tmp_path / f"{n}.jpg"), f"{n}.jpg", n, jpeg())).lastrowid
                vector = np.zeros(128)
                vector[n] = 0.2
                conn.execute("INSERT INTO face_embeddings (file_id, embedding_vector) VALUES (?, ?)",
                             (file_id, vector.tobytes()))
        window.set_face_reference("reference.jpg", np.zeros(128), b"")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (
                len(looked_up) == 2 and window.face_box_thread is None and window.gallery_thread is None):
            app.processEvents()
            time.sleep(0.01)
        assert sorted(looked_up) == sorted(str(tmp_path / f"{n}.jpg") for n in range(2))
        boxes = {item["file_name"]: item["face_box"] for item in window.db.get_all_embeddings()}
        assert boxes["0.jpg"] == pytest.approx(BOX) and boxes["1.jpg"] is False
        tiles = {tile.file_path: tile for tile in window.gallery_tiles.values()}
        assert tiles[str(tmp_path / "0.jpg")].face_box == pytest.approx(BOX)

        window.request_gallery()  # boxes are saved: a new search looks nothing up again
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and window.gallery_thread is not None:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert len(looked_up) == 2
    finally:
        window.close()
