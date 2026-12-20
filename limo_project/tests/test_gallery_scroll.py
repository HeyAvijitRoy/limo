from contextlib import closing
import sqlite3
from time import monotonic, sleep

import numpy as np
from PyQt6.QtWidgets import QApplication

from limo_project.ui.main_window import MainWindow


def wait_for(app, condition):
    deadline = monotonic() + 15
    while monotonic() < deadline:
        app.processEvents()
        if condition():
            return
        sleep(.01)
    raise AssertionError("Gallery did not reach the expected state")


def test_scrolling_virtualizes_tiles_and_face_feedback_keeps_scroll(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "gallery.db")
    window.show()
    try:
        # A lightweight library large enough to scroll well beyond the old first page.
        count = 310
        with closing(sqlite3.connect(window.db.db_path)) as conn, conn:
            conn.executemany("""
                INSERT INTO media_files (absolute_path, file_name, date_modified, category_label)
                VALUES (?, ?, ?, 'Portrait')
            """, [(str(tmp_path / f"{n}.jpg"), f"{n:04d}.jpg", n) for n in range(count)])
            # Distinct faces, each 0.3 from the reference and about 0.42 from one another, so
            # rejecting one face hides only that face (identical faces would all be hidden).
            faces = np.random.default_rng(7).normal(size=(count, 128))
            faces *= 0.3 / np.linalg.norm(faces, axis=1, keepdims=True)
            file_ids = [row[0] for row in conn.execute("SELECT file_id FROM media_files ORDER BY file_id")]
            conn.executemany("INSERT INTO face_embeddings (file_id, embedding_vector) VALUES (?, ?)",
                             [(file_id, face.tobytes()) for file_id, face in zip(file_ids, faces)])

        window.ref_file_path = str(tmp_path / "reference.jpg")
        window.ref_embedding = np.zeros(128)
        window.trigger_search()
        wait_for(app, lambda: window.gallery_total == count and bool(window.gallery_tiles))
        assert len(window.gallery_tiles) < 60
        assert all(item.get("thumbnail_blob") is None for item in window.gallery_items)

        bar = window.scroll_area.verticalScrollBar()
        position = (210 // window.gallery_columns()) * window.gallery_row_height
        bar.setValue(position)
        wait_for(app, lambda: min(window.gallery_tiles, default=0) > 180)
        assert len(window.gallery_tiles) < 60
        result = window.gallery_rows[210]
        for is_match in (True, False):
            window.on_feedback_received(result["absolute_path"], result["embedding_id"], is_match)
            wait_for(app, lambda: window.gallery_thread is None and min(window.gallery_tiles, default=0) > 180)
            assert bar.value() == position
            assert window.db.get_feedback_for_reference(window.ref_file_path)[result["embedding_id"]] == is_match

        bar.setValue(bar.maximum())
        wait_for(app, lambda: window.gallery_total - 1 in window.gallery_tiles)
        assert len(window.gallery_tiles) < 60
        window.combo_sort.setCurrentIndex(2)
        wait_for(app, lambda: window.gallery_thread is None and bar.value() == 0 and 0 in window.gallery_tiles)
    finally:
        window.close()
        wait_for(app, lambda: not window.isVisible())


def test_disk_viewer_navigates_beyond_the_old_page_end(tmp_path, monkeypatch):
    from PIL import Image
    from limo_project.ui import main_window

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    directory = tmp_path / "photos"
    directory.mkdir()
    sample = tmp_path / "sample.jpg"
    Image.new("RGB", (32, 32), "navy").save(sample)
    data = sample.read_bytes()
    for index in range(130):
        (directory / f"{index:04d}.jpg").write_bytes(data)

    window = MainWindow(tmp_path / "disk.db")
    window.show()
    try:
        window.selected_directory = str(directory)
        window.browse_folder = str(directory)
        window.combo_sort.setCurrentIndex(2)
        window.set_disk_view_mode()
        wait_for(app, lambda: window.gallery_disk_view and bool(window.thumbnail_cache.get(0)))
        assert len(window.gallery_items) == 130
        assert len(window.thumbnail_cache) < 60

        class NavigateToLaterPhoto:
            def __init__(self, parent, paths, selected):
                assert len(paths) == 130
                assert paths[59] == selected
                self.index = 110

            def exec(self):
                return None

        monkeypatch.setattr(main_window, "PhotoViewer", NavigateToLaterPhoto)
        window.open_photo_viewer(str(directory / "0059.jpg"))
        wait_for(app, lambda: 110 in window.gallery_tiles and bool(window.thumbnail_cache.get(110)))
        assert len(window.gallery_tiles) < 60
    finally:
        window.close()
        wait_for(app, lambda: not window.isVisible())


def test_gallery_inspector_and_compare_work_while_browsing_disk(tmp_path, monkeypatch):
    from PIL import Image
    from PyQt6.QtCore import QPointF
    from PyQt6.QtWidgets import QPushButton
    from limo_project.ui.photo_compare import PhotoCompare

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    folder = tmp_path / "photos"
    folder.mkdir()
    left, right = (str(folder / name) for name in ("left.jpg", "right.jpg"))
    for path in (left, right):
        Image.new("RGB", (128, 96), "navy").save(path)
    window = MainWindow(tmp_path / "library.db")
    window.show()
    try:
        window.selected_directory = window.browse_folder = str(folder)
        window.set_disk_view_mode()
        wait_for(app, lambda: window.gallery_thread is None and window.gallery_total == 2)
        window.findChild(QPushButton, "GalleryInfoButton").click()
        window.on_tile_selection_changed(left, True)
        wait_for(app, lambda: window.gallery_inspector.fields.rowCount() >= 2)
        assert window.gallery_inspector.path == left
        window.on_tile_selection_changed(right, True)
        assert window.compare_button.isEnabled()
        assert window.gallery_inspector.path == right
        window.thumbnail_size.setValue(2)
        wait_for(app, lambda: bool(window.gallery_tiles) and window.gallery_tiles[0].width() == 208)

        compare = PhotoCompare(window, (left, right))
        compare.show()
        app.processEvents()
        first, second = compare.panes
        first.view_changed.emit(2., QPointF(.6, .6))
        assert second.zoom == 2.
        compare.sync.setChecked(False)
        first.view_changed.emit(3., QPointF(.6, .6))
        assert second.zoom == 2.
        compare.close()
    finally:
        window.close()
        wait_for(app, lambda: not window.isVisible())


def test_bottom_status_controls_and_window_layout_are_persistent(tmp_path, monkeypatch):
    from PyQt6.QtCore import QPoint

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    database = tmp_path / "layout.db"
    window = MainWindow(database)
    window.show()
    try:
        wait_for(app, lambda: window.gallery_thread is None)
        assert window.isMaximized()
        assert window.face_panel_button.isChecked()
        assert not window.btn_pause_sync.isVisible()
        window.showNormal()
        window.resize(900, 600)

        class Scan:
            paused = False

            def set_paused(self, paused):
                self.paused = paused

        window.index_thread = Scan()
        window.set_scan_controls_visible(True)
        window.on_index_step(3210, 3000, 200, 10, 0, 0, 7000, 7000)
        assert window.progress_bar.value() == 45
        assert window.scan_counts_label.text() == "3,000 indexed  /  200 unchanged  /  10 failed"
        active_position = window.btn_pause_sync.mapTo(window, QPoint()).y()
        assert active_position > window.height() * 0.8
        window.toggle_pause_sync()
        window.on_index_step(3500, 3290, 200, 10, 0, 0, 7000, 7000)
        assert window.progress_bar.value() == 45
        assert window.btn_pause_sync.text() == "Resume"
        window.toggle_pause_sync()
        assert window.progress_bar.value() == 50
        window.index_thread = None

        window.face_panel_button.setChecked(False)
        assert window.face_panel.isHidden()
    finally:
        window.index_thread = None
        window.close()
        wait_for(app, lambda: not window.isVisible())

    reopened = MainWindow(database)
    reopened.show()
    try:
        wait_for(app, lambda: reopened.gallery_thread is None)
        assert not reopened.isMaximized()
        assert reopened.face_panel.isHidden()
    finally:
        reopened.close()
        wait_for(app, lambda: not reopened.isVisible())


def test_a_background_reload_keeps_unchanged_tiles_and_thumbnails(tmp_path, monkeypatch):
    # while a scan runs the library reloads about once a second; rebuilding every tile made scrolling stutter
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "gallery.db")
    window.show()
    try:
        rows = [{"file_id": n, "absolute_path": str(tmp_path / f"{n}.jpg"), "file_name": f"{n}.jpg",
                 "category_label": "Portrait", "thumbnail_blob": None} for n in range(30)]
        window.set_gallery_rows([dict(row) for row in rows])
        window.update_gallery_height()
        window.scroll_area.show()
        window.schedule_viewport_update()
        wait_for(app, lambda: bool(window.gallery_tiles))
        tiles = dict(window.gallery_tiles)
        window.thumbnail_cache[0] = b"zero"
        window.thumbnail_cache[1] = b"one"

        reloaded = [dict(row) for row in rows]
        reloaded[1]["category_label"] = "Group"  # this photo changed
        reloaded.insert(0, {"file_id": 99, "absolute_path": str(tmp_path / "new.jpg"), "file_name": "new.jpg",
                            "category_label": "Portrait", "thumbnail_blob": None})  # a new photo moves the rest
        window.set_gallery_rows(reloaded, keep=True)
        assert window.gallery_tiles[1] is tiles[0]  # same photo, one place later
        assert 2 not in window.gallery_tiles  # the changed photo gets a new tile
        assert window.thumbnail_cache.get(1) == b"zero" and 2 not in window.thumbnail_cache

        window.set_gallery_rows([dict(row) for row in reloaded])  # a new search starts fresh
        assert not window.gallery_tiles and not window.thumbnail_cache
    finally:
        window.close()
        wait_for(app, lambda: not window.isVisible())
