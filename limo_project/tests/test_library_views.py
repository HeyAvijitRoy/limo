from PIL import Image
from PIL.ExifTags import Base
from PyQt6.QtWidgets import QApplication, QInputDialog

from limo_project.tests.test_gallery_scroll import wait_for
from limo_project.ui.main_window import MainWindow


def test_capture_month_favorites_and_saved_view(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    database = tmp_path / "library.db"
    window = MainWindow(database)
    window.show()
    try:
        entries = (("jan.jpg", "2024:01:15 10:00:00"), ("feb.jpg", "2024:02:02 10:00:00"), ("unknown.jpg", ""))
        for name, captured in entries:
            photo = tmp_path / name
            exif = Image.Exif()
            if captured:
                exif[Base.DateTimeOriginal] = captured
            Image.new("RGB", (16, 16)).save(photo, exif=exif)
            window.db.add_media_file(str(photo), name, photo.stat().st_mtime, "Portrait", None)
        window.change_library_filter("by_month", True)
        wait_for(app, lambda: window.gallery_thread is None and window.gallery_month_view)
        assert window.gallery_items == [("2024-02", 1), ("2024-01", 1), ("", 1)]

        window.open_capture_month("2024-01")
        wait_for(app, lambda: window.gallery_thread is None)
        assert [item["file_name"] for item in window.gallery_items] == ["jan.jpg"]
        window.change_favorite(str(tmp_path / "jan.jpg"), True)
        window.change_library_filter("favorites", True)
        monkeypatch.setattr(QInputDialog, "getText", lambda *_: ("January picks", True))
        window.save_library_view()
    finally:
        window.close()
        wait_for(app, lambda: not window.isVisible())

    reopened = MainWindow(database)
    reopened.show()
    try:
        reopened.open_library_view(reopened.db.list_saved_views()["January picks"])
        wait_for(app, lambda: reopened.gallery_thread is None)
        assert reopened.library_filters.favorites
        assert reopened.library_filters.month == "2024-01"
        assert [item["file_name"] for item in reopened.gallery_items] == ["jan.jpg"]
        reopened.change_favorite(str(tmp_path / "jan.jpg"), False)
        wait_for(app, lambda: reopened.gallery_thread is None)
        assert reopened.gallery_total == 0
    finally:
        reopened.close()
        wait_for(app, lambda: not reopened.isVisible())
