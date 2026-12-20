import time

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])  # keep a reference or Qt tears it down


def settle(app, window):
    """Let the window's startup work finish: destroying it with a thread running ends the test process."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and (window.gallery_thread is not None or window.thumbnail_thread is not None):
        app.processEvents()
        time.sleep(0.01)


def close(app, window):
    settle(app, window)
    window.close()
    app.processEvents()

def test_support_sits_in_the_menu_bar_outside_help(app, tmp_path, monkeypatch):
    from limo_project.ui import main_window

    opened = []
    monkeypatch.setattr(main_window.QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    window = main_window.MainWindow(tmp_path / "library.db")
    try:
        assert window.menuBar().cornerWidget(Qt.Corner.TopRightCorner) is window.support_button
        help_menu = next(action.menu() for action in window.menuBar().actions() if action.text() == "Help")
        assert all("Support" not in action.text() for action in help_menu.actions())
        window.support_button.click()
        assert opened == [main_window.SUPPORT_URL]
    finally:
        close(app, window)


def test_find_duplicates_is_a_button_and_a_menu_item(app, tmp_path, monkeypatch):
    from limo_project.ui import main_window

    opened = []

    class Review:
        def __init__(self, parent, folder):
            opened.append(folder)

        def exec(self):
            return 0

    monkeypatch.setattr(main_window, "DuplicateReview", Review)
    window = main_window.MainWindow(tmp_path / "library.db")
    try:
        window.selected_directory = str(tmp_path)
        window.current_folder = None
        window.find_duplicates_button.click()
        assert opened == [str(tmp_path)]
        library_menu = next(action.menu() for action in window.menuBar().actions() if action.text() == "&Library")
        assert "Find Duplicates…" in [action.text() for action in library_menu.actions()]
    finally:
        close(app, window)


def test_the_file_type_dropdown_filters_and_is_saved_with_a_view(app, tmp_path, monkeypatch):
    from limo_project.ui import main_window

    window = main_window.MainWindow(tmp_path / "library.db")
    try:
        settle(app, window)
        assert window.combo_file_type.itemText(0) == "All file types"
        asked = []
        real = main_window.get_gallery_page
        monkeypatch.setattr(main_window, "get_gallery_page", lambda db, *args, **kwargs: asked.append(args) or real(db, *args, **kwargs))
        window.combo_file_type.setCurrentText("RAW")
        app.processEvents()
        settle(app, window)
        assert asked and ".cr3" in asked[-1][11]  # the gallery query carries the RAW extensions

        monkeypatch.setattr(main_window.QInputDialog, "getText", lambda *args, **kwargs: ("RAW shoots", True))
        window.save_library_view()
        options = window.db.list_saved_views()["RAW shoots"]
        assert options["file_type"] == "RAW"
        window.combo_file_type.setCurrentIndex(0)
        window.open_library_view(options)
        assert window.combo_file_type.currentText() == "RAW"
        window.open_library_view({key: value for key, value in options.items() if key != "file_type"})
        assert window.combo_file_type.currentText() == "All file types"  # views saved before 1.7
    finally:
        close(app, window)
