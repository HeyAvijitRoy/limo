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
