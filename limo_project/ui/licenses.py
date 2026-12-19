"""Third-party license notices, opened from Help > About."""

from pathlib import Path

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QTextBrowser, QVBoxLayout

from limo_project.resources import get_resource_path

NOTICES_ONLINE = "https://github.com/HeyAvijitRoy/limo/blob/main/THIRD-PARTY-NOTICES.md"


class LicensesDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Third-party licenses")
        self.resize(680, 560)
        layout = QVBoxLayout(self)

        self.view = QTextBrowser(self)
        self.view.setOpenLinks(False)
        self.view.anchorClicked.connect(self.open_link)
        try:
            self.view.setMarkdown(Path(get_resource_path("THIRD-PARTY-NOTICES.md")).read_text(encoding="utf-8"))
        except OSError:
            self.view.setPlainText(f"The license notices could not be found in this copy of LIMO.\n\n"
                                   f"They are available at {NOTICES_ONLINE}")
        layout.addWidget(self.view, 1)

        buttons = QHBoxLayout()
        self.open_folder = QPushButton("Open license texts", self)
        self.open_folder.setEnabled(Path(get_resource_path("licenses")).is_dir())
        self.open_folder.clicked.connect(lambda: self.open_local("licenses"))
        close = QPushButton("Close", self)
        close.clicked.connect(self.accept)
        buttons.addWidget(self.open_folder)
        buttons.addStretch()
        buttons.addWidget(close)
        layout.addLayout(buttons)

    def open_link(self, url):
        if url.scheme() in ("http", "https"):
            QDesktopServices.openUrl(url)
        else:
            # links inside the notices, such as licenses/ and LICENSE, point at bundled files
            self.open_local(url.toString().rstrip("/"))

    def open_local(self, relative):
        QDesktopServices.openUrl(QUrl.fromLocalFile(get_resource_path(*relative.split("/"))))
