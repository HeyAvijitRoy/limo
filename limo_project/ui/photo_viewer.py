"""Single-photo viewing independent of the face index."""

from pathlib import Path

from PyQt6.QtCore import QEvent, QSize, Qt, QUrl
from PyQt6.QtGui import QDesktopServices, QImage, QImageReader, QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout

from PIL import Image

from limo_project.engine.image_io import is_raw_name, read_rgb_preview
from limo_project.ui.photo_info_panel import PhotoInfoPanel


def read_photo_preview(path, max_edge=2400):
    """Read a photo for display: through Qt when it can, otherwise through image_io.

    Qt has no decoder for formats such as HEIC, so those fall back to Pillow. RAW files skip
    Qt: its TIFF reader opens some of them (NEF, CR2, DNG) as their tiny first thumbnail.
    """
    if is_raw_name(path):
        return _read_with_image_io(path, max_edge, "")
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid() and max(size.width(), size.height()) > max_edge:
        reader.setScaledSize(size.scaled(QSize(max_edge, max_edge), Qt.AspectRatioMode.KeepAspectRatio))
    image = reader.read()
    if not image.isNull():
        return image, reader.errorString()
    return _read_with_image_io(path, max_edge, reader.errorString())


def _read_with_image_io(path, max_edge, error):
    try:
        rgb = read_rgb_preview(path, max_edge)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        return QImage(), error or str(exc)
    data = rgb.tobytes()
    # copy() so the QImage owns its pixels after `data` goes away
    return QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888).copy(), ""


class PhotoViewer(QDialog):
    def __init__(self, parent, paths, selected):
        super().__init__(parent)
        self.paths = paths
        self.index = paths.index(selected)
        self.pixmap = QPixmap()
        self.resize(960, 700)
        self.setMinimumSize(520, 390)
        layout = QVBoxLayout(self)

        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setStyleSheet("background: #101015; border-radius: 5px;")
        self.image.setMinimumSize(1, 1)
        self.image.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.image.installEventFilter(self)
        content = QHBoxLayout()
        content.addWidget(self.image, 1)
        self.photo_info = PhotoInfoPanel(self)
        content.addWidget(self.photo_info)
        layout.addLayout(content, 1)

        controls = QHBoxLayout()
        self.previous = QPushButton("Previous")
        self.previous.clicked.connect(lambda: self.move(-1))
        controls.addWidget(self.previous)
        self.next = QPushButton("Next")
        self.next.clicked.connect(lambda: self.move(1))
        controls.addWidget(self.next)
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        controls.addWidget(self.detail, 1)
        self.info_button = QPushButton("Info")
        self.info_button.setCheckable(True)
        self.info_button.setStyleSheet("QPushButton:checked { background-color: #5143a2; }")
        self.info_button.setToolTip("Show photo information (I)")
        self.info_button.toggled.connect(self.photo_info.set_active)
        controls.addWidget(self.info_button)
        original = QPushButton("Open Original")
        original.clicked.connect(self.open_original)
        controls.addWidget(original)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        controls.addWidget(close)
        layout.addLayout(controls)

        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self.move(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self.move(1))
        QShortcut(QKeySequence("I"), self, activated=self.info_button.click)
        self.finished.connect(self.deleteLater)
        self.load_photo()

    def move(self, delta):
        next_index = self.index + delta
        if 0 <= next_index < len(self.paths):
            self.index = next_index
            self.load_photo()

    def load_photo(self):
        path = self.paths[self.index]
        self.photo_info.set_photo(path)
        picture, error = read_photo_preview(path)
        self.pixmap = QPixmap.fromImage(picture)
        name = Path(path).name
        self.setWindowTitle(name)
        note = "  |  RAW, shown as a preview" if is_raw_name(path) else ""
        self.detail.setText(f"{self.index + 1} of {len(self.paths)}  |  {name}{note}")
        self.detail.setToolTip(path)
        self.previous.setEnabled(self.index > 0)
        self.next.setEnabled(self.index + 1 < len(self.paths))
        if self.pixmap.isNull():
            self.image.clear()
            self.image.setText("Could not display this photo. " + error)
        else:
            self.fit_photo()

    def fit_photo(self):
        if not self.pixmap.isNull():
            self.image.setPixmap(self.pixmap.scaled(
                self.image.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            ))

    def eventFilter(self, watched, event):
        if watched is self.image and event.type() == QEvent.Type.Resize:
            self.fit_photo()
        return super().eventFilter(watched, event)

    def open_original(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.paths[self.index]))
