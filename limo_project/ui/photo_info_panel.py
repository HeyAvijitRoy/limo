"""On-demand, read-only photo details for the viewer and gallery."""

import logging

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QFormLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from limo_project.engine.photo_metadata import PhotoInfo, read_photo_info, read_photo_location

logger = logging.getLogger(__name__)


class MetadataSignals(QObject):
    result = pyqtSignal(int, bool, object)


class MetadataRead(QRunnable):
    def __init__(self, request, path, location):
        super().__init__()
        self.request = request
        self.path = path
        self.location = location
        self.signals = MetadataSignals()

    def run(self):
        try:
            result = read_photo_location(self.path) if self.location else read_photo_info(self.path)
        except Exception:
            logger.warning("Could not read photo metadata")
            result = None if self.location else PhotoInfo(note="Photo information could not be read.")
        self.signals.result.emit(self.request, self.location, result)


class PhotoInfoPanel(QScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAccessibleName("Photo information")
        self.setWidgetResizable(True)
        self.setFixedWidth(270)
        self.setObjectName("PhotoInfoPanel")
        self.setStyleSheet("""
            QScrollArea#PhotoInfoPanel {
                background-color: #1a1a20;
                border: 1px solid #343444;
                border-radius: 5px;
            }
            QWidget#PhotoInfoContents { background-color: #1a1a20; }
            QLabel { color: #e5e3ee; }
            QLabel#PhotoInfoHeading { font-weight: bold; font-size: 15px; }
            QLabel#PhotoInfoNote { color: #b9b8ca; }
        """)
        self.path = None
        self.active = False
        self.location_open = False
        self.request = 0
        self.worker = None
        self.pending = None

        content = QWidget()
        content.setObjectName("PhotoInfoContents")
        content.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(13, 12, 13, 12)
        layout.setSpacing(10)
        heading = QLabel("Photo Info")
        heading.setObjectName("PhotoInfoHeading")
        layout.addWidget(heading)
        self.fields = QFormLayout()
        self.fields.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.fields.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.fields.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        self.fields.setHorizontalSpacing(10)
        self.fields.setVerticalSpacing(8)
        layout.addLayout(self.fields)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setObjectName("PhotoInfoNote")
        layout.addWidget(self.note)

        self.location_button = QPushButton("Show location")
        self.location_button.clicked.connect(self.toggle_location)
        self.location_button.hide()
        layout.addWidget(self.location_button)
        self.coordinates = self.value_label("")
        self.coordinates.setAccessibleName("GPS coordinates")
        self.coordinates.hide()
        layout.addWidget(self.coordinates)
        layout.addStretch()
        self.setWidget(content)
        self.hide()

    @staticmethod
    def value_label(text):
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        return label

    def set_active(self, active):
        self.active = active
        self.setVisible(active)
        self.set_photo(self.path)

    def set_photo(self, path):
        self.path = path
        self.request += 1
        self.pending = None
        self.hide_location()
        self.location_button.hide()
        while self.fields.rowCount():
            self.fields.removeRow(0)
        self.note.setText(("Reading photo info…" if path else "Select a photo to see its details.") if self.active else "")
        self.note.setVisible(bool(self.note.text()))
        if self.active and path:
            self.read()

    def hide_location(self):
        self.location_open = False
        self.location_button.setText("Show location")
        self.coordinates.clear()
        self.coordinates.hide()

    def toggle_location(self):
        if self.location_open:
            self.request += 1
            self.pending = None
            self.hide_location()
            return
        self.location_open = True
        self.location_button.setText("Hide location")
        self.coordinates.setText("Reading location...")
        self.coordinates.show()
        self.read(location=True)

    def read(self, *, location=False):
        self.request += 1
        self.pending = (self.request, self.path, location)
        self.start_read()

    def start_read(self):
        if self.worker is not None or self.pending is None:
            return
        worker = MetadataRead(*self.pending)
        self.pending = None
        self.worker = worker
        worker.signals.result.connect(self.on_result)
        QThreadPool.globalInstance().start(worker)

    @pyqtSlot(int, bool, object)
    def on_result(self, request, location, result):
        self.worker = None
        if request == self.request and self.active:
            if location:
                self.coordinates.setText(result or "GPS coordinates could not be read.")
            else:
                for name, value in result.fields:
                    self.fields.addRow(name, self.value_label(value))
                self.note.setText(result.note)
                self.note.setVisible(bool(result.note))
                self.location_button.setVisible(result.has_location)
        self.start_read()
