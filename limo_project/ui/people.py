"""Select a reference face when a photo contains several people."""

from io import BytesIO

from PIL import Image
from PyQt6.QtCore import QSize
from PyQt6.QtGui import QIcon, QPixmap
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QListWidget, QListWidgetItem, QVBoxLayout


def face_previews(image_bgr, locations):
    image = Image.fromarray(image_bgr[:, :, ::-1])
    previews = []
    for top, right, bottom, left in locations:
        padding = max(4, (right - left) // 6)
        crop = image.crop((max(0, left - padding), max(0, top - padding),
                           min(image.width, right + padding), min(image.height, bottom + padding)))
        crop.thumbnail((260, 260))
        with BytesIO() as buffer:
            crop.save(buffer, "JPEG", quality=88)
            previews.append(buffer.getvalue())
    return previews


def choose_face(parent, previews):
    if len(previews) == 1:
        return 0

    dialog = QDialog(parent)
    dialog.setWindowTitle("Choose a face")
    dialog.resize(310, 400)
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel("Select the person you want to find."))
    faces = QListWidget()
    faces.setAccessibleName("Detected faces")
    faces.setIconSize(QSize(76, 76))
    for index, preview in enumerate(previews, 1):
        pixmap = QPixmap()
        pixmap.loadFromData(preview)
        faces.addItem(QListWidgetItem(QIcon(pixmap), f"Face {index}"))
    faces.setCurrentRow(0)
    faces.itemActivated.connect(dialog.accept)
    layout.addWidget(faces)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    return faces.currentRow() if dialog.exec() == QDialog.DialogCode.Accepted else None
