"""Ask the user about the face matches LIMO is least sure of, one at a time."""

from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageDraw
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication, QKeySequence, QPixmap
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from limo_project.engine.vision_core import extract_faces_and_embeddings, load_and_downscale_image, stored_face_location
from limo_project.ui.people import face_previews

FACE_SIZE = 200
PHOTO_SIZE = (320, FACE_SIZE)
BOX_COLOR = (162, 155, 254)  # LIMO's accent, visible on light and dark photos


@dataclass
class MatchPreview:
    face: bytes | None  # a close crop of the face
    photo: bytes | None  # the whole photo with the face boxed, so a false detection is easy to spot


def locate_face_preview(path, embedding):
    """Show the unmarked photo without a crop if the indexed face is missing."""
    image, _, _ = load_and_downscale_image(path, max_edge=1024)
    if image is None:
        return MatchPreview(None, None)
    locations, encodings = extract_faces_and_embeddings(image)
    location = stored_face_location(locations, encodings, embedding)
    crop = face_previews(image, [location])[0] if location is not None else None
    return MatchPreview(crop, photo_with_box(image, location))


def photo_with_box(image_bgr, location):
    photo = Image.fromarray(image_bgr[:, :, ::-1])
    if location is not None:
        top, right, bottom, left = location
        width = max(4, max(photo.size) // 130)
        pad = width * 2
        ImageDraw.Draw(photo).rectangle((left - pad, top - pad, right + pad, bottom + pad),
                                        outline=BOX_COLOR, width=width)
    photo.thumbnail((PHOTO_SIZE[0] * 2, PHOTO_SIZE[1] * 2))
    with BytesIO() as buffer:
        photo.save(buffer, "JPEG", quality=88)
        return buffer.getvalue()


def face_label(preview, size=(FACE_SIZE, FACE_SIZE)):
    label = QLabel()
    label.setFixedSize(*size)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setStyleSheet("background: #1e1e1e; border-radius: 6px; color: #aaa;")
    show_face(label, preview)
    return label


def show_face(label, preview, missing="Face not found\nin this photo"):
    pixmap = QPixmap()
    if preview and pixmap.loadFromData(preview):
        label.setPixmap(pixmap.scaled(label.width(), label.height(), Qt.AspectRatioMode.KeepAspectRatio,
                                      Qt.TransformationMode.SmoothTransformation))
    else:
        label.setPixmap(QPixmap())
        label.setText(missing)


class FaceReviewDialog(QDialog):
    """on_answer(embedding_id, is_match) records an answer.

    on_undo(embedding_id, previous) takes one back: previous is the earlier answer to restore
    (for candidates with "earlier", which re-ask about past answers), or None to remove it.
    """

    def __init__(self, reference_preview, candidates, on_answer, on_undo, parent=None,
                 locate=locate_face_preview):
        super().__init__(parent)
        self.setWindowTitle("Review matches")
        self.candidates = candidates
        self.on_answer = on_answer
        self.on_undo = on_undo
        self.locate = locate
        self.index = 0
        self.history = []  # (index, embedding_id or None when skipped)

        layout = QVBoxLayout(self)
        self.question = QLabel("Is this the same person?")
        self.question.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(self.question)
        faces = QHBoxLayout()
        self.candidate = face_label(None)
        self.photo = face_label(None, PHOTO_SIZE)
        for caption, widget in (("Person", face_label(reference_preview)), ("Possible match", self.candidate),
                                ("In the photo", self.photo)):
            column = QVBoxLayout()
            column.addWidget(QLabel(caption))
            column.addWidget(widget)
            faces.addLayout(column)
        layout.addLayout(faces)
        self.details = QLabel()
        self.details.setWordWrap(True)
        layout.addWidget(self.details)

        buttons = QHBoxLayout()
        self.yes = self.button("Same person", "Y", lambda: self.answer(1))
        self.no = self.button("Not them", "N", lambda: self.answer(0))
        self.skip = self.button("Skip", "S", lambda: self.answer(None))
        self.undo = self.button("Undo", "Ctrl+Z", self.take_back)
        self.done = self.button("Done", "Esc", self.accept)
        for widget in (self.yes, self.no, self.skip):
            buttons.addWidget(widget)
        buttons.addStretch()
        buttons.addWidget(self.undo)
        buttons.addWidget(self.done)
        layout.addLayout(buttons)
        self.show_current()

    def button(self, text, shortcut, action):
        widget = QPushButton(f"{text} ({shortcut})", self)
        widget.setShortcut(QKeySequence(shortcut))
        widget.clicked.connect(action)
        return widget

    @property
    def answered(self):
        return sum(1 for _, embedding_id, _ in self.history if embedding_id is not None)

    def show_current(self):
        self.undo.setEnabled(bool(self.history))
        finished = self.index >= len(self.candidates)
        self.can_answer = False
        self.yes.setEnabled(False)
        self.no.setEnabled(False)
        self.skip.setEnabled(not finished)
        if finished:
            self.question.setText("That's all for now.")
            show_face(self.candidate, None)
            self.candidate.setText("No more\nuncertain matches")
            show_face(self.photo, None, "")
            self.details.setText(f"You answered {self.answered}. LIMO has updated this search with your answers.")
            return
        item = self.candidates[self.index]
        earlier = item.get("earlier")
        if earlier == 1:
            self.question.setText("Earlier you said this is the same person. Is that right?")
        elif earlier == 0:
            self.question.setText("Earlier you said this is not them. Is that right?")
        else:
            self.question.setText("Is this the same person?")
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            preview = self.locate(item["absolute_path"], item["embedding"])
            show_face(self.candidate, preview.face)
            show_face(self.photo, preview.photo, "This photo could not be read")
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.can_answer = not self.candidate.pixmap().isNull()
        self.yes.setEnabled(self.can_answer)
        self.no.setEnabled(self.can_answer)
        if not self.can_answer:
            self.question.setText("The indexed face could not be found. Skip this photo and scan the folder again.")
        self.details.setText(f"{self.index + 1} of {len(self.candidates)} · {item['file_name']}")
        self.details.setToolTip(item["absolute_path"])

    def answer(self, is_match):
        if self.index >= len(self.candidates) or (is_match is not None and not self.can_answer):
            return
        embedding_id = None
        item = self.candidates[self.index]
        if is_match is not None:
            embedding_id = item["embedding_id"]
            self.on_answer(embedding_id, is_match)
        self.history.append((self.index, embedding_id, item.get("earlier")))
        self.index += 1
        self.show_current()

    def take_back(self):
        if not self.history:
            return
        self.index, embedding_id, previous = self.history.pop()
        if embedding_id is not None:
            self.on_undo(embedding_id, previous)
        self.show_current()


NOT_IN_PHOTO = "not in photo"


def pick_right_face(parent, previews, marked):
    """Ask which face in a photo is the person.

    previews: a JPEG crop of each face found in the photo; marked: the index LIMO matched, or None.
    Returns the chosen index, NOT_IN_PHOTO, or None if the user cancels.
    """
    from PyQt6.QtCore import QSize
    from PyQt6.QtGui import QIcon
    from PyQt6.QtWidgets import QDialogButtonBox, QListWidget, QListWidgetItem

    dialog = QDialog(parent)
    dialog.setWindowTitle("Which face is the person?")
    dialog.resize(340, 440)
    layout = QVBoxLayout(dialog)
    intro = QLabel("These are the faces LIMO found in this photo. Choose the person, "
                   "or say they are not in it.")
    intro.setWordWrap(True)
    layout.addWidget(intro)
    faces = QListWidget()
    faces.setAccessibleName("Faces in this photo")
    faces.setIconSize(QSize(76, 76))
    for index, preview in enumerate(previews):
        pixmap = QPixmap()
        pixmap.loadFromData(preview)
        label = f"Face {index + 1}" + (" (marked now)" if index == marked else "")
        faces.addItem(QListWidgetItem(QIcon(pixmap), label))
    faces.setCurrentRow(next((index for index in range(len(previews)) if index != marked), 0))
    layout.addWidget(faces)
    choice = {}
    buttons = QDialogButtonBox()
    this_one = buttons.addButton("This is them", QDialogButtonBox.ButtonRole.AcceptRole)
    absent = buttons.addButton("They're not in this photo", QDialogButtonBox.ButtonRole.ActionRole)
    buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
    this_one.clicked.connect(lambda: (choice.update(result=faces.currentRow()), dialog.accept()))
    absent.clicked.connect(lambda: (choice.update(result=NOT_IN_PHOTO), dialog.accept()))
    faces.itemActivated.connect(lambda _: this_one.click())
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.exec()
    return choice.get("result")
