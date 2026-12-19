"""Ask the user about the face matches LIMO is least sure of, one at a time."""

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication, QKeySequence, QPixmap
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from limo_project.engine.vision_core import extract_faces_and_embeddings, load_and_downscale_image
from limo_project.ui.people import face_previews

FACE_SIZE = 200


def locate_face_preview(path, embedding):
    """A close crop of the face in the photo whose encoding is nearest the stored one.

    Indexing analyses the same downscaled image, so the nearest face is the one that was stored.
    Returns JPEG bytes, or None if the photo can't be read or has no faces now.
    """
    image, _, _ = load_and_downscale_image(path, max_edge=1024)
    if image is None:
        return None
    locations, encodings = extract_faces_and_embeddings(image)
    if not encodings:
        return None
    nearest = int(np.argmin([np.linalg.norm(np.asarray(found) - embedding) for found in encodings]))
    return face_previews(image, [locations[nearest]])[0]


def face_label(preview):
    label = QLabel()
    label.setFixedSize(FACE_SIZE, FACE_SIZE)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setStyleSheet("background: #1e1e1e; border-radius: 6px; color: #aaa;")
    show_face(label, preview)
    return label


def show_face(label, preview):
    pixmap = QPixmap()
    if preview and pixmap.loadFromData(preview):
        label.setPixmap(pixmap.scaled(FACE_SIZE, FACE_SIZE, Qt.AspectRatioMode.KeepAspectRatio,
                                      Qt.TransformationMode.SmoothTransformation))
    else:
        label.setPixmap(QPixmap())
        label.setText("Face not found\nin this photo")


class FaceReviewDialog(QDialog):
    """on_answer(embedding_id, is_match) records an answer; on_undo(embedding_id) takes one back."""

    def __init__(self, reference_preview, candidates, on_answer, on_undo, parent=None,
                 locate=locate_face_preview):
        super().__init__(parent)
        self.setWindowTitle("Review uncertain matches")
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
        for caption, widget in (("Person", face_label(reference_preview)), ("Possible match", None)):
            column = QVBoxLayout()
            column.addWidget(QLabel(caption))
            if widget is None:
                widget = self.candidate = face_label(None)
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
        return sum(1 for _, embedding_id in self.history if embedding_id is not None)

    def show_current(self):
        self.undo.setEnabled(bool(self.history))
        finished = self.index >= len(self.candidates)
        for widget in (self.yes, self.no, self.skip):
            widget.setEnabled(not finished)
        if finished:
            self.question.setText("That's all for now.")
            show_face(self.candidate, None)
            self.candidate.setText("No more\nuncertain matches")
            self.details.setText(f"You answered {self.answered}. LIMO has updated this search with your answers.")
            return
        item = self.candidates[self.index]
        self.question.setText("Is this the same person?")
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            show_face(self.candidate, self.locate(item["absolute_path"], item["embedding"]))
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.details.setText(f"{self.index + 1} of {len(self.candidates)} · {item['file_name']}")
        self.details.setToolTip(item["absolute_path"])

    def answer(self, is_match):
        if self.index >= len(self.candidates):
            return
        embedding_id = None
        if is_match is not None:
            embedding_id = self.candidates[self.index]["embedding_id"]
            self.on_answer(embedding_id, is_match)
        self.history.append((self.index, embedding_id))
        self.index += 1
        self.show_current()

    def take_back(self):
        if not self.history:
            return
        self.index, embedding_id = self.history.pop()
        if embedding_id is not None:
            self.on_undo(embedding_id)
        self.show_current()
