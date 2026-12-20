import os
import sys
import logging
import multiprocessing as mp
import sqlite3
from concurrent.futures import ProcessPoolExecutor, wait as wait_futures
from collections import OrderedDict
from datetime import datetime
from threading import Condition
from pathlib import Path
import numpy as np
from PIL import Image
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QFileDialog, QProgressBar, QSlider, QComboBox, QScrollArea,
    QFrame, QSplitter, QMessageBox, QMenu, QSystemTrayIcon, QButtonGroup,
    QApplication, QDialog, QInputDialog, QSizePolicy, QStackedWidget
)
from PyQt6.QtCore import QByteArray, Qt, pyqtSignal, QThread, QSize, QTimer, QEvent, QPoint, QUrl, QSignalBlocker, QRectF
from PyQt6.QtGui import QPixmap, QIcon, QAction, QPainter, QColor, QBrush, QPen, QPolygon, QDesktopServices, QGuiApplication
from limo_project import __version__
from limo_project.resources import get_resource_path
from limo_project.ui.licenses import LicensesDialog
from limo_project.engine.database import DatabaseManager
from limo_project.engine.gallery import LibraryFilters, disk_thumbnail, get_gallery_page
from limo_project.engine.image_io import FILE_TYPES, file_dialog_filter
from limo_project.engine.indexing import path_key, scan_library
from limo_project.engine.updates import launch_installer
from limo_project.engine.windows_startup import WindowsStartup
from limo_project.ui.library_dialogs import ScanReportDialog, SettingsDialog, report_summary
from limo_project.ui.duplicate_review import DuplicateReview
from limo_project.ui.photo_viewer import PhotoViewer
from limo_project.ui.people import choose_face, face_previews
from limo_project.ui.face_review import NOT_IN_PHOTO, FaceReviewDialog, pick_right_face
from limo_project.engine.face_learning import DEFAULT_TOLERANCE, doubtful_answers, learned_tolerance, review_candidates
from limo_project.ui.photo_compare import PhotoCompare
from limo_project.ui.photo_info_panel import PhotoInfoPanel
from limo_project.ui.updates import UpdateController
from limo_project.engine.vision_core import (
    load_and_downscale_image,
    extract_faces_and_embeddings,
    find_face_box,
    SAME_FACE_DISTANCE,
    CategoryClassifier
)


def get_logo_path():
    return get_resource_path("installer", "logo.png")


def get_icon_path():
    icon_path = get_resource_path("installer", "logo.ico")
    if os.path.exists(icon_path):
        return icon_path
    return get_logo_path()




logger = logging.getLogger(__name__)


def gallery_row_key(item):
    """What a gallery row shows, so a reload can keep the tiles and thumbnails of unchanged rows."""
    if item is None:
        return ("up",)
    if isinstance(item, dict):
        return ("photo", item.get("file_id") or item.get("absolute_path"), item.get("embedding_id"))
    return ("group", item)  # a folder or month and its count


def same_gallery_row(old, new):
    if isinstance(old, dict) and isinstance(new, dict):
        return ({key: value for key, value in old.items() if key != "thumbnail_blob"}
                == {key: value for key, value in new.items() if key != "thumbnail_blob"})
    return old == new


SUPPORT_URL = "https://avijitroy.com/limo/#support"


def plural(count, word):
    return f"{count} {word}{'' if count == 1 else 's'}"


# The face-match cut-off in words, for people who don't think in distances
MATCHING_WORDS = ((0.45, "Very strict"), (0.51, "Strict"), (0.60, "Balanced"), (0.68, "Relaxed"))


def matching_word(tolerance):
    return next((word for limit, word in MATCHING_WORDS if tolerance < limit), "Very relaxed")


class IndexThread(QThread):
    progress = pyqtSignal(int, int, int, int, int, int, int, int)

    def __init__(self, directory, db_manager, parent=None, *, retry_issues=False):
        super().__init__(parent)
        self.directory = directory
        self.db = db_manager
        self.retry_issues = retry_issues
        self.summary = None
        self.error = None
        self._state = Condition()
        self._paused = False

    @property
    def paused(self):
        with self._state:
            return self._paused

    def stop(self):
        with self._state:
            self.requestInterruption()
            self._state.notify_all()

    def set_paused(self, paused):
        with self._state:
            self._paused = paused
            self._state.notify_all()

    def checkpoint(self):
        with self._state:
            self._state.wait_for(lambda: not self._paused or self.isInterruptionRequested())
            return not self.isInterruptionRequested()

    def run(self):
        try:
            self.summary = scan_library(
                self.directory, self.db, self.checkpoint, self.progress.emit, retry_issues=self.retry_issues
            )
        except Exception as exc:
            logger.exception("Library scan failed")
            self.error = str(exc)


class GalleryThread(QThread):
    month_progress = pyqtSignal(int, int)

    def __init__(self, db, request, parent):
        super().__init__(parent)
        self.db = db
        self.request = request
        self.page = None

    def run(self):
        try:
            self.page = get_gallery_page(self.db, *self.request, cancelled=self.isInterruptionRequested,
                                         month_progress=self.month_progress.emit)
        except Exception:
            logger.exception("Unable to query gallery results")


class ThumbnailThread(QThread):
    loaded = pyqtSignal(int, int, object)

    def __init__(self, db, generation, requests, disk_view, parent):
        super().__init__(parent)
        self.db = db
        self.generation = generation
        self.requests = requests
        self.disk_view = disk_view

    def run(self):
        try:
            keys = [key for _, key in self.requests]
            if self.disk_view:
                indexed = self.db.get_indexed_thumbnails(keys)
            else:
                blobs = self.db.get_thumbnails(keys)
            for index, key in self.requests:
                if self.isInterruptionRequested():
                    return
                thumbnail = disk_thumbnail(key, indexed) if self.disk_view else blobs.get(key)
                self.loaded.emit(self.generation, index, thumbnail)
        except Exception:
            logger.exception("Unable to load gallery thumbnails")
            for index, _ in self.requests:
                self.loaded.emit(self.generation, index, None)


class FaceBoxThread(QThread):
    """Finds where faces indexed before LIMO 1.7 are in their photos, and saves it.

    The search runs in a helper process: dlib holds Python's global lock while it finds faces,
    so running it in this process would freeze the window for a fraction of a second per face.
    """
    found = pyqtSignal(int, int, object)  # generation, embedding_id, box or None

    def __init__(self, db, generation, requests, helper, parent):
        super().__init__(parent)
        self.db = db
        self.generation = generation
        self.requests = requests  # [(embedding_id, path)]
        self.helper = helper  # a one-worker ProcessPoolExecutor

    def run(self):
        try:
            vectors = self.db.get_face_vectors(embedding_id for embedding_id, _ in self.requests)
            jobs = [(embedding_id, self.helper.submit(find_face_box, path, vectors[embedding_id]))
                    for embedding_id, path in self.requests if embedding_id in vectors]
            for index, (embedding_id, job) in enumerate(jobs):
                while not wait_futures([job], timeout=0.1).done:
                    if self.isInterruptionRequested():
                        for _, pending in jobs[index:]:
                            pending.cancel()
                        return
                try:
                    box = job.result()
                except OSError:  # unreadable for now, such as an unplugged drive: try again another time
                    self.found.emit(self.generation, embedding_id, None)
                    continue
                except (ValueError, Image.DecompressionBombError):
                    box = None
                self.db.set_face_boxes({embedding_id: box})
                self.found.emit(self.generation, embedding_id, box)
        except Exception:
            logger.exception("Unable to find face boxes")


class ImageDropZone(QLabel):
    fileDropped = pyqtSignal(str)
    clicked = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setText("Drag & Drop Reference Face Image Here\nor Click to Browse")
        self.setStyleSheet("""
            QLabel {
                border: 2px dashed #4f4f5e;
                border-radius: 6px;
                background-color: #16161b;
                color: #a0a0b0;
                padding: 10px;
                font-weight: bold;
            }
            QLabel:hover {
                border-color: #6c5ce7;
                color: #ffffff;
            }
        """)
        self.setAcceptDrops(True)
        self.setWordWrap(True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.setStyleSheet("""
                QLabel {
                    border: 2px dashed #6c5ce7;
                    border-radius: 6px;
                    background-color: #242430;
                    color: #ffffff;
                    padding: 10px;
                    font-weight: bold;
                }
            """)

    def dragLeaveEvent(self, event):
        self.reset_style()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            self.fileDropped.emit(file_path)
        self.reset_style()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def reset_style(self):
        self.setStyleSheet("""
            QLabel {
                border: 2px dashed #4f4f5e;
                border-radius: 6px;
                background-color: #16161b;
                color: #a0a0b0;
                padding: 10px;
                font-weight: bold;
            }
        """)


class CategoryPill(QPushButton):
    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self.setCheckable(True)
        self.setStyleSheet("""
            QPushButton {
                background-color: #1a1a22;
                border: 1px solid #3a3a4c;
                border-radius: 14px;
                padding: 6px 14px;
                color: #a0a0b0;
                font-weight: bold;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #242432;
                border-color: #8a7df0;
                color: #ffffff;
            }
            QPushButton:checked {
                background-color: #6c5ce7;
                border-color: #6c5ce7;
                color: #ffffff;
            }
        """)


class ViewModePill(QPushButton):
    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self.setCheckable(True)
        self.setStyleSheet("""
            QPushButton {
                background-color: #1a1a22;
                border: 1px solid #3a3a4c;
                border-radius: 4px;
                padding: 6px 12px;
                color: #a0a0b0;
                font-weight: bold;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #242432;
                border-color: #8a7df0;
                color: #ffffff;
            }
            QPushButton:checked {
                background-color: #6c5ce7;
                border-color: #6c5ce7;
                color: #ffffff;
            }
        """)


class FolderTile(QWidget):
    doubleClicked = pyqtSignal(str)

    def __init__(self, absolute_path, name, file_count, parent=None):
        super().__init__(parent)
        self.absolute_path = absolute_path
        self.setFixedWidth(160)
        self.setFixedHeight(180)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        # Folder Icon Draw
        self.icon_label = QLabel(self)
        self.icon_label.setFixedSize(140, 95)
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        pixmap = QPixmap(90, 70)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#e1b12c"))
        painter.setPen(Qt.PenStyle.NoPen)
        # Folder back tab
        painter.drawRect(5, 5, 30, 12)
        # Folder main body
        painter.drawRect(5, 14, 80, 48)
        painter.end()

        self.icon_label.setPixmap(pixmap)

        self.name_label = QLabel(name, self)
        self.name_label.setTextFormat(Qt.TextFormat.PlainText)
        self.name_label.setStyleSheet("font-weight: bold; color: #ffffff; font-size: 12px;")
        self.name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        metrics = self.name_label.fontMetrics()
        self.name_label.setText(metrics.elidedText(name, Qt.TextElideMode.ElideRight, 140))

        self.count_label = QLabel(f"{file_count:,} photos" if file_count is not None else "Open folder", self)
        self.count_label.setStyleSheet("color: #a0a0b0; font-size: 11px;")
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(self.icon_label)
        layout.addWidget(self.name_label)
        layout.addWidget(self.count_label)

        self.setObjectName("FolderTile")
        self.setStyleSheet("""
            QWidget#FolderTile {
                background-color: #1e1e24;
                border: 1px solid #2d2d38;
                border-radius: 8px;
            }
            QWidget#FolderTile:hover {
                background-color: #262632;
                border: 1px solid #e1b12c;
            }
        """)

    def mouseDoubleClickEvent(self, event):
        self.doubleClicked.emit(self.absolute_path)


class UpFolderTile(QWidget):
    doubleClicked = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(160)
        self.setFixedHeight(180)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        self.icon_label = QLabel(self)
        self.icon_label.setFixedSize(140, 95)
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        pixmap = QPixmap(90, 70)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#7f8c8d"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(5, 5, 30, 12)
        painter.drawRect(5, 14, 80, 48)
        
        # Up Arrow Overlay using native QPoint imports
        painter.setBrush(QColor("#ffffff"))
        points = [
            QPoint(45, 20),
            QPoint(35, 32),
            QPoint(41, 32),
            QPoint(41, 48),
            QPoint(49, 48),
            QPoint(49, 32),
            QPoint(55, 32)
        ]
        painter.drawPolygon(QPolygon(points))
        painter.end()

        self.icon_label.setPixmap(pixmap)

        self.name_label = QLabel(".. (Up One Level)", self)
        self.name_label.setStyleSheet("font-weight: bold; color: #ffffff; font-size: 12px;")
        self.name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(self.icon_label)
        layout.addWidget(self.name_label)
        layout.addStretch()

        self.setObjectName("UpFolderTile")
        self.setStyleSheet("""
            QWidget#UpFolderTile {
                background-color: #1e1e24;
                border: 1px solid #2d2d38;
                border-radius: 8px;
            }
            QWidget#UpFolderTile:hover {
                background-color: #262632;
                border: 1px solid #95a5a6;
            }
        """)

    def mouseDoubleClickEvent(self, event):
        self.doubleClicked.emit()





class UserGuideDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("LIMO User Guide")
        self.setFixedSize(500, 480)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.CustomizeWindowHint | Qt.WindowType.WindowCloseButtonHint)
        
        self.setStyleSheet("""
            QDialog {
                background-color: #121216;
                color: #e0e0e6;
            }
            QLabel {
                color: #e0e0e6;
            }
            QPushButton {
                background-color: #6c5ce7;
                color: #ffffff;
                border: none;
                border-radius: 4px;
                padding: 8px 20px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #5b4cc4;
            }
            QScrollArea {
                border: 1px solid #272733;
                background-color: #1a1a20;
                border-radius: 6px;
            }
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)
        
        # Title
        title_label = QLabel("LIMO User Guide & Instructions", self)
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #ffffff;")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_label)
        
        # Scroll Area for guide content
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        
        content_widget = QWidget(scroll)
        content_widget.setStyleSheet("background-color: transparent;")
        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(15, 15, 15, 15)
        content_layout.setSpacing(12)
        
        guide_text = """
<h3>Open and browse photos</h3>
<p>Choose a folder to see its photos and subfolders in <b>Browse Disk</b> while the index runs.
Double-click a photo to open the viewer. Use the left and right arrow keys to move between photos in the current view.</p>
<p><b>Library</b> shows indexed photos from all folders. <b>Folders</b> groups indexed photos by location.
Use the filename filter and sort control to narrow the view. Scroll to load more thumbnails.</p>
<h3>Scan and review issues</h3>
<p>The bottom status bar shows how many photos have been checked after discovery. Pause holds the bar in place,
and Stop keeps completed work. Open <b>Scan Report</b> to review paths and reasons or retry failed items.</p>
<h3>Search faces and organize photos</h3>
<p>Drop a reference photo into <b>Face search</b> or click the drop zone to choose it. Move <b>Matching</b>
to the right to include more possible matches, or to the left for fewer, closer ones. Use 👍 and 👎 on a result to confirm or reject a match.
A rejected face also hides other photos that look more like it than like the person, and after a few answers, yes and
no, LIMO tunes matching for that person itself. <b>Review matches</b> asks about the faces LIMO
is least sure of, which teaches it the most per answer. If LIMO marked someone else in a photo, choose
<b>Wrong face…</b> and pick the right face. To answer for many photos at once, select them, right-click, and choose
<b>Same person</b> or <b>Not them</b>.</p>
<p>Click indexed photos to select them. Right-click a selected photo to change the category for the selection.
Manual categories also help LIMO classify similar photos. Use the file type list beside the filename filter to
show only JPEG, HEIC, RAW, TIFF or another type.</p>
<h3>Keep LIMO in the tray</h3>
<p>The close button keeps LIMO running in the tray by default. Use <b>Quit LIMO</b> to exit.
Open <b>Settings</b> to change this behavior, choose a scan interval, or enable launch at Windows sign-in.</p>
"""
        
        lbl_content = QLabel(guide_text, self)
        lbl_content.setWordWrap(True)
        lbl_content.setTextFormat(Qt.TextFormat.RichText)
        lbl_content.setStyleSheet("font-size: 12px; line-height: 18px; color: #b2bec3;")
        content_layout.addWidget(lbl_content)
        
        content_widget.setLayout(content_layout)
        scroll.setWidget(content_widget)
        layout.addWidget(scroll)
        
        # Close Button
        btn_close = QPushButton("Close Guide", self)
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close, alignment=Qt.AlignmentFlag.AlignCenter)


class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About LIMO")
        self.setFixedSize(420, 340)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.CustomizeWindowHint | Qt.WindowType.WindowCloseButtonHint)
        
        self.setStyleSheet("""
            QDialog {
                background-color: #121216;
                color: #e0e0e6;
            }
            QLabel {
                color: #e0e0e6;
            }
            QPushButton {
                background-color: #6c5ce7;
                color: #ffffff;
                border: none;
                border-radius: 4px;
                padding: 8px 20px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #5b4cc4;
            }
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 30, 30, 25)
        layout.setSpacing(15)
        
        # Logo widget
        self.logo_label = QLabel(self)
        self.logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pixmap = QPixmap(get_logo_path()).scaled(
            64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.logo_label.setPixmap(pixmap)
        layout.addWidget(self.logo_label)
        
        # Title
        self.title_label = QLabel("Local Intelligent Media Organizer", self)
        self.title_label.setStyleSheet("font-size: 18px; font-weight: bold; color: #ffffff;")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.title_label)
        
        # Version
        self.version_label = QLabel(f"v{__version__} (Offline & Local Edition)", self)
        self.version_label.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        self.version_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.version_label)
        
        # Description
        self.desc_label = QLabel(
            "LIMO is a local photo organizer. It finds faces, sorts photos into "
            "categories and finds duplicates entirely on your computer, and it learns "
            "from your answers about face matches.",
            self
        )
        self.desc_label.setWordWrap(True)
        self.desc_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.desc_label.setStyleSheet("color: #b2bec3; font-size: 12px; line-height: 16px;")
        layout.addWidget(self.desc_label)
        
        # Creator Link
        self.creator_label = QLabel(self)
        self.creator_label.setTextFormat(Qt.TextFormat.RichText)
        self.creator_label.setText("Created by <a href='https://avijitroy.com' style='color: #6c5ce7; text-decoration: none;'>Avijit Roy</a>")
        self.creator_label.setOpenExternalLinks(True)
        self.creator_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.creator_label.setStyleSheet("font-size: 13px; font-weight: bold;")
        layout.addWidget(self.creator_label)
        
        layout.addStretch()
        
        # Buttons
        buttons = QHBoxLayout()
        self.btn_licenses = QPushButton("Third-party licenses", self)
        self.btn_licenses.clicked.connect(lambda: LicensesDialog(self).exec())
        self.btn_close = QPushButton("Close", self)
        self.btn_close.clicked.connect(self.accept)
        buttons.addStretch()
        buttons.addWidget(self.btn_licenses)
        buttons.addWidget(self.btn_close)
        buttons.addStretch()
        layout.addLayout(buttons)


class ImageTile(QWidget):
    doubleClicked = pyqtSignal(str)
    feedbackClicked = pyqtSignal(str, int, int) # file_path, embedding_id, is_match
    answerCleared = pyqtSignal(str, int)        # file_path, embedding_id
    wrongFace = pyqtSignal(str, int)            # file_path, embedding_id: the marked face is not the person
    selectionAnswered = pyqtSignal(str, int)    # file_path, is_match: answer for this photo, or the selection it is in
    categoryChanged = pyqtSignal(str, str)      # file_path, new_category
    selectionChanged = pyqtSignal(str, bool)     # file_path, is_selected
    rightClicked = pyqtSignal(str)              # file_path
    favoriteClicked = pyqtSignal(str, bool)

    def __init__(self, file_path, name, category, thumbnail_blob, distance=None, embedding_id=None,
                 is_selected=False, parent=None, *, disk_only=False, width=160, favorite=False, face_box=None,
                 answer=None):
        super().__init__(parent)
        self.file_path = file_path
        self.embedding_id = embedding_id
        self.face_box = face_box  # (top, right, bottom, left) fractions: marks which face a result is about
        self.selection_count = lambda: 1  # how many photos a menu answer applies to; set by the window
        self.thumbnail_pixmap = None
        self.is_selected = is_selected
        self.disk_only = disk_only
        self.favorite = favorite
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        
        self.answer = answer  # 1 when the user confirmed this face
        # every face-search result can be answered: a confident match can still be the wrong person,
        # such as a parent who looks like their child
        self.has_feedback = distance is not None and embedding_id is not None

        self.setFixedWidth(width)
        extra = width - 160
        if self.has_feedback:
            self.setFixedHeight(235 + extra)
        else:
            self.setFixedHeight(210 + extra)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        self.img_label = QLabel(self)
        self.img_label.setFixedSize(width - 12, 120 + extra)
        self.img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_label.setStyleSheet("background-color: #0c0c0e; border-radius: 4px; border: 1px solid #1a1a20;")

        if thumbnail_blob:
            self.set_thumbnail(thumbnail_blob)
        else:
            self.img_label.setText("Preview unavailable")
            self.img_label.setStyleSheet("background-color: #0c0c0e; color: #a0a0b0; border-radius: 4px;")

        name = f"★ {name}" if favorite else name
        self.name_label = QLabel(name, self)
        self.name_label.setTextFormat(Qt.TextFormat.PlainText)
        self.name_label.setToolTip(file_path)
        self.name_label.setStyleSheet("font-weight: bold; color: #ffffff; font-size: 12px;")
        metrics = self.name_label.fontMetrics()
        elided_name = metrics.elidedText(name, Qt.TextElideMode.ElideRight, width - 20)
        self.name_label.setText(elided_name)

        self.cat_label = QLabel(category, self)
        self.cat_label.setStyleSheet("color: #8a8a9e; font-size: 11px;")

        layout.addWidget(self.img_label)
        layout.addWidget(self.name_label)
        layout.addWidget(self.cat_label)

        if distance is not None and answer == 1:
            # A confirmed face would read "Match: 100%"; say what it is, and let a wrong answer be fixed
            self.dist_label = QLabel("✓ Confirmed by you", self)
            self.dist_label.setToolTip("You said this face is the person. If that was the wrong face, "
                                       "choose Wrong face, or Undo to forget the answer.")
            self.dist_label.setStyleSheet("color: #00b894; font-size: 11px; font-weight: bold;")
            layout.addWidget(self.dist_label)
            answer_row = QHBoxLayout()
            answer_row.setContentsMargins(0, 2, 0, 2)
            answer_row.setSpacing(4)
            for text, tip, action in (
                    ("Wrong face…", "Choose the right face in this photo, or say the person is not in it",
                     lambda: self.wrongFace.emit(self.file_path, self.embedding_id)),
                    ("Undo", "Forget my answer about this face", lambda: self.answerCleared.emit(
                        self.file_path, self.embedding_id))):
                button = QPushButton(text, self)
                button.setToolTip(tip)
                button.setStyleSheet("QPushButton { font-size: 10px; padding: 0px 6px; min-height: 18px; max-height: 18px; }")
                button.clicked.connect(action)
                answer_row.addWidget(button)
            answer_row.addStretch()
            layout.addLayout(answer_row)
        elif distance is not None:
            confidence = int((1.0 - distance) * 100)
            self.dist_label = QLabel(f"Match: {confidence}%", self)
            self.dist_label.setStyleSheet("color: #00b894; font-size: 11px; font-weight: bold;")
            layout.addWidget(self.dist_label)
            
            if self.has_feedback:
                feedback_container = QWidget(self)
                feedback_layout = QHBoxLayout(feedback_container)
                feedback_layout.setContentsMargins(0, 2, 0, 2)
                feedback_layout.setSpacing(4)
                
                wrong_face = QPushButton("Wrong face…", self)
                wrong_face.setToolTip("The person is in this photo, but LIMO marked another face")
                wrong_face.setStyleSheet("QPushButton { font-size: 10px; padding: 0px 4px; min-height: 18px; max-height: 18px; }")
                wrong_face.clicked.connect(lambda: self.wrongFace.emit(self.file_path, self.embedding_id))
                feedback_layout.addWidget(wrong_face)
                feedback_layout.addStretch()
                
                btn_yes = QPushButton("👍", self)
                btn_yes.setToolTip("Accept as correct match")
                btn_yes.setStyleSheet("""
                    QPushButton {
                        background-color: #1b3a24;
                        border: 1px solid #00b894;
                        border-radius: 9px;
                        padding: 0px;
                        font-size: 10px;
                        min-height: 18px;
                        max-height: 18px;
                        min-width: 26px;
                        max-width: 26px;
                    }
                    QPushButton:hover {
                        background-color: #00b894;
                    }
                """)
                btn_yes.clicked.connect(lambda: self.feedbackClicked.emit(self.file_path, self.embedding_id, 1))
                feedback_layout.addWidget(btn_yes)
                
                btn_no = QPushButton("👎", self)
                btn_no.setToolTip("Reject match")
                btn_no.setStyleSheet("""
                    QPushButton {
                        background-color: #3d1b1b;
                        border: 1px solid #d63031;
                        border-radius: 9px;
                        padding: 0px;
                        font-size: 10px;
                        min-height: 18px;
                        max-height: 18px;
                        min-width: 26px;
                        max-width: 26px;
                    }
                    QPushButton:hover {
                        background-color: #d63031;
                    }
                """)
                btn_no.clicked.connect(lambda: self.feedbackClicked.emit(self.file_path, self.embedding_id, 0))
                feedback_layout.addWidget(btn_no)
                
                layout.addWidget(feedback_container)
        else:
            layout.addStretch()

        self.setObjectName("ImageTile")
        self.update_style()

        # Context Menu setup
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self.show_context_menu)

    def set_thumbnail(self, thumbnail):
        pixmap = QPixmap()
        if pixmap.loadFromData(thumbnail):
            self.thumbnail_pixmap = pixmap.scaled(
                self.img_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.show_thumbnail()

    def set_face_box(self, box):
        self.face_box = box
        if self.thumbnail_pixmap is not None:
            self.show_thumbnail()

    def show_thumbnail(self):
        pixmap = self.thumbnail_pixmap
        if self.face_box:
            pixmap = QPixmap(pixmap)
            top, right, bottom, left = self.face_box
            width, height = pixmap.width(), pixmap.height()
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor("#a29bfe"), 2))
            painter.drawRect(QRectF(left * width - 2, top * height - 2,
                                    (right - left) * width + 4, (bottom - top) * height + 4))
            painter.end()
        self.img_label.setPixmap(pixmap)

    def update_style(self):
        if self.is_selected:
            self.setStyleSheet("""
                QWidget#ImageTile {
                    background-color: #242435;
                    border: 2px solid #8a7df0;
                    border-radius: 6px;
                }
            """)
        else:
            self.setStyleSheet("""
                QWidget#ImageTile {
                    background-color: #1e1e24;
                    border: 1px solid #2d2d38;
                    border-radius: 6px;
                }
                QWidget#ImageTile:hover {
                    background-color: #262632;
                    border: 1px solid #8a7df0;
                }
            """)

    def setSelected(self, selected):
        self.is_selected = selected
        self.update_style()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            # Toggle selection
            self.setSelected(not self.is_selected)
            self.selectionChanged.emit(self.file_path, self.is_selected)
        elif event.button() == Qt.MouseButton.RightButton:
            self.rightClicked.emit(self.file_path)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        self.doubleClicked.emit(self.file_path)

    def show_context_menu(self, pos):
        menu = QMenu(self)
        menu.setStyleSheet("""
            QMenu {
                background-color: #1a1a20;
                border: 1px solid #272733;
                color: #e0e0e6;
            }
            QMenu::item {
                padding: 8px 24px;
            }
            QMenu::item:selected {
                background-color: #6c5ce7;
                color: #ffffff;
            }
        """)
        
        open_action = QAction("Open Photo", self)
        open_action.triggered.connect(lambda: self.doubleClicked.emit(self.file_path))
        menu.addAction(open_action)
        
        original_action = QAction("Open Original", menu)
        original_action.triggered.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.file_path)))
        menu.addAction(original_action)
        menu.addAction("Remove from Favorites" if self.favorite else "Add to Favorites",
                       lambda: self.favoriteClicked.emit(self.file_path, not self.favorite))
        if self.embedding_id is not None and not self.disk_only:
            # a face-search result: answer for this photo, or for every selected photo at once
            count = self.selection_count()
            suffix = f" ({count} photos)" if count > 1 else ""
            menu.addSeparator()
            menu.addAction(f"Same person{suffix}", lambda: self.selectionAnswered.emit(self.file_path, 1))
            menu.addAction(f"Not them{suffix}", lambda: self.selectionAnswered.emit(self.file_path, 0))
            menu.addSeparator()
        if not self.disk_only:
            cat_menu = QMenu("Change Category", menu)
            cat_menu.setStyleSheet(menu.styleSheet())
        
            categories = ["Portrait", "Couple", "Group", "Landscape", "Documents", "Uncategorized"]
            for cat in categories:
                act = QAction(cat, self)
                act.triggered.connect(lambda checked, c=cat: self.categoryChanged.emit(self.file_path, c))
                cat_menu.addAction(act)
            
            menu.addMenu(cat_menu)
        menu.exec(self.mapToGlobal(pos))


class MainWindow(QMainWindow):
    def __init__(self, db_path, startup=None, update_directory=None):
        super().__init__()
        self.db = DatabaseManager(db_path)
        self.startup = startup or WindowsStartup()
        self.close_to_tray = self.db.get_setting("close_to_tray", "1") == "1"
        self.scan_minutes = int(self.db.get_setting("scan_minutes", "3"))
        self.tray_tip_shown = False
        CategoryClassifier.train_model(self.db)
        self.index_thread = None
        self.ref_embedding = None
        self.ref_file_path = None
        self.ref_preview = None
        self.active_person_id = None
        self.tolerance_is_learned = False  # the slider holds a value learned from answers
        self.tolerance_is_manual = False  # the user moved the slider for the current person
        self.selected_directory = self.db.get_selected_directory()
        self.pending_folder_scan = False
        self.closing = False
        self.quit_requested = False
        self.update_installer = None
        self.updates = UpdateController(self, update_directory)
        self.updates.installer_ready.connect(self.apply_update)
        self.updates.settled.connect(self.finish_update_check)
        self.scan_refresh_count = 0
        self.gallery_thread = None
        self.thumbnail_thread = None
        self.thumbnail_generation = 0
        self.face_box_thread = None
        self.face_box_helper = None  # a helper process, started the first time a face box has to be found
        self.thumbnail_cache = OrderedDict()
        self.gallery_tiles = {}
        self.gallery_rows = []
        self.gallery_disk_view = False
        self.gallery_folder_view = False
        self.gallery_month_view = False
        self.library_filters = LibraryFilters()
        self.favorite_paths = self.db.get_favorites()
        self.gallery_row_height = 222
        self.gallery_tile_width = 160
        self.browse_folder = self.selected_directory
        self.last_scan_progress = None
        self.pending_gallery = None
        self.gallery_total = 0
        self.gallery_items = []

        
        self.view_mode = "library"
        self.current_folder = None
        
        self.categories_list = ["All", "Portrait", "Couple", "Group", "Landscape", "Documents", "Uncategorized"]
        self.selected_category = "All"
        self.selected_files = set()  # Track multi-selected paths
        
        self.viewport_timer = QTimer(self)
        self.viewport_timer.setSingleShot(True)
        self.viewport_timer.timeout.connect(self.render_visible_tiles)

        self.live_refresh_timer = QTimer(self)
        self.live_refresh_timer.setSingleShot(True)
        self.live_refresh_timer.timeout.connect(self.refresh_index_view)

        self.setWindowTitle("Local Intelligent Media Organizer (LIMO)")
        self.setWindowIcon(QIcon(get_icon_path()))
        self.resize(1240, 810)
        self.setMinimumSize(900, 570)
        
        self.setup_styles()
        self.init_menu()
        self.init_ui()
        self.init_system_tray()
        geometry = self.db.get_setting("window_geometry")
        if not geometry or not self.restoreGeometry(QByteArray.fromHex(geometry.encode("ascii", errors="ignore"))):
            self.setWindowState(self.windowState() | Qt.WindowState.WindowMaximized)
        self.face_panel_button.setChecked(self.db.get_setting("face_panel_visible", "1") == "1")
        
        self.trigger_search()

        self.auto_sync_timer = QTimer(self)
        self.auto_sync_timer.timeout.connect(self.trigger_auto_sync)
        self.configure_auto_sync()
        self.update_library_controls()
        if self.selected_directory and self.scan_minutes:
            QTimer.singleShot(0, self.trigger_auto_sync)

    def setup_styles(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #121216;
            }
            QWidget {
                font-family: "Segoe UI", "Arial", sans-serif;
                color: #e0e0e6;
                font-size: 13px;
            }
            QFrame#WorkspaceStatus {
                background-color: #1a1a20;
                border: 1px solid #343444;
                border-radius: 8px;
            }
            QLabel#GalleryCount { color: #f0edf9; font-weight: 600; }
            QFrame#WorkspaceStatus QPushButton {
                color: #d6d3e3;
                background-color: transparent;
                border: 1px solid #3a3a4b;
                border-radius: 4px;
                padding: 4px 8px;
                font-size: 12px;
                font-weight: normal;
            }
            QFrame#WorkspaceStatus QPushButton:hover { background-color: #292938; }
            QFrame#WorkspaceStatus QPushButton:focus { border-color: #a397eb; }
            QFrame#WorkspaceStatus QPushButton#StopScan { color: #e5a6ac; }
            QFrame#WorkspaceStatus QPushButton#StopScan:hover { background-color: #37282e; }
            QFrame#WorkspaceStatus QPushButton:disabled { color: #858598; border-color: #30303f; }
            QFrame#WorkspaceStatus QProgressBar { height: 15px; font-size: 11px; }
            QFrame#ControlPanel, QFrame#ResultsPanel, QFrame#LibraryHeader {
                background-color: #1a1a20;
                border: 1px solid #272733;
                border-radius: 8px;
            }
            QLineEdit {
                background-color: #111115;
                border: 1px solid #3a3a4c;
                border-radius: 4px;
                padding: 6px 12px;
                color: #ffffff;
            }
            QLineEdit:focus {
                border: 1px solid #6c5ce7;
            }
            QPushButton {
                background-color: #3b3b4a;
                border: none;
                border-radius: 4px;
                color: #ffffff;
                padding: 8px 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #4b4b5c;
            }
            QLabel#LibraryTitle { font-size: 22px; font-weight: 600; color: #f2efff; }
            QLabel#Muted, QLabel#EmptyState { color: #b9b8ca; }
            QLabel#EmptyState { padding: 20px; font-size: 15px; }
            QPushButton#PrimaryButton { background-color: #6955d7; }
            QPushButton#PrimaryButton:hover { background-color: #7763e6; }
            QPushButton:disabled { background-color: #242430; color: #9292a5; }
            QPushButton:focus { border: 1px solid #b5a8ff; }
            QTableWidget { background-color: #17171e; alternate-background-color: #262635;
                           gridline-color: #37374a; selection-background-color: #5242a4; }
            QHeaderView::section { background-color: #29293a; color: #f0edf9; padding: 6px; }
            QDialog { background-color: #1a1a20; }
            QPushButton:pressed {
                background-color: #272733;
            }
            QProgressBar {
                border: 1px solid #2d2d38;
                border-radius: 4px;
                background-color: #111115;
                text-align: center;
                color: #ffffff;
                font-weight: bold;
                height: 18px;
            }
            QProgressBar::chunk {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6c5ce7, stop:1 #9c8eff);
                border-radius: 3px;
            }
            QComboBox {
                background-color: #111115;
                border: 1px solid #3a3a4c;
                border-radius: 4px;
                padding: 6px 12px;
                color: #ffffff;
            }
            QComboBox::drop-down {
                border: none;
            }
            QScrollArea {
                border: none;
                background-color: transparent;
            }
            QScrollBar:vertical {
                border: none;
                background: #121216;
                width: 10px;
                margin: 0px 0 0px 0;
            }
            QScrollBar::handle:vertical {
                background: #2a2a35;
                min-height: 20px;
                border-radius: 5px;
            }
            QScrollBar::handle:vertical:hover {
                background: #3f3f50;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                border: none;
                background: none;
            }
            QMenuBar {
                background-color: #1a1a20;
                border-bottom: 1px solid #272733;
                color: #e0e0e6;
            }
            QMenuBar::item {
                background-color: transparent;
                padding: 6px 12px;
            }
            QMenuBar::item:selected {
                background-color: #2a2a35;
                border-radius: 4px;
            }
            QMenu {
                background-color: #1a1a20;
                border: 1px solid #272733;
                color: #e0e0e6;
            }
            QMenu::item {
                padding: 8px 24px;
            }
            QMenu::item:selected {
                background-color: #6c5ce7;
                color: #ffffff;
            }
        """)

    def init_menu(self):
        menubar = self.menuBar()
        library_menu = menubar.addMenu("&Library")
        self.select_folder_action = library_menu.addAction("Choose Folder...")
        self.select_folder_action.setShortcut("Ctrl+O")
        self.select_folder_action.triggered.connect(self.browse_directory)
        self.scan_action = library_menu.addAction("Scan Now")
        self.scan_action.setShortcut("F5")
        self.scan_action.triggered.connect(lambda: self.start_indexing())
        self.report_action = library_menu.addAction("Scan Report...")
        self.report_action.triggered.connect(self.show_scan_report)
        library_menu.addAction("Find Duplicates…", self.review_duplicates)
        library_menu.addSeparator()
        settings_action = library_menu.addAction("Settings...")
        settings_action.setShortcut("Ctrl+,")
        settings_action.triggered.connect(self.show_settings)
        library_menu.addAction("Reset Library Index...", self.clear_index_data)
        library_menu.addSeparator()
        quit_action = library_menu.addAction("Quit LIMO")
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.exit_application)

        # Help & User Guide Menu
        help_menu = menubar.addMenu("Help")
        
        guide_action = QAction("User Guide...", self)
        guide_action.triggered.connect(self.show_user_guide_dialog)
        help_menu.addAction(guide_action)
        self.updates.add_menu_action(help_menu)
        
        help_menu.addSeparator()
        
        about_action = QAction("About LIMO...", self)
        about_action.triggered.connect(self.show_about_dialog)
        help_menu.addAction(about_action)

        # Support sits in the menu bar itself, apart from Help, which is for using LIMO
        self.support_button = QPushButton("♥ Support LIMO", menubar)
        self.support_button.setObjectName("SupportButton")
        self.support_button.setFlat(True)
        self.support_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.support_button.setToolTip("LIMO is free and ad-free. Opens the support page in your browser.")
        self.support_button.setStyleSheet(
            "QPushButton#SupportButton { color: #fd79a8; font-weight: bold; padding: 3px 12px; margin: 3px 6px; border: none; background: transparent; }"
            "QPushButton#SupportButton:hover { color: #ffffff; background-color: #3a2a3a; border-radius: 4px; }")
        self.support_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(SUPPORT_URL)))
        menubar.setCornerWidget(self.support_button, Qt.Corner.TopRightCorner)

    def init_ui(self):
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(12)

        library_header = QFrame()
        library_header.setObjectName("LibraryHeader")
        header = QHBoxLayout(library_header)
        header.setContentsMargins(14, 9, 14, 9)
        location = QVBoxLayout()
        location.setSpacing(2)
        self.library_title = QLabel("Photo Library")
        self.library_title.setObjectName("LibraryTitle")
        self.library_path = QLabel()
        self.library_path.setTextFormat(Qt.TextFormat.PlainText)
        self.library_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.library_path.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.library_path.setObjectName("Muted")
        location.addWidget(self.library_title)
        location.addWidget(self.library_path)
        header.addLayout(location, 1)
        choose_folder = QPushButton("Choose Folder")
        choose_folder.clicked.connect(self.browse_directory)
        header.addWidget(choose_folder)
        self.scan_now_button = QPushButton("Scan Now")
        self.scan_now_button.setObjectName("PrimaryButton")
        self.scan_now_button.clicked.connect(lambda: self.start_indexing())
        header.addWidget(self.scan_now_button)
        self.find_duplicates_button = QPushButton("Find Duplicates")
        self.find_duplicates_button.setToolTip("Find copies and look-alike photos in the current folder. "
                                               "LIMO only lists them; it never changes or deletes your photos.")
        self.find_duplicates_button.clicked.connect(self.review_duplicates)
        header.addWidget(self.find_duplicates_button)
        settings = QPushButton("Settings")
        settings.clicked.connect(self.show_settings)
        header.addWidget(settings)
        main_layout.addWidget(library_header)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        
        # Left Panel - Search Control Core
        self.face_panel = QFrame(self)
        self.face_panel.setObjectName("ControlPanel")
        self.face_panel.setFixedWidth(220)
        left_layout = QVBoxLayout(self.face_panel)
        left_layout.setContentsMargins(15, 15, 15, 15)
        left_layout.setSpacing(10)

        lbl_search_header = QLabel("Face search", self)
        lbl_search_header.setStyleSheet("font-weight: bold; font-size: 14px; color: #6c5ce7;")
        left_layout.addWidget(lbl_search_header)

        people_row = QHBoxLayout()
        self.people_combo = QComboBox(self.face_panel)
        self.people_combo.setAccessibleName("Saved people")
        self.people_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.people_combo.currentIndexChanged.connect(self.on_person_selected)
        people_row.addWidget(self.people_combo, 1)
        self.manage_person = QPushButton("⋯", self.face_panel)
        self.manage_person.setAccessibleName("Manage selected person")
        self.manage_person.setToolTip("Rename or remove the selected person")
        self.manage_person.setFixedWidth(36)
        person_menu = QMenu(self.manage_person)
        person_menu.addAction("Rename person…", self.rename_person)
        person_menu.addAction("Forget match answers…", self.forget_match_answers)
        person_menu.addAction("Remove person…", self.remove_person)
        self.manage_person.setMenu(person_menu)
        self.manage_person.setEnabled(False)
        people_row.addWidget(self.manage_person)
        left_layout.addLayout(people_row)
        self.refresh_people()

        self.drop_zone = ImageDropZone(self)
        self.drop_zone.setFixedHeight(144)
        self.drop_zone.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.drop_zone.setAccessibleName("Choose a reference face photo")
        self.drop_zone.fileDropped.connect(self.load_reference_image)
        self.drop_zone.clicked.connect(self.select_reference_image)
        left_layout.addWidget(self.drop_zone)

        self.save_person_button = QPushButton("Save as Person…", self.face_panel)
        self.save_person_button.setEnabled(False)
        self.save_person_button.clicked.connect(self.save_person)
        left_layout.addWidget(self.save_person_button)

        self.btn_clear_face = QPushButton("Clear Face Search", self)
        self.btn_clear_face.setEnabled(False)
        self.btn_clear_face.clicked.connect(self.clear_reference_image)
        left_layout.addWidget(self.btn_clear_face)

        self.lbl_tolerance = QLabel(self)
        left_layout.addWidget(self.lbl_tolerance)

        self.slider_tolerance = QSlider(Qt.Orientation.Horizontal, self)
        self.slider_tolerance.setAccessibleName("Face matching, from strict to relaxed")
        self.slider_tolerance.setRange(5, 100)
        self.slider_tolerance.setValue(55)
        self.slider_tolerance.valueChanged.connect(self.on_tolerance_changed)
        left_layout.addWidget(self.slider_tolerance)
        slider_ends = QHBoxLayout()
        for text, alignment in (("Fewer, closer", Qt.AlignmentFlag.AlignLeft), ("More, looser", Qt.AlignmentFlag.AlignRight)):
            end = QLabel(text, self)
            end.setStyleSheet("color: #888; font-size: 10px;")
            slider_ends.addWidget(end, 1, alignment)
        left_layout.addLayout(slider_ends)
        self.show_tolerance(DEFAULT_TOLERANCE)

        self.lbl_tolerance_hint = QLabel("", self)
        self.lbl_tolerance_hint.setWordWrap(True)
        self.lbl_tolerance_hint.setStyleSheet("color: #888; font-size: 11px;")
        left_layout.addWidget(self.lbl_tolerance_hint)
        self.btn_use_suggested = QPushButton("Use it", self)
        self.btn_use_suggested.setToolTip("Use the matching your answers suggest for this person")
        self.btn_use_suggested.clicked.connect(self.use_suggested_tolerance)
        self.btn_use_suggested.hide()
        left_layout.addWidget(self.btn_use_suggested)
        self.suggested_tolerance = None

        self.btn_review_faces = QPushButton("Review matches…", self)
        self.btn_review_faces.setToolTip("LIMO asks about the matches it is least sure of, one at a time. "
                                         "Your answers teach it who this person is.")
        self.btn_review_faces.setEnabled(False)
        self.btn_review_faces.clicked.connect(self.review_uncertain_matches)
        left_layout.addWidget(self.btn_review_faces)

        left_layout.addStretch()
        
        splitter.addWidget(self.face_panel)
        splitter.setCollapsible(0, False)

        # Right Panel - Category Pills + Dynamic Grid View
        right_panel = QFrame(self)
        right_panel.setObjectName("ResultsPanel")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(10)

        # Controls Header Layout (Pills + Sorting + View Toggles)
        header_controls_layout = QHBoxLayout()
        header_controls_layout.setContentsMargins(0, 0, 0, 0)
        header_controls_layout.setSpacing(10)

        self.category_container = QWidget(self)
        self.category_layout = QHBoxLayout(self.category_container)
        self.category_layout.setContentsMargins(0, 0, 0, 0)
        self.category_layout.setSpacing(8)
        self.setup_category_filters()
        self.filename_filter = QLineEdit()
        self.filename_filter.setPlaceholderText("Filter by filename")
        self.filename_filter.setClearButtonEnabled(True)
        self.filename_filter.setAccessibleName("Filter photos by filename")
        filter_action = QAction("Find by Filename", self)
        filter_action.setShortcut("Ctrl+F")
        filter_action.triggered.connect(lambda: self.filename_filter.setFocus())
        self.addAction(filter_action)
        self.filename_timer = QTimer(self)
        self.filename_timer.setSingleShot(True)
        self.filename_timer.timeout.connect(self.trigger_search)
        self.filename_filter.textChanged.connect(lambda: self.filename_timer.start(200))
        header_controls_layout.addWidget(self.filename_filter, 1)

        self.combo_file_type = QComboBox(self)
        self.combo_file_type.setAccessibleName("Show photos of one file type")
        self.combo_file_type.setToolTip("Show only one kind of photo file, such as RAW or HEIC")
        self.combo_file_type.addItem("All file types", ())
        for name, extensions in FILE_TYPES.items():
            self.combo_file_type.addItem(name, extensions)
            self.combo_file_type.setItemData(self.combo_file_type.count() - 1, " ".join(extensions),
                                             Qt.ItemDataRole.ToolTipRole)
        self.combo_file_type.currentIndexChanged.connect(self.trigger_search)
        header_controls_layout.addWidget(self.combo_file_type)

        self.lbl_grid_loading = QLabel(self)
        self.lbl_grid_loading.setStyleSheet("color: #8a7df0; font-weight: bold; font-size: 12px; margin-left: 10px;")
        self.lbl_grid_loading.setVisible(False)

        # Sorting ComboBox Selector
        self.combo_sort = QComboBox(self)
        self.combo_sort.addItems([
            "Sort: Date (Newest)",
            "Sort: Date (Oldest)",
            "Sort: Name (A-Z)",
            "Sort: Name (Z-A)"
        ])
        self.combo_sort.currentTextChanged.connect(self.trigger_search)
        self.combo_sort.setFixedWidth(170)
        header_controls_layout.addWidget(self.combo_sort)

        # View Mode toggle button group
        view_controls_layout = QHBoxLayout()
        view_controls_layout.setSpacing(6)
        self.view_mode_group = QButtonGroup(self)
        self.view_mode_group.setExclusive(True)

        self.btn_view_library = ViewModePill("Library", self)
        self.btn_view_library.setChecked(True)
        self.btn_view_library.clicked.connect(self.set_library_view_mode)
        self.view_mode_group.addButton(self.btn_view_library)
        view_controls_layout.addWidget(self.btn_view_library)

        self.btn_view_folder = ViewModePill("Folders", self)
        self.btn_view_folder.clicked.connect(self.set_folder_view_mode)
        self.view_mode_group.addButton(self.btn_view_folder)
        view_controls_layout.addWidget(self.btn_view_folder)
        self.btn_view_disk = ViewModePill("Browse Disk", self)
        self.btn_view_disk.clicked.connect(self.set_disk_view_mode)
        self.view_mode_group.addButton(self.btn_view_disk)
        view_controls_layout.addWidget(self.btn_view_disk)

        self.face_panel_button = ViewModePill("Face Search", self)
        self.face_panel_button.setCheckable(True)
        self.face_panel_button.setChecked(True)
        self.face_panel_button.setToolTip("Show or hide the face-search controls")
        self.face_panel_button.toggled.connect(self.face_panel.setVisible)
        view_controls_layout.addWidget(self.face_panel_button)
        view_controls_layout.addStretch()

        self.views_button = QPushButton("Views")
        self.views_button.setToolTip("Group by capture month, filter favorites, or open a saved library view")
        self.view_menu = QMenu(self.views_button)
        self.view_menu.aboutToShow.connect(self.build_view_menu)
        self.views_button.setMenu(self.view_menu)
        header_controls_layout.addWidget(self.views_button)
        right_layout.addLayout(header_controls_layout)
        right_layout.addLayout(view_controls_layout)
        right_layout.addWidget(self.category_container)
        self.filter_summary = QLabel()
        self.filter_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.filter_summary.setObjectName("Muted")
        self.filter_summary.hide()
        right_layout.addWidget(self.filter_summary)
        disk_nav = QHBoxLayout()
        self.disk_up_button = QPushButton("Up")
        self.disk_up_button.clicked.connect(self.browse_up)
        self.disk_up_button.hide()
        disk_nav.addWidget(self.disk_up_button)
        self.disk_path_label = QLabel()
        self.disk_path_label.setTextFormat(Qt.TextFormat.PlainText)
        self.disk_path_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.disk_path_label.setObjectName("Muted")
        self.disk_path_label.hide()
        disk_nav.addWidget(self.disk_path_label, 1)
        right_layout.addLayout(disk_nav)

        # Scroll Area
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.empty_label = QLabel()
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.setObjectName("EmptyState")
        self.empty_label.hide()
        right_layout.addWidget(self.empty_label, 1)
        
        self.grid_widget = QWidget(self)
        self.grid_widget.setStyleSheet("background-color: transparent;")
        self.scroll_area.setWidget(self.grid_widget)
        self.scroll_area.viewport().installEventFilter(self)
        self.scroll_area.verticalScrollBar().valueChanged.connect(self.schedule_viewport_update)
        right_layout.addWidget(self.scroll_area, 1)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 1)
        self.gallery_inspector = PhotoInfoPanel(splitter)
        splitter.addWidget(self.gallery_inspector)
        splitter.setCollapsible(2, False)
        main_layout.addWidget(splitter, 1)
        main_layout.addWidget(self.create_workspace_status())

    def create_workspace_status(self):
        footer = QFrame(self)
        footer.setObjectName("WorkspaceStatus")
        layout = QHBoxLayout(footer)
        layout.setContentsMargins(12, 5, 12, 5)
        layout.setSpacing(10)

        gallery_status = QVBoxLayout()
        gallery_status.setSpacing(1)
        results = QHBoxLayout()
        self.gallery_count_label = QLabel()
        self.gallery_count_label.setObjectName("GalleryCount")
        results.addWidget(self.gallery_count_label)
        self.selection_count = QLabel()
        self.selection_count.setObjectName("Muted")
        results.addWidget(self.selection_count)
        results.addWidget(self.lbl_grid_loading)
        results.addStretch()
        gallery_status.addLayout(results)
        self.status_label = QLabel()
        self.status_label.setObjectName("Muted")
        self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        gallery_status.addWidget(self.status_label)
        layout.addLayout(gallery_status, 2)

        self.thumbnail_size = QSlider(Qt.Orientation.Horizontal)
        self.thumbnail_size.setRange(0, 2)
        self.thumbnail_size.setFixedWidth(70)
        self.thumbnail_size.setToolTip("Thumbnail size")
        self.thumbnail_size.setAccessibleName("Thumbnail size")
        self.thumbnail_size.valueChanged.connect(self.resize_gallery_tiles)
        layout.addWidget(self.thumbnail_size)

        info = QPushButton("Info")
        info.setObjectName("GalleryInfoButton")
        info.setCheckable(True)
        info.setToolTip("Show photo details beside the gallery (Ctrl+I)")
        info.toggled.connect(self.gallery_inspector.set_active)
        action = QAction("Photo Info", self)
        action.setShortcut("Ctrl+I")
        action.triggered.connect(info.click)
        self.addAction(action)
        layout.addWidget(info)
        self.compare_button = QPushButton("Compare")
        self.compare_button.setEnabled(False)
        self.compare_button.setToolTip("Compare two selected photos")
        self.compare_button.clicked.connect(self.compare_selection)
        layout.addWidget(self.compare_button)

        self.scan_status_stack = QStackedWidget()
        self.scan_status_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.scan_status_label = QLabel()
        self.scan_status_label.setObjectName("Muted")
        self.scan_status_label.setWordWrap(True)
        self.scan_status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.scan_status_stack.addWidget(self.scan_status_label)

        self.sync_dashboard = QWidget()
        scan = QVBoxLayout(self.sync_dashboard)
        scan.setContentsMargins(0, 0, 0, 0)
        scan.setSpacing(3)
        progress = QHBoxLayout()
        self.sync_status_label = QLabel()
        progress.addWidget(self.sync_status_label, 1)
        self.progress_bar = QProgressBar()
        self.progress_bar.setAccessibleName("Scan progress")
        self.progress_bar.setFixedWidth(122)
        progress.addWidget(self.progress_bar)
        scan.addLayout(progress)
        self.scan_counts_label = QLabel()
        self.scan_counts_label.setObjectName("Muted")
        scan.addWidget(self.scan_counts_label)
        self.scan_status_stack.addWidget(self.sync_dashboard)
        layout.addWidget(self.scan_status_stack, 4)

        self.btn_pause_sync = QPushButton("Pause")
        self.btn_pause_sync.setMinimumWidth(65)
        self.btn_pause_sync.clicked.connect(self.toggle_pause_sync)
        layout.addWidget(self.btn_pause_sync)
        self.btn_cancel_sync = QPushButton("Stop")
        self.btn_cancel_sync.setObjectName("StopScan")
        self.btn_cancel_sync.clicked.connect(self.cancel_sync)
        layout.addWidget(self.btn_cancel_sync)
        self.report_button = QPushButton("Scan Report")
        self.report_button.clicked.connect(self.show_scan_report)
        layout.addWidget(self.report_button)
        self.set_scan_controls_visible(False)
        return footer

    def set_scan_controls_visible(self, active):
        self.scan_status_stack.setCurrentWidget(self.sync_dashboard if active else self.scan_status_label)
        self.btn_pause_sync.setVisible(active)
        self.btn_cancel_sync.setVisible(active)

    def setup_category_filters(self):
        while self.category_layout.count():
            item = self.category_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if len(self.categories_list) <= 10:
            self.pill_group = QButtonGroup(self)
            self.pill_group.setExclusive(True)
            
            for cat in self.categories_list:
                pill = CategoryPill(cat, self)
                if cat == self.selected_category:
                    pill.setChecked(True)
                
                pill.clicked.connect(self.on_category_pill_clicked)
                self.pill_group.addButton(pill)
                self.category_layout.addWidget(pill)
        else:
            combo = QComboBox(self)
            combo.addItems(self.categories_list)
            combo.setCurrentText(self.selected_category)
            combo.currentTextChanged.connect(self.on_category_combo_changed)
            self.category_layout.addWidget(combo)

    def on_category_pill_clicked(self):
        sender = self.sender()
        if sender:
            self.selected_category = sender.text()
            self.trigger_search()

    def on_category_combo_changed(self, text):
        self.selected_category = text
        self.trigger_search()

    def set_library_view_mode(self):
        self.view_mode = "library"
        self.current_folder = None
        self.update_view_controls()
        self.trigger_search()

    def set_folder_view_mode(self):
        self.view_mode = "folder"
        self.current_folder = None
        self.update_view_controls()
        self.trigger_search()

    def set_disk_view_mode(self):
        if not self.selected_directory:
            return
        self.view_mode = "browse"
        self.btn_view_disk.setChecked(True)
        self.update_view_controls()
        self.trigger_search()

    def update_view_controls(self):
        disk = self.view_mode == "browse"
        self.category_container.setVisible(not disk)
        self.disk_path_label.setVisible(disk)
        self.disk_up_button.setVisible(disk)
        self.disk_path_label.setText(self.browse_folder if disk else "")
        self.disk_path_label.setToolTip(self.browse_folder if disk else "")
        self.disk_up_button.setEnabled(disk and path_key(self.browse_folder) != path_key(self.selected_directory))
        filters = self.library_filters
        labels = []
        if not disk:
            if filters.favorites:
                labels.append("Favorites only")
            if filters.by_month:
                labels.append("Capture months" if filters.month is None else self.month_label(filters.month))
        self.filter_summary.setText(" · ".join(labels))
        self.filter_summary.setVisible(bool(labels))

    @staticmethod
    def month_label(month):
        return datetime.strptime(month, "%Y-%m").strftime("%B %Y") if month else "Unknown capture date"

    def build_view_menu(self):
        menu = self.view_menu
        menu.clear()
        for label, field, checked in (
            ("Group by Capture Month", "by_month", self.library_filters.by_month),
            ("Favorites Only", "favorites", self.library_filters.favorites),
        ):
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(checked)
            action.toggled.connect(lambda value, key=field: self.change_library_filter(key, value))
        menu.addSeparator()
        menu.addAction("Save Current Library View…", self.save_library_view).setEnabled(self.view_mode != "browse")
        saved = self.db.list_saved_views()
        if saved:
            opened = menu.addMenu("Open Saved View")
            removal = menu.addMenu("Remove Saved View")
            for name, options in saved.items():
                opened.addAction(name, lambda checked=False, settings=options: self.open_library_view(settings))
                removal.addAction(name, lambda checked=False, view_name=name: self.remove_library_view(view_name))

    def change_library_filter(self, field, value):
        filters = self.library_filters
        if field == "favorites":
            self.library_filters = LibraryFilters(value, filters.by_month, filters.month)
        else:
            self.library_filters = LibraryFilters(filters.favorites, value)
        if self.view_mode == "browse":
            self.btn_view_library.setChecked(True)
            self.set_library_view_mode()
        else:
            self.update_view_controls()
            self.trigger_search()

    def open_capture_month(self, month):
        filters = self.library_filters
        self.library_filters = LibraryFilters(filters.favorites, filters.by_month, month)
        self.update_view_controls()
        self.trigger_search()

    def save_library_view(self):
        name, accepted = QInputDialog.getText(self, "Save Library View", "Name")
        name = name.strip()
        if not accepted or not name:
            return
        filters = self.library_filters
        try:
            self.db.save_view(name, {
                "category": self.selected_category, "filename": self.filename_filter.text(),
                "sort": self.combo_sort.currentIndex(), "folder_view": self.view_mode == "folder",
                "folder": self.current_folder, "favorites": filters.favorites,
                "by_month": filters.by_month, "month": filters.month,
                "file_type": self.combo_file_type.currentText(),
            })
        except sqlite3.IntegrityError:
            QMessageBox.warning(self, "Library Views", "A view with that name already exists.")
        else:
            self.status_label.setText(f"Saved library view {name}.")

    def open_library_view(self, options):
        self.library_filters = LibraryFilters(options["favorites"], options["by_month"], options["month"])
        self.view_mode = "folder" if options["folder_view"] else "library"
        self.current_folder = options["folder"]
        (self.btn_view_folder if options["folder_view"] else self.btn_view_library).setChecked(True)
        self.selected_category = options["category"]
        self.setup_category_filters()
        self.filename_timer.stop()
        with QSignalBlocker(self.filename_filter), QSignalBlocker(self.combo_sort), QSignalBlocker(self.combo_file_type):
            self.filename_filter.setText(options["filename"])
            self.combo_sort.setCurrentIndex(options["sort"])
            # views saved before 1.7 have no file type: show every type
            self.combo_file_type.setCurrentIndex(max(0, self.combo_file_type.findText(options.get("file_type", ""))))
        self.update_view_controls()
        self.clear_reference_image()

    def remove_library_view(self, name):
        if QMessageBox.question(self, "Remove Saved View", "Remove this saved library view?") == QMessageBox.StandardButton.Yes:
            self.db.delete_view(name)

    def enter_disk_folder(self, path):
        self.browse_folder = path
        self.update_view_controls()
        self.trigger_search()

    def browse_up(self):
        if self.browse_folder and path_key(self.browse_folder) != path_key(self.selected_directory):
            self.enter_disk_folder(os.path.dirname(os.path.normpath(self.browse_folder)))

    def enter_folder(self, path):
        self.current_folder = path
        self.trigger_search()

    def exit_folder(self):
        self.current_folder = None
        self.trigger_search()

    def init_system_tray(self):
        self.tray_icon = QSystemTrayIcon(QIcon(get_icon_path()), self)
        self.tray_icon.setToolTip("LIMO Photo Library")
        self.tray_menu = QMenu(self)
        self.tray_menu.addAction("Open LIMO", self.restore_from_tray)
        self.tray_menu.addAction("Scan Now", lambda: self.start_indexing())
        self.tray_menu.addAction("Scan Report...", self.show_scan_report)
        self.tray_menu.addAction("Settings...", self.show_settings)
        self.tray_menu.addSeparator()
        self.tray_menu.addAction("Quit LIMO", self.exit_application)
        self.tray_icon.setContextMenu(self.tray_menu)
        self.tray_icon.activated.connect(self.on_tray_icon_activated)
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray_icon.show()

    def tray_available(self):
        return self.tray_icon.isVisible() and QSystemTrayIcon.isSystemTrayAvailable()

    def on_tray_icon_activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.restore_from_tray()

    def restore_from_tray(self):
        if not self.closing:
            if self.isMinimized():
                self.showNormal()
            else:
                self.show()
            self.raise_()
            self.activateWindow()

    def exit_application(self):
        self.quit_requested = True
        self.close()

    def apply_update(self, installer):
        self.update_installer = installer
        self.exit_application()

    def finish_update_check(self):
        if self.closing:
            self.close()

    def closeEvent(self, event):
        if not self.closing and self.isVisible() and not self.isMinimized():
            try:
                self.db.set_settings({
                    "window_geometry": bytes(self.saveGeometry().toHex()).decode("ascii"),
                    "face_panel_visible": str(int(self.face_panel_button.isChecked())),
                })
            except sqlite3.Error:
                logger.exception("Could not save window layout")
        if not self.quit_requested and not self.closing and self.close_to_tray and self.tray_available():
            event.ignore()
            self.hide()
            if not self.tray_tip_shown:
                self.tray_tip_shown = True
                self.tray_icon.showMessage("LIMO is still running", "Use the tray icon to reopen or quit LIMO.")
            return
        self.closing = True
        if self.gallery_thread is not None:
            self.gallery_thread.requestInterruption()
        self.auto_sync_timer.stop()
        self.live_refresh_timer.stop()
        if self.index_thread is not None:
            self.index_thread.stop()
            self.sync_status_label.setText("Saving scan progress before quitting...")
        if self.thumbnail_thread is not None:
            self.thumbnail_thread.requestInterruption()
        if self.face_box_thread is not None:
            self.face_box_thread.requestInterruption()
        self.updates.cancel()
        if (self.index_thread is not None or self.gallery_thread is not None
                or self.thumbnail_thread is not None or self.face_box_thread is not None or self.updates.busy):
            event.ignore()
            return
        if self.face_box_helper is not None:
            self.face_box_helper.shutdown(wait=False, cancel_futures=True)
            self.face_box_helper = None
        if self.update_installer is not None:
            installer = self.update_installer
            self.update_installer = None
            try:
                launch_installer(installer)
            except (OSError, ValueError) as exc:
                logger.exception("Could not launch the LIMO update")
                self.closing = False
                self.quit_requested = False
                self.configure_auto_sync()
                self.set_scan_controls_visible(False)
                self.update_library_controls()
                self.refresh_index_view()
                event.ignore()
                QMessageBox.warning(self, "Could not start the LIMO update", str(exc))
                return
        self.tray_icon.hide()
        event.accept()
        if self.quit_requested or not QApplication.instance().quitOnLastWindowClosed():
            QTimer.singleShot(0, QApplication.instance().quit)

    def configure_auto_sync(self):
        if self.scan_minutes:
            self.auto_sync_timer.start(self.scan_minutes * 60_000)
        else:
            self.auto_sync_timer.stop()

    def update_library_controls(self):
        directory = self.selected_directory
        self.library_path.setText(directory or "Choose a folder to add photos.")
        self.library_path.setToolTip(directory)
        self.scan_now_button.setEnabled(bool(directory) and self.index_thread is None)
        self.scan_action.setEnabled(self.scan_now_button.isEnabled())
        self.report_button.setEnabled(bool(directory))
        self.report_action.setEnabled(bool(directory))
        self.btn_view_disk.setEnabled(bool(directory))
        if directory:
            report = self.db.get_scan_report(path_key(directory))
            count = len(self.db.get_scan_issues(path_key(directory)))
            self.report_button.setText(f"Scan Report ({count:,})" if count else "Scan Report")
            text = report_summary(report) if report else "Ready to scan"
            self.scan_status_label.setText(text)
            self.scan_status_label.setToolTip(text)
        else:
            self.report_button.setText("Scan Report")
            self.scan_status_label.clear()
            self.scan_status_label.setToolTip("")

    def show_scan_report(self):
        if not self.selected_directory:
            return
        directory = self.selected_directory
        key = path_key(directory)
        if not self.isVisible():
            self.restore_from_tray()
        dialog = ScanReportDialog(self, directory, self.db.get_scan_report(key),
                                  self.db.get_scan_issues(key), self.index_thread is not None)
        dialog.exec()
        if dialog.retry_requested and directory == self.selected_directory:
            self.start_indexing(retry_issues=True)

    def show_settings(self):
        if not self.isVisible():
            self.restore_from_tray()
        try:
            startup_enabled = self.startup.enabled()
            startup_available = self.startup.available
        except OSError as exc:
            logger.warning("Could not read startup preference: %s", exc)
            startup_enabled = startup_available = False
        dialog = SettingsDialog(
            self, close_to_tray=self.close_to_tray, scan_minutes=self.scan_minutes,
            startup_enabled=startup_enabled, startup_available=startup_available,
            data_directory=Path(self.db.db_path).resolve().parent,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        close_to_tray = dialog.close_to_tray.isChecked()
        minutes = dialog.scan_interval.currentData()
        startup_changed = startup_available and dialog.startup.isChecked() != startup_enabled
        try:
            if startup_changed:
                self.startup.set_enabled(dialog.startup.isChecked())
            self.db.set_settings({"close_to_tray": str(int(close_to_tray)), "scan_minutes": str(minutes)})
        except (OSError, sqlite3.Error) as exc:
            if startup_changed:
                try:
                    self.startup.set_enabled(startup_enabled)
                except OSError:
                    logger.exception("Could not restore the earlier startup preference")
            QMessageBox.warning(self, "Could not save settings", str(exc))
            return
        self.close_to_tray = close_to_tray
        self.scan_minutes = minutes
        self.configure_auto_sync()

    def browse_directory(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Select Media Folder to Scan", self.selected_directory
        )
        if not directory:
            return
        try:
            self.db.set_selected_directory(directory)
        except Exception as exc:
            logger.exception("Could not save the library folder")
            QMessageBox.warning(self, "Could not save library folder", str(exc))
            return
        self.selected_directory = directory
        self.browse_folder = directory
        self.update_library_controls()
        self.set_disk_view_mode()
        self.start_indexing(replace_current=True)

    def trigger_auto_sync(self):
        if self.selected_directory and self.index_thread is None and not self.closing:
            self.start_indexing()

    def start_indexing(self, *, retry_issues=False, replace_current=False):
        if not self.selected_directory or self.closing:
            return
        if self.index_thread is not None:
            if replace_current:
                self.pending_folder_scan = True
                self.index_thread.stop()
            return
        self.pending_folder_scan = False
        self.scan_refresh_count = 0
        self.last_scan_progress = None
        self.scan_counts_label.clear()
        self.set_scan_controls_visible(True)
        self.progress_bar.setRange(0, 0)
        self.btn_pause_sync.setText("Pause")
        self.btn_pause_sync.setEnabled(True)
        self.btn_cancel_sync.setEnabled(True)
        self.sync_status_label.setText("Retrying failed items..." if retry_issues else "Checking the library...")
        self.scan_now_button.setEnabled(False)
        self.scan_action.setEnabled(False)

        self.index_thread = IndexThread(self.selected_directory, self.db, self, retry_issues=retry_issues)
        self.index_thread.progress.connect(self.on_index_step)
        self.index_thread.finished.connect(self.on_index_finished)
        self.index_thread.start()

    def toggle_pause_sync(self):
        if self.index_thread is None:
            return
        paused = not self.index_thread.paused
        self.index_thread.set_paused(paused)
        self.btn_pause_sync.setText("Resume" if paused else "Pause")
        if paused:
            if self.progress_bar.maximum() == 0:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(0)
                self.progress_bar.setFormat("Paused")
            self.sync_status_label.setText("Scan paused. Completed work is saved.")
        elif self.last_scan_progress:
            self.on_index_step(*self.last_scan_progress)
        else:
            self.progress_bar.setRange(0, 0)
            self.sync_status_label.setText("Discovering photos...")

    def cancel_sync(self):
        self.pending_folder_scan = False
        if self.index_thread is not None:
            self.btn_pause_sync.setEnabled(False)
            self.btn_cancel_sync.setEnabled(False)
            self.index_thread.stop()
            if self.progress_bar.maximum() == 0:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(0)
                self.progress_bar.setFormat("Stopping")
            self.sync_status_label.setText("Stopping the scan...")

    def show_user_guide_dialog(self):
        dialog = UserGuideDialog(self)
        dialog.exec()

    def review_duplicates(self):
        folder = (self.browse_folder if self.view_mode == "browse" else self.current_folder) or self.selected_directory
        if folder and os.path.isdir(folder):
            DuplicateReview(self, folder).exec()
        else:
            QMessageBox.information(self, "Find Duplicates", "Choose an available library folder first.")

    def show_about_dialog(self):
        dialog = AboutDialog(self)
        dialog.exec()

    def on_index_step(self, processed, updated, unchanged, failed, changed, previews, discovered, total):
        self.last_scan_progress = (processed, updated, unchanged, failed, changed, previews, discovered, total)
        if self.closing or self.index_thread is None or self.index_thread.paused:
            return
        if self.btn_cancel_sync.isEnabled():
            if total < 0:
                self.progress_bar.setRange(0, 0)
                self.sync_status_label.setText(f"Discovering photos... {discovered:,} found")
            else:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setFormat("%p%")
                self.progress_bar.setValue(min(100, int(processed * 100 / total)) if total else 100)
                self.sync_status_label.setText(f"{processed:,} of {total:,} checked")
                self.scan_counts_label.setText(
                    f"{updated:,} indexed  /  {unchanged:,} unchanged  /  {failed:,} failed"
                )
                self.progress_bar.setToolTip(f"{unchanged:,} unchanged; {previews:,} new previews")
        if changed != self.scan_refresh_count:
            self.scan_refresh_count = changed
            if not self.live_refresh_timer.isActive():
                self.live_refresh_timer.start(1000)

    def refresh_index_view(self):
        if not self.selected_files and not self.closing and self.view_mode != "browse":
            self.request_gallery(preserve_scroll=True, background=True)

    def on_index_finished(self):
        worker = self.index_thread
        self.index_thread = None
        worker.deleteLater()
        self.live_refresh_timer.stop()
        if self.closing:
            self.close()
            return
        if self.pending_folder_scan:
            self.start_indexing()
            return
        self.set_scan_controls_visible(False)
        self.update_library_controls()
        if worker.error and self.isVisible():
            self.scan_status_label.setText("Scan stopped. Open Scan Report for details.")
        elif (not self.isVisible() and self.tray_available() and worker.summary
              and (worker.summary.failed or worker.summary.incomplete)):
            self.tray_icon.showMessage("LIMO scan finished", "Open Scan Report to review scan issues.")
        self.refresh_index_view()

    def clear_index_data(self):
        if self.index_thread is not None:
            QMessageBox.information(self, "Scan in progress", "Stop the current scan before clearing the library.")
            return
        reply = QMessageBox.question(
            self,
            "Clear Cache Data",
            "Clear indexed photos, category overrides, saved people, face feedback, favorites, and saved views?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.db.clear_cache()
            self.favorite_paths.clear()
            self.library_filters = LibraryFilters()
            self.db.set_selected_directory("")
            self.selected_directory = ""
            self.browse_folder = ""
            self.btn_view_library.setChecked(True)
            self.set_library_view_mode()
            self.update_library_controls()
            CategoryClassifier.train_model(self.db)
            self.clear_reference_image()
            self.refresh_people()
            self.clear_grid()
            self.status_label.setText("Cache database cleared.")
            QMessageBox.information(self, "Cache Cleared", "The database has been reset successfully.")

    def select_reference_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Reference Face Photo", "", file_dialog_filter()
        )
        if file_path:
            self.load_reference_image(file_path)

    def load_reference_image(self, file_path):
        if not os.path.exists(file_path):
            return

        self.status_label.setText("Extracting face encoding...")
        img_bgr, _, _ = load_and_downscale_image(file_path, max_edge=1024)
        if img_bgr is None:
            self.status_label.setText("Could not load reference image.")
            return

        face_locations, encodings = extract_faces_and_embeddings(img_bgr)

        if not encodings:
            self.status_label.setText("No face detected in reference photo.")
            QMessageBox.warning(self, "No Face Found", "Could not detect any face in the reference photo.")
            return

        previews = face_previews(img_bgr, face_locations)
        selected = choose_face(self, previews)
        if selected is None:
            self.status_label.setText("Face selection canceled.")
            return
        reference = file_path if selected == 0 else f"face:{selected}:{file_path}"
        self.set_face_reference(reference, encodings[selected], previews[selected])
        self.status_label.setText("Reference face loaded.")

    def set_face_reference(self, reference, embedding, preview, person_id=None, *, preserve_scroll=False):
        self.ref_file_path = reference
        self.ref_embedding = embedding
        self.ref_preview = preview
        self.active_person_id = person_id
        with QSignalBlocker(self.people_combo):
            self.people_combo.setCurrentIndex(max(0, self.people_combo.findData(person_id)))
        self.manage_person.setEnabled(person_id is not None)
        self.save_person_button.setEnabled(person_id is None)
        self.face_panel_button.setChecked(True)
        self.btn_clear_face.setEnabled(True)
        self.btn_review_faces.setEnabled(True)
        self.apply_learned_tolerance(new_reference=True)
        pixmap = QPixmap()
        pixmap.loadFromData(preview)
        scaled = pixmap.scaled(
            self.drop_zone.width() - 8,
            self.drop_zone.height() - 8,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.drop_zone.setPixmap(scaled)
        self.selected_files.clear()
        self.update_gallery_selection()
        if not preserve_scroll:
            self.set_gallery_rows([])
        if self.view_mode == "browse":
            self.btn_view_library.setChecked(True)
            self.set_library_view_mode()
        else:
            self.request_gallery(preserve_scroll=preserve_scroll)

    def refresh_people(self):
        with QSignalBlocker(self.people_combo):
            self.people_combo.clear()
            self.people_combo.addItem("Saved people")
            for row in self.db.list_people():
                self.people_combo.addItem(row["name"], row["person_id"])
            self.people_combo.setCurrentIndex(max(0, self.people_combo.findData(self.active_person_id)))

    def on_person_selected(self, index):
        person_id = self.people_combo.itemData(index)
        if person_id is None:
            if self.active_person_id is not None:
                self.clear_reference_image()
            return
        person = self.db.get_person(person_id)
        if person is not None:
            self.set_face_reference(self.db.person_reference(person_id), person["embedding"],
                                    person["thumbnail"], person_id)
            self.status_label.setText(f"Finding photos of {person['name']}.")

    def save_person(self):
        if self.ref_preview is None or self.active_person_id is not None:
            return
        name, accepted = QInputDialog.getText(self, "Save Person", "Name")
        if not accepted:
            return
        try:
            person_id = self.db.save_person(name, self.ref_embedding, self.ref_preview, self.ref_file_path)
        except (ValueError, sqlite3.Error) as exc:
            self.show_person_error(exc)
            return
        self.active_person_id = person_id
        self.refresh_people()
        self.set_face_reference(self.db.person_reference(person_id), self.ref_embedding,
                                self.ref_preview, person_id, preserve_scroll=True)
        self.status_label.setText(f"Saved {name.strip()} in People.")

    def rename_person(self):
        person_id = self.active_person_id
        if person_id is None:
            return
        name, accepted = QInputDialog.getText(self, "Rename Person", "Name", text=self.people_combo.currentText())
        if accepted:
            try:
                self.db.rename_person(person_id, name)
            except (ValueError, sqlite3.Error) as exc:
                self.show_person_error(exc)
            else:
                self.refresh_people()

    def remove_person(self):
        person_id = self.active_person_id
        if person_id is None:
            return
        reply = QMessageBox.question(self, "Remove Person", "Remove this saved person and their match feedback?")
        if reply == QMessageBox.StandardButton.Yes:
            try:
                self.db.delete_person(person_id)
            except sqlite3.Error as exc:
                self.show_person_error(exc)
                return
            self.clear_reference_image()
            self.refresh_people()

    def show_person_error(self, exc):
        if isinstance(exc, sqlite3.IntegrityError):
            message = "That name is already in People. Enter a different name."
        elif isinstance(exc, ValueError):
            message = str(exc)
        else:
            logger.warning("Could not update People: %s", exc)
            message = "Could not save the change to the local library. Try again."
        QMessageBox.warning(self, "People", message)

    def clear_reference_image(self):
        self.ref_file_path = None
        self.ref_embedding = None
        self.ref_preview = None
        self.active_person_id = None
        with QSignalBlocker(self.people_combo):
            self.people_combo.setCurrentIndex(0)
        self.manage_person.setEnabled(False)
        self.save_person_button.setEnabled(False)
        self.btn_clear_face.setEnabled(False)
        self.btn_review_faces.setEnabled(False)
        self.apply_learned_tolerance(new_reference=True)
        self.drop_zone.setPixmap(QPixmap())
        self.drop_zone.setText("Drag & Drop Reference Face Image Here\nor Click to Browse")
        self.status_label.setText("Face search cleared.")
        self.trigger_search()

    def show_tolerance(self, tolerance):
        self.lbl_tolerance.setText(f"Matching: {matching_word(tolerance)}")
        tip = (f"How alike a face must be to count as a match (setting {tolerance:.2f}). Move left for fewer, "
               "closer matches, or right to include more possible matches.")
        self.lbl_tolerance.setToolTip(tip)
        self.slider_tolerance.setToolTip(tip)

    def on_tolerance_changed(self, value):
        tolerance = value / 100.0
        self.show_tolerance(tolerance)
        self.tolerance_is_learned = False
        self.tolerance_is_manual = True  # keep the user's value until the person changes
        if self.ref_embedding is not None:
            self.trigger_search()

    def set_tolerance_quietly(self, tolerance):
        with QSignalBlocker(self.slider_tolerance):
            self.slider_tolerance.setValue(round(tolerance * 100))
        self.show_tolerance(tolerance)

    def use_suggested_tolerance(self):
        if self.suggested_tolerance is None:
            return
        self.tolerance_is_manual = False
        self.apply_learned_tolerance()
        self.trigger_search()

    def apply_learned_tolerance(self, *, new_reference=False):
        """Use the tolerance learned from this person's answers, unless the user has set one for them."""
        if new_reference:
            self.tolerance_is_manual = False
        self.suggested_tolerance = None
        self.btn_use_suggested.hide()
        if self.ref_embedding is None:
            if self.tolerance_is_learned:
                self.set_tolerance_quietly(DEFAULT_TOLERANCE)
            self.tolerance_is_learned = False
            self.lbl_tolerance_hint.setText("")
            return
        feedback = self.db.get_feedback_for_reference(self.ref_file_path)
        learned = learned_tolerance(self.ref_embedding, self.db.get_answered_faces(self.ref_file_path), feedback)
        if learned is None:
            if self.tolerance_is_learned:
                self.set_tolerance_quietly(DEFAULT_TOLERANCE)
                self.tolerance_is_learned = False
            self.lbl_tolerance_hint.setText(
                "Answer a few matches, both yes and no, and LIMO will tune matching for this person.")
            return
        answers = plural(len(feedback), 'answer')
        if self.tolerance_is_manual:
            if round(learned * 100) == self.slider_tolerance.value():
                self.lbl_tolerance_hint.setText(f"Your setting matches your {answers}.")
            else:
                self.suggested_tolerance = learned
                self.lbl_tolerance_hint.setText(
                    f"Your {answers} suggest {matching_word(learned).lower()} matching for this person.")
                self.btn_use_suggested.show()
            return
        self.set_tolerance_quietly(learned)
        self.tolerance_is_learned = True
        self.lbl_tolerance_hint.setText(f"Tuned for this person from your {answers}.")

    def record_face_answer(self, embedding_id, is_match):
        self.db.add_face_feedback(self.ref_file_path, embedding_id, is_match)

    def review_uncertain_matches(self):
        if self.ref_embedding is None:
            return
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            feedback = self.db.get_feedback_for_reference(self.ref_file_path)
            tolerance = self.slider_tolerance.value() / 100.0
            # earlier answers that look like mistakes come first, then the most uncertain matches
            candidates = doubtful_answers(
                self.ref_embedding, self.db.get_answered_faces(self.ref_file_path), feedback, tolerance)[:10]
            candidates += review_candidates(
                self.ref_embedding, self.db.get_all_embeddings(include_thumbnails=False), feedback, tolerance)
        finally:
            QGuiApplication.restoreOverrideCursor()
        if not candidates:
            QMessageBox.information(self, "Review matches",
                                    "LIMO is fairly sure about every match at this setting. Nothing to ask right now.")
            return
        reference = self.ref_file_path
        def take_back(embedding_id, previous):
            if previous is None:
                self.db.remove_face_feedback(reference, embedding_id)
            else:
                self.db.add_face_feedback(reference, embedding_id, previous)

        dialog = FaceReviewDialog(self.ref_preview, candidates, self.record_face_answer, take_back, self)
        dialog.exec()
        if dialog.history:
            self.apply_learned_tolerance()
            self.status_label.setText(f"Saved {plural(dialog.answered, 'answer')}. The search now uses them.")
            self.request_gallery(preserve_scroll=True)

    def forget_match_answers(self):
        if self.ref_file_path is None:
            return
        reply = QMessageBox.question(self, "Forget match answers",
                                     "Forget every yes and no you gave about this person's matches?")
        if reply != QMessageBox.StandardButton.Yes:
            return
        removed = self.db.clear_face_feedback(self.ref_file_path)
        self.apply_learned_tolerance()
        self.status_label.setText(f"Forgot {plural(removed, 'answer')}.")
        self.request_gallery(preserve_scroll=True)

    def trigger_search(self):
        self.selected_files.clear()
        self.update_gallery_selection()
        self.request_gallery()

    def request_gallery(self, *, preserve_scroll=False, background=False):
        if self.closing or (background and self.gallery_thread is not None):
            return
        request = (
            self.selected_category, self.view_mode == "folder",
            self.current_folder if self.view_mode == "folder" else None,
            self.combo_sort.currentIndex(), None, self.ref_embedding,
            self.ref_file_path, self.slider_tolerance.value() / 100.0, self.filename_filter.text().strip(),
            self.browse_folder if self.view_mode == "browse" else None,
            self.library_filters,
            self.combo_file_type.currentData() or (),
        )
        self.pending_gallery = (request, preserve_scroll, background)
        if self.gallery_thread is None:
            self.start_gallery_query()
        elif self.gallery_thread.request[10].by_month and not background:
            self.gallery_thread.requestInterruption()

    def start_gallery_query(self):
        request, self.gallery_query_preserve, self.gallery_query_background = self.pending_gallery
        self.pending_gallery = None
        if not self.gallery_query_background:
            self.lbl_grid_loading.setText("Loading...")
            self.lbl_grid_loading.show()
        self.gallery_thread = GalleryThread(self.db, request, self)
        self.gallery_thread.month_progress.connect(self.show_capture_progress)
        self.gallery_thread.finished.connect(self.on_gallery_finished)
        self.gallery_thread.start()

    def show_capture_progress(self, checked, total):
        if self.gallery_thread is self.sender() and not self.gallery_query_background and self.pending_gallery is None:
            self.lbl_grid_loading.setText(f"Reading capture dates · {checked:,} of {total:,}")

    def on_gallery_finished(self):
        worker = self.gallery_thread
        self.gallery_thread = None
        worker.deleteLater()
        if self.closing:
            self.close()
            return
        if self.pending_gallery is not None:
            self.start_gallery_query()
            return

        self.lbl_grid_loading.hide()
        page = worker.page
        if page is None:
            self.set_gallery_rows([])
            self.gallery_items = []
            self.gallery_count_label.clear()
            self.scroll_area.hide()
            self.empty_label.setText("Could not open this folder." if worker.request[9]
                                     else "Could not load the library.")
            self.empty_label.show()
            return
        if self.gallery_query_background and (self.selected_files or self.gallery_items == page.items):
            return

        self.gallery_total = page.total
        self.gallery_items = page.items
        self.gallery_disk_view = page.disk_view
        self.gallery_folder_view = page.folder_view
        self.gallery_month_view = page.month_view
        reference = worker.request[5] is not None and not page.disk_view
        count_label = ("items" if page.disk_view else "months" if page.month_view else "folders" if page.folder_view else
                       "matches" if reference else "photos")
        self.gallery_count_label.setText(f"{page.total:,} {count_label}")

        show_up = worker.request[2] is not None or (not page.disk_view and worker.request[10].month is not None)
        show_empty = not page.total and not show_up
        if show_empty:
            if page.disk_view:
                message = "No photos or subfolders match this view."
            elif not self.selected_directory and not reference:
                message = "Choose a folder to start your photo library."
            elif reference:
                message = "No matches yet. Try another reference photo or adjust the filters."
            elif worker.request[8] or worker.request[11] or self.selected_category != "All" or self.library_filters.favorites:
                message = "No photos match these filters."
            elif self.index_thread is not None:
                message = "Checking the folder. Previews will appear as photos are found."
            else:
                message = "No photos to display in this view."
            self.empty_label.setText(message)

        scroll = self.scroll_area.verticalScrollBar().value() if self.gallery_query_preserve else 0
        self.gallery_row_height = (247 if reference and not page.folder_view else 222) + self.gallery_tile_width - 160
        self.set_gallery_rows([None, *page.items] if show_up else page.items, keep=self.gallery_query_preserve)
        self.empty_label.setVisible(show_empty)
        self.scroll_area.setVisible(not show_empty)
        self.update_gallery_height()
        self.scroll_area.verticalScrollBar().setValue(scroll)
        self.schedule_viewport_update()

    def set_gallery_rows(self, rows, *, keep=False):
        """Show new gallery rows. With keep, unchanged rows keep their tiles and thumbnails.

        Keeping matters while a scan runs: the library reloads about once a second, and rebuilding
        every tile and reloading every thumbnail each time made scrolling stutter.
        """
        old_rows, old_tiles, old_cache = self.gallery_rows, dict(self.gallery_tiles), list(self.thumbnail_cache.items())
        self.gallery_tiles.clear()
        self.thumbnail_cache.clear()
        positions = {}
        if keep:
            for index, item in enumerate(rows):
                positions.setdefault(gallery_row_key(item), index)

        def new_index(old_index):
            if not keep or old_index >= len(old_rows):
                return None
            index = positions.get(gallery_row_key(old_rows[old_index]))
            return index if index is not None and same_gallery_row(old_rows[old_index], rows[index]) else None

        def current(tile):  # state a tile shows that is not part of its row
            return not isinstance(tile, ImageTile) or (
                tile.favorite == (tile.file_path in self.favorite_paths)
                and tile.is_selected == (tile.file_path in self.selected_files))

        for old_index, tile in old_tiles.items():
            index = new_index(old_index)
            if index is not None and index not in self.gallery_tiles and current(tile):
                self.gallery_tiles[index] = tile
            else:
                tile.hide()
                tile.deleteLater()
        for old_index, thumbnail in old_cache:
            index = new_index(old_index)
            if index is not None:
                self.thumbnail_cache[index] = thumbnail
        self.gallery_rows = rows
        self.thumbnail_generation += 1
        if self.thumbnail_thread is not None:
            self.thumbnail_thread.requestInterruption()
        if self.face_box_thread is not None:
            self.face_box_thread.requestInterruption()

    def on_face_box_found(self, generation, embedding_id, box):
        if self.closing or generation != self.thumbnail_generation:
            return
        for index, item in enumerate(self.gallery_rows):
            if isinstance(item, dict) and item.get("embedding_id") == embedding_id:
                item["face_box"] = box or False  # False: looked up, nothing to mark
                tile = self.gallery_tiles.get(index)
                if isinstance(tile, ImageTile) and box:
                    tile.set_face_box(box)

    def on_face_boxes_finished(self):
        worker = self.face_box_thread
        self.face_box_thread = None
        worker.deleteLater()
        if self.closing:
            self.close()
        else:
            self.schedule_viewport_update()

    def on_thumbnail_loaded(self, generation, index, thumbnail):
        if self.closing or generation != self.thumbnail_generation:
            return
        self.thumbnail_cache[index] = thumbnail
        limit = max(160, len(self.gallery_tiles) * 3)
        while len(self.thumbnail_cache) > limit:
            self.thumbnail_cache.popitem(last=False)
        tile = self.gallery_tiles.get(index)
        if isinstance(tile, ImageTile):
            if thumbnail:
                tile.set_thumbnail(thumbnail)
            else:
                tile.img_label.setText("Preview unavailable")

    def on_thumbnails_finished(self):
        worker = self.thumbnail_thread
        self.thumbnail_thread = None
        worker.deleteLater()
        if self.closing:
            self.close()
        else:
            self.schedule_viewport_update()

    def open_photo_viewer(self, path):
        paths = list(dict.fromkeys(
            item["absolute_path"] for item in self.gallery_items
            if isinstance(item, dict) and not item.get("is_folder")
        ))
        if path not in paths:
            return
        viewer = PhotoViewer(self, paths, path)
        viewer.exec()
        viewed_path = paths[viewer.index]
        if viewed_path == path or self.closing:
            return
        for index, item in enumerate(self.gallery_rows):
            if isinstance(item, dict) and item["absolute_path"] == viewed_path:
                row = index // self.gallery_columns()
                bar = self.scroll_area.verticalScrollBar()
                top = row * self.gallery_row_height
                if not bar.value() <= top < bar.value() + self.scroll_area.viewport().height():
                    bar.setValue(top)
                break

    def on_feedback_received(self, file_path, embedding_id, is_match):
        if not self.ref_file_path:
            return
            
        self.record_face_answer(embedding_id, is_match)
        self.apply_learned_tolerance()
        action = "confirmed as a match 👍" if is_match == 1 else "rejected as a match 👎"
        self.status_label.setText(f"Face {action}. The search now uses your answer.")
        self.selected_files.clear()
        self.update_gallery_selection()
        self.request_gallery(preserve_scroll=True)

    def on_wrong_face(self, file_path, embedding_id):
        """The marked face is not the person: let the user pick the right face in the photo, if any."""
        if not self.ref_file_path:
            return
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            image, _, _ = load_and_downscale_image(file_path, max_edge=1024)
            locations, encodings = extract_faces_and_embeddings(image) if image is not None else ([], [])
            stored = self.db.get_faces_in_photo(file_path)
        finally:
            QGuiApplication.restoreOverrideCursor()
        if image is None:
            QMessageBox.warning(self, "Wrong face", "This photo could not be opened. Check that its drive is connected.")
            return
        # indexing analysed the same image, so each face found now matches a stored face almost exactly
        ids = []
        for encoding in encodings:
            distances = [float(np.linalg.norm(np.asarray(encoding) - face["embedding"])) for face in stored]
            nearest = int(np.argmin(distances)) if distances else -1
            ids.append(stored[nearest]["embedding_id"] if nearest >= 0 and distances[nearest] < SAME_FACE_DISTANCE else None)
        marked = ids.index(embedding_id) if embedding_id in ids else None
        others = [index for index, face_id in enumerate(ids) if face_id is not None and index != marked]
        if not others:
            reply = QMessageBox.question(
                self, "Wrong face",
                "LIMO found no other face in this photo, so it can't be taught the right one here. "
                "The person's face may be turned or too small for LIMO to find.\n\n"
                "Mark the face shown as not the person?")
            if reply == QMessageBox.StandardButton.Yes:
                self.answer_faces({embedding_id: 0}, "Marked as not the person.")
            return
        choice = pick_right_face(self, face_previews(image, locations), marked)
        if choice is None:
            return
        if choice == NOT_IN_PHOTO or ids[choice] is None:
            self.answer_faces({embedding_id: 0}, "Marked as not the person.")
        elif ids[choice] == embedding_id:
            self.answer_faces({embedding_id: 1}, "Confirmed the marked face.")
        else:
            height, width = image.shape[:2]
            top, right, bottom, left = locations[choice]
            self.db.set_face_boxes({ids[choice]: (top / height, right / width, bottom / height, left / width)})
            self.answer_faces({embedding_id: 0, ids[choice]: 1}, "Confirmed the right face and rejected the other.")

    def on_selection_answered(self, file_path, is_match):
        """Answer for every selected face-search result at once, or for this one if it isn't selected."""
        if not self.ref_file_path:
            return
        targets = self.selected_files if file_path in self.selected_files else {file_path}
        answers = {item["embedding_id"]: is_match for item in self.gallery_items
                   if isinstance(item, dict) and item.get("embedding_id") is not None
                   and item["absolute_path"] in targets}
        if answers:
            who = "the person" if is_match else "not the person"
            self.answer_faces(answers, f"Marked {plural(len(answers), 'photo')} as {who}.")

    def answer_faces(self, answers, message):
        for face_id, is_match in answers.items():
            self.record_face_answer(face_id, is_match)
        self.apply_learned_tolerance()
        self.status_label.setText(message)
        self.selected_files.clear()
        self.update_gallery_selection()
        self.request_gallery(preserve_scroll=True)

    def on_answer_cleared(self, file_path, embedding_id):
        if not self.ref_file_path:
            return
        self.db.remove_face_feedback(self.ref_file_path, embedding_id)
        self.apply_learned_tolerance()
        self.status_label.setText("Answer forgotten. The search no longer uses it.")
        self.selected_files.clear()
        self.update_gallery_selection()
        self.request_gallery(preserve_scroll=True)

    def on_category_changed_manually(self, file_path, new_category):
        targets = list(self.selected_files)
        if not targets or file_path not in self.selected_files:
            targets = [file_path]
            
        for path in targets:
            self.db.update_media_category(path, new_category)
            
        CategoryClassifier.train_model(self.db)
        self.selected_files.clear()
        self.update_gallery_selection()
        self.status_label.setText(f"Moved {plural(len(targets), 'photo')} to {new_category}. "
                                  "LIMO will sort similar photos the same way.")
        self.request_gallery(preserve_scroll=True)

    def on_tile_selection_changed(self, file_path, is_selected):
        if is_selected:
            self.selected_files.add(file_path)
        else:
            self.selected_files.discard(file_path)
            
        self.update_gallery_selection(file_path if is_selected else None)

    def update_gallery_selection(self, inspected=None):
        count = len(self.selected_files)
        self.selection_count.setText(f"· {count:,} selected" if count else "")
        self.compare_button.setEnabled(count == 2)
        if inspected is None:
            previous = self.gallery_inspector.path
            inspected = previous if previous in self.selected_files else min(self.selected_files, default=None)
        if inspected != self.gallery_inspector.path:
            self.gallery_inspector.set_photo(inspected)

    def compare_selection(self):
        if not self.compare_button.isEnabled():
            return
        paths = [item["absolute_path"] for item in self.gallery_items
                 if isinstance(item, dict) and item["absolute_path"] in self.selected_files]
        if len(paths) == 2:
            PhotoCompare(self, paths).exec()

    def change_favorite(self, path, enabled):
        try:
            self.db.set_favorite(path, enabled)
        except sqlite3.Error:
            QMessageBox.warning(self, "Favorites", "Could not update Favorites. Try again.")
            return
        if enabled:
            self.favorite_paths.add(path)
        else:
            self.favorite_paths.discard(path)
        self.request_gallery(preserve_scroll=True)

    def on_tile_right_clicked(self, file_path):
        if file_path not in self.selected_files:
            self.select_single_file_for_menu(file_path)

    def select_single_file_for_menu(self, file_path):
        self.selected_files.clear()
        self.selected_files.add(file_path)
        self.update_gallery_selection(file_path)
        for tile in self.gallery_tiles.values():
            if isinstance(tile, ImageTile):
                tile.setSelected(tile.file_path == file_path)

    def clear_grid(self):
        for tile in self.gallery_tiles.values():
            tile.hide()
            tile.deleteLater()
        self.gallery_tiles.clear()

    def eventFilter(self, watched, event):
        if (hasattr(self, "scroll_area") and watched is self.scroll_area.viewport()
                and event.type() == QEvent.Type.Resize):
            self.schedule_viewport_update()
        return super().eventFilter(watched, event)

    def schedule_viewport_update(self):
        if not self.closing and not self.viewport_timer.isActive():
            self.viewport_timer.start(0)

    def gallery_columns(self):
        return max(1, (self.scroll_area.viewport().width() - 10) // (self.gallery_tile_width + 12))

    def resize_gallery_tiles(self, level):
        bar = self.scroll_area.verticalScrollBar()
        anchor = (bar.value() // self.gallery_row_height) * self.gallery_columns()
        width = 160 + 24 * level
        self.gallery_row_height += width - self.gallery_tile_width
        self.gallery_tile_width = width
        self.clear_grid()
        self.update_gallery_height()
        bar.setValue((anchor // self.gallery_columns()) * self.gallery_row_height)
        self.schedule_viewport_update()

    def update_gallery_height(self):
        columns = self.gallery_columns()
        rows = (len(self.gallery_rows) + columns - 1) // columns
        height = 10 + rows * self.gallery_row_height
        if self.grid_widget.minimumHeight() != height:
            self.grid_widget.setMinimumHeight(height)

    def render_visible_tiles(self):
        if self.closing or self.scroll_area.isHidden():
            return
        self.update_gallery_height()
        columns = self.gallery_columns()
        viewport = self.scroll_area.viewport()
        scroll = self.scroll_area.verticalScrollBar().value()
        top_row = max(0, (scroll - 5) // self.gallery_row_height - 1)
        end_row = (scroll + viewport.height()) // self.gallery_row_height + 2
        indices = range(top_row * columns, min(len(self.gallery_rows), end_row * columns))
        for index in self.gallery_tiles.keys() - set(indices):
            tile = self.gallery_tiles.pop(index)
            tile.hide()
            tile.deleteLater()

        requests = []
        box_requests = []
        for index in indices:
            if index not in self.gallery_tiles:
                self.gallery_tiles[index] = self.create_gallery_tile(index)
            tile = self.gallery_tiles[index]
            item = self.gallery_rows[index]
            if (isinstance(tile, ImageTile) and isinstance(item, dict) and "face_box" in item
                    and item["face_box"] is None and item.get("embedding_id") is not None):
                box_requests.append((item["embedding_id"], item["absolute_path"]))
            row, column = divmod(index, columns)
            tile.move(5 + column * (self.gallery_tile_width + 12), 5 + row * self.gallery_row_height)
            tile.show()
            if isinstance(tile, ImageTile):
                if index not in self.thumbnail_cache:
                    item = self.gallery_rows[index]
                    key = item["absolute_path"] if self.gallery_disk_view else item["file_id"]
                    requests.append((index, key))
                else:
                    self.thumbnail_cache.move_to_end(index)
        if requests and self.thumbnail_thread is None:
            self.thumbnail_thread = ThumbnailThread(
                self.db, self.thumbnail_generation, requests, self.gallery_disk_view, self
            )
            self.thumbnail_thread.loaded.connect(self.on_thumbnail_loaded)
            self.thumbnail_thread.finished.connect(self.on_thumbnails_finished)
            self.thumbnail_thread.start()
        if box_requests and self.face_box_thread is None and not self.closing:
            if self.face_box_helper is None:
                self.face_box_helper = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            self.face_box_thread = FaceBoxThread(
                self.db, self.thumbnail_generation, box_requests, self.face_box_helper, self)
            self.face_box_thread.found.connect(self.on_face_box_found)
            self.face_box_thread.finished.connect(self.on_face_boxes_finished)
            self.face_box_thread.start()

    def create_gallery_tile(self, index):
        item = self.gallery_rows[index]
        if item is None:
            tile = UpFolderTile(self.grid_widget)
            if self.library_filters.month is not None:
                tile.doubleClicked.connect(lambda: self.open_capture_month(None))
            else:
                tile.doubleClicked.connect(self.exit_folder)
            return tile
        if self.gallery_month_view:
            month, count = item
            tile = FolderTile(month, self.month_label(month), count, parent=self.grid_widget)
            tile.doubleClicked.connect(self.open_capture_month)
            return tile
        if self.gallery_folder_view:
            path, count = item
            tile = FolderTile(path, os.path.basename(path) or path, count, parent=self.grid_widget)
            tile.doubleClicked.connect(self.enter_folder)
            return tile
        path = item["absolute_path"]
        if item.get("is_folder"):
            tile = FolderTile(path, item["file_name"], None, parent=self.grid_widget)
            tile.doubleClicked.connect(self.enter_disk_folder)
            return tile
        tile = ImageTile(
            file_path=path, name=item["file_name"],
            category="Face analysis pending" if item.get("face_pending") else item["category_label"],
            thumbnail_blob=self.thumbnail_cache.get(index),
            distance=item.get("distance"), embedding_id=item.get("embedding_id"),
            is_selected=path in self.selected_files, parent=self.grid_widget, disk_only=self.gallery_disk_view,
            width=self.gallery_tile_width, favorite=path in self.favorite_paths,
            face_box=item.get("face_box") or None, answer=item.get("answer"),
        )
        if index not in self.thumbnail_cache:
            tile.img_label.setText("Loading preview...")
        tile.doubleClicked.connect(self.open_photo_viewer)
        tile.selectionChanged.connect(self.on_tile_selection_changed)
        tile.rightClicked.connect(self.on_tile_right_clicked)
        tile.favoriteClicked.connect(self.change_favorite)
        if not self.gallery_disk_view:
            tile.feedbackClicked.connect(self.on_feedback_received)
            tile.answerCleared.connect(self.on_answer_cleared)
            tile.wrongFace.connect(self.on_wrong_face)
            tile.selectionAnswered.connect(self.on_selection_answered)
            tile.selection_count = lambda path=path: len(self.selected_files) if path in self.selected_files else 1
            tile.categoryChanged.connect(self.on_category_changed_manually)
        return tile
