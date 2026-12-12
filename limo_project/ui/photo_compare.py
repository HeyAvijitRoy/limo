"""Read-only comparison for two library or disk photos."""

from pathlib import Path

from PyQt6.QtCore import QPointF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)

from limo_project.ui.photo_viewer import read_photo_preview


class ComparePane(QGraphicsView):
    view_changed = pyqtSignal(float, QPointF)

    def __init__(self, path):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setAccessibleName(f"Compare preview for {Path(path).name}")
        self.setBackgroundBrush(QBrush(QColor("#111116")))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        image, error = read_photo_preview(path, max_edge=4096)
        if image.isNull():
            label = self.scene().addText(f"Preview unavailable\n{error}")
            label.setDefaultTextColor(QColor("white"))
        else:
            self.scene().addPixmap(QPixmap.fromImage(image))
        self.scene().setSceneRect(self.scene().itemsBoundingRect())
        self.zoom = 1.0

    def center_fraction(self):
        rect = self.sceneRect()
        center = self.mapToScene(self.viewport().rect().center())
        return QPointF(center.x() / rect.width(), center.y() / rect.height())

    def set_view(self, zoom, center):
        self.zoom = zoom
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.scale(zoom, zoom)
        rect = self.sceneRect()
        self.centerOn(center.x() * rect.width(), center.y() * rect.height())

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120
        if steps:
            zoom = min(8.0, max(1.0, self.zoom * 1.25 ** steps))
            self.set_view(zoom, self.center_fraction())
            self.view_changed.emit(self.zoom, self.center_fraction())
        event.accept()

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.view_changed.emit(self.zoom, self.center_fraction())

    def resizeEvent(self, event):
        center = self.center_fraction()
        super().resizeEvent(event)
        self.set_view(self.zoom, center)


class PhotoCompare(QDialog):
    def __init__(self, parent, paths):
        super().__init__(parent)
        self.setWindowTitle("Compare photos")
        self.resize(1080, 680)
        layout = QVBoxLayout(self)
        views = QHBoxLayout()
        self.panes = []
        for path in paths:
            column = QVBoxLayout()
            caption = QLabel(Path(path).name)
            caption.setTextFormat(Qt.TextFormat.PlainText)
            caption.setToolTip(path)
            column.addWidget(caption)
            pane = ComparePane(path)
            self.panes.append(pane)
            column.addWidget(pane, 1)
            views.addLayout(column, 1)
        layout.addLayout(views, 1)
        controls = QHBoxLayout()
        self.sync = QCheckBox("Sync zoom and pan")
        self.sync.setChecked(True)
        self.sync.toggled.connect(self.sync_left_view)
        controls.addWidget(self.sync)
        hint = QLabel("Scroll to zoom. Drag to move around.")
        controls.addWidget(hint, 1)
        fit = QPushButton("Fit both")
        fit.clicked.connect(self.fit_both)
        controls.addWidget(fit)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        controls.addWidget(close)
        layout.addLayout(controls)
        left, right = self.panes
        left.view_changed.connect(lambda zoom, center: self.sync_view(right, zoom, center))
        right.view_changed.connect(lambda zoom, center: self.sync_view(left, zoom, center))
        QTimer.singleShot(0, self.fit_both)

    def fit_both(self):
        for pane in self.panes:
            pane.set_view(1.0, QPointF(.5, .5))

    def sync_left_view(self, active):
        if active:
            left, right = self.panes
            right.set_view(left.zoom, left.center_fraction())

    def sync_view(self, target, zoom, center):
        if self.sync.isChecked():
            target.set_view(zoom, center)
