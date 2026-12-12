"""Browse potential duplicate photo groups and compare selected files."""

import logging

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QHeaderView, QHBoxLayout, QLabel, QProgressBar,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from limo_project.engine.duplicates import find_duplicates
from limo_project.ui.photo_compare import PhotoCompare

logger = logging.getLogger(__name__)


class DuplicateScan(QThread):
    progress = pyqtSignal(int, int)

    def __init__(self, parent, folder, similar):
        super().__init__(parent)
        self.folder = folder
        self.similar = similar
        self.report = None
        self.failed = False

    def run(self):
        try:
            self.report = find_duplicates(self.folder, self.similar, self.isInterruptionRequested, self.progress.emit)
        except Exception:
            logger.exception("Duplicate review scan failed")
            self.failed = True


class DuplicateReview(QDialog):
    def __init__(self, parent, folder):
        super().__init__(parent)
        self.folder = folder
        self.worker = None
        self.report = None
        self.close_pending = False
        self.setWindowTitle("Review duplicates")
        self.resize(790, 510)
        layout = QVBoxLayout(self)
        instructions = QLabel("Review copies in this folder and its subfolders. Select two rows to compare the photos.")
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        controls = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.setAccessibleName("Duplicate scan mode")
        self.mode.addItem("Exact copies", False)
        self.mode.addItem("Visually similar", True)
        controls.addWidget(self.mode)
        self.scan = QPushButton("Find Duplicates")
        self.scan.clicked.connect(self.start)
        controls.addWidget(self.scan)
        self.cancel = QPushButton("Stop Scan")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self.stop)
        controls.addWidget(self.cancel)
        controls.addStretch()
        layout.addLayout(controls)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.status = QLabel("Exact copies are checked by SHA-256. Visually similar matches should be reviewed by eye.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.groups = QComboBox()
        self.groups.setAccessibleName("Duplicate groups")
        self.groups.setEnabled(False)
        self.groups.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.groups.currentIndexChanged.connect(self.show_group)
        layout.addWidget(self.groups)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Photo path", "Size"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        layout.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.compare = QPushButton("Compare Selected")
        self.compare.setEnabled(False)
        self.compare.clicked.connect(self.compare_selected)
        self.table.itemSelectionChanged.connect(self.update_compare)
        buttons.addWidget(self.compare)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        buttons.addWidget(close)
        layout.addLayout(buttons)

    def start(self):
        self.report = None
        self.groups.clear()
        self.groups.setEnabled(False)
        self.table.setRowCount(0)
        self.mode.setEnabled(False)
        self.scan.setEnabled(False)
        self.cancel.setEnabled(True)
        self.status.setText("Looking for photos…")
        self.status.setToolTip("")
        self.progress.setRange(0, 0)
        self.progress.show()
        self.worker = DuplicateScan(self, self.folder, self.mode.currentData())
        self.worker.progress.connect(self.show_progress)
        self.worker.finished.connect(self.finished_scan)
        self.worker.start()

    def show_progress(self, checked, total):
        if self.worker is not None and not self.worker.isInterruptionRequested():
            self.progress.setRange(0, max(1, total))
            self.progress.setValue(checked)
            self.status.setText(f"Checked {checked:,} of {total:,} photos")

    def stop(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.cancel.setEnabled(False)
            self.status.setText("Stopping duplicate scan…")

    def reject(self):
        if self.worker is None:
            super().reject()
        else:
            self.close_pending = True
            self.stop()

    def finished_scan(self):
        worker = self.worker
        self.worker = None
        worker.deleteLater()
        if self.close_pending:
            super().reject()
            return
        self.mode.setEnabled(True)
        self.scan.setEnabled(True)
        self.cancel.setEnabled(False)
        self.progress.hide()
        self.report = worker.report
        if self.report is None:
            self.status.setText("Could not complete the scan." if worker.failed else "Duplicate scan canceled.")
            return
        count = len(self.report.groups)
        self.status.setText(f"{count:,} groups found · {self.report.checked:,} photos checked · {self.report.skipped:,} skipped")
        self.status.setToolTip(self.report.first_issue)
        self.groups.addItems([f"Group {index}  ·  {len(group):,} photos"
                              for index, group in enumerate(self.report.groups, 1)])
        self.groups.setEnabled(bool(count))

    def show_group(self, index):
        photos = self.report.groups[index] if self.report is not None and index >= 0 else []
        self.table.clearContents()
        self.table.setRowCount(len(photos))
        for row, photo in enumerate(photos):
            path = QTableWidgetItem(photo.path)
            path.setToolTip(photo.path)
            self.table.setItem(row, 0, path)
            self.table.setItem(row, 1, QTableWidgetItem(f"{photo.size:,} bytes"))
        self.update_compare()

    def update_compare(self):
        self.compare.setEnabled(len(self.table.selectionModel().selectedRows()) == 2)

    def compare_selected(self):
        rows = sorted(index.row() for index in self.table.selectionModel().selectedRows())
        if len(rows) == 2:
            group = self.report.groups[self.groups.currentIndex()]
            PhotoCompare(self, [group[row].path for row in rows]).exec()
