"""Settings and diagnostic views for a local LIMO library."""

from datetime import datetime

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QFormLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout,
)


def format_elapsed(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def report_summary(report):
    data = report["summary"]
    return (
        f'{report["outcome"]} in {format_elapsed(data["seconds"])}. '
        f'{data["updated"]:,} indexed, {data["unchanged"]:,} unchanged, {data["failed"]:,} failed.'
    )


class SettingsDialog(QDialog):
    def __init__(self, parent, *, close_to_tray, scan_minutes, startup_enabled, startup_available, data_directory):
        super().__init__(parent)
        self.setWindowTitle("LIMO Settings")
        self.resize(520, 275)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        self.close_to_tray = QCheckBox("Keep LIMO running in the system tray")
        self.close_to_tray.setChecked(close_to_tray)
        self.close_to_tray.setToolTip("Use Quit from the Library menu or tray icon to exit.")
        form.addRow("Close button", self.close_to_tray)

        self.startup = QCheckBox("Launch LIMO in the tray at sign-in")
        self.startup.setChecked(startup_enabled)
        self.startup.setEnabled(startup_available)
        if not startup_available:
            self.startup.setToolTip("Available in the Windows executable using the default library.")
        form.addRow("Windows startup", self.startup)

        self.scan_interval = QComboBox()
        for minutes, label in ((0, "Manual only"), (3, "Every 3 minutes"), (10, "Every 10 minutes"),
                               (30, "Every 30 minutes")):
            self.scan_interval.addItem(label, minutes)
        index = self.scan_interval.findData(scan_minutes)
        self.scan_interval.setCurrentIndex(max(0, index))
        form.addRow("Check for changes", self.scan_interval)

        folder = QPushButton("Open data folder")
        folder.setToolTip(str(data_directory))
        folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(data_directory))))
        form.addRow("Local storage", folder)

        layout.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class ScanReportDialog(QDialog):
    def __init__(self, parent, directory, report, issues, scanning):
        super().__init__(parent)
        self.issues = issues
        self.retry_requested = False
        self.setWindowTitle("Scan Report")
        self.resize(880, 480)
        layout = QVBoxLayout(self)
        heading = QLabel(directory or "No library folder selected")
        heading.setTextFormat(Qt.TextFormat.PlainText)
        heading.setWordWrap(True)
        heading.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(heading)
        if report:
            stamp = datetime.fromisoformat(report["finished_at"]).astimezone().strftime("%b %d, %Y at %I:%M %p")
            label = f"{report_summary(report)} Last completed check: {stamp}."
        else:
            label = "The next scan will add a report for this folder."
        if scanning:
            label = "A scan is running. Reopen the report for updated results.\n" + label
        status = QLabel(label)
        status.setWordWrap(True)
        layout.addWidget(status)

        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter by path or reason")
        self.filter.setAccessibleName("Filter scan issues")
        self.filter.setClearButtonEnabled(True)
        layout.addWidget(self.filter)
        self.count = QLabel()
        layout.addWidget(self.count)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Path", "Stage", "Reason"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)

        controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        controls.rejected.connect(self.reject)
        copy = controls.addButton("Copy Selected", QDialogButtonBox.ButtonRole.ActionRole)
        copy.setEnabled(False)
        self.table.itemSelectionChanged.connect(lambda: copy.setEnabled(bool(self.table.selectedItems())))
        copy.clicked.connect(self.copy_selected)
        retry = controls.addButton("Retry Failed Items", QDialogButtonBox.ButtonRole.AcceptRole)
        retry.setEnabled(not scanning and any(issue["kind"] in ("File", "Folder") for issue in issues))
        controls.accepted.connect(self.request_retry)
        layout.addWidget(controls)
        self.filter.textChanged.connect(self.fill_table)
        self.fill_table()

    def fill_table(self, text=""):
        needle = text.casefold().strip()
        rows = [
            (issue["path"], issue["stage"], issue["reason"]) for issue in self.issues
            if not needle or any(needle in issue[key].casefold() for key in ("path", "stage", "reason"))
        ]
        self.count.setText(f"{len(rows):,} of {len(self.issues):,} unresolved issues" if self.issues
                           else "No unresolved issues")
        self.table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                self.table.setItem(row, column, item)

    def copy_selected(self):
        rows = sorted({item.row() for item in self.table.selectedItems()})
        text = "\n".join("\t".join(self.table.item(row, column).text() for column in range(3)) for row in rows)
        QApplication.clipboard().setText(text)

    def request_retry(self):
        self.retry_requested = True
        self.accept()
