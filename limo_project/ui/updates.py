"""Interactive update checks and downloads, off the GUI thread."""

import logging

from PyQt6.QtCore import QObject, QThread, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QMessageBox, QProgressDialog

from limo_project import __version__
from limo_project.engine.updates import check_for_update, download_installer


logger = logging.getLogger(__name__)


class UpdateThread(QThread):
    progress = pyqtSignal(int)

    def __init__(self, parent, release=None, directory=None):
        super().__init__(parent)
        self.release = release
        self.directory = directory
        self.result = None
        self.error = None

    def run(self):
        try:
            if self.release is None:
                self.result = check_for_update(__version__)
            else:
                self.result = download_installer(
                    self.release, self.directory, self.progress.emit, self.isInterruptionRequested
                )
        except InterruptedError:
            if not self.isInterruptionRequested():
                self.error = "The update download was interrupted."
        except Exception as exc:
            logger.warning("LIMO update check or download failed: %s", exc)
            self.error = str(exc)


class UpdateController(QObject):
    installer_ready = pyqtSignal(object)
    settled = pyqtSignal()

    def __init__(self, window, update_directory):
        super().__init__(window)
        self.window = window
        self.directory = update_directory
        self.worker = None
        self.dialog = None
        self.action = None
        self.cancel_requested = False

    def add_menu_action(self, menu):
        self.action = menu.addAction("Check for Updates...", self.check)

    @property
    def busy(self):
        return self.worker is not None

    def cancel(self):
        if self.worker is not None:
            self.cancel_requested = True
            self.worker.requestInterruption()

    def check(self):
        if not self.busy and not self.window.closing:
            self.start_worker()

    def start_worker(self, release=None):
        worker = UpdateThread(self, release, self.directory)
        self.worker = worker
        self.cancel_requested = False
        self.action.setEnabled(False)
        label = "Checking GitHub for a LIMO update…" if release is None else f"Downloading LIMO {release.version}…"
        maximum = 0 if release is None else 100
        dialog = QProgressDialog(label, "Cancel", 0, maximum, self.window)
        dialog.setWindowTitle("LIMO Updates")
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setMinimumDuration(0)
        dialog.canceled.connect(self.cancel)
        worker.progress.connect(dialog.setValue)
        worker.finished.connect(self.on_worker_finished)
        self.dialog = dialog
        dialog.setValue(0)
        dialog.show()
        worker.start()

    def on_worker_finished(self):
        worker = self.worker
        self.worker = None
        self.dialog.reset()
        self.dialog.deleteLater()
        self.dialog = None
        worker.deleteLater()
        self.action.setEnabled(True)
        if self.window.closing or self.cancel_requested:
            if worker.release is not None and worker.result is not None:
                try:
                    worker.result.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not remove canceled update download")
            self.settled.emit()
            return
        if worker.error is not None:
            dialog = QMessageBox(QMessageBox.Icon.Warning, "LIMO Updates",
                                 "Could not check for or download the update.", parent=self.window)
            dialog.setDetailedText(worker.error)
            dialog.exec()
        elif worker.release is not None:
            if worker.result is not None:
                self.installer_ready.emit(worker.result)
        elif worker.result is None:
            QMessageBox.information(self.window, "LIMO Updates", f"LIMO {__version__} is up to date.")
        else:
            self.show_available_release(worker.result)

    def show_available_release(self, release):
        dialog = QMessageBox(QMessageBox.Icon.Information, "LIMO Update Available",
                             f"LIMO {release.version} is available. You have {__version__}.",
                             parent=self.window)
        install = None
        if self.directory is not None and release.installer_digest:
            dialog.setInformativeText(
                "LIMO will download and verify the installer from GitHub, save scan progress, and close. "
                "Windows may ask for administrator approval. LIMO reopens after a successful update."
            )
            install = dialog.addButton("Download and Install", QMessageBox.ButtonRole.AcceptRole)
        elif self.directory is None:
            dialog.setInformativeText("Open the official GitHub release to update this copy of LIMO.")
        else:
            dialog.setInformativeText("Open the official GitHub release to view the available downloads.")
        notes = dialog.addButton("Open Release", QMessageBox.ButtonRole.ActionRole)
        close = dialog.addButton(QMessageBox.StandardButton.Close)
        dialog.setDefaultButton(close)
        dialog.exec()
        button = dialog.clickedButton()
        if install is not None and button == install:
            self.start_worker(release)
        elif button == notes:
            QDesktopServices.openUrl(QUrl(release.page_url))
