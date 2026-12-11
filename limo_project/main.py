import sys
from argparse import ArgumentParser
import os
from pathlib import Path
from multiprocessing import freeze_support
import logging
from logging.handlers import RotatingFileHandler

if __name__ == "__main__":
    freeze_support()

# Add parent directory of limo_project to sys.path to allow absolute imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from PyQt6.QtGui import QIcon
from PyQt6.QtCore import QLockFile, QStandardPaths
from PyQt6.QtWidgets import QApplication, QMessageBox
from limo_project import __version__
from limo_project.engine.app_storage import prepare_database
from limo_project.ui.main_window import MainWindow, get_icon_path

APP_USER_MODEL_ID = "com.avijitroy.limo"


def set_windows_app_user_model_id():
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except Exception:
        pass


def main():
    set_windows_app_user_model_id()

    parser = ArgumentParser(description="LIMO photo library")
    parser.add_argument("--data-dir", type=Path, help="Use a separate local library data directory.")
    args, qt_args = parser.parse_known_args()
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("LIMO")
    app.setApplicationVersion(__version__)
    app.setDesktopFileName(APP_USER_MODEL_ID)
    app.setWindowIcon(QIcon(get_icon_path()))
    
    location = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    try:
        if not location and args.data_dir is None:
            raise OSError("Windows did not provide a local application data directory.")
        data_directory = args.data_dir.resolve() if args.data_dir else Path(location) / "Library"
        data_directory.mkdir(parents=True, exist_ok=True)
        library_lock = QLockFile(str(data_directory / "library.lock"))
        library_lock.setStaleLockTime(0)
        if not library_lock.tryLock():
            raise OSError("The library is already open or its directory is not writable.")
        handler = RotatingFileHandler(
            data_directory / "limo.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8"
        )
        logging.basicConfig(handlers=[handler], level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(name)s %(message)s")
        legacy = None
        if args.data_dir is None and not getattr(sys, "frozen", False):
            legacy = Path(__file__).with_name("face_index.db")
        db_path = prepare_database(data_directory, legacy)
        window = MainWindow(db_path=db_path)
    except Exception as exc:
        QMessageBox.critical(None, "LIMO library unavailable", f"Could not open the local library.\n\n{exc}")
        return 1
    window.show()
    return app.exec()

if __name__ == "__main__":
    sys.exit(main())
