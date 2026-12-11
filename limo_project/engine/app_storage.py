"""Resolve durable application storage and import older source-run indexes."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path


def prepare_database(data_directory: Path, legacy_database: Path | None = None) -> Path:
    data_directory.mkdir(parents=True, exist_ok=True)
    target = data_directory / "face_index.db"
    if target.exists() or legacy_database is None or not legacy_database.is_file():
        return target
    if legacy_database.resolve() == target.resolve():
        return target

    # Back up through SQLite so committed WAL contents and row IDs are preserved.
    staging = data_directory / "face_index.importing.db"
    try:
        with closing(sqlite3.connect(legacy_database.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(staging)) as destination:
                source.backup(destination)
                if destination.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    raise sqlite3.DatabaseError("The previous index failed its integrity check.")
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    return target
