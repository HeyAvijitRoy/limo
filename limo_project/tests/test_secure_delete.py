"""Deleted face data must not remain readable in the database files.

SQLite normally only marks deleted rows as free space, so a face encoding stays in the file until the
page is reused. These tests search the raw bytes of the database and its write-ahead log for every
encoding and thumbnail that was stored.
"""

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from limo_project.engine.database import DatabaseManager


def raw_bytes(db_path):
    return b"".join(Path(f"{db_path}{suffix}").read_bytes()
                    for suffix in ("", "-wal") if Path(f"{db_path}{suffix}").exists())


def index_photos(db, folder, count=20):
    rng = np.random.default_rng(7)
    stored = []
    for i in range(count):
        path = folder / f"photo_{i}.jpg"
        thumbnail = b"THUMBNAIL-%04d-" % i + bytes(rng.integers(0, 256, 400, dtype=np.uint8))
        file_id = db.add_media_file(str(path), path.name, 1, "Portrait", thumbnail)
        encoding = rng.normal(size=128)
        db.add_face_embedding(file_id, encoding)
        stored.append((str(path), encoding.tobytes(), thumbnail))
    return stored


def test_clear_cache_leaves_no_face_data_in_the_database_files(tmp_path):
    db_path = tmp_path / "face_index.db"
    db = DatabaseManager(db_path)
    stored = index_photos(db, tmp_path)
    assert all(encoding in raw_bytes(db_path) for _, encoding, _ in stored)

    db.clear_cache()

    data = raw_bytes(db_path)
    assert db.get_all_embeddings() == []
    assert not [path for path, encoding, _ in stored if encoding in data]
    assert not [path for path, _, thumbnail in stored if thumbnail in data]


def test_deleted_photo_is_overwritten_once_the_log_is_checkpointed(tmp_path):
    db_path = tmp_path / "face_index.db"
    db = DatabaseManager(db_path)
    stored = index_photos(db, tmp_path)
    removed_path, removed_encoding, removed_thumbnail = stored[3]

    db.delete_media_file(removed_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    data = raw_bytes(db_path)
    assert removed_encoding not in data
    assert removed_thumbnail not in data
    assert stored[4][1] in data  # other photos are untouched
