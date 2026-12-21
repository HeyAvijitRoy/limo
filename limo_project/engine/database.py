import json
import sqlite3
from datetime import datetime, timezone
import os
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import numpy as np

from limo_project.engine.photo_metadata import read_capture_month

def encode_face_box(box):
    """A face box as (top, right, bottom, left) fractions of the analysed image, for the face_box column.

    None means the face could not be found again; the column stores "" for that, and NULL for not yet looked up.
    """
    return "" if box is None else ",".join(f"{value:.4f}" for value in box)


def decode_face_box(text):
    """The face box from the face_box column: a tuple, None if unknown, or False if it could not be found."""
    if text is None:
        return None
    if text == "":
        return False
    return tuple(float(value) for value in text.split(","))


class DatabaseManager:
    def __init__(self, db_path="face_index.db"):
        self.db_path = db_path
        with closing(self._get_connection()) as conn:
            conn.execute("PRAGMA journal_mode = WAL").fetchone()
        self._init_db()
        self._run_migrations()
        self._add_scan_reports()
        self._add_face_boxes()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        # Overwrite deleted content instead of only marking it free: the index holds face encodings,
        # and a removed photo's or person's data must not stay readable in the file.
        conn.execute("PRAGMA secure_delete = ON;")
        conn.create_function("casefold", 1, str.casefold, deterministic=True)
        return conn

    @contextmanager
    def _transaction(self):
        with closing(self._get_connection()) as conn, conn:
            yield conn

    def _init_db(self):
        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS media_files (
                file_id INTEGER PRIMARY KEY AUTOINCREMENT,
                absolute_path TEXT UNIQUE NOT NULL,
                file_name TEXT NOT NULL,
                date_modified REAL NOT NULL,
                category_label TEXT DEFAULT 'Uncategorized',
                thumbnail_blob BLOB,
                features TEXT,
                is_manual_category INTEGER DEFAULT 0,
                original_category TEXT
            );
            """)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS face_embeddings (
                embedding_id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER,
                embedding_vector BLOB NOT NULL, -- 128-float array serialized via numpy.tobytes()
                FOREIGN KEY(file_id) REFERENCES media_files(file_id) ON DELETE CASCADE
            );
            """)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS face_feedback (
                feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                reference_path TEXT NOT NULL,
                target_embedding_id INTEGER NOT NULL,
                is_match INTEGER NOT NULL, -- 1 for 👍, 0 for 👎
                FOREIGN KEY(target_embedding_id) REFERENCES face_embeddings(embedding_id) ON DELETE CASCADE,
                UNIQUE(reference_path, target_embedding_id)
            );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_face_file ON face_embeddings(file_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_feedback_face ON face_feedback(target_embedding_id)")
            cursor.execute("CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS named_faces (
                    person_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    name_key TEXT NOT NULL UNIQUE,
                    embedding BLOB NOT NULL,
                    thumbnail BLOB NOT NULL
                )
            """)
            cursor.execute("CREATE TABLE IF NOT EXISTS favorites (absolute_path TEXT PRIMARY KEY)")
            cursor.execute("CREATE TABLE IF NOT EXISTS saved_views (name TEXT PRIMARY KEY, options TEXT NOT NULL)")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS capture_months (
                    absolute_path TEXT PRIMARY KEY, revision TEXT NOT NULL, month TEXT NOT NULL
                )
            """)
            conn.commit()

    def _run_migrations(self):
        with self._transaction() as conn:
            if conn.execute("PRAGMA user_version").fetchone()[0] >= 1:
                return
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(media_files);")
            columns = [row["name"] for row in cursor.fetchall()]
            
            if "features" not in columns:
                cursor.execute("ALTER TABLE media_files ADD COLUMN features TEXT;")
            if "is_manual_category" not in columns:
                cursor.execute("ALTER TABLE media_files ADD COLUMN is_manual_category INTEGER DEFAULT 0;")
            if "original_category" not in columns:
                cursor.execute("ALTER TABLE media_files ADD COLUMN original_category TEXT;")
            
            for name, definition in (
                ("size_bytes", "INTEGER"),
                ("mtime_ns", "INTEGER"),
                ("analysis_version", "INTEGER"),
                ("available", "INTEGER NOT NULL DEFAULT 1"),
                ("parent_path", "TEXT"),
            ):
                if name not in columns:
                    cursor.execute(f"ALTER TABLE media_files ADD COLUMN {name} {definition}")
            rows = cursor.execute("SELECT file_id, absolute_path FROM media_files WHERE parent_path IS NULL").fetchall()
            cursor.executemany(
                "UPDATE media_files SET parent_path = ? WHERE file_id = ?",
                [(os.path.dirname(row["absolute_path"]), row["file_id"]) for row in rows],
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_media_parent ON media_files(parent_path)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_media_category ON media_files(category_label)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_media_date ON media_files(date_modified)")

            # Migrate old plural category labels to singular
            cursor.execute("UPDATE media_files SET category_label = 'Portrait' WHERE category_label = 'Portraits';")
            cursor.execute("UPDATE media_files SET category_label = 'Couple' WHERE category_label = 'Couples';")
            cursor.execute("UPDATE media_files SET category_label = 'Group' WHERE category_label = 'Groups';")
            cursor.execute("UPDATE media_files SET category_label = 'Landscape' WHERE category_label = 'Landscapes';")
            
            cursor.execute("UPDATE media_files SET original_category = 'Portrait' WHERE original_category = 'Portraits';")
            cursor.execute("UPDATE media_files SET original_category = 'Couple' WHERE original_category = 'Couples';")
            cursor.execute("UPDATE media_files SET original_category = 'Group' WHERE original_category = 'Groups';")
            cursor.execute("UPDATE media_files SET original_category = 'Landscape' WHERE original_category = 'Landscapes';")
            
            cursor.execute("PRAGMA user_version = 1")

    def _add_scan_reports(self):
        with self._transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("PRAGMA user_version").fetchone()[0] >= 2:
                return
            conn.execute("ALTER TABLE media_files ADD COLUMN face_pending INTEGER NOT NULL DEFAULT 0")
            conn.execute("""
                CREATE TABLE scan_issues (
                    root TEXT NOT NULL, path_key TEXT NOT NULL,
                    path TEXT NOT NULL, kind TEXT NOT NULL, stage TEXT NOT NULL,
                    reason TEXT NOT NULL, seen_at TEXT NOT NULL, PRIMARY KEY (root, path_key)
                )
            """)
            conn.execute("""
                CREATE TABLE scan_reports (
                    root TEXT PRIMARY KEY, finished_at TEXT NOT NULL,
                    outcome TEXT NOT NULL, summary TEXT NOT NULL
                )
            """)
            conn.execute("PRAGMA user_version = 2")

    def _add_face_boxes(self):
        """Where each face is in its photo, so face-search results can mark it (LIMO 1.7)."""
        with self._transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("PRAGMA user_version").fetchone()[0] >= 3:
                return
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(face_embeddings)")}
            if "face_box" not in columns:
                conn.execute("ALTER TABLE face_embeddings ADD COLUMN face_box TEXT")
            conn.execute("PRAGMA user_version = 3")

    def get_setting(self, name, default=""):
        with self._transaction() as conn:
            row = conn.execute("SELECT value FROM settings WHERE name = ?", (name,)).fetchone()
            return row["value"] if row else default

    def set_setting(self, name, value):
        self.set_settings({name: value})

    def set_settings(self, settings):
        with self._transaction() as conn:
            conn.executemany("INSERT OR REPLACE INTO settings (name, value) VALUES (?, ?)", settings.items())

    def get_scan_issues(self, root):
        with self._transaction() as conn:
            return [dict(row) for row in conn.execute("""
                SELECT path_key, path, kind, stage, reason, seen_at FROM scan_issues
                WHERE root = ? ORDER BY kind, path_key
            """, (root,))]

    def record_scan_issue(self, root, key, path, kind, stage, reason):
        with self._transaction() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO scan_issues (root, path_key, path, kind, stage, reason, seen_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (root, key, path, kind, stage, reason, datetime.now(timezone.utc).isoformat()))

    def resolve_scan_issues(self, root, keys):
        if not keys:
            return
        with self._transaction() as conn:
            conn.executemany("DELETE FROM scan_issues WHERE root = ? AND path_key = ?",
                             ((root, key) for key in keys))

    def save_scan_report(self, root, outcome, summary):
        with self._transaction() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO scan_reports (root, finished_at, outcome, summary)
                VALUES (?, ?, ?, ?)
            """, (root, datetime.now(timezone.utc).isoformat(), outcome, json.dumps(summary)))

    def get_scan_report(self, root):
        with self._transaction() as conn:
            row = conn.execute("SELECT * FROM scan_reports WHERE root = ?", (root,)).fetchone()
            if row is None:
                return None
            report = dict(row)
            report["summary"] = json.loads(report["summary"])
            return report

    def get_selected_directory(self):
        return self.get_setting("selected_directory")

    def set_selected_directory(self, directory):
        self.set_setting("selected_directory", directory)

    def get_scan_entries(self):
        with self._transaction() as conn:
            return {
                os.path.normcase(os.path.normpath(row["absolute_path"])): dict(row)
                for row in conn.execute(
                    "SELECT absolute_path, size_bytes, mtime_ns, analysis_version, available, face_pending FROM media_files"
                )
            }

    def set_media_availability(self, paths, available):
        with self._transaction() as conn:
            conn.executemany(
                "UPDATE media_files SET available = ? WHERE absolute_path = ?",
                ((int(available), path) for path in paths),
            )

    def save_preview(self, path, stat, thumbnail):
        with self._transaction() as conn:
            conn.execute("""
                INSERT INTO media_files
                    (absolute_path, file_name, date_modified, thumbnail_blob,
                     size_bytes, mtime_ns, available, parent_path, face_pending)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, 1)
                ON CONFLICT(absolute_path) DO UPDATE SET
                    date_modified = excluded.date_modified, thumbnail_blob = excluded.thumbnail_blob,
                    size_bytes = excluded.size_bytes, mtime_ns = excluded.mtime_ns,
                    available = 1, face_pending = 1, analysis_version = NULL
            """, (path, os.path.basename(path), stat.st_mtime, thumbnail,
                  stat.st_size, stat.st_mtime_ns, os.path.dirname(path)))

    def save_indexed_file(self, path, stat, analysis_version, category, thumbnail, features, encodings, boxes=None):
        """Publish the file signature and all face data in the same transaction."""
        with self._transaction() as conn:
            conn.execute("""
                INSERT INTO media_files
                    (absolute_path, file_name, date_modified, category_label, thumbnail_blob, features,
                     size_bytes, mtime_ns, analysis_version, available, parent_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(absolute_path) DO UPDATE SET
                    file_name = excluded.file_name,
                    date_modified = excluded.date_modified,
                    category_label = CASE WHEN media_files.is_manual_category = 1
                        THEN media_files.category_label ELSE excluded.category_label END,
                    thumbnail_blob = excluded.thumbnail_blob,
                    features = excluded.features,
                    size_bytes = excluded.size_bytes,
                    mtime_ns = excluded.mtime_ns,
                    analysis_version = excluded.analysis_version,
                    available = 1,
                    face_pending = 0,
                    parent_path = excluded.parent_path
            """, (path, os.path.basename(path), stat.st_mtime, category, thumbnail, features,
                  stat.st_size, stat.st_mtime_ns, analysis_version, os.path.dirname(path)))
            file_id = conn.execute(
                "SELECT file_id FROM media_files WHERE absolute_path = ?", (path,)
            ).fetchone()["file_id"]

            # Exact matches keep their existing IDs and user feedback. Distinct
            # faces get new IDs rather than inheriting feedback from another face.
            existing = defaultdict(deque)
            for row in conn.execute(
                "SELECT embedding_id, embedding_vector FROM face_embeddings WHERE file_id = ? ORDER BY embedding_id",
                (file_id,),
            ):
                existing[row["embedding_vector"]].append(row["embedding_id"])
            boxes = boxes if boxes is not None else [None] * len(encodings)
            for encoding, box in zip(encodings, boxes):
                blob = np.asarray(encoding, dtype=np.float64).tobytes()
                box_text = encode_face_box(box) if box is not None else None
                if existing[blob]:
                    embedding_id = existing[blob].popleft()
                    if box_text is not None:
                        conn.execute("UPDATE face_embeddings SET face_box = ? WHERE embedding_id = ?",
                                     (box_text, embedding_id))
                else:
                    conn.execute(
                        "INSERT INTO face_embeddings (file_id, embedding_vector, face_box) VALUES (?, ?, ?)",
                        (file_id, blob, box_text),
                    )
            conn.executemany(
                "DELETE FROM face_embeddings WHERE embedding_id = ?",
                ((embedding_id,) for remaining in existing.values() for embedding_id in remaining),
            )

    def add_media_file(self, absolute_path, file_name, date_modified, category_label, thumbnail_blob, features=None, is_manual_category=0):
        """
        Inserts or replaces a media file record.
        Returns the file_id.
        """
        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT file_id, is_manual_category FROM media_files WHERE absolute_path = ?", (absolute_path,))
            existing = cursor.fetchone()
            
            if existing:
                file_id = existing["file_id"]
                if existing["is_manual_category"] == 1:
                    # Keep existing user-overridden category, but update other fields
                    cursor.execute("""
                    UPDATE media_files SET
                        file_name = ?,
                        date_modified = ?,
                        thumbnail_blob = ?,
                        features = ?
                    WHERE file_id = ?;
                    """, (file_name, date_modified, thumbnail_blob, features, file_id))
                else:
                    # Update everything
                    cursor.execute("""
                    UPDATE media_files SET
                        file_name = ?,
                        date_modified = ?,
                        category_label = ?,
                        thumbnail_blob = ?,
                        features = ?,
                        is_manual_category = ?
                    WHERE file_id = ?;
                    """, (file_name, date_modified, category_label, thumbnail_blob, features, is_manual_category, file_id))
            else:
                cursor.execute("""
                INSERT INTO media_files (absolute_path, file_name, date_modified, category_label, thumbnail_blob, features, is_manual_category, parent_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """, (absolute_path, file_name, date_modified, category_label, thumbnail_blob, features, is_manual_category, os.path.dirname(absolute_path)))
                
            cursor.execute("SELECT file_id FROM media_files WHERE absolute_path = ?", (absolute_path,))
            row = cursor.fetchone()
            return row["file_id"]

    def add_face_embedding(self, file_id, embedding_vector):
        """
        Inserts a face embedding vector.
        embedding_vector should be a 128-element numpy float64/float32 array or similar.
        """
        if isinstance(embedding_vector, np.ndarray):
            blob_data = embedding_vector.astype(np.float64).tobytes()
        else:
            blob_data = np.array(embedding_vector, dtype=np.float64).tobytes()

        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO face_embeddings (file_id, embedding_vector)
            VALUES (?, ?);
            """, (file_id, blob_data))
            conn.commit()

    def remove_embeddings_for_file(self, file_id):
        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM face_embeddings WHERE file_id = ?;", (file_id,))
            conn.commit()

    def get_media_files(self, category=None):
        """
        Retrieves media files.
        """
        with self._transaction() as conn:
            cursor = conn.cursor()
            if category and category.lower() != 'all':
                cursor.execute("""
                SELECT file_id, absolute_path, file_name, date_modified, category_label, thumbnail_blob, features, is_manual_category, original_category
                FROM media_files
                WHERE available = 1 AND category_label = ?;
                """, (category,))
            else:
                cursor.execute("""
                SELECT file_id, absolute_path, file_name, date_modified, category_label, thumbnail_blob, features, is_manual_category, original_category
                FROM media_files WHERE available = 1;
                """)
            return [dict(row) for row in cursor.fetchall()]

    def get_gallery_page(self, category, parent, order, page, page_size, filename='', file_types=()):
        ordering = (
            "date_modified DESC, file_id DESC", "date_modified ASC, file_id ASC",
            "file_name COLLATE NOCASE ASC, file_id ASC", "file_name COLLATE NOCASE DESC, file_id DESC",
        )[order]
        conditions, params = self._gallery_conditions(category, parent, filename, file_types)
        with self._transaction() as conn:
            if page is None:
                rows = conn.execute(f"""
                    SELECT file_id, absolute_path, file_name, date_modified, category_label, face_pending
                    FROM media_files WHERE {conditions} ORDER BY {ordering}
                """, params)
                items = [dict(row) for row in rows]
                return items, len(items), 0
            conn.execute("BEGIN")
            total = conn.execute(f"SELECT COUNT(*) FROM media_files WHERE {conditions}", params).fetchone()[0]
            page = min(page, max(0, (total - 1) // page_size))
            rows = conn.execute(f"""
                SELECT file_id, absolute_path, file_name, date_modified, category_label, thumbnail_blob, face_pending
                FROM media_files WHERE {conditions}
                ORDER BY {ordering} LIMIT ? OFFSET ?
            """, (*params, page_size, page * page_size))
            return [dict(row) for row in rows], total, page

    def get_gallery_folders(self, category, filename='', file_types=()):
        conditions, params = self._gallery_conditions(category, None, filename, file_types)
        with self._transaction() as conn:
            return dict(conn.execute(f"""
                SELECT parent_path, COUNT(*) FROM media_files WHERE {conditions} GROUP BY parent_path
            """, params))

    def get_favorites(self):
        with self._transaction() as conn:
            return {row[0] for row in conn.execute("SELECT absolute_path FROM favorites")}

    def set_favorite(self, path, enabled):
        with self._transaction() as conn:
            if enabled:
                conn.execute("INSERT OR IGNORE INTO favorites VALUES (?)", (path,))
            else:
                conn.execute("DELETE FROM favorites WHERE absolute_path = ?", (path,))

    def list_saved_views(self):
        with self._transaction() as conn:
            return {row["name"]: json.loads(row["options"])
                    for row in conn.execute("SELECT name, options FROM saved_views ORDER BY casefold(name)")}

    def save_view(self, name, options):
        with self._transaction() as conn:
            conn.execute("INSERT INTO saved_views VALUES (?, ?)", (name, json.dumps(options)))

    def delete_view(self, name):
        with self._transaction() as conn:
            conn.execute("DELETE FROM saved_views WHERE name = ?", (name,))

    def get_capture_months(self, paths, cancelled=lambda: False, progress=lambda *_: None):
        wanted = set(paths)
        with self._transaction() as conn:
            rows = conn.execute("""
                SELECT media_files.absolute_path,
                       printf('%s:%s:%s', mtime_ns, date_modified, size_bytes) AS current_revision,
                       capture_months.revision, capture_months.month
                FROM media_files LEFT JOIN capture_months USING (absolute_path)
                WHERE available = 1
            """).fetchall()
        months = {}
        missing = []
        for path, revision, cached_revision, month in rows:
            if path not in wanted:
                continue
            if cached_revision == revision:
                months[path] = month
            else:
                missing.append((path, revision))
        if not missing or cancelled():
            return months

        progress(0, len(missing))
        with ThreadPoolExecutor(max_workers=4) as readers:
            for start in range(0, len(missing), 128):
                if cancelled():
                    break
                batch = missing[start:start + 128]
                values = readers.map(read_capture_month, (path for path, _ in batch))
                pending = []
                for (path, revision), month in zip(batch, values):
                    months[path] = month or ""
                    if month is not None:
                        pending.append((path, revision, month))
                if pending:
                    self.cache_capture_months(pending)
                progress(start + len(batch), len(missing))
        return months

    def cache_capture_months(self, rows):
        with self._transaction() as conn:
            conn.executemany("""
                INSERT OR REPLACE INTO capture_months (absolute_path, revision, month)
                SELECT absolute_path, :revision, :month FROM media_files
                WHERE absolute_path = :path AND printf('%s:%s:%s', mtime_ns, date_modified, size_bytes) = :revision
            """, ({"path": path, "revision": revision, "month": month} for path, revision, month in rows))

    @staticmethod
    def _gallery_conditions(category, parent, filename, file_types=()):
        conditions = ["available = 1"]
        params = []
        if category and category.lower() != "all":
            conditions.append("category_label = ?")
            params.append(category)
        if parent is not None:
            conditions.append("parent_path = ?")
            params.append(parent)
        if filename:
            conditions.append("instr(casefold(file_name), ?) > 0")
            params.append(filename.casefold())
        if file_types:
            # LIKE ignores letter case for these ASCII extensions
            conditions.append("(" + " OR ".join("file_name LIKE ?" for _ in file_types) + ")")
            params.extend(f"%{extension}" for extension in file_types)
        return " AND ".join(conditions), params

    def get_indexed_thumbnails(self, paths):
        """Stored thumbnails for these photo paths, if they were indexed.

        Returns ``{path_key: (size_bytes, mtime_ns, thumbnail)}`` so the caller can check the
        file is unchanged before using one. Paths match case-insensitively and with either
        slash, the way Windows treats them.
        """
        wanted = {os.path.normcase(os.path.abspath(path)) for path in paths}
        if not wanted:
            return {}
        folders = {os.path.dirname(path) for path in paths} | {os.path.normpath(os.path.dirname(path)) for path in paths}
        names = {os.path.basename(path) for path in paths}
        folder_marks = ",".join("?" for _ in folders)
        name_marks = ",".join("?" for _ in names)
        with self._transaction() as conn:
            rows = conn.execute(f"""
                SELECT absolute_path, size_bytes, mtime_ns, thumbnail_blob FROM media_files
                WHERE parent_path COLLATE NOCASE IN ({folder_marks})
                  AND file_name COLLATE NOCASE IN ({name_marks})
                  AND thumbnail_blob IS NOT NULL
            """, (*folders, *names)).fetchall()
        found = {}
        for path, size, mtime_ns, thumbnail in rows:
            key = os.path.normcase(os.path.abspath(path))
            if key in wanted:
                found[key] = (size, mtime_ns, thumbnail)
        return found

    def get_thumbnails(self, file_ids):
        ids = tuple(dict.fromkeys(file_ids))
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._transaction() as conn:
            return dict(conn.execute(
                f"SELECT file_id, thumbnail_blob FROM media_files WHERE file_id IN ({placeholders})", ids
            ))

    def get_all_embeddings(self, *, include_thumbnails=True):
        """
        Returns a list of dictionaries with embedding vectors as numpy arrays.
        """
        with self._transaction() as conn:
            cursor = conn.cursor()
            thumbnail = "mf.thumbnail_blob" if include_thumbnails else "NULL AS thumbnail_blob"
            cursor.execute(f"""
            SELECT fe.embedding_id, fe.file_id, fe.embedding_vector, fe.face_box,
                   mf.absolute_path, mf.file_name, mf.category_label, {thumbnail}
            FROM face_embeddings fe
            JOIN media_files mf ON fe.file_id = mf.file_id
            WHERE mf.available = 1 AND mf.face_pending = 0;
            """)
            results = []
            for row in cursor.fetchall():
                vector_bytes = row["embedding_vector"]
                vector = np.frombuffer(vector_bytes, dtype=np.float64)
                results.append({
                    "embedding_id": row["embedding_id"],
                    "file_id": row["file_id"],
                    "embedding": vector,
                    "absolute_path": row["absolute_path"],
                    "file_name": row["file_name"],
                    "category_label": row["category_label"],
                    "thumbnail_blob": row["thumbnail_blob"],
                    "face_box": decode_face_box(row["face_box"]),
                })
            return results

    def get_faces_in_photo(self, path):
        """The faces stored for one photo: [{"embedding_id", "embedding"}]."""
        with self._transaction() as conn:
            rows = conn.execute("""
                SELECT fe.embedding_id, fe.embedding_vector FROM face_embeddings fe
                JOIN media_files mf ON mf.file_id = fe.file_id
                WHERE mf.absolute_path = ? ORDER BY fe.embedding_id
            """, (path,)).fetchall()
        return [{"embedding_id": row["embedding_id"],
                 "embedding": np.frombuffer(row["embedding_vector"], dtype=np.float64)} for row in rows]

    def get_face_vectors(self, embedding_ids):
        ids = list(embedding_ids)
        if not ids:
            return {}
        with self._transaction() as conn:
            rows = conn.execute(
                f"SELECT embedding_id, embedding_vector FROM face_embeddings "
                f"WHERE embedding_id IN ({','.join('?' * len(ids))})", ids).fetchall()
        return {row["embedding_id"]: np.frombuffer(row["embedding_vector"], dtype=np.float64) for row in rows}

    def set_face_boxes(self, boxes):
        """boxes: {embedding_id: (top, right, bottom, left) fractions, or None if the face was not found}."""
        with self._transaction() as conn:
            conn.executemany("UPDATE face_embeddings SET face_box = ? WHERE embedding_id = ?",
                             [(encode_face_box(box), embedding_id) for embedding_id, box in boxes.items()])

    def add_face_feedback(self, reference_path, target_embedding_id, is_match):
        """
        Inserts or replaces user feedback for a target face against a reference face.
        """
        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO face_feedback (reference_path, target_embedding_id, is_match)
            VALUES (?, ?, ?);
            """, (reference_path, target_embedding_id, int(is_match)))
            conn.commit()

    def remove_face_feedback(self, reference_path, target_embedding_id):
        with self._transaction() as conn:
            conn.execute("DELETE FROM face_feedback WHERE reference_path = ? AND target_embedding_id = ?",
                         (reference_path, target_embedding_id))

    def clear_face_feedback(self, reference_path):
        with self._transaction() as conn:
            return conn.execute("DELETE FROM face_feedback WHERE reference_path = ?", (reference_path,)).rowcount

    def get_answered_faces(self, reference_path):
        """The faces the user answered about for this reference, with their encodings."""
        with self._transaction() as conn:
            rows = conn.execute("""
                SELECT fe.embedding_id, fe.embedding_vector, mf.absolute_path, mf.file_name
                FROM face_feedback ff
                JOIN face_embeddings fe ON fe.embedding_id = ff.target_embedding_id
                JOIN media_files mf ON mf.file_id = fe.file_id
                WHERE ff.reference_path = ?
            """, (reference_path,)).fetchall()
        return [{"embedding_id": row["embedding_id"],
                 "embedding": np.frombuffer(row["embedding_vector"], dtype=np.float64),
                 "absolute_path": row["absolute_path"], "file_name": row["file_name"]} for row in rows]

    @staticmethod
    def person_reference(person_id):
        return f"person:{person_id}"

    def list_people(self):
        with self._transaction() as conn:
            return conn.execute("SELECT person_id, name FROM named_faces ORDER BY name_key").fetchall()

    def get_person(self, person_id):
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT person_id, name, embedding, thumbnail FROM named_faces WHERE person_id = ?",
                (person_id,),
            ).fetchone()
        if row is None:
            return None
        person = dict(row)
        person["embedding"] = np.frombuffer(row["embedding"], dtype=np.float64)
        return person

    def save_person(self, name, embedding, thumbnail, reference_path):
        name = name.strip()
        if not name:
            raise ValueError("Enter a name for this face.")
        vector = np.asarray(embedding, dtype=np.float64)
        if vector.shape != (128,) or not np.isfinite(vector).all():
            raise ValueError("This face does not have a valid reference encoding.")
        with self._transaction() as conn:
            person_id = conn.execute(
                "INSERT INTO named_faces (name, name_key, embedding, thumbnail) VALUES (?, ?, ?, ?)",
                (name, name.casefold(), vector.tobytes(), thumbnail),
            ).lastrowid
            conn.execute("""
                INSERT INTO face_feedback (reference_path, target_embedding_id, is_match)
                SELECT ?, target_embedding_id, is_match FROM face_feedback WHERE reference_path = ?
            """, (self.person_reference(person_id), reference_path))
            return person_id

    def rename_person(self, person_id, name):
        name = name.strip()
        if not name:
            raise ValueError("Enter a name for this face.")
        with self._transaction() as conn:
            conn.execute("UPDATE named_faces SET name = ?, name_key = ? WHERE person_id = ?",
                         (name, name.casefold(), person_id))

    def delete_person(self, person_id):
        with self._transaction() as conn:
            conn.execute("DELETE FROM face_feedback WHERE reference_path = ?", (self.person_reference(person_id),))
            conn.execute("DELETE FROM named_faces WHERE person_id = ?", (person_id,))

    def get_feedback_for_reference(self, reference_path):
        """
        Returns a dictionary mapping target_embedding_id -> is_match (1 or 0) for a reference.
        """
        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT target_embedding_id, is_match
            FROM face_feedback
            WHERE reference_path = ?;
            """, (reference_path,))
            return {row["target_embedding_id"]: row["is_match"] for row in cursor.fetchall()}

    def delete_media_file(self, absolute_path):
        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM media_files WHERE absolute_path = ?;", (absolute_path,))
            conn.commit()

    def get_media_file_by_path(self, absolute_path):
        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT file_id, absolute_path, file_name, date_modified, category_label, features, is_manual_category, original_category
            FROM media_files
            WHERE absolute_path = ?;
            """, (absolute_path,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def update_media_category(self, absolute_path, category_label):
        import json
        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT category_label, is_manual_category, original_category FROM media_files WHERE absolute_path = ?;", (absolute_path,))
            row = cursor.fetchone()
            if row:
                old_category = row["category_label"]
                is_manual = row["is_manual_category"]
                
                # If it wasn't manual before, or original_category is not set, set original_category
                if is_manual == 0 or row["original_category"] is None:
                    cursor.execute("""
                    UPDATE media_files 
                    SET category_label = ?, original_category = ?, is_manual_category = 1
                    WHERE absolute_path = ?;
                    """, (category_label, old_category, absolute_path))
                else:
                    cursor.execute("""
                    UPDATE media_files 
                    SET category_label = ?, is_manual_category = 1
                    WHERE absolute_path = ?;
                    """, (category_label, absolute_path))
            conn.commit()

    def get_manual_overrides(self):
        """
        Retrieves all manually overridden media files.
        Returns a list of dicts with:
            - features: list of 9 floats
            - category_label: string (new category)
            - original_category: string (old category)
        """
        import json
        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT features, category_label, original_category
            FROM media_files
            WHERE is_manual_category = 1 AND features IS NOT NULL;
            """)
            results = []
            for row in cursor.fetchall():
                try:
                    feat = json.loads(row["features"])
                    if len(feat) == 9:
                        results.append({
                            "features": feat,
                            "category_label": row["category_label"],
                            "original_category": row["original_category"]
                        })
                except Exception:
                    pass
            return results

    def get_training_data(self):
        """
        Retrieves all media files that have features extracted.
        Returns:
            list of feature vectors (lists of floats)
            list of labels (strings)
        """
        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT features, category_label
            FROM media_files
            WHERE features IS NOT NULL;
            """)
            features_list = []
            labels_list = []
            for row in cursor.fetchall():
                try:
                    import json
                    feat = json.loads(row["features"])
                    if len(feat) == 9:
                        features_list.append(feat)
                        labels_list.append(row["category_label"])
                except Exception:
                    pass
            return features_list, labels_list
            
    def clear_cache(self):
        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM face_feedback;")
            cursor.execute("DELETE FROM named_faces;")
            cursor.execute("DELETE FROM favorites;")
            cursor.execute("DELETE FROM saved_views;")
            cursor.execute("DELETE FROM capture_months;")
            cursor.execute("DELETE FROM face_embeddings;")
            cursor.execute("DELETE FROM media_files;")
            cursor.execute("DELETE FROM scan_issues;")
            cursor.execute("DELETE FROM scan_reports;")
            conn.commit()
        # Rebuild the file without its free pages, then fold the write-ahead log into it and empty
        # the log, so that no earlier copy of a page survives in either file.
        with closing(self._get_connection()) as conn:
            conn.execute("VACUUM;")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
