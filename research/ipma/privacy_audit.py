"""Privacy audit (protocol section 8): network call sites, observed network use, data at rest.

1. Static: every place in limo_project (tests excluded) that can reach the network or open a URL.
2. Dynamic: start the real app (python -m limo_project.main) on a fresh data directory whose
   selected folder holds 100 Gallagher photos, with Qt's offscreen platform. The app indexes on
   start (its auto-sync). Every remote endpoint opened by the app's process tree is recorded every
   50 ms until indexing has finished and the app has idled for 30 s.
3. At rest: what the SQLite file holds, whether it is plain SQLite, and what is kept for photos
   removed from the folder (re-scan with the shipped scan_library).

Usage: python research/ipma/privacy_audit.py
Writes results/ipma/privacy/{static_calls.csv, connections.csv, at_rest.json}.
"""

import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time

import pandas as pd
import psutil

import common

OUT = common.RESULTS / "privacy"
WORK = common.DATA / "privacy_work"
NETWORK = re.compile(r"urllib|urlopen|http\.client|requests\.|socket\.|QNetwork|QDesktopServices\.openUrl\(QUrl\((?!\.fromLocalFile)|webbrowser|https?://")


def classify(name, line):
    """Label each match by hand-checked rule; every match is kept in the output."""
    if "requests.append" in line:
        return "false positive (local list named requests)"
    if name == "main.py" and "socket." in line:
        return "local IPC (QLocalSocket single-instance pipe, not a network socket)"
    if "QDesktopServices.openUrl" in line or "<a href=" in line or "NOTICES_ONLINE" in line or "SUPPORT_URL =" in line:
        return "opens a link in the user's browser on click"
    if name == "updates.py":
        return "update check (network, user-initiated from Help menu)"
    return "unclassified"


def static_scan():
    rows = []
    for path in sorted((common.REPO / "limo_project").rglob("*.py")):
        if "tests" in path.parts:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if NETWORK.search(line) and "fromLocalFile" not in line:
                rows.append({"file": path.relative_to(common.REPO).as_posix(), "line": number,
                             "kind": classify(path.name, line), "code": line.strip()})
    return pd.DataFrame(rows)


def dynamic_run(timeout_s=900, idle_s=30):
    if WORK.exists():
        shutil.rmtree(WORK)
    library, data = WORK / "library", WORK / "data"
    library.mkdir(parents=True)
    data.mkdir()
    for photo in common.gallagher_images()[:100]:
        shutil.copy2(photo, library / photo.name)
    from limo_project.engine.database import DatabaseManager
    db = DatabaseManager(str(data / "face_index.db"))
    db.set_settings({"selected_directory": str(library), "scan_minutes": "3"})

    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONWARNINGS": "ignore"}
    proc = psutil.Popen([sys.executable, "-m", "limo_project.main", "--data-dir", str(data)],
                        cwd=str(common.REPO), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    seen, started, done_at, indexed = {}, time.time(), None, 0
    pids = set()
    try:
        while time.time() - started < timeout_s:
            try:
                tree = [proc] + proc.children(recursive=True)
            except psutil.Error:
                break
            tree_pids = {p.pid for p in tree}
            pids |= tree_pids
            for conn in psutil.net_connections(kind="inet"):
                if conn.pid in tree_pids and conn.raddr:
                    key = (conn.raddr.ip, conn.raddr.port, conn.status)
                    seen.setdefault(key, {"remote_ip": conn.raddr.ip, "remote_port": conn.raddr.port,
                                          "status": conn.status, "first_seen_s": round(time.time() - started, 2)})
            if done_at is None:
                try:
                    with sqlite3.connect(f"file:{data / 'face_index.db'}?mode=ro", uri=True) as c:
                        indexed = c.execute("SELECT COUNT(*) FROM media_files WHERE face_pending = 0 "
                                            "AND analysis_version IS NOT NULL").fetchone()[0]
                except sqlite3.Error:
                    pass
                if indexed >= 100:
                    done_at = time.time()
            elif time.time() - done_at >= idle_s:
                break
            time.sleep(0.05)
    finally:
        for p in proc.children(recursive=True) + [proc]:
            try:
                p.kill()
            except psutil.Error:
                pass
    return pd.DataFrame(list(seen.values()), columns=["remote_ip", "remote_port", "status", "first_seen_s"]), {
        "photos": 100, "indexed": indexed, "index_finished_s": None if done_at is None else round(done_at - started, 1),
        "observed_s": round(time.time() - started, 1), "processes_observed": len(pids),
        "remote_endpoints": len(seen)}, data, library


def at_rest(data, library):
    db_path = data / "face_index.db"
    with open(db_path, "rb") as fh:
        header = fh.read(16)
    with sqlite3.connect(db_path) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        counts = {t: conn.execute(f"SELECT COUNT(*) FROM [{t}]").fetchone()[0] for t in tables}
        vec = conn.execute("SELECT embedding_vector FROM face_embeddings LIMIT 1").fetchone()[0]
    # remove 10 photos from the folder, re-scan with the shipped engine, and record what the index keeps
    from limo_project.engine.database import DatabaseManager
    from limo_project.engine.indexing import scan_library
    removed = sorted(library.iterdir())[:10]
    for path in removed:
        path.unlink()
    db = DatabaseManager(str(db_path))
    summary = scan_library(str(library), db, lambda: True, lambda *a: None, workers=1)
    with sqlite3.connect(db_path) as conn:
        files, thumbs = conn.execute("SELECT COUNT(*), COUNT(thumbnail_blob) FROM media_files "
                                     "WHERE available = 0").fetchone()
        faces = conn.execute("SELECT COUNT(*) FROM face_embeddings fe JOIN media_files mf "
                             "ON fe.file_id = mf.file_id WHERE mf.available = 0").fetchone()[0]
        kept = (files, faces, thumbs)
    # clear the index with the application's own command, then look for the encodings in the raw files
    with sqlite3.connect(db_path) as conn:
        blobs = [r[0] for r in conn.execute("SELECT embedding_vector FROM face_embeddings")]
    db.clear_cache()
    del db
    raw = b"".join(p.read_bytes() for p in data.iterdir() if p.name.startswith("face_index.db"))
    with sqlite3.connect(db_path) as conn:
        rows_left = conn.execute("SELECT COUNT(*) FROM face_embeddings").fetchone()[0]
    recoverable = sum(1 for blob in blobs if blob in raw)
    # and once the write-ahead log has been folded into the main file (as happens on checkpoint/close)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    main_file = db_path.read_bytes()
    recoverable_main = sum(1 for blob in blobs if blob in main_file)
    return {
        "clear_cache_rows_left": rows_left,
        "clear_cache_encodings_before": len(blobs),
        "clear_cache_encodings_still_in_file_bytes": recoverable,
        "clear_cache_encodings_in_main_file_after_checkpoint": recoverable_main,
        "files_scanned_after_clear": sorted(p.name for p in data.iterdir() if p.name.startswith("face_index.db")),
        "sqlite_header": header.decode("latin-1").rstrip("\x00"),
        "plain_sqlite": header.startswith(b"SQLite format 3"),
        "tables": counts,
        "embedding_bytes": len(vec), "embedding_dtype_guess": "float64 x 128" if len(vec) == 1024 else "other",
        "photos_removed_from_folder": len(removed),
        "rescan_marked_missing": summary.missing,
        "removed_photos_still_in_index": kept[0],
        "face_encodings_kept_for_removed_photos": kept[1],
        "thumbnails_kept_for_removed_photos": kept[2],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    static = static_scan()
    static.to_csv(OUT / "static_calls.csv", index=False)
    print(static.to_string(index=False))
    connections, run, data, library = dynamic_run()
    connections.to_csv(OUT / "connections.csv", index=False)
    print(json.dumps(run, indent=2))
    print(connections.to_string(index=False))
    rest = at_rest(data, library)
    common.write_json(OUT / "at_rest.json", {"dynamic_run": run, "at_rest": rest,
                                             "meta": common.run_metadata()})
    print(json.dumps(rest, indent=2))


if __name__ == "__main__":
    main()
