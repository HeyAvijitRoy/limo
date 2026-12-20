"""Run LIMO's scan_library once, exactly as the app does, and print its summary as JSON.

Started as a child process by rq3_incremental.py, which samples this process tree's memory and CPU.
Usage: python rq3_scan_once.py LIBRARY DB WORKERS
"""

import json
import sys
import time
from dataclasses import asdict

import common  # noqa: F401  (puts the repo on sys.path)
from limo_project.engine.database import DatabaseManager
from limo_project.engine.indexing import scan_library


def main():
    library, db_path, workers = sys.argv[1], sys.argv[2], int(sys.argv[3])
    db = DatabaseManager(db_path)
    started = time.perf_counter()
    summary = scan_library(library, db, lambda: True, lambda *args: None, workers=workers)
    wall = time.perf_counter() - started
    print(json.dumps({**asdict(summary), "wall_s": wall}))


if __name__ == "__main__":
    main()
