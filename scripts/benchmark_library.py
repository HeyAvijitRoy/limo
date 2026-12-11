"""Time cold and cached passes through the production library scanner."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from limo_project.engine.database import DatabaseManager
from limo_project.engine.indexing import scan_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, help="Read-only input folder to scan")
    parser.add_argument("--workers", type=int, default=4, help="Image analysis workers")
    parser.add_argument("--work-dir", type=Path, help="Parent for the temporary SQLite database")
    args = parser.parse_args()
    if args.workers < 1 or not args.photos.is_dir():
        parser.error("Supply an existing input directory and at least one worker.")

    with TemporaryDirectory(dir=args.work_dir, prefix="limo-benchmark-") as workspace:
        path = Path(workspace) / "library.db"
        for phase in ("fresh", "cached"):
            db = DatabaseManager(path)
            start = perf_counter()
            summary = scan_library(
                str(args.photos), db, lambda: True, lambda *_: None, workers=args.workers
            )
            print(json.dumps({
                "phase": phase,
                "seconds": round(perf_counter() - start, 3),
                "workers": args.workers,
                **asdict(summary),
            }), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
