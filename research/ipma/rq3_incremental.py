"""RQ3: incremental indexing cost and correctness (protocol section 6).

Each scan runs in a child process (rq3_scan_once.py, the real scan_library) while this script
samples the child's process tree every 100 ms: summed RSS, largest single-process RSS, and CPU
time (the last value seen for each process).

  python research/ipma/rq3_incremental.py prepare            # build library + pool from COCO val2017
  python research/ipma/rq3_incremental.py scaling            # fresh indexes, 1/2/4 workers, constrained
  python research/ipma/rq3_incremental.py scenarios          # incremental scenarios from a base snapshot

Writes results/ipma/rq3/scaling.csv, scenarios.csv, equivalence.csv and run metadata.
"""

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

import common

WORK = common.DATA / "rq3_work"
LIBRARY = WORK / "library"  # what LIMO indexes
POOL = WORK / "pool"  # held-out photos for "add"
HOLD = WORK / "hold"  # holding area for deleted photos, so they can be restored
DBS = WORK / "db"
OUT = common.RESULTS / "rq3"
BASE_N = 4500
WORKER = Path(__file__).with_name("rq3_scan_once.py")
PY = sys.executable


# ----------------------------------------------------------------------------- measurement

def measured_scan(library, db_path, workers, affinity=None):
    proc = psutil.Popen([PY, str(WORKER), str(library), str(db_path), str(workers)],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                        env={**os.environ, "PYTHONWARNINGS": "ignore"})
    if affinity:
        proc.cpu_affinity(list(range(affinity)))
    peak_total, peak_single, cpu, stop = 0, 0, {}, threading.Event()

    def sample():
        nonlocal peak_total, peak_single
        while not stop.is_set():
            try:
                tree = [proc] + proc.children(recursive=True)
            except psutil.Error:
                break
            total = 0
            for p in tree:
                try:
                    if affinity and p.pid != proc.pid and len(p.cpu_affinity()) != affinity:
                        p.cpu_affinity(list(range(affinity)))
                    rss = p.memory_info().rss
                    t = p.cpu_times()
                    cpu[p.pid] = t.user + t.system
                except psutil.Error:
                    continue
                total += rss
                peak_single = max(peak_single, rss)
            peak_total = max(peak_total, total)
            time.sleep(0.1)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    out, err = proc.communicate()
    stop.set()
    thread.join()
    if proc.returncode != 0:
        raise RuntimeError(f"scan failed: {err[-2000:]}")
    summary = json.loads(out.strip().splitlines()[-1])
    db_mb = sum(Path(f"{db_path}{s}").stat().st_size for s in ("", "-wal") if Path(f"{db_path}{s}").exists()) / 2**20
    return {**summary, "peak_rss_total_mb": peak_total / 2**20, "peak_rss_single_mb": peak_single / 2**20,
            "cpu_s": sum(cpu.values()), "db_mb": db_mb, "processes_seen": len(cpu)}


def checkpoint(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def fresh_db(name):
    DBS.mkdir(parents=True, exist_ok=True)
    path = DBS / name
    for suffix in ("", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)
    return path


def copy_db(source, name):
    target = fresh_db(name)
    checkpoint(source)
    shutil.copy2(source, target)
    return target


# ----------------------------------------------------------------------------- library state

def prepare(_args):
    photos = sorted(common.COCO.glob("*.jpg"))
    assert len(photos) == 5000, len(photos)
    order = np.random.default_rng(common.SEED).permutation(len(photos))
    if WORK.exists():
        shutil.rmtree(WORK)
    for d in (LIBRARY, POOL, HOLD, DBS):
        d.mkdir(parents=True)
    for rank, index in enumerate(order):
        target = LIBRARY if rank < BASE_N else POOL
        shutil.copy2(photos[index], target / photos[index].name)
    print(f"library {len(list(LIBRARY.iterdir()))}, pool {len(list(POOL.iterdir()))}")


def library_files():
    return sorted(p for p in LIBRARY.rglob("*.jpg"))


def subset(n, files, seed):
    rng = np.random.default_rng(seed)
    return [files[i] for i in sorted(rng.choice(len(files), size=n, replace=False))]


class Mutation:
    """Apply a scenario to the library and undo it exactly (paths and mtimes) afterwards."""

    def __init__(self, kind, fraction, seed):
        self.kind, self.fraction, self.seed = kind, fraction, seed
        self.undo = []

    def apply(self):
        files = library_files()
        n = round(BASE_N * self.fraction)
        if self.kind == "add":
            for src in sorted(POOL.iterdir())[:n]:
                dst = LIBRARY / src.name
                shutil.copy2(src, dst)
                self.undo.append(("remove", dst))
        elif self.kind == "touch":
            for path in subset(n, files, self.seed):
                st = os.stat(path)
                os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
                self.undo.append(("utime", path, st.st_atime_ns, st.st_mtime_ns))
        elif self.kind == "move":
            moved = LIBRARY / "moved"
            moved.mkdir(exist_ok=True)
            self.undo.append(("rmdir", moved))  # undone last, once the photos are back
            for path in subset(n, files, self.seed):
                dst = moved / path.name
                os.replace(path, dst)
                self.undo.append(("move", dst, path))
        elif self.kind == "delete":
            for path in subset(n, files, self.seed):
                dst = HOLD / path.name
                os.replace(path, dst)
                self.undo.append(("move", dst, path))
        return n

    def revert(self):
        for step in reversed(self.undo):
            if step[0] == "remove":
                step[1].unlink()
            elif step[0] == "utime":
                os.utime(step[1], ns=(step[2], step[3]))
            elif step[0] == "move":
                os.replace(step[1], step[2])
            elif step[0] == "rmdir":
                step[1].rmdir()
        self.undo.clear()
        assert len(library_files()) == BASE_N


# ----------------------------------------------------------------------------- index comparison

def index_signature(db_path):
    """{path: sorted face encodings as bytes} for available, fully analysed files."""
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("""
            SELECT mf.absolute_path, fe.embedding_vector FROM media_files mf
            LEFT JOIN face_embeddings fe ON fe.file_id = mf.file_id
            WHERE mf.available = 1""").fetchall()
        missing = conn.execute("SELECT COUNT(*) FROM media_files WHERE available = 0").fetchone()[0]
    sig = {}
    for path, blob in rows:
        sig.setdefault(os.path.normcase(path), [])
        if blob is not None:
            sig[os.path.normcase(path)].append(blob)
    return {k: sorted(v) for k, v in sig.items()}, missing


def compare(db_a, db_b):
    a, missing_a = index_signature(db_a)
    b, _ = index_signature(db_b)
    same_files = set(a) == set(b)
    identical = sum(a[k] == b[k] for k in set(a) & set(b))
    faces_a = sum(len(v) for v in a.values())
    faces_b = sum(len(v) for v in b.values())
    return {"files_incremental": len(a), "files_fresh": len(b), "same_file_set": same_files,
            "files_with_identical_encodings": identical, "faces_incremental": faces_a, "faces_fresh": faces_b,
            "rows_marked_unavailable": missing_a}


# ----------------------------------------------------------------------------- experiments

def scaling(args):
    rows = []
    plan = [(1000, 4, 3), (BASE_N, 4, 3), (1000, 2, 1), (BASE_N, 2, 1), (1000, 1, 1), (BASE_N, 1, 1)]
    plan += [(1000, "c2", 1), (BASE_N, "c2", 1)]  # constrained: affinity to 2 logical CPUs, 2 workers
    sub = WORK / "library_1000"
    if not sub.exists():
        sub.mkdir()
        for path in library_files()[:1000]:
            shutil.copy2(path, sub / path.name)
    for size, workers, trials in plan:
        for trial in range(1, trials + 1):
            library = LIBRARY if size == BASE_N else sub
            db = fresh_db(f"scale_{size}_{workers}_{trial}.db")
            affinity = 2 if workers == "c2" else None
            n_workers = 2 if workers == "c2" else workers
            result = measured_scan(library, db, n_workers, affinity)
            row = {"photos": size, "config": f"{workers}", "workers": n_workers, "affinity": affinity or 0,
                   "trial": trial, **result}
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("photos", "config", "trial", "wall_s", "updated", "failed",
                                                   "peak_rss_total_mb", "cpu_s")}), flush=True)
            pd.DataFrame(rows).to_csv(OUT / "scaling.csv", index=False)
            if (size, workers, trial) != (BASE_N, 4, 1):
                db.unlink()
                Path(f"{db}-wal").unlink(missing_ok=True)
                Path(f"{db}-shm").unlink(missing_ok=True)
            else:
                checkpoint(db)
                shutil.copy2(db, DBS / "base.db")  # the base snapshot for the scenarios


def scenarios(args):
    base = DBS / "base.db"
    assert base.exists(), "run scaling first: it saves the base snapshot"
    plan = [("unchanged", 0.0), ("add", 0.01), ("add", 0.10), ("touch", 0.01), ("touch", 0.10),
            ("move", 0.10), ("delete", 0.10)]
    rows, eq_rows = [], []
    for kind, fraction in plan:
        for trial in range(1, 4):
            mutation = Mutation(kind, fraction, common.SEED + trial)
            changed = 0 if kind == "unchanged" else mutation.apply()
            try:
                db = copy_db(base, f"scenario_{kind}_{fraction}_{trial}.db")
                result = measured_scan(LIBRARY, db, 4)
                row = {"scenario": kind, "fraction": fraction, "files_changed": changed, "trial": trial, **result}
                rows.append(row)
                print(json.dumps({k: row[k] for k in ("scenario", "fraction", "trial", "wall_s", "updated",
                                                       "unchanged", "missing", "peak_rss_total_mb")}), flush=True)
                if trial == 1 and fraction == 0.10:
                    fresh = fresh_db(f"fresh_after_{kind}.db")
                    fresh_result = measured_scan(LIBRARY, fresh, 4)
                    checkpoint(db)
                    checkpoint(fresh)
                    eq = {"scenario": kind, "fraction": fraction, "fresh_wall_s": fresh_result["wall_s"],
                          **compare(db, fresh)}
                    eq_rows.append(eq)
                    print(json.dumps(eq), flush=True)
                    pd.DataFrame(eq_rows).to_csv(OUT / "equivalence.csv", index=False)
            finally:
                mutation.revert()
            pd.DataFrame(rows).to_csv(OUT / "scenarios.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "scaling", "scenarios"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step != "prepare":
        common.write_json(OUT / f"{args.step}_run.json", common.run_metadata(step=args.step, base_photos=BASE_N,
                                                                              library=str(LIBRARY)))
    {"prepare": prepare, "scaling": scaling, "scenarios": scenarios}[args.step](args)


if __name__ == "__main__":
    main()
