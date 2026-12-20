"""Search latency of the app's own search path (exploratory, deviation D7).

LIMO answers a face search in engine/gallery.py by loading every face vector with
DatabaseManager.get_all_embeddings(include_thumbnails=False) and passing them to
vision_core.search_similar_faces. This script times exactly those two calls on a real LIMO
database built with the shipped DatabaseManager.

Gallery: the 14,089 LFW face encodings (dlib_hog, 1024). Larger galleries (50k, 100k) repeat
those encodings with Gaussian noise (sd 0.01 per dimension) so no two vectors are equal; the
search cost depends only on gallery size, not on who the faces are.

For each size and each number of answers (0, 10, 30; half yes, half no, drawn from the gallery)
the search runs for 20 seeded reference faces after 2 warm-up searches, on an otherwise idle machine.

Usage: python research/ipma/rq4_latency.py
Writes results/ipma/rq4/latency.csv and latency_run.json.
"""

import shutil
import sqlite3
import time

import numpy as np
import pandas as pd

import common

OUT = common.RESULTS / "rq4"
WORK = common.DATA / "latency_work"
SIZES = [14089, 50000, 100000]
ANSWERS = [0, 10, 30]
QUERIES = 20


def build(db_path, enc, rng):
    from limo_project.engine.database import DatabaseManager
    DatabaseManager(str(db_path))  # creates the schema
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            "INSERT INTO media_files (absolute_path, file_name, date_modified, category_label, parent_path, "
            "available, face_pending, analysis_version) VALUES (?, ?, 0, 'People', 'C:/lib', 1, 0, 1)",
            [(f"C:/lib/{i}.jpg", f"{i}.jpg") for i in range(len(enc))])
        ids = [r[0] for r in conn.execute("SELECT file_id FROM media_files ORDER BY file_id")]
        conn.executemany("INSERT INTO face_embeddings (file_id, embedding_vector) VALUES (?, ?)",
                         [(fid, v.astype(np.float64).tobytes()) for fid, v in zip(ids, enc)])
    return DatabaseManager(str(db_path))


def main():
    from limo_project.engine.vision_core import search_similar_faces
    OUT.mkdir(parents=True, exist_ok=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    base = np.load(common.FACES / "lfw_dlib_hog_1024.npz")["enc"].astype(np.float64)
    rng = np.random.default_rng(common.SEED)
    rows = []
    for size in SIZES:
        reps = int(np.ceil(size / len(base)))
        enc = np.concatenate([base] + [base + rng.normal(0, 0.01, base.shape) for _ in range(reps - 1)])[:size]
        db = build(WORK / f"g{size}.db", enc, rng)
        gallery = db.get_all_embeddings(include_thumbnails=False)
        assert len(gallery) == size
        ids = [g["embedding_id"] for g in gallery]
        refs = rng.choice(size, QUERIES + 2, replace=False)
        for n_answers in ANSWERS:
            for q, ref in enumerate(refs):
                picks = rng.choice(len(ids), n_answers, replace=False)
                feedback = {ids[p]: int(k % 2 == 0) for k, p in enumerate(picks)}
                t0 = time.perf_counter()
                loaded = db.get_all_embeddings(include_thumbnails=False)
                t1 = time.perf_counter()
                matches = search_similar_faces(enc[ref], loaded, feedback, 0.55)
                t2 = time.perf_counter()
                if q < 2:
                    continue  # warm-up
                rows.append({"gallery_faces": size, "answers": n_answers, "query": q - 2,
                             "load_ms": (t1 - t0) * 1000, "search_ms": (t2 - t1) * 1000,
                             "total_ms": (t2 - t0) * 1000, "matches": len(matches)})
        print(size, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "latency.csv", index=False)
    summary = df.groupby(["gallery_faces", "answers"])[["load_ms", "search_ms", "total_ms"]].median().round(1)
    print(summary.to_string())
    common.write_json(OUT / "latency_run.json", {"sizes": SIZES, "answers": ANSWERS, "queries": QUERIES,
                                                  "median_ms": summary.reset_index().to_dict("records"),
                                                  "meta": common.run_metadata()})
    shutil.rmtree(WORK)


if __name__ == "__main__":
    main()
