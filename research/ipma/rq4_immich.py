"""RQ4(b): Immich, a self-hosted photo system, on the Gallagher photos (protocol section 7b).

Starts a fresh Immich (Docker, CPU), uploads the 589 photos, waits until every job queue is idle,
then reads every face Immich found (box + person cluster) and scores person-level retrieval:
for each Gallagher person, the Immich person with the best F1 against that person's labelled
faces (an oracle choice that favours Immich). Container memory and CPU are sampled with
`docker stats` every ~2 s.

Setup: put Immich v4.0.0's official docker-compose.yml and example.env (as .env, IMMICH_VERSION=v4.0.0)
in research/datasets/immich. On Windows, change three volume lines in the compose file so that
Immich's state lives in named volumes (deviation D6), and declare those volumes:
    immich-server:    - immich-library:/data          (was ${UPLOAD_LOCATION}:/data)
                      - immich-thumbs:/cache          (was ./cache:/cache)
    database:         - immich-pgdata:/var/lib/postgresql/data   (was ${DB_DATA_LOCATION}:...)
    volumes:          immich-library:, immich-thumbs:, immich-pgdata: (next to model-cache:)

  python research/ipma/rq4_immich.py --warmup             # once: downloads the models, not scored
  python research/ipma/rq4_immich.py --config default     # Immich as installed
  python research/ipma/rq4_immich.py --config faces-only  # other ML jobs (CLIP search, OCR, duplicates) off
  python research/ipma/rq4_immich.py --export-embeddings # after faces-only: Immich's embeddings (D8)

Writes results/ipma/rq4/immich_<config>_{faces.csv, people.csv, summary.json}.
"""

import argparse
import datetime as dt
import json
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import common

HERE = common.DATA / "immich"
API = "http://localhost:2283/api"
OUT = common.RESULTS / "rq4"


def compose(*args):
    subprocess.run(["docker", "compose", *args], cwd=HERE, check=True, capture_output=True)


def reset():
    """Remove all Immich state except the downloaded ML models (the model-cache volume), so that
    model downloads are not timed as processing (run --warmup once first)."""
    subprocess.run(["docker", "compose", "down"], cwd=HERE, capture_output=True)
    # Library, thumbnails and database are named volumes (the Postgres image refuses a Windows
    # bind mount); they are removed so that each run starts from an empty Immich.
    for volume in ("immich_immich-library", "immich_immich-thumbs", "immich_immich-pgdata"):
        subprocess.run(["docker", "volume", "rm", "-f", volume], capture_output=True)


def wait_ping(timeout=600):
    start = time.time()
    while time.time() - start < timeout:
        try:
            if requests.get(f"{API}/server/ping", timeout=3).json().get("res") == "pong":
                return time.time() - start
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError("Immich did not start")


class Stats:
    """Peak memory and CPU of the Immich containers from `docker stats`."""

    def __init__(self):
        self.samples, self.stop = [], threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        units = {"B": 1, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "kB": 1e3, "MB": 1e6, "GB": 1e9}
        while not self.stop.is_set():
            out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{json .}}"],
                                 capture_output=True, text=True).stdout
            now = time.time()
            for line in out.splitlines():
                row = json.loads(line)
                if not row["Name"].startswith("immich"):
                    continue
                match = re.match(r"\s*([\d.]+)\s*([A-Za-z]+)", row["MemUsage"].split("/")[0])
                number, unit = float(match.group(1)), match.group(2)
                self.samples.append({"t": now, "name": row["Name"], "mem_bytes": number * units.get(unit, 1),
                                     "cpu_percent": float(row["CPUPerc"].rstrip("%") or 0)})

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def summary(self):
        frame = pd.DataFrame(self.samples)
        if frame.empty:
            return {}
        per = frame.groupby("name")["mem_bytes"].max() / 2**20
        total = frame.groupby("t")["mem_bytes"].sum().max() / 2**20
        return {"peak_mem_total_mb": float(total), "peak_mem_by_container_mb": per.round(1).to_dict(),
                "mean_cpu_percent_total": float(frame.groupby("t")["cpu_percent"].sum().mean()),
                "samples": int(frame["t"].nunique())}


def session():
    body = {"email": "eval@example.invalid", "password": "limo-eval-only", "name": "eval"}
    requests.post(f"{API}/auth/admin-sign-up", json=body, timeout=30).raise_for_status()
    token = requests.post(f"{API}/auth/login", json={"email": body["email"], "password": body["password"]},
                          timeout=30).json()["accessToken"]
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {token}"
    return s


def configure(s, config):
    current = s.get(f"{API}/system-config", timeout=30).json()
    if config == "faces-only":
        ml = current["machineLearning"]
        for key in ("clip", "duplicateDetection", "ocr"):
            if key in ml and isinstance(ml[key], dict) and "enabled" in ml[key]:
                ml[key]["enabled"] = False
        s.put(f"{API}/system-config", json=current, timeout=30).raise_for_status()
        current = s.get(f"{API}/system-config", timeout=30).json()
    return current


def upload(s, photos):
    ids = {}
    for path in photos:
        stamp = dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc).isoformat()
        with open(path, "rb") as fh:
            r = s.post(f"{API}/assets", files={"assetData": (path.name, fh, "image/jpeg")},
                       data={"fileCreatedAt": stamp, "fileModifiedAt": stamp, "filename": path.name}, timeout=120)
        r.raise_for_status()
        ids[path.name] = r.json()["id"]
    return ids


def wait_idle(s, settle=3, timeout=7200):
    start, calm = time.time(), 0
    history = []
    while time.time() - start < timeout:
        queues = s.get(f"{API}/queues", timeout=30).json()
        busy = {q["name"]: q["statistics"]["active"] + q["statistics"]["waiting"] + q["statistics"]["delayed"]
                for q in queues}
        history.append({"t": round(time.time() - start, 1), **busy})
        calm = calm + 1 if not any(busy.values()) else 0
        if calm >= settle:
            return time.time() - start, history
        time.sleep(2)
    raise TimeoutError("Immich queues did not go idle")


def read_faces(s, ids, sizes):
    rows = []
    for name, asset in ids.items():
        for face in s.get(f"{API}/faces", params={"id": asset}, timeout=60).json():
            w, h = sizes[name]
            sx, sy = w / face["imageWidth"], h / face["imageHeight"]
            rows.append({"file": name, "top": face["boundingBoxY1"] * sy, "right": face["boundingBoxX2"] * sx,
                         "bottom": face["boundingBoxY2"] * sy, "left": face["boundingBoxX1"] * sx,
                         "person": (face.get("person") or {}).get("id"), "source": face.get("sourceType")})
    return pd.DataFrame(rows)


def score(faces):
    truth = common.gallagher_truth()
    detections = [{"file": r.file, "box": (r.top, r.right, r.bottom, r.left)} for r in faces.itertuples()]
    labels, matched = common.assign_gallagher(detections, truth)
    faces = faces.assign(label=labels)
    totals = pd.Series([t["person"] for t in truth]).value_counts()
    detected = faces["label"].value_counts()
    rows = []
    for person, n_det in detected.items():
        if n_det < 2:
            continue
        mine = faces["label"] == person
        best = {"f1": 0.0, "precision": np.nan, "recall": 0.0, "cluster": None, "cluster_size": 0}
        for cluster, group in faces[faces["person"].notna()].groupby("person"):
            hits = int((group["label"] == person).sum())
            if not hits:
                continue
            p, r, f1 = common.set_scores(hits, len(group), int(mine.sum()))
            if f1 > best["f1"]:
                best = {"f1": f1, "precision": p, "recall": r, "cluster": cluster, "cluster_size": len(group),
                        "recall_e2e": hits / totals[person]}
        rows.append({"person": person, "labelled_faces": int(totals[person]), "detected": int(n_det),
                     "unclustered": int((mine & faces["person"].isna()).sum()), **best})
    people = pd.DataFrame(rows)
    return faces, people, {"detections": len(faces), "detection_recall": len(matched) / len(truth),
                           "faces_in_a_cluster": int(faces["person"].notna().sum()),
                           "clusters": int(faces["person"].nunique()),
                           "people_scored": len(people),
                           "mean_best_f1": float(people["f1"].mean()),
                           "mean_best_precision": float(people["precision"].mean()),
                           "mean_best_recall": float(people["recall"].mean()),
                           "mean_best_recall_e2e": float(people["recall_e2e"].fillna(0).mean())}


EXPORT_SQL = (
    'COPY (SELECT a."originalFileName" AS file, f."imageWidth", f."imageHeight", '
    'f."boundingBoxX1", f."boundingBoxY1", f."boundingBoxX2", f."boundingBoxY2", '
    's.embedding::text AS embedding '
    'FROM asset_face f JOIN asset a ON a.id = f."assetId" JOIN face_search s ON s."faceId" = f.id '
    'WHERE f."deletedAt" IS NULL) TO STDOUT WITH CSV HEADER')


def export_embeddings():
    """Export every face Immich stored (box and 512-d embedding) from the database of the last run.

    The volumes are removed only at the start of the next run, so this reads the state left by the
    preceding --config run (faces-only in this study). The output holds biometric templates and is
    written to the git-ignored results/ipma/faces/ folder. Used by rq1_distances_immich.py (D8)."""
    compose("up", "-d", "database")
    try:
        for _ in range(60):
            if subprocess.run(["docker", "exec", "immich_postgres", "pg_isready", "-U", "postgres"],
                              capture_output=True).returncode == 0:
                break
            time.sleep(2)
        out = subprocess.run(["docker", "exec", "immich_postgres", "psql", "-U", "postgres", "-d", "immich",
                              "-c", EXPORT_SQL], capture_output=True, check=True).stdout
    finally:
        subprocess.run(["docker", "compose", "down"], cwd=HERE, capture_output=True)
    target = common.RESULTS / "faces" / "immich_faces_only_embeddings.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(out)
    print(f"{target.name}: {out.count(b'\n') - 1} faces")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["default", "faces-only"], default="default")
    parser.add_argument("--warmup", action="store_true",
                        help="upload 3 photos so Immich downloads its models, then stop (nothing is scored)")
    parser.add_argument("--export-embeddings", action="store_true",
                        help="export the faces and embeddings of the last run from Immich's database")
    args = parser.parse_args()
    if args.export_embeddings:
        export_embeddings()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    photos = common.gallagher_images()
    from PIL import Image
    sizes = {p.name: Image.open(p).size for p in photos}

    reset()
    compose("up", "-d")
    startup = wait_ping()
    time.sleep(10)  # let the machine-learning container finish starting
    s = session()
    config = configure(s, args.config)
    if args.warmup:
        upload(s, photos[:3])
        idle_s, _ = wait_idle(s)
        print(f"warm-up done in {idle_s:.0f} s; models cached")
        subprocess.run(["docker", "compose", "down"], cwd=HERE, capture_output=True)
        return
    with Stats() as stats:
        t0 = time.time()
        ids = upload(s, photos)
        upload_s = time.time() - t0
        idle_s, history = wait_idle(s)
        total_s = time.time() - t0
        first_pass = score(read_faces(s, ids, sizes))[2]
        # Immich defers faces that do not yet have enough similar faces; its scheduled job clusters
        # them later. The job is started once here (faces without a person only) and timed
        # separately, so that Immich is scored after it (deviation D5).
        t1 = time.time()
        s.put(f"{API}/jobs/facialRecognition", json={"command": "start", "force": False}, timeout=30).raise_for_status()
        extra_s, history2 = wait_idle(s)
        recluster_s = time.time() - t1
    faces = read_faces(s, ids, sizes)
    faces, people, result = score(faces)
    version = s.get(f"{API}/server/version", timeout=30).json()
    tag = f"immich_{args.config}"
    faces.to_csv(OUT / f"{tag}_faces.csv", index=False)
    people.to_csv(OUT / f"{tag}_people.csv", index=False)
    pd.DataFrame(history).to_csv(OUT / f"{tag}_queues.csv", index=False)
    summary = {"config": args.config, "immich_version": version, "photos": len(photos),
               "startup_s": startup, "upload_s": upload_s, "upload_to_idle_s": total_s,
               "extra_clustering_pass_s": recluster_s,
               "first_pass": {k: first_pass[k] for k in ("faces_in_a_cluster", "clusters", "mean_best_f1",
                                                         "mean_best_precision", "mean_best_recall")},
               **result, **stats.summary(),
               "ml_config": config.get("machineLearning"), "meta": common.run_metadata()}
    common.write_json(OUT / f"{tag}_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("ml_config", "meta")}, indent=2, default=str))
    subprocess.run(["docker", "compose", "down"], cwd=HERE, capture_output=True)


if __name__ == "__main__":
    main()
