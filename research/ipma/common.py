"""Shared helpers for the IPMA evaluation: paths, datasets, ground truth, metrics, bootstrap.

Every experiment script imports LIMO's engine from this checkout, so what is measured is the
shipped code, not a reimplementation.
"""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DATA = REPO / "research" / "datasets"
RESULTS = REPO / "results" / "ipma"
FACES = RESULTS / "faces"  # extracted detections and encodings (large, git-ignored)
SEED = 20261220

GALLAGHER = DATA / "gallagher"
LFW = DATA / "lfw" / "lfw"
LFW_PAIRS = DATA / "lfw" / "pairs.txt"
COCO = DATA / "val2017"
MODELS = DATA / "models"


# ----------------------------------------------------------------------------- datasets

def gallagher_images():
    return sorted(p for p in (GALLAGHER / "images").iterdir() if p.suffix.lower() == ".jpg")


def gallagher_truth():
    """Labelled faces: list of dicts with file, left/right eye (x, y) in original pixels, person."""
    faces = []
    for line in (GALLAGHER / "GallagherDatasetGT.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) != 6:
            continue
        name, x1, y1, x2, y2, person = parts
        faces.append({"file": name, "eye1": (float(x1), float(y1)), "eye2": (float(x2), float(y2)),
                      "person": f"g{int(person):02d}"})
    return faces


def lfw_images():
    return sorted(LFW.glob("*/*.jpg"))


def lfw_person(path):
    return Path(path).parent.name


# ----------------------------------------------------------------------------- ground truth

def inside(point, box):
    """box is (top, right, bottom, left) in the same pixel space as point (x, y)."""
    x, y = point
    top, right, bottom, left = box
    return left <= x <= right and top <= y <= bottom


def box_centre(box):
    top, right, bottom, left = box
    return (left + right) / 2.0, (top + bottom) / 2.0


def assign_gallagher(detections, truth):
    """Label detected faces with Gallagher people, one-to-one.

    detections: list of dicts with file and box (original pixels). Returns (labels, matched_truth)
    where labels[i] is a person id or None (unknown face) and matched_truth is the set of indices
    of labelled faces that some detection found.
    """
    by_file = {}
    for index, face in enumerate(truth):
        by_file.setdefault(face["file"], []).append(index)
    labels = [None] * len(detections)
    matched = set()
    det_by_file = {}
    for index, det in enumerate(detections):
        det_by_file.setdefault(det["file"], []).append(index)
    for name, det_indices in det_by_file.items():
        candidates = []
        for di in det_indices:
            box = detections[di]["box"]
            cx, cy = box_centre(box)
            for ti in by_file.get(name, []):
                face = truth[ti]
                if inside(face["eye1"], box) and inside(face["eye2"], box):
                    mx = (face["eye1"][0] + face["eye2"][0]) / 2
                    my = (face["eye1"][1] + face["eye2"][1]) / 2
                    candidates.append((np.hypot(mx - cx, my - cy), di, ti))
        candidates.sort()
        used_d, used_t = set(), set()
        for _, di, ti in candidates:
            if di in used_d or ti in used_t:
                continue
            used_d.add(di)
            used_t.add(ti)
            labels[di] = truth[ti]["person"]
            matched.add(ti)
    return labels, matched


def assign_lfw(detections, image_sizes):
    """The detection containing the image centre (nearest centre on ties) is the named person."""
    labels = [None] * len(detections)
    det_by_file = {}
    for index, det in enumerate(detections):
        det_by_file.setdefault(det["file"], []).append(index)
    found = set()
    for name, indices in det_by_file.items():
        w, h = image_sizes[name]
        centre = (w / 2.0, h / 2.0)
        best = None
        for di in indices:
            box = detections[di]["box"]
            if inside(centre, box):
                cx, cy = box_centre(box)
                d = np.hypot(cx - centre[0], cy - centre[1])
                if best is None or d < best[0]:
                    best = (d, di)
        if best is not None:
            labels[best[1]] = lfw_person(name)
            found.add(name)
    return labels, found


# ----------------------------------------------------------------------------- loading extracted faces

def load_faces(dataset, backend="dlib_hog", max_edge=1024):
    """Detections, encodings and ground-truth labels for one extraction run."""
    tag = f"{dataset}_{backend}_{max_edge}"
    data = np.load(FACES / f"{tag}.npz", allow_pickle=False)
    files = data["name"].tolist()
    boxes = data["box"]
    detections = [{"file": f, "box": tuple(b)} for f, b in zip(files, boxes)]
    meta = json.loads((FACES / f"{tag}.json").read_text())
    if dataset == "gallagher":
        truth = gallagher_truth()
        labels, matched = assign_gallagher(detections, truth)
        totals = {}
        for face in truth:
            totals[face["person"]] = totals.get(face["person"], 0) + 1
        n_truth = len(truth)
        n_found = len(matched)
    else:
        sizes = {k: tuple(v) for k, v in meta["image_sizes"].items()}
        labels, found = assign_lfw(detections, sizes)
        totals = {}
        for name in sizes:
            person = lfw_person(name)
            totals[person] = totals.get(person, 0) + 1
        n_truth = len(sizes)
        n_found = len(found)
    return {
        "tag": tag, "files": files, "boxes": boxes, "enc": data["enc"].astype(np.float64),
        "labels": labels, "totals": totals, "n_truth": n_truth, "n_found": n_found, "meta": meta,
    }


# ----------------------------------------------------------------------------- metrics

def average_precision(relevant_sorted, n_relevant):
    """AP of a ranked list of booleans, normalised by n_relevant (which may exceed hits in the list)."""
    if n_relevant == 0:
        return np.nan
    rel = np.asarray(relevant_sorted, dtype=bool)
    hits = np.cumsum(rel)
    ranks = np.arange(1, len(rel) + 1)
    return float((hits[rel] / ranks[rel]).sum() / n_relevant)


def ndcg_at(relevant_sorted, n_relevant, k=10):
    rel = np.asarray(relevant_sorted[:k], dtype=float)
    discounts = 1.0 / np.log2(np.arange(2, len(rel) + 2))
    dcg = float((rel * discounts).sum())
    ideal = float(discounts[:min(k, n_relevant)].sum())
    return dcg / ideal if ideal else np.nan


def set_scores(retrieved_relevant, retrieved_total, n_relevant):
    """precision (nan when nothing retrieved), recall, F1 (0 when nothing retrieved)."""
    precision = retrieved_relevant / retrieved_total if retrieved_total else np.nan
    recall = retrieved_relevant / n_relevant if n_relevant else np.nan
    if retrieved_total == 0 or retrieved_relevant == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def cluster_bootstrap(values, clusters, stat=np.nanmean, reps=10000, seed=SEED, macro=False):
    """Point estimate and 95% CI, resampling clusters (people) with replacement.

    macro=False: the statistic over all observations in the resampled clusters.
    macro=True: the mean over resampled clusters of each cluster's mean.
    """
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    keys, inverse = np.unique(clusters, return_inverse=True)
    groups = [values[inverse == k] for k in range(len(keys))]
    rng = np.random.default_rng(seed)
    if macro:
        means = np.array([np.nanmean(g) for g in groups])
        point = float(np.nanmean(means))
        boots = [np.nanmean(means[rng.integers(0, len(means), len(means))]) for _ in range(reps)]
    else:
        point = float(stat(values))
        boots = []
        for _ in range(reps):
            pick = rng.integers(0, len(groups), len(groups))
            boots.append(stat(np.concatenate([groups[i] for i in pick])))
    low, high = np.nanpercentile(boots, [2.5, 97.5])
    return point, float(low), float(high)


# ----------------------------------------------------------------------------- run metadata

def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def git_dirty():
    try:
        out = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain", "--", "limo_project"],
                                      text=True)
        return bool(out.strip())
    except Exception:
        return None


def run_metadata(**extra):
    import cv2
    import dlib
    import psutil
    meta = {
        "commit": git_commit(),
        "engine_dirty": git_dirty(),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "dlib": dlib.__version__,
        "seed": SEED,
    }
    meta.update(extra)
    return meta


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
