"""Exploratory (deviation D8): the RQ1 distance analysis repeated on Immich's own face embeddings
(InsightFace buffalo_l, ArcFace, 512-d), exported from the Immich database after the faces-only run
by `rq4_immich.py --export-embeddings` into results/ipma/faces/immich_faces_only_embeddings.csv.

Faces are matched to the Gallagher labels exactly as in rq4_immich.py. Distances are cosine
distances, Immich's own measure; its clustering cut-off is maxDistance = 0.5.

Writes results/ipma/rq1/distances_immich.json.
"""

import json
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

import common

SRC = common.RESULTS / "faces" / "immich_faces_only_embeddings.csv"
TOP3 = {"g01", "g02", "g03"}


def labelled_embeddings():
    """Labels and unit-normalised Immich embeddings of the labelled faces Immich detected."""
    a = pd.read_csv(SRC)
    sizes = {}
    from PIL import Image
    for p in common.gallagher_images():
        sizes[p.name] = Image.open(p).size
    detections = []
    for r in a.itertuples():
        w, h = sizes[r.file]
        sx, sy = w / r.imageWidth, h / r.imageHeight
        detections.append({"file": r.file, "box": (r.boundingBoxY1 * sy, r.boundingBoxX2 * sx,
                                                   r.boundingBoxY2 * sy, r.boundingBoxX1 * sx)})
    labels, _ = common.assign_gallagher(detections, common.gallagher_truth())
    keep = [i for i, lab in enumerate(labels) if lab is not None]
    lab = np.array([labels[i] for i in keep])
    emb = np.array([json.loads(a.embedding.iloc[i]) for i in keep], dtype=np.float64)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return lab, emb


def pairs():
    """Cosine distances of all same-person and different-person pairs of labelled faces."""
    lab, emb = labelled_embeddings()
    dist = 1.0 - emb @ emb.T
    iu = np.triu_indices(len(lab), 1)
    d, same = dist[iu], lab[iu[0]] == lab[iu[1]]
    return d[same], d[~same]


def main():
    lab, emb = labelled_embeddings()
    dist = 1.0 - emb @ emb.T
    iu = np.triu_indices(len(lab), 1)
    d, la, lb = dist[iu], lab[iu[0]], lab[iu[1]]
    same = la == lb
    in_top = np.isin(la, list(TOP3)) & np.isin(lb, list(TOP3))
    none_top = ~np.isin(la, list(TOP3)) & ~np.isin(lb, list(TOP3))
    out = {"labelled_faces": int(len(lab)), "same_pairs": int(same.sum()), "different_pairs": int((~same).sum())}
    for cut in (0.3, 0.4, 0.5, 0.6):
        diff_close = (~same) & (d <= cut)
        pairs = Counter(tuple(sorted(p)) for p in zip(la[diff_close], lb[diff_close]))
        out[f"cut_{cut}"] = {
            "tmr": float((d[same] <= cut).mean()),
            "fmr": float((d[~same] <= cut).mean()),
            "fmr_among_top3": float((d[~same & in_top] <= cut).mean()),
            "fmr_without_top3": float((d[~same & none_top] <= cut).mean()),
            "share_of_close_pairs_within_top3": float((diff_close & in_top).sum() / max(diff_close.sum(), 1)),
            "closest_person_pairs": [[a_, b_, n] for (a_, b_), n in pairs.most_common(5)],
        }
    q = lambda x: [float(v) for v in np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])]
    out["quantiles_same"] = q(d[same])
    out["quantiles_different"] = q(d[~same])
    out["quantiles_different_top3"] = q(d[~same & in_top])
    common.write_json(common.RESULTS / "rq1" / "distances_immich.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
