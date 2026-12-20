"""RQ1: leave-one-out query-by-example face retrieval (protocol section 4).

For every labelled detected face whose person has another labelled detected face, rank every
other detected face of the collection by distance to it, as LIMO's search does with no answers.

Usage: python research/ipma/rq1_retrieval.py --dataset gallagher [--backend dlib_hog] [--max-edge 1024]
                                             [--tolerance 0.55]
Writes results/ipma/rq1/<tag>_queries.csv and <tag>_summary.csv.
"""

import argparse
import collections

import numpy as np
import pandas as pd

import common

METRICS = ["ap", "ap_e2e", "p10", "ndcg10", "rprec", "set_precision", "set_recall", "set_recall_e2e",
           "set_f1", "set_f1_e2e", "returned", "empty"]


def pairwise(queries, gallery):
    """Euclidean distances, queries x gallery, in float64."""
    q2 = (queries ** 2).sum(1)[:, None]
    g2 = (gallery ** 2).sum(1)[None, :]
    return np.sqrt(np.maximum(q2 + g2 - 2 * queries @ gallery.T, 0.0))


def evaluate(data, tolerance):
    enc, labels, totals = data["enc"], np.array(data["labels"], dtype=object), data["totals"]
    detected = collections.Counter(l for l in labels if l is not None)
    queries = [i for i, l in enumerate(labels) if l is not None and detected[l] >= 2]
    rows = []
    for start in range(0, len(queries), 256):
        batch = queries[start:start + 256]
        dist = pairwise(enc[batch], enc)
        for row, q in zip(dist, batch):
            person = labels[q]
            row = row.copy()
            row[q] = np.inf
            order = np.argsort(row, kind="stable")[:-1]  # drop the query itself (inf, last)
            rel = labels[order] == person
            n_det = detected[person] - 1
            n_all = totals[person] - 1
            within = row[order] <= tolerance
            hits = int((rel & within).sum())
            returned = int(within.sum())
            p, r, f1 = common.set_scores(hits, returned, n_det)
            _, r_e2e, f1_e2e = common.set_scores(hits, returned, n_all)
            rows.append({
                "query": q, "person": person,
                "ap": common.average_precision(rel, n_det),
                "ap_e2e": common.average_precision(rel, n_all),
                "p10": rel[:10].mean(),
                "ndcg10": common.ndcg_at(rel, n_det, 10),
                "rprec": rel[:n_det].mean(),
                "set_precision": p, "set_recall": r, "set_recall_e2e": r_e2e,
                "set_f1": f1, "set_f1_e2e": f1_e2e,
                "returned": returned, "empty": float(returned == 0),
                "n_relevant_detected": n_det, "n_relevant_all": n_all,
            })
    return pd.DataFrame(rows)


def summarise(frame, data, tolerance):
    out = []
    for metric in METRICS:
        mean, lo, hi = common.cluster_bootstrap(frame[metric], frame["person"])
        macro, mlo, mhi = common.cluster_bootstrap(frame[metric], frame["person"], macro=True)
        out.append({"metric": metric, "query_mean": mean, "ci_low": lo, "ci_high": hi,
                    "identity_macro": macro, "macro_ci_low": mlo, "macro_ci_high": mhi})
    summary = pd.DataFrame(out)
    summary.attrs = {}
    extra = pd.DataFrame([
        {"metric": "detection_recall", "query_mean": data["n_found"] / data["n_truth"]},
        {"metric": "queries", "query_mean": len(frame)},
        {"metric": "people_queried", "query_mean": frame["person"].nunique()},
        {"metric": "detections", "query_mean": len(data["labels"])},
        {"metric": "unknown_detections", "query_mean": sum(l is None for l in data["labels"])},
        {"metric": "tolerance", "query_mean": tolerance},
    ])
    return pd.concat([summary, extra], ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gallagher", "lfw"], required=True)
    parser.add_argument("--backend", default="dlib_hog")
    parser.add_argument("--max-edge", type=int, default=1024)
    parser.add_argument("--tolerance", type=float, default=0.55)
    parser.add_argument("--exclude-unknown", action="store_true",
                        help="sensitivity analysis: drop unlabelled detections from the searched collection")
    args = parser.parse_args()
    data = common.load_faces(args.dataset, args.backend, args.max_edge)
    if args.exclude_unknown:
        keep = [i for i, l in enumerate(data["labels"]) if l is not None]
        data = {**data, "enc": data["enc"][keep], "labels": [data["labels"][i] for i in keep],
                "files": [data["files"][i] for i in keep], "boxes": data["boxes"][keep]}
    frame = evaluate(data, args.tolerance)
    out = common.RESULTS / "rq1"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{data['tag']}_t{args.tolerance:.2f}" + ("_known_only" if args.exclude_unknown else "")
    frame.to_csv(out / f"{tag}_queries.csv", index=False)
    summary = summarise(frame, data, args.tolerance)
    summary.to_csv(out / f"{tag}_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(tag)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
