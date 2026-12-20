"""LFW 10-fold verification on the official 6,000 pairs (protocol section 4, sanity check).

A photo's encoding is the labelled (centred) detection. In each fold the threshold is chosen on
the other nine folds and tested on the held-out fold. Pairs with a missing detection count as
errors; accuracy on pairs where both faces were detected is reported separately.

Usage: python research/ipma/lfw_verify.py [--backend dlib_hog] [--max-edge 1024]
"""

import argparse

import numpy as np
import pandas as pd

import common


def read_pairs():
    lines = common.LFW_PAIRS.read_text().splitlines()
    folds, per = map(int, lines[0].split())
    pairs = []
    rows = lines[1:]
    for fold in range(folds):
        block = rows[fold * 2 * per:(fold + 1) * 2 * per]
        for i, line in enumerate(block):
            parts = line.split()
            if i < per:
                name, a, b = parts
                pairs.append((fold, f"{name}/{name}_{int(a):04d}.jpg", f"{name}/{name}_{int(b):04d}.jpg", 1))
            else:
                n1, a, n2, b = parts
                pairs.append((fold, f"{n1}/{n1}_{int(a):04d}.jpg", f"{n2}/{n2}_{int(b):04d}.jpg", 0))
    return pairs


def best_threshold(dist, same):
    order = np.sort(np.unique(dist))
    cuts = np.concatenate([[order[0] - 1e-6], (order[:-1] + order[1:]) / 2, [order[-1] + 1e-6]])
    acc = [((dist <= c) == same).mean() for c in cuts]
    return float(cuts[int(np.argmax(acc))])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="dlib_hog")
    parser.add_argument("--max-edge", type=int, default=1024)
    args = parser.parse_args()
    data = common.load_faces("lfw", args.backend, args.max_edge)
    by_file = {f: data["enc"][i] for i, (f, l) in enumerate(zip(data["files"], data["labels"])) if l is not None}

    pairs = read_pairs()
    fold = np.array([p[0] for p in pairs])
    same = np.array([p[3] for p in pairs], dtype=bool)
    ok = np.array([p[1] in by_file and p[2] in by_file for p in pairs])
    dist = np.array([np.linalg.norm(by_file[p[1]] - by_file[p[2]]) if k else np.nan for p, k in zip(pairs, ok)])

    fold_rows = []
    for k in range(10):
        train = (fold != k) & ok
        thr = best_threshold(dist[train], same[train])
        test = fold == k
        correct = np.where(ok[test], (dist[test] <= thr) == same[test], False)
        tested_ok = test & ok
        fold_rows.append({"fold": k, "threshold": thr,
                          "accuracy_all_pairs": correct.mean(),
                          "accuracy_detected_pairs": ((dist[tested_ok] <= thr) == same[tested_ok]).mean(),
                          "pairs_missing_detection": int((test & ~ok).sum())})
    folds = pd.DataFrame(fold_rows)
    fixed = {t: ((dist[ok] <= t) == same[ok]).mean() for t in (0.5, 0.55, 0.6)}
    summary = {
        "backend": args.backend, "max_edge": args.max_edge,
        "mean_accuracy_all_pairs": folds["accuracy_all_pairs"].mean(),
        "sd_accuracy_all_pairs": folds["accuracy_all_pairs"].std(ddof=1),
        "mean_accuracy_detected_pairs": folds["accuracy_detected_pairs"].mean(),
        "sd_accuracy_detected_pairs": folds["accuracy_detected_pairs"].std(ddof=1),
        "mean_threshold": folds["threshold"].mean(),
        "pairs_missing_detection": int((~ok).sum()),
        "threshold_all_pairs": best_threshold(dist[ok], same[ok]),
        **{f"accuracy_detected_at_{t}": v for t, v in fixed.items()},
    }
    out = common.RESULTS / "lfw_verification"
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / f"{data['tag']}_folds.csv", index=False)
    pd.DataFrame([summary]).to_csv(out / f"{data['tag']}_summary.csv", index=False)
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
