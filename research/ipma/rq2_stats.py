"""RQ2 statistics, as pre-registered (protocol section 5).

Paired two-sided Wilcoxon signed-rank tests on per-session AUC-F1, Holm-corrected across the
family of comparisons; effect size = median paired difference with a 95% bootstrap CI that
resamples people (sessions are clustered by person on Gallagher).

Usage: python research/ipma/rq2_stats.py --dataset gallagher
Writes results/ipma/rq2/<dataset>_tests.csv and <dataset>_conditions.csv.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import common

COMPARISONS = [
    # (label, condition A, condition B); each condition = (model, selector, eps, reask)
    ("M2 vs M1 | rev", ("M2", "rev", 0.0, True), ("M1", "rev", 0.0, True)),
    ("M3 vs M2 | rev", ("M3", "rev", 0.0, True), ("M2", "rev", 0.0, True)),
    ("M2 vs M1 | scan", ("M2", "scan", 0.0, True), ("M1", "scan", 0.0, True)),
    ("M3 vs M2 | scan", ("M3", "scan", 0.0, True), ("M2", "scan", 0.0, True)),
    ("rev vs scan | M3", ("M3", "rev", 0.0, True), ("M3", "scan", 0.0, True)),
    ("rev vs rand | M3", ("M3", "rev", 0.0, True), ("M3", "rand", 0.0, True)),
    ("scan vs rand | M3", ("M3", "scan", 0.0, True), ("M3", "rand", 0.0, True)),
    ("reask vs none | eps=0.05", ("M3", "rev", 0.05, True), ("M3", "rev", 0.05, False)),
    ("reask vs none | eps=0.10", ("M3", "rev", 0.10, True), ("M3", "rev", 0.10, False)),
]


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def cond(frame, c):
    model, selector, eps, reask = c
    sel = frame[(frame.model == model) & (frame.selector == selector) & np.isclose(frame.eps, eps)
                & (frame.reask == reask)]
    return sel.set_index("ref")


def median_diff_ci(diff, people, reps=10000):
    keys, inverse = np.unique(people, return_inverse=True)
    groups = [diff[inverse == k] for k in range(len(keys))]
    rng = np.random.default_rng(common.SEED)
    boots = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
             for _ in range(reps)]
    return float(np.median(diff)), *map(float, np.percentile(boots, [2.5, 97.5]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    folder = common.RESULTS / "rq2"
    frame = pd.read_csv(folder / f"{args.dataset}_sessions.csv")
    rows = []
    for label, a, b in COMPARISONS:
        A, B = cond(frame, a), cond(frame, b)
        joined = A[["auc_f1", "person"]].join(B[["auc_f1"]], rsuffix="_b", how="inner")
        diff = (joined["auc_f1"] - joined["auc_f1_b"]).to_numpy()
        nonzero = diff[diff != 0]
        stat, p = wilcoxon(nonzero) if len(nonzero) else (np.nan, 1.0)
        med, lo, hi = median_diff_ci(diff, joined["person"].to_numpy())
        rows.append({"comparison": label, "sessions": len(diff), "mean_a": joined["auc_f1"].mean(),
                     "mean_b": joined["auc_f1_b"].mean(), "mean_diff": diff.mean(), "median_diff": med,
                     "median_diff_ci_low": lo, "median_diff_ci_high": hi, "a_better": int((diff > 0).sum()),
                     "b_better": int((diff < 0).sum()), "ties": int((diff == 0).sum()), "wilcoxon_W": stat,
                     "p": p})
    tests = pd.DataFrame(rows)
    tests["p_holm"] = holm(tests["p"])
    tests.to_csv(folder / f"{args.dataset}_tests.csv", index=False)

    conditions = []
    for key, group in frame.groupby(["model", "selector", "eps", "reask"]):
        auc = common.cluster_bootstrap(group["auc_f1"], group["person"])
        row = dict(zip(["model", "selector", "eps", "reask"], key))
        row.update({"sessions": len(group), "auc_f1": auc[0], "auc_ci_low": auc[1], "auc_ci_high": auc[2],
                    "f1_0": group.f1_0.mean(), "f1_5": group.f1_5.mean(), "f1_10": group.f1_10.mean(),
                    "f1_20": group.f1_20.mean(), "f1_30": group.f1_30.mean(),
                    "reached_f1_90": float((group.answers_to_f1_90 <= 30).mean()),
                    "median_answers_to_f1_90_if_reached": float(group.loc[group.answers_to_f1_90 <= 30,
                                                                          "answers_to_f1_90"].median()),
                    "stopped_early": float(group.stopped_early.mean())})
        conditions.append(row)
    conditions = pd.DataFrame(conditions)
    conditions.to_csv(folder / f"{args.dataset}_conditions.csv", index=False)
    pd.set_option("display.width", 250)
    print(conditions.round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
