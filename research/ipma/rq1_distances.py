"""Distance distributions between labelled faces (supports RQ1 and Figure 'distances').

Gallagher: every pair of labelled detected faces (exhaustive).
LFW: every same-person pair, and 2,000,000 seeded random different-person pairs.
For each dataset and backend, writes the share of same-person pairs accepted (true match rate) and
of different-person pairs accepted (false match rate) at a set of cut-offs, plus quantiles.

Also, for Gallagher: how many unknown detections lie within 0.35 / 0.40 of a labelled face
(the reason for deviation D1).

Usage: python research/ipma/rq1_distances.py
Writes results/ipma/rq1/distances.csv, distance_quantiles.csv, unknown_near_labelled.json.
"""

import numpy as np
import pandas as pd

import common

CUTS = {"dlib": [0.40, 0.45, 0.50, 0.55, 0.60, 0.623, 0.65], "sface": [1.0, 1.1, 1.169, 1.2, 1.3]}


def person_pairs(lab, a, b, d, same):
    """Gallagher: which pairs of people the different-person pairs within 0.55 come from."""
    swap = lab[a] > lab[b]
    first, second = np.where(swap, lab[b], lab[a]), np.where(swap, lab[a], lab[b])
    df = pd.DataFrame({"p1": first[~same], "p2": second[~same], "close": d[~same] <= 0.55})
    g = df.groupby(["p1", "p2"])["close"].agg(pairs="size", within_055="sum").reset_index()
    g["share_within"] = g.within_055 / g.pairs
    g["share_of_all_close"] = g.within_055 / g.within_055.sum()
    g.sort_values("within_055", ascending=False).to_csv(common.RESULTS / "rq1" / "gallagher_close_person_pairs.csv",
                                                       index=False)
    top3 = {"g01", "g02", "g03"}
    rest = ~(df.p1.isin(top3) | df.p2.isin(top3))
    common.write_json(common.RESULTS / "rq1" / "gallagher_fmr_without_top3.json", {
        "note": "different-person pairs with neither face from g01, g02 or g03 (the three most frequent people)",
        "pairs": int(rest.sum()), "false_match_rate_at_0.55": float(df.close[rest].mean()),
        "pairs_among_top3": int((df.p1.isin(top3) & df.p2.isin(top3)).sum()),
        "false_match_rate_among_top3": float(df.close[df.p1.isin(top3) & df.p2.isin(top3)].mean())})


def pairs(dataset, backend, rng):
    faces = common.load_faces(dataset, backend)
    keep = [i for i, l in enumerate(faces["labels"]) if l is not None]
    enc = faces["enc"][keep]
    lab = np.array([faces["labels"][i] for i in keep])
    if dataset == "gallagher":
        a, b = np.triu_indices(len(keep), 1)
        d = np.linalg.norm(enc[a] - enc[b], axis=1)
        same = lab[a] == lab[b]
        if backend == "dlib_hog":
            person_pairs(lab, a, b, d, same)
        return d[same], d[~same], faces
    groups = {}
    for i, l in enumerate(lab):
        groups.setdefault(l, []).append(i)
    sa, sb = [], []
    for members in groups.values():
        if len(members) > 1:
            m = np.array(members)
            ii, jj = np.triu_indices(len(m), 1)
            sa.append(m[ii]); sb.append(m[jj])
    sa, sb = np.concatenate(sa), np.concatenate(sb)
    same_d = np.concatenate([np.linalg.norm(enc[sa[k:k + 500_000]] - enc[sb[k:k + 500_000]], axis=1)
                             for k in range(0, len(sa), 500_000)])
    a = rng.integers(0, len(keep), 2_400_000)
    b = rng.integers(0, len(keep), 2_400_000)
    ok = lab[a] != lab[b]
    a, b = a[ok][:2_000_000], b[ok][:2_000_000]
    diff_d = np.linalg.norm(enc[a] - enc[b], axis=1)
    return same_d, diff_d, faces


def main():
    rng = np.random.default_rng(common.SEED)
    rows, quant = [], []
    for dataset in ("gallagher", "lfw"):
        for backend in ("dlib_hog", "sface"):
            same, diff, faces = pairs(dataset, backend, rng)
            family = "sface" if backend == "sface" else "dlib"
            for cut in CUTS[family]:
                rows.append({"dataset": dataset, "backend": backend, "cutoff": cut,
                             "same_pairs": len(same), "different_pairs": len(diff),
                             "true_match_rate": float((same <= cut).mean()),
                             "false_match_rate": float((diff <= cut).mean())})
            for kind, d in (("same", same), ("different", diff)):
                q = np.quantile(d, [0.05, 0.25, 0.5, 0.75, 0.95])
                quant.append({"dataset": dataset, "backend": backend, "pairs": kind, "n": len(d),
                              **{f"q{p}": float(v) for p, v in zip((5, 25, 50, 75, 95), q)}})
            if dataset == "gallagher" and backend == "dlib_hog":
                labelled = np.array([l is not None for l in faces["labels"]])
                enc = faces["enc"]
                nearest = np.min(np.linalg.norm(enc[~labelled][:, None, :] - enc[labelled][None, :, :], axis=2), axis=1)
                common.write_json(common.RESULTS / "rq1" / "unknown_near_labelled.json", {
                    "unknown_detections": int((~labelled).sum()),
                    "within_0.35": int((nearest <= 0.35).sum()), "within_0.40": int((nearest <= 0.40).sum()),
                    "within_0.55": int((nearest <= 0.55).sum()), "meta": common.run_metadata()})
            print(dataset, backend, "done")
    pd.DataFrame(rows).to_csv(common.RESULTS / "rq1" / "distances.csv", index=False)
    pd.DataFrame(quant).to_csv(common.RESULTS / "rq1" / "distance_quantiles.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(quant).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
