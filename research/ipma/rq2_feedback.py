"""RQ2: simulated users answering yes/no about face matches (protocol section 5).

Models   M1 = v1.0.0 search (templates; a rejected face is excluded itself)
         M2 = shipped search_similar_faces (+ negative templates), tolerance fixed at 0.55
         M3 = M2 + learned per-person tolerance, applied when the app applies it
Selectors scan = answer shown results in display order; rand = a random shown result;
          rev  = LIMO's review dialog (doubtful_answers[:10] + review_candidates(limit=20))

The reference face stays in the searched collection, as in the app (it is an indexed face), but
it is never answered about and never scored.

Usage: python research/ipma/rq2_feedback.py --dataset gallagher [--budget 30] [--workers 16]
Writes results/ipma/rq2/<dataset>_curves.csv.gz (one row per session x condition x answers given)
and <dataset>_sessions.csv (one row per session x condition: AUC-F1, answers to F1 >= 0.9).
"""

import argparse
import collections
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

import common

G = {}  # per-worker globals: gallery, labels


def init(dataset):
    import legacy_v1
    from limo_project.engine import face_learning, vision_core
    data = common.load_faces(dataset)
    G["labels"] = np.array(data["labels"], dtype=object)
    G["enc"] = data["enc"]
    G["gallery"] = [{"embedding_id": i, "embedding": e} for i, e in enumerate(data["enc"])]
    G["fl"] = face_learning
    G["search_new"] = vision_core.search_similar_faces
    G["search_old"] = legacy_v1.search_similar_faces


def conditions():
    out = [("M0", "none", 0.0, True)]
    for model in ("M1", "M2", "M3"):
        for selector in ("scan", "rand", "rev"):
            out.append((model, selector, 0.0, True))
    for eps in (0.05, 0.10):
        for reask in (True, False):
            out.append(("M3", "rev", eps, reask))
    return out


def run_session(task):
    ref, model, selector, eps, reask, budget, seed = task
    fl, labels, gallery = G["fl"], G["labels"], G["gallery"]
    person = labels[ref]
    relevant = {i for i, l in enumerate(labels) if l == person and i != ref}
    reference = G["enc"][ref]
    rng = np.random.default_rng(seed)
    feedback = {}
    tolerance = fl.DEFAULT_TOLERANCE
    search = G["search_old"] if model == "M1" else G["search_new"]

    def results():
        return [m["embedding_id"] for m in search(reference, gallery, feedback, tolerance)]

    def score():
        shown = [i for i in results() if i != ref]
        hits = sum(i in relevant for i in shown)
        p, r, f1 = common.set_scores(hits, len(shown), len(relevant))
        return p, r, f1, len(shown)

    yes = 0  # "yes" answers given so far (diagnostic; re-answers count again)

    def answer(index):
        nonlocal yes
        truth = 1 if index in relevant else 0
        if eps and rng.random() < eps:
            truth = 1 - truth
        feedback[index] = truth
        yes += truth

    def labelled():
        return [gallery[i] for i in feedback]

    def relearn():
        nonlocal tolerance
        if model == "M3":
            learned = fl.learned_tolerance(reference, labelled(), feedback)
            tolerance = fl.DEFAULT_TOLERANCE if learned is None else learned

    curve = [score() + (tolerance, 0, 0)]
    given = 0
    stopped = False
    while given < budget and not stopped and model != "M0":
        if selector in ("scan", "rand"):
            shown = [i for i in results() if i != ref and i not in feedback]
            if not shown:
                stopped = True
                break
            pick = shown[0] if selector == "scan" else shown[int(rng.integers(len(shown)))]
            answer(pick)
            given += 1
            relearn()  # the grid applies the learned tolerance after every answer
            curve.append(score() + (tolerance, given, yes))
        else:
            dialog = []
            if reask:
                dialog += [item["embedding_id"] for item in
                           fl.doubtful_answers(reference, labelled(), feedback, tolerance)[:10]]
            dialog += [item["embedding_id"] for item in fl.review_candidates(reference, gallery, feedback, tolerance)]
            dialog = [i for i in dialog if i != ref]
            if not dialog:
                stopped = True
                break
            for pick in dialog:
                if given >= budget:
                    break
                answer(pick)
                given += 1
                curve.append(score() + (tolerance, given, yes))  # tolerance is applied when the dialog closes
            relearn()
            # the last point of a dialog is what the user sees once it closes and the tolerance is applied
            curve[-1] = score() + (tolerance, given, yes)
    while len(curve) < budget + 1:
        last = curve[-1]
        curve.append(last[:5] + (len(curve), last[6]))
    rows = []
    for k, (p, r, f1, n, tol, _, yes_so_far) in enumerate(curve):
        rows.append((ref, person, model, selector, eps, reask, k, p, r, f1, n, tol, stopped, yes_so_far))
    return rows


def sessions(dataset):
    data = common.load_faces(dataset)
    labels = data["labels"]
    detected = collections.Counter(l for l in labels if l is not None)
    rng = np.random.default_rng(common.SEED)
    refs = []
    if dataset == "gallagher":
        for person in sorted(p for p, n in detected.items() if n >= 2):
            faces = [i for i, l in enumerate(labels) if l == person]
            refs += sorted(rng.choice(faces, size=min(10, len(faces)), replace=False).tolist())
    else:
        for person in sorted(p for p, n in detected.items() if n >= 5):
            faces = [i for i, l in enumerate(labels) if l == person]
            refs.append(int(rng.choice(faces)))
    return refs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gallagher", "lfw"], required=True)
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="first N sessions only (smoke test)")
    args = parser.parse_args()

    refs = sessions(args.dataset)
    if args.limit:
        refs = refs[:args.limit]
    tasks = []
    for ref in refs:
        for c, (model, selector, eps, reask) in enumerate(conditions()):
            tasks.append((ref, model, selector, eps, reask, args.budget, common.SEED + 1000 * ref + c))
    started = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers, initializer=init, initargs=(args.dataset,)) as pool:
        rows = [row for chunk in pool.imap_unordered(run_session, tasks, chunksize=4) for row in chunk]
    elapsed = time.perf_counter() - started

    curves = pd.DataFrame(rows, columns=["ref", "person", "model", "selector", "eps", "reask", "answers",
                                         "precision", "recall", "f1", "returned", "tolerance", "stopped", "yes_so_far"])
    curves.sort_values(["model", "selector", "eps", "reask", "ref", "answers"], inplace=True)
    keys = ["ref", "person", "model", "selector", "eps", "reask"]
    per = []
    for key, group in curves.groupby(keys, sort=False):
        f1 = group.sort_values("answers")["f1"].to_numpy()
        reach = np.nonzero(f1 >= 0.9)[0]
        per.append(dict(zip(keys, key), auc_f1=float(f1.mean()), f1_0=f1[0], f1_5=f1[5], f1_10=f1[10],
                        f1_20=f1[20], f1_30=f1[30], answers_to_f1_90=int(reach[0]) if len(reach) else args.budget + 1,
                        stopped_early=bool(group["stopped"].iloc[0])))
    out = common.RESULTS / "rq2"
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    curves.to_csv(out / f"{args.dataset}_curves{suffix}.csv.gz", index=False)
    per = pd.DataFrame(per)
    per.to_csv(out / f"{args.dataset}_sessions{suffix}.csv", index=False)
    common.write_json(out / f"{args.dataset}_run{suffix}.json",
                      common.run_metadata(dataset=args.dataset, sessions=len(refs), budget=args.budget,
                                          elapsed_s=elapsed, conditions=conditions()))
    summary = per.groupby(["model", "selector", "eps", "reask"])[
        ["auc_f1", "f1_0", "f1_10", "f1_30", "answers_to_f1_90"]].mean()
    pd.set_option("display.width", 200)
    print(f"{len(refs)} sessions, {elapsed:.0f} s")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
