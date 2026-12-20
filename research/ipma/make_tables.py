"""LaTeX tables for the manuscript, generated only from files under results/ipma.

Usage: python research/ipma/make_tables.py [--out DIR]
A table is skipped (with a message) when its results do not exist yet.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

import common

R = common.RESULTS


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def ci(row, key, low="ci_low", high="ci_high"):
    return f"{row[key]:.3f} [{row[low]:.2f}, {row[high]:.2f}]"


def write(out, name, body):
    # shrink a table only when it is wider than the text block
    body = body.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}")
    body = body.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}")
    (out / f"{name}.tex").write_text(body, encoding="utf-8", newline="\n")
    print(name)


RQ1_RUNS = [
    ("gallagher_dlib_hog_1024_t0.55", "Gallagher", "LIMO (dlib HOG), 1024\\,px"),
    ("gallagher_dlib_hog_1024_t0.55_known_only", "Gallagher", "\\quad unknown faces removed (D1)"),
    ("gallagher_dlib_hog_1024_t0.62", "Gallagher", "\\quad cut-off 0.623 (LFW-optimal)"),
    ("gallagher_dlib_hog_2048_t0.55", "Gallagher", "LIMO (dlib HOG), 2048\\,px"),
    ("gallagher_dlib_cnn_1024_t0.55", "Gallagher", "dlib CNN detector"),
    ("gallagher_sface_1024_t1.17", "Gallagher", "YuNet + SFace"),
    ("lfw_dlib_hog_1024_t0.55", "LFW", "LIMO (dlib HOG), 1024\\,px"),
    ("lfw_dlib_cnn_1024_t0.55", "LFW", "dlib CNN detector"),
    ("lfw_sface_1024_t1.17", "LFW", "YuNet + SFace"),
]


def table_rq1(out):
    lines = []
    last = None
    for tag, dataset, label in RQ1_RUNS:
        path = R / "rq1" / f"{tag}_summary.csv"
        if not path.exists():
            print("  missing", tag)
            continue
        d = pd.read_csv(path, index_col=0)
        q = d["query_mean"]
        if dataset != last:
            if last is not None:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{dataset}}}}}\\\\")
            last = dataset
        lines.append(" & ".join([
            label, f"{q['detection_recall']:.3f}", f"{int(q['queries']):,}", f3(q["ap"]), f3(q["ndcg10"]),
            f3(q["rprec"]), f3(q["set_precision"]), f3(q["set_recall"]), f3(q["set_recall_e2e"]),
            f3(q["set_f1"])]) + "\\\\")
    body = r"""\begin{table*}[t]
\centering
\caption{RQ1: query-by-example retrieval, leave-one-out over every labelled detected face (mean over
queries). Set metrics describe the faces shown at the cut-off (0.55 for the dlib encoder, 1.169 for
SFace, both chosen on LFW). Det.\ rec.: share of labelled faces detected; R$_{\mathrm{e2e}}$: recall over all
labelled faces, missed detections included.}
\label{tab:rq1}
\small
\begin{tabular}{lrrrrrrrrr}
\toprule
Configuration & Det.\ rec. & Queries & AP & nDCG@10 & R-prec. & Set P & Set R & R$_{\mathrm{e2e}}$ & Set F$_1$\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write(out, "tab_rq1", body)


def table_rq1_ci(out):
    path = R / "rq1" / "gallagher_dlib_hog_1024_t0.55_summary.csv"
    d = pd.read_csv(path, index_col=0)
    names = {"ap": "AP", "ap_e2e": "AP (end-to-end)", "ndcg10": "nDCG@10", "p10": "P@10",
             "rprec": "R-precision", "set_precision": "Set precision", "set_recall": "Set recall",
             "set_recall_e2e": "Set recall (end-to-end)", "set_f1": "Set F$_1$", "returned": "Faces shown"}
    lines = []
    for key, label in names.items():
        r = d.loc[key]
        fmt = (lambda x: f"{x:.0f}") if key == "returned" else (lambda x: f"{x:.3f}")
        lines.append(f"{label} & {fmt(r.query_mean)} [{fmt(r.ci_low)}, {fmt(r.ci_high)}] & "
                     f"{fmt(r.identity_macro)} [{fmt(r.macro_ci_low)}, {fmt(r.macro_ci_high)}]\\\\")
    body = r"""\begin{table}[t]
\centering
\caption{RQ1 on Gallagher with LIMO's shipped settings: mean over queries and identity-macro mean,
with 95\% cluster-bootstrap intervals (people resampled).}
\label{tab:rq1ci}
\small
\begin{tabular}{lll}
\toprule
Metric & Query mean [95\% CI] & Identity-macro [95\% CI]\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(out, "tab_rq1_ci", body)


def table_verification(out):
    lines = []
    for backend, label in [("dlib_hog", "dlib HOG + ResNet (LIMO)"), ("dlib_cnn", "dlib CNN + ResNet"),
                           ("sface", "YuNet + SFace")]:
        path = R / "lfw_verification" / f"lfw_{backend}_1024_summary.csv"
        if not path.exists():
            continue
        s = pd.read_csv(path).iloc[0]
        at = f"{s['accuracy_detected_at_0.55']:.3f}" if backend != "sface" else "--"
        lines.append(f"{label} & {s.mean_accuracy_all_pairs:.3f} $\\pm$ {s.sd_accuracy_all_pairs:.3f} & "
                     f"{s.mean_accuracy_detected_pairs:.3f} $\\pm$ {s.sd_accuracy_detected_pairs:.3f} & "
                     f"{int(s.pairs_missing_detection)} & {s.mean_threshold:.3f} & {at}\\\\")
    body = r"""\begin{table}[t]
\centering
\caption{LFW verification (6,000 official pairs, 10-fold; the threshold is chosen on nine folds and
tested on the tenth). All pairs: a pair with an undetected face counts as an error.}
\label{tab:lfw}
\small
\begin{tabular}{lrrrrr}
\toprule
Pipeline & Acc.\ (all) & Acc.\ (detected) & Missing & Threshold & Acc.\ at 0.55\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(out, "tab_lfw", body)


CONDITIONS = [("M0", "none", 0.0, True, "M0 & --"),
              ("M1", "scan", 0.0, True, "M1 & scan"), ("M1", "rand", 0.0, True, "M1 & rand"),
              ("M1", "rev", 0.0, True, "M1 & rev"),
              ("M2", "scan", 0.0, True, "M2 & scan"), ("M2", "rand", 0.0, True, "M2 & rand"),
              ("M2", "rev", 0.0, True, "M2 & rev"),
              ("M3", "scan", 0.0, True, "M3 & scan"), ("M3", "rand", 0.0, True, "M3 & rand"),
              ("M3", "rev", 0.0, True, "M3 & rev"),
              ("M3", "rev", 0.05, True, "M3 & rev, $\\varepsilon{=}0.05$"),
              ("M3", "rev", 0.05, False, "M3 & rev, $\\varepsilon{=}0.05$, no re-ask"),
              ("M3", "rev", 0.1, True, "M3 & rev, $\\varepsilon{=}0.10$"),
              ("M3", "rev", 0.1, False, "M3 & rev, $\\varepsilon{=}0.10$, no re-ask")]


def table_rq2(out):
    frames = {}
    for dataset in ("gallagher", "lfw"):
        path = R / "rq2" / f"{dataset}_conditions.csv"
        if path.exists():
            frames[dataset] = pd.read_csv(path)
    if not frames:
        return
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{{'Gallagher' if d == 'gallagher' else 'LFW'} "
                      f"({int(frames[d].sessions.iloc[0])} sessions)}}" for d in frames)
    sub = " & ".join("AUC-F$_1$ [95\\% CI] & F$_1$@10 & F$_1$@30" for _ in frames)
    lines = []
    for model, sel, eps, reask, label in CONDITIONS:
        cells = []
        for d, df in frames.items():
            row = df[(df.model == model) & (df.selector == sel) & (df.eps == eps) & (df.reask == reask)]
            if row.empty:
                cells.append("-- & -- & --")
                continue
            r = row.iloc[0]
            cells.append(f"{ci(r, 'auc_f1', 'auc_ci_low', 'auc_ci_high')} & {r.f1_10:.3f} & {r.f1_30:.3f}")
        lines.append(label + " & " + " & ".join(cells) + "\\\\")
        if (model, sel, eps) in [("M0", "none", 0.0), ("M1", "rev", 0.0), ("M2", "rev", 0.0), ("M3", "rev", 0.0)]:
            lines.append("\\midrule")
    cols = "ll" + "lrr" * len(frames)
    body = r"""\begin{table*}[t]
\centering
\caption{RQ2: simulated users. AUC-F$_1$ is the normalised area under the F$_1$-versus-answers curve
over 0--30 answers (primary outcome), with 95\% cluster-bootstrap intervals; F$_1$@$k$ is the mean F$_1$ of
the shown set after $k$ answers. $\varepsilon$: probability that an answer is wrong.}
\label{tab:rq2}
\small
\begin{tabular}{""" + cols + r"""}
\toprule
 & & """ + head + r"""\\
Model & Questions & """ + sub + r"""\\
\midrule
""" + "\n".join(lines[:-1] if lines and lines[-1] == "\\midrule" else lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write(out, "tab_rq2", body)


def p_text(p):
    return "$<$0.0001" if p < 1e-4 else f"{p:.4f}"


def table_rq2_tests(out):
    frames = {d: pd.read_csv(R / "rq2" / f"{d}_tests.csv") for d in ("gallagher", "lfw")
              if (R / "rq2" / f"{d}_tests.csv").exists()}
    if not frames:
        return
    first = next(iter(frames.values()))
    lines = []
    for comparison in first.comparison:
        cells = []
        for d, df in frames.items():
            r = df[df.comparison == comparison].iloc[0]
            cells.append(f"{r.mean_diff:+.3f} & {r.median_diff:+.3f} [{r.median_diff_ci_low:+.2f}, "
                         f"{r.median_diff_ci_high:+.2f}] & {int(r.a_better)}/{int(r.b_better)}/{int(r.ties)} & "
                         f"{p_text(r.p_holm)}")
        lines.append(comparison.replace("|", "--").replace("eps=", "$\\varepsilon{=}$") + " & " + " & ".join(cells) + "\\\\")
    head = " & ".join(f"\\multicolumn{{4}}{{c}}{{{'Gallagher' if d == 'gallagher' else 'LFW'}}}" for d in frames)
    sub = " & ".join("Mean $\\Delta$ & Median $\\Delta$ [95\\% CI] & A/B/tie & $p_{\\mathrm{Holm}}$" for _ in frames)
    body = r"""\begin{table*}[t]
\centering
\caption{RQ2: the nine pre-registered comparisons of AUC-F$_1$ (A minus B), paired two-sided Wilcoxon
signed-rank tests with Holm's correction within each dataset. A/B/tie: sessions in which A is better,
B is better, or both are equal.}
\label{tab:rq2tests}
\footnotesize
\begin{tabular}{l""" + "rlrr" * len(frames) + r"""}
\toprule
 & """ + head + r"""\\
Comparison (A vs B) & """ + sub + r"""\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write(out, "tab_rq2_tests", body)


def table_rq3(out):
    sc, sn = R / "rq3" / "scaling.csv", R / "rq3" / "scenarios.csv"
    if not (sc.exists() and sn.exists()):
        return
    a = pd.read_csv(sc)
    a["config"] = a["config"].astype(str)
    labels = {"4": "4 workers (default)", "2": "2 workers", "1": "1 worker", "c2": "2 workers, 2 CPUs"}
    lines = []
    for (photos, config), g in a.groupby(["photos", "config"], sort=False):
        wall = (f"{g.wall_s.min():.0f}--{g.wall_s.max():.0f}" if len(g) > 1 else f"{g.wall_s.iloc[0]:.0f}")
        lines.append(f"Fresh, {photos:,} photos & {labels[config]} & {len(g)} & {wall} & {g.cpu_s.mean():.0f} & "
                     f"{g.peak_rss_total_mb.max():.0f} & {g.db_mb.mean():.1f}\\\\")
    lines.append("\\midrule")
    b = pd.read_csv(sn)
    names = {"unchanged": "No change", "add": "Add", "touch": "Touch", "move": "Move", "delete": "Delete"}
    for (kind, frac), g in b.groupby(["scenario", "fraction"], sort=False):
        label = names[kind] + ("" if kind == "unchanged" else f" {frac:.0%}".replace("%", "\\%"))
        lines.append(f"{label} ({int(g.updated.iloc[0])} analysed) & 4 workers & {len(g)} & "
                     f"{g.wall_s.min():.2f}--{g.wall_s.max():.2f} & {g.cpu_s.mean():.1f} & "
                     f"{g.peak_rss_total_mb.max():.0f} & {g.db_mb.mean():.1f}\\\\")
    body = r"""\begin{table}[t]
\centering
\caption{RQ3: indexing COCO photos with LIMO's \texttt{scan\_library}. Changes are applied to the
indexed 4,500-photo library (450 photos = 10\%). Wall: range over trials; CPU: mean CPU seconds of all
processes; memory: peak resident memory summed over processes; DB: database size.}
\label{tab:rq3}
\footnotesize
\begin{tabular}{llrrrrr}
\toprule
Run & Configuration & $n$ & Wall (s) & CPU (s) & Mem.\ (MB) & DB (MB)\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(out, "tab_rq3", body)


BACKENDS = {"dlib_hog": "LIMO (dlib HOG + ResNet)", "dlib_cnn": "dlib CNN + ResNet", "sface": "YuNet + SFace"}


def table_rq4_cost(out):
    path = R / "rq4" / "cost_summary.csv"
    if not path.exists():
        return
    a = pd.read_csv(path)
    lines = []
    for backend, label in BACKENDS.items():
        g = a[a.backend == backend].set_index("dataset")
        lines.append(f"{label} & {g.loc['gallagher', 'median_wall_ms']:,.0f} & {g.loc['lfw', 'median_wall_ms']:,.0f} & "
                     f"{g.peak_wset_mb.max():,.0f}\\\\")
    body = r"""\begin{table}[t]
\centering
\caption{RQ4: cost per photo of each face pipeline (detection and encoding), one process on the CPU,
100 photos per dataset after three warm-up photos. Gallagher photos are downscaled to 1,024\,px;
LFW photos are 250\,px. Memory: peak working set of the process.}
\label{tab:rq4cost}
\footnotesize
\begin{tabular}{lrrr}
\toprule
Pipeline & Gallagher (ms, median) & LFW (ms, median) & Memory (MB)\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(out, "tab_rq4_cost", body)


def table_latency(out):
    path = R / "rq4" / "latency_run.json"
    if not path.exists():
        return
    a = pd.DataFrame(json.loads(path.read_text())["median_ms"])
    lines = []
    for size, g in a.groupby("gallery_faces"):
        g = g.set_index("answers")
        cells = " & ".join(f"{g.loc[k, 'total_ms']:,.0f}" for k in (0, 10, 30))
        lines.append(f"{size:,} & {g.load_ms.median():,.0f} & {cells}\\\\")
    body = r"""\begin{table}[t]
\centering
\caption{Search latency in a LIMO database (median of 20 queries, ms): loading the stored embeddings
plus ranking the collection, after 0, 10 and 30 answers. The 50,000- and 100,000-face databases add
noisy copies of the LFW encodings (exploratory, deviation D7).}
\label{tab:latency}
\footnotesize
\begin{tabular}{rrrrr}
\toprule
& & \multicolumn{3}{c}{Total after answers}\\
\cmidrule(l){3-5}
Faces & Load & 0 & 10 & 30\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(out, "tab_latency", body)


def table_immich(out):
    paths = {c: R / "rq4" / f"immich_{c}_summary.json" for c in ("default", "faces-only")}
    limo_index = R / "rq4" / "limo_gallagher_index.csv"
    sessions = R / "rq2" / "gallagher_sessions.csv"
    if not all(p.exists() for p in paths.values()) or not limo_index.exists():
        return
    s = pd.read_csv(sessions)
    s = s[s.eps == 0]
    people = sorted(s.person.unique())
    lines = []
    for config, label in (("default", "Immich 4.0.0, as installed"), ("faces-only", "Immich, faces only (D2)")):
        summ = json.loads(paths[config].read_text())
        p = pd.read_csv(R / "rq4" / f"immich_{config}_people.csv").set_index("person").loc[people]
        total = summ["upload_to_idle_s"] + summ["extra_clustering_pass_s"]
        lines.append(f"{label} & {total:,.0f} & {summ['peak_mem_total_mb']:,.0f} & "
                     f"{summ['detection_recall']:.3f} & {p.precision.mean():.3f} & {p.recall.mean():.3f} & "
                     f"{p.f1.mean():.3f}\\\\")
    idx = pd.read_csv(limo_index)
    c = pd.read_csv(R / "rq2" / "gallagher_curves.csv.gz")
    c = c[(c.eps == 0) & c.person.isin(people)]

    def limo(model, selector, answers):
        g = c[(c.model == model) & (c.selector == selector) & (c.answers == answers)]
        m = g.groupby(["person", "ref"])[["precision", "recall", "f1"]].mean().groupby("person").mean().mean()
        return f"{m.precision:.3f} & {m.recall:.3f} & {m.f1:.3f}"

    time_cell = f"{idx.wall_s.min():.0f}--{idx.wall_s.max():.0f}"
    mem_cell = f"{idx.peak_rss_total_mb.max():.0f}"
    lines.append("\\midrule")
    lines.append(f"LIMO, one reference face & {time_cell} & {mem_cell} & -- & {limo('M0', 'none', 0)}\\\\")
    for answers in (10, 30):
        lines.append(f"\\quad after {answers} answers, review dialog & & & & {limo('M3', 'rev', answers)}\\\\")
        lines.append(f"\\quad after {answers} answers, random results & & & & {limo('M3', 'rand', answers)}\\\\")
    body = r"""\begin{table}[t]
\centering
\caption{RQ4: Immich and LIMO on the 589 Gallagher photos, same machine, CPU only. Time: from the
start of the upload (Immich) or scan (LIMO) until all processing has finished, including Immich's extra
clustering pass. Memory: peak total over Immich's containers or LIMO's processes. Quality is averaged
over the """ + str(len(people)) + r""" people of RQ2; for Immich, each person's best-matching cluster
(an oracle choice), for LIMO the result of a search. LIMO's detection recall is in Table~\ref{tab:rq1}.}
\label{tab:immich}
\footnotesize
\begin{tabular}{lrrrrrr}
\toprule
System & Time (s) & Mem.\ (MB) & Det.\ recall & P & R & F$_1$\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(out, "tab_immich", body)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(common.REPO / "research" / "paper" / "ipma" / "tables"))
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    table_rq1(out)
    table_rq1_ci(out)
    table_verification(out)
    table_rq2(out)
    table_rq2_tests(out)
    table_rq3(out)
    table_rq4_cost(out)
    table_latency(out)
    table_immich(out)


if __name__ == "__main__":
    main()
