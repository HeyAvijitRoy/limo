"""Figures for the manuscript, drawn only from files under results/ipma.

Usage: python research/ipma/make_figures.py [--out DIR]
Each figure is skipped (with a message) when the results it needs do not exist yet.
Static print figures: one light mode; series colours follow a fixed categorical order.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def pair_distances(dataset, rng):
    """The same pairs as rq1_distances.py: exhaustive on Gallagher, all same-person and 2M
    seeded different-person pairs on LFW."""
    import rq1_distances
    same, diff, _ = rq1_distances.pairs(dataset, "dlib_hog", rng)
    return same, diff


def fig_distances(out):
    rng = np.random.default_rng(common.SEED)
    panels = [("lfw", "LFW, LIMO's encoder", "Euclidean distance", 0.55, np.linspace(0.1, 1.1, 81)),
              ("gallagher", "Gallagher, LIMO's encoder", "Euclidean distance", 0.55, np.linspace(0.1, 1.1, 81))]
    immich = (common.RESULTS / "faces" / "immich_faces_only_embeddings.csv").exists()
    if immich:
        panels.append(("immich", "Gallagher, Immich's encoder", "cosine distance", 0.5, np.linspace(0.0, 1.3, 81)))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 2.3))
    for ax, (dataset, title, measure, cut, bins) in zip(axes, panels):
        if dataset == "immich":
            import rq1_distances_immich
            same, diff = rq1_distances_immich.pairs()
        else:
            same, diff = pair_distances(dataset, rng)
        ax.hist(diff, bins=bins, density=True, color=SERIES[1], alpha=0.85, label="different people",
                edgecolor="white", linewidth=0.3)
        ax.hist(same, bins=bins, density=True, color=SERIES[0], alpha=0.85, label="same person",
                edgecolor="white", linewidth=0.3)
        ax.axvline(cut, color=INK, linewidth=0.9, linestyle="--")
        ax.text(cut + 0.015, ax.get_ylim()[1] * 0.97, f"cut-off\n{cut}", fontsize=6.5, color=INK, va="top")
        fmr = (diff <= cut).mean()
        ax.set_title(f"{title}\ndifferent people within cut-off: {fmr:.2%}" if fmr < 0.01 else
                     f"{title}\ndifferent people within cut-off: {fmr:.1%}", color=INK)
        print(dataset, "pairs: same", len(same), "different", len(diff), f"FMR@{cut}", round(fmr, 5))
        ax.set_xlabel(measure)
    axes[0].set_ylabel("density")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], frameon=False, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "distances.pdf")
    plt.close(fig)
    print("distances.pdf")


CURVES = [("M0", "none", "M0: fixed search, no learning", INK2, "-"),
          ("M1", "rev", "M1: v1.0 (answers hide that face only)", SERIES[2], "-"),
          ("M2", "rev", "M2: + rejected look-alikes hidden", SERIES[1], "-"),
          ("M3", "rev", "M3: + learned cut-off (review dialog)", SERIES[0], "-"),
          ("M3", "rand", "M3, answering random results", SERIES[0], "--"),
          ("M3", "scan", "M3, answering top results in order", SERIES[0], ":")]


def fig_rq2(out):
    datasets = [d for d in ("gallagher", "lfw") if (common.RESULTS / "rq2" / f"{d}_curves.csv.gz").exists()]
    if not datasets:
        print("skip rq2 curves"); return
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.3 * len(datasets), 2.5), sharey=True, squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        df = pd.read_csv(common.RESULTS / "rq2" / f"{dataset}_curves.csv.gz")
        df = df[df["eps"] == 0]
        for model, selector, label, colour, style in CURVES:
            part = df[(df.model == model) & (df.selector == selector)]
            mean = part.groupby("answers")["f1"].mean()
            ax.plot(mean.index, mean.values, color=colour, linestyle=style, label=label)
        n = df[df.model == "M0"]["ref"].nunique()
        ax.set_title(f"{dataset.capitalize() if dataset != 'lfw' else 'LFW'} ({n} simulated sessions)", color=INK)
        ax.set_xlabel("answers given")
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("mean F1 of the result set")
    axes[0][-1].legend(frameon=False, loc="lower right", fontsize=6)
    fig.savefig(out / "rq2_curves.pdf")
    plt.close(fig)
    print("rq2_curves.pdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(common.REPO / "research" / "paper" / "ipma" / "figures"))
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    fig_distances(out)
    fig_rq2(out)


if __name__ == "__main__":
    main()
