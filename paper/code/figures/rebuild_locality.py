"""Rebuild the locality plots and manuscript values from the saved per-reaction table."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import json
from hashlib import sha256

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from style import schwaller_style as style

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/locality"
FIGURE = ROOT / "figures/si/locality/bounds.pdf"
DELTA = "#4b5563"                 # D is grey throughout, as in Fig. 1
DENSITY = LinearSegmentedColormap.from_list("density", ["white", "#374151"])


def reaction_distribution(ax, successful):
    """Each reaction: local fraction in U against the lower bound for D."""
    hb = ax.hexbin(successful.union_fraction, successful.lower, gridsize=(34, 34), extent=(0, 1, 0, 1),
                   bins="log", cmap=DENSITY, mincnt=1, linewidths=0)
    ax.plot((0, 1), (0, 1), "--", color=style.MUTED, lw=.85)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=(0, .25, .5, .75, 1), yticks=(0, .25, .5, .75, 1),
           xlabel=r"Local fraction ($U$)", ylabel=r"Lower bound ($D$)")
    ax.set_aspect("equal")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    bar = ax.figure.colorbar(hb, ax=ax, shrink=.75, pad=.02, aspect=18)
    bar.set_label("Reactions per bin", fontsize=6.6)
    bar.ax.tick_params(labelsize=6, length=2)
    bar.outline.set_visible(False)


def class_comparison(ax, classes):
    ax.plot((0, .5), (0, .5), "--", color=style.MUTED, lw=.85)
    ax.vlines(classes["union"], classes.lower, classes.upper, color=DELTA, lw=.8, alpha=.45, zorder=2)
    size = 6 + 70 * np.sqrt(classes.n / classes.n.max())
    ax.scatter(classes["union"], classes.lower, color=DELTA, alpha=.85, s=size, lw=.5, edgecolor="white", zorder=3)
    for name, text, dx in (("Fmoc_deprotection", "Fmoc", .014), ("Wittig", "Wittig", .014),
                           ("Cbz_deprotection", "Cbz", .014), ("Boc_deprotection", "Boc", -.016)):
        r = classes.loc[classes["class"].eq(name)].iloc[0]
        ax.text(r["union"] + dx, r.lower, text, fontsize=6.6, color=style.TEXT,
                ha="left" if dx > 0 else "right", va="center")
    for name, label, position in (
        ("Paal_Knorr_pyrrole_synthesis", "Paal–Knorr synthesis", (.399, .615)),
        ("imidazole_synthesis", "Imidazole synthesis", (.485, .532)),
    ):
        r = classes.loc[classes["class"].eq(name)].iloc[0]
        ax.annotate(label, (r["union"], r.lower), xytext=position,
                    ha="right",
                    va="center", fontsize=6.6, color=style.TEXT,
                    arrowprops={"arrowstyle": "-", "color": style.MUTED, "lw": .55})
    ax.set(xlim=(0, .5), ylim=(0, 1), xticks=(0, .1, .2, .3, .4, .5),
           yticks=(0, .25, .5, .75, 1), xlabel=r"Mean local fraction ($U$)",
           ylabel=r"Mean local fraction ($D$)")
    ax.yaxis.grid(True, color="#e5e7eb", lw=.5); ax.set_axisbelow(True)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))


def main():
    provenance = json.loads((DATA / "provenance.json").read_text())
    for filename, digest in provenance["outputs"].items():
        if sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Locality data checksum mismatch for {filename}")

    per_reaction = pd.read_csv(DATA / "per_reaction.csv")
    classes = pd.read_csv(DATA / "by_class.csv")
    summary = json.loads((DATA / "summary.json").read_text())
    successful = per_reaction.loc[per_reaction.status.eq("ok")]
    values = {
        "N": f"{len(successful):,}".replace(",", "{,}"),
        "Classes": len(classes),
        "Lower": f"{summary['mean_lower']:.3f}",
        "Upper": f"{summary['mean_upper']:.3f}",
        "Root": f"{summary['mean_root_order']:.3f}",
        "Union": f"{summary['mean_union_fraction']:.3f}",
        "ExactPct": f"{100 * summary['fraction_reactions_exact']:.1f}",
        "AmbiguousPct": f"{100 * summary['mean_ambiguous_occurrence_fraction']:.1f}",
        "LowerBelowHalfPct": f"{100 * successful.lower.lt(0.5).mean():.1f}",
    }
    lines = []
    lines.extend(
        rf"\newcommand{{\Locality{name}}}{{{value}}}" for name, value in values.items()
    )
    (DATA / "values.tex").write_text("\n".join(lines) + "\n")

    style.apply_style(8)
    fig, (distribution, by_class) = plt.subplots(
        1, 2, figsize=(176 / 25.4, 52 / 25.4), layout="constrained",
    )
    reaction_distribution(distribution, successful)
    class_comparison(by_class, classes)
    # Reserve the same title height for both axes before placing c at the figure margin.
    distribution.set_title(" ", loc="left", fontsize=8.4, fontweight="bold")
    by_class.set_title("d", loc="left", fontsize=8.4, fontweight="bold")
    style.finish_figure(fig)
    fig.canvas.draw()
    distribution.text(.003, distribution.get_position().y1 + 6 / (72 * fig.get_figheight()), "c",
                      transform=fig.transFigure, fontsize=8.4, fontweight="bold",
                      va="baseline", clip_on=False, in_layout=False)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
