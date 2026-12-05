"""SI Fig. S3: contribution of each factor of the 72-configuration factorial (figures/si/benchmark/factor_spread.pdf).

a  Share of between-configuration score variance per factor and task (source_data/construction_variance.csv).
b  Spread of the mean rank between the worst and best level of each factor, with the best level named
   (source_data/factorial_levels.csv).
c-i  Mean rank of every configuration for each task as a surface (source_data/factorial_construction_rank.csv).
Tasks are rows in panels a and b so that each task reads across.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.ndimage import zoom  # noqa: E402

HERE = Path(__file__).resolve().parent
from style import schwaller_style as style  # noqa: E402

ROOT = HERE.parents[1]
SRC = ROOT / "data/benchmark_refresh/source_data"
OUT = ROOT / "figures/si/benchmark/factor_spread.pdf"
TASKS = ["classification", "clustering", "yield", "barrier", "feasibility", "reagent", "condition"]
# factor key, label, colour, levels in factorial_levels.csv
FACTORS = [("mode", "Side combination", style.FACTOR_COLORS[0], ("D", "U", "D+U", "D+S")),
           ("tokenizer", "Tokenizer", style.FACTOR_COLORS[1], ("WL", "Morgan", "Path")),
           ("sketch", "Sketch", style.FACTOR_COLORS[2], ("Parity", "MinHash", "CWS")),
           ("radius", "Radius", style.FACTOR_COLORS[3], ("r2", "r3"))]
INTERACTIONS = "#cfcfcf"   # factor colours match main Fig. 2a
SHORT = {"Morgan": "Mo", "Path": "Pa", "Parity": "P", "MinHash": "M", "CWS": "C"}


SUNSET = LinearSegmentedColormap.from_list("sunset", ["#f6c445", "#f08a3c", "#c2417a", "#5402a4"])
TITLES = ("Classification", "Clustering", "Yield", "Barriers", "Feasibility", "Reagents", "Conditions")


def landscapes(fig):
    """c-i: one rank surface per task. Facets are linear, so no surface passes a measured rank."""
    ranks = pd.read_csv(SRC / "factorial_construction_rank.csv")
    ranks = ranks.set_index(["task", "tokenizer", "radius", "sketch", "mode"])["rank"]
    cols = [(t, r) for t in ("wl", "morgan", "path") for r in (2, 3)]
    rows = [(m, k) for m in ("delta", "union", "delta_union", "roles") for k in ("parity", "minhash", "cw")]
    grid = fig.add_gridspec(2, 4, left=0, right=.975, bottom=-.07, top=1.12, wspace=0, hspace=-.42)
    for i, (task, title) in enumerate(zip(TASKS, TITLES)):
        q = 72 - np.array([[ranks.loc[task, t, r, k, m] for t, r in cols] for m, k in rows])  # higher is better
        ax = fig.add_subplot(grid[i // 4, i % 4], projection="3d")
        fine = zoom(q, 6, order=1)
        gx, gy = np.meshgrid(np.linspace(0, 5, fine.shape[1]), np.linspace(0, 11, fine.shape[0]))
        ax.computed_zorder = False
        ax.plot_surface(gx, gy, fine, facecolors=SUNSET((fine - 5) / 65), rstride=1, cstride=1, linewidth=0,
                        shade=False, zorder=2)
        px, py = np.meshgrid(np.arange(6), np.arange(12))
        ax.scatter(px.ravel(), py.ravel(), 0, s=4, c=SUNSET((q.ravel() - 5) / 65), edgecolors="#5402a4",
                   linewidths=.25, depthshade=False, zorder=1)
        best = np.unravel_index(np.argmax(q), q.shape)
        ax.scatter([best[1]], [best[0]], [q.max() + 7], marker="*", s=80, c="#f6c445", edgecolors="#8a6d00",
                   linewidths=.5, depthshade=False, zorder=10)
        ax.set(zlim=(0, 80), xlim=(-.6, 5.6), ylim=(-.6, 11.6))
        ax.view_init(elev=30, azim=-58)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((.96, .95, .98, 1))
            axis._axinfo["grid"].update(color="#ffffff", linewidth=.6)
            axis.line.set_color("#9ca3af")
            axis.line.set_linewidth(.5)
        ax.set_xticks([.5, 2.5, 4.5], ["WL", "Morgan", "Path"], fontsize=5.6, va="top")
        ax.set_yticks([1, 4, 7, 10], ["D", "U", "D+U", "D+S"], fontsize=5.6, ha="left")
        ax.set_zticks([71, 36, 0], ["1", "36", "72"], fontsize=5.6)
        for name, pad in (("x", -4.5), ("y", -3.5), ("z", -2)):
            ax.tick_params(axis=name, pad=pad, length=0)
        ax.set_xlabel("Tokenizer (r2, r3)", fontsize=6, labelpad=-8)
        ax.set_ylabel("Side combination (P, M, C)", fontsize=6, labelpad=-5)
        ax.set_zlabel("Rank", fontsize=6, labelpad=-9)
        ax.set_box_aspect((1, 1.35, .75), zoom=.78)
        ax.set_facecolor((1, 1, 1, 0))
        x, y = i % 4 / 4 * .975 + .01, .985 - (i // 4) * .49
        fig.text(x, y, "cdefghi"[i], fontsize=8, weight="bold", va="top")
        fig.text(x + .022, y, title, fontsize=7.4, va="top", weight="bold")


def figure(out=OUT):
    var = pd.read_csv(SRC / "construction_variance.csv").set_index("task")
    levels = pd.read_csv(SRC / "factorial_levels.csv").set_index("level")
    style.apply_style(7)
    page = plt.figure(figsize=(176 / 25.4, 162 / 25.4))
    fig, low = page.subfigures(2, 1, height_ratios=(82, 96), hspace=0)
    gs = fig.add_gridspec(1, 2, left=.105, right=.985, top=.89, bottom=.125, wspace=.08)
    y = np.arange(len(TASKS))
    names = [t.capitalize() for t in TASKS]

    # a: variance share, stacked to 100%
    ax = fig.add_subplot(gs[0])
    left = np.zeros(len(TASKS))
    for key, label, color, _ in FACTORS + [("interactions", "Interactions", INTERACTIONS, ())]:
        v = 100 * var.loc[TASKS, key].to_numpy()
        ax.barh(y, v, left=left, height=.66, color=color, lw=0, label=label)
        for yi, li, vi in zip(y, left, v):
            if vi >= 8:
                dark = color in style.FACTOR_COLORS[:2]
                ax.text(li + vi / 2, yi, f"{vi:.0f}", ha="center", va="center", fontsize=5.8,
                        color="white" if dark else style.TEXT)
        left += v
    ax.set(xlim=(0, 100), xticks=(0, 25, 50, 75, 100), ylim=(len(TASKS) - .45, -.55))
    ax.set_yticks(y, names, fontsize=6.8)
    ax.set_xlabel("Share of score variance (%)", fontsize=6.6)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right"]].set_visible(False)

    # b: rank spread per factor, best level named; task rows shared with a
    ax = fig.add_subplot(gs[1])
    h = .21
    for k, (_, label, color, levs) in enumerate(FACTORS):
        for yi, task in zip(y, TASKS):
            vals = levels.loc[list(levs), task]
            spread, best = vals.max() - vals.min(), vals.idxmin()
            yy = yi + (k - 1.5) * h
            ax.barh(yy, spread, height=h * .88, color=color, lw=0)
            ax.text(spread + .5, yy, SHORT.get(best, best), ha="left", va="center", fontsize=5,
                    color=style.TEXT)
    ax.set(xlim=(0, 50), xticks=(0, 10, 20, 30, 40, 50), ylim=(len(TASKS) - .45, -.55))
    ax.set_yticks(y, [])
    ax.set_xlabel("Mean-rank spread, worst minus best level", fontsize=6.6)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color="#e5e7eb", lw=.5); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in FACTORS] + \
              [plt.Rectangle((0, 0), 1, 1, color=INTERACTIONS)]
    fig.legend(handles, [f[1] for f in FACTORS] + ["Interactions"], loc="upper center", ncol=5,
               frameon=False, fontsize=6.4, handlelength=1, columnspacing=1.4, bbox_to_anchor=(.545, 1.0))
    for letter, x in (("a", .01), ("b", .545)):
        fig.text(x, .905, letter, fontsize=8, weight="bold", ha="left", va="center")
    landscapes(low)
    out.parent.mkdir(parents=True, exist_ok=True)
    page.savefig(out, dpi=600, metadata={"CreationDate": None, "ModDate": None})
    plt.close(page)


if __name__ == "__main__":
    figure()
