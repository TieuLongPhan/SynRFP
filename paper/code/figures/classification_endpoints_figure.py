"""SI figures: per-endpoint score distributions of the seven fingerprint arms.

Reads the per-evaluation exports of generate_refresh.py (data/benchmark_refresh/source_data/*_eval_cells.csv)
and writes one figure per task to figures/si/benchmark/<task>_endpoints.pdf. Each panel is one
endpoint; each row one fingerprint, drawn as a box over the evaluation units with the units as dots.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
from style import schwaller_style as style  # noqa: E402
from refresh_figures import COLORS, bar_color, panel_heading  # noqa: E402
from cd_diagram import PANEL, cd_panel  # noqa: E402
from nonparametric import merge_ecreact  # noqa: E402

ROOT = HERE.parents[1]
SRC = ROOT / "data/benchmark_refresh/source_data"
OUT = ROOT / "figures/si/benchmark"
NAMES = {"ecreact_1": "ECReact L1", "ecreact_2": "ECReact L2", "ecreact_3": "ECReact L3",
         "mech_1": "Mech L1", "mech_2": "Mech L2", "schneider_b": "Schneider B", "schneider_ub": "Schneider UB",
         "syntemp_r0": "SynTemp R0", "syntemp_r1": "SynTemp R1", "syntemp_r2": "SynTemp R2",
         "tpl_b": "TPL B", "tpl_ub": "TPL UB", "uspto50k_b": "USPTO50K B", "uspto50k_ub": "USPTO50K UB",
         "b97xd3": "B97XD3", "cyclo": "Cyclo", "e2": "E2", "e2sn2": "E2/SN2", "gdb7": "GDB7", "rdb7": "RDB7",
         "rgd1": "RGD1", "sn2": "SN2", "snar": "SNAr",
         "bh_random": "Classic BH, random", "bh_published_ood": "Classic BH, holdouts",
         "suzuki_random": "Suzuki, random", "ncs_cluster_ood": "Expanded BH, clusters",
         "uspto_patent_publication_duplicate_connected": "USPTO, grouped"}
METHODS = [("synrfp_default", "SynRFP default"), ("synrfp_optimal", "SynRFP selected"),
           ("drfp", "DRFP"), ("crxnfp", "cRXNFP"), ("rdkit_diff", "RDKit difference"),
           ("rdkit_struct", "RDKit structural"), ("rxnfp_mlm", "RXNFP-MLM")]


SHORT = ["Default", "Selected", "DRFP", "cRXNFP", "RDKit-d", "RDKit-s", "RXNFP"]
POS = [0, 1, 2.9, 3.9, 4.9, 5.9, 6.9]


def strip_mean(ax, positions, samples, colors, seed=0, jitter=.22):
    """Each evaluation unit as a dot, with the mean as a bar and one SD as a vertical line."""
    rng = np.random.default_rng(seed)
    for p, vals, c in zip(positions, samples, colors):
        vals = np.asarray(vals, float)
        if not len(vals):
            continue
        m, sd = vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0
        ax.scatter(p + rng.uniform(-jitter, jitter, len(vals)), vals, s=9, color=c, linewidths=0, alpha=.55, zorder=3)
        ax.plot([p - .36, p + .36], [m, m], color=c, lw=1.8, solid_capstyle="butt", zorder=4)
        ax.plot([p, p], [m - sd, m + sd], color=c, lw=.9, zorder=4)


def grid_figure(frame, panel_col, order, value, ylabel, path, ncols=3, units="", row_mm=40, ranks=(), single=False):
    """`single`: the selected configuration is the default design, so only one SynRFP violin is drawn."""
    methods = [m for m in METHODS if not (single and m[0] == "synrfp_optimal")]
    labels = ["SynRFP", *SHORT[2:]] if single else SHORT
    pos = [0, *(p - 1 for p in POS[2:])] if single else POS
    """One panel per endpoint: violins with box and dots over the evaluation units."""
    panels = [p for p in order if p in set(frame[panel_col])]
    nrows = int(np.ceil((len(panels) + 2 * len(ranks)) / ncols))     # each rank diagram takes two cells
    style.apply_style(7)
    height = row_mm * nrows + 4
    fig, axes = plt.subplots(nrows, ncols, figsize=(176 / 25.4, height / 25.4), squeeze=False)
    fig.subplots_adjust(left=.075, right=.995, bottom=13 / height, top=1 - 9 / height,
                        wspace=.32, hspace=.72)
    for k, (ax, p) in enumerate(zip(axes.flat, panels)):
        sub = frame[frame[panel_col] == p]
        samples = [sub.loc[sub.method == m, value].dropna().to_numpy() for m, _ in methods]
        style.violin_box(ax, pos, samples, [bar_color(m) for m, _ in methods], dot_size=8)
        style.group_separators(ax, [pos[0] + .95 if single else 1.95])
        ax.yaxis.grid(True, color="#e5e7eb", lw=.5); ax.set_axisbelow(True)
        ax.set_xticks(pos); ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=6)
        style.mono_ticks(ax)
        if k % ncols == 0:
            ax.set_ylabel(ylabel, fontsize=6.5)
        ax.set_xlim(-.7, pos[-1] + .7)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        n = len(samples[0])
        panel_heading(ax, "abcdefghijklmnop"[k], f"{NAMES.get(p, p)} (n = {n})")
    for ax in axes.flat[len(panels):]:
        ax.set_axis_off()
    for k, (means_, task, title) in enumerate(ranks):      # critical-difference diagrams in the free cells
        start = len(panels) + 2 * k
        first, last = axes.flat[start].get_position(), axes.flat[start + 1].get_position()
        drop = 7 / height                                        # also use the room of the tick labels below
        cd = fig.add_axes([first.x0 - .02, first.y0 - drop, last.x1 - first.x0 + .02, first.height + drop])
        cd_panel(cd, means_, True, task, g=PANEL)
        panel_heading(axes.flat[start], "abcdefghijklmnop"[len(panels) + k], "")
        fig.text((first.x0 + last.x1) / 2, first.y1 + 1.2 / height, title, ha="center", va="bottom", fontsize=7, weight="bold")
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path.name)

cls = pd.read_csv(SRC / "classification_eval_cells.csv")
means = pd.read_csv(SRC / "classification.csv")
means = means[means.model.eq("mlp")].pivot_table(index="dataset", columns="method", values="mcc_mean")
grid_figure(cls[cls.model.eq("mlp")], "dataset", list(NAMES), "mcc", "MCC (MLP)", OUT / "classification_endpoints.pdf",
            ncols=4, ranks=[(means, "classification", "Average rank, 14 benchmarks (1 best)")])
# Clustering: rank diagrams of k-means (a, b) and BitBIRCH (c, d) only. The per-benchmark means are tabulated.
known = pd.read_csv(SRC / "clustering.csv")
known = known[known.population.eq("all_rows")].pivot_table(index="dataset", columns="method", values="ami_mean")
means = pd.read_csv(SRC / "class_count_blind.csv").pivot_table(index="dataset", columns="method", values="ami_mean")
ops = pd.read_csv(ROOT / "data/bitbirch_factorial/operating_points.csv")
REPR = {"synrfp-wl-r2-b2048-parity-delta": "synrfp_default", "synrfp-path-r2-b2048-parity-delta": "synrfp_optimal",
        **{m: m for m in ("drfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm")}}       # cRXNFP is constant when binarized
birch = [ops[ops.operating_point.eq(op) & ops.representation.isin(REPR)].assign(method=lambda t: t.representation.map(REPR))
         .pivot_table(index="endpoint", columns="method", values="ami_mean")
         for op in ("fixed_0.35", "closest_to_row_count_k")]
PANELS = ((known, "clustering_known", "k-means with the class count", None),
          (means, "clustering", "k-means without the class count", None),
          (birch[0], "bitbirch_fixed", "BitBIRCH at threshold 0.35", list(REPR.values())),
          (birch[1], "bitbirch_count", "BitBIRCH at the count-based threshold", list(REPR.values())))
style.apply_style(7)
H = 72
fig, axes = plt.subplots(2, 2, figsize=(176 / 25.4, H / 25.4))
fig.subplots_adjust(left=.02, right=.98, bottom=.01, top=1 - 6 / H, wspace=.08, hspace=.22)
for ax, letter, (table, task, title, methods) in zip(axes.flat, "abcd", PANELS):
    assert len(table) == 12, task
    table = merge_ecreact(table)                 # ten blocks: the three ECReact levels label the same reactions
    cd_panel(ax, table, True, task, g=PANEL, **({"methods": methods} if methods else {}))
    box = ax.get_position()
    fig.text(box.x0, box.y1 + 1 / H, letter, fontsize=9, fontweight="bold", ha="left", va="bottom")
    fig.text((box.x0 + box.x1) / 2, box.y1 + 1 / H, f"{title} (average rank, 1 best)", fontsize=7, ha="center", va="bottom", weight="bold")
fig.savefig(OUT / "clustering_ranks.pdf", metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)
print("wrote clustering_ranks.pdf")
bar = pd.read_csv(SRC / "barrier_eval_cells.csv")
grouped = bar[bar.protocol.str.contains("group|holdout", case=False)]
grid_figure(grouped, "dataset", list(NAMES), "rmse", "RMSE", OUT / "barrier_endpoints.pdf", single=True)

