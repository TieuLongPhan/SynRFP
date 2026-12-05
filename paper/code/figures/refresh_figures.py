"""Vector figures for the seven-task SynRFP benchmark paper."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]


from rdkit import Chem
import matplotlib.patches
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd

from style import schwaller_style as style


COLORS = {
    "synrfp_default": style.PRIMARY, "synrfp_optimal": style.PRIMARY,
    **{k: style.BASELINE_COLORS[k] for k in ("drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm")},
    "syncat": style.BASELINE_COLORS["graph"], "yieldbert": style.BASELINE_COLORS["rxnfp_ft"],
    "yieldbert_da": style.BASELINE_COLORS["rxnfp_ft_da"], "gnan": style.BASELINE_COLORS["graph"],
    "best_other": style.MUTED,
}
MARKERS = {"synrfp_default": "D", "synrfp_optimal": "D", "syncat": "^", "gnan": "^",
           "yieldbert": "v", "yieldbert_da": "s", "best_other": "o"}


def save(fig, directory, stem):
    fig.savefig(directory / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def marker_style(method):
    color = bar_color(method)
    return {"marker": style.METHOD_MARKER.get(method, MARKERS.get(method, "o")), "color": color, "mfc": color, "mec": color}


SELECTED_BLUE = "#2f6fb5"


def bar_color(method):
    if method == "synrfp_optimal":      # selected configuration: its own hue, distinct from the default purple
        return SELECTED_BLUE
    return COLORS[method]


def score_cloud(ax, data, methods, labels, metric, lower, upper, show_method_labels):
    """Mean score per method as a solid bar, black dots for the endpoints, SE whiskers."""
    means, errors, points = [], [], []
    for method in methods:
        values = data.loc[data.method == method, f"{metric}_mean"].to_numpy()
        means.append(values.mean())
        errors.append(values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0)
        points.append(values)
    positions = np.arange(len(methods))
    style.bars_with_dots(ax, positions, means, [bar_color(m) for m in methods], points, errors,
                         zero_line=False, width=.66, jitter=.2, dot_size=2.6)
    ax.set(xlim=(0, upper), ylim=(len(methods) - .45, -.55),
           yticks=positions, yticklabels=[labels[m] if show_method_labels else "" for m in methods])
    if show_method_labels:
        for label in ax.get_yticklabels():
            label.set_fontfamily("monospace")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def panel_heading(ax, letter, title, lift_mm=0.0):
    lift = lift_mm * 72 / 25.4
    ax.annotate(letter, xy=(-.02, 1), xycoords="axes fraction", xytext=(0, 12 + lift), textcoords="offset points",
                weight="bold", fontsize=9, va="bottom", ha="right")
    ax.set_title(title, fontsize=7, pad=5 + lift)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)


EXAMPLES = {
    "classification": ("target: mechanism class (SN2)", ("BrCc1ccsn1", "NCCN"), "NCCNCc1ccsn1", ""),
    "clustering": ("target: group by reaction type (Boc removal)", ("Cn1nnnc1CCNC(=O)OC(C)(C)C",), "Cn1nnnc1CCN", ""),
    "barrier": ("target: activation barrier", ("CC(CC=O)C1CC1",), "C[C](CC=O)C1CC1", ""),
    "yield": ("target: yield of the coupling", ("COc1ccc(Br)cc1", "Cc1ccc(N)cc1"), "COc1ccc(Nc2ccc(C)cc2)cc1", ""),
    "feasibility": ("target: feasible? (yes)", ("BrBr", "c1ccccc1"), "Brc1ccccc1", ""),
    "condition": ("target: best conditions", ("OC(C)CCc1ccccc1",), "FC(C)CCc1ccccc1", ""),
}


def inset_reaction(fig, ax, rect, key, bond=2.7):
    """Draw an example reaction in the empty part of `ax`; rect is (x, y, w, h) in axes fractions."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "schematics"))
    from common import MMAxes, draw_mol
    box = ax.get_position()
    cv = MMAxes(fig.add_axes([box.x0 + rect[0] * box.width, box.y0 + rect[1] * box.height,
                              rect[2] * box.width, rect[3] * box.height]))
    target, left, right, label = EXAMPLES[key]
    cv.text(cv.w / 2, cv.h - 1.6, target, size=6, color=style.MUTED)
    y = cv.h * .42
    xs, arrow, product = ((.10, .38), .58, .85) if len(left) == 2 else ((.17,), .52, .82)
    for fraction, smiles in zip(xs, left):
        draw_mol(cv, smiles, (fraction * cv.w, y), bond=bond, lw=.7, fontsize=4.8, color=style.TEXT, label_scale=.4)
    if len(left) == 2:
        cv.text(.24 * cv.w, y, "+", size=6, color=style.MUTED)
    cv.arrow((arrow * cv.w - 3.0, y), (arrow * cv.w + 3.0, y), color=style.MUTED, lw=.6, ms=5)
    pos = draw_mol(cv, right, (product * cv.w, y), bond=bond, lw=.7, fontsize=4.8, color=style.TEXT, label_scale=.4)
    for atom in Chem.MolFromSmiles(right).GetAtoms():
        if atom.GetNumRadicalElectrons():
            px, py = pos[atom.GetIdx()]
            cv.ax.plot([px + 1.4], [py + 1.3], "o", ms=1.5, color=style.TEXT, mew=0)
    if label:
        cv.text(cv.w / 2, 1.4, label, size=6.2, color=style.PRIMARY, weight="bold")


def construction(directory, wins, explained, changes, extras, endpoints=None, yield_panels=None):
    """Main Fig. 2: variance shares and the standardized change for every task, with the test counts."""
    style.apply_style(7)
    W, H = 160.0, 194.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def mm(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    ax = mm(30, 160, 118, 28)
    tasks = [name.capitalize() for name in explained.index]
    positions = np.arange(len(tasks))
    offset = np.zeros(len(tasks))
    colors = style.FACTOR_COLORS
    terms = ("mode", "tokenizer", "sketch", "radius", "interactions")
    names = {"mode": "Combination", "tokenizer": "Tokenizer", "sketch": "Sketch", "radius": "Radius",
             "interactions": "Interactions"}
    for term, color in zip(terms, colors):
        values = explained[term].to_numpy()
        ax.barh(positions, values, left=offset, height=.62, color=color, label=names[term])
        offset += values
    ax.set(yticks=positions, yticklabels=tasks, ylim=(len(tasks) - .5, -.5), xlim=(0, 1),
           xticks=(0, .25, .5, .75, 1), xlabel="Share of between-configuration score variance")
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.4), ncol=5, fontsize=6, handlelength=.9, columnspacing=.8,
              handletextpad=.35, borderaxespad=0)
    ax.set_title("What drives score differences", fontsize=7, pad=8)
    fig.text(1 / W, 191 / H, "a", fontsize=9, fontweight="bold", va="center")

    shape = (len(tasks), -1)
    positive = wins.improved.to_numpy().reshape(shape)
    total = wins.evaluated.to_numpy().reshape(shape)
    column = 1      # D+U versus D
    keys = ["classification", "clustering", "yield", "barrier", "feasibility", "reagent", "condition"]
    labels = ["Classification", "Clustering", "Yield", "Barrier", "Feasibility", "Reagent", "Condition set"]
    data = changes.copy()
    spread = data.groupby(["task", "dataset", "protocol"]).delta_mean.transform("std")
    data = data.assign(z=data.benefit_difference / spread).replace([np.inf, -np.inf], np.nan).dropna(subset=["z"])
    samples, means_by_panel = [], []
    for key in keys:
        part = data[data.task == key]
        samples.append(part.z.to_numpy())
        means_by_panel.append(part.groupby(["dataset", "protocol"]).z.mean().to_numpy())
    cx = mm(30, 98, 118, 32)
    colors_c = [style.PRIMARY if np.mean(v) >= 0 else style.TERTIARY for v in samples]
    style.violin_box(cx, range(7), samples, colors_c, width=.85, box_width=.2, dot_size=0)
    for i, vals in enumerate(means_by_panel):
        jitter = np.random.default_rng(i).uniform(-.15, .15, len(vals))
        cx.scatter(i + jitter, vals, s=8, color=style.TEXT, linewidths=0, alpha=.8, zorder=6)
        cx.scatter([i], [np.mean(samples[i])], marker="D", s=22, color="white", edgecolors=style.TEXT,
                   linewidths=.7, zorder=7)
        cx.text(i, 1.03, f"{int(positive[i, column])}/{int(total[i, column])}", transform=cx.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=6.4, color=colors_c[i], weight="bold")
    cx.text(-.7, 1.03, "tests won", transform=cx.get_xaxis_transform(), ha="right", va="bottom", fontsize=5.8,
            color=style.MUTED)
    cx.axhline(0, color=style.TEXT, lw=.7, ls=(0, (3, 3)), zorder=1)
    cx.yaxis.grid(True, color="#e5e7eb", lw=.5); cx.set_axisbelow(True)
    cx.set_xticks(range(7)); cx.set_xticklabels(labels, fontsize=6.4, rotation=30, ha="right", rotation_mode="anchor")
    cx.set_xlim(-.6, 6.6)
    cx.set_ylim(-4.5, 4.5)
    cx.set_ylabel("Effect size of pooled context\n(change \u00f7 delta-only spread)", fontsize=6.4)
    cx.spines[["top", "right"]].set_visible(False)
    fig.text(89 / W, 139 / H, "Effect of moving half the delta bits to pooled context", fontsize=7, ha="center",
             va="center")
    fig.text(1 / W, 139 / H, "b", fontsize=9, fontweight="bold", va="center")
    # c: mean rank of each factor level; d: the best construction for each task
    # c and d: the same effect size endpoint by endpoint for the tasks with several endpoints
    def endpoint_panel(rect, tasks_labels, title, letter, y_text, xlim=(-4.5, 4.5)):
        ex = mm(*rect)
        samples, labels_e, cols, gaps = [], [], [], 0
        for entry in tasks_labels:
            key, label_map = entry[0], entry[1]
            keep_empty = len(entry) > 2 and entry[2]
            keys_here = key if isinstance(key, tuple) else (key,)
            part = data[data.task.isin(keys_here)]
            column_name = "protocol" if key == "yield" else "dataset"
            names_ = [n for n in label_map if keep_empty or n in set(part[column_name])]
            for n in names_:
                sel = part[part[column_name] == n]
                samples.append(sel.z.to_numpy()); labels_e.append(label_map[n])
                cols.append(style.PRIMARY if len(sel) and sel.z.mean() >= 0 else style.TERTIARY)
            samples.append(np.array([])); labels_e.append(""); cols.append(style.PRIMARY)
        samples, labels_e, cols = samples[:-1], labels_e[:-1], cols[:-1]
        pos = [i for i, v in enumerate(samples) if len(v)]
        style.violin_units(ex, pos, [samples[i] for i in pos], [cols[i] for i in pos], horizontal=True, width=.8,
                           dot_size=2.0)
        ex.axvline(0, color=style.TEXT, lw=.7, ls=(0, (3, 3)), zorder=0)
        ex.set_yticks(range(len(samples))); ex.set_yticklabels(labels_e, fontsize=5.2)
        ex.set_ylim(len(samples) - .4, -.6); ex.set_xlim(*xlim)
        ex.xaxis.grid(True, color="#e5e7eb", lw=.5); ex.set_axisbelow(True)
        ex.tick_params(axis="y", length=0, pad=2)
        ex.set_xlabel(f"Effect size\n({title})", fontsize=6.2)
        ex.spines[["top", "right", "left"]].set_visible(False)
        fig.text((rect[0] - 20) / W, y_text / H, letter, fontsize=9, fontweight="bold", va="center")

    cls_map = dict(list(endpoints.items())[:14])
    endpoint_panel((22, 12, 36, 66), [("classification", cls_map, True)], "classification", "c", 84)
    endpoint_panel((82, 12, 32, 66), [("clustering", cls_map, True),
                                     (("feasibility", "reagent", "condition"),
                                      {"feasibility": "Feasibility", "reagent": "Reagent", "condition": "Condition set"})],
                   "clustering and single tests", "d", 84, xlim=(-8, 4))
    endpoint_panel((136, 12, 22, 66), [("yield", yield_panels), ("barrier", endpoints)],
                   "yield and barriers", "e", 84, xlim=(-3, 15))
    save(fig, directory.parents[1] / "main", "construction")


def tint(color, amount=.78):
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def construction_rows(directory, wins, explained, changes, extras, endpoints=None, yield_panels=None):
    """Main figure on side combination: variance and effect of context by task, then every benchmark."""
    style.apply_style(7)
    W, H = 160.0, 156.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def mm(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    keys = ["classification", "clustering", "yield", "barrier", "feasibility", "reagent", "condition"]
    names = ["Classification", "Clustering", "Yield", "Barriers", "Feasibility", "Reagents", "Conditions"]
    top, height = 81.0, 32.0
    row = height / 7
    ylim = (6.5, -.5)

    # a: variance shares
    ax = mm(21, top, 52, height)
    offset = np.zeros(7)
    colors = style.FACTOR_COLORS
    terms = ("mode", "tokenizer", "sketch", "radius", "interactions")
    # designs that keep the direction of the change (D, D+U, D+S), from code/analysis/review_recalculations.py
    share = pd.read_csv(Path(__file__).resolve().parents[2] / "data/review_recalculations/variance_share.csv")
    share = share[share.modes.eq("without_U")].set_index("task").loc[keys]
    labels_t = {"mode": "Combination", "tokenizer": "Tokenizer", "sketch": "Sketch", "radius": "Radius",
                "interactions": "Interactions"}
    for term, color in zip(terms, colors):
        values = share[term].to_numpy()
        ax.barh(range(7), values, left=offset, height=.74, color=color, label=labels_t[term], lw=.5,
                edgecolor="white")
        for y, (start, value) in enumerate(zip(offset, values)):
            if value >= .145:
                ax.text(start + value / 2, y, f"{100 * value:.0f}", ha="center", va="center", fontsize=5.4,
                        color="white" if color in style.FACTOR_COLORS[:2] else style.TEXT)
        offset += values
    ax.set(xlim=(0, 1), ylim=ylim, yticks=range(7), yticklabels=names, xticks=(0, .25, .5, .75, 1),
           xticklabels=("0", "25", "50", "75", "100"), xlabel="Share of score variance (%)")
    ax.tick_params(axis="y", length=0, pad=3, labelsize=6.4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), ncol=1, fontsize=5.8, handlelength=.8,
              handletextpad=.35, labelspacing=.9, borderaxespad=0, frameon=False)
    fig.text(1 / W, 118.5 / H, "b", fontsize=9, fontweight="bold", va="center")
    fig.text(21 / W, 118.5 / H, "Variance among D, D+U, D+S", fontsize=6.8, fontweight="bold", va="center")

    # b: effect size of pooled context
    data = changes.copy()
    spread = data.groupby(["task", "dataset", "protocol"]).delta_mean.transform("std")
    data = data.assign(z=data.benefit_difference / spread).replace([np.inf, -np.inf], np.nan).dropna(subset=["z"])
    samples = [data[data.task == k].z.to_numpy() for k in keys]
    bx = mm(98, top, 50, height)
    cols = [style.PRIMARY if v.mean() >= 0 else "#8b929d" for v in samples]
    for i, (vals, color) in enumerate(zip(samples, cols)):
        body = bx.violinplot([vals], positions=[i], vert=False, widths=.9, showextrema=False, points=400)["bodies"][0]
        body.set_facecolor(color); body.set_edgecolor(color); body.set_linewidth(.7); body.set_alpha(.35)
        q1, median, q3 = np.percentile(vals, [25, 50, 75])
        bx.plot([q1, q3], [i, i], color=color, lw=3.2, solid_capstyle="butt", zorder=3)
        bx.plot([median] * 2, [i - .17, i + .17], color="white", lw=1.1, zorder=4)
        panel_means = data[data.task == keys[i]].groupby(["dataset", "protocol"]).z.mean().to_numpy()
        bx.scatter(panel_means, i + np.random.default_rng(i).uniform(-.2, .2, len(panel_means)), s=6,
                   color=style.TEXT, linewidths=0, alpha=.7, zorder=5)
        bx.scatter([vals.mean()], [i], marker="D", s=20, color="white", edgecolors=style.TEXT, linewidths=.8, zorder=6)
    bx.axvline(0, color=style.TEXT, lw=.7, ls=(0, (3, 3)), zorder=0)
    bx.set_xscale("asinh", linear_width=2)
    bx.set(xlim=(-10, 17), ylim=ylim, yticks=[], xlabel="Effect size of pooled context")
    bx.set_xticks((-8, -4, -2, -1, 0, 1, 2, 4, 12), ("\u22128", "\u22124", "\u22122", "\u22121", "0", "1", "2", "4", "12"))
    bx.minorticks_off()
    bx.tick_params(axis="x", labelsize=5.8)
    bx.spines[["top", "right", "left"]].set_visible(False)
    bx.xaxis.grid(True, color="#e5e7eb", lw=.5); bx.set_axisbelow(True)
    bx.text(1.04, -.95, "gains", transform=bx.get_yaxis_transform(), va="center", fontsize=5.8, color=style.MUTED)
    if min(v.min() for v in samples) < -10 or max(v.max() for v in samples) > 17:
        raise ValueError("Effect sizes fall outside the axis")
    positive = wins.improved.to_numpy().reshape(7, -1)[:, 1]
    total = wins.evaluated.to_numpy().reshape(7, -1)[:, 1]
    for i in range(7):
        bx.text(1.04, i, f"{int(positive[i])}/{int(total[i])}", transform=bx.get_yaxis_transform(), va="center",
                fontsize=6.2, color=cols[i], weight="bold")
    fig.text(93 / W, 118.5 / H, "c", fontsize=9, fontweight="bold", va="center")
    fig.text(98 / W, 118.5 / H, "Context helps or hurts by task", fontsize=6.8, fontweight="bold",
             va="center")

    benchmark_panel(mm, fig, W, H)
    association_panels(mm, fig, W, H, changes)
    save(fig, directory.parents[1] / "main", "construction")
    selection_figure(directory.parent)


def association_panels(mm, fig, W, H, changes):
    """Fig. panels d to f: the change from D to D+U in every classification, barrier and yield dataset.

    One violin per benchmark, dataset or split over the 18 designs, with the interquartile range, the range
    and the mean, which is printed at right. Classification and barrier rows are ordered by the statistic printed
    beside the mean.
    """
    root = Path(__file__).resolve().parents[2]
    gain_color, loss_color = style.PRIMARY, "#8b929d"

    def rows(ax, samples, labels, xlabel, digits, notes=None, header=None):
        def signed(v):
            text = f"{v:+.{digits}f}".replace("-", "\u2212")
            return text.lstrip("+\u2212") if float(f"{v:.{digits}f}") == 0 else text

        for i, values in enumerate(samples):
            if len(values) < 18 or len(values) % 18:
                raise ValueError("Expected 18 designs per dataset")
            color = gain_color if values.mean() > 0 else loss_color
            body = ax.violinplot([values], positions=[i], vert=False, widths=.9, showextrema=False)["bodies"][0]
            body.set_facecolor(color); body.set_edgecolor("none"); body.set_alpha(.32)
            q1, q3 = np.percentile(values, [25, 75])
            ax.plot([values.min(), values.max()], [i, i], color=color, lw=.7, zorder=2)
            ax.plot([q1, q3], [i, i], color=color, lw=3.2, solid_capstyle="butt", zorder=3)
            ax.scatter([values.mean()], [i], marker="D", s=15, color="white", edgecolors=style.TEXT, linewidths=.7,
                       zorder=5)
            ax.text(1.03, i, signed(values.mean()), transform=ax.get_yaxis_transform(), va="center", fontsize=5.8,
                    color=color, fontweight="bold")
        above = -.5 - 1.9 / (ax.get_position().height * H) * len(samples)       # header line 1.9 mm above the rows
        ax.text(1.03, above, "mean", transform=ax.get_yaxis_transform(), va="center", fontsize=5.6, color=style.MUTED)
        if notes:
            for i, text in enumerate(notes):
                ax.text(1.55, i, text, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.8,
                        color=style.TEXT)
            ax.text(1.55, above, header, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.6,
                    color=style.MUTED)
        ax.axvline(0, color=style.TEXT, lw=.6, ls=(0, (3, 3)), zorder=0)
        ax.set(ylim=(len(samples) - .45, -.55), yticks=range(len(samples)), yticklabels=labels, xlabel=xlabel)
        ax.tick_params(axis="y", length=0, pad=2, labelsize=6)
        ax.tick_params(axis="x", labelsize=5.8)
        ax.xaxis.label.set_size(6.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.xaxis.grid(True, color="#eef0f3", lw=.5); ax.set_axisbelow(True)

    def pick(task, dataset=None, protocol=None):
        part = changes[changes.task == task]
        if dataset:
            part = part[part.dataset == dataset]
        if protocol:
            part = part[part.protocol == protocol]
        return part["barrier_rmse_reduction_pct" if task == "barrier" else "benefit_difference"].to_numpy()

    names = {"ecreact_1": "ECReact L1", "ecreact_2": "ECReact L2", "ecreact_3": "ECReact L3", "mech_1": "Mech L1",
             "mech_2": "Mech L2", "schneider_b": "Schneider B", "schneider_ub": "Schneider UB",
             "syntemp_r0": "SynTemp R0", "syntemp_r1": "SynTemp R1", "syntemp_r2": "SynTemp R2",
             "tpl_b": "TPL B", "tpl_ub": "TPL UB", "uspto50k_b": "USPTO50K B", "uspto50k_ub": "USPTO50K UB"}

    # d: classification benchmarks, ordered by their mixed-label share
    data = pd.read_csv(root / "data/delta_ceiling/endpoint_summary.csv")
    d = data[(data.tokenizer == "wl_r2") & (data.channel_set == "D")].set_index("endpoint")
    if len(d) != 14:
        raise ValueError("Expected 14 classification benchmarks")
    order = d.collision_share.sort_values(ascending=False, kind="stable").index
    samples = [pick("classification", k) for k in order]
    for k, values in zip(order, samples):
        assert abs(values.mean() - d.published_mlp_context_mcc_change[k]) < 1e-9
    rows(mm(19, 9, 33, 56), samples, [names[k] for k in order], "MCC change", 3,
         [f"{100 * d.collision_share[k]:.2f}" if d.collision_share[k] < .001 else f"{100 * d.collision_share[k]:.1f}"
          for k in order], "mixed %")

    # e: barrier datasets, ordered by the share of variance that pooled counts resolve
    barrier_names = {"b97xd3": "B97XD3", "cyclo": "Cyclo", "e2": "E2", "e2sn2": "E2/SN2", "gdb7": "GDB7",
                     "rdb7": "RDB7", "rgd1": "RGD1", "sn2": "SN2", "snar": "SNAr"}
    g = pd.read_csv(root / "data/clustering_barrier/barrier_groups.csv").set_index("dataset")
    share = g.within_variance_reduction_fraction_of_dataset
    order = share.sort_values(ascending=False, kind="stable").index
    samples = [pick("barrier", k) for k in order]
    for k, values in zip(order, samples):
        assert abs(values.mean() - g.published_mean_rmse_reduction_pct[k]) < 1e-6
    ax = mm(100, 38, 33, 27)
    rows(ax, samples, [barrier_names[k] for k in order], "RMSE reduction (%)", 1,
         [f"{100 * share[k]:.1f}" for k in order], "resolved %")
    # SN2 and E2/SN2 refitted without their identity substitutions (request 101, part H)
    refit = pd.read_csv(root / "data/review_controls/request101/H/barrier_no_identity_fit_summary.csv").set_index("dataset")
    for key in ("sn2", "e2sn2"):
        ax.scatter([refit.rmse_reduction_pct[key]], [list(order).index(key)], marker="D", s=17, facecolors="white",
                   edgecolors="#d97706", linewidths=1.1, zorder=6)

    # f: yield panels
    panels = (("bh_classic", "bh_random", "BH random"), ("bh_classic", "bh_published_ood", "BH holdouts"),
              ("ncs_bh", "ncs_cluster_ood", "BH clusters"), ("suzuki_hte", "suzuki_random", "Suzuki random"))
    rows(mm(100, 9, 43, 13.5), [pick("yield", a, b) for a, b, _ in panels], [n for *_, n in panels],
         "Change in yield $R^2$", 3)

    for letter, x, y, title in (("d", 1, 70.0, "Classification: 14 benchmarks"), ("e", 79, 70.0, "Barriers: 9 datasets"),
                                ("f", 79, 28.0, "Yield: 4 evaluations")):
        fig.text(x / W, y / H, letter, fontsize=9, fontweight="bold", va="center")
        fig.text((x + 5) / W, y / H, title, fontsize=6.8, fontweight="bold", va="center")


def benchmark_panel(mm, fig, W, H):
    """Fig. panel a: mean score of the SynRFP default and five other fingerprints on one comparison per task,
    shaded by rank among the six (ties at the three printed decimals share a rank)."""
    root = Path(__file__).resolve().parents[2]
    data = pd.read_csv(root / "data/benchmark_refresh/source_data/benchmark_overview.csv").set_index(["task", "evaluation"])
    tasks = (("classification", "Multilayer perceptron", "Classification", "MCC"),
             ("clustering", "Withheld count, all rows", "Clustering", "AMI"),
             ("yield", "Mean of panels", "Yield", "$R^2$"), ("barrier", "Mean of datasets", "Barriers", "$R^2$"),
             ("feasibility", "FREA expert test", "Feasibility", "AUROC"),
             ("reagent", "Reactant grouped", "Reagents", "micro-F1"),
             ("condition", "Reactant grouped", "Conditions", "micro-F1"))
    methods = {"synrfp_default": "SynRFP", "drfp": "DRFP", "crxnfp": "cRXNFP", "rdkit_diff": "RDKit-d",
               "rdkit_struct": "RDKit-s", "rxnfp_mlm": "RXNFP-MLM"}
    scores = np.array([[data.loc[(task, ev), m] for task, ev, *_ in tasks] for m in methods], float)
    ranks = pd.DataFrame(scores.round(3)).rank(axis=0, ascending=False, method="min").to_numpy()
    mean_rank = ranks.mean(axis=1)
    order = np.argsort(mean_rank, kind="stable")
    if order[0] != 0 or (ranks[0] == 1).sum() != 7:
        raise ValueError("The SynRFP default no longer ranks first or tied first on every task")
    shade = {1: "#6fc0b5", 2: "#92d0c7", 3: "#b1ded7", 4: "#cbeae5", 5: "#e0f3f0", 6: "#f2faf9"}
    x0, y0, width, height = 22.0, 123.5, 127.0, 20.0
    ax = mm(x0, y0, width, height)
    ax.set(xlim=(0, 8.15), ylim=(6, 0))
    ax.axis("off")
    for r, i in enumerate(order):
        name = list(methods.values())[i]
        ax.text(-.06, r + .5, name, ha="right", va="center", fontsize=6.2, family="monospace",
                fontweight="bold" if i == 0 else "normal", clip_on=False)
        for c in range(7):
            rank = int(ranks[i, c])
            ax.add_patch(plt.Rectangle((c + .02, r + .05), .96, .9, color=shade[rank], lw=0))
            ax.text(c + .5, r + .5, f"{scores[i, c]:.3f}", ha="center", va="center", fontsize=6.2,
                    color=style.TEXT, fontweight="bold" if rank == 1 else "normal")
        ax.text(7.65, r + .5, f"{mean_rank[i]:.1f}", ha="center", va="center", fontsize=6.4,
                fontweight="bold" if i == 0 else "normal")
    for c, (*_, title, metric) in enumerate(tasks):
        ax.text(c + .5, -1.25, title, ha="center", va="center", fontsize=6.4, fontweight="bold", clip_on=False)
        ax.text(c + .5, -.45, metric, ha="center", va="center", fontsize=5.8, color=style.MUTED, clip_on=False)
    ax.text(7.65, -.85, "mean\nrank", ha="center", va="center", fontsize=5.8, color=style.MUTED, clip_on=False)
    bar = mm(x0 + width + 3.0, y0 + .5, 2.4, height - 1.0)
    bar.set(xlim=(0, 1), ylim=(6, 0), xticks=[], yticks=[r + .5 for r in range(6)])
    for r in range(6):
        bar.add_patch(plt.Rectangle((0, r), 1, 1, color=shade[r + 1], lw=0))
    bar.yaxis.tick_right()
    bar.set_yticklabels([str(r + 1) for r in range(6)], fontsize=5.6)
    bar.tick_params(axis="y", length=0, pad=1.5)
    for side in bar.spines.values():
        side.set_visible(False)
    fig.text((x0 + width + 4.2) / W, (y0 + height + 2.0) / H, "rank", ha="center", va="center", fontsize=5.8,
             color=style.MUTED)
    fig.text(1 / W, 153.0 / H, "a", fontsize=9, fontweight="bold", va="center")
    fig.text(6 / W, 153.0 / H, "SynRFP against five other reaction fingerprints", fontsize=6.8, fontweight="bold",
             va="center")


def selection_figure(directory):
    """SI figure: D against D+U on eight further sources and the choices of two training-only selectors."""
    style.apply_style(7)
    W, H = 160.0, 50.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    selection_panel(lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H]), fig, W, H)
    save(fig, directory, "selection_replay")


def selection_panel(mm, fig, W, H):
    """The change from D to D+U on 25 outer folds of eight further sources, and how two
    selectors that see only training rows chose between them (request 108, part B)."""
    root = Path(__file__).resolve().parents[2]
    folds = pd.read_csv(root / "data/selection_replay/folds.csv").query("placement == 'primary'")
    sources = pd.read_csv(root / "data/selection_replay/sources.csv").query("placement == 'primary'").set_index("source_id")
    rows = (("chemlex_amide_conversion", "ChemLex"), ("general_scope_aryl_yield", "Imidazole"),
            ("hte_os_suzuki_lc_area", "HTE OS"), ("mannich_enantiomeric_excess", "Mannich"),
            ("slap_lcms_ratio", "SLAP"), ("marts_db_mechanism", "MARTS"),
            ("metxbiodb_human_phase_ii", "MetXBioDB"), ("nicolit_mechanism", "NiCOlit"))
    ax = mm(21, 9.0, 74, 30)
    at = ax.get_yaxis_transform()
    frac = lambda x: (x - 21) / 74
    columns = (108.0, 120.0, 138.0, 152.0)
    rng = np.random.default_rng(0)
    shade = mpl.colors.LinearSegmentedColormap.from_list("folds", ("#f4f2f9", "#b9a3d8", style.PRIMARY))
    positions = [0, 1, 2, 3, 4, 5.35, 6.35, 7.35]
    low, high = np.inf, -np.inf
    for y, (source, _) in zip(positions, rows):
        part = folds[folds.source_id == source]
        if len(part) != 25:
            raise ValueError(f"Expected 25 folds for {source}")
        regression = part.task.iloc[0] == "regression"
        scale = 1.0 if regression else 100.0
        values = scale * part.du_minus_d.to_numpy()
        low, high = min(low, values.min()), max(high, values.max())
        row = sources.loc[source]
        if not np.isclose(values.mean(), scale * row.mean_du_minus_d):
            raise ValueError(f"Fold values do not reproduce the mean of {source}")
        color = style.PRIMARY if values.mean() > 0 else "#8b929d"
        body = ax.violinplot([values], positions=[y], vert=False, widths=.88, showextrema=False)["bodies"][0]
        body.set_facecolor(color); body.set_edgecolor(color); body.set_linewidth(.7); body.set_alpha(.35)
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        ax.plot([q1, q3], [y, y], color=color, lw=2.8, solid_capstyle="butt", zorder=3)
        ax.scatter(values, y + rng.uniform(-.2, .2, 25), s=3, color=style.TEXT, linewidths=0, alpha=.55, zorder=4)
        ax.scatter([values.mean()], [y], marker="D", s=17, color="white", edgecolors=style.TEXT, linewidths=.8,
                   zorder=5)
        # folds choosing D+U as shaded dots, as in the yield plates, and the smaller mean shortfall in bold
        for x, count in zip(columns[:2], (int(row.rule_du_folds), int(row.nested_du_folds))):
            ax.scatter([frac(x)], [y], transform=at, s=92, color=shade(count / 25), edgecolors="#c9c2d6",
                       linewidths=.4, clip_on=False, zorder=6)
            ax.text(frac(x), y, f"{count}", transform=at, ha="center", va="center", fontsize=5.4,
                    color="white" if count > 12 else style.TEXT, zorder=7)
        shortfall = [round(abs(scale * v), 2) for v in (row.mean_rule_shortfall, row.mean_nested_shortfall)]
        for x, value in zip(columns[2:], shortfall):
            best = value == min(shortfall)
            ax.text(frac(x), y, f"{value:.2f}", transform=at, ha="center", va="center", fontsize=6.4,
                    color=style.TEXT if best else style.MUTED, fontweight="bold" if best else "normal")
    ax.axvline(0, color=style.TEXT, lw=.6, ls=(0, (3, 3)), zorder=0)
    ax.axhline(4.68, color="#d1d5db", lw=.6)
    for x, text in zip(columns, ("1% rule", "CV", "1% rule", "CV")):
        ax.text(frac(x), -.95, text, transform=at, ha="center", va="center", fontsize=6.2, color=style.MUTED)
    for x, text in ((114.0, "Folds choosing D+U"), (145.0, "Mean shortfall")):
        ax.text(frac(x), -2.0, text, transform=at, ha="center", va="center", fontsize=6.4, color=style.TEXT,
                fontweight="bold")
    ax.set(ylim=(7.85, -.55), yticks=positions, yticklabels=[name for _, name in rows],
           xlabel="Gain from D+U (regression, % of D RMSE; classification, MCC points)")
    pad = .04 * (high - low)
    ax.set_xlim(low - pad, high + pad)
    ax.tick_params(axis="y", length=0, pad=3, labelsize=6.4)
    ax.tick_params(axis="x", labelsize=5.8)
    ax.xaxis.label.set_size(6.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.xaxis.grid(True, color="#e5e7eb", lw=.5); ax.set_axisbelow(True)
    fig.text(1 / W, 52 / H, "Choosing D or D+U on eight further sources", fontsize=6.8, fontweight="bold",
             va="center")


def construction_detail(directory, changes, endpoints, yield_panels):
    """Heat map of the paired change D+U minus D: rows are endpoints grouped by task, columns
    the 18 matched constructions grouped by tokenizer, radius and sketch."""
    style.apply_style(7)
    tasks = [("classification", "Classification", "MCC"), ("clustering", "Clustering", "AMI"),
             ("yield", "Yield", "R\u00b2"), ("barrier", "Barriers", "RMSE %"),
             ("feasibility", "Feasibility", "AUROC"), ("reagent", "Reagents", "F1"),
             ("condition", "Conditions", "F1")]
    tok_order, sk_order = ["wl", "morgan", "path"], ["parity", "minhash", "cw"]
    cols = [(t, r, k) for t in tok_order for r in (2, 3) for k in sk_order]
    rows, groups = [], []
    for task, title, unit in tasks:
        data = changes.loc[changes.task.eq(task)]
        metric = "barrier_rmse_reduction_pct" if task == "barrier" else "benefit_difference"
        key, labels = (("protocol", yield_panels) if task == "yield" else ("dataset", endpoints))
        g = dict(tuple(data.groupby(key)))
        names = [n for n in labels if n in g] or list(g)
        scale = np.abs(data[metric]).quantile(.95)
        start = len(rows)
        for name in names:
            sub = g[name].set_index(["tokenizer", "radius", "sketch"])[metric]
            vals = np.array([sub.loc[c] for c in cols], dtype=float)
            if len(vals) != 18 or not np.isfinite(vals).all():
                raise ValueError(f"Expected 18 finite paired changes for {task}/{name}")
            label = labels.get(name, title) if isinstance(labels, dict) else name
            rows.append((label if len(names) > 1 else title, vals / scale, vals.mean() / scale, vals.mean(), task))
        groups.append((title, unit, start, len(rows)))
    n = len(rows)
    W, rh = 176.0, 2.65
    H = 16 + n * rh + 2.2 * (len(groups) - 1) + 12
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    cmap = LinearSegmentedColormap.from_list("ctx", ["#6b7280", "#d9dde2", "#ffffff", "#ddd0f0", style.PRIMARY])
    x0, cw = 44.0, 5.2
    y = H - 15.5
    canvas = fig.add_axes([0, 0, 1, 1]); canvas.set_axis_off(); canvas.set_xlim(0, W); canvas.set_ylim(0, H)
    gap = 2.2
    for gi, (title, unit, start, stop) in enumerate(groups):
        top = y
        for r in range(start, stop):
            label, vals, mean, raw, task_name = rows[r]
            for c, v in enumerate(vals):
                cx = x0 + c * cw + (c // 6) * 1.6
                canvas.add_patch(plt.Rectangle((cx, y - rh), cw - .35, rh - .35, fc=cmap(.5 + .5 * np.clip(v, -1, 1)),
                                               ec="none"))
            if stop - start > 1:
                canvas.text(x0 - 1.5, y - rh / 2, label, ha="right", va="center", fontsize=5.8)
            # mean as a short bar to the right
            mx = x0 + 18 * cw + 2 * 1.6 + 12
            canvas.plot([mx, mx], [y - rh + .3, y - .3], color="#d1d5db", lw=.4)
            canvas.add_patch(plt.Rectangle((mx, y - rh * .78), 9 * np.clip(mean, -1, 1), rh * .56,
                                           fc=style.PRIMARY if mean > 0 else "#9ca3af", ec="none"))
            txt = f"{raw:+.1f}%" if task_name == "barrier" else f"{raw:+.3f}"
            canvas.text(mx + 11, y - rh / 2, txt.replace("-", "\u2212"), ha="left", va="center", fontsize=5.4,
                        color=style.TEXT)
            y -= rh
        # group bracket
        bx = 6.5 if stop - start > 1 else x0 - 1.5
        if stop - start > 1:
            canvas.plot([x0 - 24, x0 - 24], [top - .4, y + .4], color="#6b7280", lw=.6)
            canvas.text(x0 - 25.5, (top + y) / 2, title, ha="right", va="center", fontsize=6.4, weight="bold")
        else:
            canvas.text(x0 - 1.5, top - rh / 2, title, ha="right", va="center", fontsize=6.4, weight="bold")
        y -= gap
    # column headers
    yh = H - 8
    for t, tname in enumerate(("WL", "Morgan", "Path")):
        cx0 = x0 + t * 6 * cw + t * 1.6
        canvas.text(cx0 + 3 * cw, yh + 4.2, tname, ha="center", fontsize=6.6, weight="bold")
        canvas.plot([cx0 + .3, cx0 + 6 * cw - .6], [yh + 2.4, yh + 2.4], color="#6b7280", lw=.5)
        for r in range(2):
            canvas.text(cx0 + (3 * r + 1.5) * cw, yh + .6, f"r{r + 2}", ha="center", fontsize=5.6)
            for k, sk in enumerate("PMC"):
                canvas.text(cx0 + (3 * r + k + .5) * cw, yh - 3.4, sk, ha="center", fontsize=5.4, color="#6b7280")
    mx = x0 + 18 * cw + 2 * 1.6 + 12
    canvas.text(mx + 5, yh + .6, "Mean", ha="center", fontsize=6.0, weight="bold")
    canvas.plot([mx, mx], [y + 2.2, H - 15.5], color="#6b7280", lw=.5, zorder=3)
    # colour key
    ky = 5.5
    kx = x0 + 3 * cw
    for i in range(60):
        canvas.add_patch(plt.Rectangle((kx + i * .9, ky), .9, 2.2, fc=cmap(i / 59), ec="none"))
    canvas.text(kx - 1.5, ky + 1.1, "D better", ha="right", va="center", fontsize=6)
    canvas.text(kx + 54 + 1.5, ky + 1.1, "D+U better", ha="left", va="center", fontsize=6)
    canvas.text(kx + 27, ky - 2.2, "change scaled within each task", ha="center", va="center", fontsize=5.6,
                color="#6b7280")
    save(fig, directory, "construction_detail")


def rank_surface(ax, ranks, shades, norm, mode_labels, tokenizer_labels):
    """Draw one flat tile per categorical combination, joined by vertical faces."""
    n_modes, n_tokenizers = ranks.shape
    faces, colors = [], []
    for mode, tokenizer in np.ndindex(ranks.shape):
        x0, x1 = mode - .5, mode + .5
        y0, y1 = tokenizer - .5, tokenizer + .5
        rank = ranks[mode, tokenizer]
        faces.append([(x0, y0, rank), (x1, y0, rank), (x1, y1, rank), (x0, y1, rank)])
        colors.append(shades(norm(rank)))
        if mode + 1 < n_modes:
            neighbor = ranks[mode + 1, tokenizer]
            faces.append([(x1, y0, rank), (x1, y1, rank), (x1, y1, neighbor), (x1, y0, neighbor)])
            colors.append("#c9bed4")
        if tokenizer + 1 < n_tokenizers:
            neighbor = ranks[mode, tokenizer + 1]
            faces.append([(x0, y1, rank), (x1, y1, rank), (x1, y1, neighbor), (x0, y1, neighbor)])
            colors.append("#ddd5e5")

    floor = 72
    for x in np.arange(n_modes + 1) - .5:
        ax.plot([x, x], [-.5, n_tokenizers - .5], [floor, floor], color=style.GRID, lw=.65)
    for y in np.arange(n_tokenizers + 1) - .5:
        ax.plot([-.5, n_modes - .5], [y, y], [floor, floor], color=style.GRID, lw=.65)
    x, y = np.indices(ranks.shape)
    ax.scatter(x.ravel(), y.ravel(), floor, c=ranks.ravel(), cmap=shades, norm=norm,
               s=14, edgecolors="#655a71", linewidths=.35, depthshade=False)
    ax.add_collection3d(Poly3DCollection(faces, facecolors=colors, edgecolors="#655a71", linewidths=.4))
    ax.set(
        xlim=(-.5, n_modes - .5), ylim=(-.5, n_tokenizers - .5), zlim=(72, 1),
        xticks=range(n_modes), xticklabels=mode_labels,
        yticks=range(n_tokenizers), yticklabels=tokenizer_labels,
        zticks=(72, 48, 24, 1),
    )
    ax.set_xlabel("Side combination", labelpad=2)
    ax.set_ylabel("Tokenizer", labelpad=3)
    ax.view_init(elev=41, azim=-58)
    ax.set_proj_type("ortho")
    ax.set_box_aspect((4, 3.3, 2.5), zoom=1.085)
    ax.text2D(.85, .83, "Mean rank", transform=ax.transAxes, fontsize=7)
    ax.tick_params(axis="both", pad=0, labelsize=7)
    ax.tick_params(axis="z", pad=0, labelsize=7)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
        axis.line.set_color(style.MUTED)
        axis.line.set_linewidth(.6)


def score_boxes(ax, samples, methods, labels, show_method_labels):
    """One box per fingerprint, with every scored unit as a dot and the mean as a diamond."""
    rng = np.random.default_rng(0)
    for row, (method, values) in enumerate(zip(methods, samples)):
        color = bar_color(method)
        ax.boxplot([values], positions=[row], vert=False, widths=.64, whis=(0, 100), patch_artist=True,
                   manage_ticks=False, showcaps=False, boxprops=dict(facecolor=tint(color, .68), edgecolor=color, lw=.8),
                   medianprops=dict(color=color, lw=1.5), whiskerprops=dict(color=color, lw=.8), zorder=2)
        ax.scatter(values, row + rng.uniform(-.17, .17, len(values)), s=4.5, color=style.TEXT, alpha=.6, lw=0, zorder=3)
        ax.scatter([np.mean(values)], [row], marker="D", s=19, color=color, edgecolors="white", linewidths=.7, zorder=4)
    ax.set(ylim=(len(methods) - .45, -.55), yticks=range(len(methods)),
           yticklabels=[labels[m] if show_method_labels else "" for m in methods])
    if show_method_labels:
        style.mono_ticks(ax, "y")
    ax.axhline(1.5, color=style.GRID, lw=.8, zorder=0)
    ax.xaxis.grid(True, color=style.GRID, lw=.5)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def rank_map(ax, panels, methods):
    """Rank of each fingerprint's mean score (to the displayed three decimals) on every task."""
    means = pd.DataFrame([[np.mean(v) for v in samples] for samples in panels], columns=list(methods)).round(3)
    ranks = means.rank(axis=1, ascending=False, method="min").to_numpy().T
    values = np.column_stack([ranks, ranks.mean(axis=1)])
    shades = LinearSegmentedColormap.from_list("rank", [style.PRIMARY, "white"])
    ax.imshow(values, cmap=shades, vmin=-.5, vmax=7, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        text = f"{v:.1f}" if j == len(panels) else f"{v:.0f}"
        ax.text(j, i, text, ha="center", va="center", fontsize=6.3, color="white" if v < 2.6 else style.TEXT)
    ax.set_xticks(range(values.shape[1]), [*"abcdefg"[:len(panels)], "mean"])
    ax.set_yticks([])
    for edge in np.arange(values.shape[1] + 1) - .5:
        ax.axvline(edge, color="white", lw=.8)
    for edge in np.arange(len(methods) + 1) - .5:
        ax.axhline(edge, color="white", lw=.8)
    ax.axvline(len(panels) - .5, color="white", lw=3)
    ax.tick_params(length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)


def task_overview(directory, summaries, blind, yields, methods, labels, cells):
    """The comparison of Table S6 with the scores behind every mean."""
    style.apply_style(7)
    classification = summaries["classification"].query("model == 'mlp'")
    barrier = summaries["barrier"]
    barrier = barrier[barrier.protocol.isin(
        ["reactant_direction_group_kfold", "cyclo_group_kfold", "gdb7_group_kfold"])]

    def units(frame, column):
        return [frame.loc[frame.method == m, column].to_numpy(float) for m in methods]

    def folds(task, metric):
        frame = cells[task]
        if "protocol" in frame and task != "feasibility":
            frame = frame[frame.protocol == "group_disjoint"]
        frame = frame.assign(unit=frame.split.str.replace(r"_seed\d+$", "", regex=True) if "split" in frame
                             else frame.seed)
        return units(frame.groupby(["method", "unit"], as_index=False)[metric].mean(), metric)

    panels = (
        ("Classification", "MCC, 14 benchmarks", units(classification, "mcc_mean")),
        ("Clustering", "AMI, 12 benchmarks", units(blind, "ami_mean")),
        ("Yield", "$R^2$, 5 panels", units(yields, "r2_mean")),
        ("Barriers", "$R^2$, 9 datasets", units(barrier, "r2_mean")),
        ("Feasibility", "AUROC, 5 seeds", folds("feasibility", "auroc")),
        ("Reagents", "Micro-F1, 5 folds", folds("reagent", "micro_f1")),
        ("Conditions", "Micro-F1, 5 folds", folds("condition", "micro_f1")),
    )
    width, height = 170, 83
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    for index, (title, axis_label, samples) in enumerate((*panels, ("Rank by task", "", None))):
        row, column = divmod(index, 4)
        ax = fig.add_axes([(27 + column * 36) / width, (49 - row * 40) / height, 32.5 / width, 28 / height])
        if samples is None:
            rank_map(ax, [p[2] for p in panels], methods)
        else:
            score_boxes(ax, samples, methods, labels, column == 0)
            ax.set_xlabel(axis_label, labelpad=2)
        ax.set_title(title, fontsize=7, pad=4)
        ax.annotate(chr(ord("a") + index), xy=(0, 1), xycoords="axes fraction", xytext=(-3, 4),
                    textcoords="offset points", weight="bold", fontsize=9, ha="right", va="bottom")
    save(fig, directory, "task_overview")


def yield_test_map(ax, protocols, methods):
    """Default minus each other fingerprint on every yield panel, marked by the Holm-corrected Conover test."""
    tests = pd.read_csv(Path(__file__).resolve().parents[2] / "data/method_comparison/yield_conover.csv")
    tests = tests[tests.synrfp == "synrfp_default"].set_index(["other", "dataset"])
    others = methods[2:]
    values = np.array([[100 * tests.loc[(m, d), "mean_diff"] for d in protocols] for m in others])
    significant = np.array([[tests.loc[(m, d), "p_holm"] < .05 for d in protocols] for m in others])
    # Light shades only, so that dark text stays legible; non-significant cells stay grey.
    shades = LinearSegmentedColormap.from_list("lead", [tint(style.PRIMARY, .90), tint(style.PRIMARY, .52)])
    ax.imshow(np.ma.masked_where(~significant, values), cmap=shades, vmin=0, vmax=20, aspect="auto")
    ax.set_facecolor("#f3f3f3")
    for (i, j), v in np.ndenumerate(values):
        mark = "*" if significant[i, j] else "ns"
        ax.text(j, i, f"{v:+.1f}\n{mark}".replace("-", "\u2212"), ha="center", va="center", fontsize=5.8,
                linespacing=1.05, color=style.TEXT if significant[i, j] else "#555555")
    ax.set_xticks(range(len(protocols)), list("abcde"))
    ax.set_yticks(range(len(others)), ["DRFP", "cRXNFP", "RDKit-d", "RDKit-s", "RXNFP-MLM"], fontsize=6)
    style.mono_ticks(ax, "y")
    for edge in np.arange(len(others) + 1) - .5:
        ax.axhline(edge, color="white", lw=1)
    for edge in np.arange(len(protocols) + 1) - .5:
        ax.axvline(edge, color="white", lw=1)
    ax.tick_params(length=0, pad=2)
    ax.set_xlabel("Panel", fontsize=6.5, labelpad=2)
    ax.set_title("Default lead (R\u00b2 \u00d7 100)", fontsize=7, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def regression(directory, yields, barrier, methods, labels, endpoints, yield_panels, yield_cells):
    style.apply_style(7)
    fig, axes = plt.subplots(2, 3, figsize=(176 / 25.4, 88 / 25.4))
    fig.subplots_adjust(left=.07, right=.995, bottom=.13, top=.92, wspace=.36, hspace=.62)
    short = ["Default", "Selected", "DRFP", "cRXNFP", "RDKit-d", "RDKit-s", "RXNFP"]
    pos = [0, 1, 2.9, 3.9, 4.9, 5.9, 6.9]
    protocols = {"BH random": "bh_random", "BH OOD": "bh_published_ood", "Suzuki": "suzuki_random",
                 "BH cluster OOD": "ncs_cluster_ood", "USPTO grouped": "uspto_patent_publication_duplicate_connected"}
    titles = ("Classic BH, random splits", "Classic BH, published holdouts", "Suzuki, random splits",
              "Expanded BH, cluster holdouts", "USPTO, grouped splits")
    six = [m for m in methods]
    for index, (ax, protocol, title) in enumerate(zip(axes.flat, protocols.values(), titles)):
        cells = yield_cells[yield_cells.protocol.eq(protocol)]
        samples = [cells.loc[cells.method.eq(m), "r2"].to_numpy() for m in six]
        style.violin_box(ax, pos, samples, [bar_color(m) for m in six])
        style.group_separators(ax, [1.95])
        ax.yaxis.grid(True, color="#e5e7eb", lw=.5); ax.set_axisbelow(True)
        ax.set_xticks(pos); ax.set_xticklabels(short, rotation=45, ha="right", rotation_mode="anchor", fontsize=6)
        style.mono_ticks(ax)
        ax.set_ylabel("Yield R\u00b2", fontsize=6.5)
        ax.set_xlim(-.7, 7.6)
        if protocol == "ncs_cluster_ood":
            ax.set_ylim(-.6, .65)
        ax.set_title(f"{title} (n = {len(samples[0])})", fontsize=7, pad=8)
        ax.spines[["top", "right"]].set_visible(False)
        style.letter_badge(ax, chr(ord("A") + index), x=-.2, y=1.12)
    yield_test_map(axes.flat[-1], tuple(protocols.values()), methods)
    style.letter_badge(axes.flat[-1], "F", x=-.2, y=1.12)
    save(fig, directory, "regression")


def auxiliary(directory, summaries, feasibility, methods, labels):
    style.apply_style(7)
    fig, axes = plt.subplots(1, 3, figsize=(176 / 25.4, 75 / 25.4))
    fig.subplots_adjust(left=.185, right=.985, bottom=.16, top=.89, wspace=.28)
    panels = ("feasibility", "reagent", "condition")
    for i, (ax, task) in enumerate(zip(axes, panels)):
        data = summaries[task].query("protocol != 'native'").set_index("method")
        metric = "auroc" if task == "feasibility" else "micro_f1"
        if task == "feasibility":
            data = pd.concat([data, pd.DataFrame([feasibility], index=["syncat"])], axis=0)
        for row, method in enumerate((*methods, "syncat")):
            if method not in data.index:
                continue
            mean, sd = data.loc[method, [f"{metric}_mean", f"{metric}_sd"]].astype(float)
            ax.plot([mean - sd, mean + sd], [row, row], color=bar_color(method), lw=1.3, zorder=3, solid_capstyle="butt")
            ax.plot([mean], [row], "o", color=bar_color(method), ms=5.5, mec="white", mew=.6, zorder=5)
        ax.set(yticks=range(8), yticklabels=[labels[m] if i == 0 else "" for m in (*methods, "syncat")],
               ylim=(7.6, -.6), xlabel="AUROC" if task == "feasibility" else "Micro-F1")
        if i == 0:
            for label in ax.get_yticklabels()[:len(methods)]:
                label.set_fontfamily("monospace")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        panel_heading(ax, chr(ord("a") + i), task.capitalize())
    pass


def make_figures(directory, summaries, blind, yields, feasibility, barrier,
                 wins, explained, extras, methods, labels, endpoints, yield_panels):
    construction_rows(directory, wins, explained, extras["context_score_changes"], extras, endpoints, yield_panels)
    construction_detail(directory, extras["context_score_changes"], endpoints, yield_panels)
    from factor_figure import figure as factor_figure  # two-panel version used in the SI
    factor_figure(directory / "factor_spread.pdf")
    task_overview(directory, summaries, blind, yields, methods, labels,
                  {t: extras[f"{t}_eval_cells"] for t in ("feasibility", "reagent", "condition")})
    regression(directory, yields, barrier, methods, labels, endpoints, yield_panels, extras["yield_cells"])
