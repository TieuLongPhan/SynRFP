"""SI S5 figures on substrate context in the combinatorial yield screens.

figures/si/yield_context_splits.pdf (S5.2)
  a,b  Change in R2 from pooled context against two delta sketches on every split of the first analysis,
       grouped precursor holdouts against random splits, for each recipe placement with and without
       condition indicators (data/context_attribution/source_data/paired.csv).
figures/si/yield_context_panels.pdf (S5.1)
  a    R2 of D+U minus R2 of D under the MLP at the default design (data/default_context/yield_cells.csv).
  b    Change in R2 over the delta when half its bits go to U or S, yield configuration, random forest
       (data/yield_learner/cells.csv).
  c    D+U minus D+S on the same splits. Marks of b and c come from code/analysis/context_significance.py.
  d    AUROC of success classifiers on substrate pairs absent from training and on all test reactions,
       iteration means (data/unseen_substrate).
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
from style import schwaller_style as style  # noqa: E402

ROOT = HERE.parents[1]
FIG = ROOT / "figures/si"
SCREENS = (("bh", "Buchwald–Hartwig"), ("suzuki", "Suzuki–Miyaura"))
SPLIT_COLORS = {"random": style.LIGHT_BLUE, "grouped": style.DARK_BLUE}
META = {"CreationDate": None, "ModDate": None}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e5e7eb", lw=.5)
    ax.set_axisbelow(True)


def splits_figure():
    paired = pd.read_csv(ROOT / "data/context_attribution/source_data/paired.csv")
    paired = paired[(paired.left == "d_pooled") & (paired.right == "d_rehash")]

    style.apply_style(7)
    fig = plt.figure(figsize=(180 / 25.4, 56 / 25.4))
    gs = fig.add_gridspec(1, 2, left=.07, right=.99, top=.82, bottom=.15, wspace=.1)
    conditions = [(p, c) for p in "SRA" for c in (True, False)]
    PLACE = {"S": "Outside", "R": "Reactants", "A": "Both sides"}
    labels = [f"{PLACE[p]}\n{'with' if c else 'without'}" for p, c in conditions]
    axes = []
    for k, (dataset, title) in enumerate(SCREENS):
        ax = fig.add_subplot(gs[k], sharey=axes[0] if axes else None)
        axes.append(ax)
        xs, samples, colors = [], [], []
        for x, (place, cond) in enumerate(conditions):
            for dx, split in ((-.2, "random"), (.2, "grouped")):
                v = paired[(paired.dataset == dataset) & (paired.placement == place) & (paired.conditions == cond)
                           & (paired.split_type == split)].delta_r2.to_numpy()
                xs.append(x + dx); samples.append(v); colors.append(SPLIT_COLORS[split])
        style.violin_box(ax, xs, samples, colors, width=.38, box_width=.13, dot_size=5)
        ax.axhline(0, color=style.TEXT, lw=.6, ls=(0, (3, 3)), zorder=0)
        style.group_separators(ax, [1.5, 3.5])
        ax.set_xticks(range(6)); ax.set_xticklabels(labels, fontsize=5.8)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-.6, 5.6); ax.set_ylim(-.3, .7)
        ax.set_ylabel("Change in R² with pooled context" if k == 0 else "", fontsize=6.5)
        if k:
            ax.tick_params(labelleft=False)
        ax.set_title(title, fontsize=7, pad=4)
        tidy(ax)
        style.letter_badge(ax, "ab"[k], x=-.1 if k == 0 else -.02, y=1.08)
    fig.legend(handles=[Patch(facecolor=SPLIT_COLORS["random"], alpha=.6, label="random splits"),
                        Patch(facecolor=SPLIT_COLORS["grouped"], alpha=.6, label="grouped folds")],
               loc="upper center", bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False, fontsize=6.2)
    fig.savefig(FIG / "yield_context_splits.pdf", metadata=META)
    plt.close(fig)


PANELS = [("bh_random", "BH\nrandom"), ("suzuki_random", "SM\nrandom"), ("bh_published_ood", "BH\npublished"),
          ("ncs_cluster_ood", "BH\ncluster"), ("uspto_grouped", "USPTO\ngrouped")]
POOLED, SHARED, PLAIN = style.PRIMARY, "#f59e0b", "#9ca3af"


def panels_figure():
    cells = pd.read_csv(ROOT / "data/yield_learner/cells.csv")
    piv = cells.pivot_table(index=["panel", "split"], columns="representation", values="r2")
    mlp = pd.read_csv(ROOT / "data/default_context/yield_cells.csv").pivot_table(
        index=["panel", "split"], columns="arm", values="r2")
    mlp_p = pd.read_csv(ROOT / "data/default_context/yield_tests.csv").set_index("panel").p_value_holm
    versus = pd.read_csv(ROOT / "data/yield_learner/context_tests.csv").set_index(["panel", "channel"]).p_holm
    pair = pd.read_csv(ROOT / "data/yield_learner/context_pair_tests.csv").set_index("panel").p_holm
    unseen = pd.read_csv(ROOT / "data/unseen_substrate/cells.csv")
    unseen = unseen.groupby(["scope", "iteration", "design"]).roc_auc.mean()
    unseen_p = pd.read_csv(ROOT / "data/unseen_substrate/tests.csv").set_index(["scope", "metric"]).p_value
    style.apply_style(7)
    fig, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 108 / 25.4))
    fig.subplots_adjust(left=.075, right=.99, top=.87, bottom=.075, wspace=.26, hspace=.52)

    def mark(ax, x, p):
        ax.text(x, .95, "*" if p < .05 else "ns", transform=ax.get_xaxis_transform(), ha="center", va="center",
                fontsize=9 if p < .05 else 5.8, color=style.TEXT if p < .05 else style.MUTED)

    def panel_axis(ax):
        style.group_separators(ax, [1.5])
        ax.set_xticks(range(len(PANELS))); ax.set_xticklabels([p[1] for p in PANELS], fontsize=6)
        ax.set_xlim(-.6, 4.6)

    ax = axes[0, 0]
    samples = [(mlp.loc[p]["DU"] - mlp.loc[p]["D"]).dropna().to_numpy() for p, _ in PANELS]
    style.violin_box(ax, list(range(len(PANELS))), samples, [POOLED] * len(PANELS), width=.6, box_width=.2,
                     dot_size=5)
    for x, (panel, _) in enumerate(PANELS):
        mark(ax, x, mlp_p[panel])
    ax.set_ylim(-.09, .36)
    ax.set_ylabel("R² of D+U − R² of D", fontsize=6.5)
    ax.set_title("Does context help? MLP", fontsize=7.5, pad=5)
    panel_axis(ax)

    ax = axes[0, 1]
    xs, samples, colors = [], [], []
    for x, (panel, _) in enumerate(PANELS):
        for rep, channel, color, dx in (("wl_r3_delta_union", "U", POOLED, -.2), ("synrfp_optimal", "S", SHARED, .2)):
            xs.append(x + dx); colors.append(color)
            samples.append((piv.loc[panel][rep] - piv.loc[panel]["wl_r3_delta"]).dropna().to_numpy())
            mark(ax, x + dx, versus[(panel, channel)])
    style.violin_box(ax, xs, samples, colors, width=.38, box_width=.13, dot_size=5)
    ax.set_ylim(-.075, .13)
    ax.set_ylabel("R² with context − R² of D", fontsize=6.5)
    ax.set_title("Does context help? Random forest", fontsize=7.5, pad=5)
    panel_axis(ax)

    ax = axes[1, 0]
    samples = [(piv.loc[p]["wl_r3_delta_union"] - piv.loc[p]["synrfp_optimal"]).dropna().to_numpy() for p, _ in PANELS]
    style.violin_box(ax, list(range(len(PANELS))), samples, [POOLED if v.mean() > 0 else SHARED for v in samples],
                     width=.6, box_width=.2, dot_size=5)
    for x, (panel, _) in enumerate(PANELS):
        mark(ax, x, pair[panel])
    ax.set_ylim(-.105, .06)
    ax.set_ylabel("R² of D+U − R² of D+S", fontsize=6.5)
    ax.set_title("Which context is better? Random forest", fontsize=7.5, pad=5)
    for y, name, color in ((.036, "D+U higher", POOLED), (-.095, "D+S higher", SHARED)):
        ax.text(-.5, y, name, fontsize=6, color=color, ha="left", va="center", fontweight="bold")
    panel_axis(ax)

    ax = axes[1, 1]
    xs, samples, colors = [], [], []
    for x, scope in enumerate(("unseen", "all_test")):
        for design, color, dx in (("D", PLAIN, -.2), ("D+U", POOLED, .2)):
            xs.append(x + dx); colors.append(color)
            samples.append(unseen.loc[scope].loc[:, design].to_numpy())
        mark(ax, x, unseen_p[(scope, "roc_auc")])
    style.violin_box(ax, xs, samples, colors, width=.38, box_width=.13, dot_size=5)
    ax.axhline(.5, color=style.TEXT, lw=.6, ls=(0, (3, 3)), zorder=0)
    ax.text(1.52, .505, "chance", fontsize=5.8, color=style.MUTED, ha="right", va="bottom")
    style.group_separators(ax, [.5])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["substrates absent\nfrom training", "all test\nreactions"], fontsize=6)
    ax.set_xlim(-.6, 1.6); ax.set_ylim(.3, .95)
    ax.set_ylabel("AUROC of success prediction", fontsize=6.5)
    ax.set_title("New substrate pairs? Random forest", fontsize=7.5, pad=5)

    for k, ax in enumerate(axes.flat):
        if k < 3:
            ax.axhline(0, color=style.TEXT, lw=.6, ls=(0, (3, 3)), zorder=0)
        ax.tick_params(axis="x", length=0)
        tidy(ax)
        style.letter_badge(ax, "abcd"[k], x=-.13, y=1.08)
    fig.legend(handles=[Patch(facecolor=PLAIN, alpha=.6, label="D, signed delta alone"),
                        Patch(facecolor=POOLED, alpha=.6, label="D+U, delta with pooled context (default)"),
                        Patch(facecolor=SHARED, alpha=.6, label="D+S, delta with shared context")],
               loc="upper center", bbox_to_anchor=(.53, 1.0), ncol=3, frameon=False, fontsize=6.4)
    fig.savefig(FIG / "yield_context_panels.pdf", metadata=META)
    plt.close(fig)


if __name__ == "__main__":
    splits_figure()
    panels_figure()
