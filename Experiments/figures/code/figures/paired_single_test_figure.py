"""SI S4.5 figure: SynRFP and the other fingerprints on feasibility, reagent and condition prediction.

a, expert feasibility MCC over five training seeds. b,c, reagent and condition micro-F1 on the five
reactant-grouped folds. d,e, the same on the native test sets over five training seeds. Above each other
fingerprint, one line per SynRFP configuration gives the test outcome. On the single test sets (a,d,e)
these are the numbers of seeds on which that configuration was significantly better and worse in the
paired tests (paired bootstrap of MCC from request 107 for feasibility, paired bootstrap of micro-F1 from
request 93 part D otherwise). On grouped folds (b,c) it is the Conover test after Friedman
(code/analysis/grouped_fold_tests.py). Writes figures/si/benchmark/paired_single_test.pdf.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from style import schwaller_style as style  # noqa: E402
from refresh_figures import SELECTED_BLUE, bar_color, panel_heading  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/benchmark_refresh/source_data"
paired = pd.read_csv(ROOT / "data/paired_single_test/paired_tests_single_test.csv")
paired = paired[paired.scope == "seed"].copy()
mcc = pd.read_csv(ROOT / "data/feasibility_mcc/paired_mcc_tests.csv")
paired = pd.concat([paired, mcc.assign(scope="seed")], ignore_index=True)
grouped = pd.read_csv(ROOT / "data/method_comparison/grouped_folds_conover.csv")

CONFIGS = ("synrfp_default", "synrfp_optimal")
OTHERS = ("drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm")
METHODS = CONFIGS + OTHERS
SHORT = ["Default", "Selected", "DRFP", "cRXNFP", "RDKit-d", "RDKit-s", "RXNFP"]
POS = [0, 1, 2.5, 3.5, 4.5, 5.5, 6.5]


def seed_samples(task, test):
    """Per-seed micro-F1 on a native test set, as scored in the paired tests."""
    sub = paired[(paired.task == task) & (paired.test == test)]
    out = [sub[(sub.fingerprint == m) & (sub.baseline == OTHERS[0])].sort_values("seed").score_fingerprint for m in CONFIGS]
    out += [sub[(sub.fingerprint == CONFIGS[0]) & (sub.baseline == m)].sort_values("seed").score_baseline for m in OTHERS]
    return [v.to_numpy() for v in out]


def mcc_samples():
    t = pd.read_csv(SRC / "feasibility_eval_cells.csv")
    return [t[t.method == m].sort_values("seed").mcc.to_numpy() for m in METHODS]


def fold_samples(task):
    t = pd.read_csv(SRC / f"{task}_eval_cells.csv")
    t = t[t.protocol == "group_disjoint"].copy()
    t["fold"] = t.split.str.extract(r"(group_fold\d)", expand=False)
    wide = t.groupby(["fold", "method"]).micro_f1.mean().unstack()
    return [wide[m].to_numpy() for m in METHODS]


def seed_marks(task, test):
    sub = paired[(paired.task == task) & (paired.test == test)]

    def mark(conf, other):
        g = sub[(sub.fingerprint == conf) & (sub.baseline == other)]
        assert len(g) == 5
        sig = g.p_holm < .05
        better, worse = int((sig & (g.observed_delta > 0)).sum()), int((sig & (g.observed_delta < 0)).sum())
        return f"{better}/{worse}", better == 5

    return mark


def fold_marks(task):
    def mark(conf, other):
        r = grouped[(grouped.task == task) & (grouped.synrfp == conf) & (grouped.other == other)].iloc[0]
        sig = r.p_holm < .05
        assert not sig or r.mean_diff > 0
        return ("*" if sig else "ns"), sig

    return mark


PANELS = {
    "a": (0, 0, "Feasibility, expert test", "MCC", mcc_samples(), seed_marks("feasibility", "bootstrap_mcc")),
    "b": (0, 1, "Reagents, grouped folds", "Micro-F1", fold_samples("reagent"), fold_marks("reagent")),
    "c": (0, 2, "Conditions, grouped folds", "Micro-F1", fold_samples("condition"), fold_marks("condition")),
    "d": (1, 1, "Reagents, native test", "Micro-F1", seed_samples("reagent", "bootstrap_micro_f1"),
          seed_marks("reagent", "bootstrap_micro_f1")),
    "e": (1, 2, "Conditions, native test", "Micro-F1", seed_samples("condition", "bootstrap_micro_f1"),
          seed_marks("condition", "bootstrap_micro_f1")),
}

style.apply_style(7)
H = 87
fig, axes = plt.subplots(2, 3, figsize=(176 / 25.4, H / 25.4))
fig.subplots_adjust(left=.065, right=.998, bottom=10 / H, top=1 - 8.8 / H, wspace=.3, hspace=.46)
colors = [bar_color(m) for m in METHODS]
bottom, top = axes[1, 0].get_position(), axes[0, 0].get_position()      # a takes both rows of the first column
axes[1, 0].remove()
axes[0, 0].set_position([top.x0, bottom.y0, top.width, top.y1 - bottom.y0])
for letter, (row, col, title, ylabel, samples, mark) in PANELS.items():
    ax = axes[row, col]
    assert all(len(v) == 5 for v in samples), letter
    style.violin_box(ax, POS, samples, colors, dot_size=7)
    style.group_separators(ax, [1.75])
    low, high = min(v.min() for v in samples), max(v.max() for v in samples)
    span = high - low
    stretch = ax.get_position().height / axes[0, 1].get_position().height   # keeps the marks equally spaced
    ax.set_ylim(low - .06 * span, high + .36 * span / stretch)
    for x, other in zip(POS[2:], OTHERS):
        for line, (conf, color) in enumerate(zip(CONFIGS, (bar_color(CONFIGS[0]), SELECTED_BLUE))):
            text, strong = mark(conf, other)
            ax.text(x, high + (.28 - .14 * line) * span / stretch, text, ha="center", va="center",
                    fontsize=8 if text == "*" else 6, color=color, fontweight="bold" if strong else "normal")
            print(letter, conf, other, text)
    ax.yaxis.grid(True, color="#e5e7eb", lw=.5); ax.set_axisbelow(True)
    ax.set_xticks(POS, SHORT, fontsize=6, rotation=40, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", pad=0)
    style.mono_ticks(ax)
    ax.set_xlim(-.7, 7.1)
    ax.yaxis.set_major_locator(plt.MaxNLocator(5 if stretch < 1.5 else 9))
    ax.set_ylabel(ylabel, fontsize=6.5, labelpad=2)
    panel_heading(ax, letter, title)

out = ROOT / "figures/si/benchmark/paired_single_test.pdf"
fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
print("wrote", out)
