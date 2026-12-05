"""SI S3 external test: D against D+U on eight further sources.

a, b  D+U minus D on each of the 25 outer scaffold folds, for regression (percent of the D RMSE) and
      classification (MCC in points). Where a source has a middle field, the placement of the primary
      analysis (reactant side) and the sensitivity placement (both sides) are shown side by side.

Reads data/external_sources/. Writes figures/si/external_sources.pdf, data/external_sources/table.tex and
data/external_sources/summary.csv, and checks the released policy cells against the fit cells.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
from style import schwaller_style as style  # noqa: E402

D = ROOT / "data/external_sources"
cells = {k: pd.read_csv(D / f"{k}_fit_cells.csv").query("repeat < 5") for k in ("primary", "sensitivity")}
policy = pd.read_csv(D / "primary_outer_policy_cells.csv")
SOURCES = (  # id, label, task, citation key
    ("chemlex_amide_conversion", "ChemLex\namide coupling", "regression", "zhong2025chemlex"),
    ("general_scope_aryl_yield", "Imidazole\narylation", "regression", "wang2024bandit"),
    ("hte_os_suzuki_lc_area", "HTE OS\nSuzuki", "regression", "tarricone2026surf"),
    ("mannich_enantiomeric_excess", "Mannich\nee", "regression", "mannich2026dataset"),
    ("slap_lcms_ratio", "SLAP\nLCMS ratio", "regression", "gotz2023slap"),
    ("marts_db_mechanism", "MARTS\nterpene steps", "classification", "engst2025marts"),
    ("metxbiodb_human_phase_ii", "MetXBioDB\nphase II", "classification", "djoumbou2026metxbiodb"),
    ("nicolit_mechanism", "NiCOlit\nmechanism", "classification", "schleinitz2022nicolit"),
)
TARGET = {"chemlex_amide_conversion": "conversion", "general_scope_aryl_yield": "yield",
          "hte_os_suzuki_lc_area": "product LC area", "mannich_enantiomeric_excess": "enantiomeric excess",
          "slap_lcms_ratio": "product ratio", "marts_db_mechanism": "reaction type",
          "metxbiodb_human_phase_ii": "reaction type", "nicolit_mechanism": "mechanism"}


def difference(kind, source, task):
    g = cells[kind][cells[kind].endpoint == source]
    if not len(g):
        return None
    w = g.pivot_table(index=["repeat", "fold"], columns="mode", values="mcc" if task == "classification" else "rmse")
    assert len(w) == 25
    if task == "classification":
        return 100 * (w.delta_union - w.delta).to_numpy()
    return (100 * (w.delta - w.delta_union) / w.delta).to_numpy()


rows, shortfall, table = [], [], []
for source, label, task, key in SOURCES:
    diff = difference("primary", source, task)
    p = policy[policy.source_id == source].sort_values(["repeat", "fold"])
    scale = 100 if task == "classification" else 1
    assert np.allclose(scale * p.du_minus_d, diff)
    share = p.share.iloc[0]
    means = {k: scale * p[k].mean() for k in ("always_d", "always_du", "threshold", "nested")}
    shortfall.append(means)
    g = cells["primary"][cells["primary"].endpoint == source]
    column, stat = ("mcc", "mean") if task == "classification" else ("r2", "median")
    score = g.groupby("mode")[column].agg(stat)
    n = int(g[g.repeat == 0].drop_duplicates("fold").n_test.sum())       # the five folds cover every row once
    metric = "MCC" if task == "classification" else r"\(R^2\)"
    fmt = lambda v: f"\\({v:.3f}\\)"
    count = f"{n:,}".replace(",", "{,}")
    table.append(f"{label.replace(chr(10), ' ')}~\\cite{{{key}}} & {TARGET[source]} & {count} & {100 * share:.1f} & "
                 f"{metric} & {fmt(score.delta)} & {fmt(score.delta_union)}" + r" \\")
    rows.append({"source": source, "task": task, "rows": n, "share_percent": 100 * share, "du_minus_d": diff.mean(),
                 "metric": column, "d_score": score.delta, "du_score": score.delta_union, **means})
summary = pd.DataFrame(rows)
summary.to_csv(D / "summary.csv", index=False)
head = [r"\begin{tabular}{@{}llrrlrr@{}}", r"\toprule",
        r"Source & Target & Reactions & Share (\%) & Score & \(D\) & \(D+U\) \\", r"\midrule"]
(D / "table.tex").write_text("\n".join([*head, *table,
                                        r"\bottomrule", r"\end{tabular}"]) + "\n")

s = pd.DataFrame(shortfall)
rng = np.random.default_rng(0)
gain = (s.always_du - s.always_d).to_numpy()
interval = np.percentile(gain[rng.integers(0, 8, (100000, 8))].mean(1), [2.5, 97.5])
for task in ("classification", "regression"):
    print(task, s[(summary.task == task).to_numpy()].mean().round(2).to_dict())
    print(task, "without HTE OS", s[((summary.task == task) & (summary.source != "hte_os_suzuki_lc_area")).to_numpy()].mean().round(2).to_dict())
print(s.mean().round(2).to_dict())
print("without HTE OS", s[summary.source != "hte_os_suzuki_lc_area"].mean().round(2).to_dict())
print("always D+U minus always D", gain.mean().round(2), interval.round(2))

style.apply_style(7)
PRIMARY, OTHER = style.DARK_BLUE, style.LIGHT_BLUE      # reagent placement, not a channel
fig = plt.figure(figsize=(6.9, 1.78))
grid = fig.add_gridspec(1, 2, width_ratios=[5, 3.2], wspace=.28)
for ax, task, ylabel, title, letter in (
        (fig.add_subplot(grid[0, 0]), "regression", "RMSE reduction with D+U (%)", "Regression sources", "a"),
        (fig.add_subplot(grid[0, 1]), "classification", "MCC gain with D+U (points)", "Classification sources", "b")):
    chosen = [x for x in SOURCES if x[2] == task]
    for k, (source, label, _, _) in enumerate(chosen):
        first, second = difference("primary", source, task), difference("sensitivity", source, task)
        if second is None:
            style.violin_box(ax, [k], [first], [PRIMARY], width=.38, box_width=.13, dot_size=5)
        else:
            style.violin_box(ax, [k - .21, k + .21], [first, second], [PRIMARY, OTHER], width=.38, box_width=.13,
                             dot_size=5)
    ax.axhline(0, color=style.TEXT, lw=.6, ls=(0, (3, 3)), zorder=0)
    ax.set_xticks(range(len(chosen)))
    ax.set_xticklabels([x[1] for x in chosen], fontsize=5.8)
    ax.set_xlim(-.6, len(chosen) - .4)
    ax.set_ylabel(ylabel, fontsize=6.5)
    ax.set_title(title, fontsize=7.5, pad=5)
    style.letter_badge(ax, letter, x=-.1 if letter == "a" else -.14, y=1.07)
    if letter == "a":
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (PRIMARY, OTHER)]
        ax.legend(handles, ["reagents with reactants", "reagents on both sides"], fontsize=5.8, frameon=False,
                  loc="upper right")
fig.savefig(ROOT / "figures/si/external_sources.pdf", bbox_inches="tight")
