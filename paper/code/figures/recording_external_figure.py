"""Main figure: how the way a reaction is written changes what subtraction keeps.

a     One real Schneider pair whose signed counts differ or agree with where the acid is written.
b     Schneider MCC of D and D+U with the recorded reagents among the reactants only, on both sides or deleted,
      for the MLP and 5-nearest neighbors.
c, d  Recall with D of the classes that lose most with the MLP, for the MLP and for 5-nearest neighbors.
e     Share of reactions whose signed counts also occur under another class, for the three recordings.
f     Class pairs that share signed counts with the reagents on both sides.
All values come from data/balance_effect. Writes figures/main/recording_external.pdf.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import schwaller_style as style  # noqa: E402
from common import MMAxes, draw_mol, mix  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BAL = ROOT / "data/balance_effect"
style.apply_style(7)
D_C, DU_C = "#9ca3af", style.PRIMARY      # grey for D, purple for D+U
H = 207.0
UP = 39.0                                 # room below panels a to f for the imidazole screen
fig = plt.figure(figsize=(176 / 25.4, H / 25.4))
place = lambda x, y, w, h: fig.add_axes([x / 176, (y + UP) / H, w / 176, h / H])


def title(x, y, letter, text):
    fig.text(x / 176, (y + UP) / H, letter, fontsize=8, weight="bold", va="center")
    fig.text((x + 4.5) / 176, (y + UP) / H, text, fontsize=6.8, weight="bold", va="center", color=style.TEXT)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6)


# a: atoms whose environments survive subtraction, from code/analysis/recording_highlights.py
marks = json.loads((BAL / "highlight_atoms.json").read_text())["cases"]
LOST, KEPT_GAIN, GONE = "#D1332E", "#009E73", "#9aa3ad"   # lost and gained as in the SI schematics
cv = MMAxes(place(0, 104, 112, 59))
kw = dict(bond=5.6, lw=.85, fontsize=6.8, label_scale=.48, thesis_colors=True)
ACID = "H$_2$SO$_4$"
box = lambda color: dict(boxstyle="round,pad=.25", fc=mix(color, .72), ec="none")


def molecule(entry, center, color):
    """Draw one molecule with its surviving atoms haloed and the rest in grey."""
    count = len(entry["elements"])
    kept = {node - 1 for node in entry["marked"]}
    draw_mol(cv, entry["smiles"], center, halo={i: color for i in kept}, halo_r=2.3,
             fade=set(range(count)) - kept, **kw)


def acid(x, y, entry, color):
    if entry["marked"]:
        cv.ax.text(x, y, ACID, ha="center", va="center", fontsize=7.0, color=style.TEXT, bbox=box(color), zorder=3)
    else:
        cv.text(x, y, ACID, size=7.0, color=GONE)
        cv.ax.plot([x - 5.2, x + 5.2], [y - 2.0, y + 2.0], color=style.TEXT, lw=.9, zorder=6)


cases = (("Methyl esterification", "methyl"), ("Fischer–Speier, acid on reactant side: D differs", "reactant_side"),
         ("Fischer–Speier, acid on both sides: same D as methyl", "both_sides"))
for k, (head, key) in enumerate(cases):
    yy = cv.h - 11.0 - k * 18.2
    left, right = marks[key]
    cv.text(3, yy + 8.0, head, size=6.8, color=style.TEXT, ha="left", weight="bold")
    molecule(left[0], (19, yy), LOST)
    cv.arrow((50, yy), (61, yy), color=style.TEXT, lw=.7, ms=5)
    cv.ax.text(55.5, yy + 3.0, "MeOH", ha="center", va="center", fontsize=6.2, color=style.TEXT, bbox=box(LOST))
    molecule(right[0], (77, yy), KEPT_GAIN)
    if len(left) == 3:
        cv.text(35.5, yy, "+", size=8, color=style.MUTED)
        acid(43.0, yy, left[2], LOST)
    if len(right) == 2:
        cv.text(93.5, yy, "+", size=8, color=style.MUTED)
        acid(102.0, yy, right[1], KEPT_GAIN)
for x, color, label in ((5, LOST, "lost, in D"), (35, KEPT_GAIN, "gained, in D"), (68, GONE, "subtracted (grey)")):
    cv.ax.plot([x], [2.0], "o", ms=5.5, color=mix(color, .5), mew=0)
    cv.text(x + 2.6, 2.0, label, size=6.2, color=style.TEXT, ha="left")

# b
ARMS = (("ub", "reactant side"), ("ub_copy", "both sides"), ("ub_removed", "deleted"))
s = pd.read_csv(BAL / "summary.csv")
s = s[s.row_type.eq("score") & s.scope.eq("full") & s.dataset.eq("schneider")].set_index(["learner", "arm", "mode"])
for j, (learner, name) in enumerate((("mlp", "MLP"), ("knn", "5-nearest neighbors"))):
    ax = place(135, 137 - 29 * j, 38, 20)
    for mode, label, color, off in (("delta", "D", D_C, -.2), ("delta_union", "D+U", DU_C, .2)):
        values = [s.loc[(learner, arm, mode)].mcc_mean for arm, _ in ARMS]
        ax.barh(np.arange(3) + off, values, height=.38, color=color, label=label)
        for k, v in enumerate(values):
            ax.text(v + .02, k + off, f"{v:.3f}", va="center", fontsize=5.6, color=style.TEXT)
    ax.set_yticks(range(3), [label for _, label in ARMS], fontsize=6.2)
    ax.set(ylim=(2.55, -.55), xlim=(0, 1.2), xticks=(0, .5, 1.0))
    ax.set_xlabel(f"MCC, {name}", fontsize=6.4, labelpad=1)
    ax.tick_params(axis="y", length=0)
    clean(ax)
    if j == 0:
        ax.legend(loc="lower center", bbox_to_anchor=(.5, .98), ncol=2, fontsize=6.4, frameon=False,
                  handlelength=1)

# c, d
CLASSES = ["Fischer-Speier esterification", "Methyl esterification", "Bromo Suzuki coupling", "Methylation",
           "Bromo Suzuki-type coupling", "Iodo N-alkylation"]
recall_all = pd.read_csv(BAL / "class_recall.csv")
y = np.arange(len(CLASSES))
for j, (learner, name) in enumerate((("mlp", "MLP"), ("knn", "5-nearest neighbors"))):
    recall = recall_all[recall_all.learner.eq(learner)].set_index(["arm", "mode", "class_name"]).recall
    ax = place(29 + 77 * j, 55, 56 if j == 0 else 62, 31)
    before = np.array([recall["ub", "delta", c] for c in CLASSES])
    after = np.array([recall["ub_copy", "delta", c] for c in CLASSES])
    print(learner, np.round(after - before, 3))
    ax.barh(y - .2, before, height=.36, color="white", edgecolor=D_C, linewidth=.8, label="reagents on reactant side")
    ax.barh(y + .2, after, height=.4, color=D_C, label="on both sides")
    for k in range(len(CLASSES)):
        ax.text(1.03, k, f"{after[k] - before[k]:+.2f}", va="center", fontsize=5.8, color=style.TEXT)
    ax.set(xlim=(0, 1.15), ylim=(len(CLASSES) - .45, -.55), xticks=(0, .5, 1.0))
    ax.set_yticks(y, [c.replace("-Speier", "–Speier").replace(" esterification", "\nesterification")
                      .replace(" coupling", "\ncoupling") for c in CLASSES] if j == 0 else [""] * len(CLASSES),
                  fontsize=5.8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"Recall with D, {name}", fontsize=6.4, labelpad=1)
    if j == 0:
        ax.legend(loc="lower center", bbox_to_anchor=(1.1, .99), ncol=2, fontsize=6, frameon=False, handlelength=1,
                  columnspacing=1)
    clean(ax)

# e
counts = pd.read_csv(BAL / "counts.csv").set_index(["dataset", "arm"])
ax = place(23, 8, 52, 29)
values = [100 * counts.loc[("schneider", arm)].mixed_delta_share for arm, _ in ARMS]
ax.bar(range(3), values, width=.62, color=D_C)
for k, v in enumerate(values):
    ax.text(k, v + .03, f"{v:.2f}", ha="center", va="bottom", fontsize=6, color=style.TEXT)
ax.set(xlim=(-.55, 2.55), ylim=(0, 1.7))
ax.set_xticks(range(3), [label.replace(" side", "\nside").replace("both\nsides", "both\nsides") for _, label in ARMS],
              fontsize=6)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Reactions sharing D with\nanother class (%)", fontsize=6.4)
clean(ax)

# f
groups = pd.read_csv(BAL / "mixed_class_groups.csv")
if int(groups.rows.sum()) != int(round(counts.loc[("schneider", "ub_copy")].mixed_delta_share * 50000)):
    raise ValueError("Class pairs do not add up to the mixed rows")
top, rest = groups.iloc[:4], int(groups.iloc[4:].rows.sum())
names = [c.replace("-Speier", "–Speier").replace(" / ", " /\n") for c in top.classes] + ["Four other pairs"]
rows = [*top.rows, rest]
ax = place(122, 8, 45, 29)
ax.barh(range(5), rows, height=.62, color=D_C)
for k, v in enumerate(rows):
    ax.text(v + 8, k, f"{v}", va="center", fontsize=6, color=style.TEXT)
ax.set(ylim=(4.5, -.55), xlim=(0, 660))
ax.set_yticks(range(5), names, fontsize=5.6)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Reactions, reagents on both sides", fontsize=6.4, labelpad=1)
clean(ax)

for x, y_, letter, text in ((.9, 164, "a", "Where the acid is written"), (115, 164, "b", "Score by reagent placement"),
                            (.9, 93, "c", "Classes with the neural network"), (101, 93, "d", "Same classes with neighbors"),
                            (.9, 43, "e", "Classes that D can no longer separate"), (89, 43, "f", "Which classes merge")):
    title(x, y_, letter, text)
# g, h: an independent imidazole arylation screen with the ligand recorded in two places, same 25 outer folds
EXT = ROOT / "data/external_sources"
rmse = {}
for place_key, stem in (("reactant", "primary"), ("both", "sensitivity")):
    cells = pd.read_csv(EXT / f"{stem}_fit_cells.csv").query("repeat < 5 and endpoint == 'general_scope_aryl_yield'")
    rmse[place_key] = cells.pivot(index=["repeat", "fold"], columns="mode", values="rmse").sort_index()
    if len(rmse[place_key]) != 25:
        raise ValueError("Expected 25 outer folds")
if not rmse["reactant"].index.equals(rmse["both"].index):
    raise ValueError("The two placements do not share folds")
rng = np.random.default_rng(0)


def violins(ax, positions, samples, colors, width):
    for x, values, color in zip(positions, samples, colors):
        body = ax.violinplot([values], positions=[x], widths=width, showextrema=False)["bodies"][0]
        body.set_facecolor(color); body.set_edgecolor(color); body.set_alpha(.3)
        q1, q3 = np.percentile(values, [25, 75])
        ax.boxplot(values, positions=[x], widths=width * .32, whis=(0, 100), patch_artist=True, manage_ticks=False,
                   boxprops=dict(facecolor="white", edgecolor=color, lw=.9), medianprops=dict(color=color, lw=1.5),
                   whiskerprops=dict(color=color, lw=.8), capprops=dict(color=color, lw=.8))
        ax.scatter(x + rng.uniform(-.1, .1, len(values)), values, s=4, color=style.TEXT, alpha=.55, linewidths=0,
                   zorder=4)
        ax.scatter([x], [values.mean()], marker="D", s=18, color="white", edgecolors=style.TEXT, linewidths=.8, zorder=5)


ax = fig.add_axes([23 / 176, 8.5 / H, 88 / 176, 22 / H])
samples = [rmse[p][m].to_numpy() for p in ("reactant", "both") for m in ("delta", "delta_union")]
positions = [0, .8, 2.1, 2.9]
violins(ax, positions, samples, [D_C, DU_C, D_C, DU_C], .72)
for x, values in zip(positions, samples):
    ax.text(x, 1.01, f"{values.mean():.1f}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=6, color=style.TEXT)
ax.set_xticks(positions, ["D", "D+U", "D", "D+U"], fontsize=6.2)
for x, label in ((.4, "ligand on reactant side"), (2.5, "ligand on both sides")):
    ax.text(x, -.27, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.4)
ax.set_xlim(-.55, 3.45)
ax.set_ylabel("RMSE (yield points)", fontsize=6.4)
ax.tick_params(axis="x", length=0)
clean(ax)

ax = fig.add_axes([132 / 176, 8.5 / H, 41 / 176, 22 / H])
change = [(rmse["both"][m] - rmse["reactant"][m]).to_numpy() for m in ("delta", "delta_union")]
violins(ax, [0, 1], change, [D_C, DU_C], .72)
ax.axhline(0, color=style.TEXT, lw=.6, ls=(0, (3, 3)), zorder=0)
ax.set_xticks([0, 1], ["D", "D+U"], fontsize=6.2)
ax.set_xlim(-.6, 1.6)
ax.set_ylabel("RMSE change, both\nsides minus reactant", fontsize=6.4)
ax.tick_params(axis="x", length=0)
clean(ax)
for x, letter, text in ((.9, "g", "Imidazole arylation: where the ligand is written"), (115, "h", "Change on each fold")):
    fig.text(x / 176, 36.5 / H, letter, fontsize=8, weight="bold", va="center")
    fig.text((x + 4.5) / 176, 36.5 / H, text, fontsize=6.8, weight="bold", va="center", color=style.TEXT)
fig.savefig(ROOT / "figures/main/recording_external.pdf", metadata={"CreationDate": None, "ModDate": None})
print("wrote figures/main/recording_external.pdf")
