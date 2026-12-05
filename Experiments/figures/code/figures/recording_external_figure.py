"""Main figure: how the way a reaction is written changes what subtraction keeps.

a     One real Schneider pair whose signed counts differ or agree with where the acid is written.
b     Schneider MCC of D and D+U with the recorded reagents among the reactants only, on both sides or deleted,
      for the MLP and 5-nearest neighbors.
c     Recall with D of all 50 classes for both placements.
d     Class pairs that share signed counts with the reagents on both sides, which also keys c.
e, f  An imidazole arylation screen with the ligand written in two places.
Reads the paper data and the pinned recording-study fold scores. Writes figures/main/recording_external.pdf.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import subprocess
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
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--synrfp", type=Path)
args = parser.parse_args()


def recording_fold_scores():
    if args.synrfp is None:
        return pd.read_csv(BAL / "cells.csv")
    revision = json.loads((BAL / "metadata.json").read_text())["synrfp_result_commit"]
    prefix = f"{revision}:Experiments/96_balance_effect"
    command = ["git", "-C", str(args.synrfp), "show"]
    receipt = json.loads(subprocess.check_output([*command, f"{prefix}/COMPLETE.json"]))
    data = subprocess.check_output([*command, f"{prefix}/cells.csv"])
    if sha256(data).hexdigest() != receipt["outputs_sha256"]["cells.csv"]:
        raise ValueError("Recording-study fold scores failed checksum verification")
    return pd.read_csv(BytesIO(data))


style.apply_style(7)
D_C, DU_C = "#9ca3af", style.PRIMARY      # grey for D, purple for D+U
H = 180.0
# One grid for all panels: letters at LETTER_L or LETTER_R, left-column axes from L0 to L1 and
# right-column axes ending at R1. Panels with long row labels (b, f) share the left edge RL.
LETTER_L, LETTER_R, L0, L1, RL, R1 = .9, 115.0, 29.0, 103.0, 143.0, 173.0
UP = 12.0                                 # offset of panels a to d above the imidazole screen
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

# b: the 25 test folds behind each score (five repeats of five scaffold-grouped folds)
ARMS = (("ub", "reactant side"), ("ub_copy", "both sides"), ("ub_removed", "deleted"))
s = pd.read_csv(BAL / "summary.csv")
s = s[s.row_type.eq("score") & s.scope.eq("full") & s.dataset.eq("schneider")].set_index(["learner", "arm", "mode"])
cells = recording_fold_scores()
cells = cells[cells.scope.eq("full") & cells.dataset.eq("schneider")]
jit = np.random.default_rng(1)
for j, (learner, name) in enumerate((("mlp", "MLP"), ("knn", "5-nearest neighbors"))):
    ax = place(LETTER_R + 14.5, 137 - 29 * j, 27.5, 20)
    for mode, label, color, off in (("delta", "D", D_C, -.2), ("delta_union", "D+U", DU_C, .2)):
        for k, (arm, _) in enumerate(ARMS):
            v = cells[cells.learner.eq(learner) & cells.arm.eq(arm) & cells["mode"].eq(mode)].mcc.to_numpy()
            assert len(v) == 25 and abs(v.mean() - s.loc[(learner, arm, mode)].mcc_mean) < 1e-9
            ax.boxplot(v, positions=[k + off], vert=False, widths=.34, whis=(0, 100), patch_artist=True,
                       manage_ticks=False, boxprops=dict(facecolor=mix(color, .62), edgecolor=color, lw=.8),
                       medianprops=dict(color=color, lw=1.3), whiskerprops=dict(color=color, lw=.8),
                       capprops=dict(color=color, lw=.8))
            ax.scatter(v, k + off + jit.uniform(-.08, .08, 25), s=2.2, color=style.TEXT, alpha=.5, linewidths=0,
                       zorder=4)
            ax.scatter([v.mean()], [k + off], marker="D", s=11, color="white", edgecolors=style.TEXT, linewidths=.7,
                       zorder=5)
            ax.text(1.04, k + off, f"{v.mean():.3f} \u00b1 {v.std(ddof=1):.3f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=5.4, color=style.TEXT)
    ax.set_yticks(range(3), [label for _, label in ARMS], fontsize=6.2)
    ax.set_ylim(2.55, -.55)
    ax.set_xlim(*((.945, .985) if learner == "mlp" else (.893, .943)))
    ax.set_xticks((.95, .96, .97, .98) if learner == "mlp" else (.90, .92, .94))
    ax.set_xlabel(f"MCC, {name}", fontsize=6.4, labelpad=1)
    ax.tick_params(axis="y", length=0)
    clean(ax)
    if j == 0:
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (D_C, DU_C)], labels=["D", "D+U"],
                  loc="lower center", bbox_to_anchor=(.5, .98), ncol=2, fontsize=6.4, frameon=False, handlelength=1)

# c: recall with D of all 50 classes before and after the reagents are written on both sides, marked by
# the class pairs whose signed counts then coincide
recall = pd.read_csv(BAL / "class_recall.csv")
recall = recall[recall["mode"].eq("delta") & recall.learner.eq("mlp")]
recall = recall.pivot(index="class_name", columns="arm", values="recall")[["ub", "ub_copy"]]
assert len(recall) == 50
counts = pd.read_csv(BAL / "counts.csv").set_index(["dataset", "arm"])
groups = pd.read_csv(BAL / "mixed_class_groups.csv")
if int(groups.rows.sum()) != int(round(counts.loc[("schneider", "ub_copy")].mixed_delta_share * 50000)):
    raise ValueError("Class pairs do not add up to the mixed rows")
shared = dict(zip(groups.classes, groups.rows))
PAIRS = (("Methyl esterification / Fischer-Speier esterification", "o", "#D1332E"),
         ("Bromo Suzuki coupling / Bromo Suzuki-type coupling", "s", "#0f766e"),
         ("Hydroxy to methoxy / Methoxy to hydroxy", "^", "#d97706"),
         ("Iodo N-alkylation / Methylation", "D", "#1d4ed8"))
SIDE = 55.0                                                    # height of c (mm)
CR = 112.0                                                     # right edge of the plots of c and e
CL = 12.0                                                      # left edge of the plots of c and e
ax = place(CL, 36, CR - CL, SIDE)
lim = (.69, 1.015)
ax.plot(lim, lim, color=style.TEXT, lw=.7, ls=(0, (3, 3)), zorder=1)
ax.fill_between(lim, lim[0], lim, color="#f3f4f6", lw=0, zorder=0)
ax.text(.775, .80, "no change", rotation=np.degrees(np.arctan2(SIDE, CR - CL)), rotation_mode="anchor", ha="center", va="bottom", fontsize=6,
        color=style.MUTED)
in_pairs = [c for pair, _, _ in PAIRS for c in pair.split(" / ")]
others = recall[~recall.index.isin(in_pairs)]
ax.scatter(others.ub, others.ub_copy, s=13, color="#b8bec8", edgecolors="white", linewidths=.3, zorder=2)
for pair, marker, color in PAIRS:
    part = recall.loc[pair.split(" / ")]
    ax.scatter(part.ub, part.ub_copy, s=30, marker=marker, color=color, edgecolors="white", linewidths=.5,
               zorder=4, clip_on=False)
ax.set(xlim=lim, ylim=lim)
ax.set_xticks((.7, .8, .9, 1.0))
ax.set_yticks((.7, .8, .9, 1.0))
ax.set_xlabel("Recall, reagents on reactant side", fontsize=6.4, labelpad=1)
ax.set_ylabel("Recall, reagents on both sides", fontsize=6.4, labelpad=1)
clean(ax)

# d: the reactions whose signed counts also occur under the partner class of each pair, which also keys c
SHORT = ("Methyl / Fischer\u2013Speier esterification", "Bromo Suzuki / Suzuki-type coupling",
         "Hydroxy to methoxy / reverse", "Iodo N-alkylation / methylation", "Four other pairs")
KW = R1 - LETTER_R
ax = place(LETTER_R, 36, KW, 55)
ax.set(xlim=(0, KW), ylim=(55, 0))
ax.axis("off")
rows = [(marker, color, shared[pair]) for pair, marker, color in PAIRS]
rows.append(("o", "#b8bec8", int(groups.rows.sum()) - sum(r[2] for r in rows)))
BX = 6.0
scale = (KW - BX - 8) / max(r[2] for r in rows)
for k, ((marker, color, n), label) in enumerate(zip(rows, SHORT)):
    y = 3.5 + 10.6 * k
    ax.scatter([2.0], [y], s=30, marker=marker, color=color, edgecolors="white", linewidths=.5, clip_on=False)
    ax.text(BX, y, label, va="center", fontsize=6.2)
    ax.add_patch(plt.Rectangle((BX, y + 2.0), n * scale, 4.0, color=color, lw=0))
    ax.text(BX + n * scale + 1.0, y + 4.0, f"{n}", va="center", fontsize=6.8, fontweight="bold" if k == 0 else "normal")

for x, y_, letter, text in ((LETTER_L, 164, "a", "Where the acid is written"),
                            (LETTER_R, 164, "b", "Schneider classification"),
                            (LETTER_L, 96, "c", "Recall of each class with D"),
                            (LETTER_R, 96, "d", "Reactions with a shared D")):
    title(x, y_, letter, text)
# e, f: an independent imidazole arylation screen with the ligand recorded in two places, same 25 outer folds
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


ax = fig.add_axes([CL / 176, 8.5 / H, (CR - CL) / 176, 22 / H])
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

ax = fig.add_axes([(LETTER_R + 14) / 176, 8.5 / H, (R1 - LETTER_R - 14) / 176, 22 / H])
change = [(rmse["both"][m] - rmse["reactant"][m]).to_numpy() for m in ("delta", "delta_union")]
violins(ax, [0, 1], change, [D_C, DU_C], .72)
ax.axhline(0, color=style.TEXT, lw=.6, ls=(0, (3, 3)), zorder=0)
ax.set_xticks([0, 1], ["D", "D+U"], fontsize=6.2)
ax.set_xlim(-.6, 1.6)
ax.set_ylabel("RMSE change, both\nsides minus reactant", fontsize=6.4)
ax.tick_params(axis="x", length=0)
clean(ax)
for x, letter, text in ((LETTER_L, "e", "Imidazole arylation: where the ligand is written"), (LETTER_R, "f", "Change on each fold")):
    fig.text(x / 176, 36.5 / H, letter, fontsize=8, weight="bold", va="center")
    fig.text((x + 4.5) / 176, 36.5 / H, text, fontsize=6.8, weight="bold", va="center", color=style.TEXT)
fig.savefig(ROOT / "figures/main/recording_external.pdf", metadata={"CreationDate": None, "ModDate": None})
print("wrote figures/main/recording_external.pdf")
