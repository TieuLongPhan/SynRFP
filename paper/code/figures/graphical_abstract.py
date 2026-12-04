"""Graphical abstract in the visual language of main Figure 1 (token discs, count sets, sketch strips).

a-c, one esterification counted on both sides and separated into signed change and context (schematic,
as in Figure 1). d, how writing the acid on both sides makes the signed counts of two esterification classes identical
(schematic), with the Schneider MCC of the neural network. e, an illustrative transamination with its changed
atoms and surroundings, and the EnzymeMap group-weighted test error of two targets of the same reactions.
Writes figures/graphical_abstract.{pdf,png}.
"""
import subprocess
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "schematics")]

import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import pandas as pd  # noqa: E402

from common import FIG, Canvas, Chem, Circle, INK, MUTED, Rectangle, RULE, draw_mol, ion_label  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
W, H = 160.0, 98.0
cv = Canvas(W + 5, H, y0=-16.0)
cv.ax.set_xlim(-2.5, W + 2.5)
TC = {"COOH": "#db5b68", "OH": "#1b9aa6", "CH3": "#8cc084", "Ph": "#59616d", "COO": "#c9a227", "H2O": "#8e6bbf"}
G_C, H_C = "#374c80", "#a3328c"          # side colours: reactant and product, as in Figure 1
DELTA_C, POOL_C = "#6b7280", "#5402a4"
R = 1.5


def dot(x, y, key, r=R, struck=False, ring=None):
    cv.ax.add_patch(Circle((x, y), r, fc=TC[key], ec=ring or "none", lw=1.0 if ring else 0, zorder=4))
    if struck:
        for sgn in (1, -1):
            cv.line([x - r, x + r], [y - sgn * r, y + sgn * r], color=INK, lw=.6, zorder=6)


def title(x, y, letter, text):
    cv.text(x, y, letter, size=8.8, weight="bold", ha="left")
    cv.text(x + 4.4, y, text, size=7.2, weight="bold", ha="left")


def bag(cx, cy, keys, label, color, r=8.6):
    cv.ax.add_patch(Circle((cx, cy), r, fc="#f3f4f6", ec=RULE, lw=.7, zorder=1))
    for k, key in enumerate(keys):
        row, col = divmod(k, 2)
        dot(cx + (col - .5) * 4.4, cy + (.5 - row) * 4.4, key)
    cv.text(cx, cy - r - 3.0, label, size=6.4, color=color, weight="bold")


# ------------------------------------------------------------- a  reaction
title(0.5, 94.0, "a", "Reaction")
yG, yH = 78.0, 56.0
cv.text(25, 87.8, "reactant side", size=6.2, color=G_C, weight="bold")
cv.text(25, 65.8, "product side", size=6.2, color=H_C, weight="bold")
mol_kw = dict(bond=5.2, halo_r=1.6, halo_mix=0, fontsize=5.2)
ring = lambda ids: {i: TC["Ph"] for i in ids}
# benzoic acid, drawn ring left and acid right
xy = np.array([[-1.5, 0], [-2.25, 1.3], [-3.75, 1.3], [-4.5, 0], [-3.75, -1.3], [-2.25, -1.3],
               [0.0, 0], [0.75, 1.3], [0.75, -1.3]]) + [1.9, 0]
acid = Chem.MolFromSmiles("c1ccccc1C(=O)O")
xy_acid = np.array([xy[1], xy[2], xy[3], xy[4], xy[5], xy[0], xy[6], xy[7], xy[8]])
draw_mol(cv, None, (13.0, yG), mol=acid, coords=xy_acid,
         halo={**ring(range(6)), 6: TC["COOH"], 7: TC["COOH"], 8: TC["COOH"]},
         atom_color={7: "white", 8: "white"}, **mol_kw)
cv.text(28.0, yG, "+", size=8, color=MUTED)
methanol = Chem.MolFromSmiles("CO")
draw_mol(cv, None, (38.0, yG), mol=methanol, coords=np.array([[-.75, 0], [.75, 0]]),
         halo={0: TC["CH3"], 1: TC["OH"]}, atom_color={1: "white"}, **mol_kw)
# methyl benzoate
ester = Chem.MolFromSmiles("c1ccccc1C(=O)OC")
xy_ester = np.array([xy[1], xy[2], xy[3], xy[4], xy[5], xy[0], xy[6], xy[7], xy[8], xy[8] + [1.5, 0]])
draw_mol(cv, None, (14.0, yH), mol=ester, coords=xy_ester,
         halo={**ring(range(6)), 6: TC["COO"], 7: TC["COO"], 8: TC["COO"], 9: TC["CH3"]},
         atom_color={7: "white", 8: "white"}, **mol_kw)
cv.text(32.5, yH, "+", size=8, color=MUTED)
ion_label(cv, 41.5, yH, "H$_2$O", size=6.4, halo=TC["H2O"], r=3.8)
cv.arrow((25, 71.5), (25, 67.8), lw=.8, ms=6)

# ------------------------------------------------------------- b  count
for y in (yG, yH):
    cv.arrow((50, y), (57, y), lw=.9, ms=7)
title(55.5, 94.0, "b", "Count environments")
g_keys, h_keys = ["COOH", "OH", "CH3", "Ph"], ["COO", "H2O", "CH3", "Ph"]
bag(70.0, yG, g_keys, "G", G_C)
bag(70.0, yH, h_keys, "H", H_C)

# ------------------------------------------------------------- c  two views
title(88.5, 94.0, "c", "Separate change from context")
for y in (yG, yH):
    cv.line([79.0, 87.0], [y, y], lw=.8)
cv.line([87.0, 87.0], [yH, yG], lw=.8)
cv.arrow((87.0, 67.0), (92.0, 67.0), lw=.9, ms=7)
cv.line([92.0, 92.0], [55.0, 80.0], lw=.8)
cv.arrow((92.0, 80.0), (97.0, 80.0), lw=.9, ms=7)
cv.arrow((92.0, 55.0), (97.0, 55.0), lw=.9, ms=7)
cv.ax.add_patch(Rectangle((98.0, 83.8), 3.2, 3.2, fc=DELTA_C, ec="none"))
cv.text(103.0, 85.4, "change  D", size=6.6, weight="bold", ha="left")
for row_y, keys, side, color in ((79.0, g_keys, "G", G_C), (73.0, h_keys, "H", H_C)):
    cv.text(102.0, row_y, side, size=6.0, color=color, weight="bold")
    for k, key in enumerate(keys):
        dot(108.0 + 4.4 * k, row_y, key, struck=key in ("CH3", "Ph"))
cv.arrow((128.0, 76.0), (133.0, 76.0), lw=.9, ms=7)
for rx, ry, key, sign in ((140.0, 79.0, "COOH", "−"), (140.0, 73.0, "OH", "−"),
                          (153.0, 79.0, "COO", "+"), (153.0, 73.0, "H2O", "+")):
    dot(rx, ry, key, r=2.1)
    cv.text(rx - 4.4, ry, sign, size=9, color=TC[key], weight="bold")
cv.ax.add_patch(Rectangle((98.0, 61.8), 3.2, 3.2, fc=POOL_C, ec="none"))
cv.text(103.0, 63.4, "context  U", size=6.6, weight="bold", ha="left")
cv.ax.add_patch(Circle((116.0, 53.0), 8.4, fc="#f3f4f6", ec=RULE, lw=.7, zorder=1))
for row, (keys, color) in enumerate(((g_keys, G_C), (h_keys, H_C))):
    for k, key in enumerate(keys):
        dot(116.0 + (k - 1.5) * 3.7, 53.0 + (.5 - row) * 3.7, key, r=1.25, ring=color)
cv.rule(41.0, 0, W)


# ------------------------------------------------------------- d  the record decides what D keeps
ACID_C, BAG = "#f59e0b", "#f3f4f6"
TC["acid"] = ACID_C
SIGNED = (("COOH", "−"), ("OH", "−"), ("COO", "+"), ("H2O", "+"))


def delta_bag(cx, cy, items):
    """The signed counts of one reaction as a row of signed tokens."""
    width = 4.1 * len(items) + 3.0
    cv.ax.add_patch(FancyBboxPatch((cx - width / 2, cy - 4.6), width, 9.2, boxstyle="round,pad=0,rounding_size=4.6",
                                   fc=BAG, ec=RULE, lw=.7, zorder=1))
    for k, (key, sign) in enumerate(items):
        x = cx + (k - (len(items) - 1) / 2) * 4.1
        dot(x, cy + .9, key, r=1.45)
        cv.text(x, cy - 2.4, sign, size=6.4, weight="bold", color=TC[key])


title(0.5, 36.0, "d", "How the reaction is written")
cv.text(33.0, 29.6, "methyl ester", size=6.2, weight="bold")
cv.text(63.5, 29.6, "Fischer–Speier", size=6.2, weight="bold")
for y, where, color, fischer, verdict in (
        (19.0, "acid among\nreactants", G_C, SIGNED + (("acid", "−"),), "≠"),
        (7.0, "acid on\nboth sides", H_C, SIGNED, "=")):
    cv.text(0.5, y, where, size=6.2, weight="bold", color=color, ha="left", linespacing=1.4)
    delta_bag(32.0, y, SIGNED)
    delta_bag(63.5, y, fischer)
    cv.text(47.2, y, verdict, size=12, weight="bold")
cv.text(76.8, 19.0, "acid", size=5.8, color=ACID_C, weight="bold")
dot(76.8, 7.0, "acid", r=1.45, struck=True)

s = pd.read_csv(ROOT / "data/balance_effect/summary.csv")
s = s[s.row_type.eq("score") & s.scope.eq("full") & s.dataset.eq("schneider") & s.learner.eq("mlp")]
s = s.set_index(["arm", "mode"]).mcc_mean
cv.text(0.5, -9.2, "class MCC", size=6.0, color=MUTED, ha="left")
for y, name, mode, color in ((-6.8, "D", "delta", DELTA_C), (-12.8, "D + U", "delta_union", POOL_C)):
    cv.text(31.0, y, name, size=7, weight="bold", color=color)
    cv.text(46.0, y, f"{s['ub', mode]:.3f}", size=8.4)
    cv.arrow((52.5, y), (58.5, y), lw=.8, ms=6)
    cv.text(65.5, y, f"{s['ub_copy', mode]:.3f}", size=8.4, weight="bold", color=color)

cv.line([81.0, 81.0], [-15.0, 38.0], color=RULE, lw=.5)

# ------------------------------------------------------------- e  the target decides what context is worth
title(83.0, 36.0, "e", "What is predicted")
CHANGE, AROUND = "#f2a7ae", "#cdb8e8"
mk = dict(bond=4.1, lw=.85, fontsize=5.2, label_scale=.42, halo_r=1.5, halo_mix=0)


def enzyme_mol(smiles, x, changed):
    mol = Chem.MolFromSmiles(smiles)
    draw_mol(cv, smiles, (x, 24.5), halo={i: CHANGE if i in changed else AROUND for i in range(mol.GetNumAtoms())},
             **mk)


# alanine + glyoxylate -> pyruvate + glycine, an illustrative transamination (not a dataset record)
enzyme_mol("C[C@@H](N)C(=O)O", 90.0, {1, 2})
cv.text(98.8, 24.5, "+", size=7.5, color=MUTED)
enzyme_mol("O=CC(=O)O", 106.5, {0, 1})
cv.arrow((114.0, 24.5), (120.0, 24.5), lw=.8, ms=6)
enzyme_mol("CC(=O)C(=O)O", 129.0, {1, 2})
cv.text(139.5, 24.5, "+", size=7.5, color=MUTED)
enzyme_mol("NCC(=O)O", 150.0, {0, 1})
for x, color, label in ((101.0, CHANGE, "changed"), (126.0, AROUND, "surroundings")):
    cv.ax.add_patch(Circle((x, 15.8), 1.4, fc=color, ec="none"))
    cv.text(x + 2.6, 15.8, label, size=5.8, ha="left")

cv.text(122.0, 9.6, "D", size=7, weight="bold", color=DELTA_C)
cv.text(144.0, 9.6, "D + U", size=7, weight="bold", color=POOL_C)
# EnzymeMap group-weighted error in percent, as reported in the main paper
for y, name, before, after, color in ((1.6, "enzyme subclass", "6.4%", "4.3%", POOL_C),
                                      (-9.2, "bond-edit class", "15.8%", "16.4%", MUTED)):
    cv.text(83.0, y, name, size=6.4, weight="bold", ha="left")
    cv.text(122.0, y, before, size=8.4)
    cv.arrow((129.0, y), (136.0, y), lw=.8, ms=6)
    cv.text(144.0, y, after, size=8.4, weight="bold", color=color)
cv.text(83.0, 9.6, "test error", size=6.0, color=MUTED, ha="left")

cv.save("graphical_abstract.pdf")
subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(FIG / "graphical_abstract.pdf"),
                str(FIG / "graphical_abstract")], check=True)
