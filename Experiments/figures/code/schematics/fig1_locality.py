"""Fig. 1 panel e: where the surviving tokens sit (writes figures/main/fig1_locality.pdf)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from common import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from style import schwaller_style as style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mech31k", type=Path, default=ROOT.parents[1] / "SynEco/SynRFP/Experiments/data/mech31k.csv.gz")
args = parser.parse_args()
TARGET = "CC(=O)Cl.Nc1ccccc1C(=O)O>>CC(=O)Nc1ccccc1C(=O)O"
HALO = {0: "#db5b68", 1: "#faaa35", 2: "#f6d27a"}
POOL_C, DELTA_C = "#5402a4", "#6b7280"

table = pd.read_csv(args.mech31k)
local = pd.read_csv(ROOT / "data" / "locality" / "per_reaction.csv")
found = table.query("unmapped_reactions == @TARGET")
row, stats = found.iloc[0], local.iloc[found.index[0]]
assert stats["class"] == row.mechanistic_class and stats.status == "ok"

W, H = 160.0, 48.0
cv = Canvas(W, H)
left_s, right_s = row.original_reactions.split(">>")
left = [Chem.MolFromSmiles(s) for s in left_s.split(".")]
right = [Chem.MolFromSmiles(s) for s in right_s.split(".")]
counter = 1000
for mol in (*left, *right):
    for a in mol.GetAtoms():
        if a.GetAtomMapNum() == 0:
            counter += 1
            a.SetAtomMapNum(counter)


def bonds(mols):
    out = {}
    for mol in mols:
        for b in mol.GetBonds():
            i, j = sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))
            out[(i, j)] = b.GetBondTypeAsDouble()
    return out


bl, br = bonds(left), bonds(right)
center = {a for key in set(bl) | set(br) if bl.get(key) != br.get(key) for a in key}


def place(mols, xs, y0, bond=6.2):
    for mol, x in zip(mols, xs):
        dm = Chem.GetDistanceMatrix(mol)
        idx = {a.GetAtomMapNum(): a.GetIdx() for a in mol.GetAtoms()}
        dist = {m: min([dm[i][idx[c]] for c in center if c in idx] or [999]) for m, i in idx.items()}
        clean = Chem.Mol(mol)
        order = {a.GetIdx(): a.GetAtomMapNum() for a in clean.GetAtoms()}
        for a in clean.GetAtoms():
            a.SetAtomMapNum(0)
        halo = {i: HALO[int(min(dist[m], 2))] for i, m in order.items() if dist[m] <= 2}
        fade = {i for i, m in order.items() if dist[m] > 2}
        draw_mol(cv, Chem.MolToSmiles(clean), (x, y0), bond=bond, rotate=0, halo=halo, halo_r=2.3, halo_mix=0, fade=fade,
                 fontsize=5.6, atom_color={i: "white" for i in halo if clean.GetAtomWithIdx(i).GetSymbol() != "C"})


cv.text(0.5, H - 3.0, "e", size=8.8, weight="bold", ha="left")
cv.text(5.0, H - 3.0, "Surviving tokens sit at the reaction center", size=7.2, weight="bold", ha="left")
place(left, [9.0, 37.0], 30.0, bond=5.6)
cv.text(23.0, 30.0, "+", size=8, color=MUTED)
cv.arrow((50.0, 30.0), (58.0, 30.0), color=MUTED, lw=.8)
place(right, [74.0], 30.0, bond=5.6)
span = f"{stats.lower:.2f}" if abs(stats.upper - stats.lower) < 5e-3 else f"{stats.lower:.2f}\u2013{stats.upper:.2f}"
# both fractions as two compact label and value pairs, centred under the reaction
for x, label, value, color in ((27.0, "Local in D", span, DELTA_C), (61.0, "Local in U", f"{stats.union_fraction:.2f}", POOL_C)):
    cv.text(x, 13.0, label, size=6.6, color=MUTED, ha="right")
    cv.text(x + 1.6, 13.0, value, size=7.8, color=color, weight="bold", ha="left")
for k, (label, color) in enumerate((("reaction center", HALO[0]), ("one bond away", HALO[1]),
                                    ("two bonds away", HALO[2]), ("farther", "#aab2bb"))):
    x = 2.0 + 22.5 * k
    cv.dot(x, 4.0, color, r=1.2)
    cv.text(x + 2.4, 4.0, label, size=5.6, ha="left")

# distribution over all mapped reactions
ok = local[local.status == "ok"]
rng = np.random.default_rng(0)
pick = rng.choice(len(ok), 500, replace=False)
samples = [ok.lower.to_numpy()[pick], ok.upper.to_numpy()[pick], ok.union_fraction.to_numpy()[pick]]
means = [ok.lower.mean(), ok.upper.mean(), ok.union_fraction.mean()]
ax = cv.fig.add_axes([108.0 / W, 9.0 / H, 48.0 / W, 29.0 / H])
style.violin_box(ax, [0, 1, 2], samples, [DELTA_C, DELTA_C, POOL_C], width=.8, box_width=.22, dot_size=3)
ax.scatter([0, 1, 2], means, marker="D", s=14, color="white", edgecolors=style.TEXT, linewidths=.7, zorder=7)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["D lower\nbound", "D upper\nbound", "U"], fontsize=6)
ax.set_ylabel("Local fraction", fontsize=6.5); ax.set_ylim(-.03, 1.03)
ax.yaxis.grid(True, color="#e5e7eb", lw=.5); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=6)
cv.text(92.0, H - 3.0, "f", size=8.8, weight="bold", ha="left")
cv.text(96.5, H - 3.0, "Local fraction over all mapped reactions", size=7.2, weight="bold", ha="left")
cv.line([89.0, 89.0], [2.0, H - 1.0], color=RULE, lw=.5)
cv.save("main/fig1_locality.pdf")
