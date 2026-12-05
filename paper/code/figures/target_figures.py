"""SI S6 figures: EnzymeMap chemistry behind the target difference, and the gains from pooled context.

enzymemap_cases.tex  a, reaction pairs with identical signed counts and different EC classes
                     (data/target_dependence/source_data/same_delta_pairs.csv, written by same_delta_pairs.py).
                     b, c, test reactions whose enzyme class only D+U or only D assigned.
target_gains.tex     a, b, for both targets of EnzymeMap and QuantumPioneer, what pooled context adds to a
                     1,024-bit delta, what the narrower delta does and the net gain of D+U over D. c, d, one QuantumPioneer reaction whose predictions moved
                     closer with pooled context and one that moved further.

Violins are the released paired group-bootstrap draws (SynRFP 5c27f7d9 and 68e3784c), with estimates and
intervals from data/review_controls/request101/D/target_gain_decomposition.csv. Cases follow
data/chemistry_cases/case_f.csv, leaving out the two shown in the main figure.
Drawing helpers come from code/schematics/reaction.py.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import re

import numpy as np
from matplotlib.colors import to_rgb
from rdkit import Chem
from scipy.stats import gaussian_kde

from style import schwaller_style as style
from tikz_canvas import TikzCanvas
import pandas as pd
from reaction import (ROOT, draw_rxn)
style.apply_style(7)

cases = pd.read_csv(ROOT / "data/chemistry_cases/case_f.csv").set_index("case_id")
CLASS = {"1.1": "oxidoreductase", "2.6": "transaminase", "3.2": "glycosylase", "3.4": "peptidase",
         "3.5": "amidase", "4.1": "C–C lyase", "4.3": "C–N lyase", "5.1": "epimerase",
         "5.2": "cis–trans isomerase", "5.3": "intramolecular oxidoreductase"}
DIVIDER = "#d9dde2"


def title(cv, x, y, letter, text):
    cv.text(x, y, letter, size=8.8, weight="bold", ha="left")
    cv.text(x + 4.8, y, text, size=7.4, weight="bold", ha="left")


FIRST, SECOND, AXIS = style.TEAL, "#e08a00", "#1a1a1a"      # target colours of main Fig. 5
tint = lambda c: tuple(1 - .38 * (1 - v) for v in to_rgb(c))
draws = np.load(ROOT / "data/target_dependence/source_data/gain_draws.npz")
reported = pd.read_csv(ROOT / "data/review_controls/request101/D/target_gain_decomposition.csv")
reported = reported.set_index(["dataset", "target_contrast", "term"])
pairs = pd.read_csv(ROOT / "data/target_dependence/source_data/same_delta_pairs.csv")
DISTANT = "#9d6fd0"                            # the group that separates the two reactions of a pair
NAMES = {"3.1.1.1": "carboxylesterase", "3.4.21.4": "trypsin, a peptidase",
         "3.1.1.8": "cholinesterase", "3.5.1.30": "5-aminopentanamidase"}


def distant(reaction):
    """Atoms of the distant amine, amidine or free hydroxyl group on either side."""
    out = {}
    for side, text in zip("lr", reaction.split(">>")):
        for k, smiles in enumerate(text.split(".")):
            m = Chem.MolFromSmiles(smiles)
            atoms = set()
            for smarts in ("[CX3](=[NX2])[NX3]", "[NX3H2][CX4]", "[OX2H1]c"):
                for match in m.GetSubstructMatches(Chem.MolFromSmarts(smarts)):
                    atoms.update(match if smarts.startswith("[CX3]") else match[:1])
            if atoms:
                out[(side, k)] = {a: DISTANT for a in atoms}
    return out


def violin(cv, x, values, y, color, half=5.0):
    lo, q1, med, q3, hi = np.percentile(values, [2.5, 25, 50, 75, 97.5])
    grid = np.linspace(*np.percentile(values, [.2, 99.8]), 200)
    width = gaussian_kde(values)(grid)
    width = half * width / width.max()
    cv.polygon([(x - w, y(g)) for g, w in zip(grid, width)] + [(x + w, y(g)) for g, w in zip(grid[::-1], width[::-1])],
               fill=tint(color))
    cv.line([x, x], [y(lo), y(hi)], color=color, lw=.8)
    cv.polygon([(x - 1.3, y(q1)), (x + 1.3, y(q1)), (x + 1.3, y(q3)), (x - 1.3, y(q3))], fill=color)
    cv.line([x - 1.3, x + 1.3], [y(med)] * 2, color="white", lw=1.2)
    return lo, hi


DATASET = {"ec_level_2": "EnzymeMap", "bond_edit_multiset": "EnzymeMap", "barrier": "QuantumPioneer",
           "deltaHrxn": "QuantumPioneer"}


def enzyme(case, x0, x1, y, only, **kw):
    r = cases.loc[case]
    true, plain, pooled = (str(v) for v in (r.true_ec_label, r.pred_D_ec, r.pred_DU_ec))
    right, wrong = (pooled, plain) if only == "D+U" else (plain, pooled)
    assert right == true != wrong
    draw_rxn(cv, r.reaction, x0, x1, y, bond=5.0, partner=r.reaction, fs=7.0, **kw)
    mid = (x0 + x1) / 2
    cv.text(mid, y - 11.0, f"EC {true}, {CLASS[true]}", size=6.8, weight="bold")
    other = "D" if only == "D+U" else "D+U"
    cv.text(mid, y - 14.4, f"{other} predicted EC {wrong}, {CLASS[wrong]}", size=6.2, color=style.MUTED)


# Figure 1: EnzymeMap chemistry
cv = TikzCanvas(176.0, 144.0)
title(cv, 1, 140.0, "a", "Identical D, different enzyme class")
for key, y in (("aryl_acetate", 127.0), ("methyl_pentanoate", 104.5)):
    rows = pairs[pairs.pair == key]
    assert len(rows) == 2
    for (x0, x1), (_, row) in zip(((1, 87), (89, 175)), rows.iterrows()):
        draw_rxn(cv, row.reaction, x0, x1, y, bond=5.2, partner=row.reaction, over=("O",), above="H$_2$O",
                 fs=7.0, extra=distant(row.reaction))
        cv.text((x0 + x1) / 2, y - 10.4, f"EC {row.ec_number}, {NAMES[row.ec_number]}", size=6.8)
cv.line([1, 175], [91.0, 91.0], color=DIVIDER, lw=.6)
title(cv, 1, 87.0, "b", "Enzyme class assigned only by D+U")
enzyme("F_enzymemap_gain_03", 1, 87, 77.0, "D+U", over=("O",), above="H$_2$O")
enzyme("F_enzymemap_gain_02", 89, 175, 77.0, "D+U", over=("N",), above="NH$_3$")
enzyme("F_enzymemap_gain_04", 1, 87, 51.5, "D+U")
enzyme("F_enzymemap_gain_05", 89, 175, 51.5, "D+U")
cv.line([1, 175], [34.0, 34.0], color=DIVIDER, lw=.6)
title(cv, 1, 30.0, "c", "Enzyme class assigned only by D")
for case, x0, x1 in (("F_enzymemap_loss_04", 1, 87), ("F_enzymemap_loss_01", 89, 175)):
    sides = [Chem.MolFromSmiles(s) for s in cases.loc[case].reaction.split(">>")]
    inverted = [a.GetIdx() for a, b in zip(sides[0].GetAtoms(), sides[1].GetAtoms()) if a.GetChiralTag() != b.GetChiralTag()]
    assert len(inverted) == 1, (case, inverted)
    draw_rxn.wedges = []
    enzyme(case, x0, x1, 18.0, "D", wedge={("l", 0): inverted[0], ("r", 0): inverted[0]})
    (i, j, before), (k, l, after) = draw_rxn.wedges
    assert (i, j) == (k, l) and before != after, draw_rxn.wedges       # solid on one side, hashed on the other
for low, high in ((94, 135), (37, 83), (3, 26)):
    cv.line([88, 88], [low, high], color=DIVIDER, lw=.6)
cv.save(ROOT / "figures/si/enzymemap_cases.tex")

# Figure 2: gains on both datasets, then two QuantumPioneer reactions
GROUPS = (("benefit", "context\nadds"), ("cost", "narrower\ndelta"), ("net", "net\ngain"))


def panel(letter, head, x0, x1, vmin, vmax, ticks, ylabel, targets):
    base, top = 59.0, 98.0
    y = lambda v: base + (top - base) * (v - vmin) / (vmax - vmin)
    title(cv, x0 - 13, top + 13.0, letter, head)
    for k, (_, name, color) in enumerate(targets):
        lx = x0 + 3 + 34 * k
        cv.polygon([(lx, top + 5.3), (lx + 2.6, top + 5.3), (lx + 2.6, top + 7.9), (lx, top + 7.9)], fill=color)
        cv.text(lx + 3.8, top + 6.6, name, size=6.6, ha="left")
    cv.line([x0, x0], [base, top], color=AXIS, lw=.6)
    cv.line([x0, x1], [base, base], color=AXIS, lw=.6)
    for v in ticks:
        cv.line([x0 - .9, x0], [y(v)] * 2, color=AXIS, lw=.6)
        cv.text(x0 - 1.8, y(v), f"{v:g}".replace("-", "\u2212"), size=6.2, ha="right")
    cv.line([x0, x1], [y(0)] * 2, color="#7b8290", lw=.6, ls=(0, (3, 3)))
    cv.text(x0 - 8.0, (base + top) / 2, ylabel, size=6.6, rotation=90)
    step = (x1 - x0) / len(GROUPS)
    for j, (group, label) in enumerate(GROUPS):
        mid = x0 + step * (j + .5)
        if j:
            cv.line([x0 + step * j] * 2, [base, top], color="#d9dde2", lw=.7, ls=(0, (3, 3)))
        for dx, (key, _, color) in zip((-5.8, 5.8), targets):
            add, net = (100 * draws[f"{key}__{term}"].astype(float) for term in ("benefit", "net"))
            values = {"benefit": add, "cost": net - add, "net": net}[group]
            row = reported.loc[(DATASET[key], key, group)]
            estimate = (-100 if group == "cost" else 100) * row.estimate
            clear = row.ci_low > 0 or row.ci_high < 0
            violin(cv, mid + dx, values, y, color)
            digits = f"{estimate:+.1f}".replace("-", "\u2212")
            cv.text(mid + dx, y(np.percentile(values, 99.8)) + 2.3, digits + ("*" if clear else ""), size=6.6,
                    weight="bold" if group == "net" else "normal")
        first, second = label.split("\n")
        cv.text(mid, base - 3.2, first, size=6.4)
        cv.text(mid, base - 6.2, second, size=6.4)


cv = TikzCanvas(176.0, 114.0)
panel("a", "EnzymeMap", 14.0, 85.0, -4, 5, (-4, -2, 0, 2, 4), "Error reduction (points)",
      (("ec_level_2", "enzyme class", FIRST), ("bond_edit_multiset", "bond edits", SECOND)))
panel("b", "QuantumPioneer", 104.0, 175.0, -3, 5, (-2, 0, 2, 4), "Error reduction (0.01)",
      (("deltaHrxn", "reaction enthalpy", FIRST), ("barrier", "forward barrier", SECOND)))
cv.line([1, 175], [49.0, 49.0], color=DIVIDER, lw=.6)
for letter, case, x0, head in (("c", "F_quantumpioneer_gain_02", 1, "Closer with pooled context"),
                               ("d", "F_quantumpioneer_loss_05", 90, "Further with pooled context")):
    r = cases.loc[case]
    title(cv, x0, 45.0, letter, head)
    draw_rxn(cv, r.reaction, x0, x0 + 85, 31.0, bond=4.8, partner=r.reaction, fs=7.0)
    cols = (x0 + 38, x0 + 53, x0 + 68)
    for x, name in zip(cols, ("DFT", "D", "D+U")):
        cv.text(x, 15.5, name, size=6.6, weight="bold")
    cv.line([x0 + 4, x0 + 78], [13.4, 13.4], color=DIVIDER, lw=.6)
    for y, name, key in ((10.0, "forward barrier", "barrier"), (5.0, "reaction enthalpy", "enthalpy")):
        cv.text(x0 + 4, y, name, size=6.4, ha="left")
        values = (r[f"true_{key}"], r[f"pred_D_{key}"], r[f"pred_DU_{key}"])
        gain = abs(values[1] - values[0]) - abs(values[2] - values[0])
        assert (gain > 0) == (case.split("_")[2] == "gain")
        for x, v in zip(cols, values):
            cv.text(x, y, f"{v:.1f}".replace("-", "−"), size=6.6)
cv.line([88, 88], [3, 41], color=DIVIDER, lw=.6)
cv.save(ROOT / "figures/si/target_gains.tex")
print("wrote enzymemap_cases.tex and target_gains.tex")
