"""SI S7.4: SN2 identity substitutions whose signed delta is empty with the default labels.

a, b: Walden inversions (configuration changes) with low and high barriers; c, d: reactions whose two
sides are identical even with configuration. Barriers are from the public SN2 set; the empty delta and
the stereograph result are from code/analysis/sn2_empty_delta.py. Reuses the stereo drawing of
code/schematics/stereo.py (RDKit wedges, CDK atom colors). Writes figures/si/sn2_examples.tex.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

from common import draw_mol
from style import schwaller_style as style
from tikz_canvas import TikzCanvas
import numpy as np
from stereo import (CDK, RED, stereo_coords)
from reaction import ROOT, draw_rxn

CASES = [  # reaction (atom maps removed), barrier kcal/mol, configuration changes
    ("C[C@H](F)C#N.[F-]>>C[C@@H](F)C#N.[F-]", 12.6, True),
    ("C[C@@](N)(F)CN.[F-]>>C[C@](N)(F)CN.[F-]", 47.7, True),
    ("N#CC(C#N)CF.[F-]>>N#CC(C#N)CF.[F-]", 14.3, False),
    ("NC(N)C(N)(N)F.[F-]>>NC(N)C(N)(N)F.[F-]", 49.7, False),
]


def draw_sn2(cv, rxn, x0, x1, y, bond=5.6):
    """Organic molecule drawn with its wedges, the halide ion written as text on each side."""
    items = []
    for k, side in enumerate(rxn.split(">>")):
        parts = side.split(".")
        org = max(parts, key=len)
        ion = [p for p in parts if p != org][0]
        items += [("mol", org), ("txt", "+"), ("txt", ion.strip("[]").replace("-", "\u207b"))]
        if k == 0:
            items.append(("arrow", None))
    widths = []
    for kind, val in items:
        if kind == "mol":
            widths.append(np.ptp(stereo_coords(val)[1][:, 0]) * bond / 1.5 + 7)
        else:
            widths.append({"txt": 5.0, "arrow": 9.0}[kind])
    x = (x0 + x1) / 2 - sum(widths) / 2
    for (kind, val), w in zip(items, widths):
        if kind == "mol":
            m, xy = stereo_coords(val)
            draw_mol(cv, None, (x + w / 2, y), coords=xy, mol=m, bond=bond, fontsize=5.6, label_scale=.8,
                     atom_color={a.GetIdx(): CDK[a.GetSymbol()] for a in m.GetAtoms() if a.GetSymbol() in CDK})
        elif kind == "arrow":
            cv.arrow((x + 1.0, y), (x + w - 1.0, y), lw=.6, ms=5, color="#6b7280")
        else:
            cv.text(x + w / 2, y, val, size=6.6, color=CDK.get(val[:-1], style.TEXT) if val != "+" else "#6b7280")
        x += w


SNAR = [  # same default signed delta, barriers from the public SNAr set (experimental, kcal/mol)
    ("C1CCNCC1.COc1sc([N+](=O)[O-])cc1[N+](=O)[O-]>>CO.O=[N+]([O-])c1cc([N+](=O)[O-])c(N2CCCCC2)s1", 16.9, "piperidine"),
    ("C1CCNC1.COc1sc([N+](=O)[O-])cc1[N+](=O)[O-]>>CO.O=[N+]([O-])c1cc([N+](=O)[O-])c(N2CCCC2)s1", 23.8, "pyrrolidine"),
]
def _no_marks(left, right):
    """No signed-count shading in this figure; the badges carry the result."""
    return {k: None for k in [("l", i) for i in range(len(left))] + [("r", i) for i in range(len(right))]}, {}


draw_rxn.__globals__["marks"] = _no_marks
style.apply_style(7)
W, ROWH = 176.0, 21.0
NROW = 3
cv = TikzCanvas(W, NROW * ROWH + 1)
cells = [(rxn, f"{'Walden inversion' if inv else 'Identical sides'}, barrier {bar:.1f} kcal/mol",
          [("signed delta empty", RED)],
          "sn2") for rxn, bar, inv in CASES]
cells += [(rxn, f"SNAr with {nu}, barrier {bar:.1f} kcal/mol",
           [("same signed delta as " + ("f" if k == 0 else "e"), RED)],
           "snar") for k, (rxn, bar, nu) in enumerate(SNAR)]
for k, (rxn, title, items, kind) in enumerate(cells):
    col, row = k % 2, k // 2
    x0 = 2.0 + 88.0 * col
    top = NROW * ROWH + 1 - row * ROWH
    if row:
        cv.line([2, 174], [top + .4, top + .4], color="#d9dde2", lw=.6)
    cv.text(x0 + .5, top - 3.2, "abcdef"[k], size=8.6, weight="bold", ha="left")
    cv.text(x0 + 4.5, top - 3.2, title, size=6.6, weight="bold", ha="left", color=style.TEXT)
    if kind == "sn2":
        draw_sn2(cv, rxn, x0, x0 + 84, top - 11.5)
    else:
        draw_rxn(cv, rxn, x0, x0 + 84, top - 11.5, bond=4.4)
cv.line([88, 88], [1, NROW * ROWH], color="#d9dde2", lw=.6)
cv.save(ROOT / "figures/si/sn2_examples.tex")
print("wrote sn2_examples")
