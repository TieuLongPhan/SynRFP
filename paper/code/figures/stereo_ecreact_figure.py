"""SI figure: ECReact reactions that change only configuration and therefore have an empty signed delta.

Reactions from data/stereo_ecreact/stereo_only_rescues.csv (request 76/75); EC classes decoded with the
released label map; descriptors computed with RDKit's CIP labeller. Writes figures/si/stereo_ecreact.tex.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]
from reaction import ROOT
from reaction import badges
from style import schwaller_style as style
from tikz_canvas import TikzCanvas
from stereo import (CASES, GREEN, RED, chk, d, draw_stereo_rxn, status)

style.apply_style(7)
W, ROWH = 176.0, 27.5
cv = TikzCanvas(W, 2 * ROWH + 1)
LABELS = (("standard", "standard"), ("chiral_tag", "RDKit tags"), ("stereograph", "stereograph"))
for k, (rid, change, name) in enumerate(CASES):
    r, c = d.loc[rid], chk.loc[rid]
    col, row = k % 2, k // 2
    x0 = 2.0 + 88.0 * col
    top = 2 * ROWH + 1 - row * ROWH
    if row:
        cv.line([2, 174], [top + .4, top + .4], color="#d9dde2", lw=.6)
    cv.text(x0 + .5, top - 3.2, "defg"[k], size=8.6, weight="bold", ha="left")
    cv.text(x0 + 4.5, top - 3.2, f"{name}, {change}", size=6.6, weight="bold", ha="left", color=style.TEXT)
    draw_stereo_rxn(cv, r.rxn, x0, x0 + 84, top - 13.0)
    badges(cv, x0 + 18.0, top - 24.6, [(lab, GREEN if status(c, key)[1] else RED) for key, lab in LABELS])
cv.line([88, 88], [1, 2 * ROWH], color="#d9dde2", lw=.6)
cv.save(ROOT / "figures/si/stereo_ecreact.tex")
print("wrote stereo_ecreact")
