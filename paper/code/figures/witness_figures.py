"""SI figures from SynRFP requests 88 and 89: count-magnitude pairs, feasibility and barrier examples.

Drawing helpers come from code/schematics/reaction.py.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

from collections import defaultdict

import reaction
from style import schwaller_style as style
from tikz_canvas import TikzCanvas
import numpy as np
import pandas as pd
from reaction import (CONDENSED, ROOT, draw_rxn, figure)

W88 = ROOT / "data/witness_examples"
W89 = ROOT / "data/benchmark_examples"
OK, BAD, GREY = "#2fa37a", "#e0525e", "#9aa3ad"


# ---------------------------------------------------------------- count-magnitude pairs (S3.4)
def magnitude_pairs(path):
    d = pd.read_csv(W88 / "count_magnitude_pairs.csv", dtype={"label": str})
    keep = ["A_tpl_b_01", "A_tpl_b_03", "A_ecreact_1_03"]
    titles = ["One against two nitro reductions, TPL B", "One against two nitro reductions, TPL B",
              "One against two ring closures, ECReact L1"]
    style.apply_style(7)
    W, rh, head, xr = 176.0, 17.0, 6.0, 140.0
    H = len(keep) * (2 * rh + head) + 1
    cv = TikzCanvas(W, H)
    y = H - 1
    for i, pid in enumerate(keep):
        g = d[d.pair_id == pid].sort_values("side")
        r1, r2 = g.iloc[0], g.iloc[1]
        lab = (lambda v: f"TPL class {v}") if r1.endpoint == "tpl_b" else (lambda v: f"EC {v}")
        if i:
            cv.line([1, 175], [y + .3, y + .3], color="#d1d5db", lw=.5)
        cv.text(1, y - 3.5, "abc"[i], size=8.6, weight="bold", ha="left")
        cv.text(5.5, y - 3.5, titles[i], size=7.2, weight="bold", ha="left")
        y -= head
        ys = (y - rh / 2, y - 1.5 * rh)
        bond = 4.6 if r1.endpoint == "ecreact_1" else 5.6
        draw_rxn(cv, r1.rxn, 4, xr, ys[0], bond=bond, partner=r2.rxn, halo_k=.25)
        draw_rxn(cv, r2.rxn, 4, xr, ys[1], bond=bond, partner=r1.rxn, halo_k=.25)
        cv.line([xr + 2, xr + 2], [y - 2 * rh + 1.5, y - 1.0], color="#e5e7eb", lw=.5)
        for yy, v in zip(ys, (r1.label, r2.label)):
            cv.text((xr + 4 + W) / 2, yy, lab(v), size=6.8, weight="bold", color="#1a1a1a")
        y -= 2 * rh
    cv.save(path)


# ---------------------------------------------------------------- feasibility (S7.5)
CONDENSED.update({"C=CC": "CH2=CHCH3", "B": "BH3", "CC=O": "CH3CHO", "BC(C)C": "(CH3)2CHBH2",
                  "C[Si](C)(C)Cl": "(CH3)3SiCl"})   # draw the small reactants as readable formulas


def shape(cv, x, y, kind, color, r=1.25):
    """Filled marker, same shapes in all case figures: o expert, s SynRFP, ^ SynCat."""
    if kind == "o":
        cv.circle(x, y, r * .85, fill=color)
        return
    n, rot = {"s": (4, 45), "^": (3, 90)}[kind]
    pts = [(x + r * 1.1 * np.cos(np.deg2rad(rot + 360 * i / n)), y + r * 1.1 * np.sin(np.deg2rad(rot + 360 * i / n)))
           for i in range(n)]
    cv.polygon(pts, fill=color)


def feasibility(path):
    """Expert-infeasible reactions rejected by one model only: a-d by the default configuration (SynCat
    accepts them), e and f by SynCat. Marker gives the source (circle expert, square SynRFP, triangle SynCat),
    color the decision (green feasible, red infeasible)."""
    ex = pd.read_csv(W89 / "feasibility_examples.csv")
    ex = pd.concat([ex[ex.outcome == "only_synrfp_right"], ex[ex.outcome == "only_syncat_right"]])
    style.apply_style(7)
    W, rowh = 176.0, 23.0
    n = (len(ex) + 1) // 2
    H = n * rowh + 1
    cv = TikzCanvas(W, H)
    plain = reaction.marks
    reaction.marks = lambda left, right: (defaultdict(lambda: None), None)   # no signed-count shading here
    for i, ((_, r), letter) in enumerate(zip(ex.iterrows(), "abcdef")):
        xa, xb = (2, 86) if i % 2 == 0 else (90, 174)
        top = H - 1 - (i // 2) * rowh
        yc = top - rowh / 2 + 2.6
        cv.text(xa + .5, top - 2.6, letter, size=8.6, weight="bold", ha="left")
        draw_rxn(cv, r.rxn, xa + 4, xb, yc, bond=5.0)
        x = xa + 4.5
        for kind, text, v in (("o", "Expert", r.label), ("s", "SynRFP", r.synrfp_prediction),
                              ("^", "SynCat", r.syncat_prediction)):
            shape(cv, x + 1.3, yc - 9.4, kind, OK if v else BAD)
            cv.text(x + 3.2, yc - 9.4, text, size=6.2, ha="left", color=style.TEXT)
            x += 3.2 + 1.9 * len(text) * .62 + 3.6
        if i % 2 == 0 and i:
            cv.line([2, 174], [top + .3, top + .3], color="#eceff2", lw=.5)
    cv.line([88, 88], [1, H - 1], color="#e3e6ea", lw=.5)
    reaction.marks = plain
    cv.save(path)


# ---------------------------------------------------------------- barriers (S7)
def barriers(path):
    d = pd.read_csv(W89 / "barrier_examples.csv")
    d["_o"] = d.endpoint.map({"gdb7": 0, "rgd1": 1})
    d = d.sort_values(["_o", "direction"], ascending=[True, False])
    rows = []
    for _, r in d.iterrows():
        fp_worse = r.direction == "fp_larger_error"
        rows.append(dict(endpoint=f"{'GDB7' if r.endpoint == 'gdb7' else 'RGD1'}, "
                                  f"{'SynRFP' if fp_worse else 'D-MPNN'} error larger", rxn=r.rxn, plain=True, columns=[
            (0, f"reference {r.reference_barrier:.0f}", False),
            (19, f"SynRFP {r.synrfp_prediction:.0f}", not fp_worse),
            (36, f"D-MPNN {r.dmpnn_prediction:.0f}", fp_worse),
            (55, f"same D in training: {int(r.training_exact_signed_count_neighbours):,}", False)]))
    n = (len(rows) + 1) // 2                     # letters run along each row: left cell, then right cell
    for i, row in enumerate(rows):
        row["letter"] = "abcdefgh"[2 * (i % n) + i // n]
        row["endpoint"] = row["endpoint"].split(",")[0]
    figure(pd.DataFrame(rows), path, "", "", "", lambda r: None, pair=True)


magnitude_pairs(ROOT / "figures/si/witness_magnitude.tex")
feasibility(ROOT / "figures/si/witness_feasibility.tex")
barriers(ROOT / "figures/si/witness_barriers.tex")
print("wrote three witness figures")
