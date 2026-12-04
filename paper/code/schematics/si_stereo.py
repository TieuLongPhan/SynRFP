"""SI figure: stereochemistry and the signed counts (writes figures/si/si_stereo.pdf).

One S_N2 step, hydroxide on 2-bromobutane with inversion, written for both enantiomers. Values are from
code/analysis/stereo_example.py (data/stereo_example/results.txt): WL tokens, parity, 1,024 bits, seed 1; radius 2
in a and b, radius 6 on the stereograph in c. Dot rows are schematic, in the token language of Fig. S22.
"""
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon

from common import *

S_C, R_C = "#374c80", "#a3328c"
OK, BAD = "#2fa37a", "#e0525e"
TOK = ["#db5b68", "#1b9aa6", "#8cc084", "#59616d", "#c9a227", "#8e6bbf", "#f4a261"]
SLOT = ["#374c80", "#a3328c", "#2fa37a", "#c9a227"]
W, H = 176.0, 80.0
cv = Canvas(W, H, y0=15.0)
PX = (1.0, 60.0, 119.0)
for x, (letter, title) in zip(PX, (("a", "Standard atom labels"), ("b", "Chiral tag as atom label"),
                                   ("c", "Configured stereograph"))):
    cv.head(x, 76.0, letter, title)
for x in (58.0, 117.0):
    cv.line([x, x], [17, 78], color=RULE, lw=.5)


def stereo_mol(smiles, center, wedge, label, color, bond=7.6, heavy=2):
    """2-bromobutane or butan-2-ol with the heteroatom bond drawn as wedge (True) or hash (False)."""
    mol, xy = mol_coords(smiles, rotate=0)
    pos = draw_mol(cv, smiles, center, bond=bond, rotate=0, fontsize=6.4, coords=xy, mol=mol,
                   halo={1: mix(color, .55)}, halo_r=1.3, halo_mix=.3)
    c, h = np.array(pos[1]), np.array(pos[heavy])
    v = h - c
    v = v / np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    end = h - v * 2.2                                   # stop before the atom label
    cv.line([c[0] + v[0] * .4, end[0]], [c[1] + v[1] * .4, end[1]], color="white", lw=2.4, zorder=3)
    if wedge:
        cv.ax.add_patch(Polygon([c, end + n * 1.0, end - n * 1.0], closed=True, fc=INK, ec="none", zorder=4))
    else:
        for t in np.linspace(.18, 1, 6):
            p = c + (end - c) * t
            cv.line([p[0] - n[0] * t, p[0] + n[0] * t], [p[1] - n[1] * t, p[1] + n[1] * t], color=INK, lw=.6, zorder=4)
    cv.text(c[0], c[1] - 5.2, f"({label})", size=6.4, style="italic", color=color, weight="bold")
    return pos


def dots(x, y, cols, r=1.25, step=3.3):
    for i, c in enumerate(cols):
        cv.ax.add_patch(Circle((x + i * step, y), r, fc=c, ec="none", zorder=4))


def pill(x, y, text, color):
    cv.ax.add_patch(FancyBboxPatch((x, y - 2.6), 54.0, 5.2, boxstyle="round,pad=0,rounding_size=1.6",
                                   fc=mix(color, .88), ec=color, lw=.5))
    cv.text(x + 2.0, y, text, size=6.3, ha="left", color=INK)


BASE = [TOK[0], TOK[1], TOK[1], TOK[2], TOK[3], TOK[3], TOK[4]]

# ------------------------------------------------------------------ a: mirror reactions coincide
for y, a, b, wa, wb in ((63.0, "S", "R", True, False), (47.0, "R", "S", False, True)):
    stereo_mol("CC(Br)CC", (10.5, y), wa, a, S_C if a == "S" else R_C)
    cv.arrow((22.0, y), (32.0, y), lw=.7, ms=6)
    cv.text(27.0, y + 2.4, "HO$^-$", size=5.8, color=MUTED)
    stereo_mol("CC(O)CC", (44.0, y), wb, b, S_C if b == "S" else R_C)

# ------------------------------------------------------------------ b: one (S) centre, two atom orders
for y, smi, order, tag, tcol in ((63.0, "C[C@H](Br)CC", ("Me", "H", "Br", "Et"), "CCW", S_C),
                                  (47.0, "C[C@@H](CC)Br", ("Me", "H", "Et", "Br"), "CW", R_C)):
    stereo_mol("CC(Br)CC", (71.5, y), True, "S", S_C)
    cv.text(84.0, y + 3.2, smi, size=5.8, family="monospace", ha="left")
    cv.text(84.0, y - 1.2, "neighbours " + " ".join(f"{i + 1}:{o}" for i, o in enumerate(order)),
            size=5.4, ha="left", color=MUTED)
    cv.ax.add_patch(FancyBboxPatch((105.0, y - 7.2), 9.6, 4.4, boxstyle="round,pad=0,rounding_size=1.2",
                                   fc=mix(tcol, .85), ec=tcol, lw=.5))
    cv.text(109.8, y - 5.0, tag, size=6.0, weight="bold", color=tcol)

# ------------------------------------------------------------------ c: configured stereograph
lig = {k: (124.0 + 15.0 * i, 43.5) for i, k in enumerate(("Br", "Me", "Et", "H"))}
loc = (146.5, 70.0)
for k, (tx, perm) in enumerate(((132.0, (0, 1, 2, 3)), (161.0, (1, 2, 0, 3)))):
    cv.line([loc[0], tx], [loc[1], 63.0], color=MUTED, lw=.5)
    for i, li in enumerate(perm):
        sx = tx - 6.0 + 4.0 * i
        cv.line([tx, sx], [63.0, 56.5], color=MUTED, lw=.4)
        lx, ly = list(lig.values())[li]
        cv.line([sx, lx], [55.0, ly + 2.6], color=SLOT[i], lw=.55, alpha=.85)
        cv.ax.add_patch(Rectangle((sx - 1.5, 55.0), 3.0, 3.0, fc=mix(SLOT[i], .6), ec=SLOT[i], lw=.5, zorder=4))
        cv.text(sx, 56.5, str(i + 1), size=4.8, zorder=5)
    cv.ax.add_patch(Circle((tx, 63.0), 2.6, fc=mix("#0f766e", .8), ec="#0f766e", lw=.6, zorder=4))
    cv.text(tx, 63.0, f"$t_{k + 1}$", size=5.8, zorder=5)
cv.text(146.5, 63.0, r"$\cdots\ t_{12}$", size=6.0, color=MUTED)
cv.ax.add_patch(Circle(loc, 2.8, fc=mix(S_C, .8), ec=S_C, lw=.6, zorder=4))
cv.text(loc[0], loc[1], "$s$", size=6.4, zorder=5)
for name, (x, y) in lig.items():
    cv.ax.add_patch(Circle((x, y), 2.8, fc="white", ec=INK, lw=.55, zorder=4))
    cv.text(x, y, name, size=5.6, zorder=5)

# ------------------------------------------------------------------ the two tests, same layout in every panel
ALT = BASE[:3] + [TOK[5]] + BASE[4:]
ALT2 = BASE[:3] + [TOK[6]] + BASE[4:]
TESTS = {  # panel x: (mirror rows, sign, value, ok), (renumbering rows, sign, value, ok)
    PX[0]: (((BASE, BASE), "=", "1.00", False), ((BASE, BASE), "=", "100%", True)),
    PX[1]: (((ALT, ALT2), r"$\neq$", "0.17", True), ((ALT, BASE), r"$\neq$", "19–28%", False)),
    PX[2]: (((ALT, ALT2), r"$\neq$", "0.28", True), ((ALT, ALT), "=", "100%", True)),
}
cv.rule(38.5, 1, 175)
for x, tests in TESTS.items():
    for (rows, sign, value, ok), (y, label) in zip(tests, ((31.0, "mirror reactions"), (20.0, "atom renumbering"))):
        cv.text(x + 1.5, y + 4.6, label, size=6.0, ha="left", color=MUTED)
        dots(x + 3.0, y + 1.6, rows[0], r=1.1, step=2.9)
        dots(x + 3.0, y - 2.0, rows[1], r=1.1, step=2.9)
        col = OK if ok else BAD
        cv.text(x + 28.5, y - .2, sign, size=10, color=col)
        cv.text(x + 33.0, y - .2, value, size=7.0, weight="bold", ha="left", color=col)
        cv.text(x + 33.0 + 2.0 * len(value) + 1.2, y - .2, "Tanimoto" if label.startswith("mirror") else "unchanged", size=5.6, ha="left", color=MUTED)
cv.save("si/si_stereo.pdf")
