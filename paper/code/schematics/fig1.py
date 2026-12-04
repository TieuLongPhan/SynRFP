"""Main Figure 1: the SynRFP idea in four steps (writes figures/main/synrfp_overview.pdf)."""
import numpy as np
from common import *

W, H = 160.0, 96.0
cv = Canvas(W, H, y0=9.0)
TC = {"COCl": "#db5b68", "NH2": "#1b9aa6", "CH3": "#8cc084", "Ph": "#59616d", "CON": "#c9a227", "HCl": "#8e6bbf"}
G_C, H_C = "#374c80", "#a3328c"          # side colours: reactant and product
DELTA_C, POOL_C, SHARE_C = "#6b7280", "#5402a4", "#f59e0b"
R = 1.5


def dot(x, y, key, r=R, struck=False, ring=None):
    cv.ax.add_patch(Circle((x, y), r, fc=TC[key], ec=ring or "none", lw=1.0 if ring else 0, zorder=4))
    if struck:
        for sgn in (1, -1):
            cv.line([x - r * 1.0, x + r * 1.0], [y - sgn * r * 1.0, y + sgn * r * 1.0], color=INK, lw=.6, zorder=6)


def title(x, y, letter, text):
    cv.text(x, y, letter, size=8.8, weight="bold", ha="left")
    cv.text(x + 4.4, y, text, size=7.2, weight="bold", ha="left")


def bag(cx, cy, keys, label=None, color=G_C, r=8.6, per_row=2, spacing=4.4):
    cv.ax.add_patch(Circle((cx, cy), r, fc="#f3f4f6", ec=RULE, lw=.7, zorder=1))
    n = len(keys)
    rows = -(-n // per_row)
    for k, key in enumerate(keys):
        row, col = divmod(k, per_row)
        in_row = min(per_row, n - row * per_row)
        dot(cx + (col - (in_row - 1) / 2) * spacing, cy + ((rows - 1) / 2 - row) * spacing, key)
    if label:
        cv.text(cx, cy - r - 3.0, label, size=6.4, color=color, weight="bold")


# ------------------------------------------------------------- a  reaction
title(0.5, 92.0, "a", "Reaction")
yG, yH = 76.0, 54.0
cv.text(25, 85.8, "reactant side", size=6.2, color=G_C, weight="bold")
cv.text(25, 63.8, "product side", size=6.2, color=H_C, weight="bold")
RING = {i: TC["Ph"] for i in range(1, 7)}
ACCL = Chem.MolFromSmiles("CC(=O)Cl")
draw_mol(cv, None, (9.5, yG), bond=5.6, mol=ACCL, coords=np.array([[-1.3, -.75], [0.0, 0.0], [0.0, 1.5], [1.3, -.75]]),
         halo={0: TC["CH3"], 1: TC["COCl"], 2: TC["COCl"], 3: TC["COCl"]}, halo_r=1.7, halo_mix=0, fontsize=5.2,
         atom_color={2: "white", 3: "white"})
cv.text(21.5, yG + .8, "+", size=8, color=MUTED)
draw_mol(cv, "Nc1ccccc1", (35.0, yG), bond=5.2, rotate=0, right=0, halo={0: TC["NH2"], **RING}, halo_r=1.55,
         halo_mix=0, fontsize=5.2, atom_color={0: "white"})
draw_mol(cv, "CC(=O)Nc1ccccc1", (17.0, yH), bond=5.2, rotate=0,
         halo={0: TC["CH3"], 1: TC["CON"], 2: TC["CON"], 3: TC["CON"], **{i: TC["Ph"] for i in range(4, 10)}},
         halo_r=1.55, halo_mix=0, fontsize=5.2, atom_color={2: "white", 3: "white"})
cv.text(36.5, yH + .8, "+", size=8, color=MUTED)
ion_label(cv, 43.0, yH + .8, "HCl", size=6.6, halo=TC["HCl"], r=3.8)
cv.arrow((25, 69.5), (25, 65.5), lw=.8, ms=6)

# ------------------------------------------------------------- b  count
cv.arrow((50, yG), (57, yG), lw=.9, ms=7); cv.arrow((50, yH), (57, yH), lw=.9, ms=7)
title(55.5, 92.0, "b", "Count environments")
g_keys = ["COCl", "NH2", "CH3", "Ph"]; h_keys = ["CON", "HCl", "CH3", "Ph"]
bag(70.0, yG, g_keys, "G", G_C); bag(70.0, yH, h_keys, "H", H_C)

# ------------------------------------------------------------- c  two views
title(88.5, 92.0, "c", "Separate change from context")
for y in (yG, yH):
    cv.line([79.0, 87.0], [y, y], color=INK, lw=.8)
cv.line([87.0, 87.0], [yH, yG], color=INK, lw=.8)
cv.arrow((87.0, 65.0), (92.0, 65.0), lw=.9, ms=7)
cv.line([92.0, 92.0], [53.0, 79.0], color=INK, lw=.8)
cv.arrow((92.0, 78.0), (97.0, 78.0), lw=.9, ms=7); cv.arrow((92.0, 54.0), (97.0, 54.0), lw=.9, ms=7)
# change
cv.ax.add_patch(Rectangle((98.0, 81.8), 3.2, 3.2, fc=DELTA_C, ec="none"))
cv.text(103.0, 83.4, "change", size=6.6, weight="bold", ha="left")
gx0 = 108.0
for row_y, keys, side in ((77.0, g_keys, "G"), (71.0, h_keys, "H")):
    cv.text(gx0 - 6.0, row_y, side, size=6.0, color=G_C if side == "G" else H_C, weight="bold")
    for k, key in enumerate(keys):
        dot(gx0 + 4.4 * k, row_y, key, struck=key in ("CH3", "Ph"))
cv.arrow((128.0, 74.0), (133.0, 74.0), lw=.9, ms=7)
for (rx, ry, key, sign) in ((138.0, 77.0, "COCl", "−"), (138.0, 71.0, "NH2", "−"),
                            (150.0, 77.0, "CON", "+"), (150.0, 71.0, "HCl", "+")):
    dot(rx, ry, key, r=2.1)
    cv.text(rx - 4.4, ry, sign, size=9, color=TC[key], weight="bold")
# context
cv.ax.add_patch(Rectangle((98.0, 59.8), 3.2, 3.2, fc=POOL_C, ec="none"))
cv.text(103.0, 61.4, "context", size=6.6, weight="bold", ha="left")
def small_bag(cx, cy, items, r):
    cv.ax.add_patch(Circle((cx, cy), r, fc="#f3f4f6", ec=RULE, lw=.7, zorder=1))
    n = len(items)
    per = 4 if n > 4 else n
    rows_n = -(-n // per)
    for k, (key, ring) in enumerate(items):
        row, col = divmod(k, per)
        in_row = min(per, n - row * per)
        dot(cx + (col - (in_row - 1) / 2) * 3.7, cy + ((rows_n - 1) / 2 - row) * 3.7, key, r=1.25, ring=ring)

cv.text(99.0, 54.4, "U", size=7.4, weight="bold", ha="left")
small_bag(116.0, 52.4, [(k, G_C) for k in g_keys] + [(k, H_C) for k in h_keys], 8.4)
cv.text(116.0, 41.8, "pooled", size=6.0, color=MUTED)
cv.text(131.0, 54.4, "S", size=7.4, weight="bold", ha="left")
small_bag(146.0, 52.4, [("CH3", None), ("Ph", None)], 6.6)
cv.text(146.0, 43.4, "shared", size=6.0, color=MUTED)
cv.rule(38.2)

# ------------------------------------------------------------- d  fixed width
title(0.5, 34.0, "d", "Sketch channels into 2,048 bits")
nb = 64
cw = 1.85
x0 = 29.0
rows = [("Delta", [(DELTA_C, 64)]), ("Pooled", [(POOL_C, 64)]),
        ("Delta + pooled", [(DELTA_C, 32), (POOL_C, 32)]), ("Delta + shared", [(DELTA_C, 32), (SHARE_C, 32)])]
rng = np.random.default_rng(3)
for r_, (name, parts) in enumerate(rows):
    y = 28.0 - 5.0 * r_
    cv.text(x0 - 2.0, y, name, size=6.2, ha="right")
    i = 0
    for col, n in parts:
        for _ in range(n):
            on = rng.random() < .27
            cv.ax.add_patch(Rectangle((x0 + i * cw, y - 2.1), cw, 4.2, fc=col if on else mix(col, .86),
                                      ec="white", lw=.45))
            i += 1
ytop, ybot = 28.0 + 2.8, 28.0 - 15.0 - 2.8
bxr = x0 + 64 * cw + 2.5
cv.line([bxr, bxr + 1.2, bxr + 1.2, bxr], [ytop, ytop, ybot, ybot], color=INK, lw=.7)
cv.text(bxr + 3.0, (ytop + ybot) / 2 + 2.0, "2,048", size=6.2, weight="bold", ha="left")
cv.text(bxr + 3.0, (ytop + ybot) / 2 - 2.0, "bits", size=6.2, weight="bold", ha="left")
legend = ((DELTA_C, "change channel"), (POOL_C, "pooled context"), (SHARE_C, "shared context"))
for k, (col, text) in enumerate(legend):
    lx = 64.0 + [0, 29, 56][k]
    cv.ax.add_patch(Rectangle((lx, 32.4), 3.2, 3.2, fc=col, ec="none"))
    cv.text(lx + 4.6, 34.0, text, size=6.0, ha="left")
cv.save("main/synrfp_overview.pdf")
