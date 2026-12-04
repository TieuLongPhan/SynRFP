"""Show the count channels and four bit allocations for the reaction in Fig. 1."""
from common import *

TC = {"COCl": "#db5b68", "NH2": "#1b9aa6", "CH3": "#8cc084", "Ph": "#59616d", "CON": "#c9a227", "HCl": "#8e6bbf"}
NAME = {"COCl": "C(=O)Cl", "NH2": "NH$_2$", "CH3": "CH$_3$", "Ph": "phenyl", "CON": "C(=O)N", "HCl": "HCl"}
G_C, H_C = "#374c80", "#a3328c"
DELTA_C, POOL_C, SHARE_C = "#6b7280", "#5402a4", "#f59e0b"
W, H = 176.0, 167.5
UP_A, UP_B = -7.0, -4.0                      # vertical offsets of panel a and the upper half of b
cv = Canvas(W, H, y0=-53.8)
R = 1.9


def dot(x, y, key, struck=False, ring=None, faint=False, r=R):
    cv.ax.add_patch(Circle((x, y), r, fc=mix(TC[key], .5) if faint else TC[key], ec=ring or "none",
                           lw=1.1 if ring else 0, zorder=4))
    if struck:
        for sgn in (1, -1):
            cv.line([x - r, x + r], [y - sgn * r, y + sgn * r], color=MUTED, lw=.5, zorder=6)


def bag(cx, cy, items, r=11.5, per_row=4, spacing=5.4):
    cv.ax.add_patch(Circle((cx, cy), r, fc="#f3f4f6", ec=RULE, lw=.7, zorder=1))
    n = len(items)
    rows = -(-n // per_row)
    for k, (key, opt) in enumerate(items):
        row, col = divmod(k, per_row)
        in_row = min(per_row, n - row * per_row)
        x = cx + (col - (in_row - 1) / 2) * spacing
        y = cy + ((rows - 1) / 2 - row) * spacing
        if opt.get("sign"):
            cv.ax.add_patch(Circle((x, y), 2.6, fc=TC[key], ec="none", zorder=4))
            cv.text(x, y - .1, opt["sign"], size=9.0, weight="bold", color="white", zorder=6)
        else:
            dot(x, y, key, struck=opt.get("struck", False), ring=opt.get("ring"), faint=opt.get("faint", False))


def title(x, y, letter, text):
    cv.text(x, y, letter, size=9.7, weight="bold", ha="left")
    cv.text(x + 4.4, y, text, size=8.1, weight="bold", ha="left")


G = ["COCl", "NH2", "CH3", "Ph"]
Hh = ["CON", "HCl", "CH3", "Ph"]
# ------------------------------------------------------------------ a: the reaction
title(0.5, 172.0 + UP_A, "a", "Reaction")
cv.text(40, 166.0 + UP_A, r"reactants  $\mathit{G}$", size=7.3, color=G_C, weight="bold")
cv.text(134, 166.0 + UP_A, r"products  $\mathit{H}$", size=7.3, color=H_C, weight="bold")
RING = {i: TC["Ph"] for i in range(1, 7)}
draw_mol(cv, "CC(=O)Cl", (18.0, 154.0 + UP_A), bond=8.2, rotate=0, right=3,
         halo={0: TC["CH3"], 1: TC["COCl"], 2: TC["COCl"], 3: TC["COCl"]}, halo_r=2.2, halo_mix=0, fontsize=7.0,
         atom_color={2: "white", 3: "white"})
cv.text(36.0, 154.8 + UP_A, "+", size=10, color=MUTED)
draw_mol(cv, "Nc1ccccc1", (56.0, 154.0 + UP_A), bond=8.2, rotate=0, right=0, halo={0: TC["NH2"], **RING}, halo_r=2.2,
         halo_mix=0, fontsize=7.0, atom_color={0: "white"})
cv.arrow((76, 154.5 + UP_A), (94, 154.5 + UP_A), lw=1.0, ms=9)
draw_mol(cv, "CC(=O)Nc1ccccc1", (120.0, 154.0 + UP_A), bond=8.2, rotate=0,
         halo={0: TC["CH3"], 1: TC["CON"], 2: TC["CON"], 3: TC["CON"], **{i: TC["Ph"] for i in range(4, 10)}},
         halo_r=2.2, halo_mix=0, fontsize=7.0, atom_color={2: "white", 3: "white"})
cv.text(150.0, 154.8 + UP_A, "+", size=10, color=MUTED)
ion_label(cv, 161.0, 154.8 + UP_A, "HCl", size=7.6, halo=TC["HCl"], r=4.6)
cv.rule(145.0 + UP_A)

# ------------------------------------------------------------------ b: bags and channels
title(0.5, 141.0 + UP_A, "b", r"Counts $\mathit{C_G}$ and $\mathit{C_H}$ combine into $\mathit{D}$, $\mathit{U}$ and $\mathit{S}$")
SX = {"D": 36.0, "U": 88.0, "S": 140.0}
for k, key in enumerate(("COCl", "NH2", "CH3", "Ph", "CON", "HCl")):          # key to the token colors
    y = 132.0 + UP_B - 5.6 * k
    cv.ax.add_patch(Circle((7.0, y), 2.0, fc=TC[key], ec="none"))
    cv.text(11.5, y, NAME[key], size=7.5, ha="left")
bag(62.0, 123.0 + UP_B, [(k, {}) for k in G], r=11.0, per_row=2, spacing=6.2)
bag(114.0, 123.0 + UP_B, [(k, {}) for k in Hh], r=11.0, per_row=2, spacing=6.2)
cv.text(62.0, 108.5 + UP_B, r"Reactant counts  $\mathit{C_G}$", size=7.5, color=G_C, weight="bold")
cv.text(114.0, 108.5 + UP_B, r"Product counts  $\mathit{C_H}$", size=7.5, color=H_C, weight="bold")
for x in SX.values():
    cv.arrow((88.0 + (x - 88.0) * .12, 108.0 + UP_B), (x, 97.0), lw=.8, ms=6)
S_ = {"struck": True, "faint": True}
d_items = [("COCl", {"sign": "−"}), ("NH2", {"sign": "−"}), ("CH3", S_), ("Ph", S_),
           ("CON", {"sign": "+"}), ("HCl", {"sign": "+"}), ("CH3", S_), ("Ph", S_)]
u_items = [(k, {"ring": G_C}) for k in G] + [(k, {"ring": H_C}) for k in Hh]
for key, items, per in (("D", d_items, 4), ("U", u_items, 4), ("S", [("CH3", {}), ("Ph", {})], 2)):
    bag(SX[key], 84.0, items, r=11.5, per_row=per, spacing=5.4)
for key, label, color in (
    ("D", r"$\mathit{D} = \mathit{C_H} - \mathit{C_G}$", DELTA_C),
    ("U", r"$\mathit{U} = \mathit{C_G} + \mathit{C_H}$", POOL_C),
    ("S", r"$\mathit{S} = \min(\mathit{C_G}, \mathit{C_H})$", SHARE_C),
):
    cv.text(SX[key], 67.0, label, size=8.4, color=color, weight="bold")
cv.rule(62.0)

# ------------------------------------------------------------------ c: bit budget
cv.rule(0.0)
title(0.5, -4.0, "d", "Bit allocation (2,048 bits)")
nb, cw, x0 = 64, 1.7, 30.0
# Illustrative parity positions. Reducing the full-width positions modulo 32
# gives the positions in a half-width block.
D_BITS = {"COCl": 3, "NH2": 11, "CON": 51, "HCl": 60}
U_BITS = {"COCl": 2, "NH2": 8, "CH3": 13, "Ph": 50, "CON": 56, "HCl": 62}
S_BITS = {"CH3": 6, "Ph": 22}
rows = (
    (("D", DELTA_C, 64, D_BITS),),
    (("U", POOL_C, 64, U_BITS),),
    (("D", DELTA_C, 32, D_BITS), ("U", POOL_C, 32, U_BITS)),
    (("D", DELTA_C, 32, D_BITS), ("S", SHARE_C, 32, S_BITS)),
)
for j, parts in enumerate(rows):
    y = -17.0 - 11.0 * j
    cw_chip = 6.0
    i = 0
    for q, (label, color, n, bits) in enumerate(parts):
        left = x0 - 3.0 - cw_chip * (len(parts) - q)
        cv.ax.add_patch(Rectangle((left, y - 3.3), cw_chip, 6.6, fc=color, ec="white", lw=.8))
        cv.text(left + cw_chip / 2, y, label, size=7.6, color="white", weight="bold")
        positions = {key: pos % n for key, pos in bits.items()}
        on = set(positions.values())
        for c in range(n):
            lit = c in on
            cv.ax.add_patch(Rectangle((x0 + i * cw, y - 3.3), cw, 6.6, fc=color if lit else mix(color, .86),
                                      ec="white", lw=.4))
            i += 1
        for key, pos in positions.items():
            xx = x0 + (i - n + pos + .5) * cw
            cv.line([xx, xx], [y + 3.3, y + 5.3], color=TC[key], lw=.7)
            cv.ax.add_patch(Circle((xx, y + 6.4), 1.7, fc=TC[key], ec="none"))
    note = "2,048 bits" if len(parts) == 1 else "1,024 bits each"
    cv.text(x0 + nb * cw + 3.0, y, note, size=6.9, ha="left", color=MUTED)

# ------------------------------------------------------------------ c: signed counts against the set difference
from collections import Counter
title(0.5, 58.0, "c", "Signed counts against the set difference")
ORDER = ("COCl", "NH2", "CH3", "Ph", "CON", "HCl")
XD = {"G": 58.0, "H": 84.0, "D": 118.0, "SET": 154.0}
SET_C = "#0f766e"


def mini_bag(cx, cy, dots, r=7.6, per_row=4, spacing=3.7, rd=1.45):
    cv.ax.add_patch(Circle((cx, cy), r, fc="#f3f4f6", ec=RULE, lw=.6, zorder=1))
    n = len(dots)
    nrows = -(-n // per_row)
    for k, (key, sign, crossed) in enumerate(dots):
        row, col = divmod(k, per_row)
        in_row = min(per_row, n - row * per_row)
        x = cx + (col - (in_row - 1) / 2) * spacing
        y = cy + ((nrows - 1) / 2 - row) * spacing
        if sign:
            cv.ax.add_patch(Circle((x, y), 1.7, fc=TC[key], ec="none", zorder=4))
            cv.text(x, y - .1, sign, size=6.4, weight="bold", color="white", zorder=6)
        else:
            cv.ax.add_patch(Circle((x, y), rd, fc=mix(TC[key], .55) if crossed else TC[key], ec="none", zorder=4))
            if crossed:
                for sg in (1, -1):
                    cv.line([x - rd, x + rd], [y - sg * rd, y + sg * rd], color=MUTED, lw=.45, zorder=6)


cv.text(XD["G"], 53.5, r"$\mathit{C_G}$", size=7.8, color=G_C)
cv.text(XD["H"], 53.5, r"$\mathit{C_H}$", size=7.8, color=H_C)
cv.text(XD["D"], 53.5, r"Signed counts $\mathit{D}$", size=7.8, color=DELTA_C)
cv.text(XD["SET"], 53.5, "Set difference", size=7.2, color=SET_C)
G0 = Counter(COCl=1, NH2=1, CH3=1, Ph=1)
H0 = Counter(CON=1, HCl=1, CH3=1, Ph=1)
ACCL = Counter(COCl=1, CH3=1)                         # acetyl chloride written on both sides
expand = lambda c: [k for k in ORDER for _ in range(c[k])]
for y, label, g, h, show_lost in ((44.0, "Acetyl chloride on both sides", G0 + ACCL, H0 + ACCL, True),
                                  (26.5, "Acylation", G0, H0, False),
                                  (9.0, "Reverse", H0, G0, False)):
    cv.text(4.0, y, label, size=7.0, ha="left")
    mini_bag(XD["G"], y, [(k, None, False) for k in expand(g)])
    mini_bag(XD["H"], y, [(k, None, False) for k in expand(h)])
    cv.arrow((XD["H"] + 9, y), (XD["D"] - 10, y), color=MUTED, lw=.6, ms=5)
    d = {k: h[k] - g[k] for k in ORDER}
    mini_bag(XD["D"], y, [(k, "+" if d[k] > 0 else "−", False) for k in ORDER for _ in range(abs(d[k]))],
             per_row=2, spacing=3.9)
    lost = [(k, None, True) for k in ORDER if show_lost and d[k] and g[k] > 0 and h[k] > 0]
    kept = [(k, None, False) for k in ORDER if (g[k] > 0) != (h[k] > 0)]
    mini_bag(XD["SET"], y, lost + kept, per_row=2, spacing=3.9)
for y, d_rel, s_rel in ((35.25, "=", r"$\neq$"), (17.75, r"$\neq$", "=")):
    cv.text(XD["D"] + 10.5, y, d_rel, size=9.5, color=MUTED)
    cv.text(XD["SET"] + 10.5, y, s_rel, size=9.5, color=MUTED)
cv.save("si/si_combination.pdf")
