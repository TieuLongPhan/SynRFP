"""SI figure: keys and weights from U, the three sketches, and the width split behind D+U and D+S."""
import hashlib
import math
import numpy as np
import matplotlib.pyplot as plt
from common import *

TC = {"COCl": "#db5b68", "NH2": "#1b9aa6", "CH3": "#8cc084", "Ph": "#59616d", "CON": "#c9a227", "HCl": "#8e6bbf"}
NAME = {"COCl": "C(=O)Cl", "NH2": "NH$_2$", "CH3": "CH$_3$", "Ph": "phenyl", "CON": "C(=O)N", "HCl": "HCl"}
G_C, H_C, POOL_C, DELTA_C = "#374c80", "#a3328c", "#5402a4", "#6b7280"
KEYS = ["COCl", "NH2", "CH3", "Ph", "CON", "HCl"]
WT = {"COCl": 1, "NH2": 1, "CH3": 2, "Ph": 2, "CON": 1, "HCl": 1}          # U = C_G + C_H for the acylation
W, H = 176.0, 112.0
cv = Canvas(W, H, y0=-39.0)


def dot(x, y, key, r=1.9):
    cv.ax.add_patch(Circle((x, y), r, fc=TC[key], ec="none", zorder=4))


def title(x, y, letter, text):
    cv.text(x, y, letter, size=8.8, weight="bold", ha="left")
    cv.text(x + 4.4, y, text, size=8.0, weight="bold", ha="left")


def hval(key, seed, mod):
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), 16) % mod


def cells(x0, y, bits, cw, on_color=INK, off="white", hgt=5.6, labels=True, edge=MUTED):
    for i, b in enumerate(bits):
        cv.ax.add_patch(Rectangle((x0 + i * cw, y - hgt / 2), cw, hgt, fc=on_color if b else off, ec=edge,
                                  lw=.45, zorder=3))
        if labels:
            cv.text(x0 + i * cw + cw / 2, y, str(b), size=6.2, color="white" if b else MUTED, zorder=4)


def one_hot_blocks(x0, y, keys, slots, cw=3.2):
    """One four-bit block per sample with a single bit set; a colour bar marks the sampled key."""
    for g, (key, s) in enumerate(zip(keys, slots)):
        cells(x0 + 4 * g * cw, y, [int(i == s) for i in range(4)], cw, labels=False)
        cv.ax.add_patch(Rectangle((x0 + 4 * g * cw + .3, y - 4.6), 4 * cw - .6, 1.2, fc=TC[key], ec="none", zorder=3))


# ------------------------------------------------------------------ a: keys and weights
title(0.5, 108.0, "a", r"Keys and weights of the pooled channel $\mathit{U}$")
cv.ax.add_patch(Circle((16.0, 92.0), 9.4, fc="#f3f4f6", ec=RULE, lw=.7))
items = [(k, ring) for ring, ks in ((G_C, ["COCl", "NH2", "CH3", "Ph"]), (H_C, ["CON", "HCl", "CH3", "Ph"])) for k in ks]
for n, (k, ring) in enumerate(items):
    r_, c_ = divmod(n, 4)
    cv.ax.add_patch(Circle((16.0 + (c_ - 1.5) * 4.6, 92.0 + (.5 - r_) * 4.6), 1.7, fc=TC[k], ec=ring, lw=1.0, zorder=4))
cv.arrow((28, 92), (40, 92), lw=.9, ms=8)
for j, key in enumerate(KEYS):
    x0 = 50.0 + j * 21.5
    dot(x0, 97.0, key, r=2.3)
    cv.text(x0, 91.5, NAME[key], size=6.8)
    cv.text(x0, 85.5, f"w = {WT[key]}", size=6.6, color=MUTED)
cv.rule(79.0)

# ------------------------------------------------------------------ b: parity
title(0.5, 75.0, "b", "Parity folding")
B, CWB, bx0 = 8, 6.2, 3.0
for seed in range(1, 40000):
    pos = {k: hval(k, seed, B) for k in KEYS}
    if len(set(pos.values())) == len(KEYS) - 1:
        break
count = [sum(1 for p in pos.values() if p == i) for i in range(B)]
stack = {}
for k in KEYS:
    p = pos[k]
    n = stack.get(p, 0)
    stack[p] = n + 1
    xk = bx0 + p * CWB + CWB / 2
    yk = 62.0 - 6.0 * n
    dot(xk, yk, k, r=2.0)
    cv.line([xk, xk], [yk - 2.2, 29.0], color=TC[k], lw=.7)
cells(bx0, 25.0, [c % 2 for c in count], CWB)
cv.line([57.0, 57.0], [13, 77], color=RULE, lw=.5)

# ------------------------------------------------------------------ c: MinHash
title(60.0, 75.0, "c", "MinHash")
rng = np.random.default_rng(11)
vals = rng.permutation(np.arange(1, 41))[:24].reshape(6, 4)
x0, y0 = 62.0, 62.0
mins = vals.argmin(axis=0)
for j in range(4):
    cv.text(x0 + 11.5 + 8.2 * j, y0 + 4.6, f"H$_{j + 1}$", size=6.6, color=MUTED)
for i, key in enumerate(KEYS):
    y = y0 - 4.6 * i
    dot(x0 + 3.0, y, key, r=1.6)
    for j in range(4):
        is_min = mins[j] == i
        cv.ax.add_patch(Rectangle((x0 + 7.5 + 8.2 * j, y - 2.2), 8.0, 4.4,
                                  fc=mix(TC[key], .55) if is_min else "white", ec=RULE, lw=.45))
        if is_min:
            cv.text(x0 + 11.5 + 8.2 * j, y, str(int(vals[i, j])), size=6.2, weight="bold")
kept = [KEYS[m] for m in mins]
one_hot_blocks(62.5, 25.0, kept, [hval(f"{k}:min{j}", 7, 4) for j, k in enumerate(kept)])
cv.line([117.0, 117.0], [13, 77], color=RULE, lw=.5)


# ------------------------------------------------------------------ d: consistent weighted sampling
def icws(weights, k, seed):
    out = []
    rg = np.random.default_rng(seed)
    n = len(weights)
    R = rg.gamma(2.0, 1.0, size=(k, n)); C = rg.gamma(2.0, 1.0, size=(k, n)); Bt = rg.uniform(0, 1, size=(k, n))
    for s in range(k):
        best = None
        for i, w in enumerate(weights):
            t = math.floor(math.log(w) / R[s, i] + Bt[s, i])
            y = math.exp(R[s, i] * (t - Bt[s, i]))
            a = C[s, i] / (y * math.exp(R[s, i]))
            if best is None or a < best[0]:
                best = (a, i, t)
        out.append((best[1], best[2]))
    return out


title(120.0, 75.0, "d", "Weighted sampling")
picks = icws([WT[k] for k in KEYS], 4, seed=5)
bar_x, bar_w, total = 123.0, 49.6, sum(WT.values())
seg, x = {}, bar_x
for k in KEYS:
    wd = bar_w * WT[k] / total
    seg[k] = (x, x + wd)
    cv.ax.add_patch(Rectangle((x, 46.0), wd, 7.0, fc=TC[k], ec="white", lw=.8))
    x += wd
used = {}
for s, (i, t) in enumerate(picks):
    key = KEYS[i]
    n = used.get(key, 0)
    used[key] = n + 1
    a, b = seg[key]
    xm = a + (b - a) * (.5 if WT[key] < 2 else (.3 + .4 * n))
    cv.ax.add_patch(plt.Polygon([[xm - 1.8, 57.0], [xm + 1.8, 57.0], [xm, 54.0]], fc=INK, ec="none", zorder=5))
    cv.text(xm, 59.6, str(s + 1), size=6.4, weight="bold")
chosen = [KEYS[i] for i, _ in picks]
one_hot_blocks(123.5, 25.0, chosen, [hval(f"{KEYS[i]}:w{t}", 7, 4) for i, t in picks])
cv.rule(11.0)

# ------------------------------------------------------------------ e: width split
title(0.5, 7.0, "e", "Half the bits for the delta, half for context")
DKEYS = ["-COCl", "-NH2", "+CON", "+HCl"]
DCOL = {"-COCl": TC["COCl"], "-NH2": TC["NH2"], "+CON": TC["CON"], "+HCl": TC["HCl"]}
for seed in range(1, 40000):                       # distinct at 2B, one pair shares a bit at B
    p2 = {k: hval(k, seed, 2 * B) for k in DKEYS}
    if len(set(p2.values())) == 4 and len({v % B for v in p2.values()}) == 3:
        break
X = [0] * (2 * B)
for v in p2.values():
    X[v] ^= 1
Z = [X[j] ^ X[j + B] for j in range(B)]
U8 = [0] * B
for k in KEYS:
    U8[hval("U" + k, 3, B)] ^= 1
ex, ecw = 38.0, 6.6


def keyed_row(y, positions, bits, color):
    """Delta keys as dots with stems to their bit, as in panel b; keys on the same bit are stacked."""
    stack = {}
    for k, pos in positions.items():
        n = stack.get(pos, 0)
        stack[pos] = n + 1
        xk = ex + pos * ecw + ecw / 2
        yk = y + 7.5 + 4.8 * n
        cv.ax.add_patch(Circle((xk, yk), 2.0, fc=DCOL[k], ec="none", zorder=4))
        cv.text(xk, yk - .1, k[0].replace("-", "−"), size=7, weight="bold", color="white", zorder=6)
        cv.line([xk, xk], [yk - 2.1, y + 2.8], color=DCOL[k], lw=.6)
    cells(ex, y, bits, ecw, on_color=color, labels=False)


cv.text(ex - 3, -7.0, r"$\mathit{D}$ alone, 2$\mathit{B}$ bits", size=7.0, ha="right")
keyed_row(-7.0, p2, X, DELTA_C)
cv.text(ex - 3, -30.0, r"$\mathit{D}+\mathit{U}$, $\mathit{B}$ + $\mathit{B}$ bits", size=7.0, ha="right")
keyed_row(-30.0, {k: v % B for k, v in p2.items()}, Z, DELTA_C)
cells(ex + B * ecw, -30.0, U8, ecw, on_color=POOL_C, off=mix(POOL_C, .88), labels=False)
cv.text(ex + B * ecw / 2, -35.6, r"delta", size=6.6, color=MUTED)
cv.text(ex + 1.5 * B * ecw, -35.6, r"pooled context", size=6.6, color=POOL_C)
cv.save("si/si_sketching.pdf")
