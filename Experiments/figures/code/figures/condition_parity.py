"""SI figure: held-out against measured yields on the deoxyfluorination screen for D and D+U.

a, b  all 720 held-out predictions, with the six alcohols whose best-of-three yield differs marked. A ring
      marks the condition ranked first for each of them.
c     those alcohols, with the predicted and measured yield of the condition ranked first.

Reads the saved held-out predictions from the condition-ranking study.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code/schematics"), str(ROOT / "code/studies/condition_ranking")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from style import schwaller_style as style  # noqa: E402
from common import MMAxes, draw_mol, mol_coords  # noqa: E402
from condition_ranking_plot import (  # noqa: E402
    BASES, CHANGED_NAMES, FLUORIDES, FLUORIDE_ORDER, ranked_conditions,
)

style.apply_style(7)
data = pd.read_csv(ROOT / "data/condition_ranking/predictions.csv")
if len(data) != 720:
    raise ValueError("Expected 36 alcohols under 20 conditions")
METHODS = (("delta2048", "D (2,048)"), ("delta_pooled", "D+U"))
MARKS = (("o", "#d1332e"), ("s", "#e08a00"), ("^", "#1d4ed8"), ("v", "#0f766e"), ("D", "#a21caf"),
         ("P", "#8c6d46"))
wide = pd.concat({m: data.groupby("substrate").apply(lambda p, m=m: ranked_conditions(p, m).head(3)["yield"].max(),
                                                     include_groups=False) for m, _ in METHODS}, axis=1)
changed = wide[wide.delta2048 != wide.delta_pooled]
if set(changed.index) != set(CHANGED_NAMES):
    raise ValueError("The set of changed alcohols differs from the named set")
order = (changed.delta_pooled - changed.delta2048).sort_values(ascending=False).index
first = {(k, m): ranked_conditions(data[data.substrate == k], m).iloc[0] for k in order for m, _ in METHODS}
short = dict(FLUORIDE_ORDER)

W, H = 160.0, 144.0
fig = plt.figure(figsize=(W / 25.4, H / 25.4))


def mm(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


for letter, (column, name), x0 in zip("ab", METHODS, (13, 91)):
    ax = mm(x0, 79, 64, 57)
    error = data[column] - data["yield"]
    r2 = 1 - (error**2).sum() / ((data["yield"] - data["yield"].mean())**2).sum()
    ax.plot([-10, 110], [-10, 110], color=style.TEXT, lw=.6, ls=(0, (3, 3)), zorder=1)
    rest = ~data.substrate.isin(order)
    ax.scatter(data[column][rest], data["yield"][rest], s=5, color="#9ca3af", alpha=.45, linewidths=0, zorder=2)
    for key, (marker, color) in zip(order, MARKS):
        part = data[data.substrate == key]
        ax.scatter(part[column], part["yield"], s=11, marker=marker, color=color, alpha=.8, linewidths=0, zorder=3)
        top = first[key, column]
        ax.scatter([top[column]], [top["yield"]], s=55, facecolors="none", edgecolors=color, linewidths=1.0, zorder=4)
    ax.text(.03, .97, f"$R^2$ = {r2:.2f}\nRMSE = {np.sqrt((error**2).mean()):.1f}", transform=ax.transAxes,
            va="top", fontsize=6.4)
    ax.set(xlim=(-8, 108), ylim=(-5, 108), xticks=(0, 25, 50, 75, 100), yticks=(0, 25, 50, 75, 100),
           xlabel="Held-out prediction (% yield)")
    if letter == "a":
        ax.set_ylabel("Measured yield (%)", labelpad=1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text((x0 - 12) / W, 141 / H, letter, fontsize=9, fontweight="bold", va="center")
    fig.text((x0 - 7) / W, 141 / H, name, fontsize=7, fontweight="bold", va="center")

fig.text(1 / W, 69 / H, "c", fontsize=9, fontweight="bold", va="center")
fig.text(6 / W, 69 / H, "Condition ranked first: predicted and measured yield", fontsize=7, fontweight="bold",
         va="center")
cw, ch = 53.0, 32.5
for k, (key, (marker, color)) in enumerate(zip(order, MARKS)):
    x0, y0 = .5 + cw * (k % 3), 33.0 - ch * (k // 3)
    cv = MMAxes(mm(x0, y0, cw - 1.0, ch - 1.0))
    cv.ax.plot([2.6], [cv.h - 1.6], marker=marker, color=color, ms=4.2, ls="")
    cv.text(4.8, cv.h - 1.6, CHANGED_NAMES[key].replace("\n", " "), size=5.8, color=style.TEXT, ha="left",
            weight="bold")
    mol, xy = mol_coords(key, None, False)
    xy = xy - xy.mean(axis=0)
    _, _, axes = np.linalg.svd(xy, full_matrices=False)
    xy = xy @ axes.T
    span = np.ptp(xy, axis=0) / 1.5
    upper, lower = cv.h - 3.4, 11.0
    bond = min(4.4, (cv.w - 6.0) / max(span[0], .1), (upper - lower - 2.0) / max(span[1], .1))
    middle = (xy.max(axis=0) + xy.min(axis=0)) / 2
    draw_mol(cv, key, (cv.w / 2, (upper + lower) / 2), bond=bond, lw=.7, fontsize=min(6.0, 1.6 + bond * 1.1),
             color=style.TEXT, label_scale=min(.5, bond * .12), coords=xy - middle, mol=mol, thesis_colors=True)
    for (column, name), y in zip(METHODS, (7.4, 2.4)):
        top = first[key, column]
        condition = f"{BASES[top.base]} + {short[FLUORIDES[top.fluoride]]}"
        cv.text(2.0, y + 1.1, f"{name.split()[0]}: {condition}", size=5.6, color=style.TEXT, ha="left", weight="bold")
        cv.text(2.0, y - 1.3, f"predicted {top[column]:.0f}%, measured {top['yield']:.0f}%", size=5.6,
                color=style.TEXT, ha="left")

low, high = data[[m for m, _ in METHODS]].min().min(), data[[m for m, _ in METHODS]].max().max()
if low < -8 or high > 108:
    raise ValueError("Predictions fall outside the axis")
fig.savefig(ROOT / "figures/si/condition_parity.pdf", metadata={"CreationDate": None, "ModDate": None})
print("wrote figures/si/condition_parity.pdf")
