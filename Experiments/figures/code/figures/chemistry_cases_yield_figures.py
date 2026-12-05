"""SI figures from SynRFP request 75: matched yield pairs (Case D) and alcohol rankings (Case E)."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
from style import schwaller_style as style  # noqa: E402
from common import MMAxes, draw_mol  # noqa: E402

ROOT = HERE.parents[1]
style.apply_style(7)

# ------------------------------------------------------------------ Case D
d = pd.read_csv(ROOT / "data/chemistry_cases/case_d.csv")
rows = []
for (cls, rid), g in d.groupby(["class", "recipe_id"]):
    if len(g) != 2:
        continue
    g = g.sort_values("sample_id")
    rows.append(dict(cls=cls, measured=g.measured_yield.iloc[1] - g.measured_yield.iloc[0],
                     pooled=g.pred_pooled_arm.iloc[1] - g.pred_pooled_arm.iloc[0],
                     zero=g.pred_zero_gap_arm.iloc[1] - g.pred_zero_gap_arm.iloc[0]))
diff = pd.DataFrame(rows)

# Representative pair of held-out aryl halides per class (most frequent pair).
pair_of = {}
for cls, g in d.groupby("class"):
    p = g.groupby("recipe_id").aryl_halide.apply(lambda x: tuple(sorted(set(x))))
    p = p[p.map(len) == 2]
    pair_of[cls] = p.value_counts().index[0]

GREY, POOL = style.GREY, style.PRIMARY
W, H = 176.0, 66.0
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
cv = MMAxes(fig.add_axes([0, 0, 1, 1]))
cv.ax.set_axis_off()
order = ["aryl chlorides", "aryl bromides", "aryl iodides"]
x0s = [16.0, 58.0, 100.0]
pw, ph, py = 34.0, 34.0, 9.0
stats = {}
for x0, cls, letter in zip(x0s, order, "abc"):
    cv.text(x0 - 10, H - 3.5, letter, size=8, weight="bold", ha="left")
    cv.text(x0 + pw / 2, H - 3.5, cls.replace("aryl ", "Aryl "), size=6.6, weight="bold")
    a1, a2 = pair_of[cls]
    for smi, xc in ((a1, x0 + pw * .2), (a2, x0 + pw * .8)):
        draw_mol(cv, smi, (xc, H - 12.5), bond=3.6, lw=.7, fontsize=5.2, label_scale=.48, thesis_colors=True)
    cv.text(x0 + pw / 2, H - 12.5, "vs", size=5.6, color=style.MUTED)
    ax = fig.add_axes([x0 / W, py / H, pw / W, ph / H])
    g = diff[diff.cls == cls]
    lim = np.ceil(max(abs(g.measured).max(), abs(g.pooled).max(), 1) / 10) * 10
    ax.axhline(0, color="#d9dde2", lw=.5, zorder=0); ax.axvline(0, color="#d9dde2", lw=.5, zorder=0)
    ax.plot([-lim, lim], [-lim, lim], color=style.TEXT, lw=.5, ls=(0, (3, 3)), zorder=1)
    ax.scatter(g.measured, g.zero, s=2.5, color=GREY, alpha=.45, linewidths=0, zorder=2)
    ax.scatter(g.measured, g.pooled, s=2.5, color=POOL, alpha=.5, linewidths=0, zorder=3)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="Measured difference (pp)")
    ax.set_aspect("equal")
    if letter == "a":
        ax.set_ylabel("Predicted difference (pp)")
    stats[cls] = (np.sqrt(((g.pooled - g.measured) ** 2).mean()), np.sqrt(((g.zero - g.measured) ** 2).mean()))

# d: absolute error of the predicted difference for each matched recipe, both arms
x0 = 146.0
cv.text(x0 - 10, H - 3.5, "d", size=8, weight="bold", ha="left")
cv.text(x0 + 13, H - 3.5, "Error of the difference", size=6.6, weight="bold")
ax = fig.add_axes([x0 / W, py / H, 28 / W, ph / H])
xs, samples, colors = [], [], []
for k, cls in enumerate(order):
    g = diff[diff.cls == cls]
    for dx, arm, c in ((-.2, "zero", GREY), (.2, "pooled", POOL)):
        xs.append(k + dx); samples.append((g[arm] - g.measured).abs().to_numpy()); colors.append(c)
style.violin_box(ax, xs, samples, colors, width=.38, box_width=.13, dot_size=0)
ax.set(xticks=range(3), xticklabels=["Cl", "Br", "I"], xlim=(-.6, 2.6), ylabel="Absolute error (pp)")
ax.set_ylim(bottom=0)
ax.tick_params(axis="x", length=0)
ax.spines[["top", "right"]].set_visible(False)
# legend in the structure strip of panel d
for j, (txt, c) in enumerate((("zero-gap delta", GREY), ("pooled context", POOL))):
    yy = H - 10.5 - j * 5
    cv.ax.add_patch(plt.Rectangle((x0 + .2, yy - 1.1), 2.4, 2.2, fc=c, alpha=.6, ec="none"))
    cv.text(x0 + 3.6, yy, txt, size=6.0, ha="left")
fig.savefig(ROOT / "figures/si/chemistry_yield.pdf", metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)

print({k: tuple(round(x, 1) for x in v) for k, v in stats.items()})
