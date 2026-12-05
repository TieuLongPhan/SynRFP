"""SI S7.3: yield R2 against the other fingerprints on the same split, per panel (figure and table).

a reads data/benchmark_refresh/source_data/yield_eval_cells.csv (one R2 per method and split). b,c give
the pooled MAE by quintile of the maximum Tanimoto similarity of each test reaction to the fit-train rows
(request 92, common DRFP space, data/yield_ood; the default D+U from request 105, CPU refits,
data/yield_default), error bars the SD over splits. Writes figures/si/benchmark/yield_paired.pdf.
"""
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
from refresh_figures import bar_color  # noqa: E402

ROOT = HERE.parents[1]
cells = pd.read_csv(ROOT / "data/benchmark_refresh/source_data/yield_eval_cells.csv")
r2 = cells.pivot_table(index=["protocol", "split"], columns="method", values="r2")
PANELS = [  # random splits first, then splits that hold out reactions unlike the training set
    ("bh_random", "Classic BH\nrandom"), ("suzuki_random", "Suzuki\nrandom"),
    ("bh_published_ood", "Classic BH\nholdouts"), ("ncs_cluster_ood", "Expanded BH\ncluster holdouts"),
    ("uspto_patent_publication_duplicate_connected", "USPTO\ngrouped"),
]
OTHERS = ["drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm"]

NAMES = {"drfp": "DRFP", "crxnfp": "cRXNFP", "rdkit_diff": "RDKit diff.", "rdkit_struct": "RDKit struct.",
         "rxnfp_mlm": "RXNFP-MLM"}
rows = []
for key, label in PANELS:
    g = r2.loc[key]
    best = g[OTHERS].max(axis=1)
    rows.append({"panel": label.replace("\n", " "), "n": len(g),
                 **{o: int((g.synrfp_optimal > g[o]).sum()) for o in OTHERS},
                 "best": int((g.synrfp_optimal > best).sum()),
                 "gain": (g.synrfp_optimal - best).mean(), "gain_sd": (g.synrfp_optimal - best).std(ddof=1),
                 "std_gain": (g.synrfp_default - best).mean(), "std_gain_sd": (g.synrfp_default - best).std(ddof=1)})
tab = pd.DataFrame(rows)

style.apply_style(7)
H = 90
fig = plt.figure(figsize=(176 / 25.4, H / 25.4))
ax = fig.add_axes([.065, 55.5 / H, .93, 24.5 / H])
low = [fig.add_axes([x, 10 / H, .43, 31 / H]) for x in (.065, .565)]
pos, samples, colors, ticks, wins = [], [], [], [], []
for k, (key, _) in enumerate(PANELS):
    g = r2.loc[key]
    best = g[OTHERS].max(axis=1)
    for dx, m, lab in ((-.22, "synrfp_default", "Default"), (.22, "synrfp_optimal", "Selected")):
        diff = (g[m] - best).to_numpy()
        pos.append(k + dx); samples.append(diff); colors.append(bar_color(m)); ticks.append(lab)
        wins.append((k + dx, int((diff > 0).sum()), len(diff)))
style.violin_box(ax, pos, samples, colors, width=.38, box_width=.13, dot_size=8)
ax.axhline(0, color=style.TEXT, lw=.6, ls=(0, (3, 3)), zorder=0)
ax.axvline(1.5, color="#c9ced4", lw=.7, zorder=0)
ax.set_xticks(range(len(PANELS))); ax.set_xticklabels([p[1].replace("\n", " ") for p in PANELS], fontsize=6.5)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("ΔR² vs best other", fontsize=6.5)
for (x, w, n), c, m in zip(wins, colors, [style.METHOD_MARKER[k] for k in ("synrfp_default", "synrfp_optimal") * len(PANELS)]):
    ax.scatter([x - .09], [.39], marker=m, s=22 if m == "*" else 12, color=c, zorder=5, clip_on=False)
    ax.text(x - .03, .39, f"{w}/{n}", ha="left", va="center", fontsize=6, color=style.TEXT)
ax.set_ylim(-.4, .46); ax.set_yticks([-.4, -.2, 0, .2, .4])
ax.set_xlim(-.6, len(PANELS) - .4)
ax.yaxis.grid(True, color="#e5e7eb", lw=.5); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.text(.5, .48, "Random splits (wins / splits)", ha="center", va="bottom", clip_on=False, fontsize=6.3, color=style.TEXT, weight="bold")
ax.text(3.0, .48, "Dissimilar test reactions (wins / splits)", ha="center", va="bottom", clip_on=False, fontsize=6.3, color=style.TEXT, weight="bold")
fig.text(.004, 80.5 / H, "a", fontsize=9, fontweight="bold", va="bottom")
d = pd.read_csv(ROOT / "data/yield_ood/distance_bins.csv")
d = d[d.space.eq("common") & d.method.ne("synrfp_default")]      # request 92 "default" is D alone
du = pd.read_csv(ROOT / "data/yield_default/distance_bins.csv")
du = du[du.space.eq("common")].assign(method="synrfp_default")
d = pd.concat([d, du[d.columns]], ignore_index=True)
METHODS = [("synrfp_default", "Default (D+U)"), ("synrfp_optimal", "Selected (D+S)"), ("drfp", "DRFP"),
           ("rdkit_struct", "RDKit-s")]
size = lambda m: 6 if m == "synrfp_optimal" else 4
for axis, (key, title, letter) in zip(low, (("ncs_bh", "Expanded BH, 40 cluster holdouts", "b"),
                                            ("uspto_yield", "USPTO, 5 grouped folds", "c"))):
    sub = d[d.dataset.eq(key)]
    for k, (m, lab) in enumerate(METHODS):
        q = sub[sub.method.eq(m)].sort_values("bin")
        _, caps, bars = axis.errorbar(q.bin.to_numpy() + (k - 1.5) * .07, q.mae, yerr=q.mae_split_sample_sd,
                                      color=bar_color(m), lw=1.8 if m == "synrfp_optimal" else 1.2,
                                      marker=style.METHOD_MARKER[m], ms=size(m), capsize=1.5, elinewidth=.6,
                                      zorder=3 if m == "synrfp_optimal" else 2)
        for part in (*caps, *bars):          # lighter spread, so that the four means stay readable
            part.set_alpha(.35)
    edges = sub[sub.method.eq("drfp")].sort_values("bin")
    axis.set_xticks(edges.bin, [f"{lo:.2f}–{hi:.2f}" for lo, hi in zip(edges.similarity_lower, edges.similarity_upper)],
                    fontsize=6)
    axis.set_xlabel("DRFP similarity to training (quintiles)", fontsize=6.5, labelpad=2)
    axis.set_title(title, fontsize=7.2, pad=3)
    axis.yaxis.grid(True, color="#e5e7eb", lw=.5); axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    fig.text(.004 if letter == "b" else .525, 42 / H, letter, fontsize=9, fontweight="bold", va="bottom")
low[0].set_ylabel("MAE (yield points)", fontsize=6.5)

leg = fig.legend(handles=[plt.Line2D([], [], color=bar_color(m), lw=1.2, marker=style.METHOD_MARKER[m], ms=size(m),
                                     label=lab) for m, lab in METHODS],
                 loc="upper center", ncol=4, frameon=False, fontsize=6.5, handlelength=2.0, columnspacing=2,
                 bbox_to_anchor=(.53, 1.01))
from matplotlib.font_manager import FontProperties
for t in leg.get_texts()[2:]:
    if Path(style.MONO_FILE).exists():
        t.set_fontproperties(FontProperties(fname=style.MONO_FILE, size=6.9))
clip = sum(int((s < -.4).sum()) for s in samples)
fig.savefig(ROOT / "figures/si/benchmark/yield_paired.pdf", metadata={"CreationDate": None, "ModDate": None})
print(tab.round(3).to_string()); print("points below axis:", clip)

# Wilcoxon signed-rank tests reported in SI S7.3 (splits share reactions, so p-values are approximate)
from scipy import stats
held = r2.loc[["bh_published_ood", "ncs_cluster_ood", "uspto_patent_publication_duplicate_connected"]]
rnd = r2.loc[["bh_random", "suzuki_random"]]
for name, g in (("held-out", held), ("random", rnd)):
    best = g[OTHERS].max(axis=1)
    for m in ("synrfp_optimal", "synrfp_default"):
        d = g[m] - best
        print(name, m, len(d), "median", round(d.median(), 3), "p", stats.wilcoxon(d).pvalue)
