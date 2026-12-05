"""SI S4.2 figure: BitBIRCH across Tanimoto thresholds (requests 91 and 106).

a  AMI against the reference classes, b occupied clusters relative to the k estimated from dataset size,
c share of reactions left as singletons, d share of reactions in the largest cluster. Mean over the
12 benchmarks (b: median) of the per-benchmark means over five input orders. cRXNFP is constant when
binarized.
e share of records in coherent clusters (at least 10 records, at least 90% of one reference class) and
f share of reference classes that are the majority of a coherent cluster, over thresholds 0.10 to 0.80,
mean over ten blocks with the three ECReact levels averaged (data/bitbirch_coherence). Writes figures/si/benchmark/bitbirch_sweep.pdf.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from style import schwaller_style as style  # noqa: E402
from refresh_figures import bar_color, panel_heading  # noqa: E402
from cd_diagram import MONO  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/bitbirch_factorial"
METHODS = {"synrfp-wl-r2-b2048-parity-delta": ("synrfp_default", "Default"),
           "synrfp-path-r2-b2048-parity-delta": ("synrfp_optimal", "Selected (k-means configuration)"),
           "drfp": ("drfp", "DRFP"), "rdkit_diff": ("rdkit_diff", "RDKit-d"),
           "rdkit_struct": ("rdkit_struct", "RDKit-s"), "rxnfp_mlm": ("rxnfp_mlm", "RXNFP-MLM")}

d = pd.read_csv(DATA / "summary.csv")
d = d[d.representation.isin(METHODS)].copy()
k = pd.read_csv(DATA / "operating_points.csv").groupby("endpoint").row_count_rule_k.first()
d["ratio"] = d.n_clusters_mean / d.endpoint.map(k)
d["singletons"], d["largest"] = 100 * d.singleton_share_mean, 100 * d.largest_cluster_share_mean
assert (d.groupby(["representation", "threshold"]).size() == 12).all()

c = pd.read_csv(ROOT / "data/bitbirch_coherence/cells.csv")
c = c[(c.method == "bitbirch") & (c.m == 10) & (c.t == .9) & c.representation.isin(METHODS)
      & ~c.endpoint.isin(["syntemp_r1", "syntemp_r2"])].copy()
c["block"] = c.endpoint.where(~c.endpoint.str.startswith("ecreact"), "ecreact")
c = c.groupby(["representation", "threshold", "block", "endpoint"])[["coverage", "recovery_all"]].mean()
c = (100 * c.groupby(["representation", "threshold", "block"]).mean()).reset_index()
assert (c.groupby(["representation", "threshold"]).size() == 10).all()
print(c[c.threshold.round(2) == .35].groupby("representation")[["coverage", "recovery_all"]].mean().round(2))

PANELS = (("a", "ami_mean", "mean", "Agreement with reference classes", "AMI"),
          ("b", "ratio", "median", "Number of clusters", "Clusters / estimated k"),
          ("c", "singletons", "mean", "Reactions left alone", "Singletons (%)"),
          ("d", "largest", "mean", "Largest cluster", "In largest cluster (%)"),
          ("e", "coverage", "mean", "Reactions in coherent clusters", "Coverage (%)"),
          ("f", "recovery_all", "mean", "Classes with a coherent cluster", "Class recovery (%)"))
style.apply_style(7)
H = 86
fig, axes = plt.subplots(2, 3, figsize=(176 / 25.4, H / 25.4))
fig.subplots_adjust(left=.062, right=.995, bottom=9 / H, top=1 - 13 / H, wspace=.32, hspace=.55)
for ax, (letter, column, how, title, ylabel) in zip(axes.flat, PANELS):
    for repr_, (m, _) in METHODS.items():
        source = c if letter in "ef" else d
        s = source[source.representation == repr_].groupby("threshold")[column].agg(how)
        ax.plot(s.index, s.values, color=bar_color(m), marker=style.METHOD_MARKER[m],
                ms=5 if m == "synrfp_optimal" else 3.2, lw=1.8 if m == "synrfp_default" else 1.0,
                zorder=4 if m == "synrfp_default" else 2)
    ax.axvline(.35, color="#9aa3ad", lw=.7, ls=(0, (3, 3)), zorder=0)
    first = .1 if letter in "ef" else .2  # coherence was also scored below the released range
    ax.set_xticks([x / 10 for x in range(int(10 * first), 9)])
    ax.set_xlim(first - .03, .83)
    ax.set_xlabel("Tanimoto threshold", fontsize=6.5)
    ax.set_ylabel(ylabel, fontsize=6.5)
    ax.yaxis.grid(True, color="#e5e7eb", lw=.5); ax.set_axisbelow(True)
    if column == "ratio":
        ax.set_yscale("log")
        ax.axhline(1, color="#9aa3ad", lw=.7, zorder=0)
    panel_heading(ax, letter, title)
    ax.spines[["left"]].set_visible(True)
handles = [Line2D([], [], color=bar_color(m), marker=style.METHOD_MARKER[m], ms=5 if m == "synrfp_optimal" else 3.5,
                  lw=1.8 if m == "synrfp_default" else 1.0, label=label) for m, label in METHODS.values()]
leg = fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=6.5, bbox_to_anchor=(.53, 1.0),
                 handlelength=1.8, columnspacing=1.4)
for text in leg.get_texts()[2:]:
    if MONO:
        text.set_fontproperties(MONO)
out = ROOT / "figures/si/benchmark/bitbirch_sweep.pdf"
fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
print("wrote", out)
