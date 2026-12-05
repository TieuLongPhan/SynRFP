"""Critical-difference diagram (Demsar 2006): average ranks of the seven fingerprints across benchmarks, a
Friedman test, and pairwise Wilcoxon signed-rank tests Holm-corrected over the 21 pairs. A bar joins
fingerprints that are not significantly different. Writes data/method_comparison/cd_<task>.csv.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]
from itertools import combinations

import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from scipy import stats

from style import schwaller_style as style
from refresh_figures import bar_color

OUT = Path(__file__).resolve().parents[2] / "data/method_comparison"
METHODS = ["synrfp_default", "synrfp_optimal", "drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm"]
SHORT = dict(zip(METHODS, ["Default", "Selected", "DRFP", "cRXNFP", "RDKit-d", "RDKit-s", "RXNFP-MLM"]))
MONO = FontProperties(fname=style.MONO_FILE, size=6.6) if Path(style.MONO_FILE).exists() else None


def mono(text_artist, name):
    if MONO and name not in ("Default", "Selected"):
        text_artist.set_fontproperties(MONO)


def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(order):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1, run)
    return adj


def cliques(names, sig):
    """Maximal runs of consecutive (by rank) methods with no significant pair inside."""
    out = []
    for i in range(len(names)):
        j = i
        while j + 1 < len(names) and all(not sig[frozenset((names[a], names[j + 1]))] for a in range(i, j + 1)):
            j += 1
        if j > i and not any(i >= a and j <= b for a, b in out):
            out.append((i, j))
    return out


# vertical positions (axes fraction) and sizes: a full-width strip, or a taller half-width panel
STRIP = dict(xlim=(-.6, 8.6), axis=.82, tick=.05, number=.9, bar=.75, bar_step=.05, row=.6, row_step=.16,
             font=6.5, marker=16, line=.9, clique=2.2)
PANEL = dict(xlim=(-1.55, 9.9), axis=.84, tick=.035, number=.895, bar=.765, bar_step=.075, row=.50, row_step=.155,
             font=6.8, marker=24, line=1.1, clique=2.8)


def cd_panel(ax, table, higher_better, task, g=STRIP, methods=METHODS):
    table = table[methods].dropna()
    n_m, half = len(methods), (len(methods) + 1) // 2
    ranks = table.rank(axis=1, ascending=not higher_better).mean().sort_values()
    fr = stats.friedmanchisquare(*[table[m] for m in methods])
    pairs = list(combinations(methods, 2))
    ps = holm([stats.wilcoxon(table[a] - table[b]).pvalue for a, b in pairs])
    sig = {frozenset(p): q < .05 for p, q in zip(pairs, ps)}
    pd.DataFrame([{"a": a, "b": b, "p_holm": q} for (a, b), q in zip(pairs, ps)]).to_csv(
        OUT / f"cd_{task}.csv", index=False)
    names = list(ranks.index)
    ax.set_xlim(g["xlim"][0], g["xlim"][1] - (7 - n_m)); ax.set_ylim(0, 1.05 if g is STRIP else 1.0); ax.axis("off")
    top = g["axis"]
    ax.plot([1, n_m], [top, top], color=style.TEXT, lw=.8)
    for r in range(1, n_m + 1):
        ax.plot([r, r], [top, top + g["tick"]], color=style.TEXT, lw=.7)
        ax.text(r, g["number"], str(r), ha="center", va="bottom", fontsize=g["font"] - .2)
    for side, group in (("left", names[:half]), ("right", names[half:][::-1])):
        for k, m in enumerate(group):
            y = g["row"] - k * g["row_step"]
            end = .9 if side == "left" else n_m + .1
            ax.plot([ranks[m], ranks[m], end], [top, y, y], color=bar_color(m), lw=g["line"])
            ax.scatter([ranks[m]], [top], s=g["marker"], color=bar_color(m), marker=style.METHOD_MARKER[m], zorder=3)
            label = f"{SHORT[m]}  {ranks[m]:.2f}" if side == "left" else f"{ranks[m]:.2f}  {SHORT[m]}"
            t = ax.text(.85 if side == "left" else n_m + .15, y, label, ha="right" if side == "left" else "left",
                        va="center", fontsize=g["font"])
            mono(t, SHORT[m])
            t.set_fontsize(g["font"])          # the monospace font file carries its own size
    for n, (i, j) in enumerate(cliques(names, sig)):
        y = g["bar"] - n * g["bar_step"]
        ax.plot([ranks[names[i]] - .03, ranks[names[j]] + .03], [y, y], color=style.TEXT, lw=g["clique"],
                solid_capstyle="round")
    # Nonsignificant pairs that no bar over neighbouring ranks can show: a thin line with a dot on each member
    # of a largest set, containing the pair, in which no two fingerprints differ significantly
    drawn = cliques(names, sig)
    open_pairs = [(i, j) for i, j in combinations(range(len(names)), 2)
                  if not sig[frozenset((names[i], names[j]))] and not any(a <= i and j <= b for a, b in drawn)]
    extra = len(drawn)
    while open_pairs:
        sets = [c for r in range(len(names), 1, -1) for c in combinations(range(len(names)), r)
                if set(open_pairs[0]) <= set(c) and not any(sig[frozenset((names[a], names[b]))] for a, b in combinations(c, 2))]
        best = max(sets, key=lambda c: (sum(set(p) <= set(c) for p in open_pairs), len(c)))
        y = g["bar"] - extra * g["bar_step"]
        xs = [ranks[names[i]] for i in best]
        ax.plot([min(xs), max(xs)], [y, y], color=style.TEXT, lw=.8, ls=(0, (2, 1.5)))
        ax.plot(xs, [y] * len(xs), ls="", marker="o", ms=3.4, color=style.TEXT)
        print(task, "set not shown by a bar", [names[i] for i in best])
        open_pairs = [p for p in open_pairs if not set(p) <= set(best)]
        extra += 1
    print(task, ranks.round(2).to_dict(), "Friedman p", f"{fr.pvalue:.2g}",
          "cliques", [(names[i], names[j]) for i, j in cliques(names, sig)])
    return len(table), fr.pvalue
