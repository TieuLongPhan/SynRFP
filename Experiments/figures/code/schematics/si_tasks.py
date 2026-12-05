"""SI Fig. S2: one reaction fingerprint feeds seven benchmark tasks (writes figures/si/si_tasks.pdf).

Panels b-h use small illustrative data (fixed seed) to show what each task predicts and
how it is scored; they are not results."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from rdkit import Chem

from common import *

PUR, ORA, GRN, RED, GRY = "#5402a4", "#f59e0b", "#2fa37a", "#e0525e", "#9aa3ad"
LOST, TEAL = "#D1332E", "#009E73"   # thesis colours for lost and gained
SIGNED = LinearSegmentedColormap.from_list("signed", ["#374c80", "#ffffff", "#a3328c"])
W, H = 176.0, 179.0
MOL = 3.7                           # bond length of the task examples (mm)
LAB = 5.4
rng = np.random.default_rng(7)


def axes(cv, x, y, w, h, frame=True):
    ax = cv.fig.add_axes([x / W, y / H, w / W, h / H])
    ax.tick_params(labelsize=5.2, length=1.6, pad=1.2, width=.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(.5)
        ax.spines[side].set_visible(frame)
    return ax


def heading(cv, letter, title, score, x, y):
    cv.text(x, y, letter, size=8.6, weight="bold", ha="left")
    cv.text(x + 4.2, y, title, size=7.2, weight="bold", ha="left")
    cv.fig.canvas.draw()
    bb = cv.ax.texts[-1].get_window_extent().transformed(cv.ax.transData.inverted())
    cv.text(bb.x1 + 1.2, y, f"({score})", size=7.0, ha="left", color=INK)


def scatter_classes(ax, filled):
    centers = ((-1.2, .8), (1.1, 1.0), (0, -1.1))
    for k, ((cx, cy), c) in enumerate(zip(centers, (PUR, ORA, GRN))):
        p = rng.normal(0, .42, (13, 2)) + (cx, cy)
        if filled:
            ax.scatter(p[:, 0], p[:, 1], s=5, color=c, lw=0)
        else:
            found = np.where(rng.random(13) < .85, k, (k + 1) % 3)
            for f, cc in enumerate((PUR, ORA, GRN)):
                sel = found == f
                ax.scatter(p[sel, 0], p[sel, 1], s=7, marker="osD"[k], facecolor="none", edgecolor=cc, lw=.6)
    ax.set(xticks=[], yticks=[], xlim=(-2.4, 2.4), ylim=(-2.75, 2.4))
    return centers


CLASSES = ("Amide coupling", "Boc removal", "Suzuki coupling")


def mol(cv, smiles, x, y, bond=MOL, **kw):
    return draw_mol(cv, smiles, (x, y), bond=bond, lw=.75, fontsize=5.8, label_scale=.55, thesis_colors=True, **kw)


def mini_rxn(cv, y, reactants, product, arrow):
    """Reactants on one line, arrow and product on the next. reactants: (kind, content, x)."""
    for kind, content, x in reactants:
        if kind == "mol":
            mol(cv, content, x, y)
        else:
            cv.text(x, y, content, size=6.0, color=INK)
    cv.arrow((arrow[0], y - 10.5), (arrow[1], y - 10.5), color=INK, lw=.6, ms=5)
    mol(cv, product[0], product[1], y - 10.5)


def classification(cv, x, y, w):
    yy = y + 43
    mini_rxn(cv, yy, [("mol", "OC(=O)c1ccccc1", x + 8), ("text", "+ MeNH$_2$", x + 24)],
             ("CNC(=O)c1ccccc1", x + 23), (x, x + 7))
    cv.text(x + w + 2, yy - 10.5, "\u2605", size=8, color=INK, ha="right", fontfamily="DejaVu Sans")
    ax = axes(cv, x, y, w, 26)
    centers = scatter_classes(ax, True)
    for (cx, cy), name, c, (dx, dy) in zip(centers, CLASSES, (PUR, ORA, GRN), ((-.1, 1.15), (.3, 1.15), (0, -1.15))):
        ax.text(cx + dx, cy + dy, name, fontsize=5.0, color=c, ha="center", va="center")
    gx, gy = np.meshgrid(np.linspace(-2.4, 2.4, 200), np.linspace(-2.4, 2.4, 200))
    d = np.stack([(gx - cx) ** 2 + (gy - cy) ** 2 for cx, cy in centers])
    ax.contour(gx, gy, d.argmin(0), levels=[.5, 1.5], colors=INK, linewidths=.5)
    ax.scatter([-.55], [.2], s=30, marker="*", color=INK, lw=0, zorder=4)
    ax.set_xlabel("Fingerprint space", fontsize=LAB, labelpad=1.5)


def clustering(cv, x, y, w):
    for k, (name, m) in enumerate(zip(CLASSES, ("o", "s", "D"))):
        yy = y + 43 - 4.4 * k
        cv.ax.scatter([x + 2], [yy], s=9, marker=m, facecolor="none", edgecolor=INK, lw=.6)
        cv.text(x + 4.2, yy, name, size=6.0, ha="left")
    ax = axes(cv, x, y, w, 26)
    scatter_classes(ax, False)
    ax.set_xlabel("Fingerprint space", fontsize=LAB, labelpad=1.5)


def yield_(cv, x, y, w):
    yy = y + 43
    mini_rxn(cv, yy, [("mol", "Cc1ccc(Cl)cc1", x + 8), ("text", "+", x + 20), ("mol", "C1COCCN1", x + 28)],
             ("Cc1ccc(N2CCOCC2)cc1", x + 22), (x - 2, x + 5))
    cv.text(x + 1.5, yy - 7.8, "yield?", size=5.6, color=MUTED)
    ax = axes(cv, x + 5, y, w - 5, 26)
    t = np.concatenate([rng.uniform(0, 8, 14), rng.beta(1.3, 1.8, 46) * 95])
    p = np.clip(t + rng.normal(0, 9, t.size), 0, 100)
    r2 = 1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    ax.plot([0, 100], [0, 100], ls=(0, (3, 2)), color=GRY, lw=.6, zorder=1)
    ax.scatter(t, p, s=5, color=PUR, lw=0, alpha=.65, zorder=2)
    ax.text(4, 92, f"R² = {r2:.2f}", fontsize=5.6, color=INK, va="center")
    ax.set(xlim=(-4, 104), ylim=(-4, 104), xticks=[0, 50, 100], yticks=[0, 50, 100])
    ax.set_xlabel("Measured yield (%)", fontsize=LAB, labelpad=1)
    ax.set_ylabel("Predicted yield (%)", fontsize=LAB, labelpad=1)


def barrier(cv, x, y, w):
    ax = axes(cv, x + 4, y, w - 4, 45)
    t = np.linspace(0, 1, 200)
    e = 15 * np.exp(-((t - .5) / .16) ** 2) - 9 * (1 / (1 + np.exp(-(t - .5) / .08)))
    ax.plot(t, e, color=PUR, lw=1.0)
    k = int(e.argmax()); tm, em = t[k], e[k]
    ax.annotate("", (tm, em), (tm, 0), arrowprops=dict(arrowstyle="<|-|>", lw=.6, color=INK, mutation_scale=5,
                                                       shrinkA=0, shrinkB=0))
    ax.axhline(0, xmax=tm + .08, color=GRY, lw=.5, ls=(0, (2, 2)))
    ax.text(tm + .03, em * .25, "$E_a$", fontsize=6.4, va="center", ha="left")
    ax.text(.02, -1.2, "F$^-$ + CH$_3$Cl", fontsize=5.4, va="top")
    ax.text(.98, -13.2, "CH$_3$F + Cl$^-$", fontsize=5.4, ha="right")
    ax.text(tm, em + 3, "[F\u00b7\u00b7\u00b7CH$_3$\u00b7\u00b7\u00b7Cl]$^{-\u2021}$", fontsize=5.4, ha="center")
    ax.set(xticks=[], yticks=[], ylim=(-15, 22), xlim=(0, 1))
    ax.set_xlabel("Reaction coordinate", fontsize=LAB, labelpad=1.5)
    ax.set_ylabel("Energy", fontsize=LAB, labelpad=1)


def feasibility(cv, x, y, w):
    """Model score for feasible (green) and infeasible (red) reactions, with one example of each."""
    sx0, sx1, sy = x + 2, x + w, y + 9
    cv.line([sx0, sx1], [sy, sy], color=INK, lw=.5)
    for v in (0, .5, 1):
        cv.line([sx0 + v * (sx1 - sx0)] * 2, [sy, sy - .8], color=INK, lw=.5)
        cv.text(sx0 + v * (sx1 - sx0), sy - 2.6, f"{v:g}", size=5.2)
    cv.text((sx0 + sx1) / 2, sy - 5.8, "Model score", size=LAB)
    def dodge(values, gap=.032):
        """Place sorted scores on up to two sub-rows so that dots do not overlap."""
        out, last = [], [-1.0, -1.0]
        for v in np.sort(values):
            row = 0 if v - last[0] >= gap else 1
            if v - last[row] < gap:
                v = last[row] + gap
            last[row] = v
            out.append((v, row))
        return out
    pos = np.concatenate([np.clip(rng.normal(.68, .14, 13), .3, .97), [.91]])
    neg = np.concatenate([np.clip(rng.normal(.33, .14, 13), .03, .75), [.22]])
    for vals, base, c, mark in ((pos, sy + 2.2, GRN, .91), (neg, sy + 5.6, RED, .22)):
        for v, row in dodge(vals):
            cv.dot(sx0 + v * (sx1 - sx0), base + 1.2 * row, c, r=.5)
        hit = min(dodge(vals), key=lambda vr: abs(vr[0] - mark))
        cv.ax.add_patch(Circle((sx0 + hit[0] * (sx1 - sx0), base + 1.2 * hit[1]), 1.0, fc="none", ec=INK,
                               lw=.6, zorder=5))
    # examples, each with its score underneath
    for dy, bond, left, right, text, c in ((35.5, MOL, "CC(=O)O", "CC(=O)OC", "feasible, 0.91", GRN),
                                           (22.5, 3.5, "Brc1ccccc1", "COc1ccccc1", "infeasible, 0.22", RED)):
        ey = y + dy + 2
        mol(cv, left, x + 7, ey, bond)
        cv.arrow((x + 16, ey), (x + 22, ey), color=INK, lw=.6, ms=5)
        mol(cv, right, x + 33, ey, bond)
        cv.text(x + 21, ey - 5.8, text, size=5.8, color=c)


def signature(mol, i):
    a = mol.GetAtomWithIdx(i)
    nb = sorted((str(bd.GetBondType()), bd.GetOtherAtom(a).GetSymbol()) for bd in a.GetBonds())
    return (a.GetSymbol(), a.GetIsAromatic(), a.GetTotalNumHs(), tuple(nb))


def signed_counts(left, right):
    net = {}
    for smi, sign in [(x, -1) for x in left] + [(x, 1) for x in right]:
        m = Chem.MolFromSmiles(smi)
        for i in range(m.GetNumAtoms()):
            net[signature(m, i)] = net.get(signature(m, i), 0) + sign
    return net


def side_counts(smiles):
    out = {}
    for smi in smiles:
        m = Chem.MolFromSmiles(smi)
        for i in range(m.GetNumAtoms()):
            out[signature(m, i)] = out.get(signature(m, i), 0) + 1
    return out


def changed_atoms(smi, net, sign):
    m = Chem.MolFromSmiles(smi)
    color = TEAL if sign > 0 else LOST
    return {i: color for i in range(m.GetNumAtoms()) if net[signature(m, i)] * sign > 0}


def small_reaction(cv, x, y, left, right):
    """Reactants on one line, a question-marked arrow and the product on the next."""
    mol(cv, left[0], x + 13, y)
    cv.text(x + 30, y, "+", size=7.5, color=MUTED)
    mol(cv, left[1], x + 45, y)
    cv.arrow((x + 1, y - 11), (x + 11, y - 11), color=INK, lw=.7, ms=5.5)
    cv.text(x + 6, y - 8, "?", size=8, color=MUTED)
    mol(cv, right[0], x + 35, y - 11)


def venn(cv, x, y, missed, hits, extra):
    """Recorded (left) and predicted (right) component sets and the resulting micro-F1."""
    r, d = 9.8, 8.4
    cv.ax.add_patch(Circle((x, y), r, fc="none", ec=INK, lw=.6, zorder=1))
    cv.ax.add_patch(Circle((x + d, y), r, fc="none", ec=INK, lw=.6, ls=(0, (3, 1.6)), zorder=1))
    cv.text(x - r + 1, y + r - 1, "recorded", size=5.6, color=MUTED, ha="right")
    cv.text(x + d + r - 1, y + r - 1, "predicted", size=5.6, color=MUTED, ha="left")
    for items, cx, c in ((missed, x - 5.6, INK), (hits, x + d / 2, GRN), (extra, x + d + 5.6, RED)):
        for k, name in enumerate(items):
            cv.text(cx, y + 1.9 * (len(items) - 1) - 3.8 * k, name, size=5.1, color=c, zorder=3)
    tp, fn, fp = len(hits), len(missed), len(extra)
    f1 = 2 * tp / (2 * tp + fp + fn)
    cv.text(x + d + r + 2, y - 3.2, f"TP {tp}, FP {fp}, FN {fn}", size=5.4, color=MUTED, ha="left")
    cv.text(x + d + r + 2, y - 7.0, f"F1 = {f1:.2f}", size=6.4, color=INK, ha="left")


def baseline_text(cv, x, y, s, **kw):
    """Text on a shared baseline. Matplotlib raises a line with a subscript by the subscript depth, so lower it."""
    t = cv.text(x, y, s, va="baseline", **kw)
    if "_" in s:
        renderer = cv.fig.canvas.get_renderer()
        _, _, depth = renderer.get_text_width_height_descent(s, t.get_fontproperties(), ismath=True)
        t.set_position((x, y - .35 * depth / cv.fig.dpi * 25.4))   # levels the line with plain text
    return t


def main():
    cv = Canvas(W, H)

    # a: one reaction, its changed environments and its signed fingerprint
    top = H - 4
    cv.text(1, top, "a", size=8.6, weight="bold", ha="left")
    cv.text(5.2, top, "One signed fingerprint per reaction", size=7.2, weight="bold", ha="left")
    left, right = ("CC(=O)Cl", "Nc1ccccc1C(=O)O"), ("CC(=O)Nc1ccccc1C(=O)O",)
    net = signed_counts(left, right)
    ym = H - 19
    big = dict(bond=7.2, lw=1.0, fontsize=8.0, label_scale=.55, thesis_colors=True, halo_r=3.0, halo_mix=.55)
    for smi, xc in zip(left, (26, 68)):
        draw_mol(cv, smi, (xc, ym), halo=changed_atoms(smi, net, -1), **big)
    cv.text(45, ym, "+", size=10, color=MUTED)
    cv.arrow((89, ym), (106, ym), color=INK, lw=.9, ms=8)
    draw_mol(cv, right[0], (137, ym), halo=changed_atoms(right[0], net, 1), **big)
    # count table: radius-1 environments of this reaction (counts computed from the structures)
    cols = [("C(=O)Cl", ("C", False, 0, (("DOUBLE", "O"), ("SINGLE", "C"), ("SINGLE", "Cl")))),
            ("Cl", ("Cl", False, 0, (("SINGLE", "C"),))),
            ("NH$_2$", ("N", False, 2, (("SINGLE", "C"),))),
            ("C(=O)N", ("C", False, 0, (("DOUBLE", "O"), ("SINGLE", "C"), ("SINGLE", "N")))),
            ("NH", ("N", False, 1, (("SINGLE", "C"), ("SINGLE", "C")))),
            ("CH$_3$", ("C", False, 3, (("SINGLE", "C"),))),
            ("ring CH", ("C", True, 1, (("AROMATIC", "C"), ("AROMATIC", "C")))),
            ("C=O", ("O", False, 0, (("DOUBLE", "C"),)))]
    cg, ch = side_counts(left), side_counts(right)
    x0, cw = 68.0, 10.5
    yt = H - 43.4                       # reactant row
    for text, c, first, n in (("lost, D < 0", LOST, 0, 3), ("gained, D > 0", TEAL, 3, 2), ("unchanged, D = 0", MUTED, 5, 3)):
        left_x, right_x = x0 + cw * first + .8, x0 + cw * (first + n) - .8
        cv.text((left_x + right_x) / 2, H - 32.6, text, size=6.2, color=c, weight="bold")
        cv.line([left_x, right_x], [H - 34.8, H - 34.8], color=c, lw=1.1)
    rows = (("reactants", "C$_G$", lambda g, h: g, yt, "count"),
            ("products", "C$_H$", lambda g, h: h, yt - 4.2, "count"),
            ("change", "D = C$_H$ \u2212 C$_G$", lambda g, h: h - g, yt - 9.9, "signed"),
            ("pooled", "U = C$_G$ + C$_H$", lambda g, h: g + h, yt - 14.1, "count"),
            ("shared", "S = min(C$_G$, C$_H$)", lambda g, h: min(g, h), yt - 18.3, "count"))
    for j, (label, _) in enumerate(cols):
        baseline_text(cv, x0 + cw * (j + .5), H - 39.6, label, size=6.0)
    for name, formula, fn, yy, kind in rows:
        baseline_text(cv, 22, yy - 1.0, name, size=6.2, ha="left", weight="bold")
        baseline_text(cv, 39, yy - 1.0, formula, size=6.2, ha="left")
        for j, (_, sig) in enumerate(cols):
            v = fn(cg.get(sig, 0), ch.get(sig, 0))
            if kind == "signed":
                c = TEAL if v > 0 else LOST if v < 0 else GRY
                txt = f"+{v}" if v > 0 else ("\u2212" + str(-v) if v < 0 else "0")
                baseline_text(cv, x0 + cw * (j + .5), yy - 1.0, txt, size=6.4, color=c, weight="bold" if v else "normal")
            else:
                baseline_text(cv, x0 + cw * (j + .5), yy - 1.0, str(v), size=6.2, color=INK if v else GRY)
    cv.line([22, x0 + cw * len(cols)], [yt - 7.1, yt - 7.1], color=INK, lw=.5)
    cv.rule(H - 69.5 + 5.0, 1, W - 1)

    # b-e on the first row, f alone, g-h as reactions
    r1, r2 = H - 69.5, H - 131.5
    four = [1 + 44 * k for k in range(4)]
    for (letter, title, score, draw), x in zip((
            ("b", "Classification", "MCC", classification),
            ("c", "Clustering", "AMI", clustering),
            ("d", "Yield", "R\u00b2", yield_),
            ("e", "Activation barrier", "RMSE", barrier)), four):
        heading(cv, letter, title, score, x, r1)
        draw(cv, x + 4, r1 - 52, 34)
    for x in four[1:]:
        cv.line([x - 2, x - 2], [r1 - 55, r1 + 3], color=RULE, lw=.4)
    cv.rule(r1 - 57, 1, W - 1)
    heading(cv, "f", "Feasibility", "AUROC", 1, r2)
    feasibility(cv, 5, r2 - 45, 42)
    cv.line([51, 51], [r2 - 47, r2 + 3], color=RULE, lw=.4)
    heading(cv, "g", "Reagents", "micro-F1", 53, r2)
    small_reaction(cv, 53, r2 - 10, ("OC(=O)c1ccccc1", "NCc1ccccc1"), ("O=C(NCc1ccccc1)c1ccccc1",))
    venn(cv, 72, r2 - 35.5, ["DMAP"], ["EDC"], ["NaH"])
    cv.line([114, 114], [r2 - 47, r2 + 3], color=RULE, lw=.4)
    heading(cv, "h", "Conditions", "micro-F1", 116, r2)
    small_reaction(cv, 115, r2 - 10, ("Brc1ccc(C)cc1", "C1COCCN1"), ("Cc1ccc(N2CCOCC2)cc1",))
    venn(cv, 135, r2 - 35.5, ["toluene"], ["Pd$_2$(dba)$_3$", "NaOtBu"], [])
    cv.save("si/si_tasks.pdf")


if __name__ == "__main__":
    main()
