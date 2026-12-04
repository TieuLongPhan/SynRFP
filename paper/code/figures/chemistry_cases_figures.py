"""SI figures from SynRFP request 75: reactions corrected or newly misclassified with pooled context (Cases A and B)."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import matplotlib

matplotlib.use("Agg")
from style import schwaller_style as style
from tikz_canvas import TikzCanvas
import pandas as pd
from reaction import (CONDENSED, ROOT, class_code, class_name, draw_rxn, flat, pick)

a = pd.read_csv(ROOT / "data/chemistry_cases/case_a.csv")
b = pd.read_csv(ROOT / "data/chemistry_cases/case_b.csv")
def stereo_only(rxn):
    left, right = flat(rxn).split(">>")
    return left == right


a_ok = a[~a.rxn.map(stereo_only)]
ec = a_ok[a_ok.endpoint.str.startswith("ecreact")].sort_values("n_heavy_atoms")
# The ECReact L2 amide pair and the first Schneider pair illustrate the label definitions in S3.4
# (label_definitions.tex), so this figure uses the other rescued cases.
by_id = a_ok.set_index("case_id")
cases = [("ECReact L1", by_id.loc["A_ecreact_1_04"], 4.4), ("ECReact L1", by_id.loc["A_ecreact_1_09"], 4.2)]
for _, r in pick(a_ok, ["tpl_b"], per=2).iterrows():
    cases.append(("TPL B", r, 4.6))
cases.append(("Schneider B", pick(a_ok, ["schneider_b"], per=2).iloc[1], 4.8))
cases.append(("ECReact L3", by_id.loc["A_ecreact_3_09"], 3.4))
def held_out_figure(rescued, lost, path):
    """SI figure, held-out reactions in two columns. a, corrected by pooled context: a held-out reaction above a
    training reaction with identical signed counts and another class. b, misclassified with pooled context: D right,
    D+U wrong. Each label is centred under its reaction."""
    style.apply_style(7)
    W, H, split, head, rh = 176.0, 58.0, 86.4, 6.0, 25.0
    cv = TikzCanvas(W, H)
    name = lambda e, v: class_name(e, v) or (f"EC {class_code(e, v)}" if e.startswith("ecreact")
                                             else f"class {class_code(e, v)}")

    def heading(x, letter, text):
        cv.text(x, H - 4.5, letter, size=8.6, weight="bold", ha="left")
        cv.text(x + 4.5, H - 4.5, text, size=7.2, weight="bold", ha="left")

    def labels(x, y, top, bottom):
        cv.text(x, y, top, size=6.8, weight="bold")
        cv.text(x, y - 3.4, bottom, size=6.0, color="#6b7280")

    title, r, bond = rescued
    heading(1, "a", f"Corrected by pooled context ({title})")
    # inorganic reagents go above the arrow and by-products below it, so the substrates can be drawn large
    inorganic = ("Br", "I", "CI")                             # HBr, HI, methyl iodide
    for k, (rxn, label, role, top, bottom) in enumerate((
            (r.rxn, r.true_label, "held out", "HBr, HI", "HBr, CH$_3$I"),
            (r.collision_rxn, r.collision_label, "training", "HBr, 2 HI", "HBr, HI, CH$_3$I"))):
        left, right = (side.split(".") for side in rxn.split(">>"))
        assert sum(x in inorganic for x in left) == (3 if "2 HI" in top else 2)
        assert sum(x in inorganic for x in right) == (3 if "HI" in bottom.split(", ") else 2)
        y = H - head - 11.0 - k * rh
        draw_rxn(cv, rxn, 0, split, y, bond=bond, partner=rxn, over=inorganic, drop=inorganic, above=top, below=bottom,
                 fs=7.4, arrow=19.0 if k else 15.0, pad=5.0 if k else 3.5, hang=True)
        assert draw_rxn.scale == 1.0              # never shrink the structures
        labels(split / 2, y - 10.0, name(r.endpoint, label), role)
    cv.line([split + 3.0, split + 3.0], [1, H - 2], color="#d1d5db", lw=.5)
    title, r, bond = lost
    heading(split + 6, "b", f"Misclassified with pooled context ({title})")
    ions = ("[Cl-]", "[H+]")
    assert all(x in r.rxn.split(">>")[1].split(".") for x in ions)
    y = H - head - 11.0
    draw_rxn(cv, r.rxn, split + 4.0, W, y, bond=bond, partner=r.rxn, drop=ions, below="Cl$^-$, H$^+$", fs=7.4,
             wrap=rh - 2.0, pad=7.0, hang=True)  # reactants level with the first row of a, product with the second
    assert draw_rxn.scale == 1.0
    labels((split + 4.0 + W) / 2, y - rh - 10.0, name(r.endpoint, r.true_label),
           f"D+U predicts {name(r.endpoint, r.pred_DU)}")
    cv.save(path)


CONDENSED.update({'[O]=[Pt]': "PtO2"})
_lost_rows = []
for ep, title in (("mech_1", "Mech L1"), ("syntemp_r1", "SynTemp R1"), ("uspto50k_b", "USPTO50K B")):
    r = pick(b.assign(n_D_wrong_DU_right=b.n_D_right_DU_wrong), [ep], per=1).iloc[0]
    _lost_rows.append((title, r, 4.6))
held_out_figure(("TPL B", by_id.loc["A_tpl_b_09"], 8.0), [r for r in _lost_rows if r[0] == "USPTO50K B"][0][:2] + (7.6,),
                ROOT / "figures/si/held_out.tex")
# ---------------------------------------------------------------- Case C
c = pd.read_csv(ROOT / "data/chemistry_cases/case_c.csv")


def pairs(direction, dataset, n=2):
    sub = c[(c.direction == direction) & (c.dataset == dataset)]
    out = []
    for pid, g in sub.groupby("pair_id"):
        g = g.sort_values("side")
        if flat(g.rxn.iloc[0]) == flat(g.rxn.iloc[1]) or g.n_heavy_atoms.max() > 24:
            continue
        out.append((g.n_heavy_atoms.sum(), g))
    out.sort(key=lambda t: t[0])
    return [g for _, g in out[:n]]


def cname(ds, v):
    return class_name("uspto50k", v) if ds == "uspto50k" else f"EC {class_code('ecreact_3', v)}"


def drfp_pairs(path):
    """Signed counts against DRFP: a, b, equal DRFP and different signed counts; c, d, equal signed counts
    and different DRFP. ECReact in a and c, USPTO50K in b and d."""
    panels = []
    for direction, title in (("drfp_equal_D_different", r"Same DRFP, different $\textit{\textbf{D}}$"),
                             ("D_equal_drfp_different", r"Same $\textit{\textbf{D}}$, different DRFP")):
        for ds, dname in (("ecreact", "ECReact"), ("uspto50k", "USPTO50K")):
            rows = [(g.rxn.iloc[0], g.rxn.iloc[1], cname(ds, g.label.iloc[0]), cname(ds, g.label.iloc[1]))
                    for g in pairs(direction, ds)]
            if rows:
                panels.append((title, rows))
    style.apply_style(7)
    W, rh, head = 176.0, 19.0, 6.0
    H = len(panels) * head + sum(len(r) for _, r in panels) * rh + 1
    cv = TikzCanvas(W, H)
    y = H - 1
    for p_i, (title, rows) in enumerate(panels):
        if p_i:
            cv.line([1, 175], [y + .3, y + .3], color="#d1d5db", lw=.5)
        cv.text(1, y - 3.5, "abcd"[p_i], size=8.6, weight="bold", ha="left")
        cv.text(5.5, y - 3.5, title, size=7.2, weight="bold", ha="left")
        y -= head
        for r1, r2, c1, c2 in rows:
            yc = y - rh / 2 - .6
            same = c1 == c2
            draw_rxn(cv, r1, 1, 85, yc, bond=7.2, partner=r2, halo_k=.25)
            draw_rxn(cv, r2, 91, 175, yc, bond=7.2, partner=r1, halo_k=.25)
            cv.text(88, yc, "=" if same else "\u2260", size=12, color="#9ca3af" if same else "#1a1a1a")
            for x, c in ((2.5, c1), (92.5, c2)):          # class label in the top-left corner of each cell
                cv.text(x, y - 2.2, c, size=6.2, style="italic", ha="left", color="#6b7280" if same else "#1a1a1a")
            y -= rh
    cv.save(path)


drfp_pairs(ROOT / "figures/si/chemistry_drfp.tex")

# ---------------------------------------------------------------- label definitions (S3.3)
SHORT_EC = {"hydrolases acting on carbon-nitrogen bonds, other than peptide bonds": "C\u2013N hydrolases, non-peptide",
            "hydrolases acting on ester bonds": "ester hydrolases"}


def short_label(text):
    import re
    for long, short in SHORT_EC.items():
        text = text.replace(long, short)
    return re.sub(r"^(EC [\d.]+) ", r"\1, ", text)


def label_pairs(path):
    """Pairs of reactions with identical signed counts. a, same class (the signed delta suffices);
    b, different classes; c, different yields; d, different barriers."""
    ec_case = a_ok[a_ok.endpoint.eq("ecreact_2")].sort_values("n_heavy_atoms").iloc[0]
    sch_case = pick(a_ok, ["schneider_b"], per=1).iloc[0]
    panels = [
        ("Same class", [
            ("Mech L2", "N#CCN1CCOCC1>>NCCN1CCOCC1",
             "COc1ccc2c(N3CCN(CC#N)CC3)cccc2c1>>COc1ccc2c(N3CCN(CCN)CC3)cccc2c1",
             "nitrile reduction", "nitrile reduction")]),

        # Both are amide hydrolyses. Raw ECReact files pentanamide under 3.5.1.4 (BRENDA) and this tetradecanamide
        # record under 3.1.1.- (Rhea), while BRENDA files the same tetradecanamide reaction under 3.5.1.99, so the
        # label difference comes from the annotation source, not the chemistry.
        ("Different annotation", [
            ("ECReact L2", ec_case.rxn, ec_case.collision_rxn,
             "EC 3.5, amidase (3.5.1.4, BRENDA)", "EC 3.1, ester hydrolase (3.1.1.-, Rhea)")]),

        # Buchwald-Hartwig holdout pair (request 75, case D): the para substituent cancels in the signed
        # counts, and the recipe (amine, ligand, base, additive) is the same.
        ("Different yield", [
            ("Buchwald\u2013Hartwig amination", "Brc1ccc(C(F)(F)F)cc1.Cc1ccc(N)cc1>>Cc1ccc(Nc2ccc(C(F)(F)F)cc2)cc1",
             "Brc1ccc(CC)cc1.Cc1ccc(N)cc1>>Cc1ccc(Nc2ccc(CC)cc2)cc1", "yield 13%", "yield 83%",
             # held-out predictions for this recipe (data/chemistry_cases/case_d.csv, rows 4164-4165)
             "predicted: D 31%, D+U 35%", "predicted: D 31%, D+U 48%")]),
        # SNAr pair (request 78, barrier_figure_cases): identical nonempty WL r2 signed counts, one study.
        ("Different activation barrier", [
            ("SNAr, methoxide in methanol at 323 K", "C[O-].FC(F)(F)c1ccc(Cl)cc1>>COc1ccc(C(F)(F)F)cc1",
             "C[O-].CC(=O)Oc1ccc(Cl)cc1>>COc1ccc(OC(C)=O)cc1",
             "\u0394G\u2021 34.1 kcal/mol", "\u0394G\u2021 31.5 kcal/mol")]),
    ]
    style.apply_style(7)
    # 2 x 2 grid. Each panel stacks its two reactions, with each label under its reaction.
    W, head, rh, bond = 176.0, 6.0, 19.0, 5.0
    row_h = head + 2 * rh + 3.0
    H = 2 * row_h + 1
    cv = TikzCanvas(W, H)
    # left edge, right edge, species written above the arrow
    grid = (((1.0, 77.0, ()), (79.0, W, ("O",))), ((1.0, 101.0, ()), (103.0, W, ("C[O-]",))))
    for p_i, (title, rows) in enumerate(panels):
        xa, xb, over = grid[p_i // 2][p_i % 2]
        y = H - 1 - (p_i // 2) * row_h
        cv.text(xa, y - 3.5, "abcd"[p_i], size=8.6, weight="bold", ha="left")
        cv.text(xa + 4.5, y - 3.5, title, size=7.2, weight="bold", ha="left")
        _, r1, r2, c1, c2, *pred = rows[0]
        ys = (y - head - 7.0, y - head - rh - 8.0)
        for k, (yy, rx, other, text) in enumerate(((ys[0], r1, r2, c1), (ys[1], r2, r1, c2))):
            draw_rxn(cv, rx, xa + .5, xb - .5, yy, bond=bond, partner=other, over=over)
            if c1 != c2:
                label = short_label(text) + (f" ({pred[k]})" if pred else "")
                cv.text((xa + xb) / 2, yy - 7.6, label, size=6.2, color="#1a1a1a")
        if c1 == c2:      # one shared label for both reactions
            cv.text((xa + xb) / 2, ys[1] - 8.4, short_label(c1), size=6.8, weight="bold", color="#1a1a1a")
        if p_i % 2:
            cv.line([xa - 1, xa - 1], [y - row_h + 2.5, y - 1], color="#e5e7eb", lw=.5)
    cv.line([1, 175], [H - 1 - row_h + .8] * 2, color="#d1d5db", lw=.5)
    cv.save(path)


label_pairs(ROOT / "figures/si/label_definitions.tex")
