"""SI S4.2 figure: clusters of default SynRFP under BitBIRCH at 0.35 on Schneider UB (request 106).

a-e are the five largest coherent clusters (at least 10 reactions, at least 90% in one class) and f the
largest cluster whose top class holds under half, all picked by the rule fixed in the request. Each shows
the member of its most frequent class with the fewest product heavy atoms among the ten exported (the
first ten by source row). Reagents
are written on the arrow. The titles are our reading of the ten exported members.
Writes figures/si/bitbirch_examples.tex.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import json

import pandas as pd
from rdkit import Chem

import reaction  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
e = pd.read_csv(ROOT / "data/bitbirch_coherence/examples.csv")
e = e[e.endpoint == "schneider_ub"].copy()
e["heavy"] = e.reaction.map(lambda r: Chem.MolFromSmiles(r.split(">>")[1], sanitize=True).GetNumHeavyAtoms())

# (kind, rank): title, drawn reactants, drawn products, text on the arrow
PICK = [("coherent", 1, "Bromination with NBS"), ("coherent", 2, "Nitro reduction"),
        ("coherent", 3, "Fischer esterification"), ("coherent", 4, "Ester hydrolysis"),
        ("coherent", 5, "Oxidation with mCPBA"), ("mixed", 1, "Acid cleavage of tert-butyl groups")]


def split(rxn):
    """Substrate and product with the most carbon shared; everything else goes on the arrow."""
    left, right = (side.split(".") for side in rxn.split(">>"))
    reagents = [x for x in left if x in right]
    left, right = [x for x in left if x not in reagents], [x for x in right if x not in reagents]
    carbons = lambda x: sum(a.GetAtomicNum() == 6 for a in Chem.MolFromSmiles(x).GetAtoms())
    product = max(right, key=carbons)
    agents = {"CC(C)(C#N)N=NC(C)(C)C#N", "ClC(Cl)(Cl)Cl", "O=C1CCC(=O)N1Br", "ClC(Cl)Cl", "ClCCl", "CCO", "CO", "O",
              "[H][H]", "[K+]", "[OH-]", "[Na+]", "[Li+]", "O=S(=O)(O)O", "O=C(OO)c1cccc(Cl)c1", "O=C(O)C(F)(F)F",
              "CCCCCC", "NN", "[Fe]", "Cl", "CC(=O)O"}
    substrate = max((x for x in left if x not in agents), key=carbons)
    return substrate, product, [x for x in left if x != substrate] + reagents


LABEL = {"CC(C)(C#N)N=NC(C)(C)C#N": "AIBN", "ClC(Cl)(Cl)Cl": r"CCl$_4$", "O=C1CCC(=O)N1Br": "NBS",
         "ClC(Cl)Cl": r"CHCl$_3$", "ClCCl": r"CH$_2$Cl$_2$", "CCO": "EtOH", "CO": "MeOH", "O": r"H$_2$O",
         "[H][H]": r"H$_2$", "[K+]": "KOH", "[Na+]": "NaOH", "[Li+]": "LiOH", "[OH-]": "",
         "O=S(=O)(O)O": r"H$_2$SO$_4$", "O=C(OO)c1cccc(Cl)c1": "mCPBA", "O=C(O)C(F)(F)F": "TFA",
         "CCCCCC": "hexane", "NN": r"N$_2$H$_4$", "[Fe]": "Fe", "Cl": "HCl", "CC(=O)O": "AcOH"}

rows = []
for kind, rank, name in PICK:
    group = e[(e.kind == kind) & (e["rank"] == rank)]
    top = json.loads(group.top_five_classes.iloc[0])[0]["label"]
    r = group[group.reference_class.astype(str) == str(top)].sort_values(["heavy", "source_position"]).iloc[0]
    substrate, product, agents = split(r.reaction)
    text = ", ".join(t for t in dict.fromkeys(LABEL[a] for a in agents) if t)
    share = f"{100 * r.top_class_share:.0f}% in " + ("one class" if kind == "coherent" else "its largest class")
    rows.append(dict(endpoint=name, rxn=f"{substrate}>>{product}", above=text, plain=True,
                     columns=[(0, f"{int(r['size'])} reactions", False), (24, share, False)]))
    print(kind, rank, r.source_position, substrate, ">>", product, "|", text)

reaction.style.apply_style(7)
W, rowh = 176.0, 27.0
n = 3
H = 1 + n * rowh
cv = reaction.TikzCanvas(W, H)
for i, row in enumerate(rows):
    row = pd.Series(dict(row, letter="abcdef"[i]))
    column, line = i % 2, i // 2
    x0 = 2.5 + 88 * column
    y = H - 1 - (line + .5) * rowh
    if line and not column:
        cv.line([2, 174], [y + rowh / 2, y + rowh / 2], color="#d9dde2", lw=.6)
    reaction.title(cv, x0, y + 10.2, row)
    reaction.draw_rxn(cv, row.rxn, 2 + 88 * column, 86 + 88 * column, y, plain=True, above=row.above or None,
                      arrow=24.0)
    print("  scale", round(reaction.draw_rxn.scale, 2))
    reaction.foot(cv, x0, y - 10.6, row)
cv.line([88, 88], [1, H - 1], color="#d9dde2", lw=.6)
cv.save(ROOT / "figures/si/bitbirch_examples.tex")
print("wrote figures/si/bitbirch_examples.tex")
