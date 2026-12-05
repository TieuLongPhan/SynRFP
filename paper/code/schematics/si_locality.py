"""Draw the two mapped Mech31k examples in Supplementary Fig. S1."""

import argparse
from itertools import count
from pathlib import Path

import pandas as pd
from rdkit import Chem

from common import FIG, Canvas, Ellipse, INK, MUTED, atom_text, draw_mol, mol_coords
from tikz_canvas import TikzCanvas

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = (
    ("a", r"S$_\mathrm{N}$2 substitution", "BrCc1ccsn1.NCCN>>NCCNCc1ccsn1"),
    ("b", "Boc removal", "Cn1nnnc1CCNC(=O)OC(C)(C)C>>Cn1nnnc1CCN"),
)
HALO = {0: "#db5b68", 1: "#f08c1a", 2: "#fbe3a0"}   # Fig. 1e hues, wider contrast
DELTA, POOLED, LABEL = "#4b5563", "#5402a4", "#6b7280"     # D grey, U purple, as in Fig. 1


def reference_center(reactants, products):
    unmapped_tags = count(-1, -1)

    def signatures(side):
        bonds, atoms = {}, {}
        for mol in side:
            tags = {}
            for atom in mol.GetAtoms():
                tag = atom.GetAtomMapNum()
                tags[atom.GetIdx()] = tag or next(unmapped_tags)
                if tag:
                    atoms[tag] = (atom.GetTotalNumHs(), atom.GetFormalCharge())
            for bond in mol.GetBonds():
                pair = tuple(sorted((tags[bond.GetBeginAtomIdx()], tags[bond.GetEndAtomIdx()])))
                bonds[pair] = bond.GetBondTypeAsDouble()
        return bonds, atoms

    left, left_atoms = signatures(reactants)
    right, right_atoms = signatures(products)
    ends = {
        tag
        for pair in left.keys() | right.keys()
        if left.get(pair) != right.get(pair)
        for tag in pair
        if tag > 0
    }
    return ends | {
        tag for tag in left_atoms.keys() & right_atoms.keys()
        if left_atoms[tag] != right_atoms[tag]
    }


def draw_side(canvas, molecules, centers, positions, y):
    for mol, x in zip(molecules, positions, strict=True):
        distances = Chem.GetDistanceMatrix(mol)
        center_indices = [
            atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomMapNum() in centers
        ]
        clean, coords = mol_coords(mol)
        for atom in clean.GetAtoms():
            atom.SetAtomMapNum(0)
        dist = {atom.GetIdx(): min((distances[atom.GetIdx(), j] for j in center_indices), default=3)
                for atom in clean.GetAtoms()}
        halo = {i: HALO[int(d)] for i, d in dist.items() if d <= 2}
        fade = {i for i, d in dist.items() if d > 2}
        draw_mol(
            canvas, None, (x, y), mol=clean, coords=coords, bond=6.0, halo=halo, halo_r=2.6, halo_mix=0,
            fade=fade, fontsize=6.4, label_scale=.83,
            atom_color={i: "white" for i, d in dist.items() if d == 0 and clean.GetAtomWithIdx(i).GetSymbol() != "C"},
        )


def draw_example(canvas, label, title, mapped, result, y):
    sides = [[Chem.MolFromSmiles(text) for text in side.split(".")] for side in mapped.split(">>")]
    centers = reference_center(*sides)
    if len(centers) != result.n_centre_atoms:
        raise ValueError(f"Reference center does not match the saved table for panel {label}")
    canvas.head(1, y + 8.5, label, title, size=8.3)
    reactants, products = sides
    draw_side(canvas, reactants, centers, (36,) if len(reactants) == 1 else (20, 51), y)
    if len(reactants) == 2:
        canvas.text(36, y, "+", size=9, color=MUTED)
    canvas.arrow((68, y), (82, y), color=MUTED, lw=.9, ms=7)
    draw_side(canvas, products, centers, (102,), y)

    lo, hi = result.lower, result.upper
    span = f"{lo:.2f}" if abs(hi - lo) < 5e-3 else f"{lo:.2f}\u2013{hi:.2f}"
    canvas.text(135, y + 2.6, "Local in D", size=7.2, ha="left", color=LABEL)
    canvas.text(173, y + 2.6, span, size=7.4, ha="right", color=DELTA, weight="bold")
    canvas.text(135, y - 3.4, "Local in U", size=7.2, ha="left", color=LABEL)
    canvas.text(173, y - 3.4, f"{result.union_fraction:.2f}", size=7.4, ha="right", color=POOLED, weight="bold")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mech31k", type=Path, default=ROOT.parent / "Experiments/data/mech31k.csv.gz")
    args = parser.parse_args()
    source = pd.read_csv(args.mech31k)
    saved = pd.read_csv(ROOT / "data" / "locality" / "per_reaction.csv")
    canvas = TikzCanvas(176, 49)
    for (label, title, target), y in zip(EXAMPLES, (36, 16), strict=True):
        row = source.loc[source.unmapped_reactions.eq(target)].iloc[0]
        result = saved.iloc[row.name]
        if result["class"] != row.mechanistic_class or result.status != "ok":
            raise ValueError(f"Example in panel {label} does not match an eligible table row")
        draw_example(canvas, label, title, row.original_reactions, result, y)
    canvas.rule(27)
    canvas.rule(7.5)
    for k, (text, color) in enumerate((("reaction center", HALO[0]), ("one bond away", HALO[1]),
                                       ("two bonds away", HALO[2]), ("farther", "#aab2bb"))):
        x = 3.0 + 30.0 * k
        canvas.dot(x, 3.4, color, r=1.3)
        canvas.text(x + 2.6, 3.4, text, size=6.8, color=INK, ha="left")
    canvas.save(FIG / "si" / "locality" / "example.tex")


if __name__ == "__main__":
    main()
