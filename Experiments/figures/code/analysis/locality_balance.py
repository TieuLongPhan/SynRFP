"""Results 1.1 and SI S1: locality of D on reactions whose atom map pairs every atom.

The locality proposition assumes a bijective atom map, so its prediction (every surviving WL token can be
assigned to a root within k bonds of the center, an upper bound of 1) applies to that subset only.
This splits the saved per-reaction bounds of data/locality by that property. No fits.
"""
import gzip
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parents[1] / "SynEco/SynRFP/Experiments/data/mech31k.csv.gz"
RDLogger.DisableLog("rdApp.*")


def maps(side):
    return sorted(a.GetAtomMapNum() for a in Chem.MolFromSmiles(side).GetAtoms())


def paired(reaction):
    left, right = (maps(s) for s in reaction.split(">>"))
    return left == right and 0 not in left and len(set(left)) == len(left)


table = pd.read_csv(SOURCE)
local = pd.read_csv(ROOT / "data/locality/per_reaction.csv")
assert len(table) == len(local) and (table.mechanistic_class == local["class"]).all()
local["all_atoms_paired"] = table.original_reactions.map(paired)
rows = [{"all_atoms_paired": flag, "n": len(g), "mean_lower": g.lower.mean(), "mean_upper": g.upper.mean(),
         "share_upper_one": (g.upper > 1 - 1e-9).mean(), "mean_pooled": g.union_fraction.mean()}
        for flag, g in local.groupby("all_atoms_paired")]
out = pd.DataFrame(rows)
out.to_csv(ROOT / "data/locality_balance/summary.csv", index=False)
print(out.round(4).to_string(index=False))
