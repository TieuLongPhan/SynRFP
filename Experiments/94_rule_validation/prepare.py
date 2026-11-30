"""Out-of-sample test of the mixed-label rule, step 1: endpoint tables.

Seven endpoints from the SynRXN 1.5.0 release that appear nowhere in the SynRFP benchmark. Each table has
rxn (unmapped reaction SMILES), y (label or value), group (Murcko scaffold of the largest product, for
grouped folds) and, for two regression endpoints, recipe indicator columns that every encoding receives.
Endpoints with more than 10,000 rows are subsampled to 10,000 rows (seed 0) after cleaning.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
REL = Path("/home/lolo/Documents/TACsy/SynEco/SynRXN/Data/releases/1.5.0")
OUT = Path(__file__).resolve().parents[2] / "data/rule_validation"
CAP = 10_000


def clean(rsmi):
    """Strip atom maps, drop explicit hydrogens, canonicalize each side. None if unparsable."""
    try:
        sides = rsmi.split(">")
        if len(sides) != 3:
            return None
        out = []
        for side in (sides[0], sides[2]):
            mol = Chem.MolFromSmiles(side, sanitize=True)
            if mol is None:
                return None
            for a in mol.GetAtoms():
                a.SetAtomMapNum(0)
            mol = Chem.RemoveHs(mol)
            out.append(Chem.MolToSmiles(mol))
        if not out[0] or not out[1]:
            return None
        return out[0] + ">>" + out[1]
    except Exception:
        return None


def scaffold(rxn):
    try:
        prods = [Chem.MolFromSmiles(s) for s in rxn.split(">>")[1].split(".")]
        big = max((m for m in prods if m is not None), key=lambda m: m.GetNumHeavyAtoms())
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=big)
        return sc if sc else Chem.MolToSmiles(big)
    except Exception:
        return rxn


def finish(name, d, task, extra_cols=()):
    d = d.dropna(subset=["rxn", "y"]).reset_index(drop=True)
    if len(d) > CAP:
        d = d.sample(CAP, random_state=0).reset_index(drop=True)
    d["group"] = [scaffold(r) for r in d.rxn]
    cols = ["rxn", "y", "group", *extra_cols]
    d[cols].to_parquet(OUT / f"{name}.parquet", index=False)
    info = {"endpoint": name, "task": task, "rows": len(d), "groups": int(d.group.nunique())}
    if task == "classification":
        info["classes"] = int(d.y.nunique())
    print(info)
    return info


def multihot(series_list, min_count):
    comps = [set(filter(None, sum((str(s).split(".") for s in row if isinstance(s, str) and s), []))) for row in zip(*series_list)]
    vc = pd.Series([c for cs in comps for c in cs]).value_counts()
    keep = list(vc[vc >= min_count].index)
    return pd.DataFrame([[int(k in cs) for k in keep] for cs in comps], columns=[f"ind_{i}" for i in range(len(keep))])


infos = []
# 1 SynEPD polar mechanism steps, named-reaction label (classes with >= 10 rows)
d = pd.read_csv(REL / "tables/main/canonical/mechanism/synepd_polar/data.csv.gz")
d = pd.DataFrame({"rxn": [clean(r) for r in d.reaction_smiles], "y": d.reaction_name})
vc = d.y.value_counts(); d = d[d.y.isin(vc[vc >= 10].index)]
infos.append(finish("synepd_reaction_name", d, "classification"))
# 2, 3 EHreact: substrate activity (binary) and enzyme system
e = pd.read_csv(REL / "tables/main/canonical/classification/ehreact_activity/data.csv.gz")
infos.append(finish("ehreact_activity", pd.DataFrame({"rxn": [clean(r) for r in e.rxn], "y": e.activity}), "classification"))
infos.append(finish("ehreact_system", pd.DataFrame({"rxn": [clean(r) for r in e.rxn], "y": e.system}), "classification"))
# 4 HiTEA reaction class (untagged removed), one row per distinct reaction and class
h = pd.read_csv(REL / "tables/main/canonical/yield/hitea/data.csv.gz", low_memory=False)
hc = pd.DataFrame({"rxn": [clean(r) for r in h.canonical_reaction_smiles], "y": h.reaction_class})
hc = hc[hc.y != "Untagged"].drop_duplicates()
infos.append(finish("hitea_reaction_class", hc, "classification"))
# 5 rad6re radical reaction enthalpy
r = pd.read_csv(REL / "tables/main/canonical/property/rad6re/data.csv.gz")
infos.append(finish("rad6re_enthalpy", pd.DataFrame({"rxn": [clean(x) for x in r.aam], "y": r.dh}), "regression"))
# 6 HiTEA yield, with recipe indicators (catalyst, base, solvent, reagents) identical across encodings
hy = pd.DataFrame({"rxn": [clean(x) for x in h.canonical_reaction_smiles], "y": h.yield_pct})
ind = multihot([h.catalyst, h.base, h.solvent, h.reagents], 20)
hy = pd.concat([hy, ind], axis=1)
infos.append(finish("hitea_yield", hy, "regression", list(ind.columns)))
# 7 phosphatase conversion, with the enzyme one-hot block identical across encodings
p = pd.read_csv(REL / "tables/noncommercial_educational/canonical/property/phosphatase/data.csv.gz")
oh = pd.DataFrame([json.loads(s) for s in p.onehot]).add_prefix("ind_")
pp = pd.concat([pd.DataFrame({"rxn": [clean(x) for x in p.aam], "y": p.Conversion}), oh], axis=1)
infos.append(finish("phosphatase_conversion", pp, "regression", list(oh.columns)))
json.dump(infos, open(OUT / "endpoints.json", "w"), indent=1)
