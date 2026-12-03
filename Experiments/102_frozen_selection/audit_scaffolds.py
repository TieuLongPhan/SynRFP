"""Check nested product-scaffold fold admissibility without constructing features."""

import argparse
import csv
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupKFold

from audit_sources import candidate_rows, split_sides


CANDIDATES = (
    "marts_db_mechanism", "nicolit_mechanism", "metxbiodb_human_phase_ii",
    "general_scope_aryl_yield", "hte_os_suzuki_lc_area", "slap_lcms_ratio",
    "mannich_enantiomeric_excess", "chemlex_amide_conversion",
)


def scaffold(reaction):
    product = split_sides(reaction)[-1]
    molecules = [Chem.MolFromSmiles(s) for s in product.split(".")]
    if not all(molecules):
        raise ValueError("Cannot assign a scaffold to a released product")
    for mol in molecules:
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
    mol = max(molecules, key=lambda m: (m.GetNumHeavyAtoms(), Chem.MolToSmiles(m)))
    Chem.RemoveStereochemistry(mol)
    murcko = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return murcko, murcko or Chem.MolToSmiles(mol, isomericSmiles=False)


def select_rows(name, records):
    if name == "slap_lcms_ratio":
        return [(i, r, y) for i, (r, y) in enumerate(records)
                if y not in (None, "") and math.isfinite(float(y))]
    return [(i, r, y) for i, (r, y) in enumerate(records)]


def counts(name, kind, records, fit):
    selected = select_rows(name, records)
    murcko, assigned = zip(*(scaffold(reaction) for _, reaction, _ in selected), strict=True)
    groups = np.array(assigned)
    target = np.array([y for _, _, y in selected])
    classification = kind == "classification"
    if not classification:
        target = target.astype(float)
    result = {
        "source_id": name,
        "release_rows": len(records),
        "evaluation_rows": len(selected),
        "scaffold_groups": len(set(assigned)),
        "acyclic_product_rows": murcko.count(""),
        "smallest_outer_train_groups": "",
        "smallest_outer_test_rows": "",
        "smallest_inner_train_groups": "",
        "smallest_inner_test_rows": "",
        "outer_folds": 0,
        "inner_folds": 0,
        "missing_training_class_folds": 0,
        "classification_constant_test_folds": 0,
        "selector_sha256": "",
        "status": "eligible",
    }
    if len(set(assigned)) < 6:
        return result | {"status": "insufficient_groups_for_nested_fivefold"}
    outer = fit.make_folds(pd.DataFrame({"group": groups}), target, classification, "shuffled")
    outer_train_groups, outer_test_sizes, inner_train_groups, inner_test_sizes = [], [], [], []
    hasher = sha256()

    def verify(learn, valid, test):
        for array in (learn, valid, test):
            hasher.update(np.array([len(array)], dtype="<u8").tobytes())
            hasher.update(np.asarray(array, dtype="<u8").tobytes())
        if classification:
            result["missing_training_class_folds"] += int(
                np.setdiff1d(target[test], target[learn]).size > 0
            )
            result["classification_constant_test_folds"] += int(np.unique(target[test]).size == 1)

    for (repeat, fold), (learn, valid, test) in outer.items():
        verify(learn, valid, test)
        pool = np.sort(np.r_[learn, valid])
        outer_train_groups.append(np.unique(groups[pool]).size)
        outer_test_sizes.append(len(test))
        inner = GroupKFold(n_splits=5, shuffle=True, random_state=5 + 5 * repeat + fold)
        for train_local, test_local in inner.split(pool, groups=groups[pool]):
            train, check = pool[train_local], pool[test_local]
            a, b = fit.local_split(train, target, classification)
            if (np.intersect1d(groups[train], groups[check]).size or
                    np.intersect1d(groups[np.r_[train, check]], groups[test]).size):
                raise ValueError(f"Scaffold overlap within nested folds for {name}")
            verify(a, b, check)
            inner_train_groups.append(np.unique(groups[train]).size)
            inner_test_sizes.append(len(check))
    return result | {
        "smallest_outer_train_groups": min(outer_train_groups),
        "smallest_outer_test_rows": min(outer_test_sizes),
        "smallest_inner_train_groups": min(inner_train_groups),
        "smallest_inner_test_rows": min(inner_test_sizes),
        "outer_folds": len(outer),
        "inner_folds": len(inner_test_sizes),
        "selector_sha256": hasher.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--request94", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.request94.resolve() / "Experiments/94_rule_validation"))
    import fit

    RDLogger.DisableLog("rdApp.*")
    data = {name: (task, records) for name, task, _, records in candidate_rows(args.input_dir)
            if name in CANDIDATES}
    result = [counts(name, *data[name], fit) for name in CANDIDATES]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
