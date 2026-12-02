"""Request 96 inputs: row-aligned balanced/unbalanced reactions and two intermediate arms.

R = components of the unbalanced reactant side that the balanced record carries on both sides.
  ub          unbalanced record as released
  ub_copy     R also written on the product side (recorded reagents cancel, nothing else added)
  ub_removed  R deleted from the reactant side (recorded reagents unavailable to D and U)
  b_shared    balanced reactants, with unbalanced products plus the components the balanced record
              carries on both sides (the balanced record without its added by-products)
  b           balanced record as released
Components are matched as exact dot-separated SMILES strings.

Usage: python prepare.py <directory with the four raw csv.gz files>
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATASETS = {  # name: (balanced file, column, label), (unbalanced file, column, label)
    "schneider": (("schneider50k_balanced", "reactions", "y"), ("schneider50k_unbalanced", "rxn", "y")),
    "uspto50k": (("USPTO_50k_balanced", "reactions", "new_class"),
                 ("USPTO_50k_unbalanced", "reactions", "new_class")),
}


def sides(rsmi):
    parts = rsmi.split(">")
    assert len(parts) == 3, rsmi
    left = ".".join(p for p in parts[:2] if p)
    return [Counter(x for x in s.split(".") if x) for s in (left, parts[2])]


def join(left, right):
    return ".".join(sorted(left.elements())) + ">>" + ".".join(sorted(right.elements()))


def main(raw):
    meta = {}
    for name, ((bf, bc, by), (uf, uc, uy)) in DATASETS.items():
        paths = [raw / f"{f}.csv.gz" for f in (bf, uf)]
        b, u = (pd.read_csv(p) for p in paths)
        info = {"sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                "columns_b": list(b.columns), "columns_ub": list(u.columns),
                "rows_b": len(b), "rows_ub": len(u)}
        print(name, info)
        assert len(b) == len(u), "row counts differ, align by identifier before continuing"
        assert (b[by].to_numpy() == u[uy].to_numpy()).all(), "labels differ row by row"
        rows = []
        for i, (rb, ru, y) in enumerate(zip(b[bc], u[uc], u[uy])):
            br, bp = sides(rb)
            ur, up = sides(ru)
            reagents = ur & br & bp
            kept = ur - reagents
            rows.append({"row": i, "y": y, "rxn_ub": join(ur, up), "rxn_ub_copy": join(ur, up + reagents),
                         "rxn_ub_removed": join(kept if kept else ur, up), "rxn_b_shared": join(br, up + (br & bp)), "rxn_b": join(br, bp),
                         "n_reagents": sum(reagents.values()), "emptied": not kept,
                         "ub_reactants_in_b": not (ur - br), "ub_products_in_b": not (up - bp),
                         "n_added_reactants": sum((br - ur).values()),
                         "n_added_products": sum((bp - up - reagents).values())})
        table = pd.DataFrame(rows)
        out = HERE / "inputs" / f"{name}.parquet"
        table.to_parquet(out, index=False)
        info.update({k: float(table[k].mean()) for k in
                     ("ub_reactants_in_b", "ub_products_in_b", "emptied")})
        info["share_with_reagents"] = float((table.n_reagents > 0).mean())
        info["share_with_added_reactants"] = float((table.n_added_reactants > 0).mean())
        info["share_with_added_products"] = float((table.n_added_products > 0).mean())
        info["output_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
        meta[name] = info
        print(json.dumps(info, indent=2))
    (HERE / "inputs" / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
