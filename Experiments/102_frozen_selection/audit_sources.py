"""Check candidate release files against the frozen benchmark reaction rosters."""

import argparse
import csv
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import file_digest
import json
import math
import re
from pathlib import Path

from rdkit import Chem, RDLogger, rdBase


CLASSIFICATION_TABLES = {
    "schneider_u": ["schneider_ub"],
    "schneider_b": ["schneider_b"],
    "tpl_u": ["tpl_ub"],
    "tpl_b": ["tpl_b"],
    "uspto_50k_u": ["uspto50k_ub"],
    "uspto_50k_b": ["uspto50k_b"],
    "syntemp": ["syntemp_r0", "syntemp_r1", "syntemp_r2"],
    "ecreact": ["ecreact_1", "ecreact_2", "ecreact_3"],
    "mech": ["mech_1", "mech_2"],
}
BARRIERS = ("gdb7", "cyclo", "snar", "e2", "sn2", "e2sn2", "b97xd3", "rdb7", "rgd1")
YIELD_PANELS = {
    "bh_classic": ["bh_random", "bh_published_ood"],
    "ncs_bh": ["ncs_cluster_ood"],
    "suzuki_hte": ["suzuki_random"],
    "uspto_yield": ["uspto_grouped"],
}
ATOM = re.compile(r"\[\d*(\*|[A-Z][a-z]?|se|as|[bcnops])[^\]]*\]|(Cl|Br|[BCNOPSFIbcnops*])")
R94 = (
    "ehreact_activity", "ehreact_system", "hitea_reaction_class", "hitea_yield",
    "phosphatase_conversion", "rad6re_enthalpy", "synepd_reaction_name",
)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rows(path, delimiter=","):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return (row for batch in pq.ParquetFile(path).iter_batches() for row in batch.to_pylist())
    if path.suffix == ".xlsx":
        return workbook_rows(path)
    return delimited_rows(path, delimiter)


def workbook_rows(path):
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        values = workbook["Sheet1"].iter_rows(values_only=True)
        header = next(values)
        for row in values:
            yield dict(zip(header, row, strict=True))
    finally:
        workbook.close()


def delimited_rows(path, delimiter):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt" if path.suffix == ".gz" else "r", encoding="utf-8-sig",
                newline="") as stream:
        yield from csv.DictReader(stream, delimiter=delimiter)


def released_reaction(row):
    if "left" in row and "right" in row:
        return f"{row['left']}>>{row['right']}"
    for name in ("rxn", "reaction", "aam", "reaction_smiles"):
        if name in row:
            return row[name]
    raise KeyError("No released reaction column")


def split_sides(reaction):
    sides = re.split(r"(?<!-)>", reaction)
    if len(sides) != 3 or not sides[0] or not sides[2]:
        raise ValueError("Missing or malformed reaction sides")
    return sides


@lru_cache(maxsize=30_000)
def canonical_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Unreadable molecule")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def canonical_side(side):
    return tuple(sorted(map(canonical_molecule, side.split(".")))) if side else ()


def canonical_keys(sides):
    left, middle, right = map(canonical_side, sides)
    return (left, middle, right), (tuple(sorted(left + middle)), right), (left, right)


def benchmark_rosters(runroot, r94):
    def sources(plan):
        return json.loads((runroot / plan).read_text())["sources"]

    cls = sources("all_endpoint_factorial_full_v1/plan.json")
    barriers = sources("cross_task_factorial_v1/plan.json")
    yields = sources("request93_yield_learner_v1/PLAN.json")
    for key, endpoints in CLASSIFICATION_TABLES.items():
        yield f"classification/{key}", endpoints, Path(cls[key]["table"]), None
    for key in BARRIERS:
        yield f"barrier/{key}", [key], Path(barriers[key]["table"]), None
    for key, endpoints in YIELD_PANELS.items():
        yield f"yield/{key}", endpoints, Path(yields[key]["table"]), yields[key]["sha256"]
    r94_complete = json.loads((r94.parent / "COMPLETE.json").read_text())
    pins = r94_complete["input_sha256"]
    for key in R94:
        stem = f"{key}.parquet"
        yield f"request94/{key}", [key], r94 / stem, pins[stem]


def dot_join(values):
    return ".".join(x for x in values if x)


def candidate_rows(folder):
    path = folder / "az_no_rdkit.csv"
    if path.exists():
        az = [(f"{r['reactant_smiles']}>{dot_join(r[k] for k in ('base_smiles','solvent_smiles'))}>{r['product_smiles']}",
               r["yield"]) for r in rows(path)]
        yield "az_eln", "regression", (path,), az

    paths = (folder / "Experimentalist_HTE_SURF.csv.csv", folder / "ML_HTE_SURF.csv")
    if all(p.exists() for p in paths):
        merged = []
        for p in paths:
            for r in rows(p):
                left = dot_join(r[k] for k in ("startingmat_1_smiles", "startingmat_2_smiles"))
                middle = dot_join(r[k] for k in ("reagent_1_smiles", "catalyst_smiles", "solvent_1_smiles", "solvent_2_smiles"))
                merged.append((f"{left}>{middle}>{r['product_1_smiles']}", r["product_1_area%"]))
        yield "minerva_nickel_suzuki", "regression", paths, merged

    path = folder / "marts_db_v1_5_mechanisms.csv"
    if path.exists():
        marts = [(f"{r['Substrate_smiles']}>>{r['Product_smiles']}", r["Reaction_type"]) for r in rows(path)]
        yield "marts_db_mechanism", "classification", (path,), marts

    path = folder / "metxbiodb_19365341_metxbiodb.csv"
    if path.exists():
        original = list(rows(path))
        data = [metx_record(r) for r in original]
        yield "metxbiodb_reaction_type", "classification", (path,), data
        phase_two = [record for r, record in zip(original, data)
                     if r["biotransformation_type"] == "Human Phase II"]
        yield "metxbiodb_human_phase_ii", "classification", (path,), phase_two

    yield from additional_candidates(folder)
    paths = (folder / "rhea-reaction-smiles.tsv", folder / "rhea_ec")
    if all(p.exists() for p in paths):
        ecs = defaultdict(set)
        for row in rows(paths[1], "\t"):
            if row["DIRECTION"] == "LR":
                ecs[row["RHEA_ID"]].add(row["ID"].split(".")[0])
        merged = []
        with paths[0].open(newline="") as stream:
            for rid, reaction in csv.reader(stream, delimiter="\t"):
                if rid in ecs and len(ecs[rid]) == 1:
                    merged.append((reaction, next(iter(ecs[rid]))))
        yield "rhea_ec_main_class", "classification", paths, merged


def metx_record(row):
    def inchi_to_smiles(value):
        if not value:
            return ""
        mol = Chem.MolFromInchi(value)
        return Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else ""

    left = inchi_to_smiles(row["substrate_inchi"])
    right = inchi_to_smiles(row["prod_inchi"])
    return f"{left}>>{right}", row["reaction_type"]


def reaction_record(row, substrates, products, agents, target):
    left = dot_join(row[k] for k in substrates)
    middle = dot_join(row[k] for k in agents if row[k] != "NoSolvent")
    right = dot_join(row[k] for k in products)
    return f"{left}>{middle}>{right}", row[target]


def additional_candidates(folder):
    definitions = (
        ("general_scope_aryl_yield", "regression", "general_aryl-scope-ligand.csv",
         ("electrophile_smiles", "nucleophile_smiles"), ("product_smiles",), ("ligand_smiles",), "yield"),
        ("aichemeco_amide_hte_yield", "regression", "aichemeco_amide_hte.csv",
         ("sub_1_smiles", "sub_2_smiles"), ("product_smiles",), ("condition_SMILES",), "yield"),
        ("hte_os_suzuki_lc_area", "regression", "hte_os_suzuki.csv",
         ("startingmat_1_smiles", "startingmat_2_smiles"), ("product_1_smiles",),
         ("reagent_1_smiles", "catalyst_smiles", "ligand_smiles", "solvent_1_smiles", "solvent_2_smiles"),
         "product_1_area%"),
        ("slap_lcms_ratio", "regression", "slap_S1.csv",
         ("Aldehyde 1", "bifunctional reagent", "Aldehyde 2"), ("Product",), (), "lcms_ratio"),
        ("chemlex_amide_conversion", "regression", "chemlex_Chemlex_Acidamine_Wetlab_Data.xlsx",
         ("Acid", "Amine"), ("Products",), ("Reagents", "Solvent"), "Conversion"),
        ("mannich_enantiomeric_excess", "regression", "mannich_dataset.csv",
         ("electrophile", "nucleophile"), ("product",), ("organocatalyst",), "ee"),
    )
    for name, kind, file, substrates, products, agents, target in definitions:
        path = folder / file
        if path.exists():
            data = [reaction_record(r, substrates, products, agents, target) for r in rows(path)]
            yield name, kind, (path,), data

    classification = folder / "nic_NiCOlit.csv"
    structures = folder / "nic_NiCOlit_for_ORD.csv"
    if classification.exists() and structures.exists():
        source = list(rows(classification))
        mapped = list(rows(structures))
        if len(mapped) != sum(r["review"] == "Research_Article" for r in source):
            raise ValueError("NiCOlit source and ORD candidate populations diverge")
        byrow = {int(r[""]): r for r in mapped}
        for i, row in enumerate(source):
            if i in byrow:
                for field in ("substrate", "effective_coupling_partner", "product"):
                    if row[field] != byrow[i][field]:
                        raise ValueError(f"NiCOlit rows fail exact input concordance at row {i}, column {field}")
        records = [reaction_record(byrow[i] | {"mechanism": source[i]["Mechanism"]},
                                   ("substrate", "effective_coupling_partner"), ("product",),
                                   ("smi_catalyst_precursor", "smi_solvent", "effective_reagents",
                                    "smi_effective_ligand"), "mechanism") for i in sorted(byrow)]
        yield "nicolit_mechanism", "classification", (classification, structures), records


def scan_candidate(records):
    indexes = [defaultdict(set) for _ in range(3)]
    labels = Counter()
    refused = 0
    for index, (reaction, label) in enumerate(records):
        labels[label] += 1
        try:
            keys = canonical_keys(split_sides(reaction))
        except ValueError:
            refused += 1
        else:
            for lookup, key in zip(indexes, keys):
                lookup[key].add(index)
    return indexes, labels, refused


@lru_cache(maxsize=50_000)
def heavy_atoms(side):
    atoms = Counter((group1 or group2).capitalize() for group1, group2 in ATOM.findall(side))
    atoms.pop("H", None)
    return tuple(sorted(atoms.items()))


def lookup_matches(sides, lookups, candidate_products, candidate_elements):
    left, middle, right = sides
    # Canonicalization preserves each non-hydrogen element count. This quick
    # reference-side screen avoids parsing products that cannot match a candidate.
    if heavy_atoms(right) not in candidate_elements:
        return None
    right_parts = canonical_side(right)
    if right_parts not in candidate_products:
        return None
    left_parts = canonical_side(left)
    middle_parts = canonical_side(middle)
    cores = (left_parts, right_parts)
    union = (tuple(sorted(left_parts + middle_parts)), right_parts)
    keys = ((left_parts, middle_parts, right_parts), union, cores)
    rev = ((right_parts, middle_parts, left_parts), union[::-1], cores[::-1])
    return [lk.get(k, set()) | lk.get(r, set()) for lk, k, r in zip(lookups, keys, rev)]


def audit(folder, runroot, r94, output, selected):
    RDLogger.DisableLog("rdApp.*")
    specs, indexes = {}, [defaultdict(set) for _ in range(3)]
    for name, kind, paths, records in candidate_rows(folder):
        if selected and name not in selected:
            continue
        lookups, labels, refused = scan_candidate(records)
        specs[name] = {
            "task": kind,
            "released_files_sha256": {p.name: sha256(p) for p in paths},
            "rows": len(records),
            "target_classes": len(labels) if kind == "classification" else None,
            "missing_targets": labels.get("", 0) if kind == "classification" else sum(
                count for target, count in labels.items() if target in (None, "") or not math.isfinite(float(target))
            ),
            "distinct_structural_keys": len(lookups[2]),
            "unresolved_rows": refused,
        }
        for all_keys, cand_keys in zip(indexes, lookups):
            for key, idxs in cand_keys.items():
                all_keys[key].update((name, idx) for idx in idxs)
    if not specs or (selected and set(specs) != set(selected)):
        raise ValueError(f"Candidate inputs are missing: {set(selected or ()) - set(specs)}")
    benchmarks, overlaps = [], []
    candidate_products = {side for lookup in indexes for key in lookup for side in (key[0], key[-1])}
    candidate_elements = {heavy_atoms(".".join(side)) for side in candidate_products}
    output.mkdir(parents=True, exist_ok=True)
    for roster, endpoints, table, pin in benchmark_rosters(runroot, r94):
        observed = sha256(table)
        if pin and observed != pin:
            raise ValueError(f"Benchmark pin mismatch: {roster}")
        counts = Counter()
        matched = [[Counter(), defaultdict(set)] for _ in range(3)]
        for row in rows(table):
            reaction = released_reaction(row)
            counts["rows"] += 1
            try:
                sides = split_sides(reaction)
                hits = lookup_matches(sides, indexes, candidate_products, candidate_elements)
            except ValueError:
                counts["unresolved_rows"] += 1
                continue
            if hits is None:
                counts["product_prescreen_exclusions"] += 1
                continue
            for (benchmark_counts, candidate_sets), matches in zip(matched, hits):
                for name, idx in matches:
                    candidate_sets[name].add(idx)
                benchmark_counts.update({name for name, _ in matches})
        benchmarks.append({
            "roster": roster, "endpoints": endpoints, "source_file": table.name,
            "sha256": observed, "rows": counts["rows"],
            "unresolved_rows": counts["unresolved_rows"],
            "product_prescreen_exclusions": counts["product_prescreen_exclusions"],
        })
        for name in sorted(specs):
            entry = {"candidate": name, "benchmark_roster": roster}
            for mode, (benchmark_counts, candidate_sets) in zip(
                ("same_roles", "all_precursors", "reactant_product_only"), matched
            ):
                entry[f"{mode}_benchmark_rows"] = benchmark_counts[name]
                entry[f"{mode}_candidate_rows"] = len(candidate_sets[name])
            overlaps.append(entry)
        print(roster, counts["rows"], "rows", counts["unresolved_rows"], "unresolved", flush=True)
        receipt = {"rdkit": rdBase.rdkitVersion, "candidates": specs, "benchmark_tables": benchmarks}
        with (output / "overlap.csv.tmp").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(overlaps[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(overlaps)
        (output / "overlap.csv.tmp").replace(output / "overlap.csv")
        (output / "audit.json.tmp").write_text(json.dumps(receipt, indent=2) + "\n")
        (output / "audit.json.tmp").replace(output / "audit.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--request94-inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate", action="append", default=[])
    args = parser.parse_args()
    audit(args.input_dir, args.run_root, args.request94_inputs, args.out, args.candidate)


if __name__ == "__main__":
    main()
