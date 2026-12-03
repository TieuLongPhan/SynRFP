"""Publish metadata for an eligible audit and construct the eight local-only input tables."""

import argparse
from collections import Counter
import csv
from importlib.metadata import version
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import RDLogger

from audit_scaffolds import CANDIDATES, select_rows
from audit_sources import candidate_rows, canonical_keys, sha256, split_sides


AUDITS = ("expanded", "phaseii", "mannich", "chemlex")
REQUEST = "5b4648929683c1ab8a47acf10087783680843e68"
CONFIRMED_SOURCE_COMMIT = "a723a922532822fb0a07c82320aed023b335046c"
MIDDLE_FIELD_SOURCES = {
    "nicolit_mechanism", "chemlex_amide_conversion", "general_scope_aryl_yield",
    "hte_os_suzuki_lc_area", "mannich_enantiomeric_excess",
}
NI_REFUSALS = [281, 282, 283, 617, 1656]
PROFILES = ("same_roles", "all_precursors", "reactant_product_only")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load_audit(input_dir):
    counts = {}
    pinned_rosters = None
    for group in AUDITS:
        folder = input_dir / f"audit_{group}"
        evidence = json.loads((folder / "audit.json").read_text())
        rosters = [r["roster"] for r in evidence["benchmark_tables"]]
        if len(set(rosters)) != len(rosters) or len(rosters) != 29:
            raise ValueError(f"Incomplete overlap audit in {folder}")
        observed_rosters = {r["roster"]: (r["sha256"], r["rows"])
                            for r in evidence["benchmark_tables"]}
        if pinned_rosters is not None and observed_rosters != pinned_rosters:
            raise ValueError(f"Reference rosters changed between audits in {folder}")
        pinned_rosters = observed_rosters
        overlap = read_csv(folder / "overlap.csv")
        for name, observed in evidence["candidates"].items():
            if name not in CANDIDATES:
                continue
            selected = [r for r in overlap if r["candidate"] == name]
            if sorted(r["benchmark_roster"] for r in selected) != sorted(rosters):
                raise ValueError(f"Incomplete source overlap audit for {name}")
            for profile in PROFILES:
                if any(int(r[f"{profile}_candidate_rows"]) for r in selected):
                    raise ValueError(f"Source overlap for {name} under {profile}")
            counts[name] = observed
    for filename in ("reference_refusals_overlap_bound.csv", "audit_nicolit/refusals_overlap_bound.csv"):
        bound = read_csv(input_dir / filename)
        if not bound or any(int(value) for row in bound for key, value in row.items()
                            if key.endswith("_possible") or key == "malformed_reference_splits"):
            raise ValueError(f"Unresolved overlap bound in {filename}")
    return counts


def local_table(filename, source, kind):
    field_type = pa.string() if kind == "classification" else pa.float64()
    positions, reactions, target = zip(*source, strict=True)
    frame = pa.table({"source_row": pa.array(positions, type=pa.int64()),
                      "rxn": pa.array(reactions, type=pa.string()),
                      "y": pa.array(target if kind == "classification" else [float(x) for x in target],
                                    type=field_type)})
    if filename.exists():
        if not pq.read_table(filename).equals(frame):
            raise ValueError(f"Changed data under frozen local path {filename}")
    else:
        tmp = filename.with_suffix(".tmp")
        pq.write_table(frame, tmp, compression="zstd")
        if not pq.read_table(tmp).equals(frame):
            raise ValueError(f"Parquet round-trip differed for {filename}")
        tmp.replace(filename)
    return sha256(filename)


def release(args):
    RDLogger.DisableLog("rdApp.*")
    evidence = load_audit(args.input_dir)
    candidates = {row["candidate"]: row for row in read_csv(args.candidates)}
    splits = {row["source_id"]: row for row in read_csv(args.input_dir / "scaffold_folds.csv")}
    args.local_tables.mkdir(parents=True, exist_ok=True)
    sources = []
    for name, kind, files, original in candidate_rows(args.input_dir):
        if name not in CANDIDATES:
            continue
        scope, receipt, folds = candidates[name], evidence[name], splits[name]
        if folds["status"] != "eligible" or (folds["outer_folds"], folds["inner_folds"]) != ("25", "125"):
            raise ValueError(f"Invalid nested fold receipt for {name}")
        pins = {p.name: sha256(p) for p in files}
        assert pins == receipt["released_files_sha256"]
        chosen = select_rows(name, original)
        assert len(original) == receipt["rows"] == int(folds["release_rows"])
        assert len(chosen) == int(folds["evaluation_rows"]) >= 500
        chosen_rows = {i for i, _, _ in chosen}
        missing = [i for i in range(len(original)) if i not in chosen_rows]
        assert len(missing) == receipt["missing_targets"]
        nclasses = len({y for _, _, y in chosen}) if kind == "classification" else None
        assert kind == "regression" or nclasses == receipt["target_classes"] >= 5
        counts, strict_refusals = set(), []
        for pos, reaction, _ in chosen:
            try:
                counts.add(canonical_keys(split_sides(reaction))[0])
            except ValueError:
                strict_refusals.append(pos)
        assert strict_refusals == (NI_REFUSALS if name == "nicolit_mechanism" else [])
        assert len(strict_refusals) == receipt["unresolved_rows"]
        out = {
            "source_id": name,
            "task": kind,
            "rows": len(chosen),
            "released_rows": len(original),
            "released_file_sha256s": pins,
            "release_url": scope["primary_source"],
            "classes": nclasses,
            "distinct_canonical_reactions_readable": len(counts),
            "distinct_canonical_reactant_product_pairs_readable": receipt["distinct_structural_keys"],
            "canonical_overlap": 0,
            "agent_convention": scope["roles_and_target"],
            "middle_policy": "both" if any(split_sides(r)[1] for _, r, _ in chosen) else "as_released",
            "target_absent_release_rows": missing,
            "strict_refusal_rows": strict_refusals,
            "smallest_outer_train_groups": int(folds["smallest_outer_train_groups"]),
            "scaffold_groups": int(folds["scaffold_groups"]),
            "selector_sha256": folds["selector_sha256"],
            "table_sha256": local_table(args.local_tables / f"{name}.parquet", chosen, kind),
        }
        if name == "nicolit_mechanism":
            out["literal_precursor_rows"] = [1656]
            out["strict_refusal_side"] = {str(pos): "left" if pos == 1656 else "middle" for pos in strict_refusals}
        sources.append(out)
    if set(CANDIDATES) != {s["source_id"] for s in sources} or Counter(s["task"] for s in sources) != {
        "classification": 3, "regression": 5,
    }:
        raise ValueError("Eight eligible independent sources are required")
    manifest = {
        "schema": "synrfp-request102a-eligible-source-list-v1",
        "status": "eligible_source_list",
        "approval_status": "awaiting_paper_agent_confirmation",
        "request_commit": REQUEST,
        "benchmark_rosters": 29,
        "feature_calculations": 0,
        "model_fits": 0,
        "parquet_writer_pyarrow": version("pyarrow"),
        "sources": sorted(sources, key=lambda item: (item["task"], item["source_id"])),
    }
    if args.confirmed_source_commit:
        explicit = {entry["source_id"] for entry in sources if entry["middle_policy"] == "both"}
        if explicit != MIDDLE_FIELD_SOURCES:
            raise ValueError("Explicit middle fields differ from the confirmed roster")
        manifest["approval_status"] = "confirmed"
        manifest["confirmation"] = {
            "confirmed_source_commit": args.confirmed_source_commit,
            "scope": "Sources, source rows, file hashes and scaffold folds",
            "primary_middle_policy": "reactants",
            "sensitivity_middle_policy": "both",
        }
        for entry in sources:
            if entry["source_id"] in MIDDLE_FIELD_SOURCES:
                entry["middle_policy"] = "reactants"
                entry["middle_policy_sensitivity"] = "both"
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--local-tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--confirmed-source-commit", choices=[CONFIRMED_SOURCE_COMMIT])
    args = parser.parse_args()
    contents = json.dumps(release(args), indent=2, allow_nan=False) + "\n"
    if args.out.exists() and args.out.read_text() != contents:
        raise ValueError("Cannot replace an existing eligible-source manifest")
    args.out.write_text(contents)


if __name__ == "__main__":
    main()
