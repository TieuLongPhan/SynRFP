"""Compare structurally unresolved reference rows conservatively to the eligible candidates."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from rdkit import RDLogger

from audit_nicolit_refusals import comparable_pairs, row_potential
from audit_scaffolds import CANDIDATES
from audit_sources import (
    benchmark_rosters, candidate_rows, canonical_keys, heavy_atoms,
    released_reaction, rows, sha256, split_sides,
)


def audit(args):
    RDLogger.DisableLog("rdApp.*")
    sources = {name: records for name, _, _, records in candidate_rows(args.input_dir)
               if name in CANDIDATES}
    assert set(sources) == set(CANDIDATES)
    by_product_composition = defaultdict(dict)
    for name, records in sources.items():
        for reaction, _ in records:
            sides = split_sides(reaction)
            elements = {heavy_atoms(side) for arr in comparable_pairs(sides)
                        for side in (arr[0], arr[-1])}
            for signature in elements:
                by_product_composition[signature][name, reaction] = sides
    scope = {}
    for audit_json in args.audit_json:
        for receipt in json.loads(audit_json.read_text())["benchmark_tables"]:
            if receipt["unresolved_rows"]:
                old = scope.setdefault(receipt["roster"], receipt["sha256"])
                assert old == receipt["sha256"]
    results = []
    for roster, _, path, pin in benchmark_rosters(args.run_root, args.request94_inputs):
        if roster not in scope:
            continue
        digest = sha256(path)
        assert digest == scope[roster] and (pin is None or digest == pin)
        for i, row in enumerate(rows(path)):
            sides = split_sides(released_reaction(row))
            comparable = by_product_composition.get(heavy_atoms(sides[-1]))
            if not comparable:
                continue
            try:
                canonical_keys(sides)
            except ValueError:
                possible = defaultdict(Counter)
                for (source, _), candidate in comparable.items():
                    for key, hit in zip(("same_roles", "all_precursors", "core"),
                                        row_potential(sides, candidate), strict=True):
                        possible[source][key] += int(hit)
                for source in sorted(sources):
                    results.append({
                        "benchmark_roster": roster,
                        "benchmark_row_0_based": i,
                        "benchmark_sha256": digest,
                        "candidate": source,
                        "same_roles_possible": possible[source]["same_roles"],
                        "all_precursors_possible": possible[source]["all_precursors"],
                        "core_possible": possible[source]["core"],
                    })
        print(roster, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--request94-inputs", type=Path, required=True)
    parser.add_argument("--audit-json", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = audit(args)
    if not results:
        raise ValueError("No strict reference gaps reproduced")
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
