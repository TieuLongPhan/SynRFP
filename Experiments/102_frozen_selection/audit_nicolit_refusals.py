"""Bound overlap for NiCOlit source rows with an unreadable RDKit component."""

import argparse
from collections import Counter
import csv
from pathlib import Path

from rdkit import RDLogger

from audit_sources import (
    benchmark_rosters, candidate_rows, canonical_keys, canonical_side, heavy_atoms,
    released_reaction, rows, sha256, split_sides,
)


def comparable_pairs(sides):
    left, middle, right = sides
    merged = ".".join(x for x in (left, middle) if x)
    return sides, (merged, right), (left, right)


def check_pair(left, right):
    """False proves nonidentity, True leaves a potentially matching side."""
    if heavy_atoms(left) != heavy_atoms(right):
        return False
    try:
        return canonical_side(left) == canonical_side(right)
    except ValueError:
        return True


def row_potential(sides, candidate):
    modes = []
    for bench, source in zip(comparable_pairs(sides), comparable_pairs(candidate)):
        reverse = (source[-1], *source[1:-1], source[0])
        matches = any(all(check_pair(x, y) for x, y in zip(bench, ordered))
                      for ordered in (source, reverse))
        modes.append(matches)
    return modes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--request94-inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    _, _, _, source = next(x for x in candidate_rows(a.input_dir) if x[0] == "nicolit_mechanism")
    refusals = {}
    for i, (reaction, _) in enumerate(source):
        sides = split_sides(reaction)
        try:
            canonical_keys(sides)
        except ValueError:
            refusals[i] = sides
    if len(refusals) != 5:
        raise ValueError(f"Expected 5 pinned source refusals, found {len(refusals)}")
    results = []
    plausible_products = {
        heavy_atoms(side)
        for raw in refusals.values()
        for candidate in comparable_pairs(raw)
        for side in (candidate[0], candidate[-1])
    }
    for roster, _, table, pin in benchmark_rosters(a.run_root, a.request94_inputs):
        digest = sha256(table)
        if pin and digest != pin:
            raise ValueError(f"Benchmark pin mismatch: {roster}")
        matches = {idx: Counter() for idx in refusals}
        bad_reference_splits = 0
        for row in rows(table):
            reaction = released_reaction(row)
            try:
                sides = split_sides(reaction)
            except ValueError:
                bad_reference_splits += 1
                continue
            if heavy_atoms(sides[-1]) not in plausible_products:
                continue
            for idx, reference in refusals.items():
                count = row_potential(sides, reference)
                for mode, exists in zip(("same_roles", "all_precursors", "core"), count):
                    matches[idx][mode] += int(exists)
        for idx, counts in matches.items():
            results.append({
                "source_row_0_based": idx,
                "benchmark_roster": roster,
                "benchmark_sha256": digest,
                "malformed_reference_splits": bad_reference_splits,
                "same_roles_possible": counts["same_roles"],
                "all_precursors_possible": counts["all_precursors"],
                "core_possible": counts["core"],
            })
        print(roster, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()
