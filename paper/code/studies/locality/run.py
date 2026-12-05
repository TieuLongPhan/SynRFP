"""Recompute the manuscript's WL locality bounds from the mapped Mech31k rows."""

import argparse
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
from itertools import count
from pathlib import Path

import numpy as np
import pandas as pd

from synrfp.graph.reaction import Reaction
from synrfp.tokenizers.wl import WLTokenizer

REPO = Path(__file__).resolve().parents[4]
REFERENCE = REPO / "paper/data/locality"
TOKENIZER = WLTokenizer(
    node_attrs=["element", "aromatic", "charge", "hcount"], edge_attrs=["order"]
)


def center_maps(reactants, products):
    """Positive map IDs whose bonds, hydrogen counts, or charges change."""
    unmapped = count(-1, -1)

    def signatures(graph):
        tags = {
            node: atom["atom_map"] or next(unmapped)
            for node, atom in graph.nodes.items()
        }
        bonds = {
            tuple(sorted((tags[i], tags[j]))): bond["order"]
            for (i, j), bond in graph.edges.items()
        }
        atoms = {
            tags[i]: (atom["hcount"], atom["charge"])
            for i, atom in graph.nodes.items()
            if tags[i] > 0
        }
        return bonds, atoms

    left, left_atoms = signatures(reactants)
    right, right_atoms = signatures(products)
    bond_edits = {
        tag
        for pair in left.keys() | right.keys()
        if left.get(pair) != right.get(pair)
        for tag in pair
        if tag > 0
    }
    atom_edits = {
        tag
        for tag in left_atoms.keys() & right_atoms.keys()
        if left_atoms[tag] != right_atoms[tag]
    }
    return bond_edits | atom_edits


def local_occurrences(graph, center):
    """Mark each token occurrence whose root is within its own radius of the center."""
    distances = {i: 0 for i, atom in graph.nodes.items() if atom["atom_map"] in center}
    queue = deque(distances)
    while queue:
        node = queue.popleft()
        for neighbor in graph.adj.get(node, ()):
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    return {
        token: [
            distances.get(i, float("inf")) <= radius
            for i, radius in sorted(occurrences)
        ]
        for token, occurrences in TOKENIZER.tokens_with_provenance(
            graph, radius=2
        ).items()
    }


def locality(row):
    index, reaction_smiles, reaction_class = row
    reactants, products = Reaction.from_rsmi(reaction_smiles)
    center = center_maps(reactants, products)
    left = local_occurrences(reactants, center)
    right = local_occurrences(products, center)

    total_surplus = lower = upper = root_order = ambiguous = classes = (
        ambiguous_classes
    ) = 0
    for token in left.keys() | right.keys():
        reactant_occ, product_occ = left.get(token, ()), right.get(token, ())
        surplus = abs(len(reactant_occ) - len(product_occ))
        if not surplus:
            continue
        remaining_side = (
            reactant_occ if len(reactant_occ) > len(product_occ) else product_occ
        )
        n_local = sum(remaining_side)
        min_local = max(0, surplus - (len(remaining_side) - n_local))
        max_local = min(surplus, n_local)
        total_surplus += surplus
        lower += min_local
        upper += max_local
        root_order += sum(remaining_side[:surplus])
        classes += 1
        if min_local != max_local:
            ambiguous += surplus
            ambiguous_classes += 1

    pooled = [*left.values(), *right.values()]
    if not total_surplus:
        raise ValueError(f"Expected a nonempty delta in Mech31k row {index}")
    left_maps = sorted(atom["atom_map"] for atom in reactants.nodes.values())
    right_maps = sorted(atom["atom_map"] for atom in products.nodes.values())
    paired = (
        left_maps == right_maps
        and 0 not in left_maps
        and len(set(left_maps)) == len(left_maps)
    )
    return {
        "all_atoms_paired": paired,
        "status": "ok",
        "surplus": total_surplus,
        "lower": lower / total_surplus,
        "upper": upper / total_surplus,
        "root_order": root_order / total_surplus,
        "ambiguous_occurrence_fraction": ambiguous / total_surplus,
        "n_classes": classes,
        "n_ambiguous_classes": ambiguous_classes,
        "union_fraction": sum(map(sum, pooled)) / sum(map(len, pooled)),
        "n_centre_atoms": len(center),
        "class": reaction_class,
    }


def summarize(frame, classes):
    widths = frame.upper - frame.lower
    return {
        "n_input": len(frame),
        "status_counts": frame.status.value_counts().to_dict(),
        "mean_lower": frame.lower.mean(),
        "mean_root_order": frame.root_order.mean(),
        "mean_upper": frame.upper.mean(),
        "median_lower": frame.lower.median(),
        "median_upper": frame.upper.median(),
        "mean_bound_width": widths.mean(),
        "fraction_reactions_exact": widths.eq(0).mean(),
        "mean_ambiguous_occurrence_fraction": frame.ambiguous_occurrence_fraction.mean(),
        "mean_union_fraction": frame.union_fraction.mean(),
        "min_class_lower": classes.lower.min(),
        "max_class_width": (classes.upper - classes.lower).max(),
        "classes": len(classes),
    }


def verify(frame, classes, summary):
    for name, result in (("per_reaction.csv", frame), ("by_class.csv", classes)):
        expected = pd.read_csv(REFERENCE / name)
        pd.testing.assert_frame_equal(
            result, expected, check_exact=False, rtol=0, atol=1e-12
        )
    expected = json.loads((REFERENCE / "summary.json").read_bytes())
    for key, value in summary.items():
        match = (
            np.isclose(value, expected[key], rtol=0, atol=1e-12)
            if isinstance(value, float)
            else value == expected[key]
        )
        if not match:
            raise ValueError(f"Recomputed summary differs from the release for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mech31k", type=Path, default=REPO / "Experiments/data/mech31k.csv.gz"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"output already exists: {args.output}")

    provenance = json.loads((REFERENCE / "provenance.json").read_bytes())
    with args.mech31k.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != provenance["source_sha256"]:
            parser.error("Mech31k source failed checksum verification")
    rows = pd.read_csv(
        args.mech31k, usecols=["original_reactions", "mechanistic_class"]
    )
    ordered_rows = rows[["original_reactions", "mechanistic_class"]].itertuples(
        name=None
    )
    if args.jobs == 1:
        computed = list(map(locality, ordered_rows))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            computed = list(executor.map(locality, ordered_rows, chunksize=64))
    frame = pd.DataFrame(computed)
    classes = frame.groupby("class", as_index=False).agg(
        n=("status", "size"),
        lower=("lower", "mean"),
        root_order=("root_order", "mean"),
        upper=("upper", "mean"),
        union=("union_fraction", "mean"),
    )
    paired = frame.pop("all_atoms_paired")
    balance = (
        frame.assign(all_atoms_paired=paired, upper_is_one=frame.upper.eq(1))
        .groupby(
            "all_atoms_paired",
            as_index=False,
        )
        .agg(
            n=("status", "size"),
            mean_lower=("lower", "mean"),
            mean_upper=("upper", "mean"),
            share_upper_one=("upper_is_one", "mean"),
            mean_pooled=("union_fraction", "mean"),
        )
    )
    expected = pd.read_csv(REFERENCE.parent / "locality_balance/summary.csv")
    pd.testing.assert_frame_equal(
        balance, expected, check_exact=False, rtol=0, atol=1e-12
    )

    summary = summarize(frame, classes)
    verify(frame, classes, summary)
    args.output.mkdir(parents=True)
    frame.to_csv(args.output / "per_reaction.csv", index=False)
    classes.to_csv(args.output / "by_class.csv", index=False)
    balance.to_csv(args.output / "by_mapping.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Verified the locality bounds for {len(frame):,} reactions and {len(classes)} classes."
    )


if __name__ == "__main__":
    main()
