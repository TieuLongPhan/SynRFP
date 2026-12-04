"""Summarize equality of pre-sketch WL count differences on the E1 screens."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import argparse
import importlib
import json
from collections import defaultdict
from math import fsum, sqrt
from statistics import mean
from subprocess import check_output


SOURCE_REVISION = "e2712ad3d3c63b6df29831d516e68bfc5fd09db4"
METADATA_REVISION = "654968ec04990a238c115095641ddefbf9f7957a"
STUDY = "Experiments/73_context_attribution"


def git(repo, *args):
    return check_output(["git", "-C", str(repo), *args], text=True).strip()


def class_coverage(groups, where):
    eligible = [rows for rows in groups.values() if where(rows)]
    return {"classes": len(eligible), "rows": sum(map(len, eligible))}


def has_variation(rows, field):
    return len({row[field] for row in rows}) > 1


def within_class_sd(groups, target):
    """Pooled within-class sample SD in the source yield units."""
    sse = []
    dof = 0
    for rows in groups.values():
        if len(rows) > 1:
            ys = [target(row) for row in rows]
            avg = mean(ys)
            sse.append(fsum((y - avg) ** 2 for y in ys))
            dof += len(ys) - 1
    return {"degrees_of_freedom": dof, "yield_sd": sqrt(fsum(sse) / dof) if dof else None}


def count_key(counter):
    return tuple(sorted((token, count) for token, count in counter.items() if count))


def canonical_replicate_key(record):
    return tuple(sorted(record.substrates)), record.products, record.conditions


def placement_summary(groups):
    for rows in groups.values():
        n_shared = len({row["shared"] for row in rows})
        n_pooled = len({row["pooled"] for row in rows})
        if n_shared != n_pooled:
            raise ValueError("At fixed delta, pooled and shared count variants must agree")

    multi_precursor = lambda rows: has_variation(rows, "precursor")
    varying_shared = lambda rows: has_variation(rows, "shared")
    varying_pooled = lambda rows: has_variation(rows, "pooled")
    return {
        "delta_classes": len(groups),
        "largest_delta_class": max(map(len, groups.values())),
        "repeated_delta": class_coverage(groups, lambda rows: len(rows) > 1),
        "multiple_precursor_forms": class_coverage(groups, multi_precursor),
        "multiple_intended_products": class_coverage(
            groups, lambda rows: has_variation(rows, "product")
        ),
        "multiple_recipe_component_multisets": class_coverage(
            groups, lambda rows: has_variation(rows, "recipe")
        ),
        "varying_shared_counts": class_coverage(groups, varying_shared),
        "varying_pooled_counts": class_coverage(groups, varying_pooled),
        "varying_shared_counts_and_multiple_precursor_forms": class_coverage(
            groups, lambda rows: varying_shared(rows) and multi_precursor(rows)
        ),
        "within_delta_class_yield": within_class_sd(groups, lambda row: row["yield"]),
    }


def check_records(features, records):
    classes = {place: defaultdict(list) for place in features.PLACES}
    repeats = defaultdict(list)
    for record in records:
        repeats[canonical_replicate_key(record)].append(record)
        left = features.side_counts(record.substrates)
        right = features.side_counts(record.products)
        conditions = features.side_counts(record.conditions)
        deltas = {}
        for place, reactant, product in (
            ("R", left + conditions, right),
            ("A", left + conditions, right + conditions),
            ("S", left, right),
        ):
            difference = product.copy()
            difference.subtract(reactant)
            deltas[place] = count_key(difference)
            classes[place][deltas[place]].append(
                {
                    "precursor": record.group,
                    "product": record.products,
                    "recipe": record.conditions,
                    "shared": count_key(reactant & product),
                    "pooled": count_key(reactant + product),
                    "yield": record.target,
                }
            )
        if deltas["A"] != deltas["S"]:
            raise ValueError("Common condition counts failed to cancel")
    result = {
        "rows": len(records),
        "precursor_forms": len({record.group for record in records}),
        "intended_products": len({record.products for record in records}),
        "canonical_structural_recipe_configurations": len(repeats),
        "repeated_configurations": class_coverage(repeats, lambda rows: len(rows) > 1),
        "within_repeated_configuration_yield": within_class_sd(
            repeats, lambda record: record.target
        ),
        "placements": {place: placement_summary(groups) for place, groups in classes.items()},
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synrfp-repo", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    repo = args.synrfp_repo.resolve()
    script_dir = repo / STUDY
    paths = ("synrfp", f"{STUDY}/features.py")
    if git(repo, "diff", SOURCE_REVISION, "--", *paths) or git(
        repo, "status", "--porcelain", "--", *paths
    ):
        raise ValueError("Use the unmodified E1 encoder and feature builder")
    sys.path.insert(0, str(script_dir))
    features = importlib.import_module("features")
    if Path(features.__file__).resolve() != script_dir / "features.py":
        raise RuntimeError("The feature builder must load from the E1 checkout")
    if Path(features.synrfp.__file__).resolve().parent != repo / "synrfp":
        raise RuntimeError("SynRFP must load from the E1 checkout")
    manifest = json.loads(
        git(repo, "show", f"{METADATA_REVISION}:{STUDY}/publication_metadata/e1-e2712ad3/manifest.json")
    )
    actual_versions = features.environment()
    expected_versions = manifest["environment"]
    if any(actual_versions[p] != expected_versions[p] for p in expected_versions if p != "python"):
        raise ValueError("Run the diagnostic with the pinned E1 package versions")
    receipt = {
        "worktree_revision": git(repo, "rev-parse", "HEAD"),
        "source_revision": SOURCE_REVISION,
        "e1_release_revision": METADATA_REVISION,
        "environment": actual_versions,
        "e1_environment": expected_versions,
        "input_sha256": {},
        "datasets": {},
    }
    for dataset, (name, _) in features.DATASETS.items():
        path = args.data_dir / name
        digest = features.file_sha256(path)
        if digest != manifest["feature_receipt"]["input_sha256"][name]:
            raise ValueError(f"Input SHA-256 differs from E1 receipt for {name}")
        receipt["input_sha256"][name] = digest
        receipt["datasets"][dataset] = check_records(features, features.read_records(dataset, path))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
