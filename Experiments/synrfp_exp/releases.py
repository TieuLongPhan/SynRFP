"""Locate and verify the scalar exports used in the SynRFP manuscript."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
REVISION = "37cc5e64e6345696592d807a9c3cde5d13426a6e"
EXPERIMENTS = ROOT / "Experiments"
FACTORIAL = (
    EXPERIMENTS / "56_factorial_refresh/publication_metadata/corrected_full_cohort_v1"
)
RECEIPTS = {
    "factorial": FACTORIAL / "COMPLETE.json",
    "knn": FACTORIAL / "knn_aux/COMPLETE.json",
    "main": EXPERIMENTS
    / "65_default_optimal/publication_metadata/default_optimal_v1/COMPLETE.json",
    "references": EXPERIMENTS
    / "72_completed_references/publication_metadata/20261123/MANIFEST.json",
}


def verify_receipt(receipt: Path) -> int:
    """Check each exported file digest listed by the study's own receipt."""
    record = json.loads(receipt.read_text(encoding="utf-8"))
    if receipt.name == "MANIFEST.json":
        hashes = {name: item["sha256"] for name, item in record["source_files"].items()}
    else:
        hashes = record["exported_outputs_sha256"]
    for name, expected in hashes.items():
        path = receipt.parent / name
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {path.relative_to(ROOT)}")
    return len(hashes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study", nargs="?", choices=tuple(RECEIPTS), help="show only this study"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="check the release Git tree and published SHA-256 digests",
    )
    args = parser.parse_args()
    names = [args.study] if args.study else list(RECEIPTS)
    paths = [RECEIPTS[name].parent.relative_to(ROOT) for name in names]
    for name, path in zip(names, paths):
        print(f"{name}\t{path}")
    if args.verify:
        # The references tree also contains two aggregate tables derived during
        # publication, outside MANIFEST.json's list of copied files.
        try:
            subprocess.run(
                [
                    "git",
                    "diff",
                    "--exit-code",
                    "--no-ext-diff",
                    "--name-status",
                    REVISION,
                    "--",
                    *paths,
                ],
                cwd=ROOT,
                check=True,
            )
            verified = sum(verify_receipt(RECEIPTS[name]) for name in names)
        except subprocess.CalledProcessError as error:
            parser.exit(
                error.returncode,
                f"Could not verify the selected tracked exports against {REVISION}.\n",
            )
        except (OSError, KeyError, ValueError) as error:
            parser.exit(1, f"Verification failed: {error}\n")
        print(
            f"Tracked exports match {REVISION[:8]}. Verified {verified} published SHA-256 digests."
        )


if __name__ == "__main__":
    main()
