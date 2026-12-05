"""Locate and verify the scalar exports used in the SynRFP manuscript."""

import argparse
import json
import subprocess
import tarfile
from hashlib import file_digest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
REVISION = "37cc5e64e6345696592d807a9c3cde5d13426a6e"
REFERENCES_REVISION = "6cc8e7fb22ee858b28610ad02a2c1b503a1f25de"
RELEASES = ROOT / "Experiments/releases"
FACTORIAL = (
    RELEASES / "56_factorial_refresh/publication_metadata/corrected_full_cohort_v1"
)
RECEIPTS = {
    "factorial": FACTORIAL / "COMPLETE.json",
    "knn": FACTORIAL / "knn_aux/COMPLETE.json",
    "main": RELEASES
    / "65_default_optimal/publication_metadata/default_optimal_v1/COMPLETE.json",
    "references": RELEASES
    / "72_completed_references/publication_metadata/20261123/MANIFEST.json",
}
# Git pins refer to the layout at publication time. Verify current checkout
# bytes against those trees independently of the directory names.
PUBLISHED = {
    "factorial": (
        REVISION,
        "Experiments/56_factorial_refresh/publication_metadata/corrected_full_cohort_v1",
    ),
    "knn": (
        REVISION,
        "Experiments/56_factorial_refresh/publication_metadata/corrected_full_cohort_v1/knn_aux",
    ),
    "main": (
        REVISION,
        "Experiments/65_default_optimal/publication_metadata/default_optimal_v1",
    ),
    "references": (
        REFERENCES_REVISION,
        "Experiments/72_completed_references/publication_metadata/20261123",
    ),
}


def verify_tree(revision: str, original: str, current: Path) -> None:
    """Compare a relocated release directory to its immutable Git snapshot."""
    archive = subprocess.check_output(["git", "archive", revision, original], cwd=ROOT)
    with TemporaryDirectory() as temp:
        with tarfile.open(fileobj=BytesIO(archive)) as source:
            source.extractall(temp, filter="data")
        subprocess.run(
            [
                "git",
                "diff",
                "--no-index",
                "--no-ext-diff",
                "--name-status",
                "--",
                str(Path(temp) / original),
                str(current),
            ],
            cwd=ROOT,
            check=True,
        )


def verify_receipt(receipt: Path, base: Path | None = None) -> int:
    """Check each exported file digest listed by the study's own receipt."""
    record = json.loads(receipt.read_text(encoding="utf-8"))
    if receipt.name == "MANIFEST.json":
        hashes = {name: item["sha256"] for name, item in record["source_files"].items()}
    elif receipt.name == "AUDIT.json":
        hashes = record["outputs_sha256"]
    else:
        hashes = record["exported_outputs_sha256"]
    for name, expected in hashes.items():
        path = (base or receipt.parent) / name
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
        try:
            for name in names:
                revision, original = PUBLISHED[name]
                receipt = RECEIPTS[name]
                verify_tree(revision, original, receipt.parent)
                verified = verify_receipt(receipt)
                if name == "references":
                    base = receipt.parent
                    verified += verify_receipt(
                        base / "barrier_statistical_inputs/AUDIT.json", base
                    )
                    verified += verify_receipt(
                        base / "dmpnn/grouped_cyclo_gdb7/AUDIT.json"
                    )
                print(
                    f"{name} matches {revision[:8]}. Verified {verified} SHA-256 digests."
                )
        except subprocess.CalledProcessError as error:
            parser.exit(
                error.returncode, f"Could not verify {name} against {revision}.\n"
            )
        except (OSError, KeyError, ValueError, tarfile.TarError) as error:
            parser.exit(1, f"Verification failed: {error}\n")


if __name__ == "__main__":
    main()
