"""Rebuild the manuscript PDFs from saved results and published inputs."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from hashlib import file_digest
from io import BytesIO
from pathlib import Path

FIGURES = Path(__file__).resolve().parent
REPO = FIGURES.parents[1]
SNAPSHOT = "2c0d45154db390e9a68e3992c22f4c50948070d4"
MECH31K = REPO / "Experiments/data/mech31k.csv.gz"

# Later benchmark plots read the intermediate tables written by generate_refresh.
SCRIPTS = (
    ("schematics/fig1.py",),
    ("schematics/fig1_locality.py", "--mech31k", MECH31K),
    ("figures/rebuild_locality.py",),
    ("schematics/si_tasks.py",),
    ("schematics/si_tokenizers.py",),
    ("schematics/si_combination.py",),
    ("schematics/si_sketching.py",),
    ("schematics/si_stereo.py",),
    ("figures/recording_external_figure.py", "--synrfp", REPO),
    ("figures/external_sources_figure.py",),
    ("figures/selection_replay_figure.py", "--synrfp", REPO),
    ("figures/generate_refresh.py", "--synrfp", REPO),
    ("figures/classification_endpoints_figure.py",),
    ("figures/bitbirch_sweep_figure.py",),
    ("figures/yield_paired.py",),
    ("figures/paired_single_test_figure.py",),
    ("figures/generate_context_attribution.py", REPO),
    ("figures/yield_context_si_figures.py",),
    ("figures/chemistry_cases_yield_figures.py",),
    ("figures/generate_target_dependence.py", REPO),
    ("studies/condition_ranking/condition_ranking_plot.py",),
    ("figures/condition_parity.py",),
)


def reproduce(output):
    """Stage pinned inputs, render PDFs and publish the checked output directory."""
    expected = {
        path.relative_to(FIGURES)
        for section in ("main", "si")
        for path in (FIGURES / section).rglob("*.pdf")
    }
    if not expected:
        raise ValueError("the checkout is missing its reference PDFs")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".synrfp-figures-", dir=output.parent
    ) as tmp:
        print(f"Reading figure inputs from SynRFP {SNAPSHOT[:8]}", flush=True)
        blob = subprocess.check_output(
            [
                "git",
                "-C",
                str(REPO),
                "archive",
                "--format=tar.gz",
                SNAPSHOT,
                "paper/data",
                "paper/code/studies/attribution/results/3bbcf24",
            ]
        )
        with tarfile.open(fileobj=BytesIO(blob)) as archive:
            archive.extractall(tmp, filter="data")
        stage = Path(tmp) / "paper"
        shutil.copytree(
            FIGURES / "code",
            stage / "code",
            ignore=shutil.ignore_patterns("__pycache__"),
            dirs_exist_ok=True,
        )
        provenance = json.loads((stage / "data/locality/provenance.json").read_bytes())
        with MECH31K.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != provenance["source_sha256"]:
                raise ValueError("Mech31k input failed checksum verification")

        plots = stage / "figures"
        for path in expected:
            (plots / path).parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, MPLBACKEND="Agg")
        for script, *args in SCRIPTS:
            print(f"Rendering {script}", flush=True)
            subprocess.run(
                [sys.executable, stage / "code" / script, *args],
                cwd=stage,
                env=env,
                check=True,
            )

        generated = {path.relative_to(plots) for path in plots.rglob("*.pdf")}
        if generated != expected:
            missing = ", ".join(map(str, sorted(expected - generated))) or "none"
            extra = ", ".join(map(str, sorted(generated - expected))) or "none"
            raise ValueError(
                f"PDF inventory differs (missing: {missing}, extra: {extra})"
            )
        if stray := sorted(
            path
            for path in plots.rglob("*")
            if path.is_file() and path.relative_to(plots) not in generated
        ):
            raise ValueError(f"Unexpected figure output: {stray[0].relative_to(plots)}")
        for relative in expected:
            with (plots / relative).open("rb") as stream:
                if stream.read(5) != b"%PDF-":
                    raise ValueError(f"Invalid PDF: {relative}")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"output already exists: {output}")
        plots.rename(output)
    print(f"Rebuilt {len(generated)} PDFs in {output}.")


def main():
    """Run the saved-score PDF replay into a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="a new directory")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"output already exists: {args.output}")
    try:
        reproduce(args.output.absolute())
    except (
        OSError,
        ValueError,
        subprocess.CalledProcessError,
        tarfile.TarError,
    ) as error:
        parser.exit(1, f"Reproduction failed: {error}\n")


if __name__ == "__main__":
    main()
