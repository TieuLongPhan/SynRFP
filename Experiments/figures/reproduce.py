"""Rebuild the manuscript PDFs from saved results and published inputs."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FIGURES = Path(__file__).resolve().parent
REPO = FIGURES.parents[1]
DATA = REPO / "Experiments/data/paper"
SCHEMATIC_PDFS = (
    "main/fig1_locality.pdf",
    "main/synrfp_overview.pdf",
    "si/si_combination.pdf",
    "si/si_sketching.pdf",
    "si/si_stereo.pdf",
    "si/si_tasks.pdf",
    "si/si_tokenizers.pdf",
)

# Later benchmark plots read the intermediate tables written by generate_refresh.
SCRIPTS = (
    ("figures/rebuild_locality.py",),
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
        stage = Path(tmp) / "paper"
        shutil.copytree(DATA, stage / "data")
        shutil.copytree(
            FIGURES / "code",
            stage / "code",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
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
        expected_plots = expected - {Path(relative) for relative in SCHEMATIC_PDFS}
        if generated != expected_plots:
            missing = ", ".join(map(str, sorted(expected_plots - generated))) or "none"
            extra = ", ".join(map(str, sorted(generated - expected_plots))) or "none"
            raise ValueError(
                f"PDF inventory differs (missing: {missing}, extra: {extra})"
            )
        if stray := sorted(
            path
            for path in plots.rglob("*")
            if path.is_file() and path.relative_to(plots) not in generated
        ):
            raise ValueError(f"Unexpected figure output: {stray[0].relative_to(plots)}")
        for relative in SCHEMATIC_PDFS:
            shutil.copyfile(FIGURES / relative, plots / relative)
        for relative in expected:
            with (plots / relative).open("rb") as stream:
                if stream.read(5) != b"%PDF-":
                    raise ValueError(f"Invalid PDF: {relative}")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"output already exists: {output}")
        plots.rename(output)
    print(
        f"Rebuilt {len(generated)} plots and copied {len(SCHEMATIC_PDFS)} manuscript "
        f"schematics into {output}."
    )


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
    ) as error:
        parser.exit(1, f"Reproduction failed: {error}\n")


if __name__ == "__main__":
    main()
