"""Regenerate SynRFP manuscript figures and tables in a new output directory."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from hashlib import file_digest
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parent
MECH31K = REPO / "Experiments/data/mech31k.csv.gz"

# Each script lists the files it is expected to regenerate. The benchmark
# refresh runs first where later scripts consume its source_data tables.
STEPS = {
    "locality": (
        ("schematics/fig1.py", "figures/main/synrfp_overview.pdf"),
        ("schematics/fig1_locality.py", "figures/main/fig1_locality.pdf"),
        ("schematics/si_locality.py", "figures/si/locality/example.tex"),
        (
            "figures/rebuild_locality.py",
            "figures/si/locality/bounds.pdf",
            "data/locality/values.tex",
        ),
        ("schematics/si_tasks.py", "figures/si/si_tasks.pdf"),
        ("schematics/si_tokenizers.py", "figures/si/si_tokenizers.pdf"),
        ("schematics/si_combination.py", "figures/si/si_combination.pdf"),
        ("schematics/si_sketching.py", "figures/si/si_sketching.pdf"),
        ("schematics/si_stereo.py", "figures/si/si_stereo.pdf"),
    ),
    "recording": (
        ("figures/recording_external_figure.py", "figures/main/recording_external.pdf"),
        (
            "figures/external_sources_figure.py",
            "figures/si/external_sources.pdf",
            "data/external_sources/table.tex",
        ),
        ("figures/selection_replay_figure.py", "figures/si/selection_replay.pdf"),
    ),
    "benchmark": (
        (
            "figures/generate_refresh.py",
            "figures/main/construction.pdf",
            "figures/si/benchmark/construction_detail.pdf",
            "figures/si/benchmark/factor_spread.pdf",
            "figures/si/benchmark/regression.pdf",
            "figures/si/benchmark/task_overview.pdf",
            "data/benchmark_refresh/metadata.json",
        ),
        (
            "figures/classification_endpoints_figure.py",
            "figures/si/benchmark/classification_endpoints.pdf",
            "figures/si/benchmark/clustering_ranks.pdf",
            "figures/si/benchmark/barrier_endpoints.pdf",
        ),
        ("figures/bitbirch_sweep_figure.py", "figures/si/benchmark/bitbirch_sweep.pdf"),
        ("figures/bitbirch_examples.py", "figures/si/bitbirch_examples.tex"),
        ("figures/yield_paired.py", "figures/si/benchmark/yield_paired.pdf"),
        (
            "figures/paired_single_test_figure.py",
            "figures/si/benchmark/paired_single_test.pdf",
        ),
        (
            "figures/witness_figures.py",
            "figures/si/witness_magnitude.tex",
            "figures/si/witness_feasibility.tex",
            "figures/si/witness_barriers.tex",
        ),
        (
            "figures/chemistry_cases_figures.py",
            "figures/si/held_out.tex",
            "figures/si/chemistry_drfp.tex",
            "figures/si/label_definitions.tex",
        ),
        ("figures/sn2_examples_figure.py", "figures/si/sn2_examples.tex"),
        ("figures/stereo_ecreact_figure.py", "figures/si/stereo_ecreact.tex"),
    ),
    "attribution": (
        (
            "figures/generate_context_attribution.py",
            "figures/main/context_attribution.pdf",
            "data/context_attribution/values.tex",
        ),
        (
            "figures/yield_context_si_figures.py",
            "figures/si/yield_context_panels.pdf",
            "figures/si/yield_context_splits.pdf",
        ),
        ("figures/chemistry_cases_yield_figures.py", "figures/si/chemistry_yield.pdf"),
    ),
    "targets": (
        (
            "figures/generate_target_dependence.py",
            "figures/main/target_dependence_main.pdf",
            "data/target_dependence/enzymemap_values.tex",
        ),
        (
            "figures/target_figures.py",
            "figures/si/enzymemap_cases.tex",
            "figures/si/target_gains.tex",
        ),
    ),
    "ranking": (
        ("studies/condition_ranking/run.py", "figures/main/condition_ranking.pdf"),
        ("figures/condition_parity.py", "figures/si/condition_parity.pdf"),
    ),
    "tables": (
        ("tables/barrier_groups_table.py", "data/clustering_barrier/barrier_table.tex"),
        ("tables/its_barrier_table.py", "data/its_barriers/its_table.tex"),
        ("tables/bitbirch_table.py", "data/benchmark_refresh/bitbirch.tex"),
        ("tables/barrier_dmpnn_table.py", "data/neural_comparison/dmpnn_table.tex"),
        (
            "tables/significance_table.py",
            "data/method_comparison/significance_table.tex",
        ),
        ("tables/yield_learner_table.py", "data/yield_learner/yield_rf.tex"),
        ("tables/width_table.py", "data/width_control/table.tex"),
        ("tables/target_tests_table.py", "data/target_dependence/target_tests.tex"),
        ("tables/invariance_table.py", "data/invariance/perturbation.tex"),
        ("tables/stagewise_ceiling_table.py", "data/stagewise_ceiling/stagewise.tex"),
    ),
}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def script_args(script, args):
    if script in {"schematics/fig1_locality.py", "schematics/si_locality.py"}:
        return ["--mech31k", str(MECH31K)]
    if script in {
        "figures/generate_refresh.py",
        "figures/recording_external_figure.py",
        "figures/selection_replay_figure.py",
    }:
        return ["--synrfp", str(REPO)]
    if script in {
        "figures/generate_context_attribution.py",
        "figures/generate_target_dependence.py",
    }:
        return [str(REPO)]
    if script == "studies/condition_ranking/run.py":
        if args.refit_ranking:
            return ["--synrfp", str(REPO), "--source-csv", str(args.refit_ranking)]
        return ["--plot-only"]
    return []


def reproduce(args):
    sections = tuple(STEPS) if args.section == "all" else (args.section,)
    if "locality" in sections:
        provenance = json.loads((PAPER / "data/locality/provenance.json").read_bytes())
        if sha256(MECH31K) != provenance["source_sha256"]:
            raise ValueError("Mech31k input failed checksum verification")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg")
    with tempfile.TemporaryDirectory(prefix=".synrfp-", dir=output.parent) as temp:
        stage = Path(temp) / "paper"
        shutil.copytree(
            PAPER / "code", stage / "code", ignore=shutil.ignore_patterns("__pycache__")
        )
        shutil.copytree(PAPER / "data", stage / "data")
        for directory in (
            "figures/main",
            "figures/si/benchmark",
            "figures/si/locality",
        ):
            (stage / directory).mkdir(parents=True)

        generated = set()
        for section in sections:
            for script, *products in STEPS[section]:
                for relative in products:
                    (stage / relative).unlink(missing_ok=True)
                print(f"[{section}] {script}", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        str(stage / "code" / script),
                        *script_args(script, args),
                    ],
                    cwd=stage,
                    env=env,
                    check=True,
                )
                for relative in products:
                    if (
                        not (stage / relative).is_file()
                        or not (stage / relative).stat().st_size
                    ):
                        raise ValueError(f"{script} did not generate {relative}")
                generated.update(products)

        if args.refit_ranking:
            reference = json.loads(
                (PAPER / "data/condition_ranking/metadata.json").read_bytes()
            )
            for stem in ("predictions", "substrate_regret", "summary"):
                name = f"data/condition_ranking/{stem}.csv"
                if sha256(stage / name) != reference["sha256"][name]:
                    raise ValueError(
                        f"Refitted scores differ from the published CSV: {name}"
                    )
                generated.add(name)

        manifest = {
            "sections": sections,
            "python": sys.version.split()[0],
            "ranking": "refitted" if args.refit_ranking else "saved scores",
            "outputs_sha256": {
                name: sha256(stage / name) for name in sorted(generated)
            },
        }
        (stage / "reproduction.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    print(f"Regenerated {len(generated)} checked artifacts in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", nargs="?", default="all", choices=("all", *STEPS))
    parser.add_argument(
        "--output", type=Path, required=True, help="a directory that does not exist"
    )
    parser.add_argument(
        "--refit-ranking",
        type=Path,
        metavar="PINNED_ASSAY_CSV",
        help="rerun the held-out alcohol experiment from the checksum-verified source assay",
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"output already exists: {args.output}")
    if args.refit_ranking:
        if args.section not in {"ranking", "all"}:
            parser.error("--refit-ranking requires the ranking or all section")
        args.refit_ranking = args.refit_ranking.resolve()
    try:
        reproduce(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Reproduction failed: {error}\n")


if __name__ == "__main__":
    main()
