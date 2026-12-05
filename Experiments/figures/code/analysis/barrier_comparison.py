"""Verify the released barrier scores and calculate descriptive contrasts."""

import numpy as np
import pandas as pd

DATASETS = ("b97xd3", "cyclo", "e2", "e2sn2", "gdb7", "rdb7", "rgd1", "sn2", "snar")
PRIMARY_REFERENCE_DATASETS = ("cyclo", "gdb7")
METRICS = ("rmse", "mae", "r2")
COUNTS = ("n_train", "n_validation", "n_test")
CONTRASTS = {
    "default_vs_drfp": ("synrfp_default", "drfp"),
    "selected_vs_default": ("synrfp_optimal", "synrfp_default"),
    "dmpnn_vs_selected": ("dmpnn", "synrfp_optimal"),
}
STATISTICS = "barrier_statistical_inputs"
ANNOTATED_SPLITS = r"cv_r[0-4]_f[0-4]"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_tables(left, right, keys, columns, message):
    """Require the same unique keys, scores and provenance across two ledgers."""
    left = left.set_index(keys, verify_integrity=True).sort_index()[columns]
    right = right.set_index(keys, verify_integrity=True).sort_index()[columns]
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, rtol=1e-12, atol=1e-12)
    except AssertionError as error:
        raise ValueError(message) from error


def validate_fits(scores, methods):
    expected = pd.MultiIndex.from_product(
        [DATASETS, (*methods, "dmpnn"), range(5), range(5)],
        names=["dataset", "method", "repeat", "fold"],
    ).sort_values()
    actual = scores.set_index(expected.names, verify_integrity=True).sort_index().index
    require(actual.equals(expected), "Incomplete barrier fit grid")
    split_ids = "cv_r" + scores.repeat.astype(str) + "_f" + scores.fold.astype(str)
    require(scores.split.equals(split_ids.rename("split")), "Unexpected barrier fold IDs")
    require(np.isfinite(scores[list(METRICS)].to_numpy()).all(), "Nonfinite barrier metrics")
    require(scores[["rmse", "mae"]].gt(0).all().all(), "Invalid error metrics")
    require(scores[list(COUNTS)].gt(0).all().all(), "Missing barrier split counts")
    fit_groups = scores.groupby(["dataset", "split"])
    require(fit_groups[[*COUNTS, "target"]].nunique(dropna=False).eq(1).all().all()
            and fit_groups.units.nunique().eq(1).all(),
            "Methods do not share the reported targets, units or fold sizes")

    fingerprints = scores[scores.method.ne("dmpnn")]
    fingerprint_hashes = fingerprints.groupby(["dataset", "split"]).split_sha256.nunique()
    require(fingerprint_hashes.eq(1).all() and fingerprints.split_sha256.notna().all(),
            "Fingerprint split hashes disagree")
    primary = scores[scores.dataset.isin(PRIMARY_REFERENCE_DATASETS)]
    require(primary.split_sha256.notna().all()
            and primary.groupby(["dataset", "split"]).split_sha256.nunique().eq(1).all(),
            "Missing shared split hashes for Cyclo or GDB7")
    anchors = primary[primary.method.isin(["drfp", "dmpnn"])]
    require(anchors.rows_sha256.notna().all()
            and anchors.groupby(["dataset", "split"]).rows_sha256.nunique().eq(1).all(),
            "DRFP and D-MPNN row hashes disagree for Cyclo or GDB7")


def verify_ledgers(release, references, scores, old_fingerprint_cells):
    count_names = dict(zip(("ntrain", "nval", "ntest"), COUNTS))
    keys = ["dataset", "method", "split"]
    fields = ["target", "units", "configuration", "split_sha256", "rows_sha256"]
    expected_fp = old_fingerprint_cells[
        old_fingerprint_cells.split.str.fullmatch(ANNOTATED_SPLITS, na=False)
        & old_fingerprint_cells.fraction.fillna(1).eq(1)
    ][[*keys, *METRICS, *count_names, *fields]].copy()
    expected_fp["target"] = expected_fp.target.fillna(
        expected_fp.dataset.map(lambda dataset: "G_act" if dataset == "cyclo" else "ea")
    )
    expected_fp = expected_fp.rename(columns=count_names)
    compare_tables(
        scores[scores.method.ne("dmpnn")], expected_fp, keys, [*METRICS, *COUNTS, *fields],
        "Released fingerprint scores disagree with the prior benchmark ledger",
    )

    reference = scores[scores.method.eq("dmpnn")]
    primary = release.csv(f"{references}/dmpnn/primary14_random_5x5_cells.csv").rename(
        columns={**count_names, "result_sha256": "source_result_sha256"}
    )
    compare_tables(
        reference[reference.dataset.isin(PRIMARY_REFERENCE_DATASETS)], primary,
        ["dataset", "split"], [*METRICS, *COUNTS, "split_sha256", "rows_sha256", "source_result_sha256"],
        "Restored Cyclo or GDB7 fingerprints and D-MPNN reference receipts disagree",
    )
    later = release.csv(f"{references}/dmpnn/all_matched_cells.csv")
    later = later[
        later.target.eq("ea") & later.dataset.isin(DATASETS)
        & later.split.str.fullmatch(ANNOTATED_SPLITS, na=False)
    ].rename(columns={"n_val": "n_validation", "result_sha256": "source_result_sha256"})
    compare_tables(
        reference[~reference.dataset.isin(PRIMARY_REFERENCE_DATASETS)], later,
        ["dataset", "split"], [*METRICS, *COUNTS, "source_result_sha256"],
        "Released D-MPNN scores disagree with the corrected reference ledger",
    )


def repeat_scores(scores, release, references):
    keys = ["dataset", "method", "repeat"]
    groups = scores.groupby(keys)
    means = groups[list(METRICS)].mean().assign(n_folds=groups.size()).reset_index()
    recorded = release.csv(f"{references}/{STATISTICS}/per_repeat_mean_scores.csv")
    compare_tables(means, recorded, keys, [*METRICS, "n_folds"], "Barrier repeat means disagree")
    paired = means.pivot(index=["dataset", "repeat"], columns="method", values=list(METRICS))
    paired.columns = [f"{method}__{metric}" for metric, method in paired.columns]
    supplied = release.csv(f"{references}/{STATISTICS}/paired_repeat_scores_wide.csv")
    keys = ["dataset", "repeat"]
    require(set(supplied.columns) == set(keys) | set(paired.columns),
            "Unexpected methods or metrics in paired barrier table")
    compare_tables(paired.reset_index(), supplied, keys, list(paired.columns),
                   "Paired barrier table disagrees with fold means")
    return means, paired


def summarize_effects(paired, methods):
    """Positive reductions favour the first method; repeat ranges describe spread."""
    dmpnn_best = paired.dmpnn__rmse.lt(
        paired[[f"{method}__rmse" for method in methods]].min(axis=1)
    )
    frames = []
    for contrast, (method, comparator) in CONTRASTS.items():
        rmse = paired[f"{comparator}__rmse"] - paired[f"{method}__rmse"]
        mae = paired[f"{comparator}__mae"] - paired[f"{method}__mae"]
        r2 = paired[f"{method}__r2"] - paired[f"{comparator}__r2"]
        frames.append(pd.DataFrame({
            "contrast": contrast,
            "method": method,
            "comparator": comparator,
            "rmse_reduction": rmse,
            "rmse_reduction_pct": 100 * rmse / paired[f"{comparator}__rmse"],
            "mae_reduction": mae,
            "mae_reduction_pct": 100 * mae / paired[f"{comparator}__mae"],
            "r2_increase": r2,
            "dmpnn_best_rmse": dmpnn_best,
        }, index=paired.index).reset_index())
    effects = pd.concat(frames, ignore_index=True)
    groups = effects.groupby(["dataset", "contrast", "method", "comparator"], sort=False)
    summary = groups.agg(
        repeats=("rmse_reduction", "size"),
        mean_rmse_reduction=("rmse_reduction", "mean"),
        mean_rmse_reduction_pct=("rmse_reduction_pct", "mean"),
        min_rmse_reduction_pct=("rmse_reduction_pct", "min"),
        max_rmse_reduction_pct=("rmse_reduction_pct", "max"),
        rmse_wins=("rmse_reduction", lambda values: values.gt(0).sum()),
        mean_mae_reduction=("mae_reduction", "mean"),
        mean_mae_reduction_pct=("mae_reduction_pct", "mean"),
        min_mae_reduction_pct=("mae_reduction_pct", "min"),
        max_mae_reduction_pct=("mae_reduction_pct", "max"),
        mae_wins=("mae_reduction", lambda values: values.gt(0).sum()),
        mean_r2_increase=("r2_increase", "mean"),
        min_r2_increase=("r2_increase", "min"),
        max_r2_increase=("r2_increase", "max"),
        r2_wins=("r2_increase", lambda values: values.gt(0).sum()),
        dmpnn_best_rmse_repeats=("dmpnn_best_rmse", "sum"),
    ).reset_index()
    return effects, summary


def load_barrier_comparison(release, references, old_fingerprint_cells, methods):
    manifest = release.json(f"{references}/MANIFEST.json")
    envelope = manifest["barrier_statistical_inputs"]
    release.verify(references, envelope["files_sha256"])
    release.verify(references, manifest["additional_primary14_random_cv"]["files_sha256"])
    release_check = release.json(f"{references}/{STATISTICS}/AUDIT.json")
    require(release_check["phase"] == "complete" and release_check["per_fit_scores"] == envelope["per_fit_scores"] == 1800
            and release_check["repeat_mean_rows"] == envelope["per_repeat_means"] == 360
            and release_check["paired_dataset_repeat_rows"] == envelope["paired_dataset_repeat_rows"] == 45,
            "Barrier release counts disagree")
    require(all(envelope["files_sha256"].get(path) == digest
                for path, digest in release_check["outputs_sha256"].items()),
            "Barrier record and release checksums disagree")
    scores = release.csv(f"{references}/{STATISTICS}/per_fit_scores.csv")
    validate_fits(scores, methods)
    verify_ledgers(release, references, scores, old_fingerprint_cells)
    means, paired = repeat_scores(scores, release, references)
    effects, summary = summarize_effects(paired, methods)
    return {
        "barrier_random_per_fit": scores,
        "barrier_random_per_repeat": means,
        "barrier_random_repeat_effects": effects,
        "barrier_random_paired_summary": summary,
    }
