"""Build the benchmark figures from the published SynRFP result ledgers."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "analysis")]

import argparse
from functools import cache
from hashlib import sha256
from io import BytesIO
import json
import subprocess

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from barrier_comparison import load_barrier_comparison, summarize_effects
from benchmark_scores import build_scorecard
from refresh_figures import make_figures


ROOT = Path(__file__).resolve().parents[2]
COMMIT = "37cc5e64e6345696592d807a9c3cde5d13426a6e"
BARRIER_COMMIT = "55181ba9058380404144dc70ea5743f53962e3a0"
GROUPED_COMMIT = "445dcf5119cf4580753eb57d32c207362bb2a301"      # matched Cyclo and GDB7 grouped D-MPNN scores
GROUPED_PATH = "72_completed_references/publication_metadata/20261123/dmpnn/grouped_cyclo_gdb7"
EXPERIMENTS = "Experiments"
YIELD_CONTEXT_COMMIT = "d7039111"                              # request 98: D+U at the default design on yield
YIELD_CONTEXT = "98_continuous_default"
CONTEXT_CONFIG = "synrfp-wl-r2-b2048-parity-delta_union"
MAIN = "65_default_optimal/publication_metadata/default_optimal_v1"
FACTORIAL = "56_factorial_refresh/publication_metadata/corrected_full_cohort_v1"
REFERENCES = "72_completed_references/publication_metadata/20261123"
UTILITY = "37_ncs_clustering_utility/publication_metadata/ncs_clustering_utility_v2"
SYNCLUSTER = "35_specialist_references/syncluster/publication_metadata/full_reference_v1"
TASKS = ("classification", "clustering", "yield", "barrier", "feasibility", "reagent", "condition")
METRICS = dict(zip(TASKS, ("mcc", "ami", "r2", "rmse", "auroc", "micro_f1", "micro_f1")))
METHODS = ("synrfp_default", "synrfp_optimal", "drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm")
LABELS = dict(zip(METHODS, ("SynRFP default", "SynRFP selected", "DRFP", "cRXNFP",
                            "RDKit-d", "RDKit-s", "RXNFP-MLM")))
LABELS.update(syncat="SynCat", rxnfp_ft="RXNFP-FT", yieldbert="YieldBERT",
              yieldbert_da="YieldBERT-DA", gnan="G-NAN", dmpnn="D-MPNN")
ENDPOINTS = {
    "ecreact_1": "ECReact L1", "ecreact_2": "ECReact L2", "ecreact_3": "ECReact L3",
    "mech_1": "Mech L1", "mech_2": "Mech L2", "schneider_b": "Schneider B",
    "schneider_ub": "Schneider UB", "syntemp_r0": "SynTemp R0", "syntemp_r1": "SynTemp R1",
    "syntemp_r2": "SynTemp R2", "tpl_b": "TPL B", "tpl_ub": "TPL UB",
    "uspto50k_b": "USPTO50K B", "uspto50k_ub": "USPTO50K UB",
    "b97xd3": "B97XD3", "cyclo": "Cyclo", "e2": "E2", "e2sn2": "E2/SN2",
    "gdb7": "GDB7", "rdb7": "RDB7", "rgd1": "RGD1", "sn2": "SN2", "snar": "SNAr",
}
YIELD_PANELS = {
    "bh_random": "BH random", "bh_published_ood": "BH OOD", "suzuki_random": "Suzuki",
    "ncs_cluster_ood": "BH cluster OOD", "uspto_patent_publication_duplicate_connected": "USPTO grouped",
}

# These are the identities of an evaluation in each published cell ledger.
CELL_KEYS = {
    "classification": ["dataset", "model", "repeat", "fold"],
    "clustering": ["dataset", "population", "seed"],
    "yield": ["dataset", "protocol", "split"],
    "barrier": ["dataset", "protocol", "split", "fraction"],
    "feasibility": ["dataset", "protocol", "seed"],
    "reagent": ["dataset", "protocol", "split"],
    "condition": ["dataset", "protocol", "split"],
}
MODE_CONTRASTS = (
    ("delta", "union", "U vs D"),
    ("delta", "delta_union", "D+U vs D"),
    ("delta", "roles", "D+S vs D"),
    ("delta_union", "roles", "D+S vs D+U"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Release:
    def __init__(self, checkout, revision=COMMIT):
        self.checkout = checkout
        self.revision = revision
        self.hashes = {}

    @cache
    def read(self, path):
        relative = f"{EXPERIMENTS}/{path}"
        data = subprocess.check_output(["git", "-C", str(self.checkout), "show", f"{self.revision}:{relative}"])
        self.hashes[relative] = sha256(data).hexdigest()
        return data

    def json(self, path):
        return json.loads(self.read(path))

    def csv(self, path):
        return pd.read_csv(BytesIO(self.read(path)))

    def verify(self, directory, files):
        for name, expected in files.items():
            path = f"{directory}/{name}"
            require(sha256(self.read(path)).hexdigest() == expected, f"Checksum mismatch for {path}")



def copy_selected_as_default(frame):
    """Barriers: the selected design is the D+U default, so the default arm is the selected arm."""
    selected = frame[frame.method == METHODS[1]].assign(method=METHODS[0])
    return pd.concat([frame[frame.method != METHODS[0]], selected], ignore_index=True)


class YieldContext:
    """Yield scores of D+U at the default design, fitted on the released partitions."""

    def __init__(self, checkout):
        release = Release(checkout, YIELD_CONTEXT_COMMIT)
        receipt = release.json(f"{YIELD_CONTEXT}/COMPLETE.json")
        self.cells = release.csv(f"{YIELD_CONTEXT}/cells.csv").query("arm == 'DU'")
        self.cells = self.cells.replace({"panel": {"uspto_grouped": "uspto_patent_publication_duplicate_connected"}})
        self.summary = release.csv(f"{YIELD_CONTEXT}/summary.csv").query("arm == 'DU'")
        self.summary = self.summary.replace({"panel": {"uspto_grouped": "uspto_patent_publication_duplicate_connected"}})
        require(len(self.cells) == 69 and receipt is not None, "Incomplete D+U yield fits")
        self.hashes = release.hashes

    def replace_cells(self, cells):
        cells = cells.copy()
        rows = cells.index[cells.method == METHODS[0]]
        new = self.cells.set_index(["panel", "split"], verify_integrity=True)
        keys = pd.MultiIndex.from_frame(cells.loc[rows, ["protocol", "split"]])
        require(len(rows) == len(new) and set(keys) == set(new.index), "D+U yield partitions differ from the release")
        new = new.loc[keys]
        require(np.array_equal(cells.loc[rows, "ntest"].to_numpy(int), new.n_test.to_numpy(int)),
                "D+U yield test sizes differ from the release")
        for metric in ("r2", "mae", "rmse"):
            cells.loc[rows, metric] = new[metric].to_numpy()
        cells.loc[rows, "configuration"] = CONTEXT_CONFIG
        return cells

    def replace_summary(self, summary, panel_column):
        """Replace the mean and SD of the default arm. The cluster holdouts report ten iteration means."""
        summary = summary.copy()
        for index in summary.index[summary.method == METHODS[0]]:
            panel = summary.at[index, panel_column]
            sub = self.summary[self.summary.panel == panel]
            unit = "iteration_mean" if panel == "ncs_cluster_ood" else "split"
            row = sub[sub.aggregation_unit == unit]
            require(len(row) == 1, f"Missing D+U summary for {panel}")
            for metric in ("r2", "mae", "rmse"):
                for stat in ("mean", "sd"):
                    summary.at[index, f"{metric}_{stat}"] = row[f"{metric}_{stat}"].iloc[0]
                if f"{metric}_raw_cell_sd" in summary:
                    summary.at[index, f"{metric}_raw_cell_sd"] = sub[sub.aggregation_unit == "split"][f"{metric}_sd"].iloc[0]
            if "configuration" in summary:
                summary.at[index, "configuration"] = CONTEXT_CONFIG
        return summary


def summarize_references(release, cells, classification):
    prefix = REFERENCES
    manifest = release.json(f"{prefix}/MANIFEST.json")
    release.verify(prefix, {name: entry["sha256"] for name, entry in manifest["source_files"].items()})

    yields = release.csv(f"{prefix}/yield/summary.csv").replace({"method": {"rxnfp": "rxnfp_ft"}})
    require(len(yields) == manifest["counts"]["yield_method_panels"] == 55
            and yields.complete.all() and not yields.duplicated(["panel", "method"]).any()
            and yields.groupby("panel").method.nunique().eq(11).all(), "Incomplete yield references")

    syn = release.csv(f"{prefix}/syncat_classification/cells.csv")
    feasibility = release.csv(f"{prefix}/syncat_feasibility/per_seed.csv")
    require(len(syn) == 70 and syn.groupby("dataset").fold.nunique().eq(5).all()
            and set(syn.dataset) == set(classification.dataset), "Incomplete SynCat classification")
    require(len(feasibility) == 5 and feasibility.seed.nunique() == 5
            and feasibility.n.eq(751).all(), "Incomplete SynCat feasibility")
    syn_by_endpoint = syn.groupby("dataset").agg(
        mcc_mean=("mcc", "mean"), mcc_sd=("mcc", "std"), source_rows=("source_rows", "first")
    )
    feas_summary = {
        f"{metric}_{stat}": getattr(feasibility[metric], stat)()
        for metric in ("auroc", "mcc", "average_precision") for stat in ("mean", "std")
    }
    feas_summary = {name.replace("_std", "_sd"): value for name, value in feas_summary.items()}

    dmpnn = release.csv(f"{prefix}/dmpnn/all_matched_cells.csv")
    corrected = release.json(f"{prefix}/dmpnn/rgd1_fullrow_COMPLETE.json")
    rgd = dmpnn[dmpnn.dataset == "rgd1"]
    require(len(dmpnn) == 396 and dmpnn.job_id.nunique() == 396
            and len(rgd) == corrected["models"] == 31
            and rgd.source_rows.eq(corrected["source_rows"]).all()
            and set(rgd.result_sha256) == set(corrected["results_sha256"].values()),
            "Incomplete matched D-MPNN or RGD1 correction")

    keys = ["dataset", "target", "split"]
    default = cells[(cells.method == METHODS[0]) & (cells.target == "ea")]
    matched = default[[*keys, "protocol", "ntrain", "nval", "ntest"]].merge(
        dmpnn[[*keys, "n_train", "n_val", "n_test", "rmse", "mae", "r2"]],
        on=keys, validate="one_to_one",
    )
    require(len(matched) == len(default) == 214
            and all(matched[a].eq(matched[b]).all() for a, b in (
                ("ntrain", "n_train"), ("nval", "n_val"), ("ntest", "n_test")
            )), "D-MPNN reference does not match the fingerprint barrier partition ledger")
    # Average folds within repeat for repeated CV, and keep other partitions separate.
    repeat = matched["split"].str.extract(r"^(cv_r\d+)_f\d+$", expand=False)
    units = matched.assign(unit=repeat.fillna(matched["split"])).groupby(
        ["dataset", "protocol", "unit"]
    )[["rmse", "mae", "r2"]].mean()
    barriers = units.groupby(["dataset", "protocol"]).agg(["mean", "std"])
    barriers.columns = [f"{metric}_{'sd' if stat == 'std' else stat}" for metric, stat in barriers.columns]
    return yields, syn_by_endpoint, feas_summary, barriers


def yield_context_pairs(cells, configurations, contrasts):
    """Pair each pooled-context score with delta on the same saved yield split."""
    factors = ["tokenizer", "radius", "sketch"]
    configs = pd.DataFrame.from_dict(configurations, orient="index")
    configs = configs.loc[configs["mode"].isin(["delta", "delta_union"]), [*factors, "mode"]]
    selected = cells.loc[cells.task.eq("yield")].merge(configs, left_on="config", right_index=True,
                                                        validate="many_to_one")
    paired = selected.pivot(index=["endpoint", "regime", *factors, "fold", "seed", "test_rows"],
                            columns="mode", values="score")
    require(np.isfinite(paired.to_numpy()).all(), "Unmatched delta and pooled yield partitions")
    per_construction = paired.groupby(level=["endpoint", "regime", *factors]).agg(
        delta_r2=("delta", "mean"), delta_pooled_r2=("delta_union", "mean"),
        n_partitions=("delta", "size"),
    )
    per_construction.index = per_construction.index.set_names(["dataset", "protocol", *factors])
    per_construction["r2_difference"] = per_construction.delta_pooled_r2 - per_construction.delta_r2
    panels = per_construction.groupby(level=["dataset", "protocol"]).r2_difference
    expected = contrasts.loc[
        contrasts.task.eq("yield") & contrasts.left.eq("delta") & contrasts.right.eq("delta_union")
    ].set_index(["dataset", "protocol"]).benefit_difference.sort_index()
    require(len(expected) == 4 and panels.size().eq(18).all() and panels.mean().index.equals(expected.index)
            and np.allclose(panels.mean(), expected, rtol=0, atol=1e-12),
            "Matched yield construction means disagree with published contrasts")
    return per_construction.reset_index()


def context_score_changes(summary, configurations, contrasts):
    """Compare the same 18 construction settings in every evaluation panel."""
    factors = ["tokenizer", "radius", "sketch"]
    configs = pd.DataFrame.from_dict(configurations, orient="index")
    configs = configs.loc[configs["mode"].isin(["delta", "delta_union"]), [*factors, "mode"]]
    selected = summary.loc[summary.protocol.ne("native")].merge(
        configs, left_on="config", right_index=True, validate="many_to_one",
    )
    keys = ["task", "dataset", "protocol", "metric"]
    pairs = selected.pivot(index=[*keys, *factors], columns="mode", values="mean")
    pairs.columns.name = None
    pairs = pairs.rename(columns={"delta": "delta_mean", "delta_union": "delta_pooled_mean"})
    require(np.isfinite(pairs.to_numpy()).all(), "Missing score in matched context contrasts")
    is_barrier = pairs.index.get_level_values("task") == "barrier"
    pairs["benefit_difference"] = np.where(is_barrier, -1, 1) * (
        pairs.delta_pooled_mean - pairs.delta_mean
    )
    panels = pairs.groupby(level=keys).benefit_difference
    expected = contrasts.loc[contrasts.left.eq("delta") & contrasts.right.eq("delta_union")].set_index(
        keys
    ).benefit_difference.sort_index()
    require(panels.size().eq(18).all() and panels.mean().index.equals(expected.index)
            and np.allclose(panels.mean(), expected, rtol=0, atol=1e-12),
            "Construction-level changes disagree with published panel contrasts")
    # A shared denominator preserves the endpoint's published contrast direction,
    # while expressing RMSE differences from different datasets on a common scale.
    barrier_delta = pairs.loc[is_barrier].groupby(level=keys).delta_mean.transform("mean")
    require(barrier_delta.gt(0).all(), "Expected positive delta-only RMSE")
    pairs.loc[is_barrier, "barrier_rmse_reduction_pct"] = (
        100 * pairs.loc[is_barrier, "benefit_difference"] / barrier_delta
    )
    return pairs.reset_index()


def endpoint_preset_contrasts(summaries, blind):
    frames = []
    classification = summaries["classification"]
    for task, protocol, rows in (
        ("classification", "knn", classification[classification.model.eq("knn")]),
        ("classification", "mlp", classification[classification.model.eq("mlp")]),
        ("clustering", "known", summaries["clustering"].query("population == 'all_rows'")),
        ("clustering", "blind", blind),
    ):
        metric = METRICS[task]
        scores = rows.pivot(index="dataset", columns="method", values=f"{metric}_mean")
        default, selected = scores[METHODS[0]], scores[METHODS[1]]
        require(len(rows) == len(scores) * len(METHODS) and np.isfinite(scores.to_numpy()).all(),
                f"Incomplete {task} {protocol} comparison")
        frames.append(pd.DataFrame({"task": task, "protocol": protocol, "metric": metric,
                                    "default": default, "task_selected": selected,
                                    "difference": selected - default}).reset_index())
    return pd.concat(frames, ignore_index=True)


def prepare(release, context):
    main = release.json(f"{MAIN}/COMPLETE.json")
    factorial = release.json(f"{FACTORIAL}/COMPLETE.json")
    knn = release.json(f"{FACTORIAL}/knn_aux/COMPLETE.json")
    decisions = release.json(f"{MAIN}/DECISIONS.json")
    for folder, receipt in ((MAIN, main), (FACTORIAL, factorial), (f"{FACTORIAL}/knn_aux", knn)):
        require(receipt["phase"] == "complete", f"Incomplete release at {folder}")
        release.verify(folder, receipt["exported_outputs_sha256"])
    require(set(main["tasks"]) == set(TASKS) and main["pending_models"] == 0, "Incomplete main grid")
    require(factorial["logical_input_cells"] == 20448 and factorial["construction_configs"] == 72
            and knn["cells"] == 5040 and knn["coverage52_replacements"] == 360
            and not knn["mixed_with_MLP_rankings"], "Unexpected factorial scope")
    canonical = release.csv(f"{FACTORIAL}/cells.csv")
    require(len(canonical) == factorial["logical_input_cells"], "Factorial row count disagrees with receipt")

    summaries = {}
    cell_exports = {}
    require(decisions["one_optimum_per_task"] and set(decisions["optimal"]) == set(TASKS),
            "Expected a single selected configuration for each of the seven tasks")
    for task in TASKS:
        cells = release.csv(f"{MAIN}/{task}/cells.csv")
        scope = main["tasks"][task]
        summary = release.csv(f"{MAIN}/{task}/summary.csv")
        require(len(cells) == scope["cells"] == summary.n_cells.sum()
                and scope["phase"] == "complete"
                and np.isfinite(summary[f"{METRICS[task]}_mean"]).all(),
                f"Incomplete or invalid {task} summaries")
        require(cells.loc[cells.method == METHODS[0], "configuration"].eq(decisions["default_config"]).all()
                and cells.loc[cells.method == METHODS[1], "configuration"].eq(decisions["optimal"][task]["config"]).all(),
                f"Preset mismatch for {task}")
        if task == "barrier":
            require(decisions["optimal"][task]["config"] == CONTEXT_CONFIG, "Barrier selection is not the D+U default")
            cells, summary = copy_selected_as_default(cells), copy_selected_as_default(summary)
        elif task == "yield":
            cells, summary = context.replace_cells(cells), context.replace_summary(summary, "protocol")
        common = cells[cells.method.isin(METHODS)]
        keys = CELL_KEYS[task]
        paired = common.groupby(keys, dropna=False).method
        require(set(common.method) == set(METHODS)
                and paired.size().eq(len(METHODS)).all()
                and paired.nunique().eq(len(METHODS)).all(),
                f"Missing or duplicate fingerprint arms in the {task} evaluation grid")
        if task == "classification":
            partitions = cells.groupby(["dataset", "model", "repeat", "fold"])
            require(len(partitions) == 14 * 2 * 25 and partitions.size().eq(len(METHODS)).all()
                    and partitions.method.nunique().eq(len(METHODS)).all()
                    and partitions.split_sha256.nunique().eq(1).all()
                    and partitions.n_test.nunique().eq(1).all(),
                    "Classification fingerprints do not share the published test partitions")
        summaries[task] = summary
        # Per-evaluation scores of the seven fingerprint arms, for per-endpoint distribution figures.
        metric_cols = [c for c in ("mcc", "ami", "ari", "r2", "rmse", "mae", "auroc", "average_precision",
                                   "micro_f1", "exact_set_accuracy", "recall_at_5") if c in common.columns]
        id_cols = list(dict.fromkeys(c for c in (*keys, "protocol", "population", "method") if c in common.columns))
        frame = common[id_cols + metric_cols].dropna(axis=1, how="all")
        cell_exports[task] = frame.loc[:, ~frame.columns.duplicated()]
    require(sum(s["cells"] for s in main["tasks"].values()) == 9691, "Incorrect main result count")

    yields, syn, feasibility, barriers = summarize_references(
        release, release.csv(f"{MAIN}/barrier/cells.csv"), summaries["classification"]
    )
    yields = context.replace_summary(yields, "panel")
    blind_cells = release.csv(f"{MAIN}/clustering_blind/cells.csv")
    require(len(blind_cells) == 840
            and not blind_cells.duplicated(["method", "dataset", "seed"]).any()
            and blind_cells.groupby(["dataset", "method"]).size().eq(10).all()
            and set(blind_cells.method) == set(METHODS), "Incomplete class-count-blind grid")
    blind = blind_cells.groupby(["dataset", "method"])[
        ["ami", "ari", "nmi", "actual_clusters", "largest_cluster_fraction", "singleton_reaction_fraction"]
    ].agg(["mean", "std"])
    blind.columns = [f"{metric}_{'sd' if stat == 'std' else stat}" for metric, stat in blind.columns]
    blind = blind.reset_index()

    contrasts = release.csv(f"{FACTORIAL}/matched_factor_contrasts.csv")
    contrasts = contrasts[(contrasts.factor == "mode") & (contrasts.protocol != "native")]
    # The producer defines benefit_difference as the right arm minus the left
    # arm, with the sign reversed for RMSE. Count directions across panels.
    wins = contrasts.groupby(["task", "left", "right"]).benefit_difference.agg(
        evaluated="size", improved=lambda scores: scores.gt(0).sum()
    ).reindex(pd.MultiIndex.from_tuples(
        [(task, left, right) for task in TASKS for left, right, _ in MODE_CONTRASTS],
        names=["task", "left", "right"],
    ))
    require(not wins.isna().any().any(), "Missing matched mode contrast")
    variance = release.csv(f"{FACTORIAL}/interaction_variance.csv")
    variance = variance[variance.protocol != "native"].copy()
    variance["term"] = variance["factors"].where(variance.order == 1, "interactions")
    explained = variance.groupby(["task", "dataset", "protocol", "term"])[
        "fraction_of_between_construction_variance"
    ].sum().groupby(["task", "term"]).mean().unstack().reindex(TASKS)
    require(np.allclose(explained.sum(axis=1), 1), "Unexpected construction variance decomposition")

    # Workstation receipts contain absolute paths. Only read their tracked scalar exports.
    configurations = release.json(f"{FACTORIAL}/configurations.json")
    extras = {
        "benchmark_overview": build_scorecard(summaries, blind, yields, METHODS),
        "yield_context_pairs": yield_context_pairs(canonical, configurations, contrasts),
        "context_score_changes": context_score_changes(
            release.csv(f"{FACTORIAL}/configuration_summary.csv"), configurations, contrasts,
        ),
        "endpoint_preset_contrasts": endpoint_preset_contrasts(summaries, blind),
        "yield_cells": context.replace_cells(release.csv(f"{MAIN}/yield/cells.csv"))[
            ["dataset", "protocol", "split", "method", "r2", "mae"]],
    }
    for name, folder, filename in (
        ("utility", UTILITY, "heldout_summary.csv"), ("syncluster", SYNCLUSTER, "comparison_cells.csv"),
    ):
        receipt = release.json(f"{folder}/COMPLETE.json")
        hashes = {Path(path).name: digest for path, digest in receipt["outputs_sha256"].items()}
        require(receipt["phase"] == "complete", f"Incomplete {name} release")
        release.verify(folder, {filename: hashes[filename]})
        extras[name] = release.csv(f"{folder}/{filename}")

    for task, frame in cell_exports.items():
        extras[f"{task}_eval_cells"] = frame
    return summaries, blind, yields, syn, feasibility, barriers, wins, explained, extras


def add_factorial_ranks(release, extras):
    """Compute the rank summaries used in the benchmark plots."""
    configs = release.json(f"{FACTORIAL}/configurations.json")
    summary = release.csv(f"{FACTORIAL}/configuration_summary.csv")
    summary = summary[summary.protocol != "native"].copy()
    lower = {"rmse", "mae"}
    # rank direction depends on the metric, so rank per panel explicitly
    ranks = []
    for _, panel in summary.groupby(["task", "dataset", "protocol"]):
        ascending = panel.metric.iloc[0] in lower
        ranks.append(panel.assign(rank=panel["mean"].rank(ascending=ascending, method="average")))
    summary = pd.concat(ranks)
    task_rank = summary.groupby(["task", "config"])["rank"].mean().reset_index()
    for key in ("tokenizer", "radius", "sketch", "mode"):
        task_rank[key] = task_rank.config.map(lambda c, key=key: configs[c][key])
    names = {"wl": "WL", "morgan": "Morgan", "path": "Path", "parity": "Parity", "minhash": "MinHash", "cw": "CWS",
             "delta": "D", "union": "U", "delta_union": "D+U", "roles": "D+S"}
    # Mean rank of each factor level
    rows = []
    for key, group in (("tokenizer", ("wl", "morgan", "path")), ("radius", (2, 3)), ("sketch", ("parity", "minhash", "cw")),
                       ("mode", ("delta", "union", "delta_union", "roles"))):
        for level in group:
            sub = task_rank[task_rank[key] == level].groupby("task")["rank"].mean()
            text = f"r{level}" if key == "radius" else names[level]
            rows.append((text, *(float(f"{sub[task]:.1f}") for task in TASKS)))
    extras["factorial_levels"] = pd.DataFrame(rows, columns=["level", *TASKS])
    joint_ranks = task_rank.groupby(["task", "tokenizer", "mode"])["rank"]
    require(joint_ranks.size().eq(6).all(), "Expected two radii and three sketches per tokenizer and mode")
    extras["factorial_tokenizer_mode"] = joint_ranks.mean().reset_index(name="mean_rank")
    extras["factorial_construction_rank"] = task_rank[["task", "config", "tokenizer", "radius", "sketch", "mode", "rank"]]
    extras["factorial_best_config"] = pd.DataFrame(
        [{"task": task, **{k: configs[task_rank[task_rank.task == task].sort_values("rank").iloc[0].config][k]
                           for k in ("tokenizer", "radius", "sketch", "mode")}} for task in TASKS])


def write_values(out, summaries, blind, yields, syn, feasibility, barriers, wins, explained, extras):
    values = {}
    classification = summaries["classification"].groupby(["model", "method"]).mcc_mean.mean()
    known = summaries["clustering"].groupby(["population", "method"]).ami_mean.mean()
    blind_mean = blind.groupby("method").ami_mean.mean()
    for method, suffix in ((METHODS[0], "Default"), (METHODS[1], "Selected"), ("crxnfp", "Crxn")):
        for model, title in (("knn", "Knn"), ("mlp", "Mlp")):
            values[title + suffix] = classification[model, method]
        values["Known" + suffix] = known["all_rows", method]
        values["Shared" + suffix] = known["shared_valid_all_six", method]
        values["Blind" + suffix] = blind_mean[method]
    values["SynCatMcc"] = syn.mcc_mean.mean()
    values["SynCatAuroc"] = feasibility["auroc_mean"]
    for name, field, key in (
        ("YieldPanel", "r2_mean", ("ncs_cluster_ood", METHODS[1])),
        ("YieldPanelDefault", "r2_mean", ("ncs_cluster_ood", METHODS[0])),
        ("YieldPanelGnan", "r2_mean", ("ncs_cluster_ood", "gnan")),
        ("YieldPanelMae", "mae_mean", ("ncs_cluster_ood", METHODS[1])),
        ("YieldPanelGnanMae", "mae_mean", ("ncs_cluster_ood", "gnan")),
        ("YieldUspto", "r2_mean", ("uspto_patent_publication_duplicate_connected", METHODS[1])),
    ):
        values[name] = yields.set_index(["panel", "method"]).loc[key, field]
    grouped = summaries["barrier"].query("protocol == 'reactant_direction_group_kfold'").set_index(
        ["dataset", "protocol", "method"]
    )
    key = ("rgd1", "reactant_direction_group_kfold")
    values["RgdDefault"] = grouped.loc[(*key, METHODS[0]), "rmse_mean"]
    values["RgdSelected"] = grouped.loc[(*key, METHODS[1]), "rmse_mean"]
    values["RgdDmpnn"] = barriers.loc[key, "rmse_mean"]
    for task, prefix in (("feasibility", "Feas"), ("reagent", "Reagent"), ("condition", "Condition")):
        metric = METRICS[task]
        ss = summaries[task]
        ss = ss[ss.protocol != "native"].set_index("method")
        for method, suffix in ((METHODS[0], "Default"), (METHODS[1], "Selected")):
            values[prefix + suffix] = ss.loc[method, f"{metric}_mean"]
        if task != "feasibility":
            values[prefix + "ExactPct"] = 100 * ss.loc[METHODS[1], "exact_set_accuracy_mean"]
    values["YieldContextWins"] = wins.loc[("yield", "delta", "delta_union"), "improved"]
    paired = extras["yield_context_pairs"].groupby("protocol").r2_difference
    for protocol, suffix in (("bh_random", "BhRandom"), ("bh_published_ood", "BhOod"),
                             ("ncs_cluster_ood", "BhCluster"), ("suzuki_random", "Suzuki")):
        differences = paired.get_group(protocol)
        values[f"YieldContextEffect{suffix}"] = f"{differences.mean():.4f}"
        values[f"YieldContextPositive{suffix}"] = differences.gt(0).sum()
    values["ClusterContextWins"] = wins.loc[("clustering", "delta", "delta_union"), "improved"]
    values["ModeVarianceWins"] = explained["mode"].eq(explained.max(axis=1)).sum()
    native = extras["syncluster"].groupby("method").ami.mean()
    values["SynClusterAMI"] = native["SynCluster_native_raw"]
    values["MatchedSynRfpAMI"] = native["synrfp-wl-r2-b2048-parity-delta"]

    with (out / "values.tex").open("w") as file:
        for name, value in values.items():
            rendered = str(value) if isinstance(value, (int, np.integer, str)) else f"{value:.3f}"
            file.write(rf"\newcommand{{\Refresh{name}}}{{{rendered}}}" + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synrfp", type=Path, required=True, help="SynRFP Git checkout containing the pinned commit")
    args = parser.parse_args()
    release = Release(args.synrfp)
    context = YieldContext(args.synrfp)
    prepared = prepare(release, context)
    summaries, blind, yields, syn, feasibility, barriers, wins, explained, extras = prepared
    barrier_release = Release(args.synrfp, BARRIER_COMMIT)
    grouped_release = Release(args.synrfp, GROUPED_COMMIT)
    release_check = grouped_release.json(f"{GROUPED_PATH}/AUDIT.json")
    require(release_check["status"] == "verified" and release_check["fits"] == 10, "Unverified Cyclo and GDB7 grouped release")
    grouped_release.verify(GROUPED_PATH, release_check["outputs_sha256"])
    added = grouped_release.csv(f"{GROUPED_PATH}/summary.csv")
    added = pd.DataFrame({"dataset": added.dataset, "protocol": added.dataset + "_group_kfold",
                          **{f"{m}_{k}": added[f"{m}_{k}"] for m in ("rmse", "mae", "r2") for k in ("mean", "sd")}})
    names = barriers.index.names
    barriers = pd.concat([barriers.reset_index(), added], ignore_index=True).set_index(names)
    extras.update(load_barrier_comparison(
        barrier_release, REFERENCES, release.csv(f"{MAIN}/barrier/cells.csv"), METHODS
    ))
    per_repeat = extras["barrier_random_per_repeat"]
    extras["barrier_random_per_repeat"] = copy_selected_as_default(per_repeat).sort_values(
        ["dataset", "method", "repeat"], ignore_index=True)
    per_fit = extras["barrier_random_per_fit"]
    extras["barrier_random_per_fit"] = copy_selected_as_default(per_fit).sort_values(
        ["dataset", "method", "repeat", "fold"], ignore_index=True)
    paired = extras["barrier_random_per_repeat"].pivot(index=["dataset", "repeat"], columns="method",
                                                       values=["rmse", "mae", "r2"])
    paired.columns = [f"{method}__{metric}" for metric, method in paired.columns]
    effects, summary = summarize_effects(paired, METHODS)
    keep = effects.contrast.ne("selected_vs_default")
    extras["barrier_random_repeat_effects"] = effects[keep]
    extras["barrier_random_paired_summary"] = summary[summary.contrast.ne("selected_vs_default")]
    out = ROOT / "data/benchmark_refresh"
    figures = ROOT / "figures/si/benchmark"
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    add_factorial_ranks(release, extras)
    write_values(out, summaries, blind, yields, syn, feasibility, barriers, wins, explained, extras)
    source = out / "source_data"
    source.mkdir(exist_ok=True)
    for task, frame in summaries.items():
        frame.to_csv(source / f"{task}.csv", index=False)
    for name, frame in (
        ("class_count_blind", blind), ("yield_references", yields), ("syncat_classification", syn.reset_index()),
        ("syncat_feasibility", pd.DataFrame([feasibility])), ("dmpnn_matched", barriers.reset_index()),
        ("mode_wins", wins.reset_index()), ("construction_variance", explained.reset_index()),
        *extras.items(),
    ):
        frame.to_csv(source / f"{name}.csv", index=False)
    random_barriers = extras["barrier_random_per_repeat"].groupby(["dataset", "method"], as_index=False).agg(
        rmse_mean=("rmse", "mean")
    )
    make_figures(figures, summaries, blind, yields, feasibility, random_barriers,
                 wins, explained, extras, METHODS, LABELS, ENDPOINTS, YIELD_PANELS)
    outputs = [out / "values.tex", *source.glob("*.csv"), *figures.glob("*.pdf"), ROOT / "figures/main/construction.pdf"]
    metadata = {
        "synrfp_commit": COMMIT,
        "barrier_statistical_inputs_commit": BARRIER_COMMIT,
        "scope": "Benchmark figure regeneration from Git-pinned published results",
        "inputs_sha256": release.hashes,
        "yield_context_commit": YIELD_CONTEXT_COMMIT,
        "yield_context_inputs_sha256": context.hashes,
        "barrier_statistical_inputs_sha256": barrier_release.hashes,
        "outputs_sha256": {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                           for path in sorted(outputs)},
        "analysis_versions": {"pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
        "analysis_sha256": {
            name: sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (
                "code/figures/generate_refresh.py",
                "code/analysis/barrier_comparison.py",
                "code/analysis/benchmark_scores.py",
                "code/figures/refresh_figures.py",
                "code/molecule_plot.py",
                "code/style.py",
            )
        },
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(f"Verified scalar inputs at {COMMIT[:8]} and {BARRIER_COMMIT[:8]} and regenerated {len(outputs)} outputs.")


if __name__ == "__main__":
    main()
