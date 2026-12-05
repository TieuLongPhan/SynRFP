"""Reproduce Request 93 Part D from sealed single-test predictions."""
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
RUNS = Path.home() / ".local/share/synrfp-runs"
RELEASE = HERE.parent / "65_default_optimal/publication_metadata/default_optimal_v1"
OUTPUT = HERE / "publication_metadata/yield_learner_v1"
REQUEST = "cdce252821370d85022e249559d7af21bfd0a0b2"
BASE_RELEASE = "3e81301c12c4d697895b23e419f5b7c37644dc51"
SYN = ("synrfp_default", "synrfp_optimal")
BASELINES = ("drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm")
FINGERPRINTS = SYN + BASELINES
COMPARISONS = tuple(product(SYN, BASELINES))
BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 0
TASKS = {
    "feasibility": ("feasibility_frea_v1", "external_expert_fixed_test", 751, range(5)),
    "reagent": ("reagent_prediction_v1", "native", 14215, range(42, 47)),
    "condition": ("condition_prediction_v1", "native", 65946, range(42, 47)),
}


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def check(valid, message):
    if not valid:
        raise ValueError(message)


def close(observed, expected):
    return bool(np.isclose(observed, float(expected), rtol=0, atol=1e-12))


class Archive:
    def __init__(self):
        self.hashes = {}
        self.release = read(self.pin(RELEASE / "COMPLETE.json"))
        self.factorial_plan, self.factorial_sha = self.load_plan("cross_task_factorial_v1")

    def pin(self, path, expected=None):
        path = Path(path)
        if str(path) not in self.hashes:
            self.hashes[str(path)] = sha(path)
        if expected is not None:
            check(self.hashes[str(path)] == expected, f"Hash mismatch: {path}")
        return path

    def load_plan(self, study):
        root = RUNS / study
        expected = read(self.pin(root / "plan_seal.json"))["sha256"]
        return read(self.pin(root / "plan.json", expected)), expected

    def cells(self, task, protocol, seeds):
        relative = f"{task}/cells.csv"
        path = self.pin(RELEASE / relative, self.release["exported_outputs_sha256"][relative])
        with path.open(newline="") as handle:
            rows = [row for row in csv.DictReader(handle) if row["protocol"] == protocol]
        expected = set(product(seeds, FINGERPRINTS))
        indexed = {(int(row["seed"]), row["method"]): row for row in rows}
        check(len(rows) == len(expected) and indexed.keys() == expected,
              f"Unexpected released grid: {task}")
        return indexed

    def model(self, cell, plan_path, plan_hash):
        path = self.pin(cell["source_result_path"], cell["source_result_sha256"])
        result = read(path)
        identity = result.get("identity", result)
        selected = cell["method"] == "synrfp_optimal"
        expected = self.factorial_sha if selected else plan_hash
        check(identity["plan_sha256"] == expected, f"Wrong model plan: {path}")
        source_seed = identity["seed"] if "seed" in identity else identity["split"]["seed"]
        check(source_seed == int(cell["seed"]), f"Wrong model seed: {path}")
        if selected:
            check(self.factorial_plan["pinned_files"][str(plan_path)] == plan_hash,
                  f"Selected model used a different population plan: {path}")
        return result, Path(result.get("attempt_directory", path.parent))

    def artifact(self, model, name):
        result, directory = model
        hashes = result["artifacts_sha256"] if "artifacts_sha256" in result else result["artifacts"]
        return self.pin(directory / name, hashes[name])


def selectors(path, expected_keys):
    with np.load(path, allow_pickle=False) as archive:
        check(set(archive.files) == set(expected_keys), f"Unexpected selectors: {path}")
        rows = {key: archive[key] for key in expected_keys}
    check(all(ix.ndim == 1 and ix.dtype.kind in "iu" for ix in rows.values()),
          f"Invalid selector shape or dtype: {path}")
    return rows


def verify_selection(archive, model, name, reference):
    path = archive.artifact(model, name)
    actual = selectors(path, reference)
    check(all(np.array_equal(actual[key], reference[key]) for key in reference),
          f"Changed partition membership or ordering: {path}")


def holm(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def placements(y, probability):
    pos, neg = probability[y], probability[~y]
    wins = (pos[:, None] > neg).astype(float) + 0.5 * (pos[:, None] == neg)
    return wins.mean(axis=1), wins.mean(axis=0)


def delong(left, right):
    diff_pos, diff_neg = (a - b for a, b in zip(left, right))
    delta = diff_pos.mean()
    variance = diff_pos.var(ddof=1) / len(diff_pos) + diff_neg.var(ddof=1) / len(diff_neg)
    if variance == 0:
        return float(delta), float(delta == 0)
    return float(delta), float(2 * norm.sf(abs(delta) / np.sqrt(variance)))


def mcnemar(correct_a, correct_b):
    a_only = int(np.count_nonzero(correct_a & ~correct_b))
    b_only = int(np.count_nonzero(correct_b & ~correct_a))
    total = a_only + b_only
    p = binomtest(a_only, total).pvalue if total else 1.0
    return a_only, b_only, float(p)


def feasibility(archive, root, plan, plan_hash, cells, seeds, n_test):
    pinned = plan["population_files"]
    path = archive.pin(plan["rows"], pinned[plan["rows"]])
    reference = selectors(path, ("train", "validation", "calibration", "expert"))
    outcomes = pd.read_csv(archive.pin(plan["expert_outcomes"], pinned[plan["expert_outcomes"]]),
                           usecols=["row_id", "y"], dtype={"row_id": str}, keep_default_na=False)
    inputs = pd.read_csv(archive.pin(plan["input_table"], pinned[plan["input_table"]]),
                         usecols=["row_id"], dtype=str, keep_default_na=False)
    ids = inputs.iloc[reference["expert"]]["row_id"]
    check(len(ids) == n_test and ids.is_unique and
          np.array_equal(ids.to_numpy(), outcomes["row_id"].to_numpy()) and
          set(outcomes["y"]) == {0, 1}, "Expert row or label mismatch")
    y = outcomes["y"].to_numpy(dtype=bool)
    rows = []
    for seed in seeds:
        models = {}
        for fp in FINGERPRINTS:
            cell = cells[seed, fp]
            check(cell["split"] == "expert_fixed", "Unexpected expert split")
            model = archive.model(cell, root / "plan.json", plan_hash)
            result, directory = model
            verify_selection(archive, model, "selection.npz", reference)
            with np.load(archive.artifact(model, "probabilities.npz"), allow_pickle=False) as saved:
                probability = saved["expert"]
            check(probability.shape == y.shape and probability.dtype == np.float32 and
                  np.all((probability >= 0) & (probability <= 1)), f"Invalid expert scores: {directory}")
            threshold = read(archive.artifact(model, "calibration_decision.json"))
            cutoff = threshold["threshold"]
            metrics = result.get("expert_metrics", result.get("metrics"))
            check(threshold["expert_outcomes_used"] is False and cutoff == metrics["threshold"],
                  f"Changed expert cutoff: {directory}")
            decision = probability >= cutoff
            confusion = (np.sum(~y & ~decision), np.sum(~y & decision),
                         np.sum(y & ~decision), np.sum(y & decision))
            auroc = roc_auc_score(y, probability)
            influence = placements(y, probability)
            check(confusion == tuple(metrics[key] for key in ("tn", "fp", "fn", "tp")) and
                  all(close(auroc, value) for value in
                      (metrics["auroc"], cell["auroc"], influence[0].mean())),
                  f"Expert metric replay failed: {directory}")
            models[fp] = (influence, decision == y, auroc, cutoff)
        for fp, base in COMPARISONS:
            a, ca, auc_a, cutoff_a = models[fp]
            b, cb, auc_b, cutoff_b = models[base]
            delta, p = delong(a, b)
            common = dict(task="feasibility", split="expert_fixed", seed=seed, n_seeds=1,
                          fingerprint=fp, baseline=base, n_test=n_test)
            rows.append(dict(common, test="delong_auroc", score_fingerprint=auc_a,
                             score_baseline=auc_b, observed_delta=delta, p_value=p))
            a_only, b_only, p = mcnemar(ca, cb)
            rows.append(dict(common, test="mcnemar_exact_accuracy", score_fingerprint=ca.mean(),
                             score_baseline=cb.mean(), observed_delta=(a_only - b_only) / n_test,
                             p_value=p, threshold_fingerprint=cutoff_a, threshold_baseline=cutoff_b,
                             only_fingerprint_correct=a_only, only_baseline_correct=b_only))
    return rows


def row_counts(predictions, n_test, vocabulary, truth, total):
    label_index = {label: i for i, label in enumerate(vocabulary)}
    check(len(label_index) == len(vocabulary) and len(label_index), "Invalid vocabulary")
    coords = [(i, label_index[label]) for i, labels in enumerate(truth)
              for label in labels if label in label_index]
    true_row, true_column = np.asarray(coords, dtype=np.intp).reshape(-1, 2).T
    size = len(vocabulary)
    check(predictions.shape == (n_test, size), "Wrong prediction matrix shape")
    check(predictions.dtype == np.uint8 and np.all(predictions <= 1), "Invalid prediction bits")
    hit = predictions[true_row, true_column]
    tp = np.bincount(true_row, weights=hit, minlength=n_test)
    return np.column_stack((tp, predictions.sum(axis=1) + total))


def load_multilabel(archive, model, n_test, n_labels):
    result, directory = model
    if "artifacts" in result:
        cutoff = result["threshold"]
        values = np.load(archive.artifact(model, "test_probability.npy"),
                         mmap_mode="r", allow_pickle=False)
        check(values.dtype == np.float32 and values.shape == (n_test, n_labels),
              f"Invalid reagent probability layout: {directory}")
        thresholds = np.empty(values.shape, dtype=np.uint8)
        for start in range(0, n_test, 1024):
            selection = slice(start, start + 1024)
            block = values[selection]
            check(np.all((block >= 0) & (block <= 1)), f"Invalid probabilities: {directory}")
            thresholds[selection] = block >= cutoff
        return thresholds

    decision = read(archive.artifact(model, "validation_decision.json"))
    cutoff = result["threshold"] if "threshold" in result else result["evaluation_details"]["threshold"]
    check(decision["threshold"] == cutoff and decision["heldout_conditions_used"] is False,
          f"Changed validation cutoff: {directory}")
    with np.load(archive.artifact(model, "test_predictions.npz"), allow_pickle=False) as saved:
        raw = saved["pred"]
        check(saved["n_labels"].item() == n_labels and raw.dtype == np.uint8 and
              raw.shape == (n_test, (n_labels + 7) // 8), f"Invalid compact predictions: {directory}")
    check(n_labels % 8 == 0 or np.all((raw[:, -1] % (1 << (8 - n_labels % 8))) == 0),
          f"Nonzero prediction padding: {directory}")
    return np.unpackbits(raw, axis=1, count=n_labels)


def f1(sizes):
    return 2 * sizes[..., 0::2] / np.maximum(1, sizes[..., 1::2])


def bootstrap(counts, n_draws=BOOTSTRAPS, seed=BOOTSTRAP_SEED):
    n_rows, n_columns = counts.shape
    draws = np.empty((n_draws, n_columns // 2))
    rng = np.random.default_rng(seed)
    probability = np.full(n_rows, 1 / n_rows)
    with threadpool_limits(limits=4, user_api="blas"):
        for start in range(0, n_draws, 32):
            stop = min(start + 32, n_draws)
            weights = rng.multinomial(n_rows, probability, size=stop - start)
            draws[start:stop] = f1(weights @ counts)
    return draws


def multilabel(archive, task, root, plan, plan_hash, cells, seeds, n_test):
    source = plan if task == "reagent" else plan["source"]
    pinned = plan["pinned_files"]
    all_targets = read(archive.pin(source["targets"], pinned[source["targets"]]))
    table = pd.read_csv(archive.pin(source["table"], pinned[source["table"]]),
                        usecols=["row_id", "native_split"], dtype=str, keep_default_na=False)
    check(len(table) == len(all_targets) == plan["rows"], f"Source row count mismatch: {task}")
    splits = {entry["seed"]: entry for entry in plan["splits"] if entry["protocol"] == "native"}
    counts, order = [], []
    common_test = None
    for seed in seeds:
        split = splits[seed]
        path = archive.pin(split["path"], pinned[split["path"]])
        reference = selectors(path, ("train", "validation", "test"))
        index = reference["test"]
        native = table.iloc[index]
        check(len(native) == n_test and native["row_id"].is_unique and
              (native["native_split"] == "test").all() and len(np.unique(index)) == n_test and
              not np.isin(index, np.concatenate((reference["train"], reference["validation"]))).any(),
              f"Invalid native test rows: {task} {seed}")
        if common_test is None:
            common_test = index
        check(np.array_equal(common_test, index), f"Unexpected between-seed test order: {task}")
        truth = [set(all_targets[i]) for i in index]
        total = np.asarray([len(labels) for labels in truth], dtype=np.int64)
        for fp in FINGERPRINTS:
            cell = cells[seed, fp]
            check(cell["split"] == split["name"], f"Wrong native partition: {task} {seed} {fp}")
            model = archive.model(cell, root / "plan.json", plan_hash)
            result, directory = model
            verify_selection(archive, model, "rows.npz" if "artifacts" in result else "selection.npz",
                             reference)
            vocabulary = read(archive.artifact(model, "vocabulary.json"))
            prediction = load_multilabel(archive, model, n_test, len(vocabulary))
            stats = row_counts(prediction, n_test, vocabulary, truth, total)
            native_metric = result.get("metrics", result.get("test"))["micro_f1"]
            check(all(close(f1(stats.sum(axis=0)).item(), value)
                      for value in [native_metric, cell["micro_f1"]]), f"Micro-F1 replay failed: {directory}")
            order.append((seed, fp))
            counts.append(stats)
        print(f"{task} seed {seed}: all 7 score replays verified", flush=True)

    # Each seed uses the same verified ordered test rows. Therefore one common
    # set of bootstrap weights can be reused for all 35 archived models.
    counts = np.column_stack(counts)
    observed = f1(counts.sum(axis=0))
    draws = bootstrap(counts)
    positions = {model: i for i, model in enumerate(order)}
    rows = []
    for seed in seeds:
        for fp, base in COMPARISONS:
            a, b = positions[seed, fp], positions[seed, base]
            delta = observed[a] - observed[b]
            simulated = draws[:, a] - draws[:, b]
            lower, upper = np.quantile(simulated, [0.025, 0.975])
            p = (1 + np.count_nonzero(np.abs(simulated - delta) >= abs(delta))) / (1 + BOOTSTRAPS)
            rows.append(dict(task=task, split=splits[seed]["name"], seed=seed, n_seeds=1,
                             n_test=n_test, fingerprint=fp, baseline=base, test="bootstrap_micro_f1",
                             score_fingerprint=observed[a], score_baseline=observed[b],
                             observed_delta=delta, bootstrap_mean_delta=simulated.mean(),
                             ci_lower=lower, ci_upper=upper, p_value=p, bootstrap_draws=BOOTSTRAPS))
    return rows


def median_rows(rows):
    result = []
    for (fp, base), test in product(COMPARISONS, ("delong_auroc", "mcnemar_exact_accuracy")):
        comparisons = [r for r in rows if (r["fingerprint"], r["baseline"], r["test"]) == (fp, base, test)]
        result.append(dict(task="feasibility", split="expert_fixed", n_seeds=len(comparisons),
                           n_test=751, fingerprint=fp, baseline=base, test=test, scope="seed_median",
                           observed_delta=np.median([r["observed_delta"] for r in comparisons]),
                           median_seed_p=np.median([r["p_value"] for r in comparisons])))
    return result


def main():
    start = monotonic()
    archive = Archive()
    all_rows = []
    for task, (study, protocol, n_test, seeds) in TASKS.items():
        root = RUNS / study
        plan, plan_hash = archive.load_plan(study)
        cells = archive.cells(task, protocol, seeds)
        if task == "feasibility":
            rows = feasibility(archive, root, plan, plan_hash, cells, seeds, n_test)
        else:
            rows = multilabel(archive, task, root, plan, plan_hash, cells, seeds, n_test)
        for row, p_adjusted in zip(rows, holm([row["p_value"] for row in rows])):
            row.update(scope="seed", p_holm=p_adjusted, holm_family_size=len(rows))
        all_rows.extend(rows)
        if task == "feasibility":
            all_rows.extend(median_rows(rows))
        print(f"{task}: {len(rows)} tests complete", flush=True)

    columns = ("task", "split", "scope", "seed", "n_seeds", "n_test", "fingerprint", "baseline",
               "test", "score_fingerprint", "score_baseline", "observed_delta", "bootstrap_mean_delta",
               "ci_lower", "ci_upper", "p_value", "p_holm", "holm_family_size", "median_seed_p",
               "bootstrap_draws", "threshold_fingerprint", "threshold_baseline",
               "only_fingerprint_correct", "only_baseline_correct")
    check(len(all_rows) == 220, "Unexpected number of statistical results")
    path = OUTPUT / "paired_tests_single_test.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    manifest = dict(
        schema="synrfp-request93-part-d-v1", request_commit=REQUEST, upstream_result_commit=BASE_RELEASE,
        request_sha256=sha(HERE / "REQUEST.md"), runner_sha256=sha(__file__),
        table_sha256=sha(path), test_count_by_task={"feasibility": 100, "reagent": 50, "condition": 50},
        feasibility_seed_medians=20, input_files_sha256=archive.hashes,
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAPS,
        bootstrap_sampler="numpy.default_rng.multinomial, paired reaction-count weights",
        runtime_seconds=round(monotonic() - start, 2), python=platform.python_version(),
        packages={name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl")},
    )
    (OUTPUT / "PAIRED_TESTS_COMPLETE.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
