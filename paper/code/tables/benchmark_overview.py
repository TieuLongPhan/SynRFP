"""Summarize the seven common fingerprint arms across benchmark evaluations."""

import re
import numpy as np
import pandas as pd

CLASSIFICATION_ENDPOINTS = (
    "ecreact_1",
    "ecreact_2",
    "ecreact_3",
    "mech_1",
    "mech_2",
    "schneider_b",
    "schneider_ub",
    "syntemp_r0",
    "syntemp_r1",
    "syntemp_r2",
    "tpl_b",
    "tpl_ub",
    "uspto50k_b",
    "uspto50k_ub",
)
CLUSTERING_ENDPOINTS = tuple(
    name
    for name in CLASSIFICATION_ENDPOINTS
    if name not in {"syntemp_r1", "syntemp_r2"}
)
YIELD_EVALUATIONS = {
    "bh_random": "Classic BH, random",
    "bh_published_ood": "Classic BH, held-out",
    "suzuki_random": "Suzuki, random",
    "ncs_cluster_ood": "Expanded BH, cluster holdout",
    "uspto_patent_publication_duplicate_connected": "USPTO, patent grouped",
}
BARRIER_ENDPOINTS = {
    "cyclo": "Cyclo",
    "gdb7": "GDB7",
    "b97xd3": "B97XD3",
    "e2": "E2",
    "e2sn2": "E2/SN2",
    "rdb7": "RDB7",
    "rgd1": "RGD1",
    "sn2": "SN2",
    "snar": "SNAr",
}
COMPONENT_PROTOCOLS = {"group_disjoint": "Reactant grouped", "native": "Native split"}


def ranked_score_cells(scores, *, higher_is_better=True, digits=3):
    """Format mean and SD, ranking the distinct means at displayed precision."""
    scores = [None if score is None else tuple(score) for score in scores]
    means = [None if score is None else f"{score[0]:.{digits}f}" for score in scores]
    ranks = sorted({float(mean) for mean in means if mean is not None}, reverse=higher_is_better)
    markup = dict(zip(ranks[:2], (r"\mathbf", r"\underline")))
    cells = []
    for mean, score in zip(means, scores, strict=True):
        if score is None:
            cells.append("—")
            continue
        style = markup.get(float(mean))
        value = rf"{style}{{{mean}}}" if style else mean
        sd = score[1]
        if np.isfinite(sd):
            value += rf"\pm{sd:.{digits}f}"
        cells.append(rf"\({value}\)")
    return cells


def score_matrix(frame, index, expected, metric, methods, statistic="mean"):
    """Require one finite score for every expected endpoint–method pair."""
    common = frame.loc[frame.method.isin(methods)]
    matrix = common.pivot(index=index, columns="method", values=f"{metric}_{statistic}")
    if set(matrix.index) != set(expected) or set(matrix.columns) != set(methods):
        raise ValueError(
            f"Incomplete {metric} comparison for {index}: {list(matrix.index)}"
        )
    matrix = matrix.loc[list(expected), list(methods)]
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError(f"Missing or non-finite {metric} in the benchmark overview")
    return matrix


def build_scorecard(summaries, blind, yields, methods):
    """Average endpoints only for classification and clustering."""
    rows = []

    def add(task, evaluation, metric, means, deviations):
        rows.append(
            {
                "task": task,
                "evaluation": evaluation,
                "metric": metric,
                **means.to_dict(),
                **{f"{name}_sd": value for name, value in deviations.items()},
            }
        )

    def add_panels(task, frame, index, evaluations, metric):
        means = score_matrix(frame, index, evaluations, metric, methods)
        deviations = score_matrix(frame, index, evaluations, metric, methods, "sd")
        if (deviations < 0).any().any():
            raise ValueError(f"Negative standard deviation for {task}")
        for key, label in evaluations.items():
            add(task, label, metric, means.loc[key], deviations.loc[key])

    classification = summaries["classification"]
    for learner, label in (
        ("knn", "5-nearest neighbors"),
        ("mlp", "Multilayer perceptron"),
    ):
        scores = score_matrix(
            classification.loc[classification.model.eq(learner)],
            "dataset",
            CLASSIFICATION_ENDPOINTS,
            "mcc",
            methods,
        )
        add("classification", label, "mcc", scores.mean(), scores.std(ddof=1))

    clustering = summaries["clustering"]
    for label, frame in (
        ("Known count, all rows", clustering.loc[clustering.population.eq("all_rows")]),
        (
            "Known count, shared-valid rows",
            clustering.loc[clustering.population.eq("shared_valid_all_six")],
        ),
        ("Withheld count, all rows", blind),
    ):
        scores = score_matrix(frame, "dataset", CLUSTERING_ENDPOINTS, "ami", methods)
        add("clustering", label, "ami", scores.mean(), scores.std(ddof=1))

    add_panels("yield", yields, "panel", YIELD_EVALUATIONS, "r2")
    scores = score_matrix(yields, "panel", YIELD_EVALUATIONS, "r2", methods)
    add("yield", "Mean of panels", "r2", scores.mean(), scores.std(ddof=1))

    barriers = summaries["barrier"]
    grouped = barriers.loc[
        barriers.protocol.isin(
            ["reactant_direction_group_kfold", "cyclo_group_kfold", "gdb7_group_kfold"]
        )
    ]
    add_panels("barrier", grouped, "dataset", BARRIER_ENDPOINTS, "rmse")
    # RMSE units differ between datasets, so the cross-dataset summary uses R2.
    scores = score_matrix(grouped, "dataset", BARRIER_ENDPOINTS, "r2", methods)
    add("barrier", "Mean of datasets", "r2", scores.mean(), scores.std(ddof=1))

    add_panels(
        "feasibility",
        summaries["feasibility"],
        "protocol",
        {"external_expert_fixed_test": "FREA expert test"},
        "auroc",
    )

    for task in ("reagent", "condition"):
        add_panels(task, summaries[task], "protocol", COMPONENT_PROTOCOLS, "micro_f1")
    return pd.DataFrame(rows)


def write_scorecard(path, frame, methods):
    """Show one comparison per task, fingerprints in rows and tasks in columns, each mean above its SD."""
    headers = {
        "synrfp_default": r"\texttt{SynRFP} default",
        "synrfp_optimal": r"\texttt{SynRFP} selected",
        "drfp": r"\texttt{DRFP}",
        "crxnfp": r"\texttt{cRXNFP}",
        "rdkit_diff": r"\texttt{RDKit-d}",
        "rdkit_struct": r"\texttt{RDKit-s}",
        "rxnfp_mlm": r"\texttt{RXNFP-MLM}",
    }
    panels = (
        ("classification", "Multilayer perceptron", "Classification", r"MCC \(\uparrow\)", "14 benchmarks"),
        ("clustering", "Withheld count, all rows", "Clustering", r"AMI \(\uparrow\)", "12 benchmarks"),
        ("yield", "Mean of panels", "Yield", r"\(R^2\) \(\uparrow\)", "5 panels"),
        ("barrier", "Mean of datasets", "Barriers", r"\(R^2\) \(\uparrow\)", "9 datasets"),
        ("feasibility", "FREA expert test", "Feasibility", r"AUROC \(\uparrow\)", "1 test set"),
        ("reagent", COMPONENT_PROTOCOLS["group_disjoint"], "Reagents", r"micro-F1 \(\uparrow\)", "1 dataset"),
        ("condition", COMPONENT_PROTOCOLS["group_disjoint"], "Conditions", r"micro-F1 \(\uparrow\)", "1 dataset"),
    )
    scores = frame.set_index(["task", "evaluation"], verify_integrity=True)
    columns = []
    for task, evaluation, *_ in panels:
        row = scores.loc[(task, evaluation)]
        cells = ranked_score_cells([(row[m], row[f"{m}_sd"]) for m in methods],
                                   higher_is_better=row.metric != "rmse")
        split = [re.fullmatch(r"\\\((.+?)\\pm(.+?)\\\)", cell) for cell in cells]
        columns.append([(rf"\({m[1]}\)", rf"{{\color{{gray}}\footnotesize\(\pm{m[2]}\)}}") for m in split])
    lines = [r"\begin{tabular}{@{}l" + "c" * len(panels) + "@{}}",
        r"\toprule",
        " & ".join(["", *(rf"\textbf{{{p[2]}}}" for p in panels)]) + r" \\",
        " & ".join(["Fingerprint", *(p[3] for p in panels)]) + r" \\",
        " & ".join(["", *(rf"\footnotesize {p[4]}" for p in panels)]) + r" \\",
        r"\midrule",
    ]
    for k, method in enumerate(methods):
        if k == 2:
            lines.append(r"\midrule")
        elif k:
            lines.append(r"\addlinespace[4pt]")
        lines.append(" & ".join([headers[method], *(column[k][0] for column in columns)]) + r" \\")
        lines.append(" & ".join(["", *(column[k][1] for column in columns)]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n")
