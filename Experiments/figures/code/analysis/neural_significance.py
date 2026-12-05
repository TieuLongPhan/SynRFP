import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "analysis")]
import argparse
import io
import subprocess

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
from nonparametric import conover_friedman, holm

ROOT = HERE.parents[1]
SRC = ROOT / "data/benchmark_refresh/source_data"
OUT = ROOT / "data/neural_comparison"
YIELD = ("b290fee4", "99_neural_yield_cells/publication_metadata/neural_yield_cells_v1/cells.csv")
DMPNN = ("55181ba9", "72_completed_references/publication_metadata/20261123/dmpnn/all_matched_cells.csv")
MATCHED = ("445dcf51", "72_completed_references/publication_metadata/20261123/dmpnn/grouped_cyclo_gdb7/cells.csv")
NEURAL = ["rxnfp", "yieldbert", "yieldbert_da", "gnan"]
OURS = ["synrfp_default", "synrfp_optimal"]
FINGERPRINTS = ["synrfp_default", "drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm"]


def show(repo, source):
    ref, path = source
    return pd.read_csv(io.BytesIO(subprocess.check_output(["git", "-C", str(repo), "show", f"{ref}:Experiments/{path}"])))


def tests(task, protocol, frame, value, methods, ours, others, higher_better):
    Y = frame.pivot_table(index="split", columns="method", values=value)[methods]
    assert not Y.isna().any().any(), (task, protocol)
    A = Y.to_numpy()
    friedman = stats.friedmanchisquare(*A.T).pvalue
    P = conover_friedman(A)
    iu = np.triu_indices(len(methods), 1)
    adj = np.ones_like(P)
    adj[iu] = holm(P[iu])
    adj.T[iu] = adj[iu]
    for a in ours:
        for b in others:
            diff = (Y[a] - Y[b]).mean()
            p = adj[methods.index(a), methods.index(b)]
            better = (diff > 0) == higher_better
            verdict = "equivalent" if p >= .05 or friedman >= .05 else ("better" if better else "worse")
            wins = int(((Y[a] > Y[b]) == higher_better).sum())
            yield dict(task=task, protocol=protocol, synrfp=a, other=b, n_blocks=len(Y), friedman_p=friedman,
                       mean_diff=diff, synrfp_wins=wins, p_holm=p, verdict=verdict)


def yield_tests(repo):
    neural = show(repo, YIELD)
    assert len(neural) == 276 and set(neural.method) == set(NEURAL)
    ours = pd.read_csv(SRC / "yield_eval_cells.csv")
    ours = ours[ours.method.isin(OURS)]
    cells = pd.concat([ours[["protocol", "split", "method", "r2"]], neural[["protocol", "split", "method", "r2"]]])
    cluster = cells.protocol.eq("ncs_cluster_ood")
    cells.loc[cluster, "split"] = cells.loc[cluster, "split"].str.split("_").str[0]
    rows = []
    for protocol, g in cells.groupby("protocol"):
        rows += tests("yield", protocol, g, "r2", OURS + NEURAL, OURS, NEURAL, True)
    published = pd.read_csv(SRC / "yield_references.csv").replace({"method": {"rxnfp_ft": "rxnfp"}})
    means = cells[cells.method.isin(NEURAL)].groupby(["protocol", "method", "split"]).r2.mean().groupby(
        ["protocol", "method"]).mean()
    check = published.set_index(["panel", "method"]).r2_mean.loc[means.index]
    assert np.allclose(means.to_numpy(), check.to_numpy(), atol=1e-9)
    neural.to_csv(OUT / "neural_yield_cells.csv", index=False)
    return pd.DataFrame(rows)


def barrier_tests(repo):
    random = pd.read_csv(SRC / "barrier_random_per_fit.csv")
    cells = pd.read_csv(SRC / "barrier_eval_cells.csv")
    grouped = cells[cells.protocol.str.endswith("group_kfold")]
    other, matched = show(repo, DMPNN), show(repo, MATCHED)
    other = other[other.split.astype(str).str.contains("group") & other.target.eq("ea")]
    published = pd.read_csv(SRC / "dmpnn_matched.csv")
    published = published[published.protocol.str.contains("group")].set_index("dataset").rmse_mean
    rows, saved = [], []
    for dataset, g in random.groupby("dataset"):
        rows += tests("barrier_random", dataset, g, "rmse", FINGERPRINTS + ["dmpnn"], ["synrfp_default"], ["dmpnn"], False)
    for dataset, g in grouped.groupby("dataset"):
        source = matched if dataset in ("cyclo", "gdb7") else other
        d = source[source.dataset.eq(dataset)].copy()
        fold = r"(f\d)$"
        d["fold"] = d.split.str.extract(fold, expand=False)
        g = g.assign(fold=g.split.str.extract(fold, expand=False))
        assert len(d) == 5 and np.isclose(d.rmse.mean(), published[dataset], atol=1e-9), dataset
        d = d.assign(method="dmpnn", dataset=dataset)[["dataset", "fold", "method", "rmse"]]
        saved.append(d)
        both = pd.concat([g[["fold", "method", "rmse"]], d[["fold", "method", "rmse"]]]).rename(columns={"fold": "split"})
        rows += tests("barrier_grouped", dataset, both, "rmse", FINGERPRINTS + ["dmpnn"], ["synrfp_default"], ["dmpnn"], False)
    pd.concat(saved).to_csv(OUT / "dmpnn_grouped_cells.csv", index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "SI S4.3 and S4.4: paired tests of SynRFP against the task-trained yield "
            "and barrier models.\n\nSame workflow as the fingerprint tests: Friedman, "
            "then Conover's post hoc test, Holm-corrected over all pairs.\nYield (R2): "
            "the two SynRFP configurations and the four neural models (15 pairs), on "
            "the splits of each panel,\nwith the expanded Buchwald-Hartwig holdouts as "
            "ten iteration means. Per-split neural scores come from\nrequest 99. "
            "Barriers (RMSE): D-MPNN and the six distinct fingerprints (21 pairs), on "
            "the 25 random-CV folds\nand the five reactant-grouped folds. Writes "
            "data/neural_comparison/.\n\nUsage: python3 "
            "code/analysis/neural_significance.py --synrfp <SynRFP checkout>\n"
        )
    )
    parser.add_argument("--synrfp", type=Path, required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for name, table in (("yield", yield_tests(args.synrfp)), ("barrier", barrier_tests(args.synrfp))):
        table.to_csv(OUT / f"{name}_conover.csv", index=False)
        print(table.drop(columns="task").round(4).to_string(index=False))
