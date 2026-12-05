"""SI S4: table of the significance tests of all seven tasks.

Each cell counts the tests in which SynRFP was significantly better, not different and significantly worse than
one other fingerprint, as better/not different/worse. The last column totals each row over the five.
Classification (MLP MCC), barriers (random CV and grouped folds), yield, and reagents and conditions (grouped
folds) use the Friedman and Conover results in data/method_comparison. Clustering uses the Wilcoxon tests across
benchmarks (clustering_signed_rank.csv) and feasibility the per-seed DeLong (data/paired_single_test) and MCC bootstrap
tests (data/feasibility_mcc). On barriers the default and selected designs coincide and share one bar.

The critical-difference diagrams across benchmarks are drawn by classification_endpoints_figure.py.

Writes data/method_comparison/significance_table.tex.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "data/method_comparison"
OTHERS = ["drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm"]
SHORT = ["DRFP", "cRXNFP", "RDKit-d", "RDKit-s", "RXNFP-MLM"]
VERDICTS = ("better", "equivalent", "worse")
GROUPS = (  # target type, then task key, name, what the tests of one bar are, number of tests per bar
    ("Categorical targets", (
        ("classification", "Classification", "14 benchmarks", 14),
        ("clustering", "Clustering", "with and without k", 2),
        ("reagent", "Reagents", "grouped folds", 1),
        ("condition", "Conditions", "grouped folds", 1),
        ("delong_auroc", "Feasibility, AUROC", "5 training seeds", 5),
        ("bootstrap_mcc", "Feasibility, MCC", "5 training seeds", 5))),
    ("Continuous targets", (
        ("yield", "Yield", "5 panels", 5),
        ("barrier_grouped", "Barriers, grouped folds", "9 datasets", 9),
        ("barrier", "Barriers, random folds", "9 datasets", 9))),
)
SHARED = ("barrier_grouped", "barrier")


def verdict(p, difference):
    return "equivalent" if p >= .05 else ("better" if difference > 0 else "worse")


def test_results():
    """One row per test: task, SynRFP configuration, other fingerprint, outcome."""
    grouped = pd.read_csv(OUT / "grouped_folds_conover.csv")
    grouped["verdict_np"] = [verdict(r.p_holm, r.mean_diff) for r in grouped.itertuples()]
    grouped["task"] = grouped.task.astype(str)
    friedman = pd.concat([pd.read_csv(OUT / name) for name in
                          ("friedman_conover.csv", "yield_conover.csv", "barrier_grouped_conover.csv")]
                         + [grouped], ignore_index=True)
    rows = [friedman[["task", "synrfp", "other", "verdict_np"]]]
    # clustering: one Wilcoxon test across the 12 benchmarks per setting, Holm-corrected over the five others
    t = pd.read_csv(OUT / "clustering_signed_rank.csv")
    rows.append(pd.DataFrame(dict(task="clustering", synrfp=t.synrfp, other=t.other,
                                  verdict_np=[verdict(r.p_holm, r.median_diff) for r in t.itertuples()])))
    # feasibility: paired tests on the 751 expert reactions, one per training seed
    t = pd.read_csv(ROOT / "data/paired_single_test/paired_tests_single_test.csv")
    t = t[t.scope.eq("seed") & t.task.eq("feasibility") & t.test.eq("delong_auroc")]
    t = pd.concat([t, pd.read_csv(ROOT / "data/feasibility_mcc/paired_mcc_tests.csv")], ignore_index=True)
    rows.append(pd.DataFrame(dict(task=t.test, synrfp=t.fingerprint, other=t.baseline,
                                  verdict_np=[verdict(r.p_holm, r.observed_delta) for r in t.itertuples()])))
    return pd.concat(rows, ignore_index=True)


def table(results):
    counts = results.groupby(["task", "synrfp", "other", "verdict_np"]).size()

    def tally(key, arm, other, n):
        c = [int(counts.get((key, arm, other, v), 0)) for v in VERDICTS]
        assert sum(c) == n, (key, arm, other, c)
        return c

    def cell(c):
        return "/".join(map(str, c))

    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r"Task (tests per cell) & \texttt{SynRFP} & " + " & ".join(rf"\texttt{{{x}}}" for x in SHORT)
             + r" & All five \\"]
    for group, rows in GROUPS:
        lines += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{group}}}}} \\"]
        for k, (key, name, unit, n) in enumerate(rows):
            if k:
                lines.append(r"\addlinespace[3pt]")
            arms = [("synrfp_default", "Both" if key in SHARED else "Default")]
            if key not in SHARED:
                arms.append(("synrfp_optimal", "Selected"))
            for i, (arm, label) in enumerate(arms):
                cs = [tally(key, arm, other, n) for other in OTHERS]
                if key in SHARED:
                    assert cs == [tally(key, "synrfp_optimal", other, n) for other in OTHERS]
                total = [sum(v) for v in zip(*cs)]
                values = [label, *map(cell, cs), cell(total)]
                if label == "Selected":
                    values = [rf"\color{{gray}}{v}" for v in values]
                first = f"{name} ({n})" if i == 0 else ""
                lines.append(" & ".join([first, *values]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "significance_table.tex").write_text("\n".join(lines) + "\n")


table(test_results())
print("wrote significance table")
