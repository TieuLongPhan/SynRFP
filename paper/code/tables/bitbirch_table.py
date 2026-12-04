"""SI S7.2: BitBIRCH without the class count, from request 91 (data/bitbirch_factorial).

Two label-free operating points: Tanimoto threshold 0.35 for every representation, and the threshold
in 0.20-0.80 whose mean number of occupied clusters is closest to the k-means row-count rule. AMI is
the mean over five input orders. The benchmark fingerprints are binarized as recorded by the run
(DRFP and RDKit-s native bits, RDKit-d nonzero counts, RXNFP-MLM positive coordinates). cRXNFP is
absent because every embedding maps to the same all-one vector. Best of 72 is the highest SynRFP
configuration for each endpoint, chosen after scoring and reported only in the text.
Writes data/benchmark_refresh/bitbirch.tex and prints the values reported in the text.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "tables", "analysis", "schematics")]


import pandas as pd
from scipy import stats

from nonparametric import holm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ops = pd.read_csv(ROOT / "data/bitbirch_factorial/operating_points.csv")
DEFAULT, SELECTED = "synrfp-wl-r2-b2048-parity-delta", "synrfp-path-r2-b2048-parity-delta"
RANKED = [DEFAULT, SELECTED, "drfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm"]
LABEL = {DEFAULT: "Default", SELECTED: "Selected", "drfp": r"\texttt{DRFP}", "rdkit_diff": r"\texttt{RDKit-d}",
         "rdkit_struct": r"\texttt{RDKit-s}", "rxnfp_mlm": r"\texttt{RXNFP-MLM}"}
ENDPOINTS = {"ecreact_1": "ECReact L1", "ecreact_2": "ECReact L2", "ecreact_3": "ECReact L3", "mech_1": "Mech L1",
             "mech_2": "Mech L2", "schneider_b": "Schneider B", "schneider_ub": "Schneider UB",
             "syntemp_r0": r"\texttt{SynTemp} R0", "tpl_b": "TPL B", "tpl_ub": "TPL UB",
             "uspto50k_b": "USPTO50K B", "uspto50k_ub": "USPTO50K UB"}
BLOCKS = (("fixed_0.35", "Threshold 0.35"), ("closest_to_row_count_k", "Threshold closest to the estimated \\(k\\)"))


def cell(mean, sd, style=None):
    core = {"bold": rf"\mathbf{{{mean:.3f}}}", "under": rf"\underline{{{mean:.3f}}}"}.get(style, f"{mean:.3f}")
    sd_part = rf"\,{{\color{{gray}}\scriptsize\(\pm{sd:.3f}\)}}" if sd == sd else ""
    return rf"\({core}\){sd_part}"


def styled(values):
    order = sorted(set(round(v, 3) for v in values), reverse=True)
    return ["bold" if round(v, 3) == order[0] else "under" if len(order) > 1 and round(v, 3) == order[1] else None
            for v in values]


lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{\texttt{SynRFP}} & \multicolumn{4}{c}{Other encodings} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}",
         r"Benchmark & Default & Selected & " + " & ".join(LABEL[m] for m in RANKED[2:]) + r" \\"]
for op, title in BLOCKS:
    sub = ops[ops.operating_point == op]
    mean = sub.pivot(index="endpoint", columns="representation", values="ami_mean")
    sd = sub.pivot(index="endpoint", columns="representation", values="ami_sample_sd")
    syn = [c for c in mean if c.startswith("synrfp")]
    best = mean[syn].max(axis=1)
    lines += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
    for ep, name in ENDPOINTS.items():
        vals = [mean.at[ep, m] for m in RANKED]
        st = styled(vals)
        cells = [cell(v, sd.at[ep, m], s) for v, m, s in zip(vals, RANKED, st)]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    avg = [mean[m].mean() for m in RANKED]
    sds = [mean[m].std() for m in RANKED]
    cells = [cell(v, s, st) for v, s, st in zip(avg, sds, styled(avg))]
    lines += [r"\cmidrule(l){1-7}", "Mean of 12 & " + " & ".join(cells) + r" \\"]
    # Default against each other column: Wilcoxon signed-rank across benchmarks, Holm-corrected over the five.
    # The three ECReact benchmarks share one clustering, so the test is repeated with them averaged into one.
    ec = mean.index.str.startswith("ecreact")
    merged = pd.concat([mean[~ec], mean[ec].mean().to_frame("ecreact").T])
    for label, table in (("12 benchmarks", mean), ("ECReact averaged", merged)):
        ps = holm([stats.wilcoxon(table[DEFAULT] - table[m]).pvalue for m in RANKED[1:]])
        print(label, "Default against", {LABEL[m]: round(p, 4) for m, p in zip(RANKED[1:], ps)})
    others = mean[RANKED[2:]].max(axis=1)
    print(f"\n{op}: mean AMI", {LABEL[m]: round(a, 3) for m, a in zip(RANKED, avg)}, "best of 72", round(best.mean(), 3))
    for m in (DEFAULT, SELECTED):
        ps = {LABEL[o]: round(stats.wilcoxon(mean[m] - mean[o]).pvalue, 4) for o in RANKED[2:]}
        print(LABEL[m], "ahead of every other fingerprint on", int((mean[m] > others).sum()), "of 12; Wilcoxon", ps)
    print("Default rank among 72, median", mean[syn].rank(axis=1, ascending=False)[DEFAULT].median())
    print("clusters / row-count k, median", sub.assign(r=sub.n_clusters_mean / sub.row_count_rule_k)
          .groupby("representation").r.median()[RANKED].round(1).to_dict())
    print("singleton share, median", sub.pivot(index="endpoint", columns="representation",
                                               values="singleton_share_mean")[RANKED].median().round(2).to_dict())
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "data/benchmark_refresh/bitbirch.tex").write_text("\n".join(lines) + "\n")
print("wrote data/benchmark_refresh/bitbirch.tex")
