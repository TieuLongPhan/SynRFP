import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "figures", "analysis")]
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
from nonparametric import conover_friedman, distinct_columns, holm

ROOT = HERE.parents[1]
SRC = ROOT / "data/benchmark_refresh/source_data"
OUT = ROOT / "data/method_comparison"
OUT.mkdir(exist_ok=True)
METHODS = ["synrfp_default", "synrfp_optimal", "drfp", "crxnfp", "rdkit_diff", "rdkit_struct", "rxnfp_mlm"]
SHORT = dict(zip(METHODS, ["Default", "Selected", "DRFP", "cRXNFP", "RDKit-d", "RDKit-s", "RXNFP-MLM"]))
ALPHA = .05 / 2


def rm_anova_tukey(Y):
    n, k = Y.shape
    grand = Y.mean()
    ss_m = n * ((Y.mean(0) - grand) ** 2).sum()
    ss_s = k * ((Y.mean(1) - grand) ** 2).sum()
    ss_t = ((Y - grand) ** 2).sum()
    ss_e = ss_t - ss_m - ss_s
    df_m, df_e = k - 1, (n - 1) * (k - 1)
    mse = ss_e / df_e
    F = (ss_m / df_m) / mse
    p = stats.f.sf(F, df_m, df_e)
    q = stats.studentized_range.ppf(1 - ALPHA, k, df_e)
    return F, p, mse, df_e, q


def analyse(frame, value, task, higher_better):
    rows = []
    for ds, g in frame.groupby("dataset"):
        Y = g.pivot(index="unit", columns="method", values=value)[METHODS].dropna()
        F, p, mse, df_e, q = rm_anova_tukey(distinct_columns(Y)[0])
        half = q * np.sqrt(mse / len(Y))
        means = Y.mean()
        for a, b in combinations(METHODS, 2):
            d = means[a] - means[b]
            scale = 1.0 if higher_better else 100 / means[b]
            rows.append({"task": task, "dataset": ds, "a": a, "b": b, "diff": d, "low": d - half, "high": d + half,
                         "diff_scaled": d * scale, "low_scaled": (d - half) * scale, "high_scaled": (d + half) * scale,
                         "anova_p": p, "n": len(Y), "higher_better": higher_better})
    return pd.DataFrame(rows)


cls = pd.read_csv(SRC / "classification_eval_cells.csv")
cls = cls[cls.model.eq("mlp")].assign(unit=lambda x: x.repeat.astype(str) + "_" + x.fold.astype(str))
bar = pd.read_csv(SRC / "barrier_eval_cells.csv")
bar = bar[bar.protocol.str.endswith("random_kfold")].assign(unit=lambda x: x.split)
pairs = pd.concat([analyse(cls, "mcc", "classification", True), analyse(bar, "rmse", "barrier", False)])


def verdict(r):
    if r.anova_p >= ALPHA or (r.low <= 0 <= r.high):
        return "equivalent"
    up = r.low > 0
    return "better" if up == r.higher_better else "worse"


pairs["verdict"] = pairs.apply(verdict, axis=1)
pairs.to_csv(OUT / "pairs.csv", index=False)

rows = []
for task, g in pairs.groupby("task"):
    for ours in ("synrfp_default", "synrfp_optimal"):
        for other in METHODS[2:]:
            sub = g[(g.a == ours) & (g.b == other)]
            vc = sub.verdict.value_counts()
            rows.append({"task": task, "synrfp": ours, "other": other, "endpoints": len(sub),
                         "better": int(vc.get("better", 0)), "equivalent": int(vc.get("equivalent", 0)),
                         "worse": int(vc.get("worse", 0))})
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "summary.csv", index=False)

lines = [r"\begin{tabular}{@{}ll" + "c" * 5 + "@{}}", r"\toprule",
         r" & & \multicolumn{5}{c}{Endpoints better / equivalent / worse than} \\", r"\cmidrule(lr){3-7}",
         "Task & \\texttt{SynRFP} & " + " & ".join(rf"\texttt{{{SHORT[m]}}}" for m in METHODS[2:]) + r" \\", r"\midrule"]
for i, (task, label) in enumerate((("classification", "Classification (14, MCC)"), ("barrier", "Barriers (9, RMSE)"))):
    if i:
        lines.append(r"\midrule")
    for j, ours in enumerate(("synrfp_default", "synrfp_optimal")):
        cells = []
        for other in METHODS[2:]:
            r = summary[(summary.task == task) & (summary.synrfp == ours) & (summary.other == other)].iloc[0]
            cells.append(f"{r.better} / {r.equivalent} / {r.worse}")
        lines.append(f"{label if j == 0 else ''} & {SHORT[ours]} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "summary.tex").write_text("\n".join(lines) + "\n")

print(summary.to_string())
print("ANOVA non-significant endpoints:", pairs.groupby(["task", "dataset"]).anova_p.first().ge(ALPHA).sum())

checks, np_rows = [], []
for task, frame, value, hb in (("classification", cls, "mcc", True), ("barrier", bar, "rmse", False)):
    for ds, g in frame.groupby("dataset"):
        Y = g.pivot(index="unit", columns="method", values=value)[METHODS].dropna()
        A, column = distinct_columns(Y)
        resid = A - A.mean(1, keepdims=True) - A.mean(0, keepdims=True) + A.mean()
        sw_p = stats.shapiro(resid.ravel()).pvalue
        lev_p = stats.levene(*[A[:, j] for j in range(A.shape[1])]).pvalue
        checks.append({"task": task, "dataset": ds, "shapiro_p": sw_p, "levene_p": lev_p,
                       "fails": sw_p < .05 or lev_p < .05})
        fr_p = stats.friedmanchisquare(*[A[:, j] for j in range(A.shape[1])]).pvalue
        P = conover_friedman(A)
        iu = np.triu_indices(A.shape[1], 1)
        adj = np.ones_like(P)
        adj[iu] = holm(P[iu]); adj[(iu[1], iu[0])] = adj[iu]
        for ours in ("synrfp_default", "synrfp_optimal"):
            for other in METHODS[2:]:
                i, j = column[METHODS.index(ours)], column[METHODS.index(other)]
                med = float(np.median(Y[ours] - Y[other]))
                sig = fr_p < ALPHA and adj[i, j] < ALPHA
                good = (med > 0) == hb
                np_rows.append({"task": task, "dataset": ds, "synrfp": ours, "other": other, "median_diff": med,
                                "friedman_p": fr_p, "p_holm": adj[i, j],
                                "verdict_np": ("better" if good else "worse") if sig else "equivalent"})
checks = pd.DataFrame(checks); checks.to_csv(OUT / "assumptions.csv", index=False)
npdf = pd.DataFrame(np_rows); npdf.to_csv(OUT / "friedman_conover.csv", index=False)
merged = npdf.merge(pairs.rename(columns={"a": "synrfp", "b": "other"})[["task", "dataset", "synrfp", "other", "verdict"]],
                    on=["task", "dataset", "synrfp", "other"])
agree = (merged.verdict == merged.verdict_np).mean()
flip = merged[(merged.verdict != merged.verdict_np)]
print("assumption failures:", int(checks.fails.sum()), "of", len(checks),
      "| shapiro<.05:", int((checks.shapiro_p < .05).sum()), "| levene<.05:", int((checks.levene_p < .05).sum()))
print("Tukey and Friedman-Conover-Holm agree on", round(100 * agree, 1), "% of", len(merged), "comparisons")
print("opposite direction:", int(((merged.verdict == "better") & (merged.verdict_np == "worse") |
                                   (merged.verdict == "worse") & (merged.verdict_np == "better")).sum()))
print(flip.groupby(["verdict", "verdict_np"]).size())
