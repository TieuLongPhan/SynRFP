"""SI table: majority-label ceiling from exact counts to bits (reads data/stagewise_ceiling/*.csv)."""
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parents[2] / "data/stagewise_ceiling"
ORDER = ["schneider_b", "schneider_ub", "syntemp_r0", "syntemp_r1", "syntemp_r2", "tpl_b", "tpl_ub",
         "uspto50k_b", "uspto50k_ub"]
NAME = {"schneider_b": "Schneider B", "schneider_ub": "Schneider UB", "syntemp_r0": r"\texttt{SynTemp} R0",
        "syntemp_r1": r"\texttt{SynTemp} R1", "syntemp_r2": r"\texttt{SynTemp} R2", "tpl_b": "TPL B", "tpl_ub": "TPL UB",
        "uspto50k_b": "USPTO50K B", "uspto50k_ub": "USPTO50K UB"}
STAGES = ["D exact counts", "D sign-only keys", "D 2,048 bits", "D 1,024 bits",
          "D+U exact counts", "D+U sign-only keys", "D+U 1,024 + 1,024 bits"]

frames = [pd.read_csv(D / f"{e}.csv") for e in ORDER if (D / f"{e}.csv").exists()]
d = pd.concat(frames)
acc = d.pivot(index="endpoint", columns="stage", values="ceiling").loc[[e for e in ORDER if e in set(d.endpoint)]]
meta = d.groupby("endpoint").first()
lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{\(D\)} & \multicolumn{3}{c}{\(D+U\)} & \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
         r"Benchmark & Counts & Signs & 2,048 & 1,024 & Counts & Signs & 1,024 + 1,024 & \(\lvert D\rvert>1\) \\",
         r"\midrule"]
for e, row in acc.iterrows():
    vals = [f"{100 * row[s]:.3f}" for s in STAGES]
    lines.append(" & ".join([NAME[e], *vals, f"{100 * meta.loc[e, 'rows_with_multi_count_change']:.0f}\\%"]) + r" \\")
# ECReact L1 and Mech L2 were computed on the workstation (data/stagewise_ceiling/ec_mech, d21452cc).
ws = pd.read_csv(D / "ec_mech/error_floor_by_stage.csv").set_index(["endpoint", "stage"])
WS = {"ecreact_1": "ECReact L1", "mech_2": "Mech L2"}
for e, name in WS.items():
    c = lambda st: f"{100 - ws.loc[(e, st), 'error_floor_pct']:.3f}"
    lines.append(" & ".join([name, c("D_exact"), c("D_support"), c("D_parity2048"), c("D_parity1024"),
                             c("D+U_exact"), c("D+U_support"), c("D+U_parity2048"), "--"]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular*}"]
mid = lines.index(r"\midrule")
ws_rows = [l for l in lines if l.startswith(tuple(WS.values()))]
lines = lines[:mid + 1] + ws_rows + [l for l in lines[mid + 1:] if l not in ws_rows]
(D / "stagewise.tex").write_text("\n".join(lines) + "\n")
loss = (acc["D exact counts"] - acc["D 1,024 bits"]).abs().max(), (acc["D+U exact counts"] - acc["D+U 1,024 + 1,024 bits"]).abs().max()
print("max ceiling loss from counts to bits, D and D+U (points):", 100 * loss[0], 100 * loss[1])
