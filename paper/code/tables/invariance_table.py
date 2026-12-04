"""SI table: agreement after SMILES rewriting and reaction reversal, one row per fingerprint
(reads data/invariance/perturbation_all_fps.csv, writes data/invariance/perturbation.tex)."""
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parents[2] / "data/invariance"
ENDPOINTS = {"schneider_ub": "Sch.\\ UB", "tpl_ub": "TPL UB", "ecreact_1": "ECR L1", "mech_2": "Mech L2"}
FPS = {"synrfp-wl-r2-b2048-parity-delta": r"\texttt{SynRFP} default",
       "synrfp-wl-r2-b2048-parity-delta_union": r"\texttt{SynRFP} \(D+U\)",
       "rdkit_diff": r"\texttt{RDKit-d}",
       "rdkit_struct": r"\texttt{RDKit-s}",
       "crxnfp": r"\texttt{cRXNFP}",
       "drfp": r"\texttt{DRFP}",
       "drfp_on_canonicalised_input": r"\texttt{DRFP}, canonical input",
       "rxnfp_mlm": r"\texttt{RXNFP-MLM}"}

# Request 86 (Schneider UB, ECReact L1, Mech L2) and request 87 (TPL UB, data/invariance/tpl_ub).
d = pd.concat([pd.read_csv(D / "perturbation_all_fps.csv"),
               pd.read_csv(D / "tpl_ub/perturbation_tpl_ub.csv")]).set_index(["dataset", "fingerprint"])
num = lambda v: "100" if v == 1 else "0" if v == 0 else f"{100 * v:.2f}"
n = len(ENDPOINTS)
lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "r" * (2 * n) + "@{}}", r"\toprule",
         rf" & \multicolumn{{{n}}}{{c}}{{Same vector after permutation (\%)}} & \multicolumn{{{n}}}{{c}}{{Same vector as the reverse (\%)}} \\",
         rf"\cmidrule(lr){{2-{n + 1}}}\cmidrule(lr){{{n + 2}-{2 * n + 1}}}",
         " & ".join(["Fingerprint", *ENDPOINTS.values(), *ENDPOINTS.values()]) + r" \\", r"\midrule"]
for f, fname in FPS.items():
    if f == "drfp":
        lines.append(r"\addlinespace[2pt]")
    rw = [num(d.loc[(e, f)].identical_under_randomisation_shared_valid) for e in ENDPOINTS]
    rv = [num(d.loc[(e, f)].identical_to_reverse_shared_valid) for e in ENDPOINTS]
    lines.append(" & ".join([fname, *rw, *rv]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular*}"]
(D / "perturbation.tex").write_text("\n".join(lines) + "\n")
print("wrote", D / "perturbation.tex")
