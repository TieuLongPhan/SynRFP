"""SI S4.5: exact McNemar tests of the default SynRFP design against SynCat (feasibility accuracy, training
seed 1) and T5Chem (exact reagent set, seed 42), from the saved counts of reactions that only one of the
two models got right. Writes data/neural_comparison/reference_mcnemar.csv.
"""
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
f = pd.read_csv(ROOT / "data/benchmark_examples/feasibility_outcomes.csv").groupby("outcome").n_rows.sum()
r = pd.read_csv(ROOT / "data/witness_examples/reagent_outcomes.csv").set_index("outcome").n_rows
rows = []
for task, model, seed, ours, other in (("feasibility", "SynCat", 1, f.only_synrfp_right, f.only_syncat_right),
                                       ("reagent", "T5Chem", 42, r.only_synrfp, r.only_t5chem)):
    rows.append({"task": task, "reference": model, "seed": seed, "only_synrfp": int(ours), "only_reference": int(other),
                 "p_value": binomtest(int(ours), int(ours + other), .5).pvalue})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "data/neural_comparison/reference_mcnemar.csv", index=False)
print(out.to_string(index=False))
