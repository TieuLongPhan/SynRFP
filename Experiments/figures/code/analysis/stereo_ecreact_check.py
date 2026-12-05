import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import synkit
from stereo_fingerprints import (ROOT, fp_sg, fp_std, fp_tag, rewrite)

rows = []
cases = pd.read_csv(ROOT / "data/stereo_ecreact/stereo_only_rescues.csv")[["r_id", "rxn"]]
w = pd.read_csv(ROOT / "data/witness_examples/reverse_equal_reactions.csv")
cases = pd.concat([cases, w[w.endpoint == "ecreact_1"][["r_id", "rxn"]]]).drop_duplicates("r_id")
for _, c in cases.iterrows():
    rev = ">>".join(c.rxn.split(">>")[::-1])
    rec = {"r_id": c.r_id}
    for name, fp in (("standard", fp_std), ("chiral_tag", fp_tag), ("stereograph", fp_sg)):
        try:
            f = fp(c.rxn)
            rec[f"{name}_empty"] = not any(f)
            rec[f"{name}_equals_reverse"] = fp(rev) == f
            rec[f"{name}_renum_unchanged"] = sum(fp(rewrite(c.rxn)) == f for _ in range(20)) / 20
        except Exception as e:
            rec[f"{name}_error"] = type(e).__name__
    rows.append(rec)
out = pd.DataFrame(rows)
(ROOT / "data/stereo_example").mkdir(exist_ok=True)
out.to_csv(ROOT / "data/stereo_example/ecreact_stereograph.csv", index=False)
print("SynKit", getattr(synkit, "__version__", "?"))
print(out.to_string())
