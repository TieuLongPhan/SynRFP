import glob
from pathlib import Path

import sys
import pandas as pd
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stereo_fingerprints import fp_sg, fp_std

ROOT = Path(__file__).resolve().parents[2]
SYNPROP = Path.home() / "Documents/TACsy/SynEco/SynProp/Data/benchmarks"


def strip(rxn):
    sides = []
    for side in rxn.split(">>"):
        m = Chem.MolFromSmiles(side)
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        sides.append(Chem.MolToSmiles(m))
    return ">>".join(sides)


rows = []
for name, files in (("SN2", glob.glob(str(SYNPROP / "barriers_sn2/*.csv"))),
                    ("E2/SN2", [str(SYNPROP / "e2sn2/e2sn2.csv")]),
                    ("E2", glob.glob(str(SYNPROP / "barriers_e2/*.csv")))):
    df = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("AAM")
    df["rxn"] = [strip(r) for r in df.AAM]
    df["empty"] = [not any(fp_std(r)) for r in df.rxn]
    df["identity"] = [sorted(r.split(">>")[0].split(".")) == sorted(r.split(">>")[1].split(".")) for r in df.rxn]
    e = df[df["empty"]]
    sg = [fp_sg(r) for r in e.rxn]
    rows.append({"dataset": name, "reactions": len(df), "empty_delta": len(e), "identity": int(e.identity.sum()),
                 "configuration_only": int((~e.identity).sum()),
                 "stereograph_nonempty": sum(any(f) for f in sg),
                 "stereograph_distinct": len({f for f in sg if any(f)}),
                 "barrier_sd_empty": e.ea.std(), "barrier_min_empty": e.ea.min(), "barrier_max_empty": e.ea.max(),
                 "barrier_sd_all": df.ea.std()})
out = pd.DataFrame(rows)
(ROOT / "data/stereo_example").mkdir(exist_ok=True)
out.to_csv(ROOT / "data/stereo_example/sn2_empty_delta.csv", index=False)
print(out.round(2).to_string())
