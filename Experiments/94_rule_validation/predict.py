"""Out-of-sample test of the mixed-label rule, step 2: predictions before any model is fitted.

Exact (unsketched) WL radius-2 token counts on each side, as in SI Section S3.4. Reactions are grouped by
their exact signed counts D, and by D together with the pooled counts U. For the two regression endpoints
with recipe indicators, the indicators are part of every group key, because every encoding receives them.

Classification: mixed-label share = rows in D-groups holding more than one label. Majority-label ceiling
gain = ceiling(D+U) - ceiling(D), in percentage points.
Regression: resolved share = decrease in within-group sum of squares from D to (D, U), as a share of the
total sum of squares.

Prespecified rule, thresholds taken from the published benchmark (SI S3.4, Table S7 and Table S8):
classification, predict that D+U beats D (mean MLP MCC over 18 matched configurations) if the mixed-label
share is at least 1%; regression, predict that D+U lowers RMSE if the resolved share is at least 1%.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SYN = Path("/home/lolo/Documents/TACsy/SynEco/SynRFP")
sys.path[:0] = [str(SYN), str(SYN / "Experiments"), str(SYN / "Experiments/20_focused_factorial")]
import encode_factorial as EF  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data/rule_validation"
THRESH = 0.01
tok = EF._tokenizer("wl", EF.NODE_ATTRS, EF.EDGE_ATTRS)


def keys(rxn):
    try:
        reaction = EF.Reaction.from_rsmi(rxn, agents=EF.AGENTS)
        r, p = tok.tokens_graph(reaction.reactant, 2), tok.tokens_graph(reaction.product, 2)
    except Exception:
        return None, None
    d, u, _ = EF.token_algebra(Counter(r), Counter(p))
    return tuple(sorted(d.items())), tuple(sorted(u.items()))


def ceiling(labels, key):
    g = pd.DataFrame({"k": key, "y": labels})
    return g.groupby("k").y.agg(lambda s: s.value_counts().iloc[0]).sum() / len(g)


rows = []
for info in json.load(open(DATA / "endpoints.json")):
    name = info["endpoint"]
    df = pd.read_parquet(DATA / f"{name}.parquet")
    kd, ku = zip(*[keys(r) for r in df.rxn])
    ok = np.array([k is not None for k in kd])
    df = df[ok].reset_index(drop=True)
    kd = [k for k, o in zip(kd, ok) if o]; ku = [k for k, o in zip(ku, ok) if o]
    ind = [c for c in df.columns if c.startswith("ind_")]
    rec = [tuple(v) for v in df[ind].to_numpy()] if ind else [()] * len(df)
    key_d = [hash((a, c)) for a, c in zip(kd, rec)]
    key_du = [hash((a, b, c)) for a, b, c in zip(kd, ku, rec)]
    out = {"endpoint": name, "task": info["task"], "rows_tokenized": int(ok.sum()), "rows_total": int(len(ok))}
    if info["task"] == "classification":
        g = pd.DataFrame({"k": key_d, "y": df.y})
        n_lab = g.groupby("k").y.transform("nunique")
        out["mixed_label_share"] = float((n_lab > 1).mean())
        out["ceiling_gain_pp"] = float(100 * (ceiling(df.y, key_du) - ceiling(df.y, key_d)))
        out["prediction"] = "gain" if out["mixed_label_share"] >= THRESH else "no gain"
    else:
        y = df.y.astype(float).to_numpy()
        tot = ((y - y.mean()) ** 2).sum()
        within = lambda key: pd.DataFrame({"k": key, "y": y}).groupby("k").y.transform(lambda s: s - s.mean()).pow(2).sum()
        out["resolved_share"] = float((within(key_d) - within(key_du)) / tot)
        out["repeated_share"] = float(pd.Series(key_d).duplicated(keep=False).mean())
        out["prediction"] = "gain" if out["resolved_share"] >= THRESH else "no gain"
    print(out)
    rows.append(out)
json.dump({"rule": "classification: mixed-label share >= 1% predicts D+U > D in mean MLP MCC over 18 matched "
                   "configurations; regression: resolved variance share >= 1% predicts lower mean RMSE with D+U",
           "threshold": THRESH, "predictions": rows}, open(DATA / "predictions.json", "w"), indent=1)
