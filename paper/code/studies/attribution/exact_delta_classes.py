"""E3: exact uncompressed signed-delta identity classes. usage: python exact_delta_classes.py OUT.csv
For each dataset and condition placement, group reactions whose full signed token difference
(WL radius 2, before hashing) is identical; report coverage and within-class yield variance."""
import sys, numpy as np, pandas as pd
from features import bh_rows, suzuki_rows, tokens, _tokenizer, NODE, EDGE
tok = _tokenizer("wl", NODE, EDGE); rows = []
for name, recs in (("bh", bh_rows()), ("suzuki", suzuki_rows())):
    for place in ("R", "A", "S"):
        keys = []
        for r in recs:
            tr, tp = tokens(r, place, tok, 2)
            d = {t: tp.get(t, 0) - tr.get(t, 0) for t in tr.keys() | tp.keys()}
            keys.append(hash(frozenset((t, c) for t, c in d.items() if c)))
        df = pd.DataFrame(dict(k=keys, y=[r["y"] for r in recs]))
        g = df.groupby("k").y
        multi = g.transform("size") > 1
        within = (df.y - g.transform("mean"))[multi]
        rows.append(dict(dataset=name, place=place, n=len(df), n_classes=df.k.nunique(),
                         frac_in_multi_classes=multi.mean(), within_class_var=float((within ** 2).mean()) if multi.any() else np.nan,
                         total_var=float(df.y.var()), frac_var_within=float((within ** 2).sum() / ((df.y - df.y.mean()) ** 2).sum())))
pd.DataFrame(rows).to_csv(sys.argv[1], index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
