"""Verify the frozen prediction statistics with unsketched WL radius-2 counts."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

from encode import DATA, EF, sha


def exact_pair(rxn, tokenizer):
    try:
        reaction = EF.Reaction.from_rsmi(rxn, agents=EF.AGENTS)
        sides = [tokenizer.tokens_graph(side, 2) for side in (reaction.reactant, reaction.product)]
    except Exception:
        return None
    delta, union, _ = EF.token_algebra(*map(Counter, sides))
    return tuple(sorted(delta.items())), tuple(sorted(union.items()))


def group_ids(keys):
    groups = {}
    return [groups.setdefault(key, len(groups)) for key in keys]


def ceiling(labels, groups):
    return pd.crosstab(groups, labels).max(axis=1).sum() / len(labels)


def within(values, groups):
    centred = values - values.groupby(groups).transform("mean")
    return float((centred ** 2).sum())


def replay(endpoint, tokenizer, cache):
    frame = pd.read_parquet(DATA / f"{endpoint['endpoint']}.parquet")
    keys = []
    for rxn in frame.rxn:
        if rxn not in cache:
            cache[rxn] = exact_pair(rxn, tokenizer)
        keys.append(cache[rxn])
    ok = np.array([key is not None for key in keys])
    frame = frame[ok].reset_index(drop=True)
    keys = [key for key in keys if key is not None]
    columns = [c for c in frame if c.startswith("ind_")]
    context = [tuple(values) for values in frame[columns].to_numpy()]
    delta = group_ids((key[0], values) for key, values in zip(keys, context))
    joint = group_ids((*key, values) for key, values in zip(keys, context))
    result = dict(endpoint=endpoint["endpoint"], rows_tokenized=int(ok.sum()), rows_total=len(ok))
    if endpoint["task"] == "classification":
        share = float((frame.y.groupby(delta).transform("nunique") > 1).mean())
        gain = 100 * (ceiling(frame.y, joint) - ceiling(frame.y, delta))
        result.update(mixed_label_share=share, ceiling_gain_pp=gain,
                      prediction="gain" if share >= 0.01 else "no gain",
                      prediction_secondary="gain" if gain >= 0.1 else "no gain")
    else:
        y = frame.y.astype(float)
        total = float(((y - y.mean()) ** 2).sum())
        share = (within(y, delta) - within(y, joint)) / total
        result.update(resolved_share=share,
                      repeated_share=float(pd.Series(delta).duplicated(keep=False).mean()),
                      prediction="gain" if share >= 0.01 else "no gain")
    for key, actual in result.items():
        expected = endpoint[key]
        matched = actual == expected if isinstance(actual, str) else np.isclose(
            actual, expected, atol=1e-12, rtol=0)
        if not matched:
            raise ValueError(f"Frozen prediction discrepancy for {endpoint['endpoint']}: {key}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    path = DATA / "predictions.json"
    if args.receipt.resolve().is_relative_to(DATA.resolve()):
        raise ValueError("Write verification receipts outside the frozen inputs")
    RDLogger.DisableLog("rdApp.*")
    tokenizer = EF._tokenizer("wl", EF.NODE_ATTRS, EF.EDGE_ATTRS)
    predictions = json.loads(path.read_text())["predictions"]
    cache = {}
    endpoints = []
    for endpoint in predictions:
        result = replay(endpoint, tokenizer, cache)
        endpoints.append(result)
        print(f"{endpoint['endpoint']}: all frozen statistics and calls verified", flush=True)
    receipt = dict(method="WL radius 2 with full signed and pooled tuple equality",
                   predictions_sha256=sha(path), driver_sha256=sha(Path(__file__)), endpoints=endpoints)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
