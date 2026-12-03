"""Matched role-aware Morgan and concatenated side controls (101G and 102B)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from scipy.stats import wilcoxon
from sklearn.metrics import r2_score

from synrfp.encode.core import fingerprint_from_tokens


ARMS = ("mirji_morgan", "concatenated_sides")
GEN = GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
STATE = {}


def checked(path, digest):
    with Path(path).open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == digest, path
    return Path(path)


@lru_cache(maxsize=4096)
def molecule_vector(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Mirji encoding refused a component: {smiles}")
    out = np.zeros(2048, np.float32)
    for index, count in GEN.GetCountFingerprint(mol).GetNonzeroElements().items():
        out[index] = min(count, 50)
    return np.log1p(out)


def mirji(left, middle, right):
    r, m, p = (sum(map(molecule_vector, side), np.zeros(2048, np.float32))
               for side in (left, middle, right))
    change = p - (r + m)
    return np.concatenate((r, m, p, p-r, change, np.abs(change),
                           np.array([len(left), len(middle), len(right), bool(left),
                                     bool(middle), len(left)+len(middle)+len(right)], np.float32)))


def side_sketch(reactant, product):
    # Apply the existing parity sketch to the support of each unsigned side.
    # The empty reference makes the union algebra return exactly that support.
    return np.concatenate([fingerprint_from_tokens(side, {}, mode="union", bits=1024, seed=1)
                           for side in (reactant, product)])


def matched_screens(args):
    from joblib import Parallel, delayed
    import features
    from run_ablation import fit_cell, partitions

    archived = pd.read_csv(args.e1_archive/"predictions.csv.gz")
    archived = archived[(archived.split_type=="grouped") & (archived.placement=="S")
                        & archived.conditions & (archived.arm=="d_pooled")]
    released = pd.read_csv(args.e1_archive/"grouped_oof.csv")
    results, cells = [], []
    for name, (filename, _) in features.DATASETS.items():
        records = features.read_records(name, args.e1_data/filename)
        data = features.feature_arrays(records)
        data["S_mirji_morgan"] = np.stack([mirji(r.substrates, (), r.products) for r in records])
        data["S_concatenated_sides"] = np.stack([
            side_sketch(features.side_counts(r.substrates), features.side_counts(r.products)) for r in records
        ])
        folds = [p for p in partitions(data["group"]) if p.kind=="grouped"]
        controls = archived[archived.dataset==name].set_index("sample_id").reindex(data["sample_id"])
        predictions = {"DU": controls.predicted_yield.to_numpy()}
        np.testing.assert_allclose(data["y"], controls.observed_yield, rtol=0, atol=1e-12)
        ref = released[(released.dataset==name) & (released.placement=="S") & released.conditions
                       & (released.left=="d_pooled") & (released.right=="d2048")].iloc[0]
        assert abs(r2_score(data["y"], predictions["DU"])-ref.left_r2) < 1e-12
        jobs = [(p, a) for p in folds for a in ARMS]
        fits = Parallel(n_jobs=args.jobs)(delayed(fit_cell)(name,data,p,"S",True,a) for p,a in jobs)
        predictions.update({a: np.full(len(data["y"]), np.nan) for a in ARMS})
        for (p, a), (_, test, values) in zip(jobs, fits, strict=True):
            assert (controls.split.to_numpy()[test] == p.name).all()
            predictions[a][test] = values
            cells.append(dict(dataset=name, split=p.name, comparator=a, n_test=len(test),
                              r2_du=r2_score(data["y"][test], predictions["DU"][test]),
                              r2_comparator=r2_score(data["y"][test], values)))
        y = data["y"]
        groups = [np.flatnonzero(data["group"]==g) for g in np.unique(data["group"])]
        rng = np.random.default_rng(2026)
        draws = [np.concatenate([groups[i] for i in ids])
                 for ids in rng.integers(len(groups), size=(10_000,len(groups)))]
        for arm in ARMS:
            p, b = predictions["DU"], predictions[arm]
            effects = [r2_score(y[d],p[d])-r2_score(y[d],b[d]) for d in draws]
            low, high = np.quantile(effects,[.025,.975])
            results.append(dict(dataset=name, comparator=arm, units="r2", paired_groups=len(groups),
                                r2_du=r2_score(y,p), r2_comparator=r2_score(y,b),
                                difference=r2_score(y,p)-r2_score(y,b), ci_low=low, ci_high=high))
    pd.DataFrame(cells).to_csv(args.out/"matched_cells.csv",index=False)
    pd.DataFrame(results).to_csv(args.out/"matched_tests.csv",index=False)


def expanded_encode(sides):
    from synkit.IO import smiles_to_graph
    from synrfp.graph.reaction import Reaction
    from synrfp.tokenizers.wl import WLTokenizer

    left, right = sides
    pair = Reaction.from_graph(*(smiles_to_graph(s,drop_non_aam=False,use_index_as_atom_map=False)
                                 for s in sides))
    tok = WLTokenizer(node_attrs=["element","aromatic","charge","hcount"],edge_attrs=["order"])
    r, p = (tok.tokens_graph(m,2) for m in (pair.reactant,pair.product))
    return (np.packbits(side_sketch(r,p)), mirji(left.split("."), (), right.split(".")),
            np.packbits(np.concatenate([fingerprint_from_tokens(r,p,mode=m,bits=1024,seed=1)
                                        for m in ("delta","union")])))


def regression(packed, train, validation, test, y_train, y_validation, params):
    # Request 98's native fit, with a dense input path for the Morgan comparator.
    from fit98 import require
    import torch
    from torch import nn

    def dense(rows):
        values = packed[rows]
        if packed.dtype == np.uint8:
            values = np.unpackbits(values, axis=1)
        return torch.from_numpy(values.astype(np.float32, copy=False))

    mean, scale = float(y_train.mean()), float(y_train.std())
    if scale < 1e-12:
        scale = 1.0
    yt, yv = [torch.from_numpy(((target - mean) / scale).astype(np.float32))
              for target in (y_train, y_validation)]
    xv = dense(validation)
    torch.manual_seed(params["seed"])
    network = nn.Sequential(nn.Linear(xv.shape[1], params["hidden"]), nn.ReLU(), nn.Linear(params["hidden"], 1))
    optimizer = torch.optim.Adam(network.parameters(), lr=params["learning_rate"],
                                 weight_decay=params["weight_decay"])
    loss_function = nn.MSELoss()
    best, stopping, stale = float("inf"), float("inf"), 0
    for epoch in range(1, params["max_epochs"] + 1):
        network.train()
        for offset in torch.randperm(len(train)).split(params["batch_size"]):
            x = dense(train[offset.numpy()])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(network(x).squeeze(-1), yt[offset])
            require(torch.isfinite(loss), "Nonfinite training loss")
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            value = float(loss_function(network(xv).squeeze(-1), yv))
        require(np.isfinite(value), "Nonfinite validation loss")
        if value < best:
            best, selected = value, epoch
            state = {k: v.detach().clone() for k, v in network.state_dict().items()}
        if value < stopping - params["min_delta"]:
            stopping, stale = value, 0
        else:
            stale += 1
        if stale >= params["patience"]:
            break
    network.load_state_dict(state)
    with torch.no_grad():
        scores = [network(dense(test[i:i + 4096])).squeeze(-1).numpy()
                  for i in range(0, len(test), 4096)]
    prediction = np.concatenate(scores).astype(np.float64) * scale + mean
    checkpoint = dict(state_dict=state, selected_epoch=selected, epochs=epoch,
                      target_mean=mean, target_scale=scale, best_validation_mse_standardized=best)
    return prediction, checkpoint


def expanded_fit(task):
    part, arm = task
    import torch

    from fit98 import PARTS, metric

    split = part["split"]
    cache = STATE["out"]/f"{split}_{arm}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    with np.load(checked(part["selector"],part["selector_sha256"]),allow_pickle=False) as z:
        train, val, test = (z[k] for k in PARTS)
    y = STATE["y"]
    features = STATE[arm]
    values, model = regression(features,train,val,test,y[train],y[val],part["params"])
    weights = cache.with_suffix(".pt")
    torch.save(model,weights)
    np.save(cache.with_suffix(".npy"),values,allow_pickle=False)
    result = dict(dataset="ncs_bh",split=split,arm=arm,n_train=len(train),n_test=len(test),
                  selector_sha256=part["selector_sha256"], **metric(y[test],values))
    cache.write_text(json.dumps(result)+"\n")
    print(split,arm,round(result["r2"],5),flush=True)
    return result


def expanded_panel(args):
    def sha(path):
        with Path(path).open("rb") as stream:
            return file_digest(stream,"sha256").hexdigest()

    plan_path = args.expanded_plan
    plan = json.loads(plan_path.read_text())
    feature = plan["features"]["ncs_bh"]
    ref_path = checked(feature["path"],feature["sha256"])
    table = checked(args.expanded_table,feature["table_sha256"])
    source = pd.read_csv(table,usecols=["left","right","yield_pct"],keep_default_na=False, float_precision="round_trip")
    with np.load(ref_path,allow_pickle=False) as z:
        expected, y = z["DU"],z["y"]
    np.testing.assert_array_equal(y,source.yield_pct)
    feature_cache = args.out/"expanded_features.npz"
    if feature_cache.is_file():
        with np.load(feature_cache,allow_pickle=False) as z:
            assert z["plan_sha256"].item()==sha(plan_path) and z["script_sha256"].item()==sha(__file__)
            sides,morgan= z["concatenated_sides"],z["mirji_morgan"]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            matrices = list(pool.map(expanded_encode,source[["left","right"]].itertuples(index=False,name=None),chunksize=100))
        sides,morgan,actual = (np.stack(a) for a in zip(*matrices,strict=True))
        np.testing.assert_array_equal(actual,expected)
        np.savez(args.out/"expanded_features.npz",concatenated_sides=sides,mirji_morgan=morgan,
                 plan_sha256=sha(plan_path),script_sha256=sha(__file__))
    print(f"Verified {len(y)} D+U rows against Request 98",flush=True)
    if args.encode_only:
        return
    from fit98 import initialize
    STATE.update(out=args.out, y=y, DU=expected, concatenated_sides=sides, mirji_morgan=morgan)
    parts = [p for p in plan["splits"] if p["dataset"]=="ncs_bh"]
    assert len(parts)==40
    tasks=[(p,arm) for p in sorted(parts,key=lambda p:p["n_train"],reverse=True) for arm in ("DU",*ARMS)]
    with ProcessPoolExecutor(max_workers=args.jobs,initializer=initialize) as pool:
        rows=list(pool.map(expanded_fit,tasks))
    cells=pd.DataFrame(rows)
    cells.to_csv(args.out/"expanded_cells.csv",index=False)
    iterations=cells.assign(iteration=cells.split.str.extract(r"^i(\d+)_").astype(int))
    grouped=iterations.groupby(["iteration","arm"]).r2.mean().unstack()
    assert grouped.shape==(10,3)
    result=[]
    for arm in ARMS:
        effect=grouped.DU-grouped[arm]
        result.append(dict(dataset="ncs_bh",comparator=arm,units="r2",iterations=len(effect),
                           r2_du=grouped.DU.mean(),r2_comparator=grouped[arm].mean(),
                           difference=effect.mean(),p_value=wilcoxon(effect).pvalue))
    pd.DataFrame(result).to_csv(args.out/"expanded_tests.csv",index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("matched","expanded"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--jobs",type=int,required=True)
    p.add_argument("--encode-only",action="store_true")
    for flag in ("e1-data","e1-archive","expanded-plan","expanded-table"):
        p.add_argument(f"--{flag}",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    {"matched":matched_screens,"expanded":expanded_panel}[args.mode](args)


if __name__=="__main__":
    main()
