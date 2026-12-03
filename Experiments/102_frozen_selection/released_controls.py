"""Aggregate released scores by provenance family and audit tokenizer coverage."""
import argparse
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd


PAPER = "e01792d85dca3d51eb9b7eea3dfd1a267580797c"
PREFIX = "data/benchmark_refresh/source_data/"
RELEASE = "Experiments/65_default_optimal/publication_metadata/default_optimal_v1"
FACTORIAL = "Experiments/56_factorial_refresh/publication_metadata/corrected_full_cohort_v1"
TASKS = dict(classification="mcc", clustering="ami", yield_="r2", barrier="rmse",
             feasibility="auroc", reagent="micro_f1", condition="micro_f1")
BASES = ("drfp","crxnfp","rdkit_diff","rdkit_struct","rxnfp_mlm")
METHODS = ("synrfp_default",*BASES)
BARRIER = {
    "cyclo": "Dipolar cycloaddition",
    "b97xd3": "GDB small-molecule exploration",
    "gdb7": "GDB small-molecule exploration",
    "e2": "E2/SN2 substitution/elimination",
    "e2sn2": "E2/SN2 substitution/elimination",
    "sn2": "E2/SN2 substitution/elimination",
    "rdb7": "RDB7",
    "rgd1": "RGD1",
    "snar": "SNAr",
}
YIELD = {"bh_classic":"Buchwald-Hartwig HTE","ncs_bh":"Buchwald-Hartwig HTE",
         "suzuki_hte":"Suzuki-Miyaura HTE","uspto_yield":"USPTO yield"}
CLASS = {"ecreact":"ECReact","mech":"Mech","schneider":"Schneider",
         "syntemp":"SynTemp","tpl":"TPL","uspto50k":"USPTO50K"}


def family(task, endpoint):
    if task in ("classification", "clustering"):
        return CLASS[endpoint.split("_")[0]]
    if task=="barrier":
        return BARRIER[endpoint]
    if task=="yield":
        return YIELD[endpoint]
    return {"frea_expert":"FREA","uspto500_reagent":"USPTO-500K","uspto_condition":"USPTO condition"}[endpoint]


def read_release(paper, filename, hashes):
    path = PREFIX + filename
    blob = subprocess.check_output(["git","-C",str(paper),"show",f"{PAPER}:{path}"])
    hashes[path] = sha256(blob).hexdigest()
    return pd.read_csv(BytesIO(blob))


def family_summary(paper, out):
    hashes, rows, scope = {}, [], []
    for task,metric in TASKS.items():
        task=task.rstrip("_")
        frame=read_release(paper, f"{task}_eval_cells.csv", hashes)
        frame=frame[frame.method.isin(METHODS)]
        if task=="clustering":
            frame=frame[frame.population=="all_rows"]
        if task=="barrier":
            frame=frame[frame.protocol.str.endswith("group_kfold")]
        if task=="classification":
            frame=frame[frame.model=="mlp"]
        if task in ("reagent","condition"):
            frame=frame[frame.protocol=="group_disjoint"]
        keys=[k for k in ("dataset","protocol","model","split","repeat","fold","seed","population") if k in frame]
        pair=frame.pivot(index=keys,columns="method",values=metric)
        assert set(pair)==set(METHODS) and pair.notna().all().all(), task
        if task=="yield":
            # Average folds within EACH published repeat before weighting protocols equally.
            repeats=pair.reset_index().split.str.extract(r"^i(\d+)_")[0]
            pair=pair.reset_index()
            pair["evaluation_unit"]=repeats.where(repeats.notna(),pair.split)
            pair=pair.groupby(["dataset","protocol","evaluation_unit"])[list(METHODS)].mean()
        panels=pair.groupby(level=["dataset","protocol"]).mean()
        endpoints=panels.groupby(level="dataset").mean()
        endpoints["source_family"]=[family(task,ds) for ds in endpoints.index]
        for source,g in endpoints.groupby("source_family"):
            if metric=="rmse":
                # Normalize before pooling kcal/mol scales across cohorts.
                scores=g[list(METHODS)].div(g.synrfp_default,axis=0).mean()*100
                best=scores[list(BASES)].idxmin()
                effect=scores[best]-scores.synrfp_default
                units="percentage points of default RMSE"
            else:
                scores=g[list(METHODS)].mean()
                best=scores[list(BASES)].idxmax()
                effect=scores.synrfp_default-scores[best]
                units=metric
            rows.append(dict(task=task,source_family=source,endpoints=";".join(g.index),metric_units=units,
                             default_score=scores.synrfp_default,best_baseline=best,baseline_score=scores[best],
                             difference=effect,**{f"score_{b}":scores[b] for b in BASES}))
            for ds in g.index:
                scope.append(dict(task=task,source_family=source,endpoint=ds,
                                  protocols=";".join(panels.loc[ds].index)))
    frame=pd.DataFrame(rows)
    frame.to_csv(out/"source_family_effects.csv",index=False)
    pd.DataFrame(scope).to_csv(out/"source_family_scope.csv",index=False)
    summary=[]
    for task,g in frame.groupby("task",sort=False):
        effects=g.difference.to_numpy()
        n=len(effects)
        low=high=None
        if n>=5:
            rng=np.random.default_rng(2026)
            means=effects[rng.integers(n,size=(10_000,n))].mean(axis=1)
            low,high=np.quantile(means,(.025,.975))
        summary.append(dict(task=task,metric_units=g.metric_units.iloc[0],source_families=n,
                            mean_difference=effects.mean(),ci_low=low,ci_high=high,
                            bootstrap_draws=10_000 if n>=5 else 0))
    pd.DataFrame(summary).to_csv(out/"source_family_summary.csv",index=False)
    return {"paper_commit":PAPER,"inputs_sha256":hashes}


def tokenizer_audit(repo,out):
    from synrfp.graph.molecule import Molecule
    from synrfp.tokenizers.nauty import NautyTokenizer
    from synrfp.tokenizers.wl import WLTokenizer

    config=repo/FACTORIAL/"configurations.json"
    document=json.loads(config.read_text())
    all_tokenizers=sorted({x["tokenizer"] for x in document.values()})
    assert set(all_tokenizers)=={"wl","morgan","path"}
    release_rows={}
    for name in [k.rstrip("_") for k in TASKS]:
        p=repo/RELEASE/name/"cells.csv"
        frame=pd.read_csv(p,low_memory=False)
        syn=frame[frame.method.isin(("synrfp_default","synrfp_optimal"))]
        values=sorted(syn.configuration.unique())
        assert all(v.startswith(("synrfp-wl-","synrfp-morgan-","synrfp-path-")) for v in values), values
        release_rows[name]={"sha256":sha256(p.read_bytes()).hexdigest(),"configurations":values,"cells":len(syn)}
    atoms={s:Molecule.from_dicts({1:{"element":s,"aromatic":False,"charge":0,"hcount":0}}, {})
           for s in ("C","O")}
    rows=[]
    for klass,reuse in ((NautyTokenizer,False),(NautyTokenizer,True),(WLTokenizer,False)):
        tok=klass(node_attrs=["element","aromatic","charge","hcount"],edge_attrs=["order"])
        c = tok.tokens_graph(atoms["C"],0)
        other=tok if reuse else klass(node_attrs=["element","aromatic","charge","hcount"],edge_attrs=["order"])
        o=other.tokens_graph(atoms["O"],0)
        rows.append(dict(tokenizer=klass.__name__,same_tokenizer_instance=reuse,
                         carbon_token=next(iter(c)),oxygen_token=next(iter(o)),separate=c!=o))
    pd.DataFrame(rows).to_csv(out/"tokenizer_one_atom.csv",index=False)
    return {"factorial_configurations_sha256":sha256(config.read_bytes()).hexdigest(),
            "factorial_tokenizers":all_tokenizers,"released_benchmark":release_rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--paper",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    provenance={"source_families":family_summary(args.paper,args.out),
                "tokenizers":tokenizer_audit(args.repo,args.out)}
    (args.out/"archive_receipt.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__=="__main__":
    main()
