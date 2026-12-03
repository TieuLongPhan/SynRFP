"""Run the two locked stages of Request 102 after a provenance audit.

The selected-source JSON has status 'eligible_source_list', and a sources list
with source_id, task ('classification' or 'regression'), rows, canonical_overlap,
table_sha256 and agent_convention per source. Sources with an explicit middle
field declare a reactants-only primary policy and a both-sides sensitivity.
A corresponding local parquet
has rxn, y and exactly the pinned rows. The source-list commit must include
that JSON under Experiments/102_frozen_selection/publication_metadata.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest, sha256
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupKFold


CONFIG = "synrfp-wl-r2-b2048-parity"
ARMS = ("delta", "delta_union")
RELEASE = "9db5b2f9763730af9381eb6f68b669bdd24b542c"
STAT_FIELDS = ("mixed_label_share", "resolved_within_d_variance_share")


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def same_or_write(path, payload):
    if path.is_file():
        assert read(path)==payload, f"Changed input outside a new run directory: {path}"
        return
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def verified_inputs(args):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="", "External fits are configured for CPU"
    assert re.fullmatch(r"[0-9a-f]{40}",args.source_commit)
    manifest_bytes=subprocess.check_output(["git","show",f"{args.source_commit}:{args.source_manifest}"])
    manifest=json.loads(manifest_bytes)
    assert args.source_manifest.startswith("Experiments/102_frozen_selection/publication_metadata/")
    assert manifest["status"]=="eligible_source_list"
    ids={e["source_id"] for e in manifest["sources"]}
    tasks=pd.Series([e["task"] for e in manifest["sources"]]).value_counts()
    assert len(ids)==len(manifest["sources"])>=8 and tasks["classification"]>=3 and tasks["regression"]>=3
    for e in manifest["sources"]:
        assert re.fullmatch(r"[a-z0-9_-]+",e["source_id"])
        assert e["rows"]>=500 and e["canonical_overlap"]==0 and e["agent_convention"]
        assert e["task"]=="regression" or e["classes"]>=5
        path = args.data_dir/f"{e['source_id']}.parquet"
        assert sha(path)==e["table_sha256"], path
    request94=args.request94/"Experiments/94_rule_validation"
    revision=subprocess.check_output(["git","-C",str(args.request94),"rev-parse","HEAD"],text=True).strip()
    assert revision==RELEASE
    for relative in ("Experiments/94_rule_validation/fit.py","Experiments/94_rule_validation/predict.py",
                     "Experiments/20_focused_factorial/encode_factorial.py"):
        sealed=subprocess.check_output(["git","-C",str(args.request94),"show",f"{RELEASE}:{relative}"])
        assert (args.request94/relative).read_bytes()==sealed
    sys.path.insert(0,str(request94))
    return manifest


def split_sides(rxn):
    sides=re.split(r"(?<!-)>",rxn)
    if len(sides)!=3 or not sides[0] or not sides[2]:
        raise ValueError("Missing or malformed released reaction sides")
    return sides


def reaction_graph(rxn, agents, EF):
    if "->" not in rxn:
        return EF.Reaction.from_rsmi(rxn,agents=agents)
    from synkit.IO import smiles_to_graph

    left,middle,right=split_sides(rxn)
    if middle and agents in ("reactants","both"):
        left=f"{left}.{middle}"
    if middle and agents=="both":
        right=f"{right}.{middle}"
    graphs=[smiles_to_graph(side,drop_non_aam=False,use_index_as_atom_map=False)
            for side in (left,right)]
    if any(graph is None for graph in graphs):
        raise ValueError("Strict graph construction refused a dative-containing released reaction")
    return EF.Reaction.from_graph(*graphs)


def scaffold(rxn):
    product=split_sides(rxn)[2]
    molecules=[Chem.MolFromSmiles(s) for s in product.split(".")]
    if not all(molecules):
        raise ValueError(f"Cannot assign a scaffold to the released equation: {rxn}")
    for mol in molecules:
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
    mol=max(molecules,key=lambda m:(m.GetNumHeavyAtoms(),Chem.MolToSmiles(m)))
    Chem.RemoveStereochemistry(mol)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or Chem.MolToSmiles(mol)


def literal_precursor_tokens(left, tok, EF):
    from synkit.IO.mol_to_graph import MolToGraph
    from synrfp.graph.molecule import Molecule

    counts=Counter()
    recovered=0
    for component in left.split("."):
        mol=Chem.MolFromSmiles(component)
        if mol is None:
            mol=Chem.MolFromSmiles(component,sanitize=False)
            if mol is None:
                raise ValueError("The pinned literal precursor has unreadable atom or bond syntax")
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)
            # Preserve every written bond and formal charge. Use this descriptor
            # only for the exact D diagnostic, never the strict fit archive.
            graph=MolToGraph(node_attrs=EF.NODE_ATTRS,edge_attrs=EF.EDGE_ATTRS,
                             include_stereo_descriptors=False).transform(mol,drop_non_aam=False)
            assert graph.number_of_nodes()==mol.GetNumAtoms()
            assert graph.number_of_edges()==mol.GetNumBonds()
            counts.update(tok.tokens_graph(Molecule.from_nx_graph(graph),2))
            recovered+=1
        else:
            strict=reaction_graph(component+">>"+component,EF.AGENTS,EF)
            counts.update(tok.tokens_graph(strict.reactant,2))
    assert recovered==1, "Expected one independently audited literal precursor component"
    return counts


def placement_entries(args, manifest):
    if args.placement=="primary":
        return manifest["sources"]
    return [entry for entry in manifest["sources"] if "middle_policy_sensitivity" in entry]


def middle_policy(args, entry):
    return entry["middle_policy" if args.placement=="primary" else "middle_policy_sensitivity"]


def exact_middle_tokens(middle, tok, EF):
    # Legacy isolated positive ions in the frozen NiCOlit audit use repeated
    # plus notation. Numeric charges preserve the same element and formal
    # charge without altering the source or the strict feature mask.
    parts = middle.split(".")
    def spell_ion(component):
        m=re.fullmatch(r"\[([A-Z][a-z]?)(\+{3,})\]",component)
        return f"[{m[1]}+{len(m[2])}]" if m else component

    numeric=".".join(spell_ion(component) for component in parts)
    mol=reaction_graph(numeric+">>"+numeric,"drop",EF)
    return tok.tokens_graph(mol.reactant,2)


def encode(args, manifest):
    from predict import EF, group_ids, within

    # Keep the released three-field strings in the table. Apply only the
    # placement convention declared in the confirmed roster amendment.
    tok=EF._tokenizer("wl",EF.NODE_ATTRS,EF.EDGE_ATTRS)
    summaries=[]
    for entry in placement_entries(args,manifest):
        name=entry["source_id"]
        policy=middle_policy(args,entry)
        frame=pd.read_parquet(args.data_dir/f"{name}.parquet",columns=["rxn","y"])
        assert len(frame)==entry["rows"] and not frame.isna().any().any()
        classification=entry["task"]=="classification"
        y=frame.y.to_numpy(float) if not classification else np.unique(frame.y,return_inverse=True)[1]
        assert np.isfinite(y).all() and (not classification or np.unique(y).size==entry["classes"])
        has_agents=any(bool(split_sides(rxn)[1]) for rxn in frame.rxn)
        if has_agents and policy not in ("reactants","both"):
            raise ValueError(f"An amended agent convention is required for {name}")
        if not has_agents and policy!="as_released":
            raise ValueError(f"Unexpected agent policy for the two-field release {name}")
        agents=policy if has_agents else "drop"
        refused=set(entry.get("strict_refusal_rows",[]))
        literal=set(entry.get("literal_precursor_rows",[]))
        if refused and (not classification or not literal<=refused):
            raise ValueError("The audited refusal profile is scoped to classification")
        refused_rxn={frame.rxn.iat[i]: i in literal for i in refused}
        assert set(np.flatnonzero(frame.rxn.isin(refused_rxn)))==refused
        observed_refused=set()
        unique={}
        for reaction in dict.fromkeys(frame.rxn):
            try:
                mol=reaction_graph(reaction,agents,EF)
            except ValueError:
                if reaction not in refused_rxn:
                    raise
                observed_refused.add(reaction)
                left,middle,right=split_sides(reaction)
                if refused_rxn[reaction]:
                    r=literal_precursor_tokens(left,tok,EF)
                    endpoint=reaction_graph(right+">>"+right,"drop",EF)
                    p=tok.tokens_graph(endpoint.product,2)
                else:
                    endpoints=reaction_graph(reaction,"drop",EF)
                    r,p=(tok.tokens_graph(side,2) for side in (endpoints.reactant,endpoints.product))
                if agents=="reactants" and middle:
                    r=r+exact_middle_tokens(middle,tok,EF)
                # Under the both-sides convention the separately listed
                # spectators cancel from the exact classification D statistic.
                enc={arm:np.zeros(256,np.uint8) for arm in ARMS}
            else:
                r,p=(tok.tokens_graph(side,2) for side in (mol.reactant,mol.product))
                enc=EF.encode_tokens(r,p,"parity")
            d,u,_=EF.token_algebra(r,p)
            unique[reaction]=tuple(sorted(d.items())),tuple(sorted(u.items())),enc,scaffold(reaction)
        assert observed_refused==set(refused_rxn), f"Changed strict encoder refusal roster for {name}"
        d=group_ids(unique[r][0] for r in frame.rxn)
        du=group_ids(unique[r][:2] for r in frame.rxn)
        if classification:
            value=float((pd.Series(y).groupby(d).transform("nunique")>1).mean())
        else:
            values=pd.Series(y)
            total=float(((values-values.mean())**2).sum())
            assert total>0, name
            value=max(0.0,(within(values,d)-within(values,du))/total)
        path=args.out/f"features_{name}.npz"
        arrays={f"{CONFIG}-{arm}":np.stack([unique[r][2][arm] for r in frame.rxn]) for arm in ARMS}
        arrays.update(target=y,groups=np.array([unique[r][3] for r in frame.rxn],dtype=str),
                      ok=(~frame.rxn.isin(observed_refused)).to_numpy(bool))
        temp=path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,**arrays)
        temp.replace(path)
        summaries.append(dict(source_id=name,rows=len(y),task=entry["task"],
                              statistic=STAT_FIELDS[not classification],share=value,
                              middle_policy=policy,placement=args.placement,
                              strict_feature_refusals=len(refused),literal_precursor_rows=len(literal),
                              features_sha256=sha(path)))
        print(name,len(y),value,flush=True)
    same_or_write(args.out/"PREFIT.json",dict(source_commit=args.source_commit,source_statistics=summaries,
                                              placement=args.placement,request94_commit=RELEASE))
    pd.DataFrame(summaries).drop(columns="features_sha256").to_csv(args.out/"frozen_statistics.csv",index=False)


def make_selectors(F, groups, target, classification):
    frame=pd.DataFrame({"group":groups})
    outer=F.make_folds(frame,target,classification,"shuffled")
    inner={}
    for (repeat,fold),(train,valid,test) in outer.items():
        available=np.sort(np.r_[train,valid])
        opening=5+5*repeat+fold
        cv=GroupKFold(n_splits=5,shuffle=True,random_state=opening)
        for i,(learn,check) in enumerate(cv.split(available,groups=groups[available])):
            train_set,test_set=available[learn],available[check]
            assert not np.intersect1d(groups[test],groups[np.r_[train_set,test_set]]).size
            assert not np.intersect1d(groups[train_set],groups[test_set]).size
            a,b=F.local_split(train_set,target,classification)
            inner[opening,i]=(a,b,test_set)
    assert len(outer)==25 and len(inner)==125
    return outer|inner


def selector_digest(folds):
    result=sha256()
    for repeat,fold in product(range(5),repeat=2):
        selections=[folds[repeat,fold], *(folds[5+5*repeat+fold,i] for i in range(5))]
        for partition in selections:
            for index in partition:
                result.update(np.array([len(index)],dtype="<u8").tobytes())
                result.update(np.asarray(index,dtype="<u8").tobytes())
    return result.hexdigest()


def summarize_outer(outer, root):
    rows=[]
    for source,group in outer.groupby("source_id",sort=True):
        task=group.task.iloc[0]
        policies=["always_d","always_du","threshold","nested"]
        by_repeat=group.groupby("repeat")[policies].mean()
        means=by_repeat.mean()
        for policy in policies:
            rows.append(dict(source_id=source,task=task,policy=policy,
                             mean_oracle_gap=means[policy],repeat_sd=by_repeat[policy].std(ddof=1),
                             mean_du_minus_d=group.du_minus_d.mean(),
                             share=group.share.iloc[0]))
    pd.DataFrame(rows).to_csv(root/"source_policy_effects.csv",index=False)
    summary=pd.DataFrame(rows)
    tests=[]
    for scope in ("classification","regression","all_sources"):
        subset=summary if scope=="all_sources" else summary[summary.task==scope]
        for policy,g in subset.groupby("policy"):
            factor=np.where(g.task.eq("classification") & (scope=="all_sources"),100.,1.)
            values=g.mean_oracle_gap.to_numpy()*factor
            rng=np.random.default_rng(2026)
            boot=values[rng.integers(len(values),size=(10_000,len(values)))].mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
            tests.append(dict(task_scope=scope,policy=policy,sources=len(values),mean_oracle_gap=values.mean(),
                              ci_low=lo,ci_high=hi,draws=10_000))
    pd.DataFrame(tests).to_csv(root/"policy_summary.csv",index=False)
    src=summary[summary.policy=="threshold"]
    delta=src.mean_du_minus_d.to_numpy()
    predicted=src.share.to_numpy()>=.01
    cutoff=np.where(src.task.eq("classification"),.005,1.)
    secondary=dict(n_sources=len(src),sign_correct=int((predicted==(delta>0)).sum()),
                   zero_difference=int((delta==0).sum()),material_difference=int((abs(delta)>cutoff).sum()))
    same_or_write(root/"policy_secondary.json",secondary)


def fit_with_storage_reserve(job):
    import fit as F
    floor=(40*1024+256)*1024**2
    if shutil.disk_usage(F.STATE["root"]).free < floor:
        raise RuntimeError("Local output volume has reached its reserve")
    return F.fit_job(job)


def fit(args, manifest):
    import fit as F

    assert args.confirmed_source_commit==args.source_commit, "Wait for the paper agent to confirm this exact source commit"
    stats=read(args.out/"PREFIT.json")
    assert stats["source_commit"]==args.source_commit and stats["placement"]==args.placement
    plan=dict(statistics_sha256=sha(args.out/"PREFIT.json"),code_sha256=sha(Path(__file__)),
              source_commit=args.source_commit,placement=args.placement,params=F.PARAMS,
              packages={k:version(k) for k in ("numpy","pandas","scikit-learn","torch","rdkit","synkit")})
    same_or_write(args.out/"FIT_PLAN.json",plan)
    plan_hash=sha(args.out/"FIT_PLAN.json")
    outer_results=[]
    for entry, audit in zip(placement_entries(args,manifest),stats["source_statistics"],strict=True):
        name=entry["source_id"]
        assert audit["source_id"]==name
        path=args.out/f"features_{name}.npz"
        assert sha(path)==audit["features_sha256"]
        with np.load(path,allow_pickle=False) as z:
            y,groups,ok=z["target"],z["groups"],z["ok"]
            assert np.count_nonzero(~ok)==audit["strict_feature_refusals"]
            arrays={k:z[k] for k in z.files if k.startswith(CONFIG)}
        classification=entry["task"]=="classification"
        folds=make_selectors(F,groups,y,classification)
        assert np.unique(groups).size==entry["scaffold_groups"]
        assert selector_digest(folds)==entry["selector_sha256"], f"Unmatched frozen selectors for {name}"
        F.STATE.update(root=args.out,plan_hash=plan_hash,endpoints={name:dict(
            task=entry["task"],target=y,arrays=arrays,ok=ok,
            indicators=np.empty((len(y),0),np.float32),folds=folds)})
        jobs=[(name,CONFIG,arm,r,f) for (r,f),arm in product(folds,ARMS)]
        with ProcessPoolExecutor(max_workers=args.jobs,initializer=F.init_worker) as pool:
            cells=[]
            for i,result in enumerate(pool.map(fit_with_storage_reserve,jobs),1):
                cells.append(result)
                if i%25==0:
                    print(name,args.placement,f"{i}/300 verified fits",flush=True)
        assert len(cells)==300
        c=pd.DataFrame(cells)
        metric="mcc" if classification else "rmse"
        wide=c.pivot(index=["repeat","fold"],columns="mode",values=metric)
        for (repeat,fold),row in wide[wide.index.get_level_values("repeat")<5].iterrows():
            inner=wide.loc[5+5*repeat+fold].mean()
            d,du=(float(row[m]) for m in ARMS)
            gain=du-d if classification else 100*(d-du)/d
            preferred=inner.delta_union>inner.delta if classification else inner.delta_union<inner.delta
            threshold=audit["share"]>=.01
            effect=(min(-gain,0.),min(gain,0.))
            outer_results.append(dict(source_id=name,task=entry["task"],repeat=repeat,fold=fold,share=audit["share"],
                                      metric=metric,d_score=d,du_score=du,du_minus_d=gain,
                                      nested_pick_du=bool(preferred),always_d=effect[0],always_du=effect[1],
                                      threshold=effect[threshold],nested=effect[int(preferred)]))
        print(name,"300 fits verified",flush=True)
    outer=pd.DataFrame(outer_results)
    outer.to_csv(args.out/"outer_policy_cells.csv",index=False)
    summarize_outer(outer,args.out)
    same_or_write(args.out/"FIT_COMPLETE.json",dict(source_commit=args.source_commit,placement=args.placement,
                    sources=len(placement_entries(args,manifest)),fits=300*len(placement_entries(args,manifest)),
                    outputs_sha256={p.name:sha(p) for p in args.out.glob("*") if p.suffix==".csv"}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("encode_after_selection","fit_after_confirmation"))
    p.add_argument("--placement",choices=("primary","sensitivity"),required=True)
    p.add_argument("--source-commit",required=True)
    p.add_argument("--source-manifest",required=True)
    p.add_argument("--confirmed-source-commit")
    p.add_argument("--request94",type=Path,required=True)
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=1)
    args=p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    manifest=verified_inputs(args)
    args.out.mkdir(parents=True,exist_ok=True)
    {"encode_after_selection": encode,"fit_after_confirmation":fit}[args.stage](args,manifest)


if __name__=="__main__":
    main()
