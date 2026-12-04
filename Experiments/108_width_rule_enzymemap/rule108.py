"""Apply the frozen Request 102 statistic using outer training rows only."""
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
import argparse
import sys
import time

import numpy as np
import pandas as pd

from common108 import HERE, OUTPUT, RUNS, RUNTIME, WORKSPACE, check, git_file, read, receipt, require, sha

REPO102=WORKSPACE/"SynRFP-frozen-results"
REVISION="69124dd803d4e370454bf433f5e14a51891f89b6"
SOURCE="a8c9cb543a990ce1964f1074b087db9306af87dc"
SOURCE_REPO=WORKSPACE/"SynRFP-frozen-sources"
RULE94=WORKSPACE/"SynRFP-rule-validation"
TABLES=RUNS/"request102a_source_audit_v1/eligible_tables"
ARCHIVE=RUNS/"request102b_external_amended_v2"
ROOT102=Path("Experiments/102_frozen_selection")
MANIFEST=ROOT102/"publication_metadata/frozen_sources_v1/eligible_sources.json"
RELEASE=ROOT102/"publication_metadata/frozen_results_v1/A"
GLOBAL={}


def statistic(y,d,du,c,within):
    v=pd.Series(y)
    if c:
        return float((v.groupby(d).transform("nunique")>1).mean())
    total=float(((v-v.mean())**2).sum())
    require(total>0,"Undefined training-only variance statistic")
    return max(0.,(within(v,d)-within(v,du))/total)


def initialize():
    code=git_file(REPO102,REVISION,ROOT102/"frozen_evaluation.py")
    sys.path.insert(0,str(code.parent))
    import frozen_evaluation as frozen
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    seal=git_file(REPO102,REVISION,RELEASE/"COMPLETE.json")
    public=read(seal)
    require(public["source_commit"]==SOURCE,"Changed roster")
    manifest=git_file(SOURCE_REPO,SOURCE,MANIFEST)
    roster=read(manifest)
    cfg=SimpleNamespace(source_commit=SOURCE,source_manifest=str(MANIFEST),data_dir=TABLES,request94=RULE94)
    # Source commit and Request 94's helpers are read by the released validator.
    require(frozen.verified_inputs(cfg)==roster,"Different release manifest")
    import fit
    import predict
    outer={}
    stats={}
    caches={}
    pins={str(x):sha(x) for x in (code,seal,manifest)}
    for scope,folder in (("primary","primary"),("sensitivity","sensitivity_refitted")):
        get=lambda name: check(REPO102/RELEASE/folder/name,public["outputs_sha256"][f"{folder}/{name}"])
        stat=get("frozen_statistics.csv")
        cells=get("outer_policy_cells.csv")
        plan=get("FIT_PLAN.json")
        settings=read(plan)
        require(settings["code_sha256"]==sha(code) and settings["source_commit"]==SOURCE
                and settings["placement"]==scope and settings["params"]==fit.PARAMS,"Changed fitting recipe")
        for package,expected in settings["packages"].items():
            require(version(package)==expected,f"Changed Request 102 runtime package {package}")
        prefit=check(ARCHIVE/scope/"PREFIT.json",settings["statistics_sha256"])
        for path in (stat,cells,plan,prefit):
            pins[str(path)]=sha(path)
        outer[scope]=pd.read_csv(cells,float_precision="round_trip")
        stats[scope]=pd.read_csv(stat,float_precision="round_trip").set_index("source_id")
        for row in read(prefit)["source_statistics"]:
            caches[scope,row["source_id"]]=row["features_sha256"]
    require(len(outer["primary"])==200 and len(outer["sensitivity"])==125,"Unexpected outer fold grids")
    GLOBAL.update(frozen=frozen,fit=fit,predict=predict,outer=outer,statistics=stats,caches=caches,roster=roster,pins=pins)


def job(item):
    scope,entry=item
    name=entry["source_id"]
    expected=GLOBAL["statistics"][scope].loc[name]
    frozen,fit,predict=(GLOBAL[k] for k in ("frozen","fit","predict"))
    root=RUNTIME/"B"/scope/name
    root.mkdir(parents=True,exist_ok=True)
    hooks=[]
    original=predict.group_ids

    def capture(keys):
        flat=original(keys)
        hooks.append(np.asarray(flat))
        return flat

    predict.group_ids=capture
    try:
        frozen.encode(SimpleNamespace(placement=scope,source_commit=SOURCE,data_dir=TABLES,out=root),
                      {"sources":[entry]})
    finally:
        predict.group_ids=original
    d,du=hooks
    feature="features_"+name+".npz"
    path=check(ARCHIVE/scope/feature,GLOBAL["caches"][scope,name])
    with np.load(path,allow_pickle=False) as old, np.load(root/feature,allow_pickle=False) as fresh:
        require(set(old.files)==set(fresh.files),"Changed feature archive fields")
        for k in old.files:
            np.testing.assert_array_equal(old[k],fresh[k])
        y,groups=old["target"],old["groups"]
    c=entry["task"]=="classification"
    folds=frozen.make_selectors(fit,groups,y,c)
    require(frozen.selector_digest(folds)==entry["selector_sha256"],f"Changed outer/inner selectors for {name}")
    full=statistic(y,d,du,c,predict.within)
    require(full==expected.share,f"Full-source statistic differs for {name}: {full} vs {expected.share}")
    result=[]
    for row in GLOBAL["outer"][scope].loc[lambda x:x.source_id==name].itertuples(index=False):
        train,val,test=folds[row.repeat,row.fold]
        take=np.sort(np.r_[train,val])
        require(len(take)+len(test)==len(y) and not np.intersect1d(take,test).size,"Training-only rows are not disjoint")
        share=statistic(y[take],d[take],du[take],c,predict.within)
        pick=share>=.01
        gain=row.du_score-row.d_score if c else 100*(row.d_score-row.du_score)/row.d_score
        require(abs(gain-row.du_minus_d)<1e-12 and row.share==full,"Released fold score or share differs")
        better="DU" if gain>0 else "D" if gain<0 else "tie"
        result.append(dict(placement=scope,source_id=name,task=row.task,repeat=row.repeat,fold=row.fold,
            n_training=len(take),n_fit=len(train),n_validation=len(val),n_test=len(test),share=share,
            all_rows_share=full,rule_choice="DU" if pick else "D",nested_pick_du=row.nested_pick_du,
            d_score=row.d_score,du_score=row.du_score,du_minus_d=gain,better=better,
            rule_shortfall=row.always_du if pick else row.always_d,nested_shortfall=row.nested,
            always_d_shortfall=row.always_d,always_du_shortfall=row.always_du,
            shortlist_units="MCC" if c else "percent_of_D_RMSE"))
    require(len(result)==25,"Incomplete source fold grid")
    return result,{str(path):sha(path),str(TABLES/f"{name}.parquet"):entry["table_sha256"],
                   key(scope,name):entry["selector_sha256"]}


def key(scope,name):
    return f"{scope}/{name}/selector_digest"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=8)
    opt=parser.parse_args()
    start=time.monotonic()
    initialize()
    roster=GLOBAL["roster"]
    tickets=[(scope,e) for scope in ("primary","sensitivity") for e in roster["sources"]
             if scope=="primary" or "middle_policy_sensitivity" in e]
    tickets.sort(key=lambda cell:-cell[1]["rows"])
    reads=GLOBAL["pins"]
    rows=[]
    with ProcessPoolExecutor(max_workers=opt.jobs) as pool:
        for result,pins in pool.map(job,tickets):
            rows.extend(result)
            reads.update(pins)
    frame=pd.DataFrame(rows).sort_values(["placement","source_id","repeat","fold"])
    require(len(frame)==325 and not frame.duplicated(["placement","source_id","repeat","fold"]).any(),
            "Incomplete training-only outer grid")
    sources=[]
    for (placement,name),f in frame.groupby(["placement","source_id"],sort=True):
        pick=f.rule_choice.eq("DU")
        nested=f.nested_pick_du
        not_tied=f.better.ne("tie")
        good=f.better.eq("DU")
        mean=f.du_minus_d.mean()
        rec=dict(placement=placement,source_id=name,task=f.task.iloc[0],folds=len(f),
            min_train_share=f.share.min(),max_train_share=f.share.max(),all_rows_share=f.all_rows_share.iloc[0],
            rule_du_folds=int(pick.sum()),nested_du_folds=int(nested.sum()),ties=int((~not_tied).sum()),
            rule_agree_better=int(((pick==good)&not_tied).sum()),nested_agree_better=int(((nested==good)&not_tied).sum()),
            rule_agree_better_share=(pick[not_tied]==good[not_tied]).mean(),
            nested_agree_better_share=(nested[not_tied]==good[not_tied]).mean(),
            mean_du_minus_d=mean,rule_majority_agrees=(pick.sum()>len(f)/2)==(mean>0),
            nested_majority_agrees=(nested.sum()>len(f)/2)==(mean>0),
            all_rows_rule_agrees=(f.all_rows_share.iloc[0]>=.01)==(mean>0))
        for m in ("rule","nested","always_d","always_du"):
            rec[f"mean_{m}_shortfall"]=f[f"{m}_shortfall"].mean()
        sources.append(rec)
    summary=pd.DataFrame(sources)
    out=OUTPUT/"B"
    out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/"folds.csv",index=False)
    summary.to_csv(out/"sources.csv",index=False)
    lines=["# Request 108B training-fold rule","",
        "The replay matched the all-row statistic and the released selector digest for every source. "
        "The 1% rule used fit and validation rows together. Holdout scores came from the frozen Request 102 comparison.",
        "",
        "Shortfall uses the release’s signed difference from the better held-out score. Agreement with the better "
        "fingerprint excludes tied folds. The source-level direction check treats zero mean gain as favouring D, "
        "as in Request 102. Sensitivity covers the five sources with a declared both-sides placement.",
        "",
        "| Placement | Folds | Majority training-only rule agrees | Whole-table rule agrees |",
        "|---|---:|---:|---:|"]
    for place,g in summary.groupby("placement"):
        lines.append(f"| {place} | {25*len(g)} | {g.rule_majority_agrees.sum()}/{len(g)} | {g.all_rows_rule_agrees.sum()}/{len(g)} |")
    (out/"note.md").write_text("\n".join(lines)+"\n")
    receipt("B",("folds.csv","sources.csv","note.md"),inputs_sha256=reads,
            runner_sha256=sha(__file__),source_commit=SOURCE,release102=REVISION,folds=len(frame),sources=len(summary),
            models_fit=0,runtime_seconds=time.monotonic()-start)


if __name__=="__main__":
    main()
