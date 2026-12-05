"""Run the matched E1 width control on the five frozen grouped folds."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import shutil
import sys
from time import monotonic

import numpy as np
import pandas as pd

from common108 import HERE, OUTPUT, RUNTIME, WORKSPACE, check, git_file, read, receipt, require, sha

E1=WORKSPACE/"SynRFP-context-e1"
E1_RUN=E1/"Experiments/work/context_attribution"
E1_CODE=Path("Experiments/73_context_attribution")
E1_REV="e2712ad3d3c63b6df29831d516e68bfc5fd09db4"
E1_PUBLISHED="654968ec04990a238c115095641ddefbf9f7957a"
PUBLIC=E1_CODE/"publication_metadata/e1-e2712ad3"
ARCHIVE=E1_RUN/"E1-20261123T221902Z-24cpu/results"
CACHED=E1_RUN/"E1-20261123T221613Z/features"
LOCAL=RUNTIME/"A"
NEW=("d2048","d4096","d2048_u2048")
ARCHIVED=("d1024","d_pooled","d_rehash","d2048_released")
PRIMARY=("d2048_u2048","d2048")
CONTRASTS=(PRIMARY,("d2048_u2048","d4096"),("d4096","d2048"),
           ("d2048_u2048","d_pooled"),("d4096","d_pooled"),("d2048","d_pooled"))
EXTRA=(("d2048_u2048","d2048_released"),("d4096","d2048_released"),
       ("d_pooled","d2048_released"),("d_pooled","d2048"))
STATE={}


def initialization():
    seal=git_file(E1,E1_PUBLISHED,PUBLIC/"COMPLETE.json")
    frozen=read(seal)
    require(frozen["phase"]=="complete" and frozen["cells"]==720 and frozen["source_revision"]==E1_REV,
            "Unexpected E1 scientific release")
    files={p.name:p for p in [seal]}
    for name,digest in frozen["outputs_sha256"].items():
        files[name]=check(git_file(E1,E1_PUBLISHED,PUBLIC/name),digest)
    for name,digest in frozen["local_artifact_sha256"].items():
        files[name]=check(ARCHIVE/name,digest)
    manifest=read(files["manifest.json"])
    for script in ("features.py","run_ablation.py"):
        files[script]=git_file(E1,E1_REV,E1_CODE/script)
    check(files["run_ablation.py"],manifest["runner_sha256"])
    check(files["features.py"],manifest["feature_receipt"]["feature_code_sha256"])
    sys.path.insert(0,str(E1/E1_CODE))
    import features as F
    import run_ablation as E
    require(F.environment()==manifest["environment"],"E1 environment differs from the published run")
    require(Path(F.synrfp.__file__).resolve().parent==E1/"synrfp","Incorrect encoder checkout")
    files["metadata.json"]=check(CACHED/"metadata.json",manifest["feature_receipt_sha256"])
    datasets,feature_receipt=E.load_features(CACHED)
    require(feature_receipt==manifest["feature_receipt"],"Changed feature receipt")
    split=pd.read_csv(files["splits.csv.gz"],dtype={"sample_id":str},keep_default_na=False)
    scores=pd.read_csv(files["results.csv"],float_precision="round_trip").query("split_type=='grouped'").copy()
    old_preds=pd.read_csv(files["predictions.csv.gz"],dtype={"sample_id":str},float_precision="round_trip")
    old_preds=old_preds.query("split_type=='grouped'").copy()
    require(len(scores)==240 and len(old_preds)==233160,"Incomplete released grouped predictions")
    plan={}
    new_hashes={}
    for name,data in datasets.items():
        input_name=F.DATASETS[name][0]
        source=check(E1_RUN/"e1-inputs"/input_name,feature_receipt["input_sha256"][input_name])
        file_name=f"{name}.npz"
        files[input_name]=source
        files[file_name]=check(CACHED/file_name,feature_receipt["feature_sha256"][file_name])
        parts=tuple(p for p in E.partitions(data["group"]) if p.kind=="grouped")
        for p in parts:
            orig=split.loc[split.dataset.eq(name)&split.split.eq(p.name)&split.split_type.eq("grouped")]
            for label,ix in (("fit",p.fit),("validation",p.validation),("test",p.test)):
                matched=orig.loc[orig.partition.eq(label)]
                np.testing.assert_array_equal(matched.sample_id,data["sample_id"][ix])
                np.testing.assert_array_equal(matched.group,data["group"][ix])
        plan[name]=parts
        generated=build_features(F,name,source,data)
        for col,array in generated.items():
            new_hashes[f"{name}/{col}"]=array_digest(array)
        data.update(generated)
    for name,data in datasets.items():
        p=old_preds.loc[old_preds.dataset.eq(name)]
        ix=pd.Index(data["sample_id"]).get_indexer(p.sample_id)
        require((ix>=0).all(),"Released prediction sample outside cohort")
        np.testing.assert_array_equal(data["group"][ix],p.group)
        np.testing.assert_allclose(data["y"][ix],p.observed_yield,rtol=0,atol=1e-12)
    STATE.update(fit=E,datasets=datasets,plan=plan,scores=scores,old_preds=old_preds)
    return manifest,files,new_hashes


def array_digest(array):
    from hashlib import sha256

    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def build_features(F,name,source,data):
    records=F.read_records(name,source)
    np.testing.assert_array_equal([r.sample_id for r in records],data["sample_id"])
    np.testing.assert_array_equal([r.group for r in records],data["group"])
    np.testing.assert_array_equal([r.target for r in records],data["y"])
    from collections import Counter

    @lru_cache(maxsize=2048)
    def fingerprints(left,right):
        x,y=Counter(dict(left)),Counter(dict(right))
        delta=F.fingerprint_from_tokens(x,y,mode="delta",sketch="parity",bits=4096,seed=1)
        union=F.fingerprint_from_tokens(x,y,mode="union",sketch="parity",bits=2048,seed=1)
        return delta,union

    n=len(records)
    out={}
    for place in F.PLACES:
        out[f"{place}_d4096"]=np.empty((n,4096),dtype=np.uint8)
        out[f"{place}_d2048_u2048"]=np.empty((n,4096),dtype=np.uint8)
    condition_index={name:i for i,name in enumerate(data["condition_names"])}
    for i,r in enumerate(records):
        expected=np.flatnonzero(data["H"][i])
        np.testing.assert_array_equal(expected,sorted({condition_index[x] for x in r.conditions}))
        l,p,c=map(F.side_counts,(r.substrates,r.products,r.conditions))
        for place,left,right in (("R",l+c,p),("A",l+c,p+c),("S",l,p)):
            d,u=fingerprints(tuple(sorted(left.items())),tuple(sorted(right.items())))
            out[f"{place}_d4096"][i]=d
            out[f"{place}_d2048_u2048"][i]=np.concatenate((data[f"{place}_d2048"][i],u))
    for place in F.PLACES:
        d=out[f"{place}_d4096"]
        duo=out[f"{place}_d2048_u2048"]
        u=duo[:,2048:]
        np.testing.assert_array_equal(d[:,:2048]^d[:,2048:],data[f"{place}_d2048"])
        np.testing.assert_array_equal(duo[:,:2048],data[f"{place}_d2048"])
        np.testing.assert_array_equal(u[:,:1024]^u[:,1024:],data[f"{place}_d_pooled"][:,1024:])
    print(f"{name}: verified both fold-down identities for all {n} rows and three placements",flush=True)
    return out


def fit_one(ticket):
    name,index,place,conditions,arm=ticket
    E=STATE["fit"]
    part=STATE["plan"][name][index]
    base=LOCAL/"fits"/f"{name}_{part.name}_{place}_{int(conditions)}_{arm}"
    saved=base.with_suffix(".npz")
    marker=base.with_suffix(".json")
    if marker.is_file():
        r=read(marker)
        require(r["ticket"]==list(ticket) and r["plan_sha256"]==STATE["binding"],"Unmatched fit receipt")
        with np.load(check(saved,r["artifact_sha256"]),allow_pickle=False) as z:
            ix,pred=z["test"],z["prediction"]
        np.testing.assert_array_equal(ix,part.test)
        return ticket,r["metrics"],ix,pred
    data=STATE["datasets"][name]
    metric,ix,pred=E.fit_cell(name,data,part,place,conditions,arm)
    temp=saved.with_suffix(".tmp.npz")
    np.savez_compressed(temp,test=ix,prediction=pred)
    temp.replace(saved)
    E.dump_json(marker,dict(ticket=ticket,plan_sha256=STATE["binding"],artifact_sha256=sha(saved),metrics=metric))
    return ticket,metric,ix,pred


def new_scores(output):
    E=STATE["fit"]
    data=STATE["datasets"]
    keys=E.CELL_KEYS
    olds=STATE["scores"].copy()
    olds.loc[olds.arm.eq("d2048"),"arm"]="d2048_released"
    olds["result_origin"]="released_E1"
    ref=olds.set_index([*keys,"arm"])
    rows=[]
    predictions={}
    replay=[]
    for ticket,score,ix,pred in output:
        name,_,place,conditions,arm=ticket
        rows.append(score|dict(result_origin="request108"))
        p=predictions.setdefault((name,place,conditions,arm),np.full(len(data[name]["y"]),np.nan))
        require(np.isnan(p[ix]).all(),"Duplicate held-out forecast")
        p[ix]=pred
        if arm=="d2048":
            old=ref.loc[(*[score[key] for key in keys],"d2048_released")]
            for field in ("n_fit","n_validation","n_test","condition_columns","train_y_mean","train_y_sd"):
                require(score[field]==old[field],f"Changed frozen fit field {field}")
            replay.append({key:score[key] for key in keys}|{m:score[m] for m in ("r2","rmse")}|
                {f"released_{m}":old[m] for m in ("r2","rmse")}|
                {f"delta_{m}":score[m]-old[m] for m in ("r2","rmse")})
    metrics=pd.concat((pd.DataFrame(rows),olds),ignore_index=True)
    replay=pd.DataFrame(replay)
    require(len(metrics)==420 and len(replay)==60 and not metrics.duplicated([*keys,"arm"]).any(),"Incorrect fit roster")
    for (name,place,conditions,arm),group in STATE["old_preds"].groupby(["dataset","placement","conditions","arm"]):
        values=data[name]
        idx=pd.Index(values["sample_id"]).get_indexer(group.sample_id)
        require(len(group)==len(values["y"]) and np.unique(idx).size==len(idx),"Invalid archived OOF roster")
        p=np.empty(len(idx))
        p[idx]=group.predicted_yield
        label="d2048_released" if arm=="d2048" else arm
        predictions[name,place,bool(conditions),label]=p
        for split,fold in group.groupby("split"):
            old=ref.loc[(name,split,"grouped",place,conditions,label)]
            y=fold.observed_yield.to_numpy()
            sse=np.square(y-fold.predicted_yield.to_numpy()).sum()
            require(abs(sse/len(y)-old.rmse**2)<1e-9,"Archived RMSE prediction replay differs")
            require(abs(1-sse/np.square(y-y.mean()).sum()-old.r2)<1e-12,"Archived R2 prediction replay differs")
    return metrics,replay,predictions


def summaries(metrics,predictions,contrasts):
    E=STATE["fit"]
    orig_arms,orig_contrasts=E.ARMS,E.CONTRASTS
    try:
        E.ARMS=NEW+ARCHIVED
        E.CONTRASTS=contrasts
        paired=E.summarize_cells(metrics)
        grouped=E.summarize_grouped(STATE["datasets"],predictions)
    finally:
        E.ARMS,E.CONTRASTS=orig_arms,orig_contrasts
    for table in (paired,grouped):
        table["primary"]=table.dataset.eq("bh")&table.placement.eq("S")&table.conditions&table.left.eq(PRIMARY[0])&table.right.eq(PRIMARY[1])
    rmse=[]
    for name,data in STATE["datasets"].items():
        y=data["y"]
        groups,bins=np.unique(data["group"],return_inverse=True)
        rng=np.random.default_rng(E.BOOTSTRAP_SEED)
        sample=rng.integers(len(groups),size=(E.BOOTSTRAP_DRAWS,len(groups)))
        n=np.bincount(bins)[sample].sum(axis=1)
        for place,h,(a,b) in product(E.PLACES,(False,True),contrasts):
            err=[np.bincount(bins,weights=np.square(predictions[name,place,h,arm]-y)) for arm in (a,b)]
            reps=[np.sqrt(x[sample].sum(axis=1)/n) for x in err]
            score=[np.sqrt(x.sum()/len(y)) for x in err]
            lo,hi=np.quantile(reps[1]-reps[0],[.025,.975])
            rmse.append(dict(dataset=name,placement=place,conditions=h,left=a,right=b,left_rmse=score[0],right_rmse=score[1],
                  rmse_reduction=score[1]-score[0],rmse_reduction_ci95_low=lo,rmse_reduction_ci95_high=hi))
    grouped=grouped.merge(pd.DataFrame(rmse),on=["dataset","placement","conditions","left","right"],validate="one_to_one")
    return paired,grouped


def emit(outputs,manifest,pins,jobs,start):
    scores,replay,predictions=new_scores(outputs)
    worst=float(replay.delta_r2.abs().max())
    trigger=worst>.01
    contrasts=CONTRASTS+EXTRA
    paired,grouped=summaries(scores,predictions,contrasts)
    out=OUTPUT/"A"
    out.mkdir(parents=True,exist_ok=True)
    for name,frame in (("results",scores),("paired",paired),("grouped_oof",grouped),("replay",replay)):
        frame=frame.sort_values([c for c in ("dataset","split","placement","conditions","arm","left","right") if c in frame])
        frame.to_csv(out/f"{name}.csv",index=False)
    rows=[]
    for _,metric,ix,yhat in outputs:
        name=metric["dataset"]
        data=STATE["datasets"][name]
        rows.append(pd.DataFrame({k:metric[k] for k in (*STATE["fit"].CELL_KEYS,"arm")}|
                      dict(sample_id=data["sample_id"][ix],group=data["group"][ix],
                           observed_yield=data["y"][ix],predicted_yield=yhat)))
    table=pd.concat(rows,ignore_index=True)
    require(len(table)==174870 and not table.duplicated([*STATE["fit"].CELL_KEYS,"arm","sample_id"]).any(),"Incomplete width predictions")
    # Scalar, compressed prediction export for the 180 requested cells.
    table.to_csv(out/"predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    q=grouped.loc[grouped.primary].iloc[0]
    note=["# Request 108A paired width controls","",
          "Both parity fold-down checks matched every E1 row. The original environment, held-out groups, "
          "fit and validation rows, learner, target scaling and train-only condition columns were reused.",
          "",
          f"The 60 D replays had maximum absolute differences of {worst:.8g} in R² and "
          f"{replay.delta_rmse.abs().max():.8g} in RMSE. "
          f"The R² replay threshold was {'exceeded' if trigger else 'met'}. "
          "The paired tables include comparisons against both the replayed and released D scores.",
          "",
          f"The primary Buchwald–Hartwig contrast with substrate-only fingerprints and condition indicators gave "
          f"ΔR² {q.delta_r2:+.4f} (95% group-bootstrap interval {q.delta_r2_ci95_low:+.4f} to {q.delta_r2_ci95_high:+.4f}) "
          f"and RMSE reduction {q.rmse_reduction:+.4f} (95% interval {q.rmse_reduction_ci95_low:+.4f} to {q.rmse_reduction_ci95_high:+.4f}).",
          "",
          "Positive differences favour the left arm. The grouped intervals use 10,000 paired precursor-group resamples. "
          f"The {jobs} single-thread workers completed 120 new fits and 60 replays in {(monotonic()-start)/60:.1f} elapsed minutes."]
    (out/"note.md").write_text("\n".join(note)+"\n")
    receipt("A",("results.csv","paired.csv","grouped_oof.csv","predictions.csv.gz","manifest.json","replay.csv","note.md"),
            inputs_sha256={str(p):sha(p) for p in pins.values()},runner_sha256=sha(__file__),
            new_fits=120,replay_fits=60,associated_released_scores=240,replay_r2_threshold_exceeded=trigger,
            max_abs_r2_difference=worst,max_abs_rmse_difference=float(replay.delta_rmse.abs().max()),
            runtime_seconds=monotonic()-start)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=24)
    parser.add_argument("--preflight",action="store_true")
    args=parser.parse_args()
    start=monotonic()
    manifest,pins,feature_hashes=initialization()
    if args.preflight:
        return
    for part in ("B","C"):
        require(read(OUTPUT/part/"COMPLETE.json")["status"]=="complete",f"Part {part} must finish before fitting")
    (LOCAL/"fits").mkdir(parents=True,exist_ok=True)
    require(shutil.disk_usage(LOCAL).free>40*1024**3,"Local storage reserve")
    manifest=dict(e1=manifest,request="108A",new_feature_array_sha256=feature_hashes,
                  original_features_verified=True,fold_down_checks="both all rows/all placements",
                  runner_sha256=sha(__file__),workers=args.jobs)
    E=STATE["fit"]
    plan_file=LOCAL/"manifest.json"
    if plan_file.exists():
        require(read(plan_file)==manifest,"Changed fit plan outside a fresh runtime")
    else:
        E.dump_json(plan_file,manifest)
    STATE["binding"]=sha(plan_file)
    tickets=list(product(STATE["datasets"],range(5),E.PLACES,(False,True),NEW))
    require(len(tickets)==180,"Wrong width fit grid")
    completed=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for future in as_completed(pool.submit(fit_one,t) for t in tickets):
            completed.append(future.result())
            if len(completed)%10==0:
                print(f"Completed {len(completed)}/180 fits",flush=True)
    emit(sorted(completed,key=lambda r:r[0]),manifest,pins,args.jobs,start)


if __name__=="__main__":
    main()
