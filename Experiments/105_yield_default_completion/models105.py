"""Fit the frozen Request 105 models and retain private per-split receipts."""

from argparse import ArgumentParser
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

from inputs105 import METRICS, PANELS, PARTS, RESERVE, ROOT93, RUNS, check, pinned, read, require, sha, write


STATE = {}
RF = dict(n_estimators=500, max_features="sqrt", min_samples_leaf=1, random_state=42, n_jobs=1)
RF_TOLERANCE = .003
VERSIONS = ("torch", "scikit-learn", "pandas", "numpy")


def boot(root, lane):
    start = monotonic()
    p98, p93, groups, matrices, frames, rows, receipt, rf, ref98 = pinned()
    from fit93 import archive_forest, load_archive, released_labels, sigmoid_mlp
    from fit98 import initialize, metric, regression

    features = {p["panel"]:p["dataset"] for p in p98["splits"]}
    receipt.update(worker_sha256=sha(Path(__file__)),versions={name:version(name) for name in VERSIONS},
                   rf=RF, rf_tolerance=RF_TOLERANCE, classifier_parameters=p93["mlp"], backend="torch_cpu")
    frozen = root / "INPUTS.json"
    if frozen.is_file():
        require(read(frozen)==receipt, f"Fit prerequisites changed in {root}")
    else:
        write(frozen, receipt)
    STATE.update(root=root, groups=groups, matrices=matrices, frames=frames, rows=rows, feature_groups=features,
                 plan={ (p["panel"],p["split"]):p for p in p98["splits"]}, binding=sha(frozen),
                 frozen=receipt, archive_forest=archive_forest, load_archive=load_archive, sigmoid_mlp=sigmoid_mlp,
                 regression=regression, initialize=initialize, metric=metric,
                 labels=released_labels() if lane=="models" else None, start=start)
    return p98,p93,rf,ref98


def dense(matrix, indexes):
    return np.unpackbits(matrix[indexes],axis=1).astype(np.float32)


def bit_inputs(matrix, selected, y, need_val):
    tr = selected["train"]
    xt, xe = (dense(matrix,selected[key]) for key in ("train","test"))
    xv = dense(matrix,selected["validation"]) if need_val else None
    train = y[tr]
    mean,scale = float(train.mean()),float(train.std())
    if scale < 1e-12:
        scale = 1.
    return xt,xv,xe,((train-mean)/scale).astype(np.float32),mean,scale


def load_rf_comparator(group, features, y, selected, representation):
    bound = group["inputs"][representation]
    refs = bound["fit"]
    path = Path(refs["test.npy"]["path"])
    if path.is_file():
        return STATE["load_archive"](bound,y,selected,False)
    require(representation=="synrfp_default", f"Archived dense test input needs restoration: {path}")
    # The 98 D bytes are pinned against the original dense arrays. Recreate
    # only missing D test input in memory and check its original .npy hash.
    xe = dense(features["D"], selected["test"])
    binary = BytesIO()
    np.save(binary,xe,allow_pickle=False)
    require(sha256(binary.getbuffer()).hexdigest()==refs["test.npy"]["sha256"],
            f"Restored D array differs from its original checksum: {path}")
    with np.load(check(refs["fit.npz"]["path"],refs["fit.npz"]["sha256"]),allow_pickle=False) as fit:
        xt,yt=fit["X_train"],fit["y_train"]
    with np.load(check(refs["preprocessing.npz"]["path"],refs["preprocessing.npz"]["sha256"]),allow_pickle=False) as info:
        mean,scale = float(info["target_mean"]),float(info["target_scale"])
    np.testing.assert_array_equal(yt,((y[selected["train"]]-mean)/scale).astype(np.float32))
    return xt,None,xe,yt,mean,scale


def location(ticket):
    panel,split,representation,learner = ticket
    return STATE["root"] / "fits" / panel / split / representation / learner


def fit(ticket):
    panel,split,representation,learner=ticket
    out=location(ticket)
    marker=out/"result.json"
    identity=dict(key=list(ticket), plan_sha256=STATE["binding"])
    if marker.is_file():
        row=read(marker)
        require(all(row[k]==v for k,v in identity.items()), f"Changed fit receipt {out}")
        for name,h in row["artifacts_sha256"].items():
            check(out/name,h)
        return row
    require(shutil.disk_usage(STATE["root"]).free >= RESERVE+3*1024**3, "Local model disk reserve reached")
    started=monotonic()
    out.mkdir(parents=True,exist_ok=True)
    part=STATE["plan"][panel,split]
    features=STATE["matrices"][part["dataset"]]
    y=features["y"]
    chosen=STATE["rows"][panel,split]
    tr,va,te=(chosen[k] for k in PARTS)
    if learner=="mlp":
        prediction,model=STATE["regression"](features["DU"],tr,va,te,y[tr],y[va],part["params"])
        import torch

        checkpoint=out/"best.pt"
        temp=checkpoint.with_suffix(".tmp")
        torch.save(model,temp)
        temp.replace(checkpoint)
        scores=STATE["metric"](y[te],prediction)
    else:
        data=bit_inputs(features["DU"],chosen,y,learner=="mlp_classifier") if representation=="DU" else (
            load_rf_comparator(STATE["groups"][panel,split],features,y,chosen,representation))
        xt,xv,xe,yt,mean,scale=data
        with threadpool_limits(limits=1):
            if learner=="mlp_classifier":
                labels=STATE["labels"]
                checkpoint=out/"best.pt"
                prediction,_=STATE["sigmoid_mlp"](xt,xv,xe,labels[tr],labels[va],checkpoint)
            else:
                classifier=learner=="rf_classifier"
                label=STATE["labels"][tr] if classifier else yt
                model=RandomForestClassifier(class_weight="balanced",**RF) if classifier else RandomForestRegressor(**RF)
                model.fit(xt,label)
                if classifier:
                    require(model.classes_.tolist()==[0,1], "Missing original binary label")
                    prediction=model.predict_proba(xe)[:,1]
                else:
                    prediction=model.predict(xe)*scale+mean
                checkpoint=out/"forest.pkl.zst"
                STATE["archive_forest"](model,checkpoint)
        if learner.endswith("_classifier"):
            truth=STATE["labels"][te]
            scores=dict(roc_auc=float(roc_auc_score(truth,prediction)),
                        balanced_accuracy=float(balanced_accuracy_score(truth,prediction>=.5)))
        else:
            scores=STATE["metric"](y[te],prediction)
    require(len(prediction)==len(te) and np.isfinite(prediction).all(), "Invalid test scores")
    pred=out/"predictions.npy"
    temp=pred.with_suffix(".tmp.npy")
    np.save(temp,prediction,allow_pickle=False)
    temp.replace(pred)
    record=dict(identity,panel=panel,dataset=part["dataset"],split=split,representation=representation,learner=learner,
                n_train=len(tr),n_validation=len(va),n_test=len(te),runtime_seconds=monotonic()-started,
                selector_sha256=part["selector_sha256"],
                artifacts_sha256={p.name:sha(p) for p in (pred,checkpoint)},**scores)
    write(marker,record)
    print(panel,split,representation,learner,f"{record['runtime_seconds']:.1f}s",flush=True)
    return record


def initializer():
    STATE["initialize"]()


def dispatch(jobs, requested, label):
    queue=sorted(requested,key=lambda a: -STATE["plan"][a[:2]]["n_train"])
    results={}
    with ProcessPoolExecutor(max_workers=jobs,initializer=initializer) as pool:
        active={}
        while queue or active:
            while queue and len(active)<jobs:
                heavy=sum(ticket[0]=="uspto_grouped" for ticket in active.values())
                which=next((i for i,t in enumerate(queue) if heavy<4 or t[0]!="uspto_grouped"),None)
                if which is None:
                    break
                ticket=queue.pop(which)
                active[pool.submit(fit,ticket)]=ticket
            closed,_=wait(active,return_when=FIRST_COMPLETED)
            for f in closed:
                key=active.pop(f)
                results[key]=f.result()
                if len(results)%10==0 or len(results)==len(requested):
                    print(f"{label}: {len(results)}/{len(requested)} verified fits",flush=True)
    return results


def write_cells(path, results, fields):
    df=pd.DataFrame(results)
    df.loc[:,fields].to_csv(path,index=False)


def forest(root, p98, archive, jobs):
    from plan93 import BENCHMARK

    keys=[(p["panel"],p["split"]) for p in p98["splits"]]
    first={panel:next(split for name,split in keys if name==panel) for panel in PANELS}
    released=pd.read_csv(archive,float_precision="round_trip")
    released=released.loc[released.representation.isin(BENCHMARK) & released.learner.eq("rf_regressor")]
    require(len(released)==483 and not released.duplicated(["panel","split","representation"]).any(), "Invalid RF reference")
    index=released.set_index(["panel","split","representation"])
    replay_jobs=[(p,s,"synrfp_default","rf_regressor") for p,s in first.items()]
    jobs_du=[(p,s,"DU","rf_regressor") for p,s in keys]
    computed=dispatch(jobs,replay_jobs+jobs_du,"RF replay and DU")
    audits=[]
    for p,s,rep,model in replay_jobs:
        row=computed[p,s,rep,model]
        expected=index.loc[(p,s,rep)]
        diff=row["r2"]-float(expected.r2)
        audits.append(row|dict(released_r2=float(expected.r2),replayed_r2=row["r2"],
                              delta_r2=diff,tolerance=RF_TOLERANCE,trigger_refit=abs(diff)>RF_TOLERANCE))
    extra=any(r["trigger_refit"] for r in audits)
    write_cells(root/"rf_replay.csv",audits,("panel","split","representation","learner","n_train","n_test","runtime_seconds",
                  "released_r2","replayed_r2","delta_r2","tolerance","trigger_refit"))
    cells=[computed[j]|{"result_origin":"request105"} for j in jobs_du]
    if extra:
        # Reopen only missing verified legacy dense test arrays. The archive
        # tool checks the producer hash and the filesystem reserve.
        missing=[]
        for group in STATE["groups"].values():
            for rep in BENCHMARK:
                loc=Path(group["inputs"][rep]["fit"]["test.npy"]["path"])
                if not loc.is_file() and rep!="synrfp_default":
                    missing.append(loc)
        if missing:
            restore=RUNS/"operations/cleanup_20261204/cold_archive.py"
            require(all("continuous_allfps_v1/models" in str(x) for x in missing),
                    "Unexpected missing RF inputs outside the verified legacy archive")
            subprocess.run([str(Path(os.sys.executable)),str(restore),"restore","legacy-yield-test-inputs",
                            "--match","continuous_allfps_v1/models/*/test.npy"],check=True)
        others=[(p,s,rep,"rf_regressor") for p,s in keys for rep in BENCHMARK]
        rerun=dispatch(jobs,[job for job in others if job not in computed],"Seven-representation RF replay")
        computed.update(rerun)
        cells.extend(computed[j]|{"result_origin":"request105"} for j in others)
        for row in released.to_dict("records"):
            row["n_train"]=STATE["plan"][row["panel"],row["split"]]["n_train"]
            cells.append(row|{"result_origin":"request93_release"})
    require(len(cells)==(1035 if extra else 69), "Incomplete RF release grid")
    fields=("panel","split","dataset","representation","learner","r2","mae","rmse",
            "n_train","n_test","runtime_seconds","result_origin")
    write_cells(root/"rf_cells.csv",cells,fields)
    write(root/"COMPLETE.json",dict(part="A",status="complete",cells=len(cells),full_replay_triggered=extra,
         input_sha256=STATE["binding"],runtime_seconds=monotonic()-STATE["start"],
         files={name:sha(root/name) for name in ("rf_cells.csv","rf_replay.csv")}))


def heldout(root,p98,ref98,jobs):
    splits=[p for p in p98["splits"] if p["dataset"] in {"ncs_bh","uspto_yield"}]
    tickets=[(p["panel"],p["split"],"DU","mlp") for p in splits]
    tickets.extend((p["panel"],p["split"],"DU",learner) for p in splits if p["dataset"]=="ncs_bh"
                   for learner in ("rf_classifier","mlp_classifier"))
    require(len(tickets)==125, "Incorrect B/C fit scope")
    result=dispatch(jobs,tickets,"Yield MLP and success classifiers")
    archive=pd.read_csv(ref98,float_precision="round_trip")
    archive=archive.loc[archive.arm.eq("DU")].set_index(["panel","split"])
    output=[]
    for k,row in result.items():
        if row["learner"]!="mlp":
            continue
        ref=archive.loc[k[:2]]
        require(all(ref[v]==row[v] for v in ("n_train","n_validation","n_test")), "MLP archive row counts changed")
        output.append(row|dict(released_r2=float(ref.r2),replayed_r2=row["r2"],delta_r2=row["r2"]-float(ref.r2),
                              released_backend=ref.backend,replayed_backend="torch_cpu"))
    write_cells(root/"mlp_replay.csv",output,("panel","dataset","split","representation","learner",
         "n_train","n_validation","n_test","runtime_seconds","r2","mae","rmse","released_r2","replayed_r2","delta_r2",
         "released_backend","replayed_backend","selector_sha256"))
    write(root/"COMPLETE.json",dict(part="B/C-models",status="complete",fits=len(result),input_sha256=STATE["binding"],
         runtime_seconds=monotonic()-STATE["start"],files={"mlp_replay.csv":sha(root/"mlp_replay.csv")}))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("lane",choices=("rf","models"))
    parser.add_argument("--runtime",type=Path,required=True)
    parser.add_argument("--jobs",type=int,required=True)
    args=parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU lane requires CUDA hidden")
    root=args.runtime/args.lane
    root.mkdir(parents=True,exist_ok=True)
    p98,_,rf,ref98=boot(root,args.lane)
    if args.lane=="rf":
        forest(root,p98,rf,args.jobs)
    else:
        heldout(root,p98,ref98,args.jobs)


if __name__=="__main__":
    main()
