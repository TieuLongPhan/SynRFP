"""Score coherence, class recovery, and the fixed permutation null."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import math
import os
from time import monotonic

import numpy as np
import pandas as pd
from numba import njit
from scipy.special import gammaln
from sklearn.metrics import mutual_info_score
from sklearn.metrics.cluster import contingency_matrix

from fit106 import (BASE, FINGERPRINTS, HERE, PLAN, RELEASE, SEEDS, SELECTED, STANDARD,
                    THRESHOLDS, WORK, check, read, require, setup, sha, write)
from metrics91 import entropy, expected_info

LEVELS = [(m,t) for m in (5,10,50) for t in (8,9,10)]
MS = np.asarray([m for m,_ in LEVELS],np.int64)
TS = np.asarray([t for _,t in LEVELS],np.int64)
NULL_SEED = 20261204
SHUFFLES = 20
KM_ROOT = BASE / "fullrow_blind_clustering_v1"
ORIGINAL = HERE.parents[2] / "SynRFP"
KM_RELEASE = ORIGINAL / "Experiments/65_default_optimal/publication_metadata/default_optimal_v1"
KMAP = {
    STANDARD: ("synrfp_selected","synrfp_default"),
    SELECTED: ("synrfp_path","synrfp_optimal"),
}
STATE = {}


@njit(cache=True)
def coherence(offsets, ordered_rows, encoded_ok, label_draws, n_classes, ms, ts):
    # Row zero is the original labels. Each subsequent row holds one fixed shuffle.
    scratch=np.zeros(n_classes,np.int64)
    touched=np.empty(n_classes,np.int64)
    count=label_draws.shape[0]
    hits=np.zeros((count,len(ms),n_classes),np.bool_)
    cluster_count=np.zeros((count,len(ms)),np.int64)
    covered=np.zeros((count,len(ms)),np.int64)
    for cid in range(len(offsets)-1):
        start,end=offsets[cid],offsets[cid+1]
        total=end-start
        if total<5:
            continue
        rows=ordered_rows[start:end]
        valid=0
        for row in rows:
            valid+=encoded_ok[row]
        if valid<5:
            continue
        for p in range(count):
            labels=label_draws[p]
            ntouched=0
            best=0
            majority=-1
            for row in rows:
                if encoded_ok[row]:
                    label=labels[row]
                    if scratch[label]==0:
                        touched[ntouched]=label
                        ntouched+=1
                    scratch[label]+=1
                    if scratch[label]>best:
                        best=scratch[label]
                        majority=label
            for j in range(len(ms)):
                if valid>=ms[j] and 10*best>=ts[j]*total:
                    hits[p,j,majority]=True
                    cluster_count[p,j]+=1
                    covered[p,j]+=valid
            for j in range(ntouched):
                scratch[touched[j]]=0
    return covered, cluster_count, hits


def scores(assignment, ok, label_draws, n_classes):
    require(len(assignment)==len(ok)==label_draws.shape[1] and assignment.min()>=0,
            "Invalid scored partition")
    size=np.bincount(assignment)
    offsets=np.concatenate(([0],size.cumsum()))
    order=assignment.argsort(kind="stable")
    sizes=np.bincount(label_draws[0],minlength=n_classes)
    median=float(np.median(sizes))
    coverage, counts, hits=coherence(offsets,order,ok,label_draws,n_classes,MS,TS)
    eligible=sizes[None,:]>=MS[:,None]
    blocks=(eligible,eligible&(sizes<median),eligible&(sizes>=median))
    recovered=[]
    for sel in blocks:
        denom=sel.sum(axis=1)
        recovered.append(np.divide((hits&sel).sum(axis=2),denom,
                               where=denom>0,out=np.full(counts.shape,np.nan)))
    return coverage/len(ok),counts,recovered,size,median,[mask.sum(axis=1) for mask in blocks]


def information(y, assignment):
    table=contingency_matrix(y,assignment,sparse=True)
    a=np.asarray(table.sum(axis=1)).ravel()
    b=np.asarray(table.sum(axis=0)).ravel()
    mi=mutual_info_score(None,None,contingency=table)
    h,c=entropy(a),entropy(b)
    homogeneity=float(mi/h) if h else 1.
    completeness=float(mi/c) if c else 1.
    v=2*homogeneity*completeness/(homogeneity+completeness) if homogeneity+completeness else 0.
    if len(a)==len(b) and len(a) in (1,len(y)):
        ami=1.
    elif len(a)==1 or len(b)==1:
        ami=0.
    else:
        a_sizes,a_counts=np.unique(a,return_counts=True)
        b_sizes,b_counts=np.unique(b,return_counts=True)
        n=len(y)
        expected=expected_info(n,a_sizes,a_counts,b_sizes,b_counts,gammaln(np.arange(n+1)+1.))
        eps=np.finfo(np.float64).eps
        floor=lambda x: math.copysign(max(abs(x),eps),x)
        ami=floor(mi-expected)/floor((h+c)/2-expected)
    return dict(homogeneity=homogeneity,completeness=completeness,v_measure=v,ami=ami)


def draws(labels):
    gen=np.random.default_rng(NULL_SEED)
    return np.stack([labels,*(gen.permutation(labels) for _ in range(SHUFFLES))]).astype(np.int32)


def initialize():
    receipt=setup()
    native_path=KM_ROOT/"plan.json"
    native_hash=read(KM_ROOT/"COMPLETE.json")["plan_sha256"]
    native=read(check(native_path,native_hash))
    require(native["seeds"]==list(range(10)) and not native["labels_used_for_fit"],
            "Unexpected row-count reference recipe")
    km_source=KM_RELEASE/"clustering_blind/cells.csv"
    audit=read(KM_RELEASE/"COMPLETE.json")
    check(km_source,audit["exported_outputs_sha256"]["clustering_blind/cells.csv"])
    km_release=pd.read_csv(km_source,float_precision="round_trip")
    require(len(km_release)==840 and not km_release.duplicated(["dataset","method","seed"]).any(),
            "Unexpected released k-means roster")
    release=check(RELEASE/"cells.csv",receipt["outputs_sha256"]["cells.csv"])
    bb=pd.read_csv(release,float_precision="round_trip")
    bb=bb.loc[bb.representation.isin(FINGERPRINTS)]
    bb=bb.set_index(["endpoint","representation","threshold","order_seed"],verify_integrity=True)
    require(len(bb)==4680,"Unexpected BitBIRCH replay roster")
    s22=BASE/"all_endpoint_factorial_full_v1"
    source_plan_path=check(s22/"plan.json",read(s22/"plan_seal.json")["sha256"])
    source_plan=read(source_plan_path)
    source_hashes={}
    endpoints={}
    class_sizes=[]
    sources={}
    for name,source in PLAN["sources"].items():
        for group_name,group in source["groups"].items():
            rows=np.load(group["rows"],allow_pickle=False)
            endpoint_names=list(group["endpoints"])
            if group_name=="syntemp_r0":
                endpoint_names.extend(("syntemp_r1","syntemp_r2"))
            for endpoint in endpoint_names:
                info=source_plan["panels"][endpoint]
                require(info["source"]==name,"Changed endpoint source")
                table=check(info["table"],source_plan["pinned_files"][info["table"]])
                source_hashes[str(table)]=source_plan["pinned_files"][str(table)]
                frame=pd.read_csv(table,dtype={"row_id":str})
                np.testing.assert_array_equal(frame.source_position,rows)
                original_ids=np.load(source["row_ids"],allow_pickle=False)
                np.testing.assert_array_equal(frame.row_id,original_ids[rows])
                require(frame.y.notna().all(),"Missing source labels")
                values,y=np.unique(frame.y.to_numpy(),return_inverse=True)
                if endpoint in group["endpoints"]:
                    path=group["endpoints"][endpoint]
                    np.testing.assert_array_equal(y,np.load(check(path,PLAN["pinned_inputs"][path]),allow_pickle=False))
                sizes=np.bincount(y)
                median=np.median(sizes)
                endpoints[endpoint]=(draws(y),values)
                class_sizes.extend(dict(endpoint=endpoint,reference_class=str(label),size=int(size),median_size=median,
                                        size_group="small" if size<median else "large")
                                   for label,size in zip(values,sizes,strict=True))
            candidates=[p for p in native["populations"] if p["source"]==name and
                        set(e["dataset"] for e in p["endpoints"])==set(group["endpoints"])]
            require(len(candidates)==1,f"Missing archived k-means population {group_name}")
            km=candidates[0]
            with np.load(check(km["rows_path"],km["rows_sha256"]),allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["source_positions"],rows)
            sources[group_name]=dict(name=name,rows=rows,endpoints=endpoint_names,km=km)
    require(len(endpoints)==14,"Incomplete endpoint roster")
    STATE.update(sources=sources,endpoints=endpoints,classes=class_sizes,bb=bb,
                  km=km_release.set_index(["dataset","method","seed"]),km_plan_sha=native_hash,
                  source_plan=source_plan,provenance=dict(source_plan_sha256=sha(source_plan_path),
                    endpoint_tables_sha256=source_hashes,release91_cells_sha256=sha(release),
                    native_kmeans_plan_sha256=native_hash,kmeans_released_scores_sha256=sha(km_source),
                    kmeans_recipe=native["params"],kmeans_seeds=native["seeds"]))
    # Compile before fork and verify hand-counted refusal and recovery controls.
    q=np.array([0]*11+[1]*10+[2]*5)
    good=np.array([True]*10+[False]+[True]*8+[False]*2+[True]*5)
    label=np.array([[0]*11+[1]*10+[2]*5])
    cv,cn,cr,_,_,_=scores(q,good,label,3)
    assert cv[0,4]==10/26 and cn[0,4]==1 and cr[0][0,4]==.5
    assert cv[0,3]==10/26 and cn[0,3]==1
    assert cv[0,1]==15/26 and cn[0,1]==2


def bb_artifact(group, fp, seed, threshold, ok):
    source=STATE["sources"][group]
    data=WORK/"assignments"/group/fp/str(seed)/f"{threshold:02}.npy"
    receipt=read(data.with_suffix(".json"))
    identity=receipt["identity"]
    info=PLAN["sources"][source["name"]]
    require(identity["population"]==group and identity["seed"]==seed and identity["representation"]==fp and
            identity["file_sha256"]==info["feature_files"][fp]["sha256"],"Foreign BitBIRCH assignment archive")
    assignment=np.load(check(data,receipt["local_array_sha256"]),allow_pickle=False)
    require(receipt["threshold"]==threshold and receipt["n_refused"]==int((~ok).sum()) and
            len(assignment)==receipt["n_rows"], "Changed BitBIRCH scope")
    return assignment,receipt["partition_sha256"]


@lru_cache(maxsize=2)
def bb_coverage(group, fp):
    source=STATE["sources"][group]
    feature=PLAN["sources"][source["name"]]["feature_files"][fp]
    with np.load(check(feature["path"],feature["sha256"]),allow_pickle=False) as data:
        return data["ok"][source["rows"]]


@lru_cache(maxsize=2)
def km_coverage(group, fp):
    source=STATE["sources"][group]
    pop=source["km"]
    fit_alias,release_alias=KMAP.get(fp,(fp,fp))
    task=f"{pop['id']}__{fit_alias}"
    parent=KM_ROOT/"models"/task
    info=pop["features"][fit_alias]
    with np.load(check(info["path"],info["sha256"]),allow_pickle=False) as data:
        ok=data["ok"][source["rows"]]
    with np.load(parent/"coverage.npz",allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["source_positions"],source["rows"])
        np.testing.assert_array_equal(archive["encoded_ok"],ok)
    return parent,info,task,release_alias,ok


def km_artifact(group, km, seed):
    parent,info,task,_,ok=km
    source=STATE["sources"][group]
    r=read(parent/f"seed_{seed}.json")
    n=len(ok)
    k=min(512,max(2,round(math.sqrt(n/2))))
    require(r["phase"]=="complete" and r["task"]==task and r["seed"]==seed and r["n"]==n
        and r["coverage"]["encoding_failures"]==int((~ok).sum()) and r["requested_k"]==k
        and r["feature_sha256"]==info["sha256"] and r["plan_sha256"]==STATE["km_plan_sha"]
        and r["rows_sha256"]==source["km"]["rows_sha256"] and r["center_replay"]["native_exact"]
        and not r["labels_used_for_fit"],"Foreign k-means membership")
    local=check(r["artifact_path"],r["artifact_sha256"])
    with np.load(local,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["source_positions"],source["rows"])
        return z["labels"],r["artifact_sha256"],k


def example_rows(group, fp, threshold, seed, assignment, ok):
    if fp!=STANDARD or threshold!=35 or seed!=SEEDS[0] or group not in ("schneider_ub","syntemp_r0"):
        return []
    import json

    source=STATE["sources"][group]
    key=group if group=="schneider_ub" else "syntemp_r1"
    y,values=STATE["endpoints"][key]
    y=y[0]
    order=assignment.argsort(kind="stable")
    counts=np.bincount(assignment)
    extrema=np.r_[0,counts.cumsum()]
    categories={"coherent":[],"mixed":[]}
    for cid in np.flatnonzero(counts>=10):
        choice=order[extrema[cid]:extrema[cid+1]]
        clean=choice[ok[choice]]
        labels,hits=np.unique(y[clean],return_counts=True)
        total=len(choice)
        share=hits.max(initial=0)/total
        if len(clean)>=10 and share>=.9:
            category="coherent"
        elif share<.5:
            category="mixed"
        else:
            continue
        indexes=source["rows"][choice]
        top=sorted(zip(labels,hits,strict=True),key=lambda p:(-p[1],p[0]))[:5]
        shares=[dict(label=str(values[label]),count=int(count),share=float(count/total)) for label,count in top]
        categories[category].append((total,int(indexes.min()),cid,choice,shares,share))
    spec=STATE["source_plan"]
    sourcefile=spec["sources"][source["name"]]["table"]
    source_frame=pd.read_csv(check(sourcefile,spec["pinned_files"][sourcefile]),dtype={"row_id":str})
    require(np.array_equal(source_frame.source_position,np.arange(len(source_frame))),"Non-canonical source table order")
    examples=[]
    for category,candidates in categories.items():
        for rank,(total,_,cid,choice,shares,share) in enumerate(
                sorted(candidates,key=lambda row:(-row[0],row[1]))[:(5 if category=="coherent" else 3)],1):
            members=choice[np.argsort(source["rows"][choice])][:10]
            for row in members:
                idx=source["rows"][row]
                examples.append(dict(endpoint=key,kind=category,rank=rank,cluster=int(cid),size=int(total),
                    top_class_share=share,top_five_classes=json.dumps(shares),source_position=int(idx),
                    row_id=source_frame.row_id.iloc[idx],reaction=source_frame.rxn.iloc[idx],
                    reference_class=str(values[y[row]]),encoded_ok=bool(ok[row])))
    return examples


def csv_write(rows, path):
    path=Path(path)
    temp=path.with_suffix(".tmp.csv")
    pd.DataFrame(rows).to_csv(temp,index=False)
    temp.replace(path)


def ticket(work):
    method,group,fp,seed=work
    parent=WORK/"scored"/method/group/fp/str(seed)
    parent.mkdir(parents=True,exist_ok=True)
    marker=parent/"COMPLETE.json"
    if marker.is_file():
        r=read(marker)
        require(r["identity"]==list(work) and r["runner_sha256"]==sha(__file__),"Foreign score receipt")
        for filename,digest in r["outputs"].items():
            check(parent/filename,digest)
        return r["endpoint_partitions"]
    source=STATE["sources"][group]
    bb=method=="bitbirch"
    if bb:
        ok=bb_coverage(group,fp)
        setting=THRESHOLDS
    else:
        km=km_coverage(group,fp)
        ok=km[-1]
        setting=(None,)
    cells,null,replay,examples=[],[],[],[]
    for threshold in setting:
        if bb:
            assignment,digest=bb_artifact(group,fp,seed,threshold,ok)
            k=None
        else:
            assignment,digest,k=km_artifact(group,km,seed)
        for endpoint in source["endpoints"]:
            y,values=STATE["endpoints"][endpoint]
            stats=information(y[0],assignment)
            scope=dict(method=method,representation=fp,population=group,endpoint=endpoint,
                       threshold=None if threshold is None else threshold/100,k=k,seed=seed,n_rows=len(ok),
                       refused_records=int((~ok).sum()))
            coverage,counts,recover,size,median,n_eligible=scores(assignment,ok,y,len(values))
            if endpoint in PLAN["sources"][source["name"]]["groups"][group]["endpoints"]:
                if bb and threshold>=20:
                    prior=STATE["bb"].loc[(endpoint,fp,threshold/100,seed)]
                    require(prior.n_rows==len(ok) and prior.n_refusal_placeholders==scope["refused_records"],
                            "Replay matched a different population")
                    prior_hash=prior.partition_sha256
                elif not bb:
                    prior=STATE["km"].loc[(endpoint,km[3],seed)]
                    require(prior.n==len(ok),"Released k-means row mismatch")
                    prior_hash=None
                else:
                    prior=None
                if prior is not None:
                    replay.append(scope|dict(new_sha256=digest,released_partition_sha256=prior_hash,
                        partition_hash_exact=(digest==prior_hash) if bb else None,
                        ami=stats["ami"],released_ami=prior.ami,delta_ami=stats["ami"]-prior.ami,
                        published_count=int(prior.n_clusters if bb else prior.actual_clusters),
                        actual_count=int((size>0).sum())))
            for j,(m,t) in enumerate(LEVELS):
                key=scope|dict(m=m,t=t/10)
                metrics=dict(coverage=coverage[0,j],recovery_all=recover[0][0,j],
                      recovery_small=recover[1][0,j],recovery_large=recover[2][0,j])
                cells.append(key|stats|metrics|dict(clusters=int((size>0).sum()),
                      coherent_clusters=int(counts[0,j]),clusters_at_least_m=int((size>=m).sum()),
                      eligible_classes=n_eligible[0][j],eligible_small=n_eligible[1][j],
                      eligible_large=n_eligible[2][j],median_class_size=median))
                permutation=key | dict(permutations=SHUFFLES,permutation_seed=NULL_SEED)
                for name,data in zip(metrics,(coverage,*recover),strict=True):
                    v=data[1:,j]
                    permutation[name+"_mean"]=float(v.mean())
                    permutation[name+"_sd"]=float(v.std(ddof=1))
                null.append(permutation)
        examples.extend(example_rows(group,fp,threshold,seed,assignment,ok))
    parts={"cells.csv":cells,"permutation.csv":null}
    if replay:
        parts["replay.csv"]=replay
    if examples:
        parts["examples.csv"]=examples
    for filename,values in parts.items():
        csv_write(values,parent/filename)
    partitions=len(setting)*len(source["endpoints"])
    write(marker,dict(identity=work,runner_sha256=sha(__file__),endpoint_partitions=partitions,
                      outputs={file:sha(parent/file) for file in parts}))
    return partitions


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=("kmeans","bitbirch"))
    parser.add_argument("--jobs",type=int,required=True)
    args=parser.parse_args()
    start=monotonic()
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU-only run")
    initialize()
    write(WORK/"SCORE_PROVENANCE.json",STATE["provenance"])
    csv_write(STATE["classes"],WORK/"class_sizes.csv")
    bb=args.method=="bitbirch"
    if bb:
        r=read(WORK/"FIT_COMPLETE.json")
        fit_plan=read(check(WORK/"FIT_PLAN.json",r["fit_plan_sha256"]))
        require(r["partitions"]==4500 and fit_plan["worker_sha256"]==sha(HERE/"fit106.py"),"Unsealed fit grid")
    tickets=[(args.method,group,fp,seed) for group in STATE["sources"]
              for fp in (FINGERPRINTS if bb else (*FINGERPRINTS,"crxnfp"))
              for seed in (SEEDS if bb else range(10))]
    tickets.sort(key=lambda w:(-len(STATE["sources"][w[1]]["rows"]),w[1:]))
    count=0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for job,future in enumerate(as_completed(pool.submit(ticket,t) for t in tickets),1):
            count+=future.result()
            if job%20==0 or job==len(tickets):
                print(f"{args.method} scored {count} endpoint partitions across {job}/{len(tickets)} batches",flush=True)
    require(count==(6300 if bb else 980),"Incomplete scoring grid")
    write(WORK/f"{args.method}_SCORE_COMPLETE.json",
          dict(partitions=count,tickets=len(tickets),seconds=monotonic()-start,runner_sha256=sha(__file__),
               score_provenance_sha256=sha(WORK/"SCORE_PROVENANCE.json")))


if __name__=="__main__":
    main()
