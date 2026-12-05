"""Request 103 barriers on the exact Study 65 train/validation/test rosters."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
import csv
import fcntl
from hashlib import file_digest
from functools import lru_cache
from importlib.metadata import version
import json
from multiprocessing import get_start_method
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter
from types import ModuleType

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORKSPACE = REPO.parent
REQUEST = "53fe99af70860227f377e5c37ad27a6789cadd0b"
PREDECESSOR = "04f067552101d2c8ef670f3924394de6a2d5ef43"
PREDECESSOR_DIR = WORKSPACE / "SynRFP-its-barriers"
R97 = Path.home()/".local/share/synrfp-runs/request97_its_barriers_v2"
OLD_PLAN_HASH = "2633f1402d0738c7a59e93b5cdf41bdf0763b2bd51badf46095b3adb6c1b9112"
RELEASE_HASH = "3e4506f234a5b00cfd0545ee21e869e2637a5e6db0b5284a69a7dbe1d1d04bbd"
PROFILE = {"b97xd3":16365, "cyclo":5269, "e2":1264, "e2sn2":3625, "gdb7":11926,
           "rdb7":23852, "rgd1":353984, "sn2":2361, "snar":503}
FAMILIES = {"barriers_grouped":("reactant_grouped",5), "barriers_random":("random",25)}
PHASES = ("train","validation","test")
COMPARATORS = ("D","DU")
ARMS = (*COMPARATORS,"sides")
TOLERANCE = 0.005
CHUNK = 1024
RESERVE = 40 * 1024**3
# One 512x2048 FP32 checkpoint per fit with optimizer state omitted (4 MiB).
# The separate 1 MiB covers CUDA prediction scratch and native receipts.
MODEL_BUDGET = 5 * 1024**2
# 419,149 rows x 256 bytes + at most 421 chunk headers and receipts.
FEATURE_BUDGET = 128 * 1024**2
ENCODER_PYTHON = Path.home()/"anaconda3/envs/synrfp/bin/python"
STATE = {}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w",newline="") as stream:
        out=csv.DictWriter(stream,fieldnames=fields)
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def budget(path, extra=0):
    require(shutil.disk_usage(path).free >= RESERVE + extra,
            f"Working filesystem requires 40 GiB reserve plus {extra / 1024**3:.2f} GiB at {path}")


def verified_admission(runtime, device):
    path=runtime/"ADMITTED.json"
    gate=read(path)
    revision=subprocess.check_output(["git","-C",str(REPO),"rev-parse",f"{REQUEST}^{{commit}}"],text=True).strip()
    require(gate["request_commit"]==revision and re.fullmatch("[0-9a-f]{40}",gate["worker_commit"]),
            "Request 103 execution admission differs")
    rel=Path(__file__).relative_to(REPO)
    worker=subprocess.check_output(["git","-C",str(REPO),"show",f"{gate['worker_commit']}:{rel}"])
    require(worker==Path(__file__).read_bytes(),"Production barrier worker differs from the admitted commit")
    required={"101G":"exp/101-review-controls","102A":"exp/102b-frozen-results"}
    for scope,branch in required.items():
        prior=gate["prerequisites"][scope]
        require(prior["ref"].removeprefix("refs/heads/")==branch and re.fullmatch("[0-9a-f]{40}",prior["commit"])
                and re.fullmatch("[0-9a-f]{64}",prior["receipt_sha256"]), f"Invalid {scope} coordinator binding")
    require(device=="cpu" or gate.get("cuda_lease") is not None,"Barrier CUDA was not admitted")
    return sha(path)


def fit_path(root,family,name,split,arm):
    return root/"models"/family/name/split/arm/"result.json"


def fit_budget(root,jobs,stage,features=0):
    remaining=sum(not fit_path(root,family,name,part["name"],arm).exists()
                  for family,name,part,arm in jobs)
    need=remaining*MODEL_BUDGET+features
    print(f"Barrier storage stage {stage}: {remaining} new fits, {need / 1024**3:.3f} GiB above 40 GiB reserve",flush=True)
    budget(root,need)


def mandatory_jobs(profiles, family):
    protocol, _ = FAMILIES[family]
    for name, profile in profiles.items():
        for part in profile["parts"]:
            if part["protocol"] == protocol:
                for arm in ARMS if part["repeat"] == 0 else ("sides",):
                    yield family, name, part, arm


def load_helpers():
    # Use the exact already-published graph adapter and CPU/GPU learner loops;
    # the predecessor's Python package and worktree are read-only for this run.
    for path in ("97_its_barriers/plan97.py","97_its_barriers/encode97.py","97_its_barriers/fit97.py",
                 "97_its_barriers/fit97_cuda.py","78_clustering_barrier_ceiling/barrier78.py",
                 "78_clustering_barrier_ceiling/common78.py"):
        rel=f"Experiments/{path}"
        wanted=subprocess.check_output(["git","-C",str(PREDECESSOR_DIR),"show",f"{PREDECESSOR}:{rel}"])
        require((PREDECESSOR_DIR/rel).read_bytes()==wanted, f"Changed Request 97 helper {path}")
    sys.path[:0]=[str(PREDECESSOR_DIR/"Experiments/97_its_barriers"),str(PREDECESSOR_DIR)]
    import plan97
    import barrier78

    # The learner environment lacks DRFP. Execute the two exact graph-only
    # helpers from the hash-checked source without importing unrelated encoders.
    module=barrier78.module

    def load(name,path):
        if name!="request78_native_yield":
            return module(name,path)
        from rdkit import Chem
        from synkit.IO import smiles_to_graph

        parsed=ast.parse(Path(path).read_text())
        wanted={"_strict_molecule","_graph"}
        functions=[x for x in parsed.body if isinstance(x,ast.FunctionDef) and x.name in wanted]
        require({x.name for x in functions}==wanted,"Archived parser helpers changed")
        local=ModuleType(name)
        local.__dict__.update(Chem=Chem,smiles_to_graph=smiles_to_graph,lru_cache=lru_cache)
        exec(compile(ast.Module(functions,type_ignores=[]),str(path),"exec"),local.__dict__)
        return local

    barrier78.module=load
    return plan97,barrier78


def geometry(left,right,packed):
    """Apply the same unsigned support sketch as Request 102B on each side."""
    empty=Counter()
    d=packed(left,right,"parity",2048,"delta")
    du=np.concatenate([packed(left,right,"parity",1024,mode) for mode in ("delta","union")])
    sides=np.concatenate([packed(side,empty,"parity",1024,"union") for side in (left,right)])
    return d,du,sides


def encode_chunk(job):
    name,start,stop=job
    b=STATE["barrier78"]
    table,anchors,ok=b.STATE["frames"][name]
    bits=np.empty((stop-start,256),np.uint8)
    native=b.STATE["native"]
    for j,i in enumerate(range(start,stop)):
        r,p=(b.side_tokens(table[c].iat[i],not ok[i]) for c in ("left","right"))
        d,du,bits[j]=geometry(r,p,native._packed)
        require(np.array_equal(d,anchors[0][i]) and np.array_equal(du,anchors[1][i]),
                f"Published D/DU feature bytes changed at {name} row {i}")
    return job,bits


def feature_ticket(path,job,binding):
    name,start,stop=job
    ident=dict(dataset=name,start=start,stop=stop,encoding_plan_sha256=binding)
    receipt=path.with_suffix(".json")
    if not receipt.exists():
        return ident,None
    item=read(receipt)
    require(all(item.get(k)==v for k,v in ident.items()) and sha(path)==item["sha256"],
            f"Invalid retained feature checkpoint {path}")
    values=np.load(path,allow_pickle=False)
    require(values.shape==(stop-start,256) and values.dtype==np.uint8, f"Invalid shape at {path}")
    return ident,values


def encode_all(root,profiles,binding,jobs,read_only=False):
    paths,missing,features={},{},{}
    for name,profile in profiles.items():
        n=profile["rows"]
        features[name]=np.empty((n,256),np.uint8)
        dirname=root/"features"/name
        dirname.mkdir(parents=True,exist_ok=True)
        for start in range(0,n,CHUNK):
            stop=min(start+CHUNK,n)
            key=name,start,stop
            paths[key]=dirname/f"{start:06d}.npy"
            ident,values=feature_ticket(paths[key],key,binding)
            if values is None:
                missing[key]=ident
            else:
                features[name][start:stop]=values
    total=sum(len(m) for m in features.values())
    replayed=total-sum(stop-start for _,start,stop in missing)
    if missing:
        require(not read_only,"Completed feature manifest has missing side sketches")
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for key,bits in pool.map(encode_chunk,missing,chunksize=1):
                name,start,stop=key
                p=paths[key]
                budget(root,FEATURE_BUDGET)
                # A chunk is reusable only after the byte audit and receipt close.
                tmp=p.with_suffix(f".{os.getpid()}.tmp")
                with tmp.open("wb") as stream:
                    np.save(stream,bits,allow_pickle=False)
                tmp.replace(p)
                write(p.with_suffix(".json"),missing[key]|{"sha256":sha(p)})
                features[name][start:stop]=bits
                replayed+=len(bits)
                if replayed//20000 != (replayed-len(bits))//20000 or replayed==total:
                    print(f"Barrier encoding: {replayed:,}/{total:,} rows, exact D and DU replay",flush=True)
    require(replayed==total,"Incomplete full-row sides encoding")
    return features,{"rows":replayed,"chunk_sha256":{str(p.relative_to(root)):sha(p) for p in paths.values()}}


def source_inputs(encoder_only=False):
    p,b=load_helpers()
    pins=p.Pins()
    previous=p.read(pins.use(R97/"FIT_PLAN.json",OLD_PLAN_HASH))
    require(previous["request_commit"]==p.REQUEST, "Wrong predecessor request")
    cmp_plan=previous["profiles"]
    anchor=R97/"encoding"
    encoding=p.read(pins.use(anchor/"ENCODING_COMPLETE.json",previous["encoder_manifest_sha256"]))
    enc_plan=p.read(pins.use(anchor/"ENCODING_PLAN.json",encoding["plan_sha256"]))
    targets=b.prepare(pins)
    release=REPO/"Experiments/65_default_optimal/publication_metadata/default_optimal_v1/barrier/cells.csv"
    published=pd.read_csv(pins.use(release,RELEASE_HASH),keep_default_na=False,low_memory=False)
    profiles={}
    for name,expected in PROFILE.items():
        src,y=targets[name]
        table,packed,ok=b.STATE["frames"][name]
        old=cmp_plan[name]
        require(len(y)==len(table)==expected and np.isfinite(y).all(), f"Wrong source cohort for {name}")
        if name=="rgd1":
            require(int((~ok).sum())==44,"Missing RGD1 44-row correction")
        else:
            require(ok.all(), f"Unexpected coverage shrinkage in {name}")
        spec=encoding["datasets"][name]
        native=pins.use(anchor/f"{name}.npz",spec["sha256"])
        with np.load(native,allow_pickle=False) as saved:
            np.testing.assert_array_equal(y,saved["target"])
            for idx,arm in enumerate(COMPARATORS):
                np.testing.assert_array_equal(packed[idx],saved[arm])
        grid=p.release_grid(published,name)
        checked={key:part for part in old["partitions"]
                 for key in [(part["protocol"],part["repeat"],part["fold"])]}
        parts=[]
        for id in sorted({key for key,arm in grid}):
            ref={arm:grid[id,arm] for arm in COMPARATORS}
            reference=checked.get(id)
            # Request 97 skipped SNAr's mapped encoder, but its benchmark
            # fingerprint selectors and both full-row predictions are available.
            if reference is None:
                require(name=="snar","Unexpected absent baseline selectors")
                path=p.selector_for(ref["D"],pins)
                base=p.read_selectors(path,len(y))
                baselines={arm:p.baseline_binding(row,pins,y,base,0,enc_plan["input_sha256"])
                           for arm,row in ref.items()}
            else:
                path=pins.use(reference["selector"],reference["selector_sha256"])
                base=p.read_selectors(path,len(y))
                baselines=reference["baseline"]
            stats={}
            for arm,row in ref.items():
                dims=tuple(int(float(getattr(row,k))) for k in ("ntrain","nval","ntest"))
                require(dims==tuple(len(base[k]) for k in PHASES), f"Partition dimensions changed {name} {id}")
                require(row.split==ref["D"].split and row.split_sha256==pins.hashes[str(path)],
                        f"Fingerprint arms have different selectors {name} {id}")
                baseline=baselines[arm]
                if not baseline["reused"]:
                    stats[arm]=None
                    continue
                prediction=pins.use(baseline["prediction_path"],baseline["prediction_sha256"])
                replayed=p.score(y[base["test"]],np.load(prediction,allow_pickle=False))
                for metric,actual in replayed.items():
                    require(np.isclose(actual,float(getattr(row,metric)),rtol=0,atol=1e-9),
                            f"Retained prediction does not reproduce release {name} {id} {arm}")
                stats[arm]=replayed|{"runtime_seconds":None if row.seconds=="" else float(row.seconds)}
            parts.append(dict(name=ref["D"].split,protocol=id[0],repeat=id[1],fold=id[2],
                              selector=str(path),selector_sha256=pins.hashes[str(path)],
                              n_train=len(base["train"]),n_validation=len(base["validation"]),
                              n_test=len(base["test"]),archived=stats))
        for protocol,want in FAMILIES.values():
            section=[part for part in parts if part["protocol"]==protocol]
            require(len(section)==want, f"Wrong split count for {name} {protocol}")
            for rep in sorted({spec["repeat"] for spec in section}):
                selected=[p.read_selectors(spec["selector"],expected)["test"]
                          for spec in section if spec["repeat"]==rep]
                np.testing.assert_array_equal(np.sort(np.concatenate(selected)),np.arange(expected))
        profiles[name]=dict(rows=expected,parts=parts,recipe=src["recipe"],params=src["params"],units=src["units"])
    STATE.update(profiles=profiles,targets=targets,barrier78=b,score=p.score)
    return {"request_revision":REQUEST,"previous_request_revision":PREDECESSOR,
            "source_sha256":pins.hashes,"driver_sha256":sha(__file__),
            "barrier_profiles":profiles,"encoding_rows":sum(PROFILE.values()),
            "encoding_packages":enc_plan["package_versions"],
            "packages":{k:version(k) for k in ("numpy","pandas","scipy","scikit-learn","rdkit","synkit","torch")
                        if not (encoder_only and k=="torch")}}


def init_cpu():
    import fit97
    fit97.init_worker()
    STATE["regression"]=fit97.regression
    STATE["torch"]=fit97.torch


def fit_cpu(bits,y,rows,profile,attempt):
    train,valid,test=(rows[k] for k in PHASES)
    pred,model=STATE["regression"](bits,train,valid,test,y[train],y[valid],profile["params"])
    STATE["torch"].save(model,attempt/"best_model.pt")
    return pred,model


def fit_cuda(bits,y,rows,profile,attempt,dataset,split,arm):
    from fit97_cuda import native_driver

    scope,original,_=native_driver(profile["recipe"])
    train,valid,test=(rows[k] for k in PHASES)
    mean,scale=float(y[train].mean()),float(y[train].std())
    if scale<1e-12:
        scale=1.0

    def dense(index):
        return np.unpackbits(bits[index],axis=1,count=2048).astype(np.float32)

    def inputs(directory,job):
        require(directory==attempt and job==ticket,"Incorrect native fit input")
        return {"X_train":dense(train),"X_val":dense(valid),
                "y_train":((y[train]-mean)/scale).astype(np.float32),
                "y_val":((y[valid]-mean)/scale).astype(np.float32)},dense(test)

    ticket=dict(dataset=dataset,split=split,fingerprint=arm,
                params=profile["params"],plan_sha256=STATE["binding"])
    write(attempt/"job.json",ticket)
    np.savez(attempt/"preprocessing.npz",target_mean=np.float64(mean),target_scale=np.float64(scale))
    scope["inputs"]=inputs
    scope["train"](attempt)
    report=read(attempt/"training.json")
    require(report["physical_gpu"]==0 and report["worker_sha256"]==original and
            report["job_sha256"]==sha(attempt/"job.json"),"Changed native CUDA route")
    for file,digest in report["artifacts"].items():
        require(sha(attempt/file)==digest,f"Changed native CUDA output {file}")
    pred=np.load(attempt/"predictions.npy",allow_pickle=False)
    return pred,report


def fit_task(task):
    family,name,part,arm=task
    started=perf_counter()
    block=part["name"]
    profile=STATE["profiles"][name]
    path=fit_path(STATE["root"],family,name,block,arm)
    output=path.parent
    identity=dict(family=family,dataset=name,split=block,block=block,arm=arm,learner="MLP",
                  n_train=part["n_train"],n_validation=part["n_validation"],n_test=part["n_test"],
                  selector_sha256=part["selector_sha256"],plan_sha256=STATE["binding"],device=STATE["device"])
    if path.exists():
        cached=read(path)
        require(all(cached[k]==v for k,v in identity.items()),f"Retained fit identity changed {output}")
        require(sha(output/cached["checkpoint"])==cached["checkpoint_sha256"],f"Changed checkpoint {output}")
        return cached
    budget(STATE["root"],STATE["fit_workers"]*MODEL_BUDGET)
    require(sha(part["selector"])==part["selector_sha256"],f"Changed fit selectors {name} {block}")
    with np.load(part["selector"],allow_pickle=False) as arr:
        rows={k:arr[k] for k in PHASES}
    bits=STATE["features"][name][arm]
    y=STATE["targets"][name][1]
    output.mkdir(parents=True,exist_ok=True)
    attempt=Path(mkdtemp(prefix="attempt-",dir=output))
    if STATE["device"]=="cpu":
        pred,model=fit_cpu(bits,y,rows,profile,attempt)
    else:
        pred,model=fit_cuda(bits,y,rows,profile,attempt,name,block,arm)
    score=STATE["score"](y[rows["test"]],pred)
    ckpt=attempt/"best_model.pt"
    values=identity|score|dict(epochs=model["epochs"],selected_epoch=model["selected_epoch"],
                               runtime_seconds=perf_counter()-started,origin="fit",units=profile["units"],
                               checkpoint=str(ckpt.relative_to(output)),checkpoint_sha256=sha(ckpt))
    write(path,values)
    # The native CUDA worker emits predictions for scoring. CPU and GPU both
    # retain the checkpoint and scalar result. A failed attempt stays intact.
    if (attempt/"predictions.npy").exists():
        (attempt/"predictions.npy").unlink()
    return values


def replay_decision(rows):
    old=[p[0] for p in rows if p[0] is not None]
    actual=float(np.mean([p[1] for p in rows]))
    if len(old)!=len(rows):
        return None,actual,None,"refit_missing"
    reference=float(np.mean(old))
    require(reference>0 and np.isfinite([reference,actual]).all(),"Invalid RMSE replay contrast")
    error=abs(actual-reference)/reference
    return reference,actual,error,"refit_mismatch" if error>TOLERANCE else "released"


def archived_cell(family,name,part,arm,units):
    scores=part["archived"][arm]
    require(scores is not None,f"Missing released score {family} {name} {part['name']} {arm}")
    split=part["name"]
    return dict(family=family,dataset=name,split=split,block=split,arm=arm,learner="MLP",
                n_train=part["n_train"],n_validation=part["n_validation"],n_test=part["n_test"],
                origin="released",units=units)|scores


def fit_jobs(pool,jobs,stage):
    # Schedule the largest cohorts first so completed small jobs can fill the
    # gaps while several RGD1 models are still running.
    tickets=sorted(jobs,key=lambda j:-PROFILE[j[1]])
    if pool is None:
        completed=(fit_task(j) for j in tickets)
    else:
        futures=[pool.submit(fit_task,j) for j in tickets]
        completed=(f.result() for f in as_completed(futures))
    outputs={}
    for i,row in enumerate(completed,1):
        outputs[row["dataset"],row["split"],row["arm"]]=row
        if i%10==0 or i==len(jobs):
            print(f"{stage}: {i}/{len(jobs)} verified fits",flush=True)
    return outputs


def family_schedule(out,family,protocol,expected,pool):
    start=perf_counter()
    profiles=STATE["profiles"]
    limit={name:[q for q in entry["parts"] if q["protocol"]==protocol and q["repeat"]==0]
           for name,entry in profiles.items()}
    require(all(len(x)==5 for x in limit.values()),f"First-five replay selection changed for {family}")
    jobs=[(family,dataset,q,a) for dataset,parts in limit.items() for q in parts for a in COMPARATORS]
    initial=fit_jobs(pool,jobs,f"{family} comparator replay")
    decisions=[]
    final=[]
    fit_queue=[]
    for dataset,entry in profiles.items():
        parts=[q for q in entry["parts"] if q["protocol"]==protocol]
        require(len(parts)==expected,f"Unexpected family cell grid: {family}/{dataset}")
        for arm in COMPARATORS:
            scores=[(None if q["archived"][arm] is None else q["archived"][arm]["rmse"],
                     initial[dataset,q["name"],arm]["rmse"]) for q in limit[dataset]]
            old,now,error,decision=replay_decision(scores)
            if any(q["archived"][arm] is None for q in parts):
                decision="refit_missing"
            decisions.append(dict(family=family,dataset=dataset,arm=arm,learner="MLP",metric="rmse",
                                  replay_splits=len(scores),released_mean=old,replayed_mean=now,
                                  relative_error=error,tolerance=TOLERANCE,tolerance_unit="fraction_of_released_rmse",
                                  decision=decision,
                                  source_splits=";".join(q["name"] for q in limit[dataset])))
            if decision=="released":
                final.extend(archived_cell(family,dataset,q,arm,entry["units"]) for q in parts)
            else:
                for q in parts:
                    key=dataset,q["name"],arm
                    if key in initial:
                        final.append(initial[key])
                    else:
                        fit_queue.append((family,dataset,q,arm))
        fit_queue.extend((family,dataset,q,"sides") for q in parts)
    directory=out/family
    directory.mkdir(parents=True,exist_ok=True)
    # Freeze this family's comparator decisions before its sides fits.
    write_csv(directory/"replay.csv",decisions)
    return final,fit_queue,decisions,start


def finish_family(out,family,expected,pool,schedule):
    final,fit_queue,decisions,start=schedule
    directory=out/family
    final.extend(fit_jobs(pool,fit_queue,f"{family} final fits").values())
    require(len(final)==9*expected*3 and len(decisions)==18 and
            len({(r["dataset"],r["split"],r["arm"]) for r in final})==len(final),"Incomplete family grid")
    fields=["family","dataset","split","block","arm","learner","mcc","r2","rmse","mae",
            "n_train","n_test","runtime_seconds","origin","n_validation","units"]
    rows=[{k:r.get(k) for k in fields} for r in sorted(final,key=lambda r:(r["dataset"],r["split"],r["arm"]))]
    write_csv(directory/"cells.csv",rows)
    write(directory/"COMPLETE.json",dict(status="complete",family=family,request_revision=REQUEST,
          cells=len(final),replay_decisions=len(decisions),environment=STATE["environment"],
          predecessor_commit=PREDECESSOR,runner_sha256=sha(__file__),
          admission_sha256=STATE["admission_sha256"],
          released_comparator_table_sha256=RELEASE_HASH,predecessor_fit_plan_sha256=OLD_PLAN_HASH,
          plan_sha256=STATE["binding"],device=STATE["device"],wall_seconds=perf_counter()-start,
          weights_retained_locally=True,all_reaction_rows_retained=True,
          outputs_sha256={n:sha(directory/n) for n in ("cells.csv","replay.csv")}))


def gate_device(device):
    if device=="cpu":
        require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU baseline requires CUDA hidden")
        return nullcontext()
    from fit97_cuda import LEASE,LEASE_ID

    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="0","Choose physical GPU0 explicitly")
    lease=LEASE.open("r")
    st=os.fstat(lease.fileno())
    require((st.st_dev,st.st_ino)==LEASE_ID,"Physical GPU0 lease changed")
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lease


def run_encoder_child(root, admission, device, plan_digest, jobs):
    plan=root/"AUDITED_INPUTS.json"
    require(sha(plan)==plan_digest,"Encoding child cannot verify parent plan")
    parent=read(plan)
    actual=source_inputs(encoder_only=True)
    require(parent["admission_sha256"]==admission and parent["device"]==device and
            all(parent[k]==v for k,v in actual.items() if k!="packages"),
            "Encoding child and fit parent bind different archive rows")
    versions=actual["encoding_packages"]
    require(all(version(k)==v for k,v in versions.items()),"Archived encoding package versions differ")
    _,features=encode_all(root,STATE["profiles"],plan_digest,jobs)
    write(root/"FEATURES_COMPLETE.json",features|{"encoding_plan_sha256":plan_digest,
                                                  "packages":versions})


def read_sides(args,root,plan_sha,versions):
    path=root/"FEATURES_COMPLETE.json"
    if not path.exists():
        command=[str(ENCODER_PYTHON),"-u",str(Path(__file__).resolve()),"--out",str(args.out),
                 "--artifacts",str(root),"--jobs",str(args.jobs),"--device",args.device,
                 "--encode-child-plan",plan_sha]
        subprocess.run(command,env=os.environ|{"CUDA_VISIBLE_DEVICES":""},check=True)
    receipt=read(path)
    require(receipt["encoding_plan_sha256"]==plan_sha and receipt["packages"]==versions,
            "Completed side sketch receipt belongs to a different run")
    sides,audit=encode_all(root,STATE["profiles"],plan_sha,args.jobs,read_only=True)
    require(all(receipt.get(k)==v for k,v in audit.items()),"Side sketch receipt hash differs")
    return sides,path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--artifacts",type=Path)
    parser.add_argument("--jobs",type=int,required=True)
    parser.add_argument("--family", choices=tuple(FAMILIES))
    parser.add_argument("--device",choices=("cpu","cuda0"),default="cpu")
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--encode-child-plan",help=argparse.SUPPRESS)
    args=parser.parse_args()
    require(args.jobs>0 and get_start_method()=="fork","Barrier workers require positive jobs and Linux fork")
    require(os.environ.get("CUDA_VISIBLE_DEVICES")==("" if args.device=="cpu" or args.encode_child_plan else "0"),
            "Worker visibility differs from the requested barrier device")
    require(not (args.audit_only and args.encode_child_plan),"Audit-only may not launch the encoding child")
    admission=None if args.audit_only else verified_admission(args.out,args.device)
    args.out.mkdir(parents=True,exist_ok=True)
    root=args.artifacts or args.out/"barrier_local"
    root.mkdir(parents=True,exist_ok=True)
    if args.encode_child_plan:
        run_encoder_child(root,admission,args.device,args.encode_child_plan,args.jobs)
        return
    if not args.audit_only:
        require(args.family is not None, "Select one amended barrier family")
        if args.family == "barriers_random":
            require((args.out/"barriers_grouped/COMPLETE.json").is_file(),
                    "Grouped barriers must finish before the random folds")
    with (root/"run.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        binding=source_inputs()|{"device":args.device,"admission_sha256":admission}
        plan=root/"AUDITED_INPUTS.json"
        if plan.exists():
            require(read(plan)==binding,"Attempt already pins different benchmark inputs")
        else:
            write(plan,binding)
        if args.audit_only:
            print(f"Verified all 270 barrier selectors and the released comparator archives, {binding['encoding_rows']:,} source rows",flush=True)
            return
        budget(args.out)
        profiles=STATE["profiles"]
        protocol, expected = FAMILIES[args.family]
        initial = list(mandatory_jobs(profiles, args.family))
        require(len(initial) == 9*(10+expected), "Wrong mandatory family replay and side grid")
        feature_overhead=0 if (root/"FEATURES_COMPLETE.json").is_file() else FEATURE_BUDGET
        fit_budget(root,initial,"known jobs before replay",features=feature_overhead)
        plan_sha=sha(plan)
        with gate_device(args.device):
            versions=binding["encoding_packages"]
            sides,features_path=read_sides(args,root,plan_sha,versions)
            STATE.update(features={ds:dict(zip(ARMS,[*STATE["barrier78"].STATE["frames"][ds][1],sides[ds]]))
                                   for ds in profiles},root=root,binding=plan_sha,device=args.device,
                         fit_workers=args.jobs if args.device=="cpu" else 1,admission_sha256=admission,
                         environment=binding["packages"]|{"python":sys.version,"encoding_packages":versions,
                                                         "input_manifest_sha256":sha(plan),
                                                         "feature_manifest_sha256":sha(features_path)})
            pool=(ProcessPoolExecutor(max_workers=args.jobs,initializer=init_cpu)
                  if args.device=="cpu" else nullcontext())
            with pool as worker:
                schedule = family_schedule(args.out, args.family, protocol, expected, worker)
                fit_budget(root, schedule[1], "sides and actual triggered refits")
                finish_family(args.out, args.family, expected, worker, schedule)


if __name__=="__main__":
    main()
