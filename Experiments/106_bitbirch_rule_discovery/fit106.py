"""Replay the released BitBIRCH settings and cache assignments for rule discovery."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import os
import shutil
import sys
from time import monotonic

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
ARCHIVE = WORKSPACE / "SynRFP-bitbirch-factorial/Experiments/91_bitbirch_factorial"
sys.path.insert(0, str(ARCHIVE))
from prepare91 import BASE, ROOT as ROOT91, SEEDS, STANDARD, sha, read, write
from run91 import matrix, bitbirch, Features

WORK = BASE / "request106_bitbirch_rule_discovery_v1"
RELEASE = ARCHIVE / "publication_metadata/bitbirch_factorial_v1"
REQUEST = "748ca4d60951b86e1c7b64deb125aa4ef2cd8ee7"
RELEASE91 = "6698ce7a6243dc31120984bda36b1e11bf8548ac"
SELECTED = "synrfp-path-r2-b2048-parity-delta"
FINGERPRINTS = (STANDARD,SELECTED,"drfp","rdkit_struct","rdkit_diff","rxnfp_mlm")
THRESHOLDS = (35,10,15,*(t for t in range(20,81,5) if t!=35))
PLAN = {}


def require(value, message):
    if not value:
        raise ValueError(message)


def check(path, expected):
    path = Path(path)
    require(sha(path)==expected, f"Changed pinned file: {path}")
    return path


def setup():
    import subprocess

    require(subprocess.check_output(["git","-C",str(ARCHIVE),"rev-parse","HEAD"],
                                   text=True).strip()==RELEASE91, "Changed Request 91 source revision")
    receipt = read(RELEASE/"COMPLETE.json")
    for name, digest in receipt["code_sha256"].items():
        check(ARCHIVE/name,digest)
    check(RELEASE/"cells.csv",receipt["outputs_sha256"]["cells.csv"])
    plan = read(check(ROOT91/"PREPARED.json", receipt["prepare_sha256"]))
    require(plan["seeds"]==list(SEEDS) and plan["branching_factor"]==50 and
            plan["merge_criterion"]=="diameter", "Unexpected BitBIRCH recipe")
    for package, expected in plan["versions"].items():
        require(version(package)==expected, f"Changed {package} version")
    for source in plan["sources"].values():
        for path in (source["row_ids"], *(g["rows"] for g in source["groups"].values())):
            check(path,plan["pinned_inputs"][path])
    for path in (ARCHIVE.parent/"synrfp_exp/clustering.py",ARCHIVE.parent/"synrfp_exp/features.py"):
        check(path,plan["pinned_inputs"][str(path)])
    require(sha(HERE/"REQUEST.md")==sha_bytes(
        subprocess.check_output(["git","-C",str(HERE),"show",
                                 f"{REQUEST}:Experiments/106_bitbirch_rule_discovery/REQUEST.md"])),
        "Changed request document")
    PLAN.update(plan)
    return receipt


def sha_bytes(data):
    return sha256(data).hexdigest()


def fit(ticket):
    name, group_name, fp, seed = ticket
    source=PLAN["sources"][name]
    group=source["groups"][group_name]
    feature=source["feature_files"][fp]
    identity=dict(source=name, population=group_name, representation=fp, seed=seed,
                  file_sha256=feature["sha256"], selector_sha256=PLAN["pinned_inputs"][group["rows"]])
    root=WORK/"assignments"/group_name/fp/str(seed)
    root.mkdir(parents=True, exist_ok=True)

    pending=[]
    for threshold in THRESHOLDS:
        path=root/f"{threshold:02}.npy"
        receipt=path.with_suffix(".json")
        if receipt.is_file():
            old=read(receipt)
            require(old["identity"]==identity and old["threshold"]==threshold, "Foreign fit receipt")
            check(path,old["local_array_sha256"])
        else:
            pending.append((threshold,path,receipt))
    if not pending:
        return 0
    rows=np.load(group["rows"],allow_pickle=False)
    x,ok=matrix(feature,source)
    order=np.random.default_rng(seed).permutation(len(rows))
    take=rows[order]
    feats=Features(x[take],8*x.shape[1],ok[take])
    for threshold,path,receipt in pending:
        started=monotonic()
        ordered=bitbirch(feats,threshold/100,PLAN["branching_factor"],PLAN["merge_criterion"])
        saved=np.empty(len(rows),np.int32)
        saved[order]=ordered
        temp=path.with_suffix(".tmp.npy")
        np.save(temp,saved,allow_pickle=False)
        temp.replace(path)
        write(receipt, dict(identity=identity,threshold=threshold,
                            n_rows=len(rows),n_refused=int((~feats.ok).sum()),
                            partition_sha256=sha_bytes(ordered),local_array_sha256=sha(path),
                            n_clusters=int(np.unique(saved).size),
                            fit_seconds=monotonic()-started))
    return len(pending)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--jobs",type=int,required=True)
    args=cli.parse_args()
    started=monotonic()
    WORK.mkdir(exist_ok=True)
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU-only run")
    require(shutil.disk_usage(WORK).free>50*(2**30),"Insufficient space for full assignments and reserve")
    receipt=setup()
    prior=pd.read_csv(RELEASE/"cells.csv",usecols=["population","source","representation","order_seed","runtime_seconds",
                                                 "endpoint"])
    prior=prior.loc[prior.representation.isin(FINGERPRINTS)&prior.endpoint.eq(prior.population)]
    cost=prior.groupby(["source","population","representation","order_seed"]).runtime_seconds.sum()
    require(len(cost)==300,"Unexpected native ticket roster")
    tickets=sorted(cost.index.tolist(),key=lambda k:(-cost[k],k))
    write(WORK/"FIT_PLAN.json",dict(request=REQUEST,release91=RELEASE91,
          archive_receipt_sha256=sha(RELEASE/"COMPLETE.json"),prepare_sha256=receipt["prepare_sha256"],
          worker_sha256=sha(__file__),tickets=tickets,thresholds=THRESHOLDS,expected_partitions=4500,
          cpu_workers=args.jobs,versions=PLAN["versions"]))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        from concurrent.futures import as_completed

        tasks={pool.submit(fit,t):t for t in tickets}
        count=0
        for finished, future in enumerate(as_completed(tasks),1):
            count+=future.result()
            if finished%10==0 or finished==len(tasks):
                write(WORK/"FIT_PROGRESS.json",dict(tickets=finished,total=len(tasks),
                      new_partitions=count,wall_seconds=monotonic()-started))
                print(f"Finished {finished}/{len(tasks)} batches; {count} new partitions",flush=True)
    require(len(list((WORK/"assignments").glob("*/*/*/*.json")))==4500,"Incomplete fit grid")
    write(WORK/"FIT_COMPLETE.json",dict(status="complete",partitions=4500,wall_seconds=monotonic()-started,
          fit_plan_sha256=sha(WORK/"FIT_PLAN.json")))


if __name__=="__main__":
    main()
