"""Reuse the frozen Request 92 strata and add D+U's exact own-space distances."""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from inputs105 import PARTS, ROOT92, FULLROW, blob_path, check, pinned, read, require, sha, write


def old_inputs(plan, rows):
    release = read(blob_path(92,"publication_metadata/ood_analysis_v1/COMPLETE.json"))
    original = read(check(FULLROW/"plan.json",release["evaluation_plan_sha256"]))
    source = {(p["dataset"],p["split"]):p for p in original["splits"]}
    output = {}
    provenance = {}
    for part in plan["splits"]:
        dataset,split=part["dataset"],part["split"]
        if dataset not in {"ncs_bh","uspto_yield"}:
            continue
        name="author_drfp" if dataset=="ncs_bh" else "drfp"
        expected=release["similarity_inputs"][dataset][name][split]
        select=source[dataset,split]["path"]
        require(original["pinned_files"][select]==expected["selectors_sha256"], "Common-space selector receipt changed")
        indexes=rows[part["panel"],split]
        with np.load(check(select,expected["selectors_sha256"]),allow_pickle=False) as z:
            for k in PARTS:
                np.testing.assert_array_equal(z[k],indexes[k])
        f=ROOT92/"distance"/dataset/name/f"{split}.npz"
        require(read(f.with_suffix(".json"))==expected, "Changed Request 92 cached receipt")
        with np.load(check(f,expected["result_sha256"]),allow_pickle=False) as cache:
            np.testing.assert_array_equal(cache["test"],indexes["test"])
            output[dataset,split]=cache["similarity"].astype(np.float64)
        provenance[f"{dataset}/{split}"] = expected
    require(len(output)==45, "Incomplete common-space archive")
    return output,provenance


def local_distance(root,plan,matrices,rows):
    import distance92

    distance92.WORK=root
    distance92.controls()
    for part in sorted(plan["splits"],key=lambda p:-p["n_train"]):
        dataset,split=part["dataset"],part["split"]
        if dataset not in {"ncs_bh","uspto_yield"}:
            continue
        path=root/dataset/f"{split}.npz"
        path.parent.mkdir(exist_ok=True)
        record=path.with_suffix(".json")
        indexes=rows[part["panel"],split]
        train,test=indexes["train"],indexes["test"]
        identity=dict(dataset=dataset,split=split,selector_sha256=part["selector_sha256"],
                      feature_sha256=plan["features"][dataset]["sha256"],n_train=len(train),n_test=len(test))
        if record.is_file():
            previous=read(record)
            require(previous["identity"]==identity,"Changed D+U own-space cache")
            check(path,previous["values_sha256"])
            continue
        start=monotonic()
        distances=distance92.matrix_tanimoto(matrices[dataset]["DU"],train,test)
        require(len(distances)==len(test) and np.isfinite(distances).all() and
                np.all((distances>=0)&(distances<=1)), "Invalid Tanimoto maximum")
        temp=path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,test=test,similarity=distances)
        temp.replace(path)
        write(record,dict(identity=identity,values_sha256=sha(path),runtime_seconds=monotonic()-start))
        print(dataset,split,"own-space",round(monotonic()-start,1),"seconds",flush=True)
    own=list(root.glob("*/*.json"))
    require(len(own)==45,"Incomplete own-space replay")
    return {str(path.relative_to(root)):sha(path) for path in sorted(own)}


def aggregate(runtime,plan,matrices,rows):
    from aggregate92 import bins

    root=runtime/"distance"
    common,proof=old_inputs(plan,rows)
    original=pd.read_csv(blob_path(92,"publication_metadata/ood_analysis_v1/distance_bins.csv"),float_precision="round_trip")
    fits=runtime/"models/fits"
    result=[]
    for dataset,space in sorted({(dataset,space) for dataset,_ in common for space in ("common","own")}):
        frames=[]
        sizes={}
        for part in plan["splits"]:
            if part["dataset"]!=dataset:
                continue
            key=dataset,part["split"]
            split=part["split"]
            test=rows[part["panel"],split]["test"]
            folder=fits/part["panel"]/split/"DU/mlp"
            scores=read(folder/"result.json")
            require(scores["selector_sha256"]==part["selector_sha256"],"MLP score row mismatch")
            pred=np.load(check(folder/"predictions.npy",scores["artifacts_sha256"]["predictions.npy"]),allow_pickle=False)
            observed=matrices[dataset]["y"][test]
            if space=="common":
                similarity=common[key]
                fingerprint="author_drfp" if dataset=="ncs_bh" else "drfp"
            else:
                file=root/dataset/f"{split}.npz"
                receipt=read(file.with_suffix(".json"))
                require(receipt["identity"]["selector_sha256"]==part["selector_sha256"] and
                        receipt["identity"]["feature_sha256"]==plan["features"][dataset]["sha256"],
                        "Own-space identity mismatch")
                with np.load(check(file,receipt["values_sha256"]),allow_pickle=False) as cache:
                    np.testing.assert_array_equal(cache["test"],test)
                    similarity=cache["similarity"].astype(np.float64)
                fingerprint="DU"
            sizes[split]=len(test)
            frames.append(pd.DataFrame({"split":split,"yield":observed,"error":pred-observed,"similarity":similarity}))
        tab=pd.DataFrame(bins(pd.concat(frames,ignore_index=True),sizes))
        if space=="common":
            expected=original.loc[original.dataset.eq(dataset)&original.space.eq(space)&
                                  original.method.eq("synrfp_default")].sort_values("bin")
            require(len(expected)==len(tab)==5,"Changed number of common strata")
            for column in ("bin","similarity_lower","similarity_upper","n","n_splits","n_splits_nonempty"):
                np.testing.assert_array_equal(tab[column],expected[column])
        result.extend(tab.assign(dataset=dataset,method="DU",space=space,fingerprint=fingerprint).to_dict("records"))
    require(len(result)==20,"Incomplete bin summaries")
    frame=pd.DataFrame(result)
    frame=frame.loc[:,[*original.columns]]
    return frame,dict(common_cache_records=proof, common_edges_and_counts_equal=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--runtime",type=Path,required=True)
    args=parser.parse_args()
    root=args.runtime/"distance"
    root.mkdir(parents=True,exist_ok=True)
    p98,_,_,matrices,_,rows,proof,_,_=pinned()
    start=monotonic()
    _,common=old_inputs(p98,rows)
    own=local_distance(root,p98,matrices,rows)
    write(root/"COMPLETE.json",dict(status="complete",own_space=own,common_space=common,
         provenance=proof,runtime_seconds=monotonic()-start,worker_sha256=sha(Path(__file__))))


if __name__=="__main__":
    main()
