"""Read-only decomposition and barrier test-membership replay for Request 101."""
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = REPO.parent
RUNS = Path.home()/".local/share/synrfp-runs"
P72 = REPO/"Experiments/72_completed_references/publication_metadata/20261123"
P65 = REPO/"Experiments/65_default_optimal/publication_metadata/default_optimal_v1"
TARGET = {"b97xd3": "ea", "cyclo": "G_act", "e2": "ea", "e2sn2": "ea",
          "gdb7": "ea", "rdb7": "ea", "rgd1": "ea", "sn2": "ea", "snar": "ea"}


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def checked(path, digest):
    p = Path(path)
    assert sha(p)==digest, p
    return p


def array(path, key):
    with np.load(path, allow_pickle=False) as f:
        return f[key]


def artifact(result_path, result, suffix):
    files = result.get("artifacts_sha256") or result["artifacts"]
    entries = [(p, h) for p,h in files.items() if Path(p).name == suffix]
    assert len(entries)==1, (result_path, suffix, entries)
    name, digest=entries[0]
    location = Path(result.get("attempt_directory", result_path.parent))/name
    return checked(location,digest)


def get_rows(fingerprint):
    if fingerprint.source_result_path:
        source = checked(fingerprint.source_result_path, fingerprint.source_result_sha256)
        result = read(source)
    else:
        source = Path(fingerprint.result_path)
        result = read(source)
        assert result["source_probe_result_sha256"] == fingerprint.source_probe_result_sha256
        assert result["split_sha256"] == fingerprint.split_sha256
        np.testing.assert_allclose(float(result["rmse"]), float(fingerprint.rmse), atol=1e-12, rtol=0)
    files = result.get("artifacts_sha256") or result["artifacts"]
    filename = "evaluation.npz" if any(Path(k).name == "evaluation.npz" for k in files) else "test_predictions.npz"
    p = artifact(source, result, filename)
    # Legacy FP archives stored string IDs with NumPy object dtype. The archive
    # is a local trusted run output and its file digest was verified above.
    with np.load(p,allow_pickle=True) as z:
        for k in ("row_ids", "r_id", "test_row_ids"):
            if k in z:
                ids=z[k].astype(str)
                break
        else:
            raise KeyError(str(p))
    assert len(ids)==int(fingerprint.ntest) and len(set(ids))==len(ids)
    return ids,sha(p)


def decomposition(out):
    qp = WORK/"SynRFP-target-dependence/Experiments/74_context_dependence/publication_metadata/quantumpioneer_v1"
    enz = WORK/"SynRFP-enzymemap-precheck/Experiments/74_context_dependence/publication_metadata/enzymemap_v1"
    paths = {
        "QuantumPioneer": (qp/"scores.json", RUNS/"context_dependence_d421d7ae/qp_primary_v1/group_bootstrap.npz",
                            "deltaHrxn", "normalized_gain"),
        "EnzymeMap": (enz/"scores.json", WORK/"SynRFP-enzymemap-precheck/Experiments/work/74_context_dependence/enzymemap-replication-v1/group_bootstrap.npz",
                      "ec_level_2", "estimates"),
    }
    rows, provenance = [], {}
    for name,(score_file,boot_file,first,gain_key) in paths.items():
        scores=read(score_file)
        with np.load(boot_file,allow_pickle=False) as z:
            keys = [tuple(k) for k in z["contrasts"]]
            groups,draws = z["group_gains"],z["draws"]
            ids = z["group_ids"]
        assert len(groups)==len(set(ids)) and len(draws)==10_000
        targets = {k[0] for k in keys}
        assert first in targets and len(targets)==2
        second = next(t for t in targets if t!=first)
        contributions = {}
        for target in (first,second):
            narrow, net = (keys.index((target,k)) for k in ("d1024","d2048"))
            for j in (narrow,net):
                exact = next(x for x in scores[gain_key] if (x["target"],x["comparator"])==keys[j])
                np.testing.assert_allclose([groups[:,j].mean(),*np.quantile(draws[:,j],(.025,.975))],
                                           [exact["gain"],*exact["interval"]],rtol=0,atol=1e-12)
            for term,g,d in (("benefit",groups[:,narrow],draws[:,narrow]),
                             ("cost",groups[:,narrow]-groups[:,net],draws[:,narrow]-draws[:,net]),
                             ("net",groups[:,net],draws[:,net])):
                contributions[target,term] = (g,d)
        for term in ("benefit","cost","net"):
            g1,d1 = contributions[first,term]
            g2,d2 = contributions[second,term]
            for label,g,d in ((first,g1,d1),(second,g2,d2),(f"{first} minus {second}",g1-g2,d1-d2)):
                low,high=np.quantile(d,(.025,.975))
                rows.append(dict(dataset=name,target_contrast=label,term=term,estimate=g.mean(),ci_low=low,ci_high=high,
                                 groups=len(groups),draws=len(draws)))
        if scores.get("interaction"):
            g1,d1=contributions[first,"net"]
            g2,d2=contributions[second,"net"]
            released=scores["interaction"]
            assert released["higher_ranked_target"]==first
            np.testing.assert_allclose([(g1-g2).mean(),*np.quantile(d1-d2,(.025,.975))],
                                       [released["gain_difference"],*released["interval"]],atol=1e-12,rtol=0)
        provenance[name]={"bootstrap_sha256":sha(boot_file),"scores_sha256":sha(score_file)}
    pd.DataFrame(rows).to_csv(out/"target_gain_decomposition.csv",index=False)
    return provenance


def membership(out):
    fp_path = P65/"barrier/cells.csv"
    assert sha(fp_path)==read(P65/"COMPLETE.json")["exported_outputs_sha256"]["barrier/cells.csv"]
    dp_path = P72/"dmpnn/all_matched_cells.csv"
    f = pd.read_csv(fp_path,keep_default_na=False)
    d = pd.read_csv(dp_path,keep_default_na=False)
    full_cv = r"(group_cv_f[0-4]|cv_r[0-4]_f[0-4])"
    f = f[(f.method=="synrfp_optimal") & f.split.str.fullmatch(full_cv)]
    assert f.configuration.eq("synrfp-wl-r2-b2048-parity-delta_union").all()
    targets=d.dataset.map(TARGET)
    d = d[(d.target==targets) & d.split.str.fullmatch(full_cv)]
    assert len(f)==270 and len(d)==210
    d = {(r.dataset,r.split): r for r in d.itertuples(index=False)}
    grouped_path = P72/"dmpnn/grouped_cyclo_gdb7/cells.csv"
    random_path = P72/"dmpnn/primary14_random_5x5_cells.csv"
    primary_grouped = pd.read_csv(grouped_path).set_index(["dataset","split"])
    primary_random = pd.read_csv(random_path).set_index(["dataset","split"])
    native = Path("/var/tmp/synrfp-labhhc4-storage/runs")
    crosswalks, inputs = {}, {}
    for dataset in set(TARGET)-{"cyclo","gdb7"}:
        source = native/"properties_allfps_v1/tables"/f"{dataset}.csv.gz"
        table = pd.read_csv(source,usecols=["row_id","r_id"],dtype={"r_id":str})
        assert table.row_id.is_unique and table.r_id.is_unique
        crosswalks[dataset] = table.set_index("row_id").r_id
        inputs[dataset] = sha(source)
    rows=[]
    for r in f.itertuples(index=False):
        dataset,split=r.dataset,r.split
        grouped = split.startswith("group")
        protocol = "reactant_grouped" if grouped else "random"
        ids, fp_h = get_rows(r)
        if dataset in ("cyclo","gdb7"):
            check = (primary_grouped if grouped else primary_random).loc[(dataset,split)]
            folder = native/"barrier_allfps_v1/models"/dataset/f"{split}_f100"/"chemprop_v2_default"
            wrapper = folder/"result.json"
            checked(wrapper,check.native_result_sha256 if grouped else check.result_sha256)
            metadata = read(wrapper)
            p = folder/"chemprop/result.json"
            checked(p,metadata["artifacts"]["chemprop/result.json"])
            assert metadata["split_sha256"] == r.split_sha256 == check.split_sha256
            result = read(p)
            assert result["checkpoint_replay_bit_identical"] and result["split_id"] == split
            e = artifact(p,result,"test_predictions.npz")
            if grouped:
                checked(p,check.chemprop_result_sha256)
                checked(e,check.test_predictions_sha256)
            expected_n = int(result["n_test"])
            comparison_archive = "study14"
        else:
            ref = d[dataset,split]
            p = checked(ref.result_path,ref.result_sha256)
            e = artifact(p,read(p),"test_predictions.npz")
            ids = crosswalks[dataset].loc[ids.astype(int)].to_numpy(str)
            expected_n = int(ref.n_test)
            comparison_archive = "study40_or_fullrow_rgd1"
        ids2 = array(e,"r_id").astype(str)
        assert len(ids2)==expected_n and len(set(ids2))==len(ids2)
        intersection=len(set(ids)&set(ids2))
        rows.append(dict(dataset=dataset,protocol=protocol,split=split,n_fingerprint=len(ids),
                         n_dmpnn=len(ids2),n_intersection=intersection,
                         status="identical" if intersection==len(ids)==len(ids2) else "different_membership",
                         ordered_rows_match=bool(np.array_equal(ids,ids2)),comparison_archive=comparison_archive,
                         fingerprint_evaluation_sha256=fp_h,dmpnn_evaluation_sha256=sha(e)))
    pd.DataFrame(rows).sort_values(["dataset","protocol","split"]).to_csv(out/"barrier_test_membership.csv",index=False)
    return {"fingerprint_table_sha256":sha(fp_path),"dmpnn_table_sha256":sha(dp_path),
            "cyclo_gdb7_grouped_table_sha256":sha(grouped_path),
            "cyclo_gdb7_random_table_sha256":sha(random_path),"source_crosswalks_sha256":inputs}


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True,exist_ok=True)
    receipts = {"decomposition": decomposition,"membership": membership}[mode](out)
    (out/f"{mode}_receipt.json").write_text(json.dumps(receipts,indent=2)+"\n")
