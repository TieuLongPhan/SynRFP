"""Bind Request 105 to the released yield cohorts, features, and comparison scores."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = Path.home() / ".local/share/synrfp-runs"
ROOT92 = RUNS / "request92_yield_ood_v1"
ROOT93 = RUNS / "request93_yield_learner_v1"
ROOT98 = RUNS / "request98_continuous_default_v2"
FULLROW = RUNS / "yield_fullrow_v1"
CHECKOUTS = {
    92: (REPO.with_name("SynRFP-yield-ood-analysis"), "92_yield_ood_analysis",
         "ca4471b88e3a85387273facfdfc5127de5d9b9ab"),
    93: (REPO.with_name("SynRFP-yield-learner"), "93_yield_learner",
         "89f3fb0bfa99d6ccd2d7e5f8babd1ff472c34a36"),
    98: (REPO.with_name("SynRFP-continuous-default"), "98_continuous_default",
         "d7039111c8dce496ebb97a5fb7d4475ba399d33f"),
}
REQUEST = "4f006484915e0817b54fecb55b257c553a12a93e"
PANELS = dict(bh_random=10,bh_published_ood=4,suzuki_random=10,ncs_cluster_ood=40,uspto_grouped=5)
PARTS = ("train", "validation", "test")
METRICS = ("r2", "mae", "rmse")
RESERVE = 40 * 1024**3


def require(condition, what):
    if not condition:
        raise ValueError(what)


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check(path, digest):
    require(sha(path) == digest, f"Changed pinned input: {path}")
    return Path(path)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def blob_path(number, filename):
    checkout, directory, revision = CHECKOUTS[number]
    relative = f"Experiments/{directory}/{filename}"
    expected = subprocess.check_output(["git", "-C", str(checkout), "show", f"{revision}:{relative}"])
    result = checkout / relative
    require(result.read_bytes() == expected, f"Checkout differs from release {revision}: {relative}")
    return result


def activate(number, *files):
    paths = [blob_path(number, name) for name in files]
    sys.path.insert(0, str(paths[0].parent))
    return {p.name: sha(p) for p in paths}


def array_sha(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def pinned():
    code = {
        "92": activate(92,"preflight.py","rank92.py","distance92.py","aggregate92.py","tanimoto92.cpp"),
        "93": activate(93,"plan93.py","fit93.py","report93.py"),
        "98": activate(98,"prepare98.py","fit98.py"),
    }
    p98_path = ROOT98 / "PLAN.json"
    p93_path = ROOT93 / "PLAN.json"
    p98 = read(p98_path)
    c98 = read(blob_path(98,"COMPLETE.json"))
    require(c98["fit_plan_sha256"] == sha(p98_path) and c98["code_sha256"]["fit98.py"] == code["98"]["fit98.py"],
            "Changed Request 98 scientific plan")
    c93 = read(blob_path(93,"publication_metadata/yield_learner_v1/COMPLETE.json"))
    p93_digest = c93["execution"]["plan_sha256"]
    require(p93_digest == p98["archive93_plan_sha256"], "Different Request 93 plans")
    p93 = read(check(p93_path,p93_digest))
    groups = {(g["panel"],g["split"]):g for g in p93["groups"]}
    require(len(groups) == len(p98["splits"]) == 69, "Expected 69 released holdouts")
    frames, matrices, rows, bound = {}, {}, {}, {}
    for name, entry in p98["features"].items():
        source = p93["sources"][name]
        require(entry["table_sha256"] == source["sha256"], "Cohorts differ")
        features = check(entry["path"], entry["sha256"])
        frame = pd.read_csv(check(source["table"], source["sha256"]),dtype={"row_id":str})
        with np.load(features,allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["ids"].astype(str),frame.row_id.to_numpy(str))
            np.testing.assert_array_equal(archive["y"], frame.yield_pct.to_numpy())
            matrices[name] = {k:archive[k] for k in ("D","DU","y","ids")}
        require(len(frame)==entry["rows"] and all(matrices[name][k].shape==(len(frame),256)
                                                  and matrices[name][k].dtype==np.uint8 for k in ("D","DU")),
                "Feature dimensions changed")
        frames[name] = frame
    require(p98["features"]["uspto_yield"]["literal_source_positions"]==[6872,92907,132781],
            "Changed literal-source USPTO profile")
    for part in p98["splits"]:
        key = part["panel"], part["split"]
        g = groups[key]
        require(g["dataset"]==part["dataset"] and (g["ntrain"],g["nval"],g["ntest"])==
                (part["n_train"],part["n_validation"],part["n_test"]), "Changed holdout counts")
        ref = g["inputs"]["synrfp_default"]["fit"]["rows.npz"]
        require(ref["sha256"] == part["selector_sha256"], "Held-out selection differs from RF benchmark")
        with np.load(check(part["selector"],part["selector_sha256"]), allow_pickle=False) as z:
            subset = {k:z[k] for k in PARTS}
        require(tuple(len(v) for v in subset.values()) == (g["ntrain"],g["nval"],g["ntest"]), "Wrong selector sizes")
        r = matrices[part["dataset"]]["DU"]
        rows[key] = subset
        bound["/".join(key)] = {
            "selector_sha256":part["selector_sha256"],
            "du_packed_sha256":{k:array_sha(r[subset[k]]) for k in PARTS},
        }
    require(set(rows)==set(groups), "Incomplete match between Requests 93 and 98")
    rf = blob_path(93,"publication_metadata/yield_learner_v1/cells.csv")
    ref98 = blob_path(98,"cells.csv")
    pinned_sources = dict(request_commit=REQUEST,
        releases={str(k):v[-1] for k,v in CHECKOUTS.items()}, helper_sha256=code,
        plan98_sha256=sha(p98_path), plan93_sha256=p93_digest,
        rf93_cells_sha256=sha(rf), mlp98_cells_sha256=sha(ref98),
        feature_sha256={k:v["sha256"] for k,v in p98["features"].items()},
        split_features=bound)
    return p98,p93,groups,matrices,frames,rows,pinned_sources,rf,ref98
