"""Local paths and provenance helpers for Request 108."""
from hashlib import file_digest
from pathlib import Path
import json
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
WORKSPACE=REPO.parent
RUNS=Path.home()/".local/share/synrfp-runs"
RUNTIME=RUNS/"request108_width_rule_enzymemap_v1"
OUTPUT=HERE/"publication_metadata"
REQUEST="49636301b899645275e0fc699650a77f439837a7"
BRANCH="exp/108-width-rule-enzymemap"


def sha(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition,message):
    if not condition:
        raise ValueError(message)


def check(path,digest):
    path=Path(path)
    require(sha(path)==digest,f"Changed pinned file {path}")
    return path


def git_file(repo,commit,name):
    path=repo/name
    command=["git","-C",str(repo),"show",f"{commit}:{name}"]
    require(path.read_bytes()==subprocess.check_output(command),f"Changed release file {path}")
    return path


def receipt(part,files,**data):
    out=OUTPUT/part
    info=dict(status="complete",part=part,request_commit=REQUEST,
              outputs_sha256={name:sha(out/name) for name in files},**data)
    temp=out/"COMPLETE.tmp"
    temp.write_text(json.dumps(info,indent=2,sort_keys=True,allow_nan=False)+"\n")
    temp.replace(out/"COMPLETE.json")
