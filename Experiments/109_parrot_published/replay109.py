"""Inference-only replay of author Parrot-LM-E on the original USPTO test."""
import argparse
import ast
from collections import defaultdict
import fcntl
from hashlib import file_digest
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
from queue import Queue
import subprocess
from time import monotonic
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

WORK=Path(__file__).resolve().parent
RUNS=WORK.parent
REPO=Path("/home/labhhc4/Documents/Workspace/Long/SynRFP")
NATIVE=RUNS/"specialist_references_v1/vendor/Parrot"
NATIVE_REV="0fb2325567e21011589641544e32427c8244e2a9"
ASSET=WORK/"Parrot_train_in_USPTO_Condition_enhance"
DOWNLOAD=ASSET.with_suffix(".zip")
MODEL_HASH="ecd8d06cf76a66f8d59cc0259d90f9a8083f0851ff693fda4d09554b8b35610c"
RAW=RUNS/"condition_prediction_v1/raw"
ARCHIVE=RAW/"official/USPTO_condition_final.zip"
DATA_HASH="34033a3522784111d5eed4e566a06895f0564dd59325724cce6a2f3e241b006c"
AUG="USPTO_condition_aug_n5"
COLUMNS=["source","canonical_rxn","catalyst1","solvent1","solvent2","reagent1","reagent2"]
SLOTS=COLUMNS[2:]
N=68075
BATCH=8
BEAM={0:1,1:3,2:1,3:5,4:1}


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def dump(path,obj):
    path=Path(path)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")
    temp.replace(path)


class PrimitivePickle(pickle.Unpickler):
    def find_class(self,module,name):
        raise ValueError(f"Unexpected global in author label archive: {module}.{name}")


def test_rows(filename):
    rows=[]
    for part in pd.read_csv(filename,usecols=[*COLUMNS,"dataset"],dtype=str,keep_default_na=False,chunksize=100000):
        rows.append(part.loc[part.dataset.eq("test"),COLUMNS])
    result=pd.concat(rows)
    require(len(result)==N and result.index.is_unique,f"Unexpected official test roster {filename}")
    return result


def native_source(relative):
    path=NATIVE/relative
    expected=subprocess.check_output(["git","-C",str(NATIVE),"show",f"{NATIVE_REV}:{relative}"])
    require(path.read_bytes()==expected,f"Changed author source {relative}")
    return path


def prepare():
    require(sha(DOWNLOAD)==MODEL_HASH and sha(ARCHIVE)==DATA_HASH,"Changed author archives")
    with ZipFile(DOWNLOAD) as z:
        for filename in ("pytorch_model.bin","config.json","vocab.txt","model_args.json"):
            require(z.read(f"{ASSET.name}/{filename}")== (ASSET/filename).read_bytes(),
                    f"Changed extracted checkpoint {filename}")
    aug=WORK/f"{AUG}.csv"
    require(sha(aug)=="c0b35e4899f8079db33d0591ce1ebd1689d0fb96b8822da43c4d92f7cf239a83","Changed augmented CSV")
    a=test_rows(aug)
    b=test_rows(RAW/"USPTO_condition.csv")
    with ZipFile(ARCHIVE) as z:
        parts={}
        for name in ("alldata_idx","condition_labels"):
            with z.open(f"USPTO_condition_final/{AUG}_{name}.pkl") as f:
                parts[name]=PrimitivePickle(f).load()
    id_to_word,word_to_id=parts["alldata_idx"]
    config=json.loads((ASSET/"config.json").read_text())
    indexed,reversed_index=config["condition_label_mapping"]
    require({int(k):v for k,v in indexed.items()}==id_to_word and reversed_index==word_to_id,
            "Checkpoint vocabulary does not equal author augmented vocabulary")
    target=np.asarray([parts["condition_labels"][i] for i in a.index],np.int16)
    decoded=np.array([[id_to_word[int(j)] for j in row[1:-1]] for row in target],dtype=str)
    np.testing.assert_array_equal(decoded,a[SLOTS].to_numpy(str))
    require(target.shape==(N,7) and np.all(target[:,0]==word_to_id["[BOS]"])
        and np.all(target[:,-1]==word_to_id["[EOS]"]),"Changed target slot layout")
    # Bind the two released test tables even if raw CSV positions differ.
    require(b[COLUMNS].reset_index(drop=True).equals(a[COLUMNS].reset_index(drop=True)),
            "Author augmented and original test order differ")
    np.savez_compressed(WORK/"official_test.npz",text=a.canonical_rxn.to_numpy(str),labels=target[:,1:-1],
                        original_source_position=b.index.to_numpy(),augmented_source_position=a.index.to_numpy())
    dump(WORK/"input_receipt.json",dict(rows=N,checkpoint_drive_id="1gFV2KdVKaLCTeb3nrzopyYHXbM0G_cr_",
         checkpoint_archive_sha256=MODEL_HASH,checkpoint_sha256=sha(ASSET/"pytorch_model.bin"),
         checkpoint_config_sha256=sha(ASSET/"config.json"),tokenizer_sha256=sha(ASSET/"vocab.txt"),
         author_data_archive_sha256=DATA_HASH,augmented_csv_sha256=sha(aug),
         original_csv_sha256=sha(RAW/"USPTO_condition.csv"),
         test_artifact_sha256=sha(WORK/"official_test.npz"),author_revision=NATIVE_REV,
         code_sha256={p:sha(native_source(p)) for p in ("models/parrot_model.py","models/model_layer.py",
                "configs/config_uspto_condition_aug_n5_lr_low.yaml")}))
    print(f"Prepared {N} original author test rows and labels",flush=True)


def load_model(device):
    import torch
    import transformers
    from types import MethodType
    from rxnfp.tokenization import SmilesTokenizer

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    arch=REPO/"Experiments/35_specialist_references/parrot/architecture.py"
    spec=importlib.util.spec_from_file_location("parrot_compat109",arch)
    adapter=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    model_type,_=adapter.load_native()
    config=transformers.BertConfig.from_pretrained(ASSET,local_files_only=True,attn_implementation="eager")
    mapping=(dict((int(k),v) for k,v in config.condition_label_mapping[0].items()),config.condition_label_mapping[1])
    model=model_type(config)
    saved=torch.load(ASSET/"pytorch_model.bin",map_location="cpu",weights_only=True)
    if "bert.embeddings.position_ids" in saved and "bert.embeddings.position_ids" not in model.state_dict():
        ids=saved.pop("bert.embeddings.position_ids")
        torch.testing.assert_close(ids,torch.arange(512).unsqueeze(0),rtol=0,atol=0)
    model.load_state_dict(saved,strict=True)
    model.to(device).eval()
    tokenizer=SmilesTokenizer(str(ASSET/"vocab.txt"),do_lower_case=False)
    code=native_source("models/parrot_model.py")
    tree=ast.parse(code.read_text())
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="ParrotConditionPredictionModel")
    names={"translate_beam_search","_generate_square_subsequent_mask"}
    parts=[fn for fn in cls.body if isinstance(fn,ast.FunctionDef) and fn.name in names]
    require({p.name for p in parts}==names,"Author beam methods unavailable")
    namespace=dict(torch=torch,BOS="[BOS]",defaultdict=defaultdict,Queue=Queue)
    exec(compile(ast.Module(body=parts,type_ignores=[]),str(code),"exec"),namespace)
    decoder=SimpleNamespace(device=device,args=SimpleNamespace(use_temperature=False),
                            condition_label_mapping=mapping)
    for name in names:
        setattr(decoder,name,MethodType(namespace[name],decoder))
    return model,tokenizer,decoder


def infer(start,stop,physical,smoke=False):
    import torch

    hashed=json.loads((WORK/"input_receipt.json").read_text())
    require(sha(WORK/"official_test.npz")==hashed["test_artifact_sha256"],"Changed official test selectors")
    require(os.environ.get("CUDA_VISIBLE_DEVICES")==str(physical),"Incorrect selected CUDA device")
    with np.load(WORK/"official_test.npz",allow_pickle=False) as saved:
        texts=saved["text"]
        truth=saved["labels"]
    require(start%8==0 and (stop%8==0 or stop==N) and 0<=start<stop<=N,"Split breaks native batch boundaries")
    lease=REPO/f"Experiments/12_validation/runs/gpu_{physical}.lock"
    with lease.open("rb") as ownership:
        fcntl.flock(ownership,fcntl.LOCK_EX|fcntl.LOCK_NB)
        wall=monotonic()
        dev=torch.device("cuda:0")
        model,tokenizer,decoder=load_model(dev)
        n=stop-start
        preds=np.empty((n,15,5),np.int16)
        accuracy=0
        with torch.inference_mode():
            for i in range(start,stop,BATCH):
                j=min(i+BATCH,stop)
                inputs=tokenizer(texts[i:j].tolist(),padding="max_length",max_length=512,truncation=True,
                                 return_tensors="pt")
                config={name:val.to(dev) for name,val in inputs.items()}
                config["memory_key_padding_mask"]=config["attention_mask"]==0
                originals,weights=decoder.translate_beam_search(model,config,max_len=6,beam=BEAM)
                t=originals[:,1:,:].permute(2,0,1).cpu().numpy()
                require(t.shape==(j-i,15,5),"Invalid official top-k shape")
                preds[i-start:j-start]=t
                accuracy+=int(np.all(t[:,0]==truth[i:j],axis=1).sum())
                if (i-start)%2048==0 or j==stop:
                    print(f"GPU {physical} {j-start}/{n} rows, ordered exact hits {accuracy}, "
                          f"elapsed {monotonic()-wall:.1f}s",flush=True)
        if smoke:
            print("Original decoder and checkpoint loaded successfully",flush=True)
            return
        dest=WORK/f"gpu{physical}_predictions.npz"
        np.savez_compressed(dest,predictions=preds,start=start,stop=stop)
        dump(dest.with_suffix(".json"),dict(checkpoint=hashed["checkpoint_sha256"],device=torch.cuda.get_device_name(),
             rows=n,start=start,stop=stop,n_exact=accuracy,local_prediction_sha256=sha(dest),
             input_sha256=sha(WORK/"input_receipt.json"),seconds=monotonic()-wall,
             packages={p:version(p) for p in ("numpy","torch","transformers","rxnfp","pandas")},
             code_sha256=sha(__file__),batch_size=BATCH,beam=BEAM,
             legacy_compatibility="Legacy beam and positional axis preserved; eager BERT and two Torch API adaptations"))
        fcntl.flock(ownership,fcntl.LOCK_UN)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare",action="store_true")
    cli.add_argument("--gpu",type=int,choices=(0,1))
    cli.add_argument("--start",type=int,default=0)
    cli.add_argument("--stop",type=int,default=N)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    if args.prepare:
        prepare()
    else:
        infer(args.start,args.stop,args.gpu,args.smoke)


if __name__=="__main__":
    main()
