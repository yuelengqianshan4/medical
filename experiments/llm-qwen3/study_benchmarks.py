"""Local Arrow inputs for the seven pinned zero-shot lm-eval tasks."""
import os
import time
from study_runtime import DATA, ROOT, OUT, load, put, now
from qwen3_comfold.eval_lmeval import BASE7, _score


def setup():
    from lm_eval.tasks import TaskManager
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(ROOT/"model", local_files_only=True, use_fast=True)
    files={x["path"]:x for x in load(ROOT/"data/downloads.json")}
    ids=load(DATA/"base7_item_ids.json")
    counts=load(DATA/"summary.json")["base7"]
    revisions={}
    configs=[]
    for name in BASE7:
        records=ids[name]
        path=records[0].rsplit("#",1)[0]
        assert records==[f"{path}#{i}" for i in range(counts[name])]
        revisions[name]=files[path]["revision"]
        assert (ROOT/path).stat().st_size==files[path]["size"]
        split="validation" if name in ("piqa","hellaswag","winogrande") else "test"
        configs.append(dict(task=name,dataset_path="parquet",dataset_name=None,
                     training_split=None,validation_split=split if split=="validation" else None,
                     test_split=split if split=="test" else None,
                     dataset_kwargs=dict(data_files={split:str(ROOT/path)}),num_fewshot=0))
    tasks=TaskManager().load_task_or_group(configs)
    assert tasks.keys()==counts.keys()
    for name,task in tasks.items():
        assert len(task.eval_docs)==counts[name],name
    return tokenizer,tasks,revisions


def score(model,folder,adm,*,handoff=None):
    from qwen3_comfold.trainer import _exclusive
    tok,tasks,rev=setup()
    counts=load(DATA/"summary.json")["base7"]
    result={}
    for name in BASE7:
        path=folder/"tasks"/(name+".json")
        if not path.exists():
            if handoff is not None and handoff():
                raise SystemExit(75)
            _exclusive("1")
            started=time.monotonic()
            print(now(),"FULL",name,counts[name],flush=True)
            # Group likelihood requests by length within each task. Keep the full labeled split.
            batch=8 if name=="lambada_openai" else 24
            record=_score(model,tok,{name:tasks[name]},batch,None)["tasks"][name]
            assert sorted(item["item_id"] for item in record["items"])==list(range(counts[name]))
            put(path,revision=rev[name],task=name,record=record,batch_size=batch,
                seconds=time.monotonic()-started,memory=adm.sample(name))
        item=load(path)
        assert item["revision"]==rev[name] and len(item["record"]["items"])==counts[name]
        result[name]=item["record"]
    return dict(tasks=result,macro=sum(v["acc"] for v in result.values())/7,scope="full",
                limit=None, num_fewshot=0, revisions=rev,parameters=sum(p.numel() for p in model.parameters()))


if __name__=="__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    from transformers import Qwen3Config,Qwen3ForCausalLM
    import torch
    torch.random.default_generator.manual_seed(17)
    tok,tasks,rev=setup()
    model=Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=2,hidden_size=16,
        num_key_value_heads=2,num_attention_heads=4,head_dim=4,intermediate_size=32,
        vocab_size=151936,tie_word_embeddings=True,attn_implementation="sdpa")).eval()
    probe=_score(model,tok,tasks,1,1)
    assert all(len(probe["tasks"][name]["items"])==1 for name in BASE7)
    put(OUT/"preflight/offline_tasks.json",passed=True,
        counts={k:len(t.eval_docs) for k,t in tasks.items()},revisions=rev,synthetic_requests=7)
