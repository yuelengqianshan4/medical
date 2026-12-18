"""Checkpoint and GPU lease handoff checks on the Linux study host, with CUDA hidden."""
import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import overnight_worker as worker
from qwen3_comfold.convert import convert
from qwen3_comfold.modeling import build_student
from qwen3_comfold.topology import make_spec
from qwen3_comfold.trainer import train


@pytest.fixture
def host_memory(monkeypatch):
    read=Path.read_text
    def high_memory(p,*args,**kwargs):
        if str(p)=="/proc/meminfo":
            return "MemAvailable:   140000000 kB\n"
        return read(p,*args,**kwargs)
    monkeypatch.setattr(Path,"read_text",high_memory)


def test_snapshot_immutable(tmp_path,host_memory):
    event=threading.Event()
    path=tmp_path/"restart.pt"
    state={"update":16,"history":[{"update":16}],"optimizer":{"masters":[torch.tensor([7.])]}}
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(event.wait,10)
        writer=worker.RestartWriter(pool)
        writer.save(path,state)
        assert not path.exists()
        state["optimizer"]["masters"][0].add_(3)
        state["history"].append({"update":17})
        event.set()
        writer.finish()
    restored=torch.load(path,weights_only=True)
    assert restored["optimizer"]["masters"][0].item()==7
    assert restored["history"]==[{"update":16}]


@pytest.mark.parametrize("arm,stage",[("A-S",1),("A-G",2)])
def test_resume_handoff_matches_uninterrupted(tmp_path,arm,stage,host_memory):
    torch.random.default_generator.manual_seed(17)
    cfg=Qwen3Config(vocab_size=23,hidden_size=16,intermediate_size=24,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=4,
        tie_word_embeddings=True,bos_token_id=1,eos_token_id=2,attn_implementation="sdpa")
    t=Qwen3ForCausalLM(cfg).eval().requires_grad_(False).bfloat16()
    spec=make_spec(arm,2,rank=2)
    initial,_=convert(t,spec)
    x=torch.randint(0,23,(64,1025))
    kwargs=dict(arm=arm,stage=stage,dev=lambda net,k:{"kl":0.,"nll":1.},batch_size=2,
        stream_id="same_stream",stop_after=4,approved=True,decision={"stage2_eligible":True})
    full=copy.deepcopy(initial)
    train(full,t,x,output_dir=tmp_path/"full",**kwargs)
    dest=tmp_path/"split"
    request=iter([False,False,True])
    with ThreadPoolExecutor(max_workers=1) as pool:
        writer=worker.RestartWriter(pool)
        partial=train(initial,t,x,output_dir=dest,handoff=lambda:next(request),
                      save_restart=writer.save,**kwargs)
        writer.finish()
        assert partial["handoff"] and partial["update"]==3
        assert torch.load(dest/"restart.pt",weights_only=True)["update"]==3
        rebuilt=build_student(t,spec)
        result=train(rebuilt,t,x,output_dir=dest,resume=dest/"restart.pt",
                     save_restart=writer.save,**kwargs)
        writer.finish()
    assert result["update"]==4
    assert [json.loads(row)["update"] for row in (dest/"updates.jsonl").read_text().splitlines()]==list(range(5))
    for a,b in zip(full.parameters(),rebuilt.parameters(),strict=True):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    left,right=[torch.load(tmp_path/p/"restart.pt",weights_only=True) for p in ("full","split")]
    assert torch.equal(left["rng"],right["rng"])
    for a,b in zip(left["optimizer"]["masters"],right["optimizer"]["masters"],strict=True):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    for k,v in left["optimizer"]["optimizer"]["state"].items():
        for key,value in v.items():
            torch.testing.assert_close(value,right["optimizer"]["optimizer"]["state"][k][key],rtol=0,atol=0)


def test_q4ct_wait_requires_checkpoint(tmp_path,monkeypatch):
    q4=tmp_path/"queue.json"
    req=tmp_path/"q4ct.request"
    monkeypatch.setattr(worker,"Q4",q4)
    monkeypatch.setattr(worker,"REQUEST",req)
    assert not worker.requested()
    q4.write_text('{"phase":"waiting_4090s"}')
    assert not worker.requested()
    q4.write_text('{"phase":"waiting_exclusive"}')
    assert worker.requested()
    os.utime(q4,(1,1))
    assert not worker.requested()
    req.touch()
    assert worker.requested()
