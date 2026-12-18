"""Compare a stored full A-G fold with the pinned Concertina implementation."""
import copy
import os
import sys
import time

from study_runtime import ROOT, OUT, S0, FOLDS, teacher, windows, put, disk, now

assert os.environ["CUDA_VISIBLE_DEVICES"]==""
sys.path.insert(0,str(ROOT/"cpu_checks"))
import torch
import concertina_official as upstream
from study_score import restore
from qwen3_comfold.eval_dist import evaluate


@torch.no_grad()
def audit():
    torch.set_num_threads(16)
    start=time.monotonic()
    t=teacher()
    student=restore(t,"A-G",FOLDS/"A-G.pt")
    print(now(),"Building direct upstream A-G",flush=True)
    ref=upstream.fold_model(copy.deepcopy(t),group=2,rank=64,gate=True,init_logit=8.0).eval()
    before,after=dict(ref.named_parameters()),dict(student.named_parameters())
    assert before.keys()==after.keys() and len(before)==1028
    total=upstream.count_parameters(ref)
    assert total==2273787896
    different=[key for key in before if not torch.equal(before[key],after[key])]
    print(now(),"Parameter differences",len(different),different[:5],flush=True)
    ids,keys=windows("c4_report")
    ids=ids[:1]
    x=ids[:,:-1]
    official=ref(x,use_cache=False).logits
    ours=student(x,use_cache=False).logits
    diff=ours.float()-official.float()
    max_abs=diff.abs().max().item()
    del diff,ours,official
    metrics=evaluate(t,ref,ids,keys[:1],tile_rows=128)
    # Independent check of the mean, shift, and PPL on the same 1024 positions.
    teacher_logits=t(x,use_cache=False).logits.float().flatten(0,1)
    s=ref(x,use_cache=False).logits.float().flatten(0,1)
    y=ids[:,1:].flatten()
    raw_ce=torch.nn.functional.cross_entropy(s,y).item()
    raw_kl=upstream.distill_loss(s,teacher_logits,y,lm_weight=0).item()
    valid=(not different and max_abs==0 and abs(raw_ce-metrics["nll"])<1e-4
           and abs(raw_kl-metrics["kl"])<1e-4 and raw_ce>0)
    record=dict(arm="A-G",reference="concertina_official.py e81aaada",device="cpu",
        status="passed" if valid else "investigate",precision="bfloat16",parameters=total,
        tensors=len(before),different=len(different),first_differences=different[:5],
        logit_max_abs=max_abs,pack=keys[0],tokens=1024,upstream_forward_kl=raw_kl,
        independent_ce=raw_ce,eval_dist={k:metrics[k] for k in ("kl","nll","ppl")},
        wall_seconds=time.monotonic()-start,disk_free_gib=disk())
    put(OUT/"receipts/AG_UPSTREAM_PARITY.json",**record)
    print(record,flush=True)
    assert valid


if __name__=="__main__":
    audit()
