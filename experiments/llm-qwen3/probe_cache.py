"""Locate attention and matrix precision effects on real cached decoding."""
import gc
import sys
import contextlib
from study_runtime import OUT, FOLDS, S0, windows, teacher, gpu, admission, put
from study_score import restore


def run(arm):
    adm=admission(arm,4)
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from qwen3_comfold.profile_systems import _last, _errors, _check_slots, PREFILL_LENGTHS
    from qwen3_comfold.modeling import set_d0
    torch.set_float32_matmul_precision("highest")
    t=teacher()
    m=t if arm=="T0" else restore(t,arm,FOLDS/(arm+".pt"))
    del t
    gpu(m)
    m.eval()
    tokens=windows("calibration")[0][:16,:-1].reshape(4,4096).contiguous().to(m.device)
    trials={}
    with torch.inference_mode():
        for mode in ("native","full_accum","math","fp32"):
            if mode!="native":
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
            if mode=="fp32":
                m.float()
                m.lm_head.weight=m.model.embed_tokens.weight
            values=[]
            with sdpa_kernel([SDPBackend.MATH]) if mode=="math" else contextlib.nullcontext():
                for batch,n in [(1,n) for n in PREFILL_LENGTHS]+[(4,512)]:
                    p=tokens[:batch,:n]
                    pre=_last(m,p,cached=True)
                    _check_slots(pre.past_key_values,m.config,batch,n)
                    new=pre.logits.argmax(-1)
                    after=_last(m,new,cached=True,past=pre.past_key_values)
                    _check_slots(after.past_key_values,m.config,batch,n+1)
                    x=torch.cat([p,new],dim=1)
                    before=_last(m,p,cached=False).logits
                    full=_last(m,x,cached=False).logits
                    item=dict(batch=batch,prefix=n,prefill=_errors(pre.logits,before),decode=_errors(after.logits,full))
                    if arm in ("J-B","J-S"):
                        set_d0(m,True)
                        item["merged"]=_errors(_last(m,x,cached=False).logits,full)
                        set_d0(m,False)
                    values.append(item)
                    del pre,after,full,before
                trials[mode]=values
                print(arm,mode,[(r["batch"],r["prefix"],round(r["decode"]["relative_l2"],6),r["decode"]["greedy_equal"]) for r in values],flush=True)
            put(OUT/"receipts"/("CACHE_PARITY_"+arm+".json"),arm=arm,trials=trials,memory=adm.sample(mode))
    print("done",flush=True)


if __name__=="__main__":
    run(sys.argv[1])
