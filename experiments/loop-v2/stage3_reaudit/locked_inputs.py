"""Read the three frozen fold-0 evaluations and verify the shallow anchor control."""
from pathlib import Path
import json

from reaudit_runtime import ROOT,WAVE,atomic_json,file_sha,setup_paths,utc


def run():
    setup_paths()
    import numpy as np
    from scipy.stats import wilcoxon
    names=("E2_V2_150ep","S2a_0.1A_150ep","Frozen_S0_150ep")
    data={}; receipts={}
    for name in names:
        src=WAVE/(name+"_eval.json")
        d=json.loads(src.read_text())
        if d["status"]!="complete" or d["complete_cases"]!=98 or d["spatial_windows"]!=9949:
            raise ValueError("Incomplete frozen evaluation: "+name)
        cp=d["checkpoint"]
        if file_sha(cp["path"])!=cp["sha256"]:
            raise ValueError("Frozen provenance mismatch: "+name)
        data[name]=d
        receipts[name]=dict(source_sha256=file_sha(src),checkpoint_sha256=cp["sha256"],
                            mean_fg_dice=d["mean_fg_dice"],tumor_dice=d["tumor_dice"],n=98)
    if not (receipts[names[0]]["checkpoint_sha256"].startswith("9f520858") and
            receipts[names[2]]["checkpoint_sha256"].startswith("e0afe297")):
        raise ValueError("Unexpected frozen endpoints")
    ids=sorted(data[names[0]]["cases"])
    assert all(set(d["cases"])==set(ids) for d in data.values())
    metrics={}
    for name,selector,eligible in (
        ("fg",lambda c:c["mean_fg_dice"],lambda c:True),
        ("tumor",lambda c:c["regions"]["tumor"]["dice"],lambda c:True),
        ("small_tumor",lambda c:c["regions"]["tumor"]["dice"],lambda c:c["diameter_cm"] is not None and c["diameter_cm"]<=4)):
        diff=[]
        for cid in ids:
            deep,shallow=[data[k]["cases"][cid]["metrics"] for k in names[:2]]
            assert deep["diameter_cm"]==shallow["diameter_cm"]
            if eligible(deep):
                diff.append(100*(selector(deep)-selector(shallow)))
        x=np.asarray(diff)
        draws=np.random.default_rng(17).integers(0,len(x),size=(10000,len(x)))
        metrics[name]=dict(n=len(x),mean_pp=float(x.mean()),ci95_pp=np.quantile(x[draws].mean(1),[.025,.975]).tolist(),
                           wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum()),
                           wilcoxon_two_sided_p=float(wilcoxon(x).pvalue))
    atomic_json(ROOT/"step1_frozen_comparison.json",dict(status="complete",checked_utc=utc(),
                endpoints=receipts,paired_E2_minus_S2a=metrics,seed=17,paired_draws=10000))
    print(receipts,metrics,flush=True)


if __name__=="__main__":
    run()
