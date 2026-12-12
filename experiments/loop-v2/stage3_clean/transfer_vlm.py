"""Frozen representation retention with locked crops, shared clinical labels and OSL prompts."""
import gc
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from torch.nn.attention import SDPBackend, sdpa_kernel

import e0_data
import e0_scores
from align import SemanticHead, read_ct
from clean_models import build_arm_b, build_clean
from e1_models import build
from safetensors.torch import load_file
from transfer_data import BASE, NODULE, OUT, paired_crops, patch, patient_split, prepare, volume, write_json
from transfer_text import clinical, embeddings, LogisticRegression, make_pipeline, StandardScaler

CLEAN = OUT.parent
OFFICIAL = e0_scores.WEIGHTS
PAIRS = ("Lung tumor.", "No lung tumor.", "Lung nodule.", "No lung nodule.",
         "Lung cancer.", "No lung cancer.")
NODULE_PAIRS = ("Malignant lung nodule.", "Benign lung nodule.")


def candidates():
    regular = BASE / "stage2"
    wave0 = BASE / "stage3-gate1-controls"
    for name, arm, source, depth in (
            ("Official_CRM", "S0", OFFICIAL, 16),
            ("S0", "S0", regular/"S0/checkpoint_final.pt", 16),
            ("S0_0.1A", "S0", wave0/"S0/checkpoint_final.pt", 16),
            ("S2", "S2", regular/"S2/checkpoint_final.pt", 8),
            ("S2a", "S2a", regular/"S2a/checkpoint_final.pt", 8),
            ("S2a_0.1A", "S2a", wave0/"S2a/checkpoint_final.pt", 8),
            ("Arm_B", "B", CLEAN/"Arm_B/checkpoint_final.pt", 16),
            ("S1c", "S1c", BASE/"stage3-s1c-train/S1c/checkpoint_final.pt", 16)):
        yield name, arm, source, depth
    for label, filename in (("Stage_I_v2_Clean", "aligned.safetensors"), ("E2_Clean", "checkpoint_final.pt")):
        for depth in (8,12,16):
            yield f"{label}_L{depth}", "E2", CLEAN/"E2_Clean"/filename, depth


def checkpoint(arm, source):
    torch.manual_seed(17)
    if arm == "E2":
        net = build_clean(bridges=False)
    elif arm == "B":
        net = build_arm_b()
    else:
        net = build(arm,"cpu",initialization=False)
    if source != OFFICIAL:
        if source.suffix == ".safetensors":
            state = load_file(str(source))
        else:
            state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)["model"]
        net.load_state_dict(state,strict=True)
    return net.to("cuda").eval().requires_grad_(False)


def encode_bank(net, arm, depth, head, bank, batch):
    side = bank.shape[-1]
    if arm not in ("E2","B"):
        pos = net.position if arm=="S1c" else net.net.eva
        if getattr(pos, "pos_embed", None) is not None:
            raise RuntimeError("Unexpected absolute position embedding in official EVA")
        pos.rope.update_feat_shape([side//8]*3)
        if pos.rope.get_embed().shape[-2] != (side//8)**3:
            raise RuntimeError("Legacy RoPE cache still targets a different grid")
    attn, proj = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for images in bank.split(batch):
            tok = net.encode(images,depth) if arm in ("B","E2") else net.encode(images)
            if tok.shape[1] != (side//8)**3:
                raise RuntimeError("Unexpected clinical token grid")
            a,p = head(tok)
            attn.append(a.float().cpu())
            proj.append(p.float().cpu())
    return torch.cat(attn).numpy(), torch.cat(proj).numpy()


def normalized(rows):
    a = np.asarray(rows,dtype=np.float64)
    n = np.linalg.norm(a,axis=1,keepdims=True)
    if not np.isfinite(n).all() or not np.all(n>0):
        raise ValueError("Nonfinite or empty feature norm")
    return a/n


def binary_metrics(labels, scores):
    if len(np.unique(labels)) != 2:
        return {"status":"unavailable", "reason":"Both target classes required", "n":len(labels)}
    return {"status":"complete", "n":len(labels), "positives":int(sum(labels)),
            "auroc":float(roc_auc_score(labels,scores)), "auprc":float(average_precision_score(labels,scores))}


def binary_eval(x, labels, train, val, texts, prompts):
    y = np.asarray(labels)
    train,val = np.asarray(train,dtype=bool), np.asarray(val,dtype=bool)
    if np.any(train & val) or len(np.unique(y[val]))!=2:
        return {"status":"unavailable", "reason":"No evaluable held-out pairs", "train":int(train.sum()), "val":int(val.sum())}
    sims = normalized(x[val]) @ normalized(texts).T
    diff = sims[:,::2] - sims[:,1::2]
    pairs = {prompts[2*i]:binary_metrics(y[val], diff[:,i]) for i in range(diff.shape[1])}
    report = {"status":"complete","score":"positive cosine minus negative cosine", "per_prompt":pairs,
              "mean_prompt_score":binary_metrics(y[val],diff.mean(1)), "train_n":int(train.sum())}
    if len(np.unique(y[train]))==2:
        probe = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=17))
        probe.fit(x[train].astype(np.float64),y[train])
        report["linear_probe"] = binary_metrics(y[val],probe.predict_proba(x[val].astype(np.float64))[:,1])
    else:
        report["linear_probe"] = {"status":"unavailable", "reason":"Only one training class"}
    return report


def kits_bank():
    report = json.loads((BASE/"stage2/E0/STAGE2_E0.json").read_text())
    records = report["crop_manifest"]
    directory, _, _ = e0_data.cohorts()
    bank = torch.empty((len(records),1,160,160,160),device="cuda",dtype=torch.bfloat16)
    # Bounded batches prevent materializing the crop bank twice on the host.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(records),8):
            rows = records[start:start+8]
            images = list(pool.map(lambda r: read_ct(directory,r["case"], start=r["start"]), rows))
            bank[start:start+len(rows)].copy_(torch.stack(images))
    raw = {r["case_id"]:r for r in json.loads(e0_data.CLINICAL.read_text())}
    truth = {}
    for case in sorted({r["case"] for r in records}):
        with np.load(e0_data.INDEX/(case+".npz"),allow_pickle=False) as data:
            truth[case] = e0_data.clinical_labels(raw[case],data["voxel_counts"])
    valid = np.array([r["split"]=="val" for r in records])
    if valid.sum()!=311 or len(records)-valid.sum()!=391 or len({r["case"] for r in records if r["split"]=="val" and r["category"]=="tumor"})!=98:
        raise ValueError("Locked KiTS23 manifest counts changed")
    return records,bank,truth,valid


def chest_bank(files, train, val):
    prepare(files)
    rows, excluded = [],{}
    for case in sorted(files):
        pair,reason = paired_crops(case)
        if reason:
            excluded[case] = reason
        rows.extend(pair)
    desc = dict(manifest_n=len(files), train=train, val=val, pairs=rows, excluded=excluded,
                spacing_mm=[2,2,2], orientation="RAS+", side=192, interpolation="linear CT, nearest mask",
                hu_map="clip(HU,-1000,1000)/1000; air pad -1", grid=[24,24,24])
    if not rows:
        return desc,None
    bank = torch.empty((len(rows),1,192,192,192),device="cuda",dtype=torch.bfloat16)
    for i,r in enumerate(rows):
        a = patch(volume(r["case"],"ct"),r["start"],192,-1)
        bank[i,0].copy_(torch.from_numpy(a))
    return desc,bank


def nodule_bank():
    if not NODULE.exists():
        return {"status":"not_staged"},None
    with NODULE.open("rb") as f:
        digest = hashlib.md5(f.read()).hexdigest()
    if digest!="c47c5b7d457bf6332200d2ea6d64ecd8":
        return {"status":"unavailable", "reason":"File does not match the official NoduleMNIST3D-64 MD5",
                "observed_md5":digest},None
    with np.load(NODULE,allow_pickle=False) as z:
        parts = [(s,z[s+"_images"],z[s+"_labels"].reshape(-1)) for s in ("train","val","test")]
    labels = np.concatenate([r[2] for r in parts])
    split = np.concatenate([np.full(len(r[2]),r[0]) for r in parts])
    bank = torch.empty((len(labels),1,64,64,64),device="cuda",dtype=torch.bfloat16)
    i=0
    for _,images,y in parts:
        if images.dtype != np.uint8 or images.shape!=(len(y),64,64,64):
            raise ValueError("Unexpected official NoduleMNIST image encoding")
        for k in range(0,len(y),32):
            part=torch.from_numpy(images[k:k+32]).to("cuda",dtype=torch.float32)/127.5-1
            bank[i:i+len(part),0]=part
            i+=len(part)
    return dict(status="staged",md5=digest,source="https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py",
                classes=["benign","malignant"],splits={s:len(y) for s,_,y in parts},
                preprocessing="Native 64-cubed uint8 / 127.5 - 1; no HU metadata",
                evaluation="Official train split for fixed linear probe, official test split for scoring"), (bank, labels, split)


def run():
    start=time.monotonic()
    models=list(candidates())
    missing={name:str(path) for name,_,path,_ in models if not path.is_file()}
    if "Official_CRM" in missing:
        raise FileNotFoundError(OFFICIAL)
    files,train,val=patient_split()
    records,kits,truth,valid=kits_bank()
    thorax,chest=chest_bank(files,train,val)
    nodule,nodule_inputs=nodule_bank()
    prompt_info={"prompts":[dict(category=c,text=t) for c,t in e0_scores.PROMPTS]}
    all_prompts=[p for _,p in e0_scores.PROMPTS]+list(PAIRS)+list(NODULE_PAIRS)
    torch.set_num_threads(6)
    text,_=embeddings(all_prompts)
    torch.set_num_threads(2)
    k=len(e0_scores.PROMPTS)
    chest_text=text[k:k+len(PAIRS)]
    head=SemanticHead(torch.device("cuda")).eval()
    report={"status":"running","available_models":[n for n,*_ in models if n not in missing],"missing":missing,
            "kits":{"fold":0,"train_patients":391,"val_patients":98,"val_crops":311,
                    "frozen_crop_manifest":str(BASE/"stage2/E0/STAGE2_E0.json")},
            "thorax":thorax, "nodulemnist3d":nodule,"prompts":all_prompts,"models":{}}
    write_json(OUT/"vlm.progress.json",report)
    net=None
    previous=None
    for name,arm,path,depth in models:
        if name in missing:
            continue
        if previous != (arm,path):
            del net
            gc.collect()
            net=checkpoint(arm,path)
            previous=(arm,path)
        a,p=encode_bank(net,arm,depth,head,kits,8)
        if name=="Official_CRM":
            ref_a,ref_p=normalized(a[valid]),normalized(p[valid])
        x,cohort=e0_scores._inputs(a,records)
        if not cohort["official_split_checked"]:
            raise ValueError("The official KiTS23 patient split could not be verified")
        with threadpool_limits(1):
            result={"source":str(path),"depth":depth,
                    "cos_attn":float((normalized(a[valid])*ref_a).sum(1).mean()),
                    "cos_proj":float((normalized(p[valid])*ref_p).sum(1).mean()),
                    "zero_shot":e0_scores._zero_shot(x,records,text[:k],prompt_info,cohort),
                    "clinical":clinical(x,records,truth)}
            if result["zero_shot"]["status"]!="complete":
                raise ValueError(f"Incomplete E0 scoring for {name}")
            if chest is not None:
                ca,_=encode_bank(net,arm,depth,head,chest,4)
                rows=thorax["pairs"]
                cy=np.array([r["label"] for r in rows])
                tr=np.array([r["case"] in train for r in rows])
                result["thorax"]=binary_eval(ca,cy,tr,~tr,chest_text,PAIRS)
                sim=normalized(ca) @ normalized(chest_text).T
                diff=sim[:,::2]-sim[:,1::2]
                result["thorax"]["all_pairs_zero_shot"]={PAIRS[2*i]:binary_metrics(cy,diff[:,i]) for i in range(3)}
                result["thorax"]["all_pairs_zero_shot"]["mean_prompt_score"]=binary_metrics(cy,diff.mean(1))
            else:
                result["thorax"]={"status":"unavailable","reason":"No admissible lung pairs"}
            if nodule_inputs is not None:
                nb,ny,ns=nodule_inputs
                na,_=encode_bank(net,arm,depth,head,nb,32)
                result["nodulemnist3d"]=binary_eval(na,ny,ns=="train",ns=="test",text[-2:],NODULE_PAIRS)
        report["models"][name]=result
        report["wall_s"]=time.monotonic()-start
        write_json(OUT/"vlm.progress.json",report)
        print(f"Completed {name} in {report['wall_s']:.1f}s cumulative",flush=True)
    report["status"]="complete"
    write_json(OUT/"vlm.json",report)
