"""Preregistered CT-RATE short-prompt classification, findings retrieval and nested patient CV."""
import argparse
import gc
import inspect
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import threading
import unicodedata

import numpy as np
import torch
from safetensors import SafetensorError, safe_open
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from ctrate_prepare import BASE, CACHE, CLASS_EXCLUDED, ROOT, digest, read, sha_file, store

PROJECT = Path("/home/root123/ddw/primus-baseline")
LOOP = PROJECT/"experiments/loop-v2"
for _path in (LOOP/"stage3_iter2",LOOP/"stage3_clean",LOOP/"stage2",LOOP/"stage1",LOOP/"infra",LOOP,PROJECT):
    if str(_path) not in sys.path:
        sys.path.append(str(_path))
ASSETS = BASE/"colipri_official_assets"
WEIGHTS = BASE.parent/"weights/model.safetensors"
E2_CHECKPOINT = BASE/"stage3-iter2/Wave3/E2_V2_150ep.pt"
V3_DIR = ROOT/"stage1_v3"
FEATURES = ROOT/"ctrate_features"
BERT_REV = "5157bdba1437a3aed316dacb1a5b68edf96b9902"
DEPTHS = {"Official_CRM":(16,), "Pruned_S2":(8,), "StageI_S2a_v2":(8,), "StageI_v2_Clean":(8,12,16),
          "S2a_v3_aligned":(8,), "StageI_v3":(8,12,16), "SegTuned_E2_V2_150ep":(16,)}
CANDIDATES = (.01,.1,1.,10.)


def wordpiece(text,vocab):
    txt=unicodedata.normalize("NFKD",text.lower())
    words=[]
    buf=[]
    def flush():
        if buf:
            words.append("".join(buf))
            buf.clear()
    for char in txt:
        cat=unicodedata.category(char)
        if cat=="Mn" or char in ("\x00","\ufffd") or (cat.startswith("C") and not char.isspace()):
            continue
        if char.isspace():
            flush()
        elif cat[0] in ("P","S") or 0x4e00 <= ord(char) <= 0x9fff:
            flush()
            words.append(char)
        else:
            buf.append(char)
    flush()
    ids=[vocab["[CLS]"]]
    for word in words:
        parts=[]
        start=0
        while start<len(word) and len(word)<=100:
            for end in range(len(word),start,-1):
                tok=("" if start==0 else "##")+word[start:end]
                if tok in vocab:
                    parts.append(vocab[tok])
                    start=end
                    break
            else:
                break
        ids.extend(parts if start==len(word) else [vocab["[UNK]"]])
        if len(ids)>=511:
            break
    ids=ids[:511]+[vocab["[SEP]"]]
    return ids+[vocab["[PAD]"]]*(512-len(ids))


class ReportEncoder:
    """Frozen revision's masked BERT followed by its unmasked full-sequence AttentionPool1D."""
    def __init__(self,device):
        self.device=torch.device(device)
        cfg=read(ASSETS/"config.json")
        self.eps=cfg["layer_norm_eps"]
        self.vocab={w:i for i,w in enumerate((ASSETS/"vocab.txt").read_text().splitlines())}
        assert len(self.vocab)==30522 and (ASSETS/"BERT_REVISION").read_text().strip()==BERT_REV
        with safe_open(str(WEIGHTS),framework="pt",device="cpu") as src:
            self.params={k.removeprefix("text_encoder."):src.get_tensor(k).to(self.device)
                         for k in src.keys() if k.startswith("text_encoder.")}
            self.temperature=float(src.get_tensor("softmax_temperature").item())
        if len(self.params)!=201 or not self.temperature>0:
            raise ValueError("Official frozen text checkpoint differs")
        self.pool=nn.MultiheadAttention(768,12,batch_first=True,device=self.device).eval()
        self.pool.load_state_dict({k.removeprefix("pooler.attn."):v for k,v in self.params.items() if k.startswith("pooler.attn.")},strict=True)

    def linear(self,x,name):
        return F.linear(x,self.params[name+".weight"],self.params[name+".bias"])

    def norm(self,x,name):
        return F.layer_norm(x,(768,),self.params[name+".weight"],self.params[name+".bias"],self.eps)

    @torch.inference_mode()
    def encode(self,texts,batch=16):
        vectors=[]
        for start in range(0,len(texts),batch):
            ids=torch.tensor([wordpiece(t,self.vocab) for t in texts[start:start+batch]],device=self.device)
            mask=ids.ne(self.vocab["[PAD]"])
            e="backbone.embeddings."
            x=F.embedding(ids,self.params[e+"word_embeddings.weight"])
            x+=self.params[e+"token_type_embeddings.weight"][0]
            x+=self.params[e+"position_embeddings.weight"][:ids.shape[1]]
            x=self.norm(x,e+"LayerNorm")
            for i in range(12):
                prefix=f"backbone.encoder.layer.{i}."
                q,k,v=[self.linear(x,prefix+"attention.self."+k).view(len(ids),512,12,64).transpose(1,2) for k in ("query","key","value")]
                attention=F.scaled_dot_product_attention(q,k,v,attn_mask=mask[:,None,None,:]).transpose(1,2).reshape_as(x)
                x=self.norm(x+self.linear(attention,prefix+"attention.output.dense"),prefix+"attention.output.LayerNorm")
                x=self.norm(x+self.linear(F.gelu(self.linear(x,prefix+"intermediate.dense")),prefix+"output.dense"),prefix+"output.LayerNorm")
            fused=self.pool(x.mean(1,keepdim=True),x,x,need_weights=False)[0][:,0]
            vectors.append(F.normalize(fused.float(),dim=1).cpu().numpy())
        return np.concatenate(vectors)


def prompts(classes):
    official=[s for c in classes for s in (f"no {c.lower()} present",f"{c.lower()} present")]
    period=[s for c in classes for s in (f"No {c.lower()}.",f"{c}.")]
    return {"short":official,"period":period}


def probabilities(image,text,temperature):
    logit=(image.astype(np.float64)@text.astype(np.float64).T).reshape(len(image),-1,2)/temperature
    p=np.exp(logit-logit.max(axis=2,keepdims=True))
    return (p/p.sum(axis=2,keepdims=True))[:,:,1]


def metrics(y,p,classes):
    if y.shape!=p.shape or not np.isfinite(p).all():
        raise ValueError("Invalid predictions")
    per={}
    for i,c in enumerate(classes):
        if len(np.unique(y[:,i]))!=2:
            raise ValueError(f"Unevaluable label in registered cohort: {c}")
        per[c]={"auroc":float(roc_auc_score(y[:,i],p[:,i])),
                "auprc":float(average_precision_score(y[:,i],p[:,i])),"positives":int(y[:,i].sum()),"n":len(y)}
    out={}
    for size,subset in [(18,classes),(16,[c for c in classes if c.lower() not in CLASS_EXCLUDED])]:
        out[str(size)]={"macro_auroc":float(np.mean([per[c]["auroc"] for c in subset])),
                        "macro_auprc":float(np.mean([per[c]["auprc"] for c in subset]))}
    return {**out,"per_abnormality":per}


def source_for(name):
    if name in ("Official_CRM","Pruned_S2"):
        return WEIGHTS
    if name=="StageI_S2a_v2":
        return BASE/"stage2/S2a/aligned.safetensors"
    if name=="StageI_v2_Clean":
        return BASE/"stage3-clean/E2_Clean/aligned.safetensors"
    if name=="SegTuned_E2_V2_150ep":
        return E2_CHECKPOINT
    return V3_DIR/(name+".safetensors")


def image_model(name,device):
    from align import SemanticHead
    from classify_iter2 import make_model
    if name in ("StageI_v3","S2a_v3_aligned"):
        from stage1_v3_model import load_v3_encoder
        encoder=load_v3_encoder(name,device).eval().requires_grad_(False)
        return lambda x: encoder.tokens(x,None), SemanticHead(torch.device(device)).eval()
    if name=="SegTuned_E2_V2_150ep":
        from e1_models import official
        from models_iter2 import ElasticLoopV2
        encoder=ElasticLoopV2(official())
        loaded=torch.load(E2_CHECKPOINT,map_location="cpu",weights_only=True,mmap=True)
        if loaded["steps"]!=18750 or loaded["arm"]!="E2_V2":
            raise ValueError("Expected the frozen 150ep E2 model")
        encoder.load_state_dict(loaded["model"],strict=True)
        encoder=encoder.to(device).eval().requires_grad_(False)
        return lambda x:{16:encoder.encode(x,16)}, SemanticHead(torch.device(device)).eval()
    target={"StageI_S2a_v2":"StageI_S2a_aligned"}.get(name,name)
    model=make_model(target,device).eval().requires_grad_(False)
    return model.tokens,model.head


@torch.inference_mode()
def image_features(name,rows,device,axis="RAS",batch=4,model_pair=None,timing=None):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    encode,pool=image_model(name,device) if model_pair is None else model_pair
    measured=[]
    all_features={d:[] for d in DEPTHS[name]}
    for start in range(0,len(rows),batch):
        items=[np.load(CACHE/r["cache"],allow_pickle=False,mmap_mode="r") for r in rows[start:start+batch]]
        x=torch.from_numpy(np.stack(items)).unsqueeze(1).to(device=device,dtype=torch.bfloat16)
        if axis=="SAR":
            x=x.transpose(2,4).contiguous()
        elif axis!="RAS":
            raise ValueError(axis)
        if timing is not None:
            before=torch.cuda.Event(enable_timing=True)
            after=torch.cuda.Event(enable_timing=True)
            before.record()
        with torch.autocast("cuda",dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            encoded=encode(x)
            if set(encoded)!=set(DEPTHS[name]):
                raise ValueError(f"Wrong depths returned by {name}")
            for d,z in encoded.items():
                if z.shape[1:]!=(24**3,864):
                    raise ValueError(f"Expected 24³ 3D rotary positions at 192³ input: {z.shape}")
                attn,_=pool(z)
                all_features[d].append(F.normalize(attn.float(),dim=1).cpu().numpy())
        if timing is not None:
            after.record()
            measured.append((before,after))
    if timing is not None:
        torch.cuda.synchronize(device)
        timing["gpu_forward_and_pooled_copy_s"]=sum(start.elapsed_time(end) for start,end in measured)/1000
    return {d:np.concatenate(v) for d,v in all_features.items()}


def text_provenance(model):
    return {"checkpoint":str(WEIGHTS),"temperature":model.temperature,"bert_revision":BERT_REV,
            "checkpoint_text_tensors":201,"max_length":512,"padding":"max_length",
            "tokenizer":"NFKD-cased-to-lower, Mn accent stripping, Unicode whitespace/punctuation/symbol WordPiece",
            "padding_pool":"Frozen COLIPRI 5c067a5e: padded BERT keys masked; all final hidden states contribute equally to query mean and are passed to K/V",
            "wheel_difference":"The separately staged later wheel forwards attention_mask to text pooling; the frozen checkpoint-era implementation is used.",
            "checkpoint_era_pool_sha256":sha_file(ASSETS/"pooling.py"),"checkpoint_era_text_sha256":sha_file(ASSETS/"model_text.py"),
            "newer_wheel_pool_sha256":sha_file(ASSETS/"wheel_src/colipri/pooling.py"),"vocab_sha256":sha_file(ASSETS/"vocab.txt")}


def smoke(device):
    t0=time.monotonic()
    manifest=read(ROOT/"ctrate_smoke_inputs.json")
    lock=read(ROOT/"ctrate_smoke_lock.json")
    rows=manifest["rows"]
    if (len(rows)!=64 or [r["volume"] for r in rows]!=lock["acquisitions"] or len({r["patient_id"] for r in rows})!=64 or
            manifest["acquisition_list_sha256"]!=lock["acquisition_list_sha256"] or lock["axis_order"]!="RAS" or lock["threshold"]!=.73):
        raise ValueError("Smoke acquisition/axis/threshold lock changed")
    classes=manifest["classes"]
    labels=np.array([r["labels"] for r in rows])
    textmodel=ReportEncoder(device)
    bank={name:textmodel.encode(p) for name,p in prompts(classes).items()}
    provenance=text_provenance(textmodel)
    temperature=textmodel.temperature
    del textmodel
    results={}
    timings={}
    model_pair=image_model("Official_CRM",device)
    for axis in ("RAS","SAR"):
        timings[axis]={}
        begin=time.monotonic()
        vectors=image_features("Official_CRM",rows,device,axis,model_pair=model_pair,timing=timings[axis])[16]
        timings[axis]["wall_s"]=time.monotonic()-begin
        results[axis]={k:metrics(labels,probabilities(vectors,v,temperature),classes) for k,v in bank.items()}
    auroc=results["RAS"]["short"]["16"]["macro_auroc"]
    passed=auroc>=.73
    payload={"status":"complete" if passed else "failed","passed":passed,"n_volumes":64,"n_patients":64,"model":"Official_CRM",
             "axis_order":"RAS","axis_policy":"Official TorchIO image.data spatial order fixed before scoring; reverse-axis SAR is diagnostic only",
             "threshold":.73,"macro_auroc_16":auroc,"acquisition_list_sha256":lock["acquisition_list_sha256"],
             "acquisitions":lock["acquisitions"],"positive_counts":lock["positive_counts"],"classes":classes,
             "primary_RAS":results["RAS"],"alternate_SAR":results["SAR"],"prompt_pairs":prompts(classes),
             "text_provenance":provenance,"source_revision":manifest["revision"],"source_rows_sha256":manifest["source_manifest_sha256"],
             "device":str(device),"gpu_name":torch.cuda.get_device_name(device),"axis_timings":timings,
             "image_precision":"BF16 autocast with flash SDPA; normalized pooled features and text scoring converted to Float32/Float64",
             "checkpoint_sha256":sha_file(WEIGHTS),"wall_s":time.monotonic()-t0}
    store(ROOT/"ctrate_smoke.json",payload)
    return passed


def normalize(x):
    norms=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms<=0):
        raise ValueError("Invalid pooled features")
    return x/norms


def save_archive(path,arrays):
    temp=path.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez(f,**arrays)
    temp.replace(path)


def feature_bank(name,rows,device):
    FEATURES.mkdir(exist_ok=True)
    archive=FEATURES/(name+".npz")
    receipt=FEATURES/(name+".json")
    source=source_for(name)
    files=[LOOP/"stage3_iter2/classify_iter2.py",LOOP/"stage3_clean/clean_models.py",LOOP/"stage1/align.py",
           LOOP/"stage2/e1_models.py",LOOP/"stage1/phase_model.py",LOOP/"stage0_symbasis.py",
           PROJECT/"experiments/relaxed-init/screen.py"]
    if name=="SegTuned_E2_V2_150ep":
        files.append(LOOP/"stage3_iter2/models_iter2.py")
    if name in ("StageI_v3","S2a_v3_aligned"):
        files.append(Path(__file__).parent/"stage1_v3_model.py")
    identity={"source":str(source),"source_sha256":sha_file(source),"model":name,
              "cache_sha256_sequence":digest([r["cache_sha256"] for r in rows]),"depths":list(DEPTHS[name]),
              "torch_version":torch.__version__,"feature_method_sha256":digest([inspect.getsource(f) for f in (source_for,image_model,image_features)]),
              "code_sha256":{f.name:sha_file(f) for f in files}}
    meta=read(receipt) if receipt.exists() else {}
    if archive.exists() and meta.get("identity")==identity and sha_file(archive)==meta.get("archive_sha256"):
        with np.load(archive,allow_pickle=False) as bank:
            values={d:bank[str(d)] for d in DEPTHS[name]}
        if any(x.shape!=(len(rows),768) or not np.isfinite(x).all() for x in values.values()):
            raise ValueError(f"Invalid cached {name} features")
        return values,meta
    start=time.monotonic()
    values=image_features(name,rows,device)
    save_archive(archive,{str(d):x for d,x in values.items()})
    meta={"identity":identity,"archive_sha256":sha_file(archive),"wall_s":time.monotonic()-start}
    store(receipt,meta)
    return values,meta


def stratified_folds(y,g,k,seed):
    groups,inv=np.unique(g,return_inverse=True)
    feats=np.zeros((len(groups),y.shape[1]*2+2))
    np.add.at(feats[:,:y.shape[1]],inv,y)
    np.add.at(feats[:,y.shape[1]:2*y.shape[1]],inv,1-y)
    np.add.at(feats[:,-2],inv,1)
    feats[:,-1]=1
    total=feats.sum(0)
    scale=np.maximum(total/k,1.)
    rarity=(feats[:,:y.shape[1]]/np.maximum(total[:y.shape[1]],1.)).sum(1)
    rng=np.random.default_rng(seed)
    order=np.lexsort((rng.random(len(groups)),-rarity))
    load=np.zeros((k,feats.shape[1]))
    assignment=np.full(len(groups),-1,int)
    for i in order:
        vec=feats[i]/scale
        costs=(2*load*vec+vec*vec).sum(axis=1)
        best=np.flatnonzero(np.isclose(costs,costs.min(),rtol=0,atol=1e-12))
        fold=int(rng.choice(best))
        assignment[i]=fold
        load[fold]+=vec
    row_assignment=assignment[inv]
    for fold in range(k):
        held=row_assignment==fold
        if not held.any() or set(g[held])&set(g[~held]):
            raise ValueError("Patient leakage or empty fold")
    return row_assignment


def fit_scores(train_x,train_y,held_x,c,start=None):
    from scipy.optimize import minimize
    from scipy.special import expit
    n,width=train_x.shape
    labels=train_y.shape[1]
    def objective(theta):
        theta=theta.reshape(width+1,labels)
        w,b=theta[:-1],theta[-1]
        z=train_x@w+b
        error=expit(z)-train_y
        loss=(np.logaddexp(0,z)-train_y*z).sum()/n+(w*w).sum()/(2*c*n)
        gradient=np.vstack((train_x.T@error/n+w/(c*n), error.mean(0)))
        return loss,gradient.ravel()
    init=np.zeros((width+1)*labels) if start is None else start
    result=minimize(objective,init,jac=True,method="L-BFGS-B",options={"maxiter":350,"gtol":1e-4,"ftol":1e-8,"maxcor":8})
    if not np.isfinite(result.fun) or (not result.success and result.status!=1):
        raise ValueError(f"Logistic probes failed: {result.message}")
    w=result.x.reshape(width+1,labels)
    return expit(held_x@w[:-1]+w[-1]),result.x, bool(result.success)


def nested_probes(x,y,g,classes,outer,inner):
    from sklearn.preprocessing import StandardScaler
    def work(fold):
        tr=np.flatnonzero(outer!=fold)
        te=np.flatnonzero(outer==fold)
        inner_folds=inner[fold]
        val_scores={c:[] for c in CANDIDATES}
        convergence=[]
        for j in range(5):
            ii=tr[inner_folds!=j]
            vv=tr[inner_folds==j]
            if set(g[ii]) & (set(g[vv])|set(g[te])) or set(g[vv])&set(g[te]):
                raise ValueError("Nested LP inner/outer leakage")
            scale=StandardScaler().fit(x[ii])
            a,b=scale.transform(x[ii]),scale.transform(x[vv])
            warm=None
            for c in CANDIDATES:
                pred,warm,success=fit_scores(a,y[ii],b,c,warm)
                val_scores[c].append(float(roc_auc_score(y[vv],pred,average="macro")))
                convergence.append(success)
        means={c:float(np.mean(scores)) for c,scores in val_scores.items()}
        c=max(CANDIDATES,key=lambda c:(means[c],-c))
        scale=StandardScaler().fit(x[tr])
        pred,_,success=fit_scores(scale.transform(x[tr]),y[tr],scale.transform(x[te]),c)
        return te,pred,{"outer_fold":fold,"train_patients":len(set(g[tr])),"test_patients":len(set(g[te])),
                        "selected_C":c,"inner_18class_auroc":means,
                        "converged_fits":sum(convergence)+int(success),"total_fits":len(convergence)+1}
    x=np.asarray(x,dtype=np.float64)
    oof=np.empty(y.shape,dtype=float)
    summary=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for te,pred,detail in pool.map(work,range(5)):
            oof[te]=pred
            summary.append(detail)
    return {"status":"complete","metrics":metrics(y,oof,classes),"folds":summary,
            "selection":"one shared C maximizing inner-fold mean 18-class macro AUROC, ties choose smaller C; all 18 binary L2 problems have independent weights and unpenalized intercepts",
            "standardization":"fit only on the current training patients; predictions pooled across five outer test folds"}


def rank_metrics(ranks):
    return {"R@1":float(np.mean(ranks<=1)),"R@5":float(np.mean(ranks<=5)),"R@10":float(np.mean(ranks<=10)),
            "median_rank":float(np.median(ranks)),"mean_rank":float(np.mean(ranks))}


def paired_ranks(sim):
    n=len(sim)
    if sim.shape!=(n,n):
        raise ValueError("Retrieval query/gallery protocol mismatch")
    reference=np.diag(sim)[:,None]
    return (1+(sim>reference).sum(1)+((sim==reference)&(np.arange(n)[None,:]<np.arange(n)[:,None])).sum(1)).astype(np.int32)


def retrieval(image,report,findings,ct_ids,report_ids):
    i2t=image[ct_ids]@report[ct_ids].T
    t2i=report[report_ids]@image[report_ids].T
    ir,tr=paired_ranks(i2t),paired_ranks(t2i)
    # Sensitivity for duplicate findings: the best-ranked exact textual equivalent is also correct.
    txt=np.asarray(findings,dtype=object)[ct_ids]
    _,first,inv=np.unique(txt,return_index=True,return_inverse=True)
    earliest=first[inv]
    gt=i2t[np.arange(len(ir)),earliest][:,None]
    equiv=1+(i2t>gt).sum(1)+((i2t==gt)&(np.arange(len(ir))[None,:]<earliest[:,None])).sum(1)
    return {"ct_to_report":dict(n=len(ir),**rank_metrics(ir)),
            "report_to_ct":dict(n=len(tr),**rank_metrics(tr)),
            "ct_to_report_any_identical_findings_sensitivity":rank_metrics(equiv)}, {"ct_to_report":ir,"report_to_ct":tr}


def retrieval_plan(rows,indices,trim=False):
    images=np.asarray(indices,dtype=np.int64)
    label_by_text={}
    labels=[]
    representatives=[]
    patient_sets=[]
    pair_names=[]
    for index in images:
        row=rows[index]
        key=row["findings"].strip() if trim else row["findings"]
        if key not in label_by_text:
            label_by_text[key]=len(representatives)
            representatives.append(index)
            patient_sets.append(set())
            pair_names.append([])
        label=label_by_text[key]
        labels.append(label)
        patient_sets[label].add(row["patient_id"])
        pair_names[label].append(row["volume"])
    summary={"n_images":len(images),"n_unique_findings":len(representatives),
             "image_order_sha256":digest([rows[i]["volume"] for i in images]),
             "positive_image_sets_sha256":digest(pair_names),
             "cross_patient_report_queries":sum(len(g)>1 for g in patient_sets),
             "max_distinct_patients_per_report":max(map(len,patient_sets)),
             "report_identity":"outer-whitespace-trimmed Findings_EN" if trim else "verbatim Findings_EN (no strip)",
             "image_to_text_gallery_size":len(representatives),"text_to_image_gallery_size":len(images)}
    return images,np.array(representatives,dtype=np.int64),np.array(labels),patient_sets,summary


def author_retrieval(image,text,plan,temperature):
    from sklearn.metrics.pairwise import cosine_similarity
    images,unique,labels,_,_=plan
    sim=cosine_similarity(image[images]/temperature,text[unique]/temperature)
    # The public author implementation uses NumPy's ascending default argsort for image queries,
    # and reverses that same argsort for text queries. Preserve ties as well as positive multiplicity.
    def positions(order):
        pos=np.empty_like(order)
        np.put_along_axis(pos,order,np.broadcast_to(np.arange(order.shape[1]),order.shape),axis=1)
        return pos
    i2t=len(unique)-positions(np.argsort(sim,axis=1))[np.arange(len(images)),labels]
    # A distinct report may have more than one correct acquisition in the complete image gallery.
    ranks_by_report=positions(np.argsort(sim.T,axis=1)[:,::-1])+1
    t2i=np.full(len(unique),len(images)+1,dtype=int)
    np.minimum.at(t2i,labels,ranks_by_report[labels,np.arange(len(images))])
    if np.any(t2i>len(images)):
        raise ValueError("Unmatched text query in public author evaluation")
    return {"ct_to_report":dict(n=len(i2t),gallery_n=len(unique),**rank_metrics(i2t)),
            "report_to_ct":dict(n=len(t2i),gallery_n=len(images),**rank_metrics(t2i))}, {"ct_to_report":i2t,"report_to_ct":t2i}


def report_patient_weights(image_groups,patient_sets):
    patients=np.unique(image_groups)
    counts=cluster_weights(patients)
    index={p:i for i,p in enumerate(patients)}
    # A unique-text query has total weight one. If several patients have that text, split its
    # influence equally among distinct patients before applying the paired patient bootstrap.
    return np.column_stack([counts[:,[index[p] for p in sorted(g)]].mean(1) for g in patient_sets])


def cluster_weights(groups,seed=17):
    unique,inverse=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(seed)
    counts=rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=1000)
    return counts[:,inverse].astype(np.int16)


def weighted_metric_draws(labels,pred,weights,classes):
    out=np.empty((len(weights),len(classes),2),dtype=float)
    for c in range(len(classes)):
        # Group tied scores exactly to match sklearn's half-credit AUROC and average precision.
        order=np.argsort(-pred[:,c],kind="stable")
        score=pred[order,c]
        starts=np.r_[0,np.flatnonzero(np.diff(score)!=0)+1]
        y=labels[order,c]
        for b in range(0,len(weights),40):
            ww=weights[b:b+40,order].astype(float)
            pos=np.add.reduceat(ww*y,starts,axis=1)
            neg=np.add.reduceat(ww*(1-y),starts,axis=1)
            tp,fp=np.cumsum(pos,axis=1),np.cumsum(neg,axis=1)
            P,N=tp[:,-1],fp[:,-1]
            with np.errstate(divide="ignore",invalid="ignore"):
                out[b:b+len(ww),c,0]=(pos*(N[:,None]-fp+.5*neg)).sum(1)/(P*N)
                precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0)
                out[b:b+len(ww),c,1]=(pos*precision).sum(1)/P
    mask=np.array([c.lower() not in CLASS_EXCLUDED for c in classes])
    return {"16":out[:,mask].mean(axis=1),"18":out.mean(axis=1),"per_abnormality":out}


def ci(draws,point):
    good=draws[np.isfinite(draws)]
    if not len(good):
        raise ValueError("No valid cluster bootstrap replicates")
    return {"point":float(point),"ci95":[float(v) for v in np.percentile(good,[2.5,97.5])],"valid_resamples":len(good)}


def rank_draws(rank,weights):
    denom=weights.sum(1)
    vals={f"R@{k}":(weights@(rank<=k).astype(float))/denom for k in (1,5,10)}
    vals["mean_rank"]=(weights@rank.astype(float))/denom
    order=np.argsort(rank,kind="stable")
    cumulative=np.cumsum(weights[:,order],axis=1)
    half=denom[:,None]/2
    left=np.argmax(cumulative>=half,axis=1)
    right=np.argmax(cumulative>half,axis=1)
    vals["median_rank"]=(rank[order[left]]+rank[order[right]])/2
    return vals


def replay_original_smoke(rows,classes,full_probabilities,gate,prepared,checkpoint_sha):
    """Audit the previously released smoke metrics using only already-computed full-cohort probabilities."""
    ids=gate["acquisitions"]
    versions=[gate["acquisition_list_sha256"],prepared["acquisition_list_sha256"],digest(ids)]
    if (len(ids)!=64 or len(set(ids))!=64 or list(classes)!=gate["classes"] or len(set(versions))!=1 or
            checkpoint_sha!=gate["checkpoint_sha256"] or prepared["axis_order"]!="RAS" or gate["axis_order"]!="RAS"):
        raise ValueError("Historical smoke source, axis, class order, or acquisition lock changed")
    old=prepared["rows"]
    full_index={r["volume"]:i for i,r in enumerate(rows)}
    if [r["volume"] for r in old]!=ids or not set(ids)<=set(full_index):
        raise ValueError("Full cohort cannot reproduce the exact smoke acquisition order")
    indices=np.asarray([full_index[n] for n in ids])
    for orig,i in zip(old,indices):
        if any(orig[k]!=rows[i][k] for k in ("volume","patient_id","labels","source_sha256","cache_sha256")):
            raise ValueError(f"Smoke input identity or labels changed for {orig['volume']}")
    labels=np.array([rows[i]["labels"] for i in indices])
    replay=metrics(labels,full_probabilities[indices],classes)
    original=gate["primary_RAS"]["short"]
    target=[c for c in classes if c.lower() not in CLASS_EXCLUDED]
    if len(target)!=16:
        raise ValueError("Wrong historical 16-class panel")
    def compare(a,b):
        return {"original":float(a),"full_cohort_replay":float(b),"delta_replay_minus_original":float(b-a)}
    values={}
    for c in target:
        a,b=original["per_abnormality"][c],replay["per_abnormality"][c]
        if (a["positives"],a["n"])!=(b["positives"],b["n"]):
            raise ValueError(f"Historical smoke denominator differs: {c}")
        values[c]={"n":b["n"],"positives":b["positives"],"auroc":compare(a["auroc"],b["auroc"]),
                   "auprc":compare(a["auprc"],b["auprc"])}
    deltas=np.array([v["auroc"]["delta_replay_minus_original"] for v in values.values()])
    return {"status":"complete","model":"Official_CRM_L16","axis_order":"RAS","prompts":"registered short pairs",
            "probability_source":"64 indexed rows of the existing full unfiltered Official_CRM short-prompt matrix",
            "additional_gpu_forwards":0,"n_acquisitions":64,"n_patients":len({r["patient_id"] for r in old}),
            "registered_acquisition_order_sha256":versions[0],"ordered_full_row_indices":indices.tolist(),
            "public_source_and_cached_tensor_fingerprints_match":True,"patients_and_labels_match":True,
            "checkpoint_sha256":checkpoint_sha,"original_fixed_threshold":gate["threshold"],
            "selection_or_threshold_refit":False,"original_gate_decision":gate["passed"],
            "per_abnormality":values,"macro_auroc_16":compare(original["16"]["macro_auroc"],replay["16"]["macro_auroc"]),
            "macro_auprc_16":compare(original["16"]["macro_auprc"],replay["16"]["macro_auprc"]),
            "all_16_aurocs_exactly_equal":bool(np.all(deltas==0)),"maximum_absolute_per_abnormality_auroc_delta":float(np.abs(deltas).max())}


V3_ARMS = ("S2a_v3_aligned", "StageI_v3")
PARTIAL_RESULT = "CTRATE_PARTIAL_MISSING_ALIGNED_PAIR.json"


def missing_pair_evidence():
    """Allow the seven-row branch only after alignment closed without a matched final pair."""
    queue=read(ROOT/"queue_status.json")
    align=queue["jobs"]["align"]
    if align["status"] not in {"failed","timed_out","blocked","skipped"}:
        raise RuntimeError(f"The seven-row fallback requires a terminal unsuccessful alignment; saw {align['status']}")
    receipt_path=ROOT/"StageI_v3_pair.json"
    receipt=read(receipt_path) if receipt_path.is_file() else {}
    if receipt.get("status")=="complete":
        raise RuntimeError("A completed paired-alignment receipt exists; verify and run the eleven-row entry")
    finals={}
    for arm in V3_ARMS:
        path=V3_DIR/(arm+".safetensors")
        item={"canonical_path":str(path),"exists":path.is_file(),"valid_1000_step_metadata":False}
        if path.is_file():
            item["sha256"]=sha_file(path)
            try:
                with safe_open(str(path),framework="pt",device="cpu") as content:
                    meta=content.metadata() or {}
                item.update(arm=meta.get("arm"),steps=meta.get("steps"),teacher_targets_sha256=meta.get("teacher_targets_sha256"),
                            valid_1000_step_metadata=meta.get("arm")==arm and meta.get("steps")=="1000")
            except SafetensorError as exc:
                item["invalid_safetensors"]=str(exc)
        finals[arm]=item
    if all(v["valid_1000_step_metadata"] for v in finals.values()):
        raise RuntimeError("Both 1,000-step canonical checkpoints exist; resolve the final paired receipt before selecting an entry")
    return {"alignment_queue_status":align["status"],"alignment_attempt":align.get("attempt"),"queue_reason":align.get("reason",align.get("error")),
            "pair_receipt_status":receipt.get("status"),"last_reported_optimizer_step":receipt.get("optimizer_step"),
            "target_optimizer_steps_per_arm":1000,"pair_receipt_sha256":sha_file(receipt_path) if receipt else None,
            "canonical_checkpoints":finals,"restart_or_intermediate_checkpoint_used":False}


def set_official_reproduction(comp,manifest,ct_idx,report_idx):
    official=comp["model_rows"]["Official_CRM_L16"]
    bands={"auroc16":(official["prompt_scores"]["short"]["16"]["macro_auroc"],.7981,.015),
           "auroc18":(official["prompt_scores"]["short"]["18"]["macro_auroc"],.7853,.015),
           "report_to_ct_R10":(official["retrieval"]["report_to_ct"]["R@10"],.4601,.020),
           "ct_to_report_R10":(official["retrieval"]["ct_to_report"]["R@10"],.4010,.020)}
    comp["official_reproduction"]={key:{"observed":v,"paper":p,"tolerance":tol,"within_tolerance":abs(v-p)<=tol} for key,(v,p,tol) in bands.items()}
    counts_match=(len(ct_idx),len(report_idx))==(1551,1493)
    comp["official_reproduction"].update(paper_retrieval_cohort_counts_match=counts_match,
                  published_head_exclusion_list_found=bool(manifest["exclusions"]["public_file_search"]["matches"]),
                  all_four_metric_bands_pass=all(abs(v-p)<=tol for v,p,tol in bands.values()))
    bandpass=comp["official_reproduction"]["all_four_metric_bands_pass"]
    listed=comp["official_reproduction"]["published_head_exclusion_list_found"]
    comp["official_reproduction"]["certification"]=(
        "OUTSIDE_REGISTERED_BANDS" if not bandpass else
        "PAPER_COHORT_COUNT_MISMATCH" if not counts_match else
        "BANDS_MET_COHORT_IDENTITY_UNVERIFIED" if not listed else "BANDS_MET_NATIVE_RECONSTRUCTION_UNVERIFIED")


def full_metrics(device,missing_pair=None):
    started=time.monotonic()
    gate=read(ROOT/"ctrate_smoke.json")
    manifest=read(ROOT/"ctrate_manifest.json")
    if (gate["status"]!="complete" or not gate["passed"] or gate["axis_order"]!="RAS" or gate["macro_auroc_16"]<.73 or
            manifest["status"]!="complete" or manifest["n_volumes"]!=1564 or manifest["smoke_acquisition_list_sha256"]!=gate["acquisition_list_sha256"]):
        raise ValueError("CT-RATE evaluation prerequisites are incomplete")
    classes,rows=manifest["classes"],manifest["rows"]
    name_to_index={r["volume"]:i for i,r in enumerate(rows)}
    all_y=np.array([r["labels"] for r in rows])
    all_groups=np.array([r["patient_id"] for r in rows])
    findings=[r["findings"] for r in rows]
    chest=manifest["chest_filtered"]
    ct_idx=np.array([name_to_index[n] for n in chest["ct_to_report"]])
    primary=retrieval_plan(rows,ct_idx)
    plans={"chest_strip_multimatch":retrieval_plan(rows,ct_idx,trim=True),
           "unfiltered_exact_multimatch":retrieval_plan(rows,np.arange(len(rows))),
           "unfiltered_strip_multimatch":retrieval_plan(rows,np.arange(len(rows)),trim=True)}
    report_idx=primary[1]
    if [rows[i]["volume"] for i in plans["chest_strip_multimatch"][1]]!=chest["report_to_ct"]:
        raise ValueError("Registered trimmed Findings sensitivity changed")
    y,groups=all_y[ct_idx],all_groups[ct_idx]
    outer=stratified_folds(y,groups,5,17)
    inner={f:stratified_folds(y[outer!=f],groups[outer!=f],5,17000+f) for f in range(5)}
    pool=ReportEncoder(device)
    paired=prompts(classes)
    prompt_vec={k:pool.encode(v) for k,v in paired.items()}
    originals=list(dict.fromkeys(findings))
    text_vectors=pool.encode(originals)
    mapping=dict(zip(originals,text_vectors))
    report_vec=np.asarray([mapping[t] for t in findings])
    temperature=pool.temperature
    text_info=text_provenance(pool)
    del pool
    gc.collect()
    comp={"status":"running","model_rows":{},"seed":17,"classes":classes,"prompt_pairs":paired,"text":text_info,
          "acquisitions":len(rows),"patients":len(set(all_groups)),"report_field":"Findings_EN",
          "staged_report_label_source":{"file":str(BASE/"ct_rate_val/radgenome_meta/ct_rate_test_data.csv"),
                  "sha256":sha_file(BASE/"ct_rate_val/radgenome_meta/ct_rate_test_data.csv"),
                  "fields":"Supplied CT-RATE evaluation CSV, 18 binary abnormality columns; raw Findings_EN for retrieval."},
          "image_source_protocol":{"repository":"RadGenome/RadGenome-ChestCT","revision":manifest["revision"],
                  "native_reconstruction_columns_verified":False,"original_native_CT_bytes_verified":False,
                  "available_selection":"One published reconstruction numbered 1 per acquisition. Original alternatives and the original Columns-based selection are unavailable in the public derivative.",
                  "preprocessed_source":"RadGenome already converted to physical HU, cropped and resampled to 1×1×3 mm in LPS before writing identity-header NIfTI. Subsequent 2 mm RAS geometry is fixed."},
          "manifests":{k:{a:b for a,b in manifest[k].items() if not isinstance(b,list)} for k in ("chest_filtered","unfiltered")},
          "protocol_manifests":{("preclarification_trimmed_report_inventory" if k=="D5_retrieval" else k):v for k,v in manifest.get("locked_evaluation_manifests",{}).items()},
          "author_exact_rectangular_manifest":{"ct_volume_names":[rows[i]["volume"] for i in primary[0]],
             "unique_report_representative_volumes":[rows[i]["volume"] for i in primary[1]],"ct_to_unique_report":primary[2].tolist(),
             "positive_image_sets_sha256":primary[4]["positive_image_sets_sha256"]},
          "manifest_sha256":sha_file(ROOT/"ctrate_manifest.json"),"source_revision":manifest["revision"],"exclusion_provenance":manifest["exclusions"],
          "validation_protocol":"Chest-filtered fixed cohort primary, unfiltered fixed cohort classification sensitivity",
          "retrieval_protocol":{"primary":"All available chest-filtered acquisitions vs all unique verbatim Findings_EN, following Microsoft author code. CT→report has one correct text; report→CT uses best rank among all corresponding acquisitions. Cosine and NumPy default argsort match the public evaluator.",
             "primary_gallery":primary[4],"sensitivity_galleries":{k:v[4] for k,v in plans.items()},
             "preregistered_representative_gallery":"Separate pre-clarification sensitivity: CT→all report instances; trim-key report→one CT per unique Findings.",
             "gist_representative_gallery":"Standalone diagnostic pre-filters one acquisition per exact report in both directions, unlike author rectangular protocol.",
             "author_discussion":"https://huggingface.co/microsoft/colipri/discussions/6",
             "published_exclusion_file":"https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/blob/main/dataset/metadata/no_chest_valid.txt",
             "published_exclusion_access":"Unauthenticated 403; the authorized public RadGenome derivative has no corresponding metadata list.",
             "standalone_gist":"https://gist.github.com/simon-ging/18720ce09be4943d738264b40ad8d839",
             "gist_revision":"011e041d2eb3e25f6c5c6e011a8386629462533c","gist_only_asset":"colipri_retrieval_ctrate.py (12560 bytes); reads exclusion and reconstruction CSV externally; supplies no cohort ID list.",
             "benchmark_reference":"The author suspected historical orientation differences; the preregistered RAS input and paper bands stay locked."},
          "smoke_receipt_sha256":sha_file(ROOT/"ctrate_smoke.json"),
          "official_train_fixed_to_valid_fixed_lp":{"status":"UNMEASURED_TRAIN_SPLIT_NOT_STAGED"},
          "nested_cv_protocol":{"n_outer_folds":5,"n_inner_folds":5,"C":CANDIDATES,"patient_grouping":True,
             "outer_test_patients":[sorted(set(groups[outer==f])) for f in range(5)],
             "inner_assignment_sha256":{f:digest(inner[f].tolist()) for f in range(5)}}}
    partial=missing_pair is not None
    plan={name:depths for name,depths in DEPTHS.items() if not partial or name not in V3_ARMS}
    expected_rows=[f"{name}_L{d}" for name,depths in plan.items() for d in depths]
    progress=ROOT/("ctrate_eval_partial_progress.json" if partial else "ctrate_eval_progress.json")
    if partial:
        comp.update(evaluation_scope="partial_missing_aligned_pair",registered_rows=11,
                    missing_rows=[f"{arm}_L{depth}" for arm in V3_ARMS for depth in DEPTHS[arm]],
                    missing_pair_evidence=missing_pair)
    scores,ranks,trim_ranks={},{},{}
    pending={}
    with ThreadPoolExecutor(max_workers=1) as cpu_pool:
        for name,depths in plan.items():
            features,provenance=feature_bank(name,rows,device)
            for depth in depths:
                key=f"{name}_L{depth}"
                feat=normalize(features[depth])
                pred={k:probabilities(feat,v,temperature) for k,v in prompt_vec.items()}
                if key=="Official_CRM_L16":
                    old_inputs=read(ROOT/"ctrate_smoke_inputs.json")
                    replay=replay_original_smoke(rows,classes,pred["short"],gate,old_inputs,provenance["identity"]["source_sha256"])
                    replay["original_result_sha256"]=comp["smoke_receipt_sha256"]
                    replay["original_prepared_inputs_sha256"]=sha_file(ROOT/"ctrate_smoke_inputs.json")
                    matching=[]
                    for receipt_path in sorted((ROOT/"receipts").glob("smoke-*.json")):
                        receipt=read(receipt_path)
                        if receipt.get("output_sha256")==comp["smoke_receipt_sha256"]:
                            matching.append({"attempt":receipt["attempt"],"original_entry_sha256":receipt["entry_sha256"]})
                    replay["matched_historical_worker_receipts"]=matching
                    comp["official_64_replay_from_full_scores"]=replay
                result={k:metrics(y,pp[ct_idx],classes) for k,pp in pred.items()}
                ret,rank=author_retrieval(feat,report_vec,primary,temperature)
                sensitivity={}
                for key2,plan in plans.items():
                    other,other_ranks=author_retrieval(feat,report_vec,plan,temperature)
                    sensitivity[key2]=other
                    if key2=="chest_strip_multimatch":
                        trim_ranks[key]=other_ranks
                registered,_=retrieval(feat,report_vec,[t.strip() for t in findings],ct_idx,plans["chest_strip_multimatch"][1])
                sensitivity["preregistered_chest_trim_representative_gallery"]=registered
                gist_plan=retrieval_plan(rows,primary[1])
                sensitivity["gist_style_one_chest_image_per_exact_report"]=author_retrieval(feat,report_vec,gist_plan,temperature)[0]
                comp["model_rows"][key]={"prompt_scores":result,"unfiltered_scores":{k:metrics(all_y,pp,classes) for k,pp in pred.items()},
                                         "retrieval":ret,"retrieval_sensitivities":sensitivity,"features":provenance,
                                         "exploratory_valid_patient_stratified_5fold_cv_lp":{"status":"running"}}
                pending[key]=cpu_pool.submit(nested_probes,feat[ct_idx],y,groups,classes,outer,inner)
                for ready in [k for k,v in pending.items() if v.done()]:
                    comp["model_rows"][ready]["exploratory_valid_patient_stratified_5fold_cv_lp"]=pending.pop(ready).result()
                ranks[key]=rank
                scores[key]={k:p[ct_idx] for k,p in pred.items()}
                store(progress,comp)
                print(f"completed CT-RATE {key}",flush=True)
        for key,future in pending.items():
            comp["model_rows"][key]["exploratory_valid_patient_stratified_5fold_cv_lp"]=future.result()
            store(progress,comp)
    if list(comp["model_rows"])!=expected_rows or len(expected_rows)!=(7 if partial else 11):
        raise RuntimeError("Missing or unexpected registered model-exit rows")
    set_official_reproduction(comp,manifest,ct_idx,report_idx)
    if partial:
        unavailable={"status":"UNMEASURED_MISSING_ALIGNED_PAIR","comparisons":{}}
        comp.update(status="partial_missing_aligned_pair",execution_status="complete",measured_rows=7,
                    matched_v3_inference=False,paired_patient_bootstrap=unavailable,
                    decision_gates={"status":unavailable["status"]},wall_s=time.monotonic()-started)
        return comp
    keys=("StageI_v3_L16","S2a_v3_aligned_L8","Official_CRM_L16","StageI_v3_L12","StageI_v3_L8")
    cw=cluster_weights(groups)
    ret_weights={"ct_to_report":cw,"report_to_ct":report_patient_weights(groups,primary[3])}
    trim_weights={"ct_to_report":cw,"report_to_ct":report_patient_weights(groups,plans["chest_strip_multimatch"][3])}
    boot={a:{s:weighted_metric_draws(y,scores[a][s],cw,classes) for s in paired} for a in keys}
    rb={a:{direction:rank_draws(ranks[a][direction],ret_weights[direction]) for direction in ret_weights} for a in keys}
    trim_rb={a:{d:rank_draws(trim_ranks[a][d],ww) for d,ww in trim_weights.items()} for a in keys}
    comparisons={}
    for a,b in ((keys[0],keys[1]),(keys[0],keys[2]),(keys[0],keys[3]),(keys[3],keys[4])):
        A,B=comp["model_rows"][a],comp["model_rows"][b]
        classification={}
        for s in paired:
            classification[s]={}
            for size in ("16","18"):
                dd=boot[a][s][size]-boot[b][s][size]
                classification[s][size]={m:ci(dd[:,j],A["prompt_scores"][s][size][m]-B["prompt_scores"][s][size][m])
                                         for j,m in enumerate(("macro_auroc","macro_auprc"))}
            individual=boot[a][s]["per_abnormality"]-boot[b][s]["per_abnormality"]
            classification[s]["per_abnormality"]={label:{
                m:ci(individual[:,j,k],A["prompt_scores"][s]["per_abnormality"][label][m]-B["prompt_scores"][s]["per_abnormality"][label][m])
                for k,m in enumerate(("auroc","auprc"))} for j,label in enumerate(classes)}
        retrieval_ci={d:{m:ci(rb[a][d][m]-rb[b][d][m],A["retrieval"][d][m]-B["retrieval"][d][m]) for m in rb[a][d]} for d in ret_weights}
        a_trim=A["retrieval_sensitivities"]["chest_strip_multimatch"]
        b_trim=B["retrieval_sensitivities"]["chest_strip_multimatch"]
        trim_ci={d:ci(trim_rb[a][d]["R@10"]-trim_rb[b][d]["R@10"],a_trim[d]["R@10"]-b_trim[d]["R@10"]) for d in trim_weights}
        comparisons[a+" minus "+b]={"classification":classification,"retrieval":retrieval_ci,"strip_sensitivity_paired_R10":trim_ci}
    comp["paired_patient_bootstrap"]={"B":1000,"seed":17,"interval":"paired 2.5/97.5 percentiles, patient clusters with replacement",
        "retrieval_scope":"Fixed candidate gallery; acquisition queries receive their patient multiplicity, and each distinct text query is fractionally owned by all distinct patients with that exact text. The same patient bootstrap weights are paired across models.","comparisons":comparisons}
    gates={}
    for a,b,lower in ((keys[0],keys[1],-.01),(keys[0],keys[2],-.025)):
        comparison=comparisons[a+" minus "+b]
        check=comparison["classification"]["short"]["18"]["macro_auroc"]
        gates[a+" vs "+b]={"delta_18class_auroc":check,"margin":lower,"point_pass":check["point"]>=lower,
                            "lower_CI_pass":check["ci95"][0]>=lower,
                            "retrieval_R10":{d:{"delta":z["R@10"],"margin":-.03,"point_pass":z["R@10"]["point"]>=-.03,
                                               "lower_CI_pass":z["R@10"]["ci95"][0]>=-.03} for d,z in comparison["retrieval"].items()}}
    z=[comp["model_rows"][name]["prompt_scores"]["short"]["18"]["macro_auroc"] for name in (keys[4],keys[3],keys[0])]
    gates["18class_exit_monotonicity"]={"L8_L12_L16":z,"pass":z[2]>=z[1]>z[0]}
    additional={}
    for size in ("16","18"):
        for m in ("macro_auroc","macro_auprc"):
            series=[comp["model_rows"][n]["prompt_scores"]["short"][size][m] for n in (keys[4],keys[3],keys[0])]
            additional[f"{size}_{m}"]={"L8_L12_L16":series,"monotone":series[2]>=series[1]>series[0]}
    for direction in ret_weights:
        series=[comp["model_rows"][n]["retrieval"][direction]["R@10"] for n in (keys[4],keys[3],keys[0])]
        additional[direction+"_R@10"]={"L8_L12_L16":series,"monotone":series[2]>=series[1]>series[0]}
    gates["exit_metric_series"]=additional
    comp.update(status="complete",measured_rows=11,decision_gates=gates,wall_s=time.monotonic()-started)
    return comp


def full(device,partial_missing_aligned_pair=False):
    from run_reaudit_queue import snapshot
    from reaudit_runtime import utc
    evidence=missing_pair_evidence() if partial_missing_aligned_pair else None
    physical=int(os.environ["REAUDIT_PHYSICAL_GPU"])
    pgid=os.getpgrp()
    stop=threading.Event()
    samples,errors=[],[]
    trace=ROOT/"telemetry"/f"ctrate_eval_internal_{os.getpid()}.json"
    trace.parent.mkdir(exist_ok=True,parents=True)
    def probe():
        try:
            samples.append(snapshot(physical,pgid))
        except Exception as exc:
            errors.append({"utc":utc(),"exception":repr(exc)})
    def observe():
        while not stop.wait(2):
            probe()
    probe()
    observer=threading.Thread(target=observe,name="ct-rate-hardware",daemon=True)
    observer.start()
    try:
        result=full_metrics(device,evidence)
    finally:
        stop.set()
        observer.join()
        probe()
        store(trace,{"physical_gpu":physical,"pgid":pgid,"nominal_interval_s":2,"samples":samples,"errors":errors})
    other=sorted({pid for sample in samples for pid in sample["other_compute_pids"]})
    clean=bool(samples and not errors and not other)
    result.update(hardware={"physical_gpu":physical,"uuid":samples[0]["uuid"] if samples else None,
                  "exclusive_hardware":clean,"sample_count":len(samples),"other_compute_pids":other,"errors":errors,
                  "trace":str(trace),"trace_sha256":sha_file(trace)},
                  exclusive_hardware=clean,other_compute_pids=other,
                  speed_gate_status="NOT_A_TIMING_EXPERIMENT" if clean else "NOT_CERTIFIED_NON_EXCLUSIVE",
                  speed_claim="none; wall times are execution accounting only")
    store(ROOT/(PARTIAL_RESULT if partial_missing_aligned_pair else "CTRATE_OFFICIAL_BENCHMARK.json"),result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--smoke-only",action="store_true")
    group.add_argument("--partial-missing-aligned-pair",action="store_true",help="Seven fixed rows after terminal incomplete 1,000-step alignment")
    args=parser.parse_args()
    from reaudit_runtime import bootstrap
    bootstrap()
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("The governor must admit exactly one physical GPU")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    with threadpool_limits(1):
        if args.smoke_only:
            if not smoke(torch.device("cuda:0")):
                raise SystemExit(2)
        else:
            full(torch.device("cuda:0"),args.partial_missing_aligned_pair)
