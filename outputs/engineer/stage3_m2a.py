"""CPU-only scoring of the locked Stage-2 cache using COLIPRI's text tower."""
import hashlib
import json
import os
from pathlib import Path
import sys
import unicodedata

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path("/data2/primus-baseline/loop-v2")
ASSETS = BASE / "colipri_official_assets"
E0 = BASE / "stage2/E0"
STAGE = Path("/home/root123/ddw/primus-baseline/experiments/loop-v2/stage2")
sys.path.insert(0, str(STAGE))
import e0_scores as scores
import e0_data as data


def wordpiece(sentence, vocab):
    # All locked E0 prompts are English ASCII. Enforce the supported domain.
    assert sentence.isascii()
    basic = "".join(" " + ch + " " if unicodedata.category(ch).startswith("P")
                    or (not ch.isalnum() and not ch.isspace()) else ch
                    for ch in sentence.lower()).split()
    pieces = ["[CLS]"]
    for word in basic:
        parts = []
        offset = 0
        while offset < len(word) and len(word) <= 100:
            for end in range(len(word), offset, -1):
                token = ("##" if offset else "") + word[offset:end]
                if token in vocab:
                    parts.append(token)
                    offset = end
                    break
            else:
                break
        pieces.extend(parts if offset == len(word) else ["[UNK]"])
    return [vocab[token] for token in pieces[:510] + ["[SEP]"]]


@torch.inference_mode()
def embeddings():
    words = (ASSETS / "vocab.txt").read_text().splitlines()
    vocab = dict(zip(words, range(len(words))))
    cfg = json.loads((ASSETS / "config.json").read_text())
    assert len(vocab) == cfg["vocab_size"] == 30522
    assert (ASSETS / "BERT_REVISION").read_text().strip() == "5157bdba1437a3aed316dacb1a5b68edf96b9902"
    rows = [wordpiece(text, vocab) for _, text in scores.PROMPTS]
    ids = torch.tensor([r + [vocab["[PAD]"]] * (512-len(r)) for r in rows])
    mask = ids.ne(vocab["[PAD]"])
    with safe_open(str(scores.WEIGHTS), framework="pt", device="cpu") as src:
        state = {key.removeprefix("text_encoder."): src.get_tensor(key) for key in src.keys()
                 if key.startswith("text_encoder.")}
    assert len(state) == 201
    def linear(x, prefix):
        return F.linear(x, state.pop(prefix + ".weight"), state.pop(prefix + ".bias"))
    def norm(x, prefix):
        return F.layer_norm(x, (768,), state.pop(prefix + ".weight"),
                            state.pop(prefix + ".bias"), cfg["layer_norm_eps"])
    def embed(name, idx):
        return F.embedding(idx, state.pop("backbone.embeddings." + name + "_embeddings.weight"))
    x = embed("word", ids) + embed("token_type", torch.zeros_like(ids)) + embed("position", torch.arange(512))
    x = norm(x, "backbone.embeddings.LayerNorm")
    for i in range(12):
        prefix = f"backbone.encoder.layer.{i}."
        q,k,v = [linear(x, prefix + "attention.self." + n).reshape(len(rows),512,12,64).transpose(1,2)
                 for n in ("query","key","value")]
        attention = F.scaled_dot_product_attention(q,k,v,attn_mask=mask[:,None,None,:])
        out = attention.transpose(1,2).reshape_as(x)
        x = norm(x + linear(out, prefix+"attention.output.dense"), prefix+"attention.output.LayerNorm")
        hidden = F.gelu(linear(x, prefix+"intermediate.dense"))
        x = norm(x + linear(hidden,prefix+"output.dense"),prefix+"output.LayerNorm")
    pool = torch.nn.MultiheadAttention(768,12,batch_first=True).eval()
    pool.load_state_dict({k.removeprefix("pooler.attn."):state.pop(k) for k in list(state)
                          if k.startswith("pooler.attn.")}, strict=True)
    assert not state
    pooled, _ = pool(x.mean(1,keepdim=True),x,x)
    return F.normalize(pooled.squeeze(1),dim=1).numpy(),rows


def clinical(x, records, truth):
    out = {}
    for task in scores.TASKS:
        samples = {}
        for split in ("train","val"):
            rows = [(i,r["case"],truth[r["case"]][task]) for i,r in enumerate(records)
                    if r["category"]=="tumor" and r["split"]==split and truth[r["case"]][task] is not None]
            indices, cases, labels = zip(*rows)
            samples[split] = (x[list(indices)].astype("float64"), np.array(labels), cases)
        train,y,train_ids = samples["train"]
        val,t,val_ids = samples["val"]
        assert set(train_ids).isdisjoint(val_ids)
        clf = make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=1000,random_state=17))
        clf.fit(train,y)
        p = clf.predict_proba(val)[:,1]
        out[task] = dict(train_n=len(y),val_n=len(t),val_positive=int(t.sum()),
            auroc=float(roc_auc_score(t,p)),balanced_accuracy=float(balanced_accuracy_score(t,p>=.5)),
            val_cases=list(val_ids),probability=p.tolist())
    return out


def main():
    torch.set_num_threads(6)
    e0 = json.loads((E0/"STAGE2_E0.json").read_text())
    records = e0["crop_manifest"]
    patients = {r["case"] for r in records}
    clinical_rows = {v["case_id"]:v for v in json.loads(data.CLINICAL.read_text())}
    truth = {}
    for case in patients:
        with np.load(data.INDEX/(case+".npz"),allow_pickle=False) as bank:
            truth[case] = data.clinical_labels(clinical_rows[case],bank["voxel_counts"])
    assert sum(r["split"]=="val" for r in records)==311
    assert len({r["case"] for r in records if r["split"]=="val" and r["category"]=="tumor"})==98
    text,ids = embeddings()
    info = dict(prompts=[dict(category=c,text=t) for c,t in scores.PROMPTS],input_ids_before_padding=ids,
                length=512,backbone_mask="padding keys excluded",pool="mean query, all 512 hidden states",
                text_keys=201,colipri_revision=e0["foundation"]["revision"],
                bert_revision=(ASSETS/"BERT_REVISION").read_text().strip(),
                asset_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in ASSETS.iterdir() if f.is_file()})
    result = dict(text=info,models={},cohort_counts=e0["cohort_counts"])
    for name,model in e0["models"].items():
        x,cohort = scores._inputs(np.load(model["tensor_cache"],allow_pickle=False),records)
        assert cohort["official_split_checked"] and cohort["n_train_patients"]==391 and cohort["n_val_patients"]==98
        zero=scores._zero_shot(x,records,text,info,cohort)
        assert zero["status"]=="complete"
        result["models"][name]=dict(zero_shot=zero,clinical=clinical(x,records,truth))
    dest=BASE/"stage3/R004/STAGE2_E0_TEXT_UNLOCKED.json"
    with dest.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print("R004 complete:",dest,flush=True)

if __name__=="__main__":
    main()
