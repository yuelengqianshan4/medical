"""Verified pure-Python WordPiece and frozen COLIPRI BERT/AttentionPool scoring."""
import json
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import e0_scores as scores
from transfer_data import BASE

ASSETS = BASE / "colipri_official_assets"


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
def embeddings(prompts):
    words = (ASSETS / "vocab.txt").read_text().splitlines()
    vocab = dict(zip(words, range(len(words))))
    cfg = json.loads((ASSETS / "config.json").read_text())
    assert len(vocab) == cfg["vocab_size"] == 30522
    assert (ASSETS / "BERT_REVISION").read_text().strip() == "5157bdba1437a3aed316dacb1a5b68edf96b9902"
    rows = [wordpiece(text, vocab) for text in prompts]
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
