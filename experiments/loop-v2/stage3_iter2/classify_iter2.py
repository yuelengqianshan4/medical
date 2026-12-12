"""Locked KiTS/thoracic transfer and MedMNIST 3D lung nodule classification."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import signal
import time

from iter2_runtime import ROOT, DATA, atomic_json, bootstrap, file_sha, utc

if __name__ == "__main__":
    bootstrap()

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

DATASET = DATA / "loop-v2/datasets/nodulemnist3d.npz"
PARTS = {"train":1158, "val":165, "test":310}
ARMS = ("Official_CRM", "Pruned_S2", "StageI_S2a_aligned", "StageI_v2_Clean")


def load_nodules(path=DATASET):
    data = {}
    with np.load(path, allow_pickle=False) as archive:
        for split, count in PARTS.items():
            x = archive[f"{split}_images"]
            y = archive[f"{split}_labels"].reshape(-1)
            if x.dtype != np.uint8 or x.shape != (count,28,28,28):
                raise ValueError(f"Unexpected {split} image encoding or shape {x.shape}")
            if y.shape != (count,) or set(np.unique(y)) != {0,1}:
                raise ValueError(f"Unexpected binary labels for {split}")
            data[split] = torch.from_numpy(x), torch.from_numpy(y).float()
    return data


def prepare(raw, device):
    x = raw.to(device=device, dtype=torch.float32).unsqueeze(1)
    x = x.div_(127.5).sub_(1)
    return F.interpolate(x, size=(64,64,64), mode="trilinear", align_corners=False)


def probe_scores(features, labels, candidates=(.01,.1,1.,10.,100.)):
    def fit(c):
        estimator = LogisticRegression(C=c, solver="liblinear", max_iter=1000, random_state=17)
        return make_pipeline(StandardScaler(), estimator).fit(features["train"], labels["train"])
    trials = {}
    best_auc = -1.
    for c in candidates:
        model = fit(c)
        val_prob = model.predict_proba(features["val"])[:,1]
        auc = float(roc_auc_score(labels["val"], val_prob))
        trials[str(c)] = auc
        if auc > best_auc:
            best_c, best_model, best_auc = c, model, auc
    y = labels["test"]
    prob = best_model.predict_proba(features["test"])[:,1]
    return {"selected_C":best_c, "validation_auroc_by_C":trials, "validation_auroc":best_auc,
            "test_auroc":float(roc_auc_score(y, prob)), "test_acc":float(accuracy_score(y,prob>=.5)),
            "test_balanced_acc":float(balanced_accuracy_score(y,prob>=.5)), "test_n":len(y)}


def pooled_pair(model, tokens):
    if tokens.shape[1:] != (512,864):
        raise ValueError(f"Unexpected 64-cubed token grid: {tokens.shape}")
    attn = model.pool(tokens)
    if attn.shape != (len(tokens),768):
        raise ValueError(f"Unexpected attention-pool dimension: {attn.shape}")
    return attn, tokens.mean(dim=1)


@torch.inference_mode()
def run_b1(data, device):
    results = {}
    labels = {s:y.numpy() for s,(_,y) in data.items()}
    batch = 32
    for name in ARMS:
        model = make_model(name, device).eval()
        output = {}
        with torch.autocast(device.type, dtype=torch.bfloat16):
            sample = prepare(data["val"][0][:batch], device)
            for depth in model.depths:
                timings = []
                for repeat in range(4):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    pooled_pair(model,model.tokens(sample, depth=depth)[depth])
                    end.record()
                    end.synchronize()
                    if repeat:
                        timings.append(start.elapsed_time(end)/len(sample))
                output[depth] = {"fixed_depth_features_ms_per_case":float(np.median(timings)),
                                 "latency_batch":batch, "latency_repeats":3}
            features = {d:{"attention_768":{}, "mean_864":{}} for d in model.depths}
            start = time.monotonic()
            for split,(raw,_) in data.items():
                collected = {d:[[],[]] for d in model.depths}
                for images in raw.split(batch):
                    encoded = model.tokens(prepare(images, device))
                    for d,tokens in encoded.items():
                        for dest, tensor in zip(collected[d], pooled_pair(model,tokens)):
                            dest.append(tensor.float().cpu())
                for d,(attn, mean) in collected.items():
                    features[d]["attention_768"][split] = torch.cat(attn).numpy()
                    features[d]["mean_864"][split] = torch.cat(mean).numpy()
            wall = time.monotonic()-start
        with threadpool_limits(1):
            for d, banks in features.items():
                output[d]["probes"] = {key:probe_scores(parts,labels) for key,parts in banks.items()}
        results[name] = {"source":str(model.source), "all_splits_extraction_wall_s":wall, "exits":output}
        del model, encoded, tokens, tensor
    return results


_CLASS_LOOP = Path("/home/root123/ddw/primus-baseline/experiments/loop-v2")
_CLASS_BASE = Path("/data2/primus-baseline/loop-v2")
for _folder in (_CLASS_LOOP, _CLASS_LOOP/"stage1", _CLASS_LOOP/"stage2", _CLASS_LOOP/"stage3_clean", _CLASS_LOOP/"infra"):
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))


class ClassificationEncoder(nn.Module):
    def __init__(self, name, device):
        super().__init__()
        import e1_models
        import clean_models
        from align import SemanticHead
        from safetensors.torch import load_file
        self.name = name
        if name == "StageI_v2_Clean":
            self.depths = (8, 12, 16)
            self.encoder = clean_models.build_clean(bridges=False)
            self.source = _CLASS_BASE/"stage3-clean/E2_Clean/aligned.safetensors"
            self.encoder.load_state_dict(load_file(str(self.source)), strict=True)
        else:
            arm = {"Official_CRM": "S0", "Pruned_S2": "S2", "StageI_S2a_aligned": "S2a"}[name]
            self.depths = (16,) if arm == "S0" else (8,)
            self.encoder = e1_models.build(arm, "cpu", initialization=False)
            self.source = e1_models.foundation.WEIGHTS
            if arm == "S2a":
                self.source = _CLASS_BASE/"stage2/S2a/aligned.safetensors"
                e1_models._load_encoder(self.encoder, arm, self.source, arm)
        self.head = copy.deepcopy(SemanticHead(torch.device("cpu"))).eval()
        self._route_rope = None
        self.to(device).eval()

    def prefix(self, x):
        state, self._route_rope, _ = self.encoder.prefix(x)
        if self._route_rope.ndim > 2 and self._route_rope.size(0) != 1:
            raise ValueError("Routed classification expects a batch-independent rotary table")
        return state

    def advance(self, state, phase):
        if phase not in (2, 3):
            raise ValueError(f"Unknown continuation phase {phase}")
        return self.encoder.cycle(state, self._route_rope, phase - 1)

    def exit(self, state, phase):
        if phase not in (1, 2, 3):
            raise ValueError(f"Unknown exit phase {phase}")
        return self.encoder.exit_tokens(state, self._route_rope)

    def tokens(self, x, depth=None):
        if depth is not None and depth not in self.depths:
            raise ValueError(f"Invalid depth {depth} for {self.name}")
        if self.name != "StageI_v2_Clean":
            from clean_models import positioned
            tower = self.encoder.net
            state, rope, _ = positioned(tower.eva, tower.down_projection(x))
            for block in tower.eva.blocks:
                state = block(state, rope=rope)
            return {self.depths[0]: tower.eva.norm(state)}
        state = self.prefix(x)
        exits = {}
        for phase, current in enumerate(self.depths, start=1):
            if phase > 1:
                state = self.advance(state, phase)
            if depth in (None, current):
                exits[current] = self.exit(state, phase)
            if depth == current:
                break
        return exits

    def pool(self, tokens):
        return self.head(tokens.to(self.head.projector.weight.dtype))[0]


def make_model(name, device):
    return ClassificationEncoder(name, device)


def _roi_fingerprint():
    import transfer_vlm as vlm
    import transfer_text
    import transfer_data
    paths = {vlm.__file__: "6a8ada487013ad8331d0a6c5613ce0e606d763eeeb01a4c6ee562ba7431bcdfe",
             transfer_data.__file__: "759c86b6a4b1ad8ce83e571961f93d5ae003d188c7810726642a3bc8fc01012f",
             transfer_text.__file__: "8a3da768e9d6c7a0f0bfc58b9f4b42c51d1ffe6949a75accb2721d262a22eedb",
             vlm.OUT/"vlm.json": "ff675beb521040eea41adcbcdfe3078786e74edcde30579479ba59afa2aa0bb2"}
    for path, expected in paths.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wave-2 result or protocol changed: {path}")
    prior = json.loads((vlm.OUT/"vlm.json").read_text())
    e0 = json.loads((vlm.BASE/"stage2/E0/STAGE2_E0.json").read_text())
    crop_sha = hashlib.sha256(json.dumps(e0["crop_manifest"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if prior["status"] != "complete" or crop_sha != "10b57b2abb478f573ca7a8a8cfde83b57bec47419ea27435529fc746dedf8430":
        raise ValueError("Locked KiTS23 crop protocol changed")
    clean_source = vlm.CLEAN/"E2_Clean/aligned.safetensors"
    align = json.loads((clean_source.parent/"align.json").read_text())
    if (align["checkpoint_sha256"] != "30cfe777ea1bf8dea7b7f960da07a8273287f55ab3fc83115c1e247e8fe0f3ee" or
            align["checkpoint"] != str(clean_source) or e0["foundation"]["file"] != str(vlm.OFFICIAL) or
            e0["foundation"]["revision"] != "5c067a5e8e188a45161a06a07714253c2cba38d2"):
        raise ValueError("Wave-2 checkpoint provenance changed")
    prompts = [p for _, p in vlm.e0_scores.PROMPTS] + list(vlm.PAIRS) + list(vlm.NODULE_PAIRS)
    if prompts != prior["prompts"]:
        raise ValueError("Wave-2 prompt bank changed")
    return prior, {"wave2_result_sha256": paths[vlm.OUT/"vlm.json"], "kits_crop_sha256": crop_sha,
                   "clean_aligned_sha256": align["checkpoint_sha256"], "official_revision": e0["foundation"]["revision"],
                   "protocol_file_sha256": {Path(k).name:v for k,v in paths.items() if str(k).endswith(".py")}}


def _roi_metrics(row):
    chest = row["thorax"]
    if (chest["linear_probe"]["n"] != 26 or chest["per_prompt"]["Lung tumor."]["n"] != 26 or
            chest["all_pairs_zero_shot"]["mean_prompt_score"]["n"] != 112):
        raise ValueError("Unmatched thoracic population")
    return {"depth":row["depth"], "source":row["source"], "cos_attn":row["cos_attn"], "cos_proj":row["cos_proj"],
            "thorax": {"val26_lung_tumor_zero_shot_auroc":chest["per_prompt"]["Lung tumor."]["auroc"],
                       "all112_three_prompt_mean_zero_shot_auroc":chest["all_pairs_zero_shot"]["mean_prompt_score"]["auroc"],
                       "val26_linear_probe_auroc":chest["linear_probe"]["auroc"]},
            "clinical":row["clinical"]}


def run_roi(device):
    import transfer_vlm as vlm
    from threadpoolctl import threadpool_limits
    if torch.device(device).type != "cuda":
        raise ValueError("The locked Wave-2 bank requires GPU evaluation")
    prior, provenance = _roi_fingerprint()
    files, train, val = vlm.patient_split()
    if set(train) & set(val):
        raise ValueError("Thoracic patient leakage")
    thorax, chest = vlm.chest_bank(files, train, val)
    if thorax != prior["thorax"] or chest is None:
        raise ValueError("Wave-2 paired thoracic crops or patient split changed")
    records, kits, truth, valid = vlm.kits_bank()
    head = vlm.SemanticHead(torch.device(device)).eval()
    official = make_model("Official_CRM",device).encoder.eval().requires_grad_(False)
    # Keep the original batch boundaries and shape, omitting only all-training batches.
    valid_batches = np.repeat([any(valid[i:i+8]) for i in range(0,len(records),8)], 8)[:len(records)]
    ref_a, ref_p = vlm.encode_bank(official,"S0",16,head,kits[torch.from_numpy(valid_batches).to(kits.device)],8)
    ref_a, ref_p = vlm.normalized(ref_a[valid[valid_batches]]), vlm.normalized(ref_p[valid[valid_batches]])
    del official
    aligned = make_model("StageI_S2a_aligned",device)
    net = aligned.encoder.eval().requires_grad_(False)
    attn, proj = vlm.encode_bank(net,"S2a",8,head,kits,8)
    del kits
    ca, _ = vlm.encode_bank(net,"S2a",8,head,chest,4)
    del chest
    x, cohort = vlm.e0_scores._inputs(attn,records)
    if not cohort["official_split_checked"]:
        raise ValueError("KiTS fold registry unavailable")
    with threadpool_limits(1):
        torch_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(6)
            all_text, _ = vlm.embeddings(prior["prompts"])
        finally:
            torch.set_num_threads(torch_threads)
        k = len(vlm.e0_scores.PROMPTS)
        texts = all_text[k:k+len(vlm.PAIRS)]
        rows = thorax["pairs"]
        cy = np.array([r["label"] for r in rows])
        tr = np.array([r["case"] in train for r in rows])
        va = np.array([r["case"] in val for r in rows])
        if not np.all(tr ^ va):
            raise ValueError("Thoracic fold assignment is not unique")
        thor = vlm.binary_eval(ca,cy,tr,va,texts,vlm.PAIRS)
        sims = vlm.normalized(ca) @ vlm.normalized(texts).T
        thor["all_pairs_zero_shot"] = {"mean_prompt_score":vlm.binary_metrics(cy,(sims[:,::2]-sims[:,1::2]).mean(1))}
        row = {"source":str(aligned.source),"depth":8, "thorax":thor, "clinical":vlm.clinical(x,records,truth),
               "cos_attn":float((vlm.normalized(attn[valid])*ref_a).sum(1).mean()),
               "cos_proj":float((vlm.normalized(proj[valid])*ref_p).sum(1).mean())}
    models = {"StageI_S2a_aligned_L8":_roi_metrics(row)}
    for name, key, depth, path in [("Official_CRM_L16","Official_CRM",16,vlm.OFFICIAL)] + [
            (f"StageI_v2_Clean_L{d}",f"Stage_I_v2_Clean_L{d}",d,vlm.CLEAN/"E2_Clean/aligned.safetensors") for d in (8,12,16)]:
        old = prior["models"][key]
        if old["depth"] != depth or old["source"] != str(path):
            raise ValueError(f"Unexpected historical model source: {key}")
        if any(old["clinical"][task]["val_cases"] != record["val_cases"] for task,record in row["clinical"].items()):
            raise ValueError(f"Unmatched clinical patient cohort: {key}")
        models[name] = {**_roi_metrics(old), "reused_from":str(vlm.OUT/"vlm.json"), "source_model_key":key}
    return {"status":"complete","models":models,"kits":prior["kits"],"thorax_train_cases":train,
            "thorax_val_cases":val, "provenance":provenance}


def _b2_plan(n):
    import hashlib
    import torch
    generator = torch.Generator(device="cpu").manual_seed(17)
    total = 300 * 32
    indices = torch.cat([torch.randperm(n, generator=generator) for _ in range((total+n-1)//n)])[:total]
    orientations = torch.randint(32, (total,), generator=generator)
    digest = hashlib.sha256(indices.numpy().tobytes() + orientations.numpy().tobytes()).hexdigest()
    base = torch.arange(28**3).reshape(28, 28, 28)
    planes = []
    for flags in range(8):
        axes = tuple(i for i in range(3) if flags & (1 << i))
        flipped = base.flip(axes) if axes else base
        for turns in range(4):
            planes.append(torch.rot90(flipped, turns, (-2, -1)).reshape(-1))
    return indices.reshape(300, 32), orientations.reshape(300, 32), torch.stack(planes), digest


def _b2_lrs(step):
    import math
    if step <= 60:
        return 1e-3, 0.
    # The first FT step has the head peak, the last reaches zero.
    cosine = .5 * (1 + math.cos(math.pi * (step - 61) / 239))
    return 5e-4 * cosine, 1e-4 * min(1., (step - 60) / 30.)


def _b2_score(head, tokens):
    return head(tokens.mean(dim=1)).flatten().float()


def _b2_scores(encoder, head, x, depth=None):
    return {d: _b2_score(head, tokens) for d, tokens in encoder.tokens(x, depth=depth).items()}


def _b2_confidence(logits):
    return logits.abs().sigmoid()


def _b2_compact(encoder, head, x, threshold):
    import torch
    state = encoder.prefix(x)
    active = torch.arange(len(x), device=x.device)
    scores = x.new_empty(len(x), dtype=torch.float32)
    exits = torch.empty(len(x), dtype=torch.long, device=x.device)
    for phase, depth in enumerate((8, 12, 16), 1):
        if phase > 1:
            state = encoder.advance(state, phase)
        logits = _b2_score(head, encoder.exit(state, phase))
        if phase == 3:
            scores.index_copy_(0, active, logits)
            exits.index_fill_(0, active, depth)
            break
        accepted = _b2_confidence(logits) >= threshold
        yes = accepted.nonzero(as_tuple=True)[0]
        no = (~accepted).nonzero(as_tuple=True)[0]
        dest = active.index_select(0, yes)
        scores.index_copy_(0, dest, logits.index_select(0, yes))
        exits.index_fill_(0, dest, depth)
        if not no.numel():
            break
        if no.numel() < active.numel():
            active = active.index_select(0, no)
            state = state.index_select(0, no)
    return scores, exits


def _b2_metrics(labels, logits):
    import numpy as np
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    scores = np.asarray(logits).reshape(-1)
    pred = scores >= 0
    return dict(n=int(len(y)), positives=int(y.sum()), auroc=float(roc_auc_score(y, scores)),
                acc=float((pred == y).mean()), balanced_acc=float(balanced_accuracy_score(y, pred)))


def _b2_choose_route(labels, scores):
    import numpy as np
    import torch
    from sklearn.metrics import roc_auc_score
    y = np.asarray(labels).reshape(-1)
    depths = np.asarray([8, 12, 16])
    stack = torch.stack([scores[int(d)] for d in depths]).cpu()
    confidence = _b2_confidence(stack[:2]).numpy()
    raw = stack.numpy()
    best = None
    for threshold in [i/100 for i in range(50, 101)] + [1.01]:
        selected = np.where(confidence[0] >= threshold, 0, np.where(confidence[1] >= threshold, 1, 2))
        candidate = (float(roc_auc_score(y, raw[selected, np.arange(len(y))])), -float(depths[selected].mean()))
        if best is None or candidate > best[0]:
            best = candidate, threshold, np.bincount(selected, minlength=3).tolist()
    (auc, negative_depth), threshold, counts = best
    return dict(threshold=threshold, val_auroc=auc, val_mean_depth=-negative_depth,
                val_exit_counts=dict(zip(("L8", "L12", "L16"), counts)),
                rule="max(p,1-p) >= threshold; one shared threshold; choose max validation AUROC then min mean depth",
                grid="0.50 through 1.00 by 0.01, plus 1.01 (always full depth)")


def _b2_eval(encoder, head, batches, device, depth=None, threshold=None, timed=False):
    import time
    import torch
    from contextlib import nullcontext
    def forward(x):
        if threshold is None:
            return _b2_scores(encoder, head, x, depth=depth), None
        logits, ids = _b2_compact(encoder, head, x, threshold)
        return {"routed": logits}, ids

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    encoder.eval()
    head.eval()
    with torch.inference_mode(), (torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()):
        if timed:
            forward(batches[0])
            sync()
        start = time.perf_counter()
        collected, routes = {}, []
        for batch in batches:
            scores, ids = forward(batch)
            for key, value in scores.items():
                collected.setdefault(key, []).append(value)
            if ids is not None:
                routes.append(ids)
        sync()
        elapsed = time.perf_counter() - start
    return {k: torch.cat(v).cpu() for k,v in collected.items()}, (torch.cat(routes).cpu() if routes else None), elapsed


def run_b2(data, device):
    import gc
    import time
    from contextlib import nullcontext
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    started = time.perf_counter()
    device = torch.device(device)
    raw_cpu, labels_cpu = data["train"]
    labels_cpu = labels_cpu.reshape(-1)
    if labels_cpu.numel() != len(raw_cpu) or not torch.all((labels_cpu == 0) | (labels_cpu == 1)):
        raise ValueError("Nodule training labels must be one binary label per volume")
    n, n_pos = len(labels_cpu), int(labels_cpu.sum())
    if not 0 < n_pos < n:
        raise ValueError("Both training classes required")
    negative_weight, positive_weight = n/(2*(n-n_pos)), n/(2*n_pos)
    ids, augment, maps, digest = _b2_plan(n)
    ids, augment, maps = (v.to(device) for v in (ids, augment, maps))
    raw, labels = raw_cpu.to(device), labels_cpu.to(device, dtype=torch.float32)
    heldout = {s: [prepare(x, device) for x in data[s][0].split(32)] for s in ("val","test")}
    y_val, y_test = (data[s][1].cpu().reshape(-1) for s in ("val","test"))
    report = dict(seed=17, steps=300, batch_size=32, train_examples=n, batch_and_augmentation_sha256=digest,
                  stream="Seeded concatenated random permutations; independent axis flips and uniform axial quarter-turn",
                  classifier="Single shared 864->1 linear head on mean tokens; logits >= 0 predict malignancy",
                  optimizer="AdamW, betas=(0.9,0.999), weight decay=0.01", negative_weight=negative_weight,
                  positive_weight=positive_weight, primary_checkpoint="Highest deepest-exit validation AUROC, earliest on ties",
                  head_lr="1e-3 steps 1..60, cosine from 5e-4 at step 61 to 0 at step 300",
                  encoder_lr="No encoder gradient through step 60; 1e-4*(step-60)/30 until 90, then 1e-4",
                  timing="Batch 32, one same-mode warmup batch, synchronized full 310-case forward with tail; excludes input prep and CPU scoring",
                  models={})
    attention = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if device.type == "cuda" else nullcontext()
    with attention:
        for name in ("Official_CRM", "StageI_S2a_aligned", "StageI_v2_Clean"):
            torch.manual_seed(17)
            encoder = make_model(name, device)
            depths = tuple(sorted(encoder.depths))
            deep = max(depths)
            if depths not in ((8,), (16,), (8, 12, 16)):
                raise ValueError(f"Unexpected B2 depths: {name} {depths}")
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(17)
                head = torch.nn.Linear(864, 1)
            head = head.to(device)
            encoder.encoder.requires_grad_(True)
            encoder.head.requires_grad_(False)
            params = [dict(params=head.parameters()), dict(params=encoder.encoder.parameters())]
            optimizer = torch.optim.AdamW(params, lr=0., weight_decay=.01, fused=(device.type=="cuda"))
            encoder.eval()
            history, best_auc, best = [], -1., None
            for step in range(1, 301):
                encoder.train(step > 60)
                head.train()
                head_lr, enc_lr = _b2_lrs(step)
                optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = head_lr, enc_lr
                indices = ids[step-1]
                flat = raw.index_select(0, indices).flatten(1)
                rotated = flat.gather(1, maps.index_select(0, augment[step-1])).view(-1,28,28,28)
                x = prepare(rotated, device)
                target = labels.index_select(0, indices)
                weights = negative_weight + target * (positive_weight - negative_weight)
                optimizer.zero_grad(set_to_none=True)
                with (torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()):
                    with (torch.no_grad() if step <= 60 else nullcontext()):
                        tokens = encoder.tokens(x)
                    logits = {d: _b2_score(head, t) for d,t in tokens.items()}
                    losses = {d: F.binary_cross_entropy_with_logits(z, target, weight=weights) for d,z in logits.items()}
                    loss = losses[deep] if len(depths) == 1 else (losses[16]+.25*losses[12]+.20*losses[8])/1.45
                loss.backward()
                optimizer.step()
                del x, tokens, logits, losses, loss
                if step % 60 == 0:
                    scores, _, _ = _b2_eval(encoder, head, heldout["val"], device)
                    vals = {f"L{d}": _b2_metrics(y_val, scores[d]) for d in depths}
                    history.append(dict(step=step, metrics=vals))
                    auc = vals[f"L{deep}"]["auroc"]
                    if auc > best_auc:
                        best_auc, best_step, best_val = auc, step, scores
                        best = [{k: t.detach().to("cpu",copy=True) for k,t in mod.state_dict().items()}
                                for mod in (encoder, head)]
            if best is None:
                raise RuntimeError(f"No finite validation checkpoint for {name}")
            del optimizer
            encoder.load_state_dict(best[0])
            head.load_state_dict(best[1])
            del best
            calibration = _b2_choose_route(y_val, best_val) if len(depths)>1 else None
            result = dict(best_step=best_step, best_val_auroc=best_auc, validation=history, test={})
            recorded = {}
            for d in depths:
                scored, _, elapsed = _b2_eval(encoder, head, heldout["test"], device, depth=d, timed=True)
                recorded[d] = scored[d]
                result["test"][f"L{d}"] = dict(**_b2_metrics(y_test, scored[d]), inference_seconds=elapsed,
                                             ms_per_case=1000*elapsed/len(y_test))
            if calibration is not None:
                scored, exits, elapsed = _b2_eval(encoder, head, heldout["test"], device,
                                                  threshold=calibration["threshold"], timed=True)
                ref = torch.stack([recorded[d] for d in depths]).gather(0, ((exits-8)//4).unsqueeze(0)).squeeze(0)
                result["test"]["confidence_routed"] = dict(**_b2_metrics(y_test, scored["routed"]),
                    inference_seconds=elapsed, ms_per_case=1000*elapsed/len(y_test), calibration=calibration,
                    exit_counts={f"L{d}":int((exits == d).sum()) for d in depths}, mean_depth=float(exits.float().mean()),
                    max_abs_logit_diff_vs_selected_fixed=float((ref-scored["routed"]).abs().max()),
                    speedup_vs_fixed_L16=result["test"]["L16"]["inference_seconds"]/elapsed)
            report["models"][name] = result
            del encoder, head, params
            gc.collect()
    report["elapsed_seconds"] = time.perf_counter()-started
    return report


def main():
    import os
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"0", "1"}:
        raise RuntimeError("Launch the experiment through the single-card Stage-3 queue")
    if hashlib.md5(DATASET.read_bytes()).hexdigest() != "8755a7e9e05a4d9ce80a24c3e7a256f3":
        raise ValueError("Expected the official 28-cubed NoduleMNIST3D archive")
    data = load_nodules()
    folder = ROOT / "Classification"
    progress = folder / "vlm_and_nodule3d.progress.json"
    report = {"status":"running", "started_utc":utc(), "code_sha256":file_sha(__file__),
              "dataset":{"name":"NoduleMNIST3D", "native_side":28, "model_side":64,
                         "path":str(DATASET), "sha256":file_sha(DATASET),
                         "labels":{"0":"benign","1":"malignant"},
                         "splits":{s:{"n":len(y), "positive":int(y.sum())} for s,(_,y) in data.items()}},
              "gpu_wall_limit_seconds":360, "section_wall_s":{}}
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    # A kernel-delivered alarm also bounds a blocking native call. Only the complete
    # artifact satisfies the scheduler. Partial measurements stay in the progress file.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    started = time.monotonic()
    signal.setitimer(signal.ITIMER_REAL, 360)
    for key, evaluate in (("roi0",lambda:run_roi(device)), ("nodule_b1",lambda:run_b1(data,device)),
                          ("nodule_b2",lambda:run_b2(data,device))):
        report["active_section"] = key
        atomic_json(progress, report)
        tick = time.monotonic()
        report[key] = evaluate()
        torch.cuda.synchronize(device)
        report["section_wall_s"][key] = time.monotonic() - tick
    report.pop("active_section")
    report.update(status="complete", completed_utc=utc(), gpu_occupied_wall_s=time.monotonic()-started)
    atomic_json(folder / "vlm_and_nodule3d.json", report)
    signal.setitimer(signal.ITIMER_REAL, 0)
    atomic_json(progress, report)


if __name__ == "__main__":
    main()
