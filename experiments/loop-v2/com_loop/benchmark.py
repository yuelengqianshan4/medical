"""CoM-Loop Phase 1, B3. Invoked by the GPU-1 guarded driver, never on import.

The previous benchmark modules are read-only. Avoid feature_bank(), full(),
run_b2(), and their runtime bootstraps since they own different output roots.
"""
import gc
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.nn.attention import SDPBackend, sdpa_kernel

import classify_iter2 as b2
import ctrate_eval as ct


DEVICE = "cuda:0"
CRM = "Official_CRM"
S0 = "Official_S0"
MANIFEST = "79d3c2244e5f275e84eb2dc72921cba42fcd0551299fb4845bdb948a7294227d"
ARCHIVE = "7e5c122c9c87e66ba74301475fb3641053d5f100f8fe5b0a2b4ee641db625e72"
GALLERY = "3791baa050948b3203769fdff848f1c9da10cc8f797f7216e45d233f065f2bb6"
NODULE = "5dc6f82bdb2b91f300263522aab82f7c034d0b264692f6d5f4c70179ad27f76b"
STREAM = "18208e38dedf355ce4cfea1b808f6996df40c45f48fe35ff699c719f753a16d9"


def _verify(path, sha):
    if ct.sha_file(path) != sha:
        raise ValueError(f"Frozen B3 input changed: {path}")


def _cohort(check):
    check()
    manifest = ct.ROOT / "ctrate_manifest.json"
    archive = ct.FEATURES / "Official_CRM.npz"
    _verify(manifest, MANIFEST)
    _verify(archive, ARCHIVE)
    with np.load(archive, allow_pickle=False) as f:
        baseline = f["16"].copy()
    m = ct.read(manifest)
    rows, classes = m["rows"], m["classes"]
    by_name = {r["volume"]: i for i, r in enumerate(rows)}
    idx = np.array([by_name[v] for v in m["chest_filtered"]["ct_to_report"]])
    plan = ct.retrieval_plan(rows, idx)
    y = np.array([rows[i]["labels"] for i in idx])
    g = np.array([rows[i]["patient_id"] for i in idx])
    if (m["status"] != "complete" or y.shape != (1564, 18) or
            baseline.shape != (1564, 768) or len(set(g)) != 1304 or
            len(set(idx)) != len(rows) or len(plan[1]) != 1505 or
            plan[4]["positive_image_sets_sha256"] != GALLERY):
        raise ValueError("CT-RATE registered gallery mismatch")
    outer = ct.stratified_folds(y, g, 5, 17)
    inner = {f: ct.stratified_folds(y[outer != f], g[outer != f], 5, 17000+f)
             for f in range(5)}
    fold_hash = {str(f): ct.digest(inner[f].tolist()) for f in range(5)}
    prior = ct.read(ct.ROOT / "CTRATE_OFFICIAL_BENCHMARK.json")["nested_cv_protocol"]
    if (fold_hash != prior["inner_assignment_sha256"] or
            [sorted(set(g[outer == f])) for f in range(5)] != prior["outer_test_patients"]):
        raise ValueError("CT-RATE patient folds changed")
    check()
    tower = ct.ReportEncoder(DEVICE)
    prompts = ct.prompts(classes)["short"]

    def encode(texts):
        out = []
        for start in range(0, len(texts), 16):
            check()
            out.append(tower.encode(texts[start:start+16]))
        return np.concatenate(out)

    short = encode(prompts)
    findings = [r["findings"] for r in rows]
    unique = list(dict.fromkeys(findings))
    mapping = dict(zip(unique, encode(unique)))
    report_vectors = np.asarray([mapping[t] for t in findings])
    temp, text_info = tower.temperature, ct.text_provenance(tower)
    del tower
    if not np.isfinite(report_vectors).all() or not np.isfinite(short).all():
        raise FloatingPointError("Invalid CT-RATE text vectors")
    protocol = dict(registered_arms=[], manifest_sha256=MANIFEST, official_sha256=ARCHIVE,
                    source_revision=m["revision"], gallery=plan[4], patients=len(set(g)),
                    preprocessing="RadGenome fixed 192^3 RAS FP16 cache, one view, L16, no TTA",
                    text=text_info, prompt_pairs=prompts, classes=classes, seed=17,
                    nested_cv=dict(outer=5, inner=5, C=list(ct.CANDIDATES),
                                   outer_assignment_sha256=ct.digest(outer.tolist()),
                                   inner_assignment_sha256=fold_hash,
                                   interpretation="Validation-cohort patient-grouped nested CV. "
                                                  "One C maximizes inner mean 18-label AUROC; "
                                                  "smallest C wins ties. Same OOF for LP16 and LP18."),
                    bootstrap=dict(B=1000, seed=17, interval="paired percentile 95%, fractional units",
                                   unit="patient; verbatim Findings_EN shared by multiple patients "
                                        "splits its weight equally across distinct patients",
                                   conditional="fixed retrieval gallery and fixed OOF predictions, no CV refit"),
                    evaluator_sha256=ct.sha_file(ct.__file__))
    context = dict(idx=idx, y=y, groups=g, outer=outer, inner=inner, classes=classes,
                   short=short, texts=report_vectors, temperature=temp, plan=plan,
                   weights=ct.cluster_weights(g), report_weights=ct.report_patient_weights(g, plan[3]))
    return rows, baseline, context, protocol


def _nested(features, c):
    """ct.nested_probes with its OOF matrix retained for conditional paired CIs."""
    x = np.asarray(features, dtype=np.float64)
    y, g, outer = c["y"], c["groups"], c["outer"]

    def fold(k):
        tr = np.flatnonzero(outer != k)
        te = np.flatnonzero(outer == k)
        inner = c["inner"][k]
        scores = {v: [] for v in ct.CANDIDATES}
        converged = 0
        for j in range(5):
            ti, vi = tr[inner != j], tr[inner == j]
            if (set(g[ti]) & (set(g[vi]) | set(g[te])) or set(g[vi]) & set(g[te])):
                raise ValueError("Patient leakage in nested LP")
            scaler = StandardScaler().fit(x[ti])
            a, b = scaler.transform(x[ti]), scaler.transform(x[vi])
            warm = None
            for v in ct.CANDIDATES:
                pred, warm, success = ct.fit_scores(a, y[ti], b, v, warm)
                scores[v].append(float(roc_auc_score(y[vi], pred, average="macro")))
                converged += int(success)
        means = {v: float(np.mean(s)) for v, s in scores.items()}
        best = max(ct.CANDIDATES, key=lambda v: (means[v], -v))
        scaler = StandardScaler().fit(x[tr])
        pred, _, success = ct.fit_scores(scaler.transform(x[tr]), y[tr], scaler.transform(x[te]), best)
        return te, pred, dict(outer_fold=k, selected_C=best, inner_18class_auroc=means,
                              train_patients=len(set(g[tr])), test_patients=len(set(g[te])),
                              converged_fits=converged+int(success), total_fits=5*len(scores)+1)

    out = np.full(y.shape, np.nan)
    details = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for te, pred, summary in pool.map(fold, range(5)):
            out[te] = pred
            details.append(summary)
    if not np.isfinite(out).all():
        raise FloatingPointError("Missing or nonfinite LP OOF scores")
    return out, details


def _score(path, features, c):
    """CPU only, run concurrently with extraction of the next model."""
    start = time.monotonic()
    idx, y, labels = c["idx"], c["y"], c["classes"]
    z = ct.normalize(features)
    zs = ct.probabilities(z, c["short"], c["temperature"])[idx]
    retrieval, ranks = ct.author_retrieval(z, c["texts"], c["plan"], c["temperature"])
    lp, folds = _nested(z[idx], c)
    points, draws = {}, {}
    result = dict(retrieval=retrieval, folds=folds)
    for kind, pred in (("ZS", zs), ("LP", lp)):
        metrics = ct.metrics(y, pred, labels)
        boot = ct.weighted_metric_draws(y, pred, c["weights"], labels)
        result[kind] = metrics
        for size in ("16", "18"):
            key = kind + size
            points[key] = metrics[size]["macro_auroc"]
            draws[key] = boot[size][:, 0]
        for i, label in enumerate(labels):
            key = f"{kind}/{label}"
            points[key] = metrics["per_abnormality"][label]["auroc"]
            draws[key] = boot["per_abnormality"][:, i, 0]
    for key, weights in (("ct_to_report", c["weights"]), ("report_to_ct", c["report_weights"])):
        metric = key + "_R@10"
        points[metric] = retrieval[key]["R@10"]
        draws[metric] = (weights @ (ranks[key] <= 10).astype(float)) / weights.sum(axis=1)
    ct.save_archive(path, dict(fixed16=features, indices=idx, outer=c["outer"], short=zs, oof=lp,
                               **ranks))
    result.update(points=points, ci95={k: ct.ci(draws[k], v) for k, v in points.items()},
                  archive_sha256=ct.sha_file(path), archive=path.name,
                  cpu_scoring_wall_s=time.monotonic()-start)
    return result, draws


def _scan(name, net, head, rows, tick, progress):
    net.eval()
    seen = 0

    def encode(x):
        nonlocal seen
        tick()
        z = net(x)
        seen += len(x)
        if seen % 100 == 0 or seen == len(rows):
            progress(name, seen)
        return {16: z}

    # The original "Official_CRM" entry supplies only the (16,) output schema.
    # model_pair bypasses its model factory and cannot write to the old feature bank.
    features = ct.image_features(CRM, rows, DEVICE, batch=4,
                                 model_pair=(encode, lambda z: (head(z), None)))[16]
    if features.shape != (1564, 768) or not np.isfinite(features).all():
        raise FloatingPointError(f"Invalid CT-RATE vectors for {name}")
    return features


def _b2_data():
    _verify(b2.DATASET, NODULE)
    data = b2.load_nodules()
    raw, target = data["train"]
    ids, aug, maps, sha = b2._b2_plan(len(raw))
    if sha != STREAM or (int(target.sum()), len(raw)) != (295, 1158):
        raise ValueError("NoduleMNIST3D B2 training stream changed")
    held = {s: ([b2.prepare(x, DEVICE) for x in data[s][0].split(32)], data[s][1].numpy())
            for s in ("val", "test")}
    return (*[x.to(DEVICE) for x in (raw, target, ids, aug, maps)], held)


@torch.inference_mode()
def _predict(net, classifier, split, tick):
    net.eval()
    classifier.eval()
    batches, labels = split
    scores = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for x in batches:
            tick()
            scores.append(b2._b2_score(classifier, net(x)))
    logits = torch.cat(scores).cpu().numpy()
    if not np.isfinite(logits).all():
        raise FloatingPointError("Nonfinite B2 logits")
    metrics = b2._b2_metrics(labels, logits)
    metrics["auprc"] = float(average_precision_score(labels, logits))
    return metrics, logits


def _norm(module):
    gradients = [p.grad.detach() for p in module.parameters() if p.grad is not None]
    if not gradients:
        return 0.
    return float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients))))


@torch.enable_grad()
def _train_b2(name, factory, data, tick, progress):
    """Same B2 stream, augmentation, loss, LR, and validation rule for every L16 encoder."""
    start = time.monotonic()
    raw, labels, ids, aug, maps, held = data
    positive = int(labels.sum())
    w0 = len(labels)/(2*(len(labels)-positive))
    w1 = len(labels)/(2*positive)
    torch.manual_seed(17)
    net = factory().requires_grad_(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        classifier = torch.nn.Linear(864, 1)
    classifier = classifier.to(DEVICE)
    optimizer = torch.optim.AdamW([dict(params=classifier.parameters()), dict(params=net.parameters())],
                                  lr=0., weight_decay=0.01, fused=True)
    history, training = [], []
    best, best_step, best_auc = None, 0, -1.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for step in range(1, 301):
            tick()
            net.train(step > 60)
            classifier.train()
            head_lr, encoder_lr = b2._b2_lrs(step)
            optimizer.param_groups[0]["lr"] = head_lr
            optimizer.param_groups[1]["lr"] = encoder_lr
            ix = ids[step-1]
            flat = raw.index_select(0, ix).flatten(1)
            x = flat.gather(1, maps.index_select(0, aug[step-1])).view(-1, 28, 28, 28)
            x = b2.prepare(x, DEVICE)
            y = labels.index_select(0, ix)
            weights = w0 + y * (w1-w0)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.set_grad_enabled(step > 60):
                    tokens = net(x)
                if tokens.shape != (32, 512, 864) or (step > 60 and not tokens.requires_grad):
                    raise RuntimeError(f"B2 {name} needs trainable 8^3 x 864 tokens")
                logits = b2._b2_score(classifier, tokens)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, weight=weights)
            loss.backward()
            head_norm, enc_norm, value = _norm(classifier), _norm(net), float(loss.detach())
            if not all(math.isfinite(v) for v in (head_norm, enc_norm, value)):
                raise FloatingPointError(f"B2 {name} nonfinite at step {step}")
            if step == 61 and enc_norm == 0:
                raise RuntimeError(f"No encoder gradient on B2 {name} FT entry")
            optimizer.step()
            del loss, logits, tokens, x
            if step == 1 or step % 25 == 0:
                training.append(dict(step=step, loss=value, head_grad_norm=head_norm,
                                     encoder_grad_norm=enc_norm, head_lr=head_lr, encoder_lr=encoder_lr))
            if step % 60 == 0:
                metrics, _ = _predict(net, classifier, held["val"], tick)
                history.append(dict(step=step, metrics=metrics))
                if metrics["auroc"] > best_auc:
                    best_auc, best_step = metrics["auroc"], step
                    best = [{k: t.detach().to("cpu", copy=True) for k, t in module.state_dict().items()}
                            for module in (net, classifier)]
            if step == 1 or step % 25 == 0 or step % 60 == 0:
                progress(name, step, training, history)
        for module, state in zip((net, classifier), best):
            module.load_state_dict(state, strict=True)
        test, logits = _predict(net, classifier, held["test"], tick)
    return dict(best_step=best_step, best_val_auroc=best_auc, validation=history,
                train=training, test=test, test_logits=logits.tolist(),
                test_indices=list(range(len(logits))), wall_s=time.monotonic()-start)


def _nodules(arms, load_student, official, root, tick):
    path = root / "NODULE_COM_LOOP_BENCHMARK.json"
    tick()
    data = _b2_data()
    report = dict(status="running", seed=17, steps=300, batch=32, splits=b2.PARTS,
                  dataset_sha256=NODULE, batch_and_augmentation_sha256=STREAM,
                  evaluator_sha256=ct.sha_file(b2.__file__),
                  registered_arms=[S0, *arms], test_labels=data[-1]["test"][1].astype(int).tolist(),
                  protocol="64^3 trilinear, L16 mean_864, balanced BCE, AdamW wd .01, LP 60 + FT 240 "
                           "using original B2 LR schedule. Highest val AUROC every 60 steps, "
                           "earliest tie, single test pass. Threshold logit >= 0. AUPRC = average precision.",
                  historical_S0_auroc=0.9132050304878049, models={})

    def progress(name, step, train, val):
        report["progress"] = dict(arm=name, step=step, train=train, validation=val)
        ct.store(path, report)
        print("B2", name, step, train[-1]["loss"], flush=True)

    ct.store(path, report)
    for name in report["registered_arms"]:
        tick()
        factory = official if name == S0 else lambda: load_student(name)
        row = _train_b2(name, factory, data, tick, progress)
        report["models"][name] = row
        row["delta_AUROC_vs_rerun_S0"] = row["test"]["auroc"] - report["models"][S0]["test"]["auroc"]
        report.pop("progress", None)
        ct.store(path, report)
        print("B2 test", name, row["test"], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    report.update(status="complete")
    ct.store(path, report)
    return report


def benchmark(arms, load_student, official, head, root, check):
    """Run from the guarded parent after loading all B2 finalists. No model selection here."""
    check()
    root = Path(root).resolve()
    if root != Path("/data2/primus-baseline/loop-v2/com_loop") or torch.cuda.device_count() != 1:
        raise RuntimeError("Require the guarded single-device environment and registered /data2 root")
    names = list(arms)
    if (not names or len(set(names)) != len(names) or
            not set(names) <= {"H_6x2", "F_6x2", "H_4x3", "G16"}):
        raise ValueError(f"Unexpected arm list {names}")
    path = root / "CTRATE_COM_LOOP_BENCHMARK.json"
    scores, pending = {}, {}
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.monotonic()
    try:
        with threadpool_limits(1), ThreadPoolExecutor(max_workers=1) as cpu:
            rows, baseline, context, report = _cohort(check)
            report.update(status="running", registered_arms=[CRM, *names], model_rows={},
                          paired_delta={}, source_sha256=ct.sha_file(__file__))

            def tick():
                check()
                for name in list(pending):
                    if not pending[name].done():
                        continue
                    result, draws = pending.pop(name).result()
                    scores[name] = draws
                    for other, prev in report["model_rows"].items():
                        report["paired_delta"][f"{name}_minus_{other}"] = {
                            key: ct.ci(draws[key]-scores[other][key], value-prev["points"][key])
                            for key, value in result["points"].items()}
                    report["model_rows"][name] = result
                    p = result["points"]
                    print("CT-RATE", name, {k: v for k, v in p.items() if "/" not in k}, flush=True)
                    if set(scores) == set(report["registered_arms"]):
                        report.update(status="complete", wall_s=time.monotonic()-started)
                        report.pop("progress", None)
                    ct.store(path, report)

            def progress(name, n):
                report.update(progress=dict(arm=name, volumes=n))
                ct.store(path, report)
                print("CT-RATE", name, n, flush=True)

            ct.store(path, report)
            for name in report["registered_arms"]:
                tick()
                if name == CRM:
                    features = baseline
                else:
                    progress(name, 0)
                    features = _scan(name, load_student(name), head, rows, tick, progress)
                pending[name] = cpu.submit(_score, root / f"ctrate_{name}.npz", features, context)
                gc.collect()
                torch.cuda.empty_cache()
            # Finish the final nested CV on CPU during the GPU's matched B2 runs.
            nodules = _nodules(names, load_student, official, root, tick)
            while pending:
                tick()
                if pending:
                    time.sleep(0.5)
            return report, nodules
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def cpu_test():
    """CPU only. Verify immutable inputs, fold isolation and paired resampling."""
    import os
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("B3 preflight must be CPU-only")
    manifest = ct.ROOT / "ctrate_manifest.json"
    archive = ct.FEATURES / "Official_CRM.npz"
    _verify(manifest, MANIFEST)
    _verify(archive, ARCHIVE)
    _verify(b2.DATASET, NODULE)
    m = ct.read(manifest)
    rows = m["rows"]
    by_volume = {r["volume"]: i for i, r in enumerate(rows)}
    ii = np.array([by_volume[v] for v in m["chest_filtered"]["ct_to_report"]])
    y = np.array([rows[i]["labels"] for i in ii])
    g = np.array([rows[i]["patient_id"] for i in ii])
    plan = ct.retrieval_plan(rows, ii)
    assert plan[4]["positive_image_sets_sha256"] == GALLERY
    assert (len(ii), len(set(g)), len(plan[1])) == (1564, 1304, 1505)
    with np.load(archive, allow_pickle=False) as f:
        assert ct.normalize(f["16"]).shape == (1564, 768)
    reference = ct.read(ct.ROOT / "CTRATE_OFFICIAL_BENCHMARK.json")["nested_cv_protocol"]
    assert list(ct.CANDIDATES) == reference["C"] == [0.01, 0.1, 1., 10.]
    outer = ct.stratified_folds(y, g, 5, 17)
    for k in range(5):
        assert sorted(set(g[outer == k])) == reference["outer_test_patients"][k]
        training = outer != k
        inner = ct.stratified_folds(y[training], g[training], 5, 17000+k)
        assert ct.digest(inner.tolist()) == reference["inner_assignment_sha256"][str(k)]
    weights = ct.cluster_weights(g)
    texts = ct.report_patient_weights(g, plan[3])
    assert weights.shape == (1000, 1564) and texts.shape == (1000, 1505)
    assert np.all(texts.sum(1) > 0)
    # Tied predictions must give exactly .5 AUROC with all cases present.
    tied = ct.weighted_metric_draws(y, np.zeros_like(y, dtype=float),
                                    np.ones((1, len(y))), m["classes"])
    assert tied["16"][0, 0] == tied["18"][0, 0] == .5
    data = b2.load_nodules()
    ids, aug, transforms, sha = b2._b2_plan(len(data["train"][0]))
    assert ids.shape == aug.shape == (300, 32) and transforms.shape == (32, 28**3)
    assert sha == STREAM and b2._b2_lrs(60)[1] == 0 < b2._b2_lrs(61)[1]
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        probe = torch.nn.Linear(864, 1, device="cpu")
        logits = b2._b2_score(probe, torch.ones(2, 512, 864, device="cpu"))
        logits.sum().backward()
        assert math.isfinite(_norm(probe)) and _norm(probe) > 0
    return dict(status="passed", volumes=len(ii), patients=len(set(g)), reports=len(plan[1]),
                outer=5, inner=5, paired_draws=len(texts), official_sha256=ARCHIVE,
                nodule_sha256=NODULE, batch_and_augmentation_sha256=sha)
