from benchmark import *
from benchmark import _cohort, _scan, _score
import folddata

def benchmark(arms, load_student, official, head, root, check):
    """Run from the guarded parent after loading all B2 finalists. No model selection here."""
    check()
    root = Path(root).resolve()
    if root != Path("/data2/primus-baseline/loop-v2/com_loop_clean") or torch.cuda.device_count() != 1:
        raise RuntimeError("Require the guarded single-device environment and registered /data2 root")
    names = list(arms)
    if (not names or len(set(names)) != len(names) or
            not set(names) <= {"H_6x2", "F_6x2", "H_4x3", "G16"}):
        raise ValueError(f"Unexpected arm list {names}")
    path = root / "CTRATE_COM_LOOP_CLEAN_BENCHMARK.json"
    scores, pending = {}, {}
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.monotonic()
    try:
        with threadpool_limits(1), ThreadPoolExecutor(max_workers=1) as cpu:
            rows, baseline, context, report = _cohort(check)
            report.update(status="running", weights=folddata.read(root/"clean_weights.json"), registered_arms=[CRM, *[n+"_clean" for n in names]], model_rows={},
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
                    features = _scan(name, load_student(name.removesuffix("_clean")), head, rows, tick, progress)
                pending[name] = cpu.submit(_score, root / f"ctrate_{name}.npz", features, context)
                gc.collect()
                torch.cuda.empty_cache()
            while pending:
                tick()
                if pending:
                    time.sleep(0.5)
            return report
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
