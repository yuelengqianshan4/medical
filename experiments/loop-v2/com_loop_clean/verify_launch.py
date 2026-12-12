"""Verify the clean conversion, downstream endpoints and paired launch receipts together."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from admission import permitted
from fanout_clean import LOCAL, HERE, ARMS, digest, load, ready

ROOT = HERE.parents[2]
HANDLE = "com-loop-clean-zero-overlap-engineer"
REPORT = ROOT / ".aris/workbench/outputs/engineer/COM_LOOP_CLEAN_REGEN_AND_3SERVER_LAUNCH.md"
PUBLISH = LOCAL / "acceptance.json"
SUPERARIS = Path.home() / ".local/share/uv/tools/superaris/bin/python"
H6, F6, H4 = [k+"_clean" for k in ARMS]
NO_MEM = H6+"_NoMem"
D1 = "STAGE_D1_CLEAN_NODULE_BENCHMARK"
CT = "CTRATE_COM_LOOP_CLEAN_BENCHMARK"
HOSTS = {
    "3090": ("Hepatic", 1, "GPU-8b1e5f43-d000-451b-e5f2-261565830cf8", [H6]),
    "4090s": ("Lung", 3, "GPU-d0550b2a-2978-fa35-2377-0286cd174eec", [H4]),
    "A6000s": ("Lung", 1, "GPU-6ef3e516-41be-9607-5a42-2f987784592a", [H6, NO_MEM]),
}


def pending():
    for path in ["campaign", "stage_b_clean_telemetry", "clean_weights", CT, D1, "fanout"]:
        if load(path).get("status") != "complete":
            return path
    for host, (dataset, *_rest) in HOSTS.items():
        for stage in ("step1", "step20"):
            if not load(f"{host}/{dataset}_{stage}"):
                return host+"/"+stage
        camp = load(host+"/campaign_clean")
        if camp.get("status") not in ("running", "complete") or camp.get("phase") in ("compile", "preflight"):
            return host+"/campaign_clean"


def check_launch(host, specs):
    dataset, index, uuid, arms = HOSTS[host]
    campaign = load(host+"/campaign_clean")
    assert campaign["waves"][dataset] == arms
    if host == "A6000s":
        assert campaign["waves"]["KiTS23"] == [H6, H4]
        assert len(load(host+"/wait_paired")["cpu_checks"]) == 4
    fields = []
    for stage, step in (("step1", 1), ("step20", 21)):
        row = load(f"{host}/{dataset}_{stage}")
        ref = load(f"../com-loop-stagec/{dataset}_{stage}")["arms"]["S0"]
        assert ref["source_sha256"] == "97d66586507d1f48577b5149777d02e12d25787435a2a295cac5563df9291c14"
        assert row["stage"] == stage and set(row["arms"]) == set(arms)
        gpu = row["gpu"]
        assert gpu["physical_index"] == index and gpu["uuid"] == uuid
        assert len(gpu["our_compute_pids"]) == len(arms)
        assert not set(gpu["our_compute_pids"]) & set(gpu["other_compute_pids"])
        if host == "A6000s":
            adm = campaign["admissions"][dataset]
            assert permitted(adm["free_mib"],adm["used_mib"],adm["temp_c"])
            assert campaign["mem_fraction"] == .36 and not campaign["exclusive_timing"]
        else:
            assert not gpu["other_compute_pids"]
        for arm, trained in row["arms"].items():
            assert trained["arm"] == arm and trained["gpu_uuid"] == uuid and trained["steps"] == step
            assert trained["seed"] == 17 and trained["batch_size"] == 2 and math.isfinite(trained["train_loss"])
            assert trained["source_sha256"] == specs[H6 if arm == NO_MEM else arm]["sha256"]
            assert all(trained[k] == ref[k] == row["reference"][k]
                       for k in ("stream_sha256", "decoder_sha256", "val_stream_sha256", "steps"))
            if arm == NO_MEM:
                assert trained["memory_gate_delta_p10_p50_p90"] == [0., 0., 0.]
            if step == 21:
                assert trained["updates"] > 0 and math.isfinite(trained["grad_norm"])
                assert trained["concurrent_iterations"] == [2, 21]
        fields.append(ref["stream_sha256"][:12])
    return f"| {host} GPU {index} | {dataset} {' / '.join(arms)} | {campaign['pid']} | {' | '.join(fields)} | {ref['decoder_sha256'][:12]} |"


def validate_conversion():
    a = load("split_disjointness_audit")
    assert a["status"] == "complete" and a["b1_materialized"]
    assert a["counts"] == dict(kits=391, hepatic=241, lung=50) and len(a["new_images"]) == 55
    checks = a["checks"]
    for name, n, count in [("moments", 96, 96), ("REPAIR", 96, 96), ("selection", 24, 24),
                            ("teacher_bank", 682, 682), ("train_views", 2000, 658)]:
        c = checks[name]
        assert (c["n"],c["patients"]) == (n,count)
        assert set(c["intersections"]) == {"Lung", "Hepatic", "KiTS23", "CT-RATE", "NoduleMNIST3D"}
        assert all(v == {"id":0,"raw_sha256":0,"any_file_sha256":0} for v in c["intersections"].values())
    stream = load("stage_b1_teacher_cache")
    assert stream["cache_sha256"] == a["cache_sha256"] and stream["valid_kl_keys"] == 657
    assert len(set(stream["bank_case_order"])) == 682 and len(stream["train_windows"]) == 2000
    assert {x["case"] for x in stream["train_windows"]} == set(stream["bank_case_order"])-set(a["held"])
    assert not set(a["held"]) & set(a["cal"])
    assert load("unit_tests")["status"] == "passed"
    assert load("stage_b_native_file_audit")["verified"] == 3590
    return a


def numbers(values):
    assert all(math.isfinite(v) and 0 <= v <= 1 for v in values)
    return " | ".join(f"{100*v:.3f}" for v in values)


def assemble():
    a = validate_conversion()
    manifest = load("clean_weights")
    assert ready() == load("fanout")["hashes"] == load("fanout")["4090s"]
    assert not pending()
    ct, d = load(CT), load(D1)
    assert ct["weights"] == manifest and ct["patients"] == 1304
    assert ct["gallery"]["n_images"] == 1564 and ct["gallery"]["n_unique_findings"] == 1505
    assert d["manifest_sha256"] == digest("clean_weights") and d["seeds"] == [17,29,43]
    assert len(d["test_labels"]) == 310 and len(d["shard_sha256"]) == 12
    assert d["checkpoints"] == {k:manifest["arms"][k] for k in (H6,H4)}
    assert d["dataset_sha256"] == a["manifests"]["nodulemnist3d.npz"]
    assert ct["manifest_sha256"] == a["manifests"]["ctrate_manifest.json"]
    assert d["device_uuid"] == HOSTS["4090s"][2]
    pre = load("campaign")["preflight"]
    assert pre["uuid"] == HOSTS["A6000s"][2] and permitted(pre["free_mib"],pre["used_mib"],pre["temperature"])
    assert load("campaign")["memory_fraction"] == .72 and not ct["exclusive_timing"]
    b = load("stage_b_clean_telemetry")
    folds = load("stage_a_clean_folding_audit")
    assert folds["selected_6x2"] == "6x2-IndepOddEven"
    arms, ctable, ntable = [], [], []
    for k in ARMS:
        row = b["arms"][k]
        assert [x["step"] for x in row["intervals"]] == list(range(25,501,25))
        assert all(x["holdout_cos"] >= x["guard_floor"] for x in row["intervals"])
        arms.append(f"| {k}_clean | {row['intervals'][-1]['holdout_cos']:.6f} | `{row['endpoint_sha256']}` |")
    for k in ("Official_CRM",H6,F6,H4):
        scores = ct["model_rows"][k]["points"]
        metrics = ("ZS16","ZS18","LP16","LP18","ct_to_report_R@10","report_to_ct_R@10")
        ctable.append(f"| {k} | " + numbers([scores[m] for m in metrics])+" |")
    prior = load("../com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION")
    assert prior["test_labels"] == d["test_labels"]
    for k in ("Official_S0",H6,H6+"_MemoryOFF",H4):
        values = []
        for s in ("17","29","43"):
            z = d["per_seed"][s]
            assert z["stream_sha256"] == prior["per_seed"][s]["stream_sha256"]
            m = z["models"][k]
            assert len(m["test_logits"]) == 310 and m["train_trace"][-1]["step"] == 300
            values.append(m["test"]["auroc"])
        mean = sum(values)/3
        assert abs(mean*100-d["summary_3seed"][k]["auroc"]["mean_pct"]) < 1e-6
        ntable.append(f"| {k} | " + numbers(values+[mean])+" |")
    launches = [check_launch(host,manifest["arms"]) for host in HOSTS]
    return render(a, b, folds, arms, ctable, ntable, launches)


def render(a, b, folds, arms, ctable, ntable, launches):
    now = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    incidents = b.get("interruptions", [])
    events = "。".join(f"{i['arm']} 从第 {i['replay_from_step']} 步重放，原记录 `{i['archived']}`" for i in incidents)
    file_audit = load("stage_b_native_file_audit")
    scores = "，".join(f"{k} {v['mean_both']:.5f}" for k,v in folds["candidates"].items())
    return f"""# CoM-Loop Fold-0 重建与三机发车核验

{now}。CT-RATE 与 NoduleMNIST3D 已完成，三机首波通过 Step 1 和 Step 20。150 轮分割的最终效果仍需等待整卷验证。

## 数据与边界

旧 seed 17 划分与原生 Fold-0 不一致，Lung 10/13、Hepatic 45/61 个验证病例曾进入旧转换。旧转换、旧 Lung 对照和中途停止的 KiTS23 降为探索记录。未重训三个直接加载原始权重的 S0。3090 GPU 0 的 S0 工作进程 923416 保留，旧协调器与旧 H6 已单独退出。迁盘须等待双臂与配对评测完成。

按三份 `prepare_*.json` 和实际 splits_final 的 seed 12345 第 0 折取训练集。剔除与 286 完全同文件的 hepaticvessel_287，复用 627 例并补齐 45 肝、10 肺。KiTS23、Hepatic、Lung 分别为 391、241、50 例。矩估计和 REPAIR 各 96 例，内部留出 24 例。教师库 682 行，训练 658 例、2,000 窗，每窗有效 KL 键 657 个。实际落盘后复核 5 个转换阶段与 5 个目标集，25 组可用 ID、源文件与缓存哈希交集均为 0。另复算 {file_audit['verified']:,} 份文件共 {file_audit['bytes_read']/1e9:.2f} GB，含 489 份独立的 KiTS23 原生副本。

NoduleMNIST3D 仅提供 split/index、归档与图像字节，不能证明跨库患者身份去重。CT-RATE 的源哈希依据冻结清单，另复核全部 FP16 缓存。证据在 `outputs/engineer/com-loop-clean/` 下的 `split_disjointness_audit.json`、`stage_b_native_file_audit.json` 和 `stage_b1_teacher_cache.json`。B1 SHA-256 为 `{a['cache_sha256']}`。

## 转换

三种折叠在 160、192 两档的平均池化余弦为{scores}。按预注册准则选中 {folds['selected_6x2']}。以下均用第 500 步终点。F6 在 H6 第 100 步继承模型、优化器与随机状态，此后冻结共享核。第一次 F6 在完成第 300 步后因 GPU 1 出现外部任务退出，保留原记录。重放不承诺浮点逐位一致。{events}。

| 终点 | 内部留出余弦 | SHA-256 |
|---|---:|---|
{chr(10).join(arms)}

按追加授权，A6000s GPU 1 的恢复阶段与配对分割准入要求空闲显存至少 72,000 MiB、已用不超过 25,000 MiB、温度低于 89℃。进程限额分别为 0.72 和每臂 0.36。转换采样记录的其他计算 PID 为 {load("campaign")["other_compute_pids"]}，分割截至核验时记录为 {load("A6000s/campaign_clean")["other_compute_pids"]}。共卡结果仅作精度与参数比较，不作独占测速证据。

## CT-RATE

1,564 卷、1,304 名患者，1,505 份去重报告。百分数，ZS 与 LP 为宏 AUROC，后两列为 R@10。完整配对区间见 `CTRATE_COM_LOOP_CLEAN_BENCHMARK.json`。

| 模型 | ZS16 | ZS18 | LP16 | LP18 | 图检文 | 文检图 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(ctable)}

## NoduleMNIST3D

同期 S0、H6 和关闭记忆的 H6 先完成 9 项，随后补齐 H4 的 3 项。每臂重置种子、核对增强流与权重，统一以原 D1 聚合。同期 S0 与旧批次存在数值差异，下列比较仅使用同期三种子。指标为 310 个测试样本的 AUROC 百分数，配对区间见 `STAGE_D1_CLEAN_NODULE_BENCHMARK.json`。

| 模型 | 17 | 29 | 43 | 均值 |
|---|---:|---:|---:|---:|
{chr(10).join(ntable)}

## 发车门禁

Step 20 是预热一次后计时 20 步，即总第 21 步。两道门禁逐臂核实训练流、验证流及解码器完整 SHA-256 与同库 S0 一致。下表仅展示前 12 位。3090 提前使用的 H6 与最终清单逐字节一致。A6000s 的 MemoryOFF 门控分位数均为零。

| 机器 | 任务 | 协调器 PID | Step 1 | Step 20 | 解码器 |
|---|---|---:|---|---|---|
{chr(10).join(launches)}

A6000s 的 Lung 双臂完成后自动接续 KiTS23 H6 与 H4，两波各 36,000 秒。4090s Lung H4 与原 S0 属于跨机器比较。分割的三个原始 S0 保留，其中 Lung 为 73.890%、KiTS23 为 87.414%。各机分目录的 `campaign_clean.json`、`*_step1.json`、`*_step20.json` 提供独立证据。大文件仅在远端传输，本地镜像保留代码、日志与指标。训练与汇总入口位于 Git `experiments/loop-v2/com_loop_clean/`。
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch-and-report", action="store_true")
    args = parser.parse_args()
    if not args.watch_and_report:
        print(pending() or assemble())
        return
    assert ROOT == Path.cwd().resolve()
    with (LOCAL/"acceptance.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not PUBLISH.exists() and not REPORT.exists()
        deadline = time.monotonic()+20*3600
        last = None
        while time.monotonic() < deadline:
            wait = pending()
            if wait is None:
                report = assemble()
                assert ROOT.is_relative_to(Path.home()) and (ROOT/".aris/workbench/launch.json").is_file()
                assert SUPERARIS.is_file()
                with REPORT.open("x") as stream:
                    stream.write(report)
                command = [str(SUPERARIS), "-m", "superaris", "report", str(ROOT), "--id", HANDLE,
                           "--outcome", "completed", "--message",
                           "Clean zero-overlap conversion and CT-RATE/D1 complete; three-server clean segmentation step20 verified."]
                subprocess.run(command, cwd=ROOT, check=True, timeout=90)
                PUBLISH.write_text(json.dumps(dict(status="completed", report=str(REPORT), time=time.time())))
                return
            if wait != last:
                print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), "waiting for", wait, flush=True)
                last = wait
            time.sleep(12)
        raise TimeoutError("Evidence incomplete, did not submit")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
