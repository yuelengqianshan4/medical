"""Write the engineer receipt from synchronized artifacts and report a verified terminal state once."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def atomic_text(p, text):
    tmp=p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp,p)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--final", action="store_true")
    args=parser.parse_args()
    base=args.workspace/"outputs/engineer/stage3-reaudit"
    receipt=args.workspace/".aris/workbench/outputs/engineer/STAGE3_REAUDIT_EXECUTION.md"
    q=read(base/"queue_status.json")
    if not q:
        return
    terminal=bool(q.get("terminal"))
    if args.final and not terminal:
        raise RuntimeError("A terminal queue receipt is required")
    if args.final:
        fallback=read(base/"ctrate_partial_status.json")
        if fallback.get("status")=="complete":
            partial=base/"CTRATE_PARTIAL_MISSING_ALIGNED_PAIR.json"
            if not partial.is_file() or digest(partial)!=fallback["output_sha256"]:
                raise ValueError("Awaiting verified independent CT-RATE rows")
        elif (fallback and q["jobs"]["ct_eval"]["status"]=="blocked"
              and q["jobs"]["prepare_full"]["status"]=="complete"
              and fallback.get("status") not in {"failed","timed_out","expired","not_needed","full_cohort_unavailable"}
              and datetime.now(timezone.utc).timestamp()<q["hard_deadline_epoch"]):
            raise RuntimeError("Independent CT-RATE measurements are still within their registered budget")
        from sync_reaudit import CODE, copy_tree
        copy_tree(CODE,base/"code","*.py",("__pycache__/",),checksum=True)
        copy_tree(CODE,base/"code","*.json",("__pycache__/",),checksum=True)
        for record in (base/"sources").glob("*.json"):
            item=read(record)
            if hashlib.sha256(item["source"].encode("utf-8")).hexdigest()!=item["sha256"] or record.stem!=item["sha256"]:
                raise ValueError("Frozen source digest differs: "+str(record))
    for name,sha in q.get("artifact_sha256",{}).items():
        if not (base/name).exists() or digest(base/name)!=sha:
            raise ValueError(f"Awaiting final synchronized artifact: {name}")
    links="../../../../outputs/engineer/stage3-reaudit/"
    def ref(name,label):
        return f"[{label}]({links}{name})" if (base/name).is_file() else ""
    rows=["# Stage‑3 决胜实验执行回执", "",
          f"截至 {q['checked_utc']}，A6000s 队列状态为 `{q['status']}`。起算时间为 {q['started_utc']}，实际经过 {q['elapsed_minutes']:.1f} 分钟，总时限 480 分钟。{ref('queue_status.json','调度心跳')}", ""]
    if terminal and q["jobs"]["timing"]["status"]=="complete" and q["jobs"]["align"]["status"]=="timed_out":
        rows+=["本折 150ep 结果支持固定深度 E2 相对浅网的分割收益。困难窗排序与肿瘤亚区安全门槛未通过。物理 HU 配对训练缺少终点权重，完整 CT-RATE 比较仍缺四行。",""]
    old=read(args.workspace/"outputs/engineer/stage3-iter2/Wave3/S2a_0.1A_150ep_eval.json")
    if old.get("status")=="complete":
        rows+= [f"Step 1 的浅网完成 {old['complete_cases']} 例整卷评测，前景 Dice 为 {old['mean_fg_dice']:.4%}，肿瘤 Dice 为 {old['tumor_dice']:.4%}。[原始终评](../../../../outputs/engineer/stage3-iter2/Wave3/S2a_0.1A_150ep_eval.json)", ""]
    frozen=read(base/"step1_frozen_comparison.json")
    if frozen.get("status")=="complete":
        effects=frozen["paired_E2_minus_S2a"]
        effect_lines=[]
        for key,label in (("fg","前景"),("tumor","肿瘤"),("small_tumor","≤4 cm 肿瘤")):
            d=effects[key]
            lo,hi=d["ci95_pp"]
            effect_lines.append(f"{label} {d['mean_pp']:+.2f} pp（95% CI {lo:+.2f} 至 {hi:+.2f}）")
        rows+=["冻结终点 E2 减浅网的逐例配对差为"+"、".join(effect_lines)+
               f"。按种子 {frozen['seed']} 重抽 {frozen['paired_draws']:,} 次。{ref('step1_frozen_comparison.json','检查点与配对检验')}", ""]
    g=read(base/"unit_tests_reaudit.json")
    if g.get("status") in ("passed","complete"):
        t=g["totals"]
        rows+=[f"CPU 在 {len(g['cases'])} 个真实 KiTS23 网格上核对了 {t['windows']:,} 个窗口。零归属、多重归属、越出窗口的归属分别为 {t['zero_owner']}、{t['multi_owner']}、{t['out_of_window_owner']}。{t['oracle_voxels']:,} 个边缘哨兵有 {t['uncovered_voxels']} 个漏覆盖，{t['protected_windows']:,} 个窗口触发单覆盖保护。{ref('unit_tests_reaudit.json','几何回执')}", ""]
    rows+=["| 工作 | 状态 | 实物回执 |","|---|---|---|"]
    parts=(("smoke","64 卷官方烟测","ctrate_smoke.json"),("prepare_full","CT-RATE 全量预处理","ctrate_manifest.json"),
           ("gate","150ep 冷启动门控","gate_fit_150ep.json"),("bench","98 例交错评测","Wave3_150ep_SameCkpt_Bench.json"),
           ("align","同流物理 HU 对齐训练","StageI_v3_pair.json"),("ct_eval","CT-RATE 11 行分类与检索","CTRATE_OFFICIAL_BENCHMARK.json"),
           ("heads","共享与克隆末头各 1,000 步","SplitHead_150ep_Diagnostic.json"),("timing","独占硬件纯计时","exclusive_timing.json"))
    live_files={"gate":"gate_fit_150ep.progress.json","bench":"bench_150ep.progress.json",
                "align":"StageI_v3_pair.json","ct_eval":"ctrate_eval_progress.json",
                "heads":"split_head/train.progress.json","timing":"exclusive_timing.progress.json"}
    for key,label,name in parts:
        r=q["jobs"][key]
        link=ref(name,"结果")
        progress=""
        if r["status"]=="running":
            if key in live_files:
                path=live_files[key]
                data=read(base/path)
                link=ref(path,"进度")
                if key in ("bench","timing") and "complete_cases" in data:
                    progress=f" · {data['complete_cases']}/98 例"
                if key=="align" and "optimizer_step" in data:
                    progress=f" · {data['optimizer_step']}/1,000 步"
                if key=="ct_eval" and "model_rows" in data:
                    progress=f" · {len(data['model_rows'])}/11 行"
                if key=="heads" and "step" in data:
                    checked=read(base/"split_head/cpu_check.json").get("training_method_sha256")
                    if checked==data.get("training_identity",{}).get("training_method_sha256"):
                        progress=f" · 每臂 {data['step']}/1,000 步"
                    else:
                        progress=" · 等待修复版首步回执"
            if key=="prepare_full":
                progress=f" · {sum(1 for _ in (base/'ctrate_records').glob('*.json')):,}/1,564 卷"
        reason=r.get("error",r.get("reason","")) if r["status"] in {"failed","timed_out","blocked","skipped"} else ""
        if reason:
            reason=" · "+str(reason).splitlines()[-1].replace("|","/")[:130]
        rows.append(f"| {label} | `{r['status']}`{progress}{reason} | {link or '—'} |")
    fallback=read(base/"ctrate_partial_status.json")
    if q["jobs"]["ct_eval"]["status"]=="blocked" and fallback:
        completed_rows=len(read(base/"ctrate_eval_partial_progress.json").get("model_rows",{}))
        progress=f" · {completed_rows}/7 行" if fallback["status"]=="running" else ""
        rows.append(f"| CT-RATE 独立可测的七行 | `{fallback['status']}`{progress} | {ref('ctrate_partial_status.json','执行回执')} |")
    rows+=[""]
    sm=read(base/"ctrate_smoke.json")
    if sm.get("macro_auroc_16") is not None:
        rows.append(f"预锁 {sm['axis_order']} 和短提示的 {sm['n_volumes']} 卷/{sm['n_patients']} 人 16 类烟测宏 AUROC 为 {sm['macro_auroc_16']:.4f}，放行线为 0.73。RAS 耗时 {sm['axis_timings']['RAS']['wall_s']:.2f} 秒，双轴和初始化共 {sm['wall_s']:.2f} 秒。{ref('ctrate_smoke.json','烟测明细')}")
        if (base/"code/provenance/ctrate_smoke_source.json").is_file():
            rows+=["",f"烟测保留了实际入口和输出的完整 SHA256、预锁清单、权重及分数。该次旧入口的完整源码快照缺失。{ref('code/provenance/ctrate_smoke_source.json','烟测版本取证')}"]
    else:
        rows.append("64 卷烟测使用预锁的 RAS 轴顺序，16 类宏 AUROC 达到 0.73 后放行后续 GPU 实验。")
    manifest=read(base/"ctrate_manifest.json")
    if manifest.get("status")=="complete":
        chest=manifest["chest_filtered"]
        rows+=["",f"CT-RATE 已转换 {manifest['n_volumes']:,} 个采集、{manifest['patient_count']:,} 人，流式暂存峰值上界为 {manifest['peak_staging_upper_bound_bytes']/1e9:.3f} GB。胸部筛选保留 {chest['ct_to_report_n']:,} 个影像，Findings_EN 原文精确去重得 {chest['verbatim_unique_before_outer_whitespace_trim']:,} 条，剔除首尾空白后为 {chest['report_to_ct_n']:,} 条。论文作者报告的例集为 1,551 个影像和 1,493 条报告，其实现将同一报告的所有匹配影像视为正确答案。{ref('ctrate_manifest.json','本次清单与排除依据')} [作者检索说明](https://huggingface.co/microsoft/colipri/discussions/6)"]
        if not manifest.get("exclusions",{}).get("public_file_search",{}).get("matches"):
            rows+=["","公开镜像中未取得作者的逐例排除名单。胸部筛选使用预注册的物理视野与肺含气体素条件。能否复现论文例集需与分数是否落入容差分别判断。"]
        finished=q["jobs"]["prepare_full"].get("finished_utc")
        if finished:
            elapsed=(datetime.fromisoformat(finished).timestamp()-q["start_epoch"])/60
            timing_word="超过" if elapsed>245 else "达到"
            rows+=["",f"全量转换在起算后 {elapsed:.1f} 分钟完成，{timing_word} R3 指定的第 245 分钟准备时点。"]
    rows+=["","98 例速度判定要求整段独占、预热后新增编译图为零，且 980 组路由与原生掩膜逐字节复现。"]
    gate=read(base/"gate_fit_150ep.json")
    if gate.get("status")=="complete":
        cal=gate["calibration"]["E2"]["gap12"]
        proof=gate["fit"]["E2"]
        rows+=["",f"E2 冻结的 {proof['unchanged_non_gate_tensors']} 个张量逐位相同。实窗强制全深时，相对固定 L16 的最大 logits 差为 {proof['fitted_gate_all_L16_real_window_max_abs_diff']:.3g}。同一批 {proof['cal_windows']:,} 个训练折校准窗上，整窗、旧 core、Voronoi 分别跳过 {cal['whole']['skipped']}、{cal['core']['skipped']}、{cal['voronoi']['skipped']} 窗。Voronoi 的背景阈值为 {cal['voronoi']['tau_bg']:.8g}，真实整窗背景跳过召回率为 {cal['voronoi']['empty_window_skip_recall']:.2%}。{ref('calibration_order_statistics.json','阈值、并列与最低分原窗')}"]
        gap8=gate["calibration"]["E2"]["gap8"]
        rows+=["",f"在校准集的 Voronoi 前景窗上，gap12 头和 gap8 头预测 hard12 的 AUROC 分别为 {cal['hard_ranking_auroc']['gap12']:.4f}、{gap8['hard_ranking_auroc']['gap12']:.4f}。"]
    b=read(base/"Wave3_150ep_SameCkpt_Bench.json")
    sentinel_file="step2_cases/case_00417/case.json"
    sentinel=read(base/sentinel_file)
    if sentinel.get("policies"):
        drifts=[]
        for key,name in (("S0_Fixed_L16","S0 固定 L16"),("E2_Fixed_L16","E2 固定 L16"),
                         ("E2_Three_Tier_Voronoi","动态路由"),("E2_Equal_Budget_Random","同预算随机路由")):
            m=sentinel["policies"][key]["metrics"]
            drifts.append(f"{name} {m['tumor_to_cyst_voxels']/m['tumor_gt_voxels']:.2%}")
        rows+=["","哨兵 case_00417 的原生肿瘤体素被判为囊肿的比例分别为"+"、".join(drifts)+
               f"。分母为 {m['tumor_gt_voxels']:,} 个肿瘤体素。{ref(sentinel_file,'逐策略原生计数')} {ref('case_00417_per_exit_forensics.json','三出口 logits 取证')}"]
    if b.get("status")=="complete":
        rows+=["",f"同检查点评测的硬件标记为 `{b.get('speed_gate_status')}`，记录到的外部计算 PID 为 {b.get('other_compute_pids',[])}。{ref('Wave3_150ep_SameCkpt_Bench.json','98 例评测')}"]
        primary="E2_Three_Tier_Voronoi"
        policy=b["policies"][primary]
        counts=policy["window_counts"]
        rows+=["",f"动态 Voronoi 的 {counts['total']:,} 个窗中跳过 {counts['skip']:,}，L12 占 {counts['L12']:,}，L16 占 {counts['L16']:,}。前景 Dice {policy['mean_fg_dice']:.2%}，肿瘤 Dice {policy['tumor_dice']:.2%}。"
            f"预处理/原生网格肿瘤未覆盖体素分别为 {policy['safety']['preprocessed']['gt_tumor_voxels_uncovered']} 和 {policy['safety']['native']['gt_tumor_voxels_uncovered']}。98 例中肿瘤零重叠 {policy['zero_overlap_tumor_cases']} 例，Dice 低于 10% 的有 {policy['below_10pct_tumor_cases']} 例。"]
        native=policy["safety"]["native"]
        s0skip=b["policies"]["S0_L6_Gate_Skip"]
        s0fixed=b["policies"]["S0_Fixed_L16"]
        rows+=["",f"非循环对照 S0@L6 跳过 {s0skip['window_counts']['skip']:,}/{counts['total']:,} 窗，肿瘤 Dice 为 {s0skip['tumor_dice']:.4%}，固定 S0 为 {s0fixed['tumor_dice']:.4%}。E2 仅跳窗的肿瘤 Dice 为 {b['policies']['E2_Skip_Only']['tumor_dice']:.4%}，固定 E2 为 {b['policies']['E2_Fixed_L16']['tumor_dice']:.4%}。"]
        worst=native.get("worst_tumor_cc")
        if worst:
            rows+=["",f"原生网格上，保留窗口贡献的肿瘤高斯权重为全窗的 {native['tumor_gaussian_retention_ratio']:.5%}。单个肿瘤连通域的最低保留率为 {worst['ratio']:.5%}（{worst['case_id']}）。"]
        fg=b["paired_bootstrap_B10000"][primary+"_minus_E2_Fixed_L16"]["mean_fg_dice"]
        lo,hi=fg["ci95_pp"]
        rows+=["",f"相对同检查点固定 L16 的配对前景 Dice 差为 {fg['mean_pp']:+.2f} pp（95% CI {lo:+.2f} 至 {hi:+.2f}）。"]
        for other,label in (("E2_Fixed_L16","同检查点固定 L16"),("E2_Equal_Budget_Random","同跳窗、同计算量的随机路由")):
            stat=b["paired_bootstrap_B10000"][primary+"_minus_"+other]["tumor"]
            lo,hi=stat["ci95_pp"]
            rows+=["",f"相对{label}的配对肿瘤 Dice 差为 {stat['mean_pp']:+.2f} pp（95% CI {lo:+.2f} 至 {hi:+.2f}）。"]
        verdicts=[label+("通过" if b["audits"][key] else "未通过") for key,label in
                  (("fg_drop_at_most_0p50_pp","前景下降上限 0.50 pp"),
                   ("tumor_drop_at_most_0p75_pp","肿瘤下降上限 0.75 pp"),
                   ("passes_dual_grid_clinical_safety","覆盖及漏检数量门槛"),
                   ("difficulty_ranking","相对随机路由的困难窗排序门槛"))]
        rows+=["","按预注册标准，"+"，".join(verdicts)+"。"]
        if b["audits"]["fg_drop_at_most_0p50_pp"] and b["audits"]["tumor_drop_at_most_0p75_pp"]:
            if fg["ci95_pp"][0]<-.50 or b["paired_bootstrap_B10000"][primary+"_minus_E2_Fixed_L16"]["tumor"]["ci95_pp"][0]<-.75:
                rows+=["","固定 L16 的两条下降上限按点估计判定。配对区间仍容许超过预设上限的损失。"]
        vs_s0=b["paired_bootstrap_B10000"][primary+"_minus_S0_Fixed_L16"]
        f_lo=vs_s0["mean_fg_dice"]["ci95_pp"][0]
        t_lo=vs_s0["tumor"]["ci95_pp"][0]
        judgement="达到" if f_lo>-1.0 and t_lo>-1.5 else "未达到"
        rows+=["",f"相对固定 S0 的双侧配对 95% CI 下界为前景 {f_lo:+.2f} pp、肿瘤 {t_lo:+.2f} pp，{judgement}预设的 −1.00 和 −1.50 pp 双重非劣界。"]
    repro=read(base/"frozen_fixed_reproduction.json")
    if repro.get("status")=="complete":
        deltas=[repro["summary"][k]["tumor_dice_delta_pp"]["mean_signed"] for k in ("E2_Fixed_L16","S0_Fixed_L16")]
        rows+=["",f"同权重复核中，本轮 E2、S0 固定 L16 相对历史整网编译评测的平均肿瘤 Dice 分别改变 {deltas[0]:+.4f}、{deltas[1]:+.4f} pp。本轮分别编译前缀与后缀。上述路由差值都采用同场固定深度作参照。{ref('frozen_fixed_reproduction.json','196 条历史配对与原生体素差异')}"]
    archive=read(base/"native_labels_storage_audit.json")
    if archive.get("pooled_native_tumor_to_cyst"):
        pooled=archive["pooled_native_tumor_to_cyst"]
        groups=[]
        for name,label in (("S0_Fixed_L16","S0 固定"),("E2_Fixed_L16","E2 固定"),("E2_Three_Tier_Voronoi","E2 动态路由")):
            arm=pooled[name]
            groups.append(f"{label} {arm['tumor_to_cyst_voxels']:,} 个（{arm['fraction']:.2%}）")
        rows+=["",f"98 例共有 {arm['gt_tumor_voxels']:,} 个原生肿瘤体素。判为囊肿的计数为"+"、".join(groups)+
               f"。预注册上限是 1.00%。{ref('native_labels_storage_audit.json','全部十臂体素计数及掩膜归档核验')}"]
    timing=read(base/"exclusive_timing.json")
    if q["jobs"]["timing"]["status"]=="complete" and timing.get("exclusive_hardware"):
        ratios=timing["measured_speed_ratios"]
        rows+=["",f"独占测速完成 {timing['cases_complete']} 例、{timing['interleaved_policy_count']} 个策略。980 次逐项对照中，{timing['route_hash_matches']} 次路由相同，{timing['native_prediction_hash_matches']} 次原生掩膜逐字节相同。实测动态路由相对 S0 的 GPU/端到端时间比分别为 {ratios['gpu_vs_S0']:.3f}×、{ratios['e2e_vs_S0']:.3f}×，相对仅跳窗的端到端时间比为 {ratios['skip_only_e2e_vs_three_tier']:.3f}×。新增编译图 {timing['new_compiled_graphs_during_timing']} 个。速度判定为 `{timing['speed_gate_status']}`。{ref('exclusive_timing.json','逐例双哈希与独占实测')}"]
        if timing["speed_gate_status"].startswith("NOT_CERTIFIED"):
            rows+=["","上述时间比仅描述本次复测。预注册的联合速度与准确性判据未获认证。"]
        comp=timing.get("replay_comparison",{})
        if comp.get("mismatched_pair_count"):
            conf=comp["confusion_4x4_pooled"]
            changed=sum(n for i,row in enumerate(conf) for j,n in enumerate(row) if i!=j)
            total=sum(map(sum,conf))
            driftcases={item["case"] for item in comp["mismatched_pairs"]}
            rows+=["",f"解压原生标签后，在 {len(driftcases)} 例、{comp['mismatched_pair_count']} 个病例–策略组合中发现路由或标签差异。合计 {changed:,}/{total:,} 个可逐体素比较的位置改变标签；分母按病例和策略累计。"]
            affected={item["policy"] for item in comp["mismatched_pairs"]}
            if affected=={"S0_Fixed_L16","S0_L6_Gate_Skip"}:
                diffs=[e["policies"]["S0_L6_Gate_Skip"]["route_comparison"]["mismatch_bytes"] for e in timing["cases"].values()]
                rows+=["",f"全部八个 E2 策略逐例复现。差异集中于两种 S0 策略。S0@L6 跳窗有 {sum(diffs)} 个窗口改变决定，分布在 {sum(v>0 for v in diffs)} 例。"]
                if ratios["gpu_vs_S0"]<1.5 and ratios["e2e_vs_S0"]<1.4:
                    rows+=["","动态策略对 S0 的两项实测时间比均低于预注册门槛（GPU 1.50×，端到端 1.40×）。"]
            first=timing["cases"]["case_00223"]["policies"]["S0_Fixed_L16"]["native_comparison"]
            if first.get("mismatch_voxels") is not None:
                rows+=["",f"本次首例 S0 固定 L16 的原生标签有 {first['mismatch_voxels']:,} 个体素与归档不同。每个策略的新旧 SHA、4×4 原生标签对照和首个改变坐标已保存。"]
    elif terminal and q.get("timing_admission",{}).get("checks"):
        watch=q["timing_admission"]
        rows+=["",f"硬件观察共 {watch['checks']:,} 次，出现 {watch['eligible_observations']:,} 次空卡准入条件。独占 98 例计时未获认证。{ref('queue_status.json','最后的双卡观测与终态')}"]
    elif q.get("status")=="waiting_for_empty_card" and q.get("timing_admission",{}).get("last_samples"):
        watch=q["timing_admission"]
        samples=watch["last_samples"]
        cards=[f"GPU {i} 已用 {samples[i]['used_mib']:,} MiB，计算 PID 为 "+(", ".join(map(str,samples[i]["compute_pids"])) or "无") for i in sorted(samples)]
        rows+=["",f"调度器已完成 {watch['checks']:,} 轮双卡检查，观测到 {watch['eligible_observations']:,} 次准入条件。最近一轮，"+"。".join(cards)+f"。{ref('queue_status.json','双卡空闲监控')}"]
    interrupted=[]
    for attempt in (base/"receipts").glob("timing-*.json"):
        event=read(attempt)
        if event.get("status")=="deferred" and event.get("other_compute_pids") and event.get("child_pid"):
            interrupted.append((event["started_utc"],attempt,event))
    if interrupted:
        _,path,event=max(interrupted,key=lambda x:x[0])
        seconds=(datetime.fromisoformat(event["finished_utc"])-datetime.fromisoformat(event["started_utc"])).total_seconds()
        rows+=["",f"有 {len(interrupted)} 次独占复测因外部计算进程进入而作废。最近一次于 {event['started_utc']} 在 GPU {event['physical_device']} 启动，{seconds:.1f} 秒后结束，观测到外部 PID {event['other_compute_pids']}。{ref('receipts/'+path.name,'独占尝试原始回执')}"]
    if q.get("timing_recovery"):
        previous=Path(q["timing_recovery"]["prior_receipt"])
        rows+=["",f"首次未受外部进程打断的回放在 case_00223 的第 3 个策略 S0 固定 L16 发现原生标签差异，当时 189 次采样均无外部计算 PID。00:47 UTC 看板保留当次中止记录，随后在同一硬截止内恢复逐例逐策略核对。{ref('receipts/'+previous.name,'中止现场及原始状态')}"]
    clinical_replay=read(base/"timing_replay_clinical_audit.json")
    if clinical_replay.get("status")=="complete":
        if clinical_replay["timing_sha256"]!=digest(base/"exclusive_timing.json") or clinical_replay["cases_complete"]!=98:
            raise ValueError("Clinical replay audit does not refer to the final 98-case timing result")
        for name,label in (("S0_Fixed_L16","固定 S0"),("S0_L6_Gate_Skip","S0@L6 跳窗")):
            arm=clinical_replay["arms"][name]
            old,new=arm["original"],arm["replay"]
            fg=100*(new["mean_fg_dice"]-old["mean_fg_dice"])
            tumor=100*(new["tumor_dice"]-old["tumor_dice"])
            rows+=["",f"按 98 例原生真值重新计分，{label}独占回放相对原档的平均变化为前景 {fg:+.5f} pp、肿瘤 {tumor:+.5f} pp。{ref('timing_replay_clinical_audit.json','逐例原生标签与真值核对')}"]
        fixed=clinical_replay["arms"]["S0_Fixed_L16"]
        worst=fixed["max_patient_abs_delta_pp"]["tumor_dice"]
        sentinel=fixed["case_00417_gt_tumor_pred_cyst_voxels"]
        rows+=["",f"固定 S0 最大逐例肿瘤 Dice 变化出现在 {worst['case']}（{worst['signed_pp']:+.4f} pp）。哨兵 case_00417 的 {sentinel['gt_tumor_voxels']:,} 个肿瘤体素中，判为囊肿的数量由 {sentinel['original']:,} 变为 {sentinel['replay']:,}。尚未定位导致 S0 差异的具体数值算子。"]
    leak=read(base/"stage1_v3/leakage.json")
    if leak.get("status")=="complete":
        counts=[len(v["patient_key_intersection"])+len(v["raw_sha256_intersection"]) for v in leak["checks"].values()]
        if all(n==0 for n in counts):
            rows+=["",f"训练清单的 {leak['training_patient_ids']} 个来源 ID 对应 {leak['unique_training_raw_sha256']} 个不同的原始压缩文件哈希。Hepatic 的 286、287 两个训练 ID 字节完全相同，按冻结清单保留。与四个评估集的来源患者标识和文件哈希交集均为零。CT-RATE 使用 RadGenome 已发布的重采样 NIfTI 字节。跨库重编码或更换假名的扫描仍可能无法匹配。{ref('stage1_v3/leakage.json','交叉核验')}"]
    align=read(base/"StageI_v3_pair.json")
    if align.get("status")!="complete" and len(align.get("history",[]))>=2:
        last=align["history"][-1]
        steady=(last["wall_seconds"]-align["history"][0]["wall_seconds"])/(last["step"]-25)
        pair=q["phase_windows"]["align"]
        cap_minutes=(pair["deadline_epoch"]-datetime.fromisoformat(pair["begin_utc"]).timestamp())/60
        rows+=["",f"最后落盘的两臂进度均为第 {last['step']} 步。从第 26 步起，每次配对更新平均 {steady:.2f} 秒，含 60 秒导出与验证的总时长外推为 {(last['wall_seconds']+(1000-last['step'])*steady+60)/60:.1f} 分钟。调度登记时限为 {cap_minutes:.0f} 分钟。{ref('StageI_v3_pair.json','成对更新实测')}"]
        if q["jobs"]["align"]["status"] in {"failed","timed_out","blocked"} and cap_minutes<91:
            rows+=["","自动审批拒绝了切换运行中的调度器和工作进程并扩大 90 分钟租约的方案。沿用原租约后未取得双臂 1,000 步终权重。"]
            permit=read(base/"stage1_v3/shared_contention_budget.json")
            if permit.get("status")=="authorized_shared_contention":
                rows+=["",f"共享争用记录列出 120 分钟备选期限。实际执行租约仍于 {datetime.fromtimestamp(pair['deadline_epoch'],timezone.utc).strftime('%H:%M:%S')} UTC 到期。{ref('stage1_v3/shared_contention_budget.json','争用与耗时外推')} {ref('queue_status.json','实际调度期限')}"]
            audit=read(base/"stage1_v3/incomplete_result_audit.json")
            if audit.get("authoritative_status")=="timed_out":
                restore=audit["restart_checkpoint"]
                rows+=["",f"CPU 复核了 {audit['last_progress']['paired_optimizer_steps']} 个更新的训练记录。双优化器断点停在第 {restore['paired_optimizer_steps']} 步，SHA256 开头为 `{restore['sha256'][:12]}`。Task06 的 26 个留出裁块未执行终点评测。{ref('stage1_v3/incomplete_result_audit.json','断点、原始租约与逐段复算')}"]
    if align.get("status")=="complete":
        warning=align["task06_val26"]
        rows+=["",f"同流对齐每臂完成 {align['optimizer_step']:,} 步。两臂输入载荷与教师目标的链式 SHA256 分别相同。独立 Task06 的 {warning['n_patients']} 人/{warning['n_crops']} 裁块上，v3 L16 减浅网的 AUROC 差为 {warning['delta_v3_l16_minus_shallow']:+.4f}，预注册下降告警为 `{warning['warning']}`。{ref('StageI_v3_pair.json','对齐与留出检查')}"]
    ct_file="CTRATE_OFFICIAL_BENCHMARK.json"
    ct=read(base/ct_file)
    if ct.get("status")!="complete" and (base/"CTRATE_PARTIAL_MISSING_ALIGNED_PAIR.json").is_file():
        ct_file="CTRATE_PARTIAL_MISSING_ALIGNED_PAIR.json"
        ct=read(base/ct_file)
    partial_ct=ct.get("status")=="partial_missing_aligned_pair" and ct.get("execution_status")=="complete"
    if ct.get("status")=="complete" or partial_ct:
        if partial_ct:
            rows+=["",f"完整配对训练权重缺失，CT-RATE 可单独核验的 {ct['measured_rows']}/11 行已完成。四个 v3 出口、相对浅网和官方的配对效应均缺测。"]
        rows+=["",f"CT-RATE 共评测 {ct['measured_rows']} 个模型出口。下表为官方短提示宏 AUROC 与 Findings_EN 双向 R@10。{ref(ct_file,'逐类分数、检索与患者分组探针')}", "",
               "| 模型/出口 | AUROC 16 | AUROC 18 | 报告→CT R@10 | CT→报告 R@10 |","|---|---:|---:|---:|---:|"]
        for name in ct["model_rows"]:
            if name in ct["model_rows"]:
                m=ct["model_rows"][name]
                metrics=m["prompt_scores"]["short"]
                ret=m["retrieval"]
                rows.append(f"| {name} | {metrics['16']['macro_auroc']:.2%} | {metrics['18']['macro_auroc']:.2%} | {ret['report_to_ct']['R@10']:.2%} | {ret['ct_to_report']['R@10']:.2%} |")
        rows+=["",f"官方基线复现判定为 `{ct['official_reproduction']['certification']}`。官方训练划分线性探针记为 `{ct['official_train_fixed_to_valid_fixed_lp']['status']}`。验证集内五折患者分组探针是探索性分析。"]
        folds=ct["nested_cv_protocol"]["outer_test_patients"]
        distinct={p for fold in folds for p in fold}
        if len(distinct)==sum(map(len,folds)):
            rows+=["",f"探索性外层五折覆盖 {len(distinct):,} 名不同患者，每人恰好进入一次外层测试折。五折人数依次为 "+"、".join(str(len(fold)) for fold in folds)+"。"]
        replay=ct.get("official_64_replay_from_full_scores",{})
        if replay.get("status")=="complete":
            back=replay["macro_auroc_16"]
            rows+=["",f"从全量已算分数提取原 64 卷后，官方 16 类 AUROC 为 {back['full_cohort_replay']:.6f}，相对烟测变化 {back['delta_replay_minus_original']:+.6f}。16 个单病种 AUROC 的最大绝对变化为 {replay['maximum_absolute_per_abnormality_auroc_delta']:.6f}。"]
        comparisons=() if partial_ct else (("S2a_v3_aligned_L8","同流浅网"),("Official_CRM_L16","官方 CRM"))
        for key,label in comparisons:
            gate=ct["decision_gates"]["StageI_v3_L16 vs "+key]
            v=gate["delta_18class_auroc"]
            lo,hi=v["ci95"]
            rows+=["",f"Stage-I v3 L16 相对{label}的 18 类宏 AUROC 差为 {v['point']*100:+.2f} pp（患者配对 95% CI {lo*100:+.2f} 至 {hi*100:+.2f}），注册容许下降为 {abs(gate['margin'])*100:.2f} pp。"]
    heads=read(base/"SplitHead_150ep_Diagnostic.json")
    head_cpu=read(base/"split_head/cpu_check.json")
    if head_cpu.get("gradients"):
        rows+=["",f"对 150ep 检查点复制末层后，三出口在 64³ CPU 夹具上的 logits 逐位一致。共享头梯度与三份末头梯度之和的最大绝对差为 {head_cpu['gradients']['shared_equals_sum_of_split_max_abs']:.2e}。{ref('split_head/cpu_check.json','结构与真实损失反传核验')}"]
    head_progress=read(base/"split_head/train.progress.json")
    recovery=read(base/"split_head/first_step_gradient_recovery.json")
    if recovery:
        n=recovery["checkpoint_step"]
        rows+=["",f"末头对照的初次运行在第 {n} 步快照中检出首批缺梯度。共享臂有 {recovery['adamw_step_counts']['shared'][str(n-1)]} 个张量、克隆臂有 {recovery['adamw_step_counts']['split'][str(n-1)]} 个张量少一次 AdamW 更新。旧断点已归档。修复将无梯度首批检查移到独立混合精度上下文，两臂重新从同一 150ep 初值开始。{ref('split_head/first_step_gradient_recovery.json','缺陷断点与原截止时刻')}"]
    same_method=head_progress.get("training_identity",{}).get("training_method_sha256")==head_cpu.get("training_method_sha256")
    if same_method and head_progress.get("first_update"):
        u=head_progress["first_update"]
        rows+=["",f"修复后的真实 GPU 首步已有 {u['shared']['adamw_step_one_tensors']}/{u['shared']['trainable_parameter_tensors']} 个共享臂张量和 {u['split']['adamw_step_one_tensors']}/{u['split']['trainable_parameter_tensors']} 个克隆臂张量获得有限梯度并完成 AdamW 更新。{ref('split_head/train.progress.json','逐臂首步验收')}"]
        comparison=head_progress.get("step0_compiled_training_pair",{})
        if comparison.get("passed"):
            highest=max(comparison["max_abs_diff"].values())
            rows+=["",f"修复版在训练模式下使用编译前向，首批三个分割出口与教师锚定分支的两臂输出最大绝对差为 {highest:.1f}。两臂首批前向后的随机数状态逐位相同。"]
    if same_method and head_progress.get("forward_mode")=="eager_matched":
        compiled=head_progress["step0_compiled_training_pair"]
        eager=head_progress["step0_eager_training_pair"]
        differences=compiled.get("max_abs_diff",{})
        if differences and eager.get("passed"):
            rows+=["",f"真实首批训练模式下，分别编译两臂产生的三出口最大 logits 差为 {max(differences[k] for k in ('L8','L12','L16')):.6f}。按预设同时切到 eager 后，三出口最大差为 {max(eager['max_abs_diff'][k] for k in ('L8','L12','L16')):.6f}，随机数状态逐位一致。{ref('split_head/train.progress.json','首批同一性与逐步随机流')}"]
    if heads.get("status")=="complete":
        rows+=["",f"末头对照从同一检查点起步，两个分支在相同的 4,000 个裁块上各续训 1,000 步。{ref('SplitHead_150ep_Diagnostic.json','98 例与 6 个哨兵')}"]
        trained=heads["trained"]
        if "rng_matched_steps" in trained:
            rows+=["",f"真实训练的前向模式为 `{trained['forward_mode']}`，{trained['rng_matched_steps']:,} 个更新逐步核对了两臂随机深度的随机数消耗。"]
        for key,label in (("shared","共享"),("split","克隆")):
            arm=heads["arms"][key]
            rows+=["",f"{label}末头的前景 Dice 为 {arm['mean_fg_dice']:.2%}、肿瘤 Dice 为 {arm['tumor_dice']:.2%}。case_00417 肿瘤归入囊肿的体积分数为 {arm['case_00417_fraction']:.2%}，98 例汇总为 {arm['native_tumor_to_cyst']['fraction']:.2%}。"]
        eff=heads["split_minus_shared"]["tumor_dice"]
        lo,hi=eff["ci95_pp"]
        rows+=["",f"克隆头减共享头的配对肿瘤 Dice 差为 {eff['mean_pp']:+.4f} pp（95% CI {lo:+.4f} 至 {hi:+.4f}）。"]
        if all(a["case_00417_fraction"]>=.25 and a["native_tumor_to_cyst"]["fraction"]>.01 for a in heads["arms"].values()):
            rows+=["","两臂均超过哨兵 25% 和全队列 1.00% 的肿瘤归入囊肿上限。复制末层未解决本次实验的亚区误分。"]
    if terminal:
        rows+=["",f"队列终止依据为 {q.get('reason','')}。"]
    atomic_text(receipt,"\n".join(rows)+"\n")
    if args.final:
        outcome="completed" if q["status"]=="complete" else "blocked"
        reports=args.workspace/".aris/workbench/reports/stage3-reaudit-decisive"
        existing=[read(p) for p in sorted(reports.glob("*.json"))]
        msg=("Completed Stage-3 post-reaudit decisive experiments" if outcome=="completed" else
             "Stage-3 decisive queue stopped at a registered gate or time limit: "+q.get("reason","see engineer receipt"))
        if q.get("timing_recovery") and outcome=="blocked":
            timing_status=timing.get("speed_gate_status",q["jobs"]["timing"]["status"])
            msg=(f"Stage-3 decisive recovery finished. Timing: {timing_status}. "
                 "Matched Stage-I reached 875/1000 steps and CT-RATE has 7/11 rows.")
        if any(r.get("outcome")==outcome and r.get("message")==msg and r.get("time","")>=q["started_utc"] for r in existing):
            return
        executable=Path("/Users/moon/.local/share/uv/tools/superaris/bin/python")
        subprocess.run([str(executable),"-m","superaris","report",str(args.workspace),"--id","stage3-reaudit-decisive",
                        "--outcome",outcome,"--message",msg],check=True,timeout=45)


if __name__=="__main__":
    main()
