# Distillation Scaling Analysis 最终可执行规范（2026-12-14 08:30 PST）

> **定稿依据**：综合用户核心指令（*扩大无标签蒸馏数据规模，确保解剖区域、影像类型和视觉分布尽可能覆盖所有下游任务数据域，避免某一类占比过高；通过规模、分布、步数三轴消融探索 CoM-Fold 上限，争取全面赶超原始教师；严格患者级独立，不使用下游验证/测试集、文本报告及人工标签；数据准入不搞过度自我阉割*）以及 `writer`（`R1/R2`）与 `engineer`（`R1/R2`）两轮交叉对抗实测结果，现正式定稿并立即点火执行。

---

## 1. 不可突破的硬红线与松绑原则

1. **铁律（绝对不可破）**：
   * **结构与损失不变**：保持 `CoM-Fold`（`H_6x2`、`96.67M` 编码器，`-32.91%`）结构与现有纯图像无报告 `Stage-B` 蒸馏目标（`aligncom.py`）不变；
   * **严格患者级零泄漏**：绝不使用任何下游验证/测试集（`CT-RATE valid_fixed`、`NoduleMNIST3D` val/test、`KiTS23` F0+F1 val、`HepaticVessel` F0+F1 val、`Lung` F0 val）、绝不使用文本报告与人工标签；**永久黑名单**：`LIDC-IDRI / LUNA16 / NoduleMNIST3D`、`AbdomenCT-1K / FLARE22 / AbdomenAtlas`；
   * **三机安全红线**：新下载与预处理 **100% 落在 `4090s:/data/ddw/distill_scaling/`**（`5.94 TiB` 可用），**严禁向 `A6000s /data2` 写入任何新训练集**（守住 `/data2 >= 80 GiB`、`/ >= 20 GiB`）；**`4090s` 计算严格只用 `GPU 3`，绝不碰 `GPU 0, 1, 2`**；不中断三机当前正在跑的 `A6000s` 48h、`3090` Fold-1、`4090s` `P0-1c` 队列。
2. **放宽准入原则（遵循用户“数据不要卡太严，保证全覆盖下游测试集”）**：
   * 跨院零重叠外部公开 CT（如 `TotalSegmentator`、`AMOS22` 非 MRI CT、`COVID-CT-MD`、`Pancreas-CT`、`NSCLC-Radiomics`）**不人为剔除外院自带的 `val/test`**，全部可用 CT 原图均放行进入无标签池（严格剔除 MRI、标签、文本和损坏体）；
   * 几何质量放宽至常规临床 CT（层间距 **$\Delta z \le 5.0\text{ mm}$**、有效深度 $\ge 96\text{ mm}$ 即可放行，避免把大量 4–5 mm 常规临床扫描误杀）；
   * **确保多域均衡覆盖、避免单一类别占比过高**：同时覆盖**胸部（肺实质/结节/感染/纵隔/心脏）、腹部（肝/门脉血管/肾/肿块/胰腺）与全身多器官**，涵盖**平扫与对比增强**。

---

## 2. 两阶段数据仓建设（`4090s:/data/ddw/distill_scaling/`）

### Phase 1（立刻零阻塞启动，全免登录公开源，目标 `1,800–2,200+` 独立来源 CT）
* **立即在 `4090s` 后台 CPU 启动多流并发下载 + 流式转 `2mm RAS FP16 .npy`（边转边删临时压缩包，总常驻 `.npy < 65 GiB`）**：
  1. **本地双折全净基础池（立即可用，`499` 主动 + `24` 监控）**：只读汇总 `285 KiTS + 172 Hepatic + 42 Lung`（同时排除 KiTS F0+F1、Hepatic F0+F1、Lung F0 及 `hepaticvessel_286/287` 同图，单次蒸馏同时合法评测全折！）。
  2. **`TotalSegmentator-CT-Lite`（HF Mirror，优先按 ZIP64 目录并发拉取全量有效 CT，目标 `~1,150–1,200` 例）**：覆盖胸/腹/全身多器官及平扫/增强，解决单类占比过高问题。
  3. **`COVID-CT-MD`（Figshare `26069987`，`305` 例 2 mm 薄层外部胸部 CT，含正常/感染/磨玻璃/实变）**：强力补齐胸部多病变分布（零标签、忽略诊断目录）。
  4. **`AMOS22`（Zenodo，按官方/模态核验提取全部纯 CT，剔除全部 MRI，目标 `200–400` 例）**：强力补齐亚洲多中心腹部多器官分布。
  5. **`Pancreas-CT`（HF Mirror，`80` 例薄层腹部 CT）** + **`NSCLC-Radiomics`（若序列拉取高效则补齐 `~300–420` 例外部肺肿瘤 CT）** 作为胸部/腹部弹性扩容量。
* **存储与流式工程优化（经 `engineer` R2 实测 24/24 uint16 一致通过）**：
  * 放弃 422 GB 巨型 `.f16` 视图文件，改用 **`mmap` 只读 `.npy` + 1–2 CPU 预取线程确定性即时切块**（`32–38 ms/batch`），仅落盘轻量教师目标 `targets.npz` 与裁剪索引；
  * `4090s GPU 3`（48 GiB）训练 `Stage-B2` 启用已验证逐比特等价的 **`D0`（关闭无谓激活重算，峰值 ~22–26 GiB）**，大幅缩短单步耗时。

### Phase 2（无缝上限扩展：若用户在 `4090s` 完成 HF 登录，立即追加 `CT-RATE train_fixed`）
* 若用户在 `4090s` 自主执行 `HF_ENDPOINT=https://hf-mirror.com hf auth login`，立刻按患者白名单单卷流式拉取 `1,000 → 2,000 → 3,000` 例 **`CT-RATE train_fixed`** 纯影像（每患者仅 1 卷主重建 `*_1.nii.gz`，严禁碰任何报告/标签或 `valid_fixed`），边转 `2mm FP16 .npy` 边删原始 `.nii.gz`，直接将均衡总池扩至 **`3,000–4,500+` 例** 并补齐同域胸部上限点。

---

## 3. 严格控制变量的三轴实验矩阵

* **统一冻结 `Stage-A` 起点**：从基础多域平衡子集抽取固定 `96` 例（`32 胸/多区 + 32 腹 + 32 全身`），一次性重建并冻结 **`H_6x2_univ_step0.pt`**、**`RRT_SVD_univ_step0.pt`** 与 **`SVD_LLM_3D_univ_step0.pt`**（另保留独立 `24` 例监控集，绝不入校准/梯度/KL）。
* **明确记录双统计口径**：每个实验点均同时记录 **(a) 唯一患者/病例数与解剖域占比**、**(b) 实际曝光视图占比与每步已覆盖唯一病例数**、**(c) 关系库 `bank` 构成**。

| 控制轴 | 固定变量 | 控制变量刻度 | 科学检验目标 |
| :--- | :--- | :--- | :--- |
| **轴 1：数据规模（Data Scale）** | 固定均衡多源配比（胸/全身/腹均衡，无单一类超 50%），固定 **`S = 2,000` 步（`8,000` 视图）** | Phase 1 严格嵌套：**`500 → 1,000 → 1,500 → Max-P1 (~2,000)`**（Phase 2 追加 **`3,000 / 4,000`**）+ **1 组 `Fixed-Bank-500` 消融**（在最大池锁死小库 500 锚点，精确拆分“输入样本扩容”与“关系库扩容”各自贡献） | 描绘同算力预算下的纯数据规模 Scaling 曲线 |
| **轴 2：数据分布（Distribution Match）** | 固定总病例数 **`N = 1,000`**（或按实收对齐的统一规模），固定 **`S = 2,000` 步** | ① **`Dist-AbdHeavy`**（重腹偏置，复刻历史偏科）<br>② **`Dist-Balanced`**（胸/全身/腹均衡覆盖，即轴 1 `1,000` 锚点，零重复跑）<br>③ **`Dist-ChestEnriched`**（高胸部/全身占比，外部纯胸+全身）<br>*(Phase 2 若有 `CT-RATE train`，追加 ④ **`Dist-CTRATE-Chest`** 拆解“解剖匹配” vs “同院采集匹配”)* | 检验胸/腹双分离与均衡分布的帕累托优势 |
| **轴 3：蒸馏步数（Distillation Steps）** | 固定最大均衡池（`Max-P1` / `Max-P2`），持续新视图流 | **主轨**：`CoM-Fold` 在 **`0 → 500 → 1,000 → 2,000 → 4,000 → 8,000` 步**（独立或规范退火里程碑，预注册终点锁 **`8,000` 步**）<br>**背景轨**：复用 `A6000s` 48h `Legacy-658` 曲线<br>**强基线轨**：同最大均衡池 + 同长步数下的 **`RRT-SVD` (ICLR'25)** 与 **`SVD-LLM-3D` (ICLR'25)**（先看 `4090s` `P0-1c` 小规模结果定强弱） | 揭示“小池早饱和 vs 大池均衡持续涨点”的 Scaling Law，探索反超教师上限 |

---

## 4. 两级评测漏斗与最终交付图表

1. **Level-1 全网格快评（覆盖三轴全部检查点）**：
   * **`CT-RATE 1,564` RadGenome**（`ZS18 / ZS16 / Nodule ZS / LP18 [105/105] / CT→R R@10 / R→CT R@10`，传 `0.36 GiB` 编码器至 `A6000s` 间隙快评后即删中转，每点仅 `~5–8 min`）；
   * **`NoduleMNIST3D` 3 种子 `{17, 29, 43}`**（`AUROC / AUPRC / Sens@80 / Sens@85`，在 `4090s GPU 3` 仅 `~6 min/点`）。
2. **Level-2 预注册原生 `150ep` 8-View 3D 密集分割 + `3,039` 全量榜（防 `530 GPU·h` 爆炸，绝不挑测试集选模）**：
   * 预注册最终扩展主模型 **`CoM-Fold-Scale`**（最大均衡池 **`8,000` 步终点**），连同 **小池锚点（`500` 档）** 与 **同规模最强基线**，分流至空闲 `3090`（双卡）+ `4090s GPU 3` + 48h 后的 `A6000s GPU 1` 并发跑满：
     * **`MSD Lung` 3 种子 `{17, 29, 43}`** + **`MSD HepaticVessel` 双折（F0+F1）** + **`KiTS23` 双折（F0+F1）**（全部原生 `150ep` 8-view，复用完全同划分的 `Official S0`）；
     * 将单一最终主模型与强基线在 `A6000s` 上流式跑完 **`CT-RATE valid_fixed 3,039` 正式全量榜**（与 `1,564` 严格分表）。
3. **最终视觉交付（全部脚本直读真实 JSON 自动生成，绝不手填/插值）**：
   * **高清 `Distillation Scaling Analysis` 三联主图**（`outputs/engineer/distill-scaling/distillation_scaling_analysis.png` & `.pdf`）：左中右三图分别展示 **Data Scale / Distribution Match / Distillation Steps** 相对原始满参教师（$\Delta=0.0\text{ pp}$ 水平虚线基准）的下游性能曲线与 95% 配对 bootstrap CI；
   * **全下游任务性能对比总表**（`outputs/engineer/distill-scaling/DISTILL_SCALING_MASTER_SUMMARY.md` & `.json`）：汇总全部 7+ 任务（含 `Official Teacher`、`RRT-SVD`、`SVD-LLM-3D`、`NonLoop_Pruned11`、`CoM-Fold (658)`、`CoM-Fold-Scale` 及实测独占效率）。

---

## 5. 立即执行指令（`T0 = 2026-12-14 08:30 PST`；`08:54 PST` 用户确定改为 **Top-Down 主表 SOTA 冲顶优先**）

### 执行顺序重排（Top-Down，零浪费）
1. **Priority 0（后台数据仓全速扩容，一刻不停）**：
   * 继续在 `4090s:/data/ddw/distill_scaling/` 并行拉取 `TotalSegmentator-CT-Lite` + `COVID-CT-MD` + `AMOS22` + 本地 `499+24` 双折净池；
   * **一旦用户在 `4090s` 完成 HF 登录（`hf auth login`）**，立即追加第 4 路流式拉取 **`CT-RATE train_fixed`** 纯影像（每患者仅 1 卷主重建 `*_1.nii.gz`，边转 `2mm FP16 .npy` 边删原 `.nii.gz`，零报告零标签、严格排除 `valid_fixed`），确保胸/腹/全身、平扫/增强均衡覆盖（无单一类超 50%）。
2. **Priority 1（第一时间冲顶主表全下游 SOTA：`CoM-Fold-Scale`）**：
   * `4090s GPU 3` 跑完眼前 `P0-1c`（含 `SVD-LLM-3D` 试金石与 `Nodule`）后，**优先跳过中间小规模刻度**，直接用当前最大多域均衡池训练预注册冲顶主模型 **`CoM-Fold-Scale`（`8,000` 步，沿途顺手落盘 `500/1k/2k/4k/8k` 步数里程碑免费拿到轴 3 主轨）**；
   * 立刻将 `CoM-Fold-Scale` 送入全下游评测（`CT-RATE 1,564` + `Nodule` 3 种子 + 三机空闲卡并发原生 `150ep` `Lung` / `Hepatic` / `KiTS23` + `3,039` 全量榜），先验明全任务冲顶 SOTA 成绩！
3. **Priority 2（冲顶主表到手后补齐归因三联图）**：
   * 补跑轴 1（`500/1k/1.5k` + `Fixed-Bank`）、轴 2（`AbdHeavy / Balanced / ChestEnriched`）与同规模强基线（`RRT-SVD` / `SVD-LLM-3D`），由脚本自动绘制 **`Distillation Scaling Analysis` 三联主图**并输出全下游 SOTA 总表。
4. **`writer`（`w1:p3`）**：待命，等冲顶主表与 Scaling 核心数据落盘后统一成图成表定稿。
