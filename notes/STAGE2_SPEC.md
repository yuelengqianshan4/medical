# Stage-2 决定性实验规格（Loop-COLIPRI）

> 授权：用户 2026-12-09 10:15 PST “先规划让 engineer 多跑实验”。A6000s 双卡当前空闲。
> 代码放 `experiments/loop-v2/stage2/`，产物放 `/data2/primus-baseline/loop-v2/stage2/`，本地同步 `outputs/engineer/STAGE2_*.md/json`。不改原基线代码；复用 stage1 的 train/align/evaluate/phase_model 与 `/dev/shm/loop_v2_kits23`。
> **One-Shot**：每臂只训 1 次、只评 1 次（fast_1view 98 例）。禁止 batched_8view / FP16 复测 / 150ep / 超参网格。每完成一臂立即追加 `outputs/engineer/STAGE2_RESULTS.md`。

## 核心问题（每个实验只回答一个）
- Q1 无标签循环化底座是否真能“一次循环化 → 多任务”？（E0）
- Q2 循环本身是否优于同参数浅网——在**同样经过无标签自对齐**的公平前提下？（E1 S2a vs S1）
- Q3 Sequence 分期是否优于同块 Cycle（训练后）？（E1 S1 vs S1c）
- Q4 冻结核心 Loop-LoRA 能否兼顾分割与零遗忘？（E1 S1f）
- Q5 前缀嵌套能否把早退变成真加速？（E2）

## E0 零下载多任务评估（纯推理，目标 ≤15 min，GPU1）
模型：官方 COLIPRI-CRM（16 层）；`arm1_aligned`（L8/L10/L16）；Arm0/Arm1/Arm2 微调终点的编码器。
1. **零样本提示分类/检索**：用 COLIPRI 自带 text_encoder 编码一组固定放射学提示（如“normal kidney”, “renal cell carcinoma mass”, “simple renal cyst”, “no kidney abnormality / liver / spleen background”，提示表写进 JSON 且全模型共用），在 KiTS23 98 例验证集上按 GT 取“肿瘤居中 / 囊肿居中 / 正常肾 / 非肾背景”四类 160³ 裁块（每类每例最多 1 个，固定种子），报 4 类零样本 Top-1 Acc、macro AUROC、Text→Image R@1/5。
2. **临床线性探针**：`/data2/primus-baseline/kits23/dataset/kits23.json`，每例取肿瘤居中裁块 pooler 768 维嵌入（冻结），5 折分层 logistic regression（固定 C=1.0，不调参），任务：囊肿有无、ccRCC vs 其他、ISUP 高(3–4) vs 低(1–2)（缺失标签病例剔除并报 n），报 AUROC/BalAcc 均值±std。仅用 391 训练例做 5 折，98 验证例不参与。
- 判据：`arm1_aligned` 各深度在两项上与官方 CRM 差距 ≤1–2 点且明显优于 Arm0/Arm2 微调编码器 ⇒ Q1 GO。

## 代码审查闸门（必须）
E1 开训前，engineer 写 `outputs/engineer/STAGE2_CODE_REVIEW.md`：逐臂列出 模型构造/冻结参数清单/可训参数数、前景过采样确认、梯度 1/r 实现位置、LoRA 注入点、损失项、步数/批量/LR、eval 深度。**写完后停下，回复 `STAGE2_REVIEW_READY`，等 main 回复 `APPROVED` 再开训。**

## E1 修正训练预算 + 公平对照矩阵（双卡各跑一臂并行）
共同配方：单卡 B=4，**3,750 步**（=15,000 裁块，与官方 15ep 更新数同量级），3 步×… 线性 warmup 前 10% 步 + poly 0.9，峰值 LR 1e-4×sqrt(4/2)=1.41e-4，AdamW(0.9,0.98) wd0.05 fused，clip 1.0，BF16+Flash+compile(default)，Region Dice+BCE，前景过采样 0.33 + GPU 翻转/强度增强，seed 17，相同裁块序列；零下游 KD。在线验证每 1/6 进度 128 裁块。终点 fast_1view 98 例 + 多模态余弦 + 背景假阳性体素数（新增：非肾区域预测为前景的体素比例）。

| 臂 | 结构 | 初始化 | 训练 | 回答 |
|---|---|---|---|---|
| S0 | 原生 16 层 145.3M | 官方 | 全微调 | 上限参照 |
| S2 | 同 8 块浅网 | 官方 | 全微调 | 无对齐浅网 |
| S2a | 同 8 块浅网 | **浅网同样做 1000 步无标签自对齐**（对齐目标同 Arm1：中间/输出 dense + pooler） | 全微调 | 剥离“蒸馏”贡献（Q2 关键） |
| S1 | PhaseODE [3,6,9,11]，L16 | `arm1_aligned` | 全微调，**仅 L16 训练**，共享块梯度 ×1/r，VLM 锚定正则 λ=0.1（缓存官方 pooler 嵌入的 1−cos） | 主方法-全微调 |
| S1c | 同块 Cycle `[3,6,9,11]×3`+Prelude/Coda | 同样 1000 步无标签自对齐 | 同 S1 | Sequence vs Cycle（Q3） |
| S1f | PhaseODE L16 | `arm1_aligned` | **冻结全部骨干**，仅训按循环步 (m,k) 索引的 LoRA r=16（qkv、proj、fc2）+ 逐步 LN + PatchDecode | 零遗忘适配（Q4） |

调度：第一批 S0‖S2；第二批 S2a 自对齐 + S1c 自对齐（各 ~20 min）后接 S2a‖S1c 微调；第三批 S1‖S1f。预计总计 ~3 小时，每臂 ≤35 min；超时 1.5× 即停止并报告。
所有 PhaseODE/Cycle 臂终点同时评 L8/L10/L16（S1/S1f 仅训 L16 也要评，看弹性是否保留）。

### E1 判据（98 例 fast_1view）
- **GO（主线成立）**：S1 或 S1f 的 Mean FG ≥ S2a + 3.0pp，且 Tumor ≥ S2a + 2.0pp；S1f 的 cos_proj ≥ 0.95。
- **PIVOT**：S1 ≈ S2a（±1.5pp）⇒ 循环本身不贡献分割，主卖点改为“无标签弹性压缩底座 + 零遗忘多任务”，分割只需不劣于 S2a；或改回 Middle 局部循环（12 块）。
- **KILL（PhaseODE 分期）**：S1c ≥ S1 ⇒ 放弃“相变分期”叙事，用更简单的 Cycle。
- S0 是参照，不作为 GO 门槛；但需报告 S1/S1f 相对 S0 差距。

## E2 前缀嵌套 anytime 早退（仅当 E1 至少一臂 GO/PIVOT）
把展开顺序改为 `Prelude → [G1 G2 G3]×1 (=L8 出口) → 再续 (G1 G3 …) 至 L16`，使 L8 状态可直接续跑；用 S1 的训练配方再训一次（L8+L16 双出口联合损失），评窗口级早退：阈值 τ∈{0.05,0.1,0.2} 下 L8 退出比例、98 例端到端墙钟、Mean FG/Tumor。判据：端到端 ≥1.4× 且 Mean FG 掉点 ≤0.5pp。

## 交付
`outputs/engineer/STAGE2_E0.md/json`、`STAGE2_CODE_REVIEW.md`、`STAGE2_RESULTS.md` + 各臂 json。完成回复 `STAGE2_DONE`。
