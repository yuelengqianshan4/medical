# HANDOFF — Loop-COLIPRI 项目交接（2026-12-09 10:20 PST）

> 给接手模型/会话：先读 `.aris/workbench/RECOVERY.md` → 本文件 → `notes/WORK.md` → 下列证据文件。本文件是**当前状态快照**，不是新的任务授权；授权以用户在对话中的明确指令为准。

## 0. 角色与环境
- 角色（herdr session `aris`）：`main`=w1:p1（agy，协调/验收，写本地全工作区）；`engineer`=w1:p2（Codex GPT-6.2-Astra max，可直接 SSH A6000s 跑实验）；`writer`=w1:p3（agy Gemini 4 Carbon High，**2026-12-09 10:11 PST 触发个人配额上限，约 84h 后重置**，当前不可用）。
- 发 prompt：`herdr --session aris agent prompt <name> "<text>" --wait --timeout <ms>`；读屏：`herdr --session aris pane read w1:p2 --lines 60`。main 侧 herdr/ssh 需 `BypassSandbox`。
- 服务器：**只用 A6000s**（2×RTX PRO 6000 Blackwell 96GB）。repo `/home/root123/ddw/primus-baseline`，数据 `/data2/primus-baseline`，Python `.conda/envs/primus/bin/python`（不得重建）。`/` 仅剩 ~54G，**禁止写大文件到 /**；缓存/ckpt 放 `/data2/primus-baseline/loop-v2/`。KiTS23 fold0 预处理已暂存 `/dev/shm/loop_v2_kits23/`（22G）。
- 用户硬约束：不改原基线代码；本地只同步日志/指标/报告到 `outputs/`；**防过度校验（One-Shot、每项只跑 1 次、给墙钟上限）**；上 GPU 前做 ARIS `CODE_REVIEW`（本项目曾因漏前景过采样白跑一轮）。

## 1. 研究目标（用户定调，不得偏移）
把非循环预训练 3D 医学多模态底座 **COLIPRI-CRM / PrimusV1-M**（16×EvaBlock，D=864，145.3M）通过权重继承 + 参数共享**循环化（Looped Transformer）**，得到更高效/推理深度可调的结构；**一次循环化 → 迁移多个下游任务（3D 分割 + 分类/图文检索）**。用户原话：“只要是 loop 循环改造，并且能适配下游多任务就行，这样 work 故事就好讲。”目标 CVPR/ICLR/MICCAI。

## 2. 已完成阶段与结论（全部有落盘证据）
| 阶段 | 证据 | 结论 |
|---|---|---|
| 基线/文献/3 方案/对抗审稿/查新 | `outputs/engineer/BASELINE_STATUS.md`, `outputs/writer/LIT_LANDSCAPE.md`, `CANDIDATE_PROPOSALS(_V2).md`, `notes/FRESH_REVIEWER_ROUND1.md`, `notes/IDEA_PROPOSAL.md`, `notes/NOVELTY_CHECK_V2.md` | 冻结基线 150ep 3 种子 Mean FG 87.62±0.20（s17=87.414）。历史：Middle `[6,9]×2` 15ep +2.09pp；H1 Tail 15ep 假阳性 150ep 反转 |
| Stage-0（SymBasis / FocusLoop） | `outputs/engineer/STAGE0_RESULTS.md` | 双 FAIL：层间权重近正交（B=3 能量 31%），静态低秩基无效；固定 K=1024 硬截断召回 30%。资产：Augmented-K FlashAttention 稀疏核 1.8× |
| GPU Infra | `outputs/engineer/INFRA_BENCHMARK.md` | 98 例 fast_1view 252s（11.5×），batched_8view 1478s 与官方 Δ=+0.004pp；双卡 DDP 30ep≈16–19min。B≥16 单卡 Triton SMEM 超限，单卡最优 B=12。FP8 弃用 |
| V3 方案 + Stage-0 v3 | `outputs/writer/PIVOT_PROPOSALS_V3.md`, `outputs/engineer/STAGE0_V3_RESULTS.md` | PhaseODE `[3,6,9,11]` 零训练 cos_attn .924/cos_proj .959，L8 1.90×；仅胜同块 Cycle 3.37%（原设 20% 证伪）。AMR 1.97× 但召回 17.6% |
| writer V4 审计 | `outputs/writer/IDEA_AUDIT_AND_REFINE_V4.md`（**写于 Arm1/Arm3 出结果之前**） | 查新 PROCEED 7.8/10；新增紧邻：Recursive CLIP (arXiv:2610.34563)、ELT (2604.09168)、Iso-Depth (2604.21106)、LoopDVR、Vision-MoR。V4 主线见 §3；预登记 Go/Pivot/Kill 见其 §4.2 |
| Stage-1 四臂 | `outputs/engineer/STAGE1_DIAGNOSTICS.md` + `stage1_arm{0,1_align,1_phaseode,2_shallow8,3_amr}.json` | 见下表 |

### Stage-1 四臂（30ep，Global B=16，仅 938 步，seed17，fast_1view 98 例，零 KD）
| 臂 | 参数 | 在线 FG/Tumor | 98例 FG / Tumor / 边界召回 | 多模态 cos_attn/proj（验证16例） | 单窗加速 |
|---|---|---|---|---|---|
| Arm0 原生16 | 145.3M | 60.47/53.58 | **50.57 / 31.77 / 70.28** | 0.636/0.496（微调遗忘） | 1.00× |
| Arm2 同8块浅网 [0,1,3,6,9,11,14,15] | 73.5M | 54.28/41.74 | 44.34 / 27.13 / 67.02 | 0.552/0.429 | 1.95× |
| Arm1 Stage-1.1 无标签自对齐 1000步 | 73.7M | — | — | **L16 .9977/.9991；L8 .9972/.9990** | L8 1.87× |
| Arm1 PhaseODE 微调 L16 | 73.7M | 58.61/50.47 | 45.20 / 26.74 / 67.71 | 0.740/0.594 | 0.96× |
| Arm1 L10 / L8 | 同上 | — | 44.55/25.84 · 43.57/24.82 | ~0.742/0.597 | 1.54× / 1.87× |
| Arm3 AMR+路由 | 64.5M | 56.38/45.16 | 45.08 / 25.11 / 60.91 | 0.456/0.379 | 单窗1.52×，98例端到端 0.81× |

**main 裁决（writer 因配额未能出四臂后意见，以下为 main 基于证据的判断，待复核）：**
1. **AMR-Loop3D：KILL**（路由训练后召回 17.56→12.36%，Tumor 垫底，端到端反慢）。
2. **无标签循环自对齐：STRONG GO**（20 分钟、0 标签、0 配对文本，73.7M 半参数弹性底座与 145M 原底座余弦 ≥0.997）。这是目前最硬的贡献点。
3. **PhaseODE 分割微调：未达 writer 预登记 STRONG GO（需 98 例胜浅网 ≥+3.5pp）**，实际 +0.86pp FG、Tumor −0.39pp。在线（前景裁块）领先 +8.7pp Tumor 但整卷缩水，Kidney+Masses 在线 92.0→整卷 83.8（Arm0 仅 93.1→91.0）⇒ 疑背景窗假阳性/欠收敛。
4. 嫌疑病根：(a) 938 步太少（Arm0 也只有 50.6%，官方 15ep/3750 步即 64%）；(b) 60/20/20 多深度采样使 L16 仅 ~563 步；(c) 共享块每步被调用 r 次、梯度未 1/r 归一化；(d) 全微调把 cos_proj 从 .999 拉回 .594；(e) L8 与 L16 非前缀嵌套 ⇒ 早退需重算（0.85×）。
5. **审稿人必问、尚缺的对照**：“涨点是不是只来自无标签蒸馏？”⇒ 必须给**同 8 块浅网 + 同样 Stage-1.1 自对齐**、**同块 Cycle + 同样自对齐**两组对照。

## 3. 当前主线方法（writer V4，main 修订）
**Loop-COLIPRI**：8 个完整预训练块 `Prelude[0,1] → G1[3]^r1 → G2[6,9]^r2 → G3[11]^r3 → Coda[14,15]`（73.7M，−49.3%），逐步 LN + 可学习步长 + 3 个 rank-32 相变桥。
- **阶段一（Loop-Once）**：391 例无标签 CT，对齐冻结 COLIPRI-CRM（中间相 + 输出 dense cos + pooler cos；writer 建议再加自带 text_encoder 离线概念库关系 KL），多深度采样 ⇒ 通用弹性底座（**已验证**）。
- **阶段二（Transfer-Many）**：两种适配——(A) **冻结核心 + 按循环步索引的 Loop-LoRA（r=16，~2–3M）+ PatchDecode**：多模态零退化；(B) **全微调 + 1/r 梯度归一化 + 缓存 VLM 锚定正则**：冲分割上限且锁 cos_proj≥0.92。
- **推理**：改为**前缀嵌套 anytime 循环**（L8 状态可续跑到 L16，零重算），窗口级早退。
- 多任务评估（0 下载）：KiTS23 分割；COLIPRI text_encoder 零样本检索/提示分类；`/data2/primus-baseline/kits23/dataset/kits23.json` 临床标签线性探针（囊肿有无/ccRCC 亚型/ISUP 分级）；可选 BTCV/MSD Pancreas（<5GB）、MedMNIST3D。

## 4. 服务器现存资产（A6000s）
- `/data2/primus-baseline/loop-v2/stage1/arm1_aligned.safetensors`（阶段一底座，290MB）
- `/data2/primus-baseline/loop-v2/stage1/arm{0,1,2,3}/checkpoint_final.pt`（Stage-1 微调终点）
- `/data2/primus-baseline/loop-v2/stage1/official_foundation_embeddings_24.pt`（官方 CRM 24 裁块参照嵌入）
- 代码：`experiments/loop-v2/{infra,v3,stage1}/`（train.py/align.py/phase_model.py/evaluate.py/matrix.py…）
- 截至 10:20 PST 两卡均空闲。

## 5. 最新实证进展与两轮三方对抗审稿裁决（2026-12-10 10:42 PST）
- **两轮三方跨模型对抗审稿已完成**（汇总见 [ADVERSARIAL_AUDIT_SYNTHESIS.md](ADVERSARIAL_AUDIT_SYNTHESIS.md)；原始取证见 `engineer` [R1](../.aris/workbench/outputs/engineer/ADVERSARIAL_AUDIT_R1.md)/[R2](../.aris/workbench/outputs/engineer/ADVERSARIAL_AUDIT_R2.md)、`writer` [R1](../.aris/workbench/outputs/writer/ADVERSARIAL_AUDIT_R1.md) 及独立零历史 AC 审稿人报告）：
  1. **核心定性（`PARTIAL GO`：三大支柱仅第 1 支柱在 15ep 初步 work）**：
     - **已实锤（支柱 1 — 15ep KiTS23 深度恢复）**：在与 `S0/S2/S2a` 逐字节一致的样本流（`845c706b...`）与 98 例验证集（`1d6308cc...`，零泄漏）上，半参数 `S1c-L16`（`73.67M`，`-49.3%`）取得 **`76.56%` Mean FG / `63.58%` Tumor / `54.14%` `≤4cm` 小瘤**，显著击败同对齐 8 块浅网 `S2a-L8`（`67.68% / 52.00%`）：Mean FG **`+8.883 pp`**（配对中位差 `+3.096 pp`，95% CI **`[+6.37, +11.77]`**，$p=1.26\times 10^{-11}$，`82胜16负`）、Tumor **`+11.573 pp`**（CI **`[+8.06, +15.57]`**，$p=5.87\times 10^{-10}$），整卷背景误报体素降 `-56.8%`（`1.83M vs 4.23M`）。
     - **严正更正/撤回 4 项过度结论**：
       - ① **对 `145.3M` `S0`（`75.71% / 63.68%`）只能称“15ep 追平（parity）”，严禁称“反超”**：`ΔFG = +0.850 pp`（95% CI `[-0.94, +2.67]`，$p=0.297$ 跨零不显著；`Kidney+Masses` `26胜72负`，`S0` 边界召回 `89.23 vs 88.01%`、整例漏瘤 `5 vs 7` 例略优）。
       - ② **`S1c` 实跑代码与 `FINAL_PROPOSAL.md` 存在失配**：`e1_models.py` 中 `S1c` 仍继承 `PhaseODE`，含 **`171,072` 三座 rank-32 桥 + `41,472` 逻辑 LN（净增 `+27,648`）+ `13` 个 `δ/η`（较 `S2a` 净增 `+198,733` 参数）**，且旧 `L8`（`[3]|[6,9]|[11]`，`β=4,2,4`）**并非 `L16`（`β=1,1,1`）的可复用张量前缀**，`L12` 未测（测了 `L10`）；此外 `S1c` 独享了 `λ=0.1` 教师池化锚定与 `1/3` 核心梯度 hook（`S2a/S0` 均为 `λ=0`），使 `cos_proj=0.9058` 存在 100% 正则混杂。
       - ③ **撤回“Cyclic 精度击败 Staged `S1`”及“同墙钟预算”**：`S1` 在 Step 1250/1875/2500 在线验证均领先 `S1c`，仅因 `3,065 s` 时限在 `3,625/3,750` 步被杀（`S1c` 放宽至 `7,200 s`，总活动 `105.25 min`）；选 Cyclic 唯一正当理由是**前缀嵌套零重算**。
       - ④ **支柱 2（真加速）、支柱 3（多任务/VLM）与 150ep 长训抗反转目前仍为 `0%` 实证**：`E2` 尚未跑（争用卡上 `S1c-L16` `482.1s` 慢于空卡 `S0` `344.6s`）；KiTS23 `1mm` `E0` 零样本图文连原版 `COLIPRI-CRM` 也仅 `51.52%` AUROC（必须转战 `COLIPRI` 原论文 `2mm 192³` 胸部 `CT-RATE valid_fixed`）；15ep 时 `Cyst+ Dice` 仅 `2.2%–2.7%`（150ep 为 `53.26%`），囊肿觉醒期防 `H1` 反转必须单种子 150ep 实测。
- **重大工程利好（`engineer` R2 §三已核实）**：
  - `/data2/primus-baseline/loop-v2/stage2/cache/e1_train_targets/27f4533e...` **已完整存有 `3,750/3,750` 步增强教师池化向量（`53.47 MiB`，逐元素核对 `max_abs_diff = 0`）**！下一轮同数据流对照臂通过只读挂载即可 `3,750/3,750` 全命中，无需预计算。
  - 注意避坑：① 远端旧 `stage2/e2_models.py` 把 `Coda` 放进了前缀且先解码再门控，**不可复用**；② Tier-0 跳过背景窗时，因 `predict_case` 融合的是 **3 通道 pre-Sigmoid logits**，必须写入 `[-8.0, -8.0, -8.0]` logits **并照常累加 Gaussian 权重分母**（严禁写 `0` logits）。
- **待用户批准的 3-Gate 最短闭环实验路径**（详见 [ADVERSARIAL_AUDIT_SYNTHESIS.md](ADVERSARIAL_AUDIT_SYNTHESIS.md)）：
  - **Gate 1（`~2.2 h` 双空闲卡，`0 GB` 下载）**：单变量去混杂对照（`Arm A: S2a+0.1A`、`Arm B: S2a同初值无桥纯3×循环`、`S0+0.1A`）+ 100% 匹配提案的无桥真前缀 **`E2-Clean`（`L8/L12/L16`，`β≡1`，净增 `+29.4K` 参数）** + 独占空卡 98 例交错测速（`Fixed-L16` vs `2-Tier` vs `3-Tier` vs `S0`，目标 `≥1.40×` 且掉点 `≤0.5 pp`）。
  - **Gate 2（`~1.5 h`，`<25 GB` 流式）**：**`CT-RATE valid_fixed`**（`1,304` 例胸部 CT：18 类零样本/线性探针/报告检索）+ **`MSD Task06_Lung`** 跨器官 3D 分割迁移。
  - **Gate 3（`~3.3 h` 双卡）**：Seed-17 **`150ep`（`37,500` 步）** 囊肿觉醒期防 `H1` 反转终检。

## 6. 已知坑（勿重复）
- 训练必须开 `oversample_foreground_percent=0.33`（首次 Arm0 漏掉，Tumor 8%）。
- 不要用 CPU 跑实验；不要 batched_8view/FP16 重复测；不要 150ep（除非用户批准）。
- engineer 有“追加校验”倾向：每次派工写清墙钟上限与 One-Shot。
- herdr `--wait` 超时≠任务失败，先读 pane 与 outputs 再判断。
- 两项被证伪不可再提：零训练 Sequence≫Cycle（仅 3.37%）；零训练/可学习空间稀疏路由（AMR）。
