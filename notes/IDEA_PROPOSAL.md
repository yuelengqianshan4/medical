# Stage 1 决策简报：`Loop-COLIPRI` 预训练 3D 医学视觉 Transformer 循环化研究方案

> **决策状态**：**Stage 1 全部调研、三案构建、跨模型对抗评审与修订已收口，现停在最终审批闸口（尚未修改 `A6000s` 任何代码，尚未启动任何 Pilot 训练）。**  
> **核心战略定位**：响应您明确的“**一次循环化 → 迁移多个 3D 医学下游任务（分割 + 分类 / 图文检索）**”方向，所有核心设计均已去除分割专属拐杖，直接作用于任务无关的 `COLIPRI-CRM` 三维视觉编码器骨干（`PrimusV1-M`）。

---

## 一、现状简报：`A6000s` 基线实测、多模态资产与历史避坑清单

### 1. 服务器与资产现场实况（只读核查）
- **多模态底座资产已就位（关键利好）**：`/data2/primus-baseline/weights/model.safetensors` 共 **`581` 个张量**，**完整包含多模态双塔**：`image_encoder.backbone`（373）、`image_encoder.pooler`（4）、`image_encoder.projector`（2）、`softmax_temperature`（1）、`text_encoder.backbone`（197）、`text_encoder.pooler`（4）。这意味着**无需先下载海量新数据集，在首轮 3–8 分钟零训练探针中就能同步测定“稠密分割表征 + 全局图文对齐语义空间”的双重保持度**。
- **GPU 与存储硬约束（最新 2026-12-09 04:02 CST 采样）**：
  - `GPU 0`（RTX PRO 6000 96GB）：已被两个 `vLLM` 进程占 `86.3 GiB`，**当前仅余 `11.29 GiB`**（低于单卡基线峰值 `13.54 GiB`）；`GPU 1`：`100%` 满载（占 `76.2 GiB`，余 `21.15 GiB`）。**Stage 2 开训前必须复查 `nvidia-smi`，确保单卡空闲显存 `≥ 24 GiB` 且无并发计算任务。**
  - 根分区 `/` 仅余 **`55G`（97% 占用）**；`/data2` 余 **`1.6T`**（HDD 写速 `~200 MB/s`）。所有新产物、`PRIMUS_CHECKPOINT_SPOOL`、Inductor/Triton 编译缓存必须强制重定向至 `/data2/primus-baseline/loop-v2/`。
- **现有数据与冻结基线**：`/data2/primus-baseline` 当前仅有 `Dataset220_KiTS2023`（fold 0：391 训 / 98 验，折内 1mm 预处理 21.4 GiB）。3 种子 150 轮冻结基线（`s17/29/43`）：Mean FG Dice **`87.62% ± 0.20`**（Kidney+Masses `96.88%`、Masses `84.20%`、Tumor `81.80% ± 0.69`、Mean NSD `80.84%`；单卡 150ep 训练 `~2.5h` + 98 例 8 视图滑窗验证 `~47.5 min` = `~3.3 GPU·h`）。

### 2. 基线核心痛点与历史 Loop 实验教训（严禁重踩）
- **架构与算力解剖**：`PrimusV1-M`（16 层 EVA Block，`D=864`，12 头 3D-RoPE，SwiGLU `H=2304`，`160³ → 20³=8,000` tokens，总参 `145.29M`，其中 16 个 EVA 块占 **`98.86%`**，无跨尺度跳连）。单裁块 `2.932 TMAC` 中 **`60.35%` 耗在 `N=8,000` 二次方全注意力（`QKᵀ+AV`）**。实测每块含 23 张量，**关键源码细节：`mlp.norm[2304]` 与 `attn.norm[864]` 均存在，且 `k_proj` 无 bias**。
- **核心误差锚点**：① **Tumor↔肾实质交界混淆占 Tumor Dice 缺口 `62%–66%`**（约 90% 在 5mm 内，`1.15–5mm` 带内漏分 **`76.7%–77.9%` 来自已部分命中的病灶**）；② `≤4 cm` 小肿瘤（60/98 例）仅 `~78.1%`；③ `case_00417`（9.3 cm）占位准（`94.5%`）但易发生 **Tumor→Cyst 类别漂移**。
- **仓库已证伪的历史坑（全面规避）**：
  1. **H1 末段硬共享（`0..11 + [12,15]×2`）**：**15ep warmup 终点出现假阳性（`+0.65 pp`）**，150ep 收敛后反跌 `-0.245 pp`、输同初值非共享 `-0.394 pp`，且 `case_00417` Tumor 崩至 **`10.18%`**；非共享尾部副本分化达 `34.4%–40.6%` $\Rightarrow$ **必须保留独立 Coda 语义层，且 Pilot 必须跑完整峰值→衰减闭环日程**；
  2. **Relaxed-init 通道低秩 `r=16` SVD-LoRA**：仅恢复 `16.13%` 权重残差能量，初始特征 L2（`0.203`）全败于简单抽层（`0.172`）$\Rightarrow$ **通道低秩截断对 3D ViT 失效**；
  3. **Half-Param 直接抽层 `(5,9,13)` + 跨遍 K/V 复用**：微调前特征 L2 恶化至 **`0.48500`**，跨遍直接复用首遍 K/V 仅省 `3.67%` FLOPs 且 `V` 相对 L2 漂移高达 **`0.80–1.01`** $\Rightarrow$ **真提速只能靠减少有效层数或物理收缩序列长度 $N$**；
  4. **Middle 中段共享（`0..5 + [6,9]×2 + 10..15`）**：15ep 取得 `+2.09 pp`（vs 基线）与 `+7.27 pp`（vs 同初值非共享），但尚未跑 150ep 且仅减参 `12.4%`、零推理加速。

---

## 二、跨模型对抗评审（Round 3 → Round 4）核心攻防结论

Round 3 由 **`engineer`（Codex / GPT-6.2-Astra，源码与预算实证核查）** 与 **独立全新上下文审稿人（Fresh Reviewer，CVPR/ICLR/MICCAI kill-argument 视角）** 并行挑刺，随后 `writer` 在 Round 4 完成了全面修订（[CANDIDATE_PROPOSALS_V2.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/writer/CANDIDATE_PROPOSALS_V2.md)）。最关键的五项攻防修正如下：

1. **净化教师蒸馏归因污染**：Round 3 指出在 30ep 短训中混用 150ep 冻结 `s17` 教师（甚至三教师集成）会导致无法区分 Born-Again KD 与循环结构本身。**V2 修订**：首轮 Pilot 主对照统一采用**零教师 KD（纯 `COLIPRI-CRM` 权重继承 + 标准 `Region Dice + BCE` + 30ep 闭环衰减）**；严禁三种子集成蒸馏；单教师 `s17` 蒸馏降级为 Stage 2 全对照臂对齐的次级消融。
2. **修复 `SymBasis-Loop3D` 源码级置换漏洞与深度秩表述**：`engineer` 与 `main` 实测 `model.safetensors` 抓出 `EvaBlock` 含 `mlp.norm[2304]` 与 `attn.norm[864]`。**V2 修订**：补齐全部 23 张量精确同步置换与逆置换/分级数值容限单测；区分“深度子空间维数 $B=3$”与“通道高秩”；按张量族独立拟合 $\boldsymbol{\alpha}^{(s)}(t)$ 并增加**离散最优系数上限**及 **`Unaligned Basis Sharing` / `Untied-12`** 杀手对照。
3. **重构 `FocusLoop-3D` 深度配比、物理密度偏置与任务无关选点**：Round 3 指出原版 9 满块占比过大（稀疏块仅占 5.3% MAC）、KiTS 3 类 `CoarseProbe` 无法迁移分类/检索、且 `1,000` stride-2 锚点存在 8 倍 Softmax 空间密度偏置。**V2 修订**：重构为 **7 满块（`64.55M`, `-55.6%` 参数）+ 9 稀疏聚焦块（$r=2..4$，`14.247 GMAC`/块，总 MAC `-51.6%`）**；改用**编码器原生无监督三维潜显著性选点**；引入精确立方体未选重数偏置 $+\gamma_h \ln(m_c)$（$m_c = 8 - k_c$，总权严格守恒 8,000）与向量门（`7,776` 参数，修正原 747K 笔误）及 `BridgeLN`。
4. **正式撤回 `RC-Loop3D` 不成立的 `0.5%` CRC 统计上界并将其降级为 #3 / 外挂**：`engineer` 数学证明以患者为单位、30–40 例下 split CRC 零经验误差下限即达 **`2.44%–3.23%`**（达 0.5% 至少需 199 例完全独立校准患者），且 Fresh Reviewer 指出“非循环早退同样加速”难以抵御 *Why-Loop* 击杀。**V2 修订**：撤回 0.5% CRC 声明，重构为**编码器原生潜收敛度 View-0 八视图统一早退**（零 Coda 重算、零 `211 MiB` 缓存），降级为第 3 备选或直接挂载到 `SymBasis-Loop3D v2` 作为推理期弹性深度控制器。
5. **修正墙钟预算与 Amdahl 折算**：修正原版把“20 例”误按 20 裁块计时的错误（最少 20 例也有 663 窗），改为**精确锁定 400 原始窗哨兵**；全部效率预期按含 `~25%` 非编码器固定开销的 Amdahl 公式保守折算，保证每个 Pilot 慢端上限 `< 6,300 s < 7,200 s`。

---

## 三、推荐 Top 2 方向（高度契合“一次循环化 → 多任务迁移”）

| 排名 | 推荐方案 | 核心创新与多任务迁移契合度 | 独立参数 / 真实墙钟预期 | 顶会目标与核心风险 |
| :---: | :--- | :--- | :--- | :--- |
| **Top #1（主推 · 最高 ICLR/CVPR 通用底座上限 & 最高 ROI）** | **`SymBasis-Loop3D v2`**<br>*(23 张量精确置换对齐 + 深度轴 3 基底连续轨迹循环)* | **最契合“一次循环化 `Loop-COLIPRI` → 多任务迁移”**。在纯预训练权重流形上将中段 12 层折叠为 3 个全秩深度基底 $W^{(s)}(t)=\sum_{b=1}^3\alpha_b^{(s)}(t)\tilde{V}_b^{(s)}$，零分割头耦合，一套权重同时输出 `R=8`（12 层快档）与 `R=12`（16 层满档），无缝接分割 `PatchDecode` 与原 `COLIPRI pooler/projector + text_encoder`（分类/零样本检索）。 | **`64.53M`（`-55.6%`）**<br>快档 `R=8` 预计提速 `~1.18×–1.23×`；若后续叠加 `RC v2` 窗口弹性调度 $R\in\{4,12\}$ 可推至 `~1.45×+` | **目标：ICLR / CVPR**<br>风险：12 层跨越浅深语义，3 基底能否把 L2 压过门控；**好在只需 3 分钟零训练探针即可当场定生死（0 GPU·h 止损）！** |
| **Top #2（强力并行备选 / 3D 物理计算突破）** | **`FocusLoop-3D v2`**<br>*(任务无关三维潜显著性稀疏 Query 循环 + 重数对数偏置)* | **正面击穿 `60.35%` 二次方全注意力墙与 5mm 边界瓶颈**。`7` 满块（全局扫描+Coda）+ `9` 稀疏块（`K=1,024` 活跃 Query 注意 `M=2,024` 新鲜晶格锚点+高显著点，配精确体积重数偏置 $\ln m_c$）。V2 去除 KiTS 分割标签选点后，同样具备多任务迁移潜力（自动聚焦病灶区服务分割与分类/检索）。 | **`64.55M`（`-55.6%`）**<br>固定削减 **`51.6%` MACs**；**训练与推理双向真实提速预期 `~1.42×–1.58×`** | **目标：CVPR / MICCAI / ICLR**<br>风险：带加性偏置的非方形 SDPA 在 PyTorch 2.10 下能否命中融合内核，以及零标签首遍选点对 `≤4 cm` 小肿瘤的体素召回能否 `≥92%`；**同样只需 5 分钟零训练探针即可先验把关！** |

> **关于方案三（`RC-Loop3D v2`）**：不建议作为独立第一顺位主文（易被 `Untied Early-Exit` 反杀），但保留为 **`SymBasis-Loop3D v2` 推理期正交加速模块**（利用其天然连续深度 $W(t)$ 实现窗口级 $R \in \{4, 8, 12\}$ 弹性停算）。

---

## 四、建议的第一步轻量 Pilot 验证方案（“先花 8 分钟零训练定生死，再跑 ≤1.75h 闭环短训”）

为了把 `A6000s` 算力 ROI 拉满、绝不盲目烧卡，建议将 Stage 2 首轮验证拆为**严格递进的两小步**：

### 第一步：8 分钟零训练前置证伪门控（Stage-0，0 GPU·h 训练消耗）
在**不改原训练流程、零训练微调**的前提下，直接用官方 `COLIPRI-CRM`（`model.safetensors`）在 `A6000s` 跑两个轻量脚本（总计 `≤ 8 分钟`，甚至可先在 CPU 或空闲单卡瞬间跑完）：
1. **`SymBasis-Loop3D v2` Stage-0（`≤ 3 min`）**：
   - 在与历史 `half-init.json` **完全一致的 4 个训练裁块**（`pass-depth/cases.json`）+ 8 个独立稳定性裁块上依次测：① 23 张量精确置换与逆置换单测（FP32 `rel L2 < 1e-6`）；② `Half-Param (5,9,13)`（复核 `0.48500`）vs `Unaligned B=3` vs **`Aligned B=3`（离散最优 & 连续多项式）** 的末端特征 L2；③ 冻结 `image_encoder.pooler → projector` 的**多模态视觉向量余弦相似度 $\cos_{\text{VLM}}$** 与文本提示词相似度秩相关。
   - **过关铁线（三项全满足才进训练）**：特征 L2 **`< 0.291`**（比 `Half` 降 `≥ 40%`）**AND** 比未对齐 `Basis Sharing` 再降 **`≥ 15%`** **AND** $\cos_{\text{VLM}} \ge 0.95$。
2. **`FocusLoop-3D v2` Stage-0（`≤ 5 min`）**：
   - 依次测：① 稠密极限 `K=M=8000` 前反向等价单测（`rel L2 < 1e-6`）；② 非方形 `1024×2024` + 重数偏置 SDPA 实际命中的 PyTorch 2.10 内核、零图断裂与含 `gather/scatter` 的单裁块真实前向提速（**过关线：`≥ 1.35×`**）；③ 40 例含病灶裁块上零标签潜显著性对 `1.15–5mm` 肿瘤边界与 `≤4cm` 小肿瘤体素的召回率 vs 随机/Oracle 上限（**过关线：召回 `≥ 92%` 且 $\cos_{\text{VLM}} \ge 0.93$**）。

### 第二步：单次 `≤ 1.75 小时` 零 KD 闭环短训 Pilot（Stage-1，仅跑通过 Stage-0 的优胜方案）
- **前提门控**：确认 `A6000s` 有至少 1 张干净空卡（空闲显存 `≥ 24 GiB`、利用率 `0%`），所有输出与编译缓存落盘 `/data2/primus-baseline/loop-v2/`。
- **统一公平配方**：**30 伪轮（`7,500` 步 = 3 轮 warmup 至 `1e-4` + 27 轮完整衰减至 `1e-6`）**，**零教师 KD**（纯 `COLIPRI-CRM` 权重继承 + `Region Dice + BCE`），种子 `17`，单卡 batch 2；每个独立臂慢端上限 `5,900–6,280 s`（`< 7,200 s`）。
- **核心配对检验指标**：Mean FG Dice、Tumor Dice、`1.15–5mm` 已命中病灶边界带漏分、`case_00417` `tumor→cyst` 哨兵、`≤4cm` 小肿瘤零重叠数、98 例 8 视图真实墙钟秒数（`win/s`）、以及 `COLIPRI pooler/projector` 多模态语义保持度；同步补齐对应杀手对照（`SymBasis` 配 `Half-Param` / `Unaligned Basis` / `Untied-12`；`FocusLoop` 配 `7 层 R=1` / `16 层全稠密共享` / `同掩码非共享`）。
- **后续正式版多任务路线（通过 Stage-1 后展开）**：150 轮 × 3 种子完整收敛复核 + 补齐至少 1 个稠密多器官 3D CT 分割数据集 + 利用同一 `Loop-COLIPRI` 编码器接 `pooler/projector + text_encoder` 评测 **3D CT 分类与零样本跨模态图文检索**。

---

## 五、请您拍板（Stage 1 审批闸口）

请确认以下三项决策，我收到您的回复后才会启动代码修改与远端运行：
1. **方向选择**：是否批准按 **Top #1 `SymBasis-Loop3D v2` + Top #2 `FocusLoop-3D v2`** 的双轨顺位，先执行 **8 分钟 Stage-0 零训练前置门控**（两者都零成本快检，谁过关谁进 Stage-1；若双双过关则优先推进您偏好的 `SymBasis-Loop3D v2` 或双线推进）？
2. **GPU 资源安排**：目前 `A6000s` GPU 0 被两个 `vLLM` 占到仅余 `11.29 GiB`、GPU 1 满载。Stage-0 的 3 分钟 `SymBasis` 探针可以直接在 CPU 上跑（不依赖空闲 GPU），但 `FocusLoop` 内核测速与 Stage-1 训练需要腾出至少 1 张 `≥ 24 GiB` 空闲卡——您希望我现在先只跑不占卡的 CPU 探针，还是等您/机器释放出一张 GPU 后一并执行？
3. **执行分工**：刚才 `engineer`（Codex `w1:p2`）已能直接只读访问 `A6000s`，第二阶段写代码与 `A6000s` 调度继续由 `engineer` 主导实施、`main` 负责验收与多任务规划，是否确认？

---

### 本阶段全部可溯源产物索引
- 基线实测与历史实验复盘：[outputs/engineer/BASELINE_STATUS.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/BASELINE_STATUS.md)（原始快照：[notes/A6000S_INSPECTION_SNAPSHOT.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/notes/A6000S_INSPECTION_SNAPSHOT.md)）
- 文献谱系与审稿红线：[outputs/writer/LIT_LANDSCAPE.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/writer/LIT_LANDSCAPE.md)
- 初版三案：[outputs/writer/CANDIDATE_PROPOSALS.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/writer/CANDIDATE_PROPOSALS.md)
- Round 3 工程挑刺：[outputs/engineer/CRITIQUE_ROUND1.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/CRITIQUE_ROUND1.md)
- Round 3 独立顶会审稿人评审：[notes/FRESH_REVIEWER_ROUND1.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/notes/FRESH_REVIEWER_ROUND1.md)
- Round 4 完整修订定稿：[outputs/writer/CANDIDATE_PROPOSALS_V2.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/writer/CANDIDATE_PROPOSALS_V2.md)
