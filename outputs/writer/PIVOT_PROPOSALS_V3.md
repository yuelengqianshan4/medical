# Stage-0 实证证伪后精修方案（V3）：面向 `Loop-COLIPRI` 多模态三维基座的双轨循环化创新方案

> **文档定位**：基于 `A6000s` (Blackwell GPU 1) 刚刚回传的零训练实测证据（[STAGE0_RESULTS.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/STAGE0_RESULTS.md)、`stage0_symbasis.json`、`stage0_focusloop.json`）及历史正信号资产（[BASELINE_STATUS.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/BASELINE_STATUS.md)），对已证伪路径完成彻底止损，围绕**“任务无关的一次循环化 → 多任务迁移（`Loop-COLIPRI`：3D 分割 + 3D 分类 / 零样本图文检索）”**凝练出 **2 个机制正交、直击 `COLIPRI-CRM` 真实物理结构、且均可在 GPU 1 上 `≤ 2 分钟` 完成 Stage-0 v3 前置核验**的顶会（ICLR / CVPR / MICCAI）候选方案。

---

## 0. Stage-0 实测数据的三项核心物理发现（从失败中提炼的硬核地基）

深入剖析 `stage0_symbasis.json` 与 `stage0_focusloop.json` 原始张量记录，两条原方案的失败揭示了预训练 3D 多模态 ViT（`COLIPRI-CRM`）最本质的三条结构定律：

1. **定律一（权重空间近正交 vs. 完整算子局部可循环）**：
   - 即使经过 23 张量精确匈牙利置换对齐（单块 FP32 `rel L2 = 7.75e-8`），`COLIPRI-CRM` 第 `2..13` 层在欧氏权重空间仍呈**近似平坦的各向同性正交谱**（如 `q_proj.weight` 前 6 个奇异值为 `[33.73, 32.58, 32.14, 31.64, 31.46, 31.21]`，`B=3` 仅捕获 `31.04%` 能量）。任何跨层线性权重平均或低秩静态基底（`SymBasis` `L2=0.592, cos_attn=0.552`；`Relaxed-init r=16` `16.13%` 能量）都会严重破坏非线性算子流形——**远不如保留完整预训练层**（`Half-Param` 简单抽三层即有 `L2=0.485, cos_attn=0.865, cos_proj=0.924`；局部中段共享 `Middle [6,9]×2` 更达 **`L2=0.1727`** 且 15ep 实测 **Mean FG `+2.09 pp` / 对非共享 `+7.27 pp`**）。
   - **铁律**：**绝不在权重空间做跨层线性混合或低秩截断；循环单元必须完整继承原预训练层的高秩非线性算子**。
2. **定律二（硬冻结 `6,976` 个背景 Token + 零初值门 = 深度截肢与大病灶天花板）**：
   - `stage0_focusloop.json` 的 40 例阳性 Token 分布揭示：`tumor` 阳性 Token 数为 `min=16, median=88, p90=678, max=2,322`（3 例巨型肿瘤 `>1,024` 导致固定 `K=1,024` 的 **GT 理论召回上限仅 `82.22%`**），而 **`tumor_boundary (1.15–5mm)` 最大仅 `1,152`（`p90=498`），`small_tumor (≤4cm)` 最大仅 `88`，`cyst` 最大仅 `618`**！
   - 同时，`FocusLoop v2` 零训练 `cos_attn` 跌至 `0.633` 的直接根因（见 `STAGE0_RESULTS.md` L104）是：**零初值门 $\alpha=0$ 在初始化时直接将后 9 个稀疏块清零（整网退化为 7 层残缺网络）**，且浅层无监督特征梯度被胸廓肋骨/肠气/体表空气的高 HU 边缘劫持，导致软组织肿瘤（`30.29%`）与均质低对比囊肿（`10.49%`）严重漏选。
   - **铁律**：**不能将非焦点 Token 物理冻结在浅层，更不能用 $\alpha=0$ 截断初始积分深度；必须让全部 `8,000` 个体素块都走完完整深度（粗尺度演化 + 细尺度边界精修耦合），且显著性必须引入多尺度残差与 `COLIPRI` 原生语义先验**。
3. **定律三（已获实测验证的王牌硬件资产）**：
   - **增广通道（Augmented-K）非方形/稀疏 SDPA** 已在 Blackwell GPU 1 上实测 **100% 命中 `FlashAttention`、0 图断裂、FP32 精度等价（`3.05e-7`）、B1 单窗编码器真提速 `1.77×–1.80×`、B2 训练前反向真提速 `1.85×` 且训练显存峰值直降 `41.0%`（`9.82 → 5.79 GiB`）**！这一硬件级加速原语必须在新方案 A 中全额继承并发挥最大威力。

---

## 1. 双轨 V3 候选方案总览对比

| 维度 | 方案 A：`AMR-Loop3D`（自适应多重网格残差提升循环 Transformer） | 方案 B：`PhaseODE-COLIPRI`（功能相变分期单调循环与跨模态自对齐基座） |
| :--- | :--- | :--- |
| **切入正交轴** | **三维空间多分辨率耦合场（Spatial Multigrid）+ FlashAttention 稀疏核** | **深度动力学相变轨迹（Depth Dynamical Flow）+ 无标签跨模态基座自蒸馏** |
| **如何根治 Stage-0 败因** | **零冻结 Token、零深度截肢**：`10³` 粗网格携带全部巨型肿瘤内部与全局背景走完满深度（GT 覆盖率 **100%**，保住 `cos_VLM`），`K_fine=1,536` 细网格（超过 40 例边界最大值 `1,152`）专攻子格异质边界，由 **子格 Haar 方差 + 原生冻结 `COLIPRI AttentionPool1D` 语义亲和度** 动态引导 | **零权重平均、零锯齿倒退冲击**：剖析 `Half` (`[5,9,13]×4` 产生 `13→5` 跨相变倒退冲击，`L2=0.485`) vs `Middle` (`0.173`) 鸿沟，通过 DP 求解单调连续相变分期 `[Prelude → G₁^r₁ → G₂^r₂ → G₃^r₃ → Coda]` + **积分步长守恒 ODE 缩放 $\tau_m/r_m$**，支持单权重 $L_{\text{eff}} \in [8, 18]$ 连续弹性推理 |
| **独立骨干参数 / MACs** | `8` 个完整预训练块（总参 **`73.51M`，`-49.4%`**；或 `7` 块 `64.53M` `-55.6%`）；编码器 MAC **`-45.6%`** | `8` 个完整预训练块（内嵌已验证 `[6,9]` 中段核心，总参 **`73.70M`，`-49.3%`**）；弹性快档 MAC **`-50.0%` / `-25.0%`** |
| **多任务迁移能力 (`Loop-COLIPRI`)** | 100% 任务无关：输出完整 16 层演化的 `[B, 8000, 864]` 稠密晶格，无缝接 `PatchDecode`（分割）与 `pooler/projector + text_encoder`（分类/零样本检索） | 先在 391 例**无标签** CT 上用冻结 `COLIPRI-CRM` 做 12 分钟跨模态+多深度轨迹自对齐，产出一个通用弹性权重，零修改同时迁移分割、分类与图文检索 |
| **GPU 1 Stage-0 v3 验证耗时** | **`≤ 90 秒`**（复用已验证 BF16 `Augmented-K` 单图 + 40 例覆盖与 `cos_VLM` 复测） | **`≤ 75 秒`**（GPU 1 批量扫描单调相变拓扑 + 12 例 `L2`/`cos_VLM` + 弹性测速） |

---

## 2. 方案 A：`AMR-Loop3D` —— 基于增广通道 FlashAttention 的三维自适应多重网格残差提升循环基座

### (1) 一句话杀手级动机
> **三维 CT 体数据不需要“丢弃/冻结”任何体素（那会导致大肿瘤截断与全局多模态语义坍缩），而是需要借用计算流体力学中的自适应网格细化（AMR）思想：用 `1,000` 个 `16 mm` 粗晶格均值携带整幅三维体积（含巨型肿瘤核心与器官上下文）完整跑满 16 层演化，同时将 `1,536` 个 `8 mm` 细晶格自由度动态投放至子格高方差边界与 `COLIPRI` 原生语义显著区，通过已实测 `1.8×` 提速的增广通道 FlashAttention 实现“100% 体积满深度演化、45.6% 算力削减、49.4% 参数压缩”。**

### (2) 精确模块公式、参数量与 FLOPs 账本

#### A. 完整算子继承拓扑（消除 $\alpha=0$ 深度截肢）
- **骨干组成（`8` 个完整高秩 `COLIPRI-CRM` 预训练块，总分割参数 `73.55M` [减参 `49.38%`]；纯视觉编码器 `72.34M`）**：
  - `Prelude`：`blocks[0..2]`（`3` 个全网格 `N=8,000` 稠密块，建立稳定的中浅层软组织对比度表征，避开第 1 层后的肋骨/空气边缘噪声）；
  - `Shared Multigrid Core`：`blocks[5, 8, 11]`（`3` 个完整共享块，循环 $R=3$ 遍：第 $r=1$ 遍可跑全网格 `8,000` 或多重网格；为最大化已验证内核收益并保持初值连续，**第 $r=1$ 遍跑全网格 `8,000` 全局耦合，第 $r=2, 3, 4$ 遍跑 `3` 遍多重网格 `2,536 × 2,536` 增广通道 FlashAttention** = 共 12 次核心调用）；
  - `Untied Coda`：`blocks[14..15]`（`2` 个全网格 `N=8,000` 独立块，保护 `case_00417` 肿瘤/囊肿精细分类与 `pooler` 末端分布）。
  - *注*：亦可在 Stage-0 v3 同脚本并测 `7` 块极简版 `blocks[0..1] + [4,7,10]×4 + [14..15]`（`64.56M`，减参 `55.6%`），择优录取。
- **步条件化与非零积分步长（严禁 $\alpha=0$ 截断！）**：
  核心块在每遍使用独立的轻量外层 `Loop-LN`（`norm1/norm2` 仿射，初值直接拷贝自对应深度原层 `blocks[5..13]`！）与 **ODE 步长标量 $\beta^{(r)}$（初值设为 $\frac{9}{3 \times 4} = 0.75$，而非 `0`！）**，保证零训练初始化时全部 16 层等效深度完整贯通！新增参数仅 `3 遍 × 3 块 × (2×1728 + 2×864 + 1) ≈ 46.7K`（占全网 **`0.063%`**）。

#### B. 无损三维多重网格 Haar 分解与残差提升（Lossless 3D Multigrid Haar Lifting）
将 `20 × 20 × 20 = 8,000` 个 Token 划分为 `C = 1,000` 个互不相交的 `2 × 2 × 2` 宏体素格 $\{C_c\}_{c=1}^{1000}$（每格物理尺寸 `16³ mm³`）：
1. **无标签“子格截断误差 + `COLIPRI` 原生语义亲和度”双驱动态选点（每遍 $r \in \{2,3,4\}$ 动态重评）**：
   对每个细网格 Token $i \in C_c$，令其所属宏格均值为 $\bar{\mathbf{U}}_c^{(r-1)} = \frac{1}{8}\sum_{j \in C_c} \mathbf{H}_j^{(r-1)}$。直接调用 `model.safetensors` 中现成冻结的 **`image_encoder.projector` (`864→768`) + `image_encoder.pooler` (`12` 头 `AttentionPool1D`)** 计算原生跨模态注意力权重 $a_i^{(r-1)} = \frac{1}{12}\sum_{h=1}^{12} \text{Attn}_h\big(\mathbf{q}_{\text{mean}}, \mathbf{k}_i^{(r-1)}\big)$（开销仅 **`0.018 GMAC` = `< 0.15 ms`**！）：
   $$s_i^{(r)} = \text{ZScore}\!\Big(\underbrace{\big\|\mathbf{H}_i^{(r-1)} - \bar{\mathbf{U}}_{c(i)}^{(r-1)}\big\|_2}_{\text{子格内部 8mm 高频边界异质度 (AMR 误差)}}\Big) + \lambda_{\text{sem}}\,\text{ZScore}\!\Big(\underbrace{\log\big(a_i^{(r-1)} + \epsilon\big)}_{\text{COLIPRI 原生放射学语义焦点 (抑制空气/骨骼伪影)}}\Big)$$
   从中选出静态长度 **`K_fine = 1,536`**（占全网 `19.2%`，严格大于 40 例审计中最大肿瘤边界 Token 数 `1,152`！）的细粒度集 $\mathcal{F}_r = \text{TopK}(s^{(r)}, 1536)$。
2. **精确体积守恒的对称方阵 `2,536 × 2,536` 增广通道 FlashAttention**：
   对每个宏格 $C_c$，设其中入选 $\mathcal{F}_r$ 的细 Token 数为 $k_c = |C_c \cap \mathcal{F}_r| \in \{0,\dots,8\}$，则未入选剩余重数为 $m_c = 8 - k_c \in \{0,\dots,8\}$。定义宏格余量代表态 $\mathbf{U}_c^{\text{rem}}$（$m_c>0$ 时取格内 $m_c$ 个未入选 Token 的均值，3D RoPE 取宏格中心/偶数锚点相位；$m_c=0$ 时置零并在增广键通道赋 $-\infty$ 屏蔽），与 `1,536` 个细 Token 拼成**固定静态形状联合序列** $\mathbf{X}^{(r-1)} = [\mathbf{U}^{\text{rem}};\, \mathbf{H}_{\mathcal{F}_r}^{(r-1)}] \in \mathbb{R}^{B \times 2536 \times 864}$。
   - **增广通道精确积分（复用 Stage-0 已验证内核）**：重数向量 $\mathbf{m} = [m_1,\dots,m_{1000}, 1,\dots,1]$ 恒满足 $\sum_{m_c>0} m_c + 1536 \equiv \mathbf{8,000}$。按 Stage-0 已通过验证的 **Augmented-K** 方法将 $(\mathbf{q}_{\text{aug}}, \mathbf{k}_{\text{aug}})$ 扩充常数/对数重数通道（补齐至 TensorCore 对齐的 `80` 维/头），在 `2,536 × 2,536` 方阵上**纯无掩码运行 `FlashAttention`**，经共享 `EvaBlock`（注意力 + `SwiGLU`）一步算出联合增量 $[\Delta \mathbf{U}^{(r)};\, \Delta \mathbf{H}_{\mathcal{F}_r}^{(r)}]$！
3. **无损 Haar 残差提升写回（100% 体素更新 + 8mm 高频细节零抹除）**：
   $$\mathbf{H}_i^{(r)} = \begin{cases} \mathbf{H}_i^{(r-1)} + \beta^{(r)} \Delta \mathbf{H}_i^{(r)}, & i \in \mathcal{F}_r \quad (\text{精确 } 8\text{mm 细网格边界/小病灶精修}) \\ \underbrace{\big(\mathbf{H}_i^{(r-1)} - \mathbf{U}_{c(i)}^{\text{rem}}\big)}_{\text{无损保留早期 } 8\text{mm 子格高频细节}} + \big(\mathbf{U}_{c(i)}^{\text{rem}} + \beta^{(r)} \Delta \mathbf{U}_{c(i)}^{(r)}\big) = \mathbf{H}_i^{(r-1)} + \beta^{(r)} \Delta \mathbf{U}_{c(i)}^{(r)}, & i \notin \mathcal{F}_r \quad (\text{16mm 语义同步推进至满深度!}) \end{cases}$$

#### C. 精确 MAC / FLOPs 账本（严格按 `experiments/model_cost.md` 口径）
- **单个 `2,536 × 2,536` 多重网格块**（`N_act = 2,536, D = 864, H = 2,304`，含增广头维 `80`）：
  - `QKV + Out` 投影（`4 N_act D²`）：`7.573 GMAC`；
  - `SwiGLU`（`3 N_act D H`）：`15.145 GMAC`；
  - `Augmented-K FlashAttention`（`2 N_act² (12 × 80)`）：`12.349 GMAC`（标称 `D=864` 为 `11.113 GMAC`）；
  - **单块合计 = `35.067 GMAC`**（仅为原生稠密块 `182.26 GMAC` 的 **`19.24%`**，单块算力削减 **`5.20×`**！）。
- **整网单次 `160³` 裁块总 MAC**（以 `8` 块拓扑：`6` 次全网格稠密调用 [`Prelude 3 + Core r=1 (3) + Coda 2` = `8` 次稠密块？勘误：`Prelude[0..1](2) + Core[4,7,10](r=1 稠密, 3) + Core(r=2..4 多重网格, 9) + Coda[14..15](2)` = **`7` 稠密块 + `9` 多重网格块**；若 `Prelude[0..2](3)` 则 `r=1..3` 全部跑多重网格或 `r=1` 稠密 + `r=2,3` 多重网格 = `8` 稠密 + `6` 多重网格]）：
  - **主推配比（`7` 稠密块 + `9` 多重网格块，共 `16` 层满有效深度，独立参数 `64.58M` [`-55.55%`]）**：`7 × 182.26 (1,275.82) + 9 × 35.067 (315.60) + Stem/Dec (15.91)` = **`1,607.33 GMAC`（较原生 `2,932.1 GMAC` 净削减 `45.18%` MACs，预期 GPU 1 稳态编码器真实加速 `~1.55×–1.68×`！）**。

### (3) 与近邻顶会论文的硬核差异表（Novelty Boundaries）

| 近邻文献 | 发表渠道 | 核心机制 | `AMR-Loop3D` 的本质可验证差异（Hard Delta） |
| :--- | :--- | :--- | :--- |
| ***Vision-MoR*** *(He et al.)* | **AAAI 2026** | 2D ViT 从零训练，移位窗口路由器对简单 Patch 执行**永久早退（冻结停算）** | **物理机制相反**：`Vision-MoR` 硬冻结早退 Patch——我们已在 Stage-0 实证该策略在 3D CT 大肿瘤上触发 `<83%` 召回天花板与多模态池化坍缩（`0.633`）。`AMR-Loop3D` **零冻结体素**，通过**粗-细双晶格 Haar 残差提升**让 100% 体素跑满 16 层，且支持预训练 3D 多模态基座无损继承。 |
| ***Token Merging (ToMe)*** *(Bolya et al.)* | **ICLR 2023** | 非循环 2D 分类 ViT 中不可逆合并相似 Token + 比例注意力 `softmax(QKᵀ + log s)` | ① 明确引用 `ToMe` 的比例对数质量思想，但 `ToMe` 不可逆吞并 Token 会摧毁 3D 体素分割必需的 `20³` 稠密空间网格；② `AMR-Loop3D` 每次循环保留精确子格高频残差 $\mathbf{H}_i - \mathbf{U}_c^{\text{rem}}$ 实现**可逆无损提升**，并用 **增广通道（Augmented-K）** 避免显式掩码以 100% 命中 `FlashAttention`。 |
| ***LoopDVR*** *(Liang et al., `arXiv:2611.32067`)* | **Nov 2026** | 2D 密集识别预训练 ViT 分组硬共享 + 逐层 `Loop Adapter` + DINOv3 蒸馏 | `LoopDVR` 全程在全序列稠密网格运行（**`0%` 注意力加速**，仅减参 ~28%），且逐层独立 Adapter 锁死固定展开深度；`AMR-Loop3D` 减参 **55.6%**、削减 **45.2% MACs**（实测级 FlashAttention 真加速），并同步保持 3D VLM 图文对齐空间。 |

### (4) GPU 1 上 `≤ 2 分钟`（实算 `~80 秒`）的 Stage-0 v3 零训练证伪门控
> *耗时校准*：`STAGE0_RESULTS.md` 中 Stage-0B 耗时 485s 的 88%（424.7s）花在了对 12 种冗余精度/掩码变体的逐一冷编译上，而 **40 例完整体素+语义审计仅耗时 `52.12 秒`、单套 BF16 增广通道编译仅 `~22.6 秒`**！Stage-0 v3 只编译已胜出的 **BF16 Augmented-K 单路径**，总耗时严格 **`~80 s < 120 s`**！

1. **执行内容（GPU 1，零训练，沿用 Stage-0 同一 40 例含肿瘤裁块与 12 例锚点裁块）**：
   - 测量 `AMR-Loop3D`（`7` 稠密 + `9` 多重网格 `2536×2536`，非零初值 $\beta^{(r)}=0.75$）的：① **全 8,000 体素有效更新覆盖率**（恒为 100%）与 `K_fine=1,536` 细网格对 **`tumor_boundary (1.15–5mm)`、`small_tumor (≤4cm)`、`cyst`** 的零训练细粒度召回率（对比纯 Haar 方差 vs Haar + `COLIPRI pooler` 双驱 vs `GT Oracle-1536`）；② **40 例原生 `AttentionPool1D` 余弦 $\cos_{\text{attn}}$ 与 `MeanProjector` 余弦 $\cos_{\text{proj}}$**；③ **BF16 B1/B2 稳态配对真加速比与 0 断图核验**。
2. **Stage-0 v3 硬性通过阈值（不过关当场淘汰）**：
   - `K_fine=1,536` 的 **GT 边界与小病灶理论上界 `≥ 99.0%`**，且零训练双驱选点在 `≤4 cm` 小肿瘤与 `1.15–5mm` 边界上的召回较 `FocusLoop v2` 提升 **`≥ +25 pp`**（且由于未入选点亦获 16 层粗网格语义更新，**12 例锚点特征相对 L2 `< 0.35`**）；
   - 多模态池化余弦从 `FocusLoop v2` 的 `0.633` 跃升至 **$\cos_{\text{attn}} \ge 0.88$ 且 $\cos_{\text{proj}} \ge 0.93$**（优于 `Half-Param`）；
   - GPU 1 BF16 B1/B2 配对实测加速 **`≥ 1.48×`**，`FlashAttention` 命中、断图数 `= 0`。

---

## 3. 方案 B：`PhaseODE-COLIPRI` —— 基于功能相变分期单调循环与无标签跨模态轨迹对齐的弹性深度基座

### (1) 一句话杀手级动机
> **为什么同为复用预训练块，`Middle ([6,9]×2)` 的零训练误差仅 `0.173`（15ep 暴涨 `+7.27 pp`），而 `Half ([5,9,13]×4)` 恶化至 `0.485`、`H1 Tail ([12,15]×2)` 在 150ep 发生肿瘤→囊肿崩溃？因为 `Half` 的跨阶段大环（`13→5`）强迫深层语义特征倒退回浅层几何算子（相变锯齿冲击），而 `H1` 的单位步长循环（$\beta=1$）在末段产生 200% 积分超调！我们将 `COLIPRI-CRM` 按真实表征相变划分为单调递进的局部高秩循环期（`Prelude → Phase1^r₁ → Phase2^r₂ → Phase3^r₃ → Coda`），配合积分时域守恒的阻尼步长 $\tau_m/r_m$ 与 12 分钟无标签跨模态自对齐，用一半参数铸造出单权重可在 `8~18` 层间无损弹性缩放的多任务 `Loop-COLIPRI` 基座。**

### (2) 精确模块公式、参数量与 FLOPs 账本

#### A. 单调分期局部循环拓扑（内嵌已验证 `Middle` 核心，彻底消灭 `13→5` 锯齿倒退）
- **骨干组成（`8` 个完整高秩 `COLIPRI-CRM` 预训练块，零跨层权重平均，总分割参数 `73.72M` [减参 `49.26%`]）**：
  - `Prelude`：`blocks[0..1]`（`2` 层，早期三维体素块局部编码）；
  - **三段单调局部循环期（Monotonic Cascaded Phase Oscillators，`Sequence` 局部驻留而非 `Cycle` 跨期倒退）**：
    - **Phase 1（中浅几何聚合期，替代原 `2..5` 共 $K_1=4$ 层）**：单块生成元 $\mathcal{G}_1 = \text{Block}_{a_1}$（$a_1 \in \{3,4\}$ 由 Stage-0 DP 优选），原地循环 $r_1$ 次；
    - **Phase 2（中段三维器官关系传播期，替代原 `6..9` 共 $K_2=4$ 层）**：双块生成元 $\mathcal{G}_2 = (\text{Block}_{a_2}, \text{Block}_{b_2})$（如已获 15ep 强正信号验证的 **`[6, 9]`**！），原地循环 $r_2$ 次；
    - **Phase 3（中深病灶语义成形期，替代原 `10..13` 共 $K_3=4$ 层）**：单块生成元 $\mathcal{G}_3 = \text{Block}_{a_3}$（$a_3 \in \{11,12\}$），原地循环 $r_3$ 次；
  - `Untied Coda`：`blocks[14..15]`（`2` 层独立读出，严防 H1 末段硬绑权引发的 `case_00417` 类别漂移）。
  - **弹性深度档位（同一套 `73.72M` 权重零重训自由切档）**：
    - **极速档 $(r_1, r_2, r_3) = (1, 1, 1)$**：仅执行 **`8` 个块**（`1.474 TMAC`，**削减 `49.7%` MACs**）；
    - **均衡档 $(r_1, r_2, r_3) = (2, 2, 2)$**：执行 **`12` 个块**（`2.203 TMAC`，**削减 `24.9%` MACs**）；
    - **标准满档 $(r_1, r_2, r_3) = (4, 2, 4)$**：执行 **`16` 个块**（`2.932 TMAC`）；
    - **边界超深精修档 $(r_1, r_2, r_3) = (4, 3, 4)$**：仅在中段关系期 Phase 2 追加 1 次循环（**`18` 个块**），增强 `1.15–5mm` 肿瘤交界消歧而不超调末段分类面！

#### B. 积分时域守恒的阻尼 ODE 步进与相变边界传输桥（Horizon-Invariant Damped Stepping）
1. **时域守恒步长缩放（防超调与防变深失配）**：
   设第 $m \in \{1,2,3\}$ 期原跨度为 $K_m = 4$ 层，生成元含 $g_m \in \{1, 2\}$ 个块（固有跨度比 $\tau_m = K_m / g_m \in \{4, 2\}$）。当测试或训练指定该期循环次数为 $r_m$ 时，第 $k \in \{1,\dots,r_m\}$ 次循环的残差更新按**总积分时域恒等于 $\tau_m$** 进行阻尼缩放（推广 *Training-Free Looped Transformers* `arXiv:2605.23872` 至多期非均匀预训练压缩）：
   $$\mathbf{Z}_{m}^{(k)} = \mathbf{Z}_{m}^{(k-1)} + \frac{\tau_m}{r_m}\,\big(1 + \gamma_{\text{damp}}\tanh(\delta_{m,k})\big)\,\Delta\mathcal{G}_m\!\Big(\text{LN}_{m,k}\big(\mathbf{Z}_{m}^{(k-1)}\big),\, \mathbf{Z}_{\text{anchor}, m}\Big)$$
   其中：① $\text{LN}_{m,k}$ 直接拷贝原层 `blocks[2..13]` 对应深度的真实 `norm1/norm2` 仿射参数（快档重采样时按归一化期坐标线性插值）；② $\mathbf{Z}_{\text{anchor}, m} = \mathbf{Z}_{m}^{(0)}$ 通过每期 1 个零初值标量 $\eta_m$ 重注入该期入口锚点防漂移；③ 无论运行 $r_m=1$（快档）还是 $r_m=4$（精修档），累积步长 $\sum_{k=1}^{r_m} \frac{\tau_m}{r_m} \equiv \tau_m$ **严格守恒**！
2. **极轻量相变边界低秩传输桥（Inter-Phase Residual Transport，仅设在 3 个相变交界处）**：
   为吸收相邻功能期之间的残差流坐标系微偏，仅在 Phase $1\to 2$、$2\to 3$、$3\to \text{Coda}$ 三个交界处插入零初始化秩-32 残差传输桥 $\mathcal{T}_m(\mathbf{Z}) = \mathbf{Z} + \mathbf{A}_m \mathbf{B}_m^\top \text{LN}(\mathbf{Z})$（每个桥仅 `2 × 864 × 32 + 1728 = 57,024` 参数，3 个桥合计 **`171.1K` 参数 = `0.23%`**，计算量仅 **`0.004 GMAC` = `0.0001%` MACs**！）。

#### C. 无标签跨模态基座自对齐（Task-Agnostic Foundation Self-Alignment —— 零下游标签泄漏！）
- **彻底解决 Round 3 的“KD 归因污染”难题**：我们**完全不使用任何 KiTS23 分割标签或 `s17` 下游教师**，而是在任何下游微调之前，仅在 391 例**无标签原始预处理 CT 裁块**上，以**冻结官方 `COLIPRI-CRM`（581 张量原底座自身！）**为靶标，用 Blackwell `BF16` 大批吞吐跑 **1,500 步（约 10–12 分钟）一次性基座循环化自对齐**（每步随机采样 $(r_1,r_2,r_3) \in \{(1,1,1), (2,2,2), (4,2,4)\}$）：
  $$\mathcal{L}_{\text{Loop-COLIPRI}} = \sum_{m=1}^3 \Big\|\text{LN}(\mathbf{Z}_{S,m}^{(r_m)}) - \text{LN}(\mathbf{Z}_{T, \ell_m}^{\text{CRM}})\Big\|_2^2 + \Big(1 - \cos\big(\mathbf{e}_S^{\text{pooler}}, \mathbf{e}_T^{\text{CRM, pooler}}\big)\Big) + \Big(1 - \overline{\cos}\big(\mathbf{Z}_{S,\text{out}}, \mathbf{Z}_{T,15}^{\text{CRM}}\big)\Big)$$
- **科学收益**：产出一个**纯粹、无任务污染的 `Loop-COLIPRI-74M` 通用多模态三维底座 checkpoint**——① 开箱即具备 `8 / 12 / 16` 层三档零样本图文检索与线性探针分类能力；② 下游做 KiTS23 或多器官分割时，只需纯 `Region Dice + BCE` 微调（零下游教师 KD！），正面检验半参数循环归纳偏置（延续 `Middle` `+7.27 pp` 优势）与测试时窗口级快慢切档（易窗 8 层、病灶窗 16/18 层，预期端到端加速 **`~1.45×–1.65×`**）！

### (3) 与近邻顶会论文的硬核差异表（Novelty Boundaries）

| 近邻文献 | 发表渠道 | 核心机制 | `PhaseODE-COLIPRI` 的本质可验证差异（Hard Delta） |
| :--- | :--- | :--- | :--- |
| ***Training-Free Looped Transformers*** *(Chen et al., `arXiv:2605.23872`)* | **May 2026** | 在**未压缩（100% 参数）**冻结 LLM 上对单一连续中段块做阻尼欧拉子步 $x_{k+1}=(1-\frac{1}{K})x_k+\frac{1}{K}g(x_k)$ | 原文**零参数压缩、零推理加速**（反而增加 FLOPs）；我们将 ODE 时域守恒推广至**有损跨层删除后的多相变分期基座压缩（减参 `49.3%`）**，揭示并消除了多期压缩中的 `Cycle` 锯齿倒退冲击，实现 `8` 层极速推理（`-50%` MACs）与 `16+` 层精修统一。 |
| ***LoopUS*** *(Park et al., `arXiv:2605.11011`)* & ***Closing the Loop*** *(`arXiv:2610.00673`)* | **2026** | 将预训练 LLM 拆为单循环核心 `Encoder + Core×R + Decoder` 并在文本语料续训 | 单一全局循环核心在 `COLIPRI-CRM` 12 层跨度上已被 `Half-Param (L2=0.485)` 实证存在严重相变冲突；本方案提出**多期级联局部驻留循环（Cascaded Phase-Local Recurrence）**，且首次面向三维视觉-语言双塔对齐空间保持。 |
| ***LoopDVR*** *(Liang et al., `arXiv:2611.32067`)* | **Nov 2026** | 2D ViT 表征分组硬共享 + 逐层独立 `Loop Adapter` + DINOv3 蒸馏 | `LoopDVR` 的逐层独立 Adapter 绑定固定层号，**无法在推理时弹性缩减深度（`0%` 速度提升）**，且未设时域守恒步长缩放；`PhaseODE-COLIPRI` 单权重支持 $L_{\text{eff}} \in \{8, 12, 16, 18\}$ 连续弹性缩放与实测级墙钟提速。 |

### (4) GPU 1 上 `≤ 2 分钟`（实算 `~60 秒`）的 Stage-0 v3 零训练证伪门控
1. **执行内容（GPU 1，零训练，严格防过拟合的双队列协议）**：
   - **选型队列（4 例历史 `half-init.json` 锚点裁块，GPU 1 FP32 耗时 `~25 s`）**：枚举单调分期锚点组合 $(a_1 \in \{2..5\},\, (a_2,b_2) \in \{(6,8),(6,9),(7,9)\},\, a_3 \in \{10..13\})$（共 48 组；对比单位步长 $\beta=1$ vs 时域守恒阻尼步长 $\tau_m/r_m$ vs 同块集合锯齿 `Cycle` 排列），选出 4 例上特征 L2 最低的 **唯一锁定拓扑**；
   - **盲测门控队列（8 例独立稳定性裁块 + GPU 1 BF16 弹性档测速，耗时 `~35 s`）**：在未参与选型的 8 例独立裁块上，实测锁定拓扑在 `L_eff = 16` `(4,2,4)` 与快档 `L_eff = 10` `(2,1,2)` / `L_eff = 8` `(1,1,1)` 下的末端特征相对 L2、`AttentionPool1D` 余弦 $\cos_{\text{attn}}$、`MeanProjector` 余弦 $\cos_{\text{proj}}$，以及 BF16 B1 稳态配对加速比。
2. **Stage-0 v3 硬性通过阈值（在 8 例独立盲测裁块上考核！）**：
   - 零训练特征相对 L2 **`< 0.340`**（较同队列 `Half-Param` `0.4845` 下降 **`≥ 30%`**，较 `SymBasis` `0.5921` 下降 **`≥ 42%`**），且显著击败**同一组块的锯齿 `Cycle` 排列（降幅 `≥ 20%`）**——直接从实证上坐实“单调相变驻留优于跨期周期循环”的核心理论主张！
   - 零训练原生多模态语义保持度：**$\cos_{\text{attn}} \ge 0.91$ 且 $\cos_{\text{proj}} \ge 0.95$**（全面碾压 `SymBasis` `0.573`、`FocusLoop v2` `0.633` 与 `Half-Param` `0.850`）；
   - GPU 1 BF16 B1 稳态配对编码器实测加速：`L_eff = 8` 档 **`≥ 1.75×`**，`L_eff = 10` 档 **`≥ 1.42×`**（0 图断裂）。

---

## 4. 依托 Blackwell 双 96GB 空卡与 10× 高速 Infra 的极速决战路线

鉴于 `A6000s` 双卡现已空闲（GPU 1 `93.7 GiB` 空闲、GPU 0 `74.7 GiB` 空闲）且 `/dev/shm` + 批处理滑窗高速 Infra（`fast_val.py`，98 例全验证压至 `≤ 4.5 分钟`）正在就位，建议执行以下高确定性流水线：

1. **T + 3 分钟（GPU 1 串行跑完两个 Stage-0 v3 探针，总计 `< 3 分钟`）**：
   - 先跑 `PhaseODE-COLIPRI` Stage-0 v3（`~60 s`）与 `AMR-Loop3D` Stage-0 v3（`~80 s`），当场获取两者的零训练 `L2`、多模态 `cos_attn / cos_proj`、40 例病灶覆盖与 BF16 实测毫秒数。
2. **T + 45 分钟（双卡并行 Pilot 决战：GPU 0 vs GPU 1 同配方零污染赛马）**：
   - 若双双通过 Stage-0 v3，利用双卡空闲窗口，在统一 **30 伪轮闭环衰减日程（零下游 `s17` 教师 KD！）** + `fast_val`（终点叠跑 1 次官方等价 `batched_8view` 精确校验 `case_00417`、`1.15–5mm` 边界漏分、`≤4cm` 小瘤零重叠与多模态池化保持率）下并行对决（亦可顺带补齐悬而未决的 `Middle 150ep` 长程收敛锚点）。
   - **终局可组合性（王炸备选）**：由于方案 A（**空间轴**多重网格稀疏注意力）与方案 B（**深度轴**单调相变分期 + 无标签跨模态自对齐）在数学上**完全正交**，若两者各自独立验证有效，正式论文既可以表现最强者单独成篇，也可将 `AMR` 多重网格算子嵌入 `PhaseODE` 的 Phase 2/3 循环期，达成**“深度相变弹性 + 空间多重网格 FlashAttention 加速 + 多模态多任务通用迁移”**的顶会旗舰体系。
