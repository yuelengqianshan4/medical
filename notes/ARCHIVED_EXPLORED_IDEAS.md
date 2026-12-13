# 已放弃/归档探索路线与实证档案（Archived Ideas & Empirical Findings）

> **文档目的**：完整归档本项目在演进到主线 **`CoM-Fold / CoM-Loop`**（闭式双层异协方差谱折叠）之前与期间，系统验证并明确放弃的 **3 条历史技术路线**——保留原始设计、精确实验数字、原始 JSON 路径、证伪原因，以及**未来可能长出新 idea 的高价值半成品资产**。
>
> 所有数据均来自同仓库已验证的原始实验 JSON（不含权重文件），均针对同一 3D 医学多模态底座 **`COLIPRI-CRM / PrimusV1-M`**（16×`EvaBlock`，`D=864`，`144.09M` 编码器 / `145.29M` 分割）。

---

## 一、早期主线：`Loop-COLIPRI`（挑层循环 `PhaseODE / E2-V2` + `PreCodaGate` 窗口早退）

### 1.1 核心想法与架构设计
* **动机**：直接将 16 层 `PrimusV1-M` 参数砍半（`-49.3%` 至 `73.5M`），同时利用 3D CT 滑窗推理中超过一半窗口为纯背景的特点，让背景窗在浅层提前退出（Anytime Early-Exit），兼顾**半参数**与 **`>1.5×` 推理提速**。
* **架构拓扑**：保留首尾各 2 层，中间 12 层**直接丢弃 8 层，仅抽取 4 个代表块循环复用**：
  $$\text{Prelude}[0,1] \rightarrow \text{Block}[3]^{r_1} \rightarrow \text{Block}[6,9]^{r_2} \rightarrow \text{Block}[11]^{r_3} \rightarrow \text{Coda}[14,15]$$
  * 早期版本（`S1c / PhaseODE`）：加入 3 个 `rank-32` 相变桥、逐步 LayerNorm 与可学习步长（`73.67M`）。
  * 化简版本（`E2-Clean / E2-V2`）：删除相变桥与步长，改为严格前缀嵌套的 `L8 / L12 / L16` 纯循环（`73.47M`），并在第 6 层后挂接轻量级 `LayerNorm + MLP` 门控 **`PreCodaGate-V2`**（单窗开销 `0.40 ms`），动态决定每个 3D 滑窗在 `L8 / L12 / L16` 退出。
* **训练方式**：两阶段——Stage-I 用无标签 CT 做循环自对齐（对齐冻结教师）；Stage-II 做下游分割微调（辅以缓存 VLM 锚定正则 `0.1·A`）。

### 1.2 实测亮点（为什么当时一度极具吸引力）
1. **KiTS23 15 轮短训 & 纯循环有效性实锤**（`outputs/engineer/stage3-wave12/`）：
   * `Arm B (PureCyclic, 73.47M)` 在 KiTS23 98 例 15ep 取得 **`77.86%` Mean FG / `66.03%` Tumor**，显著击败同等 8 块非循环浅网 `Arm A (S2a-L8 + 0.1A)` 的 `72.09% / 57.31%`（**`+5.77 pp` FG / `+8.72 pp` Tumor**，$p < 10^{-8}$），且超过 15ep `S0`（`75.71% / 63.68%`）。
2. **`PreCodaGate-V2` 真实 3D 滑窗端到端加速实锤**（`outputs/engineer/stage3-iter2/E2_V2/eval.json`，98 例 `9,949` 窗独占 GPU 交错计时，`new_compiled_graphs_during_timing = 0`）：

| 推理策略 | 参数量 | KiTS23 15ep Mean FG Dice | 相对 `S0` 差值 | GPU 加速 | 端到端加速 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `S0_L16`（原版 16 层） | 145.3M | 75.71% | — | 1.00× | 1.00× |
| `E2_V2 Fixed_L16` | 73.5M | **76.73%** | +1.02 pp | ~1.00× | ~1.00× |
| `E2_V2 Three_Tier_Core_L12` | 73.5M | **75.83%** | +0.12 pp | **1.32×** | **1.29×** |
| **`E2_V2 Three_Tier_L8_Balanced`** | **73.5M** | **75.13%** | **−0.58 pp** | **1.59×** | **1.54×** |
| `E2_V2 Three_Tier_Core_L8` | 73.5M | 74.97% | −0.74 pp | **1.65×** | **1.59×** |

### 1.3 为什么最终放弃（核心证伪证据）
拉到全套多模态 `CT-RATE`（`1,564` 卷）与完整 `150ep` 严格对照后（`outputs/engineer/stage3-reaudit/CTRATE_OFFICIAL_BENCHMARK.json`），直接丢弃一半层的硬伤全面暴露：

| 模型（旧挑层循环路线 vs 现 `CoM-Fold`） | `CT-RATE` `ZS18` | `CT→Report R@10` | `Report→CT R@10` | 结论 |
| :--- | :---: | :---: | :---: | :--- |
| `Official_CRM_L16`（原版 145M） | **80.27%** | **51.60%** | **53.69%** | 参照基线 |
| `Pruned_S2_L8`（直接剪一半层，无循环） | 73.74% | 10.23% | 18.80% | 检索崩塌 |
| `StageI_v2_Clean_L16`（单器官对齐 8 块循环） | 72.22% | 3.52% | 13.02% | 跨器官检索崩塌 |
| `StageI_v3_L16`（多器官对齐最佳旧循环 `73.5M`） | 79.16% | **38.68%**（**−12.92 pp**） | **44.45%**（**−9.24 pp**） | 仍大幅输给原版 |
| `SegTuned_E2_V2_150ep_L16`（分割微调后） | 59.30% | 0.64% | 1.46% | 严重灾难性遗忘 |
| *对比：转向后的 `CoM-Fold H_6x2_clean`（全层折叠）* | ***80.21%*** | ***49.74%*** | ***52.29%*** | *检索反拉回 +11.1 / +7.8 pp* |

**三大放弃原因**：
1. **丢弃一半预训练权重的信息天花板不可逆**：即使多器官无标签蒸馏把对齐余弦刷到 `0.998`，`CT→Report R@10` 依然大跌 `-12.92 pp`，完整 7 项任务里多数输给原版；
2. **早退机制割裂**：`PreCodaGate` 依赖 3D 滑窗里的空背景窗比例（51.2%），在全卷图文分类/检索任务上无法发挥加速作用；
3. **方法论深度不足**：本质仍是“剪层 + 蒸馏”，容易被审稿人归为启发式裁剪；最终促使我们转向**不丢弃任何一层预训练权重**的闭式谱折叠 **`CoM-Fold`**。

---

## 二、更早期 Stage-0 试错：`SymBasis`（跨层低秩字典）与 `AMR / FocusLoop`（稀疏 Token 循环）

原始证据：`outputs/engineer/STAGE0_RESULTS.md`、`outputs/engineer/STAGE0_V3_RESULTS.md`、`outputs/engineer/STAGE1_DIAGNOSTICS.md`。

1. **`SymBasis`（静态跨层低秩权重共享基）**：
   * **想法**：假设 16 个预训练 `EvaBlock` 的权重矩阵落在低维共享子空间里，用少量共享基矩阵 + 逐层低秩系数重构全部 16 层。
   * **实测证伪**：逐层权重几乎正交，`B=3` 基字典仅能捕获 **`31%`** 的权重能量，零训练重构直接失效。
2. **`FocusLoop / AMR`（自适应稀疏 Token 循环路由）**：
   * **想法**：3D CT 中病灶只占极少体素，只挑出 Top-K（如 `K=1024`）高信息量 Token 进入深层循环，其余 Token 跳过，以期大幅提速。
   * **实测证伪**：
     * 固定 `K=1024` 硬截断导致小病灶体素召回仅 **`30%`**；
     * Stage-1 端到端路由训练（`Arm3 AMR`, `64.5M`）后病灶召回进一步跌至 **`17.56% → 12.36%`**，KiTS23 Tumor Dice 垫底（`25.11%` vs `Arm0 31.77%`）；
     * 虽然单窗微基准提速 `1.52×`–`1.97×`，但受限于动态索引/Scatter-Gather 开销，98 例整卷端到端反而变慢（**`0.81×`**）。
   * **遗留可用工程资产**：当时写出的 `Augmented-K FlashAttention` 稀疏核单算子达到 **`1.8×`** 加速。

---

## 三、KV 层面近似加速探索（4 轮多智能体实验，在“绝不掉点”红线下证伪）

原始证据：`outputs/engineer/com-loop-kv/analytic_ledger.json`、`outputs/engineer/com-loop-kv/r3/pilot2_eager.json`、`outputs/engineer/com-loop-kv/r3/pilot2_gate2a.json`、`outputs/engineer/com-loop-kv/r3/STAGE2B_D6R20_BENCHMARK.json`、`outputs/engineer/com-loop-kv/r4/r4_1.json`、`outputs/engineer/com-loop-kv/r4/R4_ZERO_DROP_BENCHMARK.json`。

### 3.1 全部被证伪的近似加速路线
1. **跨轮次 KV / 输出 / 注意力头复用（`KV1 / K1 / V1 / Y1 / SpecKV-HeadFold P3 / PreRoPE-Multigrid P1a-b`）**：
   * **实测发现（跨轮正交定律）**：循环体在第一轮与第二轮访问时的 `Q / K / V / Y` 跨轮余弦相似度仅为 **`−0.007` 至 `+0.066`**（注意力分布 Jensen-Shannon 散度高达 `0.51–0.55 nats`，`0 / 72` 个注意力头通过 `P3` 门控）。3D 医学循环编码器不像自回归 LLM 存在冗余历史 KV，跨轮几乎执行完全正交的语义变换，直接证伪 LLM 式跨轮 KV Cache 复用。
2. **轮内 3D 空间八叉树 KV 抽稀（`HiLo-Octree-KV: D6_r20 / D10 / D12`）**：
   * **动机**：轮内相邻 `2×2×2` 体素块的 Key 余弦高达 `0.97+`，`D6_r20` 在 `192³ B1` 编译推理上确实跑出 **`1.173×`** 提速（`59.97 → 51.13 ms`）。
   * **实测证伪（3D 空间抽稀亚厘米病灶抹除定律）**：即便经过 500 步 Stage-B 修复（`STAGE2B_D6R20_BENCHMARK.json`），相对 `H_6x2` 全部 7 项主指标点估计齐跌：`CT→Report R@10` **`−4.987 pp`**、`Report→CT R@10` **`−3.987 pp`**（相对 `Official_CRM` 跌 `−6.84 / −5.38 pp`），微小结节（`Lung nodule`）大幅受损（`−2.05 pp`）。
   * 另测 **`HU < -950` 空气 Token 屏蔽**：被医学先验证伪——肺气肿（Emphysema）与含气空洞正落在 `HU < -950` 区间，硬屏蔽直接丢失诊断信息。
3. **无加权水注法自适应秩分配（`WF-6x2`）与 `Focal-KV-Rel` 损失**：
   * `WF-6x2`（`r4_1.json`）：将局部加权残差大幅降低 **`−21.45%`**（`400.40 → 314.52`），但因过度剥夺 `mlp.fc2` 秩预算，整体双尺度教师余弦反而从 `0.971576` 跌至 `0.965912`（`passed = false`）——反证局部重构误差与端到端表征对齐非线性单调。
   * `Focal-KV-Rel`（`R4_ZERO_DROP_BENCHMARK.json`）：`NoduleMNIST3D` 3 种子 AUROC 跌至 `89.739%`（相对 `H_6x2` **`−1.546 pp [−3.115, −0.220]`**）。

### 3.2 唯一保留进工程工具箱的成果：`D0`（`Shared Input Cast + Ephemeral W_eff = C + BA`）
* 放弃所有有损近似后，仅保留零额外参数的系统优化 `D0`：前向/反向时现场合并等效权重 $W_{\mathrm{eff}} = C + BA$，把原生低秩分支的 `192³ B1` 延迟从 `89.32 ms` 压回 `79.85 ms`（`B4 364.62 vs CRM 364.47 ms`），训练单模型峰值显存从 `18,729 MiB` 降至 `15,057 MiB`（低于 `CRM` 的 `15,655 MiB`）。

---

## 四、未来可能衍生新 Idea 的 4 颗“种子”

1. **`CoM-Fold` + `PreCodaGate-V2` 组合（全层折叠 + 3D 背景空窗早退）**：
   * 早期 `PreCodaGate-V2` 在 3D 滑窗分割里已经实证 **`1.54×` 端到端加速**且几乎不掉点，它当年失败是因为底座用了“扔一半层”的 `Loop-COLIPRI`。未来完全可以把 `PreCodaGate-V2` 嫁接到保精度更强的 **`CoM-Fold` 底座**（或任何 3D 分割 ViT）上，作为一个独立的**即插即用 3D 滑窗动态加速模块**！
2. **面向亚厘米病灶的“前景保护型” 3D 空间 KV 压缩**：
   * `HiLo-Octree-KV` 已经证实 `2×2×2` 八叉树压缩对大病灶/宏观解剖几乎无损且能提速 `1.17×`，唯一死穴是抹掉了毫米级小结节。如果未来结合**高高频梯度/局部方差保护门（只对低频背景体素做 3D 八叉树合并，保留高频微病灶满分辨率）**，有望真正实现无损 3D 推理提速。
3. **“跨轮正交定律”的理论化分析**：
   * 我们实测循环视觉 Transformer 的跨轮 `Q/K/V` 几乎正交（余弦 `≈ 0`，`JS = 0.51–0.55 nats`），这与 LLM 深度循环里常见的状态收敛（Fixed-Point / DEQ）截然不同，值得作为一篇专门研究 **“Looped ViT 到底在做迭代精修还是在做分阶段正交特征变换”** 的机理分析论文（ICLR / NeurIPS 口味）。
4. **“局部残差悖论”（`WF-6x2` 反例）**：
   * 局部白化残差降低 `21.45%` 却让整体输出余弦下降，说明 Transformer 压缩中 **`mlp.fc2` 等输出投影层对全局表征的敏感度远高于局部 Frobenius 范数**，未来可沿着 **Jacobian / 灵敏度加权跨层折叠** 方向做更深的理论升级。

---

## 五、对应实验数据与代码索引（已同步至本仓库）

| 归档主题 | 关键文档 / 原始数据路径 |
| :--- | :--- |
| 旧主线 `Loop-COLIPRI / PhaseODE / E2-V2` 方案与审计 | `notes/IDEA_PROPOSAL.md`、`notes/ADVERSARIAL_AUDIT_SYNTHESIS.md`、`notes/IDEA_REAUDIT.md`、`outputs/engineer/stage3-iter2/E2_V2/eval.json`、`outputs/engineer/stage3-reaudit/CTRATE_OFFICIAL_BENCHMARK.json` |
| 早期 Stage-0 `SymBasis / FocusLoop / AMR` 证伪 | `outputs/engineer/STAGE0_RESULTS.md`、`outputs/engineer/STAGE0_V3_RESULTS.md`、`outputs/engineer/STAGE1_DIAGNOSTICS.md` |
| KV 4 轮探索与负结果机理规律 | `notes/COM_LOOP_KV_EXPLORATION_SPEC.md`、`outputs/engineer/com-loop-kv/analytic_ledger.json`、`outputs/engineer/com-loop-kv/r3/pilot2_eager.json`、`outputs/engineer/com-loop-kv/r3/pilot2_gate2a.json`、`outputs/engineer/com-loop-kv/r3/STAGE2B_D6R20_BENCHMARK.json`、`outputs/engineer/com-loop-kv/r4/r4_1.json`、`outputs/engineer/com-loop-kv/r4/R4_ZERO_DROP_BENCHMARK.json` |
