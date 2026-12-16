# 联合决议备忘录：SharVeT (ACL 2026) 与 Swift-SVD (ICML 2026) 纳入评估

> **决策主体**：Writer × Engineer 联合技术评估（2026-12-14）
> **约束前提**：距投稿窗口约 3–4 天；当前 `4090s GPU 3` 优先推进 `CoM-Fold-Scale` 8,000 步冲顶主表 SOTA，`3090` 续跑 `KiTS23 / Hepatic Fold-1`，`A6000s` 运行 48h `nnFoundationViT` RRG 与 `3,039` 全量评测（详见 [DISTILL_SCALING_FINAL_SPEC.md](DISTILL_SCALING_FINAL_SPEC.md)）。

---

## 1. 最终定级总表

| 外部 2026 工作 | 架构范式 | 实验定级 | 文本定级 | 触发门控（硬规则） | 预计成本（若触发） | 对 3–4 天死线影响 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Swift-SVD** (ICML 2026, `arXiv:2604.01609`, `hiahei/Swift-SVD`) | 非循环、单层独立低秩分解 + 动态秩分配 (DRA) | **条件性加跑（默认不跑）** | **P0 必写**（Related Work + Method Remark 严格数学等价证明与 3D 显存/MAC 权衡） | 等 `4090s` 队列中的 `SVD_LLM_3D_500` 落盘：**仅当** 3D `CoM-Fold` 以 `0.5–3.0 pp` 窄优势领先均匀 `SVD_LLM_3D_500` 且主表已有余量时触发；若 `SVD_LLM_3D_500` 打平/反超，或 `CoM-Fold` 大幅胜出（`> 5 pp`），**彻底不跑** | `~140 LOC` / `~1.5 h` 开发；3D 500 步 `~45 min` GPU | **零阻塞**（默认零成本；触发也仅占 `< 1%` 算力） |
| **SharVeT** (ACL 2026 Long, `2026.acl-long.2213`, `snudatalab/SharVeT`) | 非均匀跨层 SVD 基共享（基于 `Basis_Sharing` ICLR'25）+ 相似度分组 + 双向量微调 + KD | **主窗口不跑；仅设 3D P2 封盘后缓冲门控**（2D CLIP 不加跑；严禁手搓简化近似版冒名上表） | **P0 必写**（Related Work 四象限分类表 + Method / Discussion 架构与表征深度辨析） | **仅当** `CoM-Fold-Scale` 主表 SOTA、Scaling 三联图与 `3090` Fold-1 全部封盘后仍剩 `≥ 12 h` 缓冲，且 15 分钟核验 `snudatalab/SharVeT` 源码确认可在 `≤ 3 h` 内忠实迁至 3D `PrimusV1-M` 时触发（作为补充表/rebuttal 储备） | `~200–350 LOC` / `4–6 h` 忠实移植（需门控确认 `≤ 3 h` 才执行）；3D 500 步 `~45 min` GPU | **零阻塞**（保护 `4–6 h` Engineer 关键路径带宽，不挤占 SOTA 冲顶与 `3090` 排障） |

---

## 2. 四象限压缩分类学与论文定位切分

`P1-5c` 2D `CLIP ViT-B/16` 公平基准（[P1_5C_CLIP_FAIRNESS_BENCHMARK.json](../outputs/engineer/com-loop-p15c/P1_5C_CLIP_FAIRNESS_BENCHMARK.json)）表明：在 `55.97M (-35.07%)`、同 500 步无字幕蒸馏下，循环赛道内 `CoM-Fold`（CIFAR-100 `48.89%` / Flickr I2T R@1 `48.80%` / R@10 `81.40%`）大幅击败 2,000 步调优 LR 的 `RRT-SVD`（`25.44% / 20.70% / 56.70%`），但逐层独立低秩 `SVD-LLM` 拿到 `66.83% / 71.70% / 95.30%`（领先 `+17.94 ~ +22.90 pp`）。

因此，论文绝不将 `CoM-Fold` 包装成“通杀一切压缩范式的通用权重压缩器”，而是将核心问题严格锚定在 **Post-hoc Loopification / Recursive Block Conversion（将非循环预训练视觉基础模型后验折叠为物理权重绑定的循环/递归网络）**，并在 Related Work 中建立清晰的四象限边界：

| 压缩象限 | 代表方法 | 物理权重拓扑 | 数学问题形态 | 推理 GEMM / 显存形态 | 相对 `CoM-Fold` 的关系 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Q1. 非循环层剪枝** | `NonLoop_Pruned` | 删层，保留 $L'<L$ 个独立块 | 离散子集选择 | 减少层数与 FLOPs，但丢弃深度语义 | 跨范式参照系（3D `COLIPRI` 上 `CoM-Fold` 以少 `2.53M` 参数反超 `+5.37 pp` CT→R） |
| **Q2. 层内独立低秩分解** | `SVD-LLM` (ICLR'25), **Swift-SVD** (ICML'26) | 保留全部 $L$ 个独立物理块，每层拆成 $U_k V_k^\top$ | 单层（$K=1$）加权 Eckart–Young 截断 | 两连窄 GEMM，无法无损重融合；3D 训练增加 `+2.4–4.3 GiB` 瓶颈激活 | **正交压缩轴**（压层内秩冗余 vs 压层间块冗余，二者可复合叠加） |
| **Q3. 非均匀跨层基共享** | `Basis_Sharing` (ICLR'25), **SharVeT** (ACL'26) | 按权重/CKA 相似度聚类（常合并相邻层），共享 SVD 基字典 + 每层系数 + 向量微调 | 非循环多组基字典分配 + KD 修复 | 非周期拓扑，无法构成统一递归块栈与跨环状态记忆 | **跨层共享近邻**（放弃递归拓扑换取非均匀基共享，缺 Step-0 异协方差闭式解） |
| **Q4. 后验循环化 / 周期块折叠（本文主赛道）** | `RRT` (ICLR'25), `MoR` (NeurIPS'25), **CoM-Fold** | 周期循环折叠（`6×2` / `4×3`），保留统一递归块栈 $f\circ f$ 与跨环 `Memory` | 多层（$K\ge 2$）异协方差 $H_1\ne H_2$ 耦合共享：Anderson–Duffin 调和协方差 + 奇偶秩-$2r$ 正交分裂 | **`H6_D0`** 瞬时融合 $W_{\text{eff}}=C+B_k A_k$，单次标准稠密 GEMM，训练峰值显存较满参降 `-5.3%` | **主赛道正面单挑**：三底座（3D `COLIPRI`、2D `CLIP`、40L `551M nnFoundationViT`）全面压倒 `RRT-SVD` |

---

## 3. 与两篇 2026 顶会工作的深度技术对比

### 3.1 CoM-Fold vs Swift-SVD（ICML 2026, `arXiv:2604.01609`）

#### (1) 单层固定秩下与 `SVD-LLM` 的严格数学等价性
给定单层权重 $W \in \mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$、校准输入 $X \in \mathbb{R}^{d_{\text{in}}\times N}$ 及二阶矩 $\Sigma_X = X X^\top$，两者优化**完全相同的激活加权输出重构目标**：
$$\min_{\operatorname{rank}(\hat{W})\le k} \| (W - \hat{W}) X \|_F^2.$$
* **SVD-LLM (ICLR 2025)**：对 $\Sigma_X = L L^\top$ 做 Cholesky 分解，对白化矩阵 $M = W L$ 做截断 SVD $M \approx U_k S_k V_k^\top = U_k U_k^\top M$，还原得 $\hat{W}_{\text{SVD-LLM}} = U_k S_k V_k^\top L^{-1} = U_k U_k^\top (W L) L^{-1} = U_k U_k^\top W$。
* **Swift-SVD (ICML 2026)**：增量累积输出激活协方差 $C_Y = Y Y^\top = W \Sigma_X W^\top = M M^\top$，执行单次特征分解 $C_Y = U \Lambda U^\top$，取前 $k$ 特征向量得 $\hat{W}_{\text{Swift-SVD}} = U_k U_k^\top W$。

在固定每层秩 $k$ 与相同校准集 $X$（忽略极小 ridge 数值差）下，**$\hat{W}_{\text{Swift-SVD}} \equiv \hat{W}_{\text{SVD-LLM}}$**。我们自己的 [fold.py](../experiments/loop-v2/com_loop/fold.py#L7-L14)（`top_left`）已采用相同的 Gram 矩阵特征分解 `torch.linalg.eigh(y @ y.T)` 替代 SVD。Swift-SVD 相对 SVD-LLM 的实际增量仅有两项：
1. **离线分解免 Cholesky 求逆提速 $3\times\text{--}70\times$**：对 70B LLM 价值显著，但在我们的 86M/144M 视觉编码器上离线校准原本即 $< 15\text{ s}$，且不改变固定秩下的压缩后权重与推理精度；
2. **基于 effective rank + 局部重构误差 + 全局重要度的动态秩分配（DRA）**：属于非均匀预算分配的正交轴，亦可直接叠加到 `CoM-Fold` 各层适配器秩 $r_m$ 上。

#### (2) 单矩阵 EVD vs 双层异协方差 Anderson–Duffin 耦合问题
Swift-SVD 的输出协方差单次 EVD 仅适用于单个矩阵（$K=1$）。当两个逻辑层 $(W_1, W_2)$ 在不同激活协方差 $(H_1 \ne H_2)$ 下被迫共享物理核 $C$ 时，加权残差目标
$$\min_{C,\, \operatorname{rank}(\Delta_k)\le r} \sum_{k=1}^{2} \| (W_k - C - \Delta_k) L_k \|_F^2 \quad (H_k = L_k L_k^\top)$$
无法通过单层输出协方差特征分解求解。`CoM-Fold`（[fold.py](../experiments/loop-v2/com_loop/fold.py#L36-L75)）推导出最优共享核与有效谱权由 **Anderson–Duffin 并行和** $(H_1^{-1}+H_2^{-1})^{-1} = H_1(H_1+H_2)^{-1}H_2$ 给出，并利用双访互反性将两套 rank-$r$ 适配器通过奇偶分裂无冗余地拼出等效 rank-$2r$ 差分空间。

#### (3) 3D 视觉长序列下的精确 MAC 与显存权衡（基于实测与解析核算）
依据 [model_cost.md](../experiments/model_cost.md)（`PrimusV1-M`, $D=864, H=2,304$, 16 blocks）与独占基准 [P1_4_D0_E2E_BENCHMARK.json](../outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json)：
* **3D 场景下低秩分解的 MAC 红利被 $O(N^2)$ 注意力大幅稀释**：
  * $160^3$（$N=8,000$ tokens，8-view 分割）：单块线性 MAC 为 `71.66 G`（占 **39.3%**），全局注意力 $QK^\top+AV$ 为 `110.59 G`（占 **60.7%**）；
  * $192^3$（$N=13,824$ tokens，CT-RATE / Stage-B2）：单块线性 MAC 为 `123.83 G`（仅占 **27.3%**），全局注意力占 **72.7%**；
  * 即使 `SVD-LLM / Swift-SVD` 将全部 16 层线性参数均匀压缩 `-33%`，整网总 MAC 仅降低 **`13.0%`（$160^3$）** 与 **`9.0%`（$192^3$）**。
* **训练激活显存与稠密内核的反转**：
  * `SVD-LLM / Swift-SVD` 在 `-33%` 压缩下需要 $r_{\text{attn}}\approx 289, r_{\text{mlp}}\approx 420$，无法通过瞬时重乘为稠密矩阵来融合（否则不仅增加 $O(d_{\text{out}}d_{\text{in}}r)$ 拼接代价，还会丢掉全部 `9–13%` MAC 节省），必须执行两连窄 GEMM，导致训练反传在每层额外缓存瓶颈张量 $Z = X V_r^\top \in \mathbb{R}^{B\times N\times r}$。在 $B=4, N=13,824$（BF16）下，16 层累计额外激活显存约 **`+4.27 GiB`**（仅压中间 12 层亦多 **`+2.40 GiB`**）。本地 2D CLIP（$N=197$）已提供实证：`SVD_LLM_CLIP_500` 训练峰值显存 `10,825.6 MiB` 高于 `CoM-Fold` 拓扑的 `10,282.3 MiB`（`+543 MiB`）。
  * `CoM-Fold (H6_D0)` 利用极小适配器秩（$r=16\text{--}48$），通过 `Shared Input Cast + Ephemeral W_eff = C + B_k @ A_k`（拼接开销 $< 0.5\%$ FLOPs）执行**单次标准稠密 GEMM** 后立即释放临时权重，**零新增瓶颈激活**：Eager `AdamW` 峰值显存 **`16,539.5 MiB`**（较满参 `S0 17,472.7 MiB` 降 **`-5.3%`**、较原生 `H6 20,209.3 MiB` 降 **`-18.2%`**），`torch.compile` 13 例 8-view 整卷推理 **`436.14 s`**（快于 `S0 445.65 s` **`2.1%`**），峰值显存 **`1,803.3 MiB`**（较 Eager `S0 2,253.7 MiB` 降 **`-19.9%`**）。
* **诚实边界声明**：在未对 `SVD-LLM` 执行独占 `P1-4` 测速前，论文**不宣称** `H6_D0` 推理 wall-clock 必然快于 `SVD-LLM`（$160^3$ 算力受限时两连 GEMM 凭借 `-13%` MAC 在 `compile` 下仍可能略快）；严格聚焦于「`9–13%` MAC 稀释 + `2.4–4.3 GiB` 训练显存开销 + 保持标准稠密递归块结构」三项铁证。

---

### 3.2 CoM-Fold vs SharVeT（ACL 2026 Long, `2026.acl-long.2213`）

#### (1) 核心机制差异（含 `Basis_Sharing` 底座核查）
官方仓库 `github.com/snudatalab/SharVeT` 明确基于 **`Basis_Sharing`（Wang et al., ICLR 2025, `TUDa-HWAI/Basis_Sharing`）** 改造并面向 LLM（Llama / Qwen），其核心组件与 `CoM-Fold` 在四个维度存在本质区别：
1. **参数化与表达力**：SharVeT 采用**跨层共享 SVD 基字典 + 每层独立系数矩阵 + 轻量双向量微调（vector-based tuning）**，依赖后续知识蒸馏弥补共享误差；`CoM-Fold` 采用**共享全秩物理核 $C$ + 奇偶正交分裂的 rank-$2r$ 矩阵残差 $B_k A_k$**，在 Step-0 即具备 Anderson–Duffin 异协方差闭式最优解（零步即保持极高保真度，例如 40 层 551M `nnFoundationViT` Step-0 `token_cos = 0.98772`，零重训报告生成 Clinical F1 已超满参教师）。向量缩放仅能在固定基上缩放幅值而无法旋转奇异子空间；矩阵残差 $B_k A_k$ 则显式建模跨层子空间旋转。
2. **分组拓扑**：SharVeT 基于权重（余弦/Frobenius）与激活（CKA）相似度执行**非均匀分组**（通常优先合并相邻高相似层），破坏了统一的循环深度执行图；`CoM-Fold` 采用**周期循环折叠**（`6×2` 配对 `(j, j+6)`、`4×3` 折叠），构造严格递归的 $f\circ f$ 计算块栈，从而天然支持跨 loop 门控 `Memory` 状态传递（3D 分割消融已证实移除 `Memory` 在 Lung / Hepatic / KiTS23 三器官一致掉点）与测试期循环架构兼容。此外，Anderson–Duffin 闭式求解器在数学上并不限于周期配对，可正交推广至任意相似度配对 `(a, b)`。
3. **零额外延迟权重融合（`D0`）**：`CoM-Fold (H6_D0)` 仅需瞬时计算 $W_{\text{eff}} = C + B_k A_k$ 即可走标准单次稠密 GEMM；`Basis_Sharing / SharVeT` 架构涉及共享 SVD 基字典与独立系数的两步投影及向量调制，非标准稠密线性块。
4. **模态与蒸馏假设**：SharVeT 原文依赖 LLM 文本语料（WikiText2 / C4）与词表级下一 token KL 蒸馏；`CoM-Fold` 面向 3D 医学影像与多模态视觉编码器，采用**零文本报告、零人工标签的纯图像双视角切线对齐（Stage-B2）**。

#### (2) 为何 3–4 天主窗口内不强行手搓 `SharVeT_3D`
* **严防稻草人复现（Strawman Risk）**：由于 SharVeT 底层建立在 `Basis_Sharing`（共享 SVD 基字典 + 系数 + CKA 分组 + 自适应分配 + 向量微调）之上，而非简单的“块平均 + 对角缩放”，任何未完整移植 `Basis_Sharing` 源码的简化手搓版都会被熟悉该方向的审稿人直接判为“错误复现的稻草人基线”。
* **真实瓶颈是关键路径开发工时而非 GPU 分钟**：忠实移植至 3D `PrimusV1-M`（SwiGLU + 3D RoPE）需 `~250–350 LOC`、约 **`4–6 h` Engineer 开发与单测工时**（GPU 仅需 `< 1 h`），会直接挤占当前最决定录用的 `CoM-Fold-Scale` 8,000 步冲顶主表与 `3090` Fold-1 排障。
* **2D CLIP 不默认补跑 SharVeT**：12 层浅 ViT 在 `P1-5c` 中已清晰界定出循环折叠 vs 非循环低秩/剪枝的跨范式边界，在浅层 CLIP 上再拉入非循环相邻分组基线不会增加新科学洞见，反而模糊循环转换主赛道焦点。

---

## 4. 条件触发时的最小公平复现协议（仅门控命中时执行）

### 4.1 Swift-SVD (DRA) 窄胜门控协议（仅当 3D `CoM-Fold` 领先 `SVD_LLM_3D_500` `0.5–3.0 pp` 时触发）
* **对齐底座与数据**：3D `COLIPRI` (`144.09M → 96.67M`, `-32.91%`)，严格复用 `P0-1` 同一 `96` 例零泄漏校准集与同一 `2,000` 视图 500 步 `Stage-B2` 缓存（`target_sha: c6f5aebc...`）。
* **算法忠实实现**：直接使用官方 `hiahei/Swift-SVD` 的输出激活协方差单次 EVD（`C_Y = W H W^T`）与基于 effective rank + 层重要度的动态秩分配算法，严格约束总编码器参数 `== 96,670,080`（误差 `< 0.1%`），并先过 CPU 参数量/唯一存储单测。
* **评测范围**：仅跑 `P0-1 Phase-A`（`CT-RATE 1,564` + `LP18` 105/105 + `NoduleMNIST3D` 3 种子），不跑 150ep 3D 分割；总 GPU 耗时 `~45 min`（`4090s GPU 3` 35 min + `A6000s` 间隙 6 min）。

### 4.2 SharVeT (ACL'26) P2 封盘后缓冲协议（仅当主表 SOTA + 三联图 + Fold-1 全封盘且剩余 `≥ 12 h` 时触发）
* **15 分钟源码核验 Gate（先决条件）**：直接拉取 `github.com/snudatalab/SharVeT`，确认其 `Basis_Sharing` 分组、自适应分配与向量微调核心逻辑完整公开且可在 `≤ 3 h` 内忠实迁至 `PrimusV1-M`；若仓库不完整或移植风险高，则全量转入 Related Work 深度对比（若仍有余裕，最多可选补诚实命名的内部消融 `SimGroup-Adjacent`，**严禁**冒名冠以 SharVeT）。
* **公平参数预算 Gate（严禁负偏置）**：严禁压到 `90.6M`（少 `6M` 的不公平稻草人）；按模块粒度（Attention / MLP 基共享比例与组内分配）精准匹配 **`96.67M ± 0.3M`**，若原实现仅支持整块粒度则保守取 **`≤ 99.2M`**（与 `NonLoop_Pruned11` 一致，宁宽勿窄）。
* **评测范围**：仅跑 3D `COLIPRI` `P0-1 Phase-A` 500 步（`~45 min`），不跑 2D `CLIP`、150ep 3D 分割与 40L `nnFoundationViT`。

---

## 5. 论文核心差异化话术与审稿人必问 Q&A

### Q1：ICML 2026 的 Swift-SVD 也是训练免、激活感知、单次特征分解的闭式最优压缩，你们的闭式解与其有何本质区别？为什么不把它作为主表核心对手？
> **标准回答**：在单层固定秩设定下，Swift-SVD 对输出激活协方差 $C_Y = W \Sigma_X W^\top$ 执行单次 EVD 得到的闭式解 $\hat{W} = U_k U_k^\top W$，在数学上与我们已完整对比的 **SVD-LLM (ICLR 2025)** Cholesky 白化解严格等价（仅离线压缩阶段免 Cholesky 求逆提速，不改变压缩后权重与精度）。二者解决的都是**单层独立矩阵（$K=1$）**的加权低秩截断，属于层内秩压缩范式；而 `CoM-Fold` 解决的是**多层跨层共享（$K\ge 2$）在异协方差激活 $H_1\ne H_2$ 下的耦合算子近似问题**——单层 EVD 无法求解该耦合问题，必须引入 Anderson–Duffin 调和协方差中心与奇偶秩-$2r$ 正交残差分裂。两者在结构上严格正交（Swift-SVD 的动态秩分配与单层低秩分解亦可正交叠加于 `CoM-Fold` 的共享核或适配器秩上）。

### Q2：既然在 2D CLIP 上 `SVD-LLM` 领先 `CoM-Fold` 18–23 个百分点，为什么还要做跨层循环折叠而不是直接用逐层低秩分解（SVD-LLM / Swift-SVD）？
> **标准回答**：我们主动披露 2D CLIP 上的跨范式对比，正是为了诚实界定两种压缩轴的适用域。在浅层 12-block 2D CLIP 的温和 `-35%` 压缩下，逐层低秩分解为每一层保留了约 65% 的独立子空间，避免了 `stride-5` 跨度（`1+5×2+1`）迫使功能差异极大的浅/深层共享物理核，因此在静态精度上天然占优。但逐层低秩分解**无法将非循环大模型转换为物理权重绑定的循环/递归架构**（`RRT` / `MoR` 赛道的核心目标），且在 3D 长序列视觉编码器（$N=8,000\text{--}13,824$ tokens）中，由于全局注意力占 `60.7%–72.7%` MAC，逐层低秩仅降低 `9%–13%` 整网 MAC，却因两连窄 GEMM 在训练反传增加 `2.4–4.3 GiB` 瓶颈激活显存。反观在深度冗余更高、跨层异协方差更强的 3D 医学基础模型（16L `COLIPRI`、40L `551M nnFoundationViT`）上，`CoM-Fold` 既完整保留递归块栈与跨环 `Memory`（三器官分割消融均一致增益），又借助 `H6_D0` 瞬时融合实现标准单稠密 GEMM、训练峰值显存较满参教师降低 `-5.3%`、编译态 8-view 推理快 `2.1%`，且在循环赛道内全面碾压 `RRT-SVD`（3D `COLIPRI` CT→R `+14.45 pp`、2D `CLIP` `+23–37 pp`、551M `nnFoundationViT` 零重训 Clinical F1 `+10.26 pp`）。

### Q3：ACL 2026 的 SharVeT 也做跨层参数共享与蒸馏修复，且用了相似度感知分组与向量微调，为何你们仍采用周期循环配对与矩阵残差？
> **标准回答**：SharVeT 基于 `Basis_Sharing`（ICLR'25），属于**非均匀跨层 SVD 基共享 + 向量微调 + LLM 词表 KL 蒸馏**范式；其通过权重/CKA 相似度优先合并相邻相似层，本质上放弃了统一递归块栈的拓扑结构，无法支持循环迭代深度扩展与跨环 `Memory` 状态反馈，且缺乏零步异协方差闭式解（依赖文本语料 KD 修复共享塌缩）。相比之下，`CoM-Fold` 针对**无文本报告的纯视觉后验循环化**，通过周期循环折叠保持标准 `f∘f` 递归执行图，并证明对角向量缩放仅能在共享核固定奇异基下调节幅值，而 Anderson–Duffin 闭式初始化 + 解耦 rank-$2r$ 矩阵残差能显式捕捉跨层子空间旋转（在 40 层 `nnFoundationViT` 上 0 步即达 `token_cos = 0.98772`）。值得一提的是，Anderson–Duffin 异协方差闭式求解器本身与分组方式正交，同样适用于任意非周期相似度配对。

### Q4：审稿人若质疑 `H6_D0` 相比 `SVD-LLM / Swift-SVD` 是否真的更快、更省显存？
> **标准回答**：我们严守实测边界、绝不夸大 FLOPs 收益：逐层低秩分解减少约 33% 线性层 MAC，但在 3D 医学 ViT（$160^3 / 192^3$）中，注意力计算占总 MAC 的 `60.7%–72.7%`，因此低秩分解仅转化为 `9.0%–13.0%` 的总 MAC 下降，同时引入两连 GEMM 与 `2.40–4.27 GiB` 训练期中间激活存储。`CoM-Fold (H6_D0)` 不削减线性层满秩 FLOPs，但通过极低秩（$r=16\text{--}48$）瞬时权重融合彻底消除了适配器延迟惩罚，在独占 `A6000s` 实测中达到完整 `AdamW` 显存 `-5.3%`（vs 满参 `S0`）、`-18.2%`（vs 原生未融合 `H6`）以及 `torch.compile` 13 例 8-view 整卷推理快 `2.1%`（峰值显存 `1,803.3 MiB`，较 Compile `S0 1,958.1 MiB` 降 `7.9%`、较 Eager `S0 2,253.7 MiB` 降 `19.9%`）。
