# Looped Transformer 与预训练 3D 医学视觉 Transformer 循环化文献谱系与研究空白调研

> **阶段定位**：Stage 1 — Round 1B（文献谱系综述、研究空白、顶会审稿人红线与待交叉验证诊断清单；**本轮不锁定最终 3 个候选方案**，待 Round 2 结合 `outputs/engineer/BASELINE_STATUS.md` 实测架构与基线瓶颈后再收敛设计）。  
> **目标基线与场景**：基于 `COLIPRI` 预训练权重的纯 3D 视觉 Transformer 分割基线 `PrimusV1-M`（KiTS23 等 3D 医学影像分割任务），探索权重继承（Weight Inheritance）、循环化微调/再训练（Uptraining）、轨迹/特征蒸馏（Distillation）与动态推理深度（Adaptive Depth / Spatial Compute）。

---

## 1. 领域演进脉络：为什么“预训练纯 3D ViT 的循环化”正处于方法论拐点？

过去三年（2023–2026），Transformer 的跨层参数共享与循环深度（Recurrent / Looped Depth）经历了从**“单纯压缩参数量（如早期 ALBERT）”**向**“解耦参数容量（Memorization）与有效计算深度（Iterative Latent Reasoning / Refinement）”**的范式跃迁：

1. **深度与记忆解耦定律**：理论与大规模实证研究（Giannou et al., ICML 2023; Yang et al., ICLR 2024; Saunshi et al., ICLR 2025）证明，参数规模主要决定静态知识记忆容量，而**有效计算深度（Effective Depth = 共享块层数 $K \times$ 循环步数 $R$）**决定了多步迭代消歧、上下文传播与精细推理能力。以 Geiping et al. (NeurIPS 2025, *Huginn*) 和 Zhu et al. (2025, *Ouro / LoopLM*) 为代表的潜空间循环架构，进一步展示了测试时通过增加循环步数进行连续潜空间迭代精化（Test-Time Compute Scaling in Latent Space）的能力。
2. **从“从零预训练”走向“预训练稠密模型循环化（Loopification / Upcycling）”**：由于从零训练循环模型（如 *Ouro* 消耗 7.7T tokens）代价极高，2025–2026 年最活跃的前沿迅速转向**将现成非循环预训练模型改造为共享参数循环结构**：包括截断 SVD 残差初始化的逐层低秩松弛（Bae et al., ICLR 2025）、无需步专属参数的输入锚点混合与平滑退出损失（Marchenko et al., 2026）、基于表征动力学的三段式拆分与防漂移门控（Park et al., 2026, *LoopUS*），乃至将 Pre-Norm 残差块视为常微分方程（ODE）前向欧拉步的无训练阻尼子步循环（Chen et al., 2026）。
3. **循环迭代的退化机理被揭示（“潜空间过度思考”与特征覆盖）**：2026 年多项视觉与语言循环模型工作独立发现了朴素“仅传递末态（carry-last）”循环的核心病灶——随着循环次数增加，后期噪声更新会漂移出预训练流形，甚至**覆写（overwrite）早期循环已正确建立的局部几何或预测特征**（Li et al., 2026, *InfiLoop*; Lee & Park, 2026, *SoftMoR*; Wang et al., 2026, *LoopSight*）。这对需要高分辨率局部边界读出的**稠密分割任务**尤为致命。
4. **纯 3D 医学 ViT（`Primus` + `COLIPRI`）提供了天然但尚未被开发的各向同性循环基底**：在 3D 医学影像分割中，主流卷积与混合架构（`nnU-Net`、`MedNeXt`、`Swin UNETR`）均采用多尺度金字塔与重型跨尺度 U-Net Skip Connections，每一阶段空间分辨率与通道维度均剧烈变化，根本无法直接跨层循环共享算子。而 Wald & Isensee 团队提出的 **`Primus`**（TMLR 2025, `arXiv:2503.01835`）刻意剥离了重型多尺度卷积编码器与跳连，采用 **$8\times8\times8$ 高分辨率体素块 + 恒定宽度各向同性 Transformer 栈（`Primus-M`：16 层、维度 864、3D RoPE）+ 轻量转置卷积解码器**，并在 **`COLIPRI`**（`arXiv:2510.15042`）上完成了大规模 3D CT 多模态/MAE 预训练。这种**空间晶格恒定、宽度恒定、无跨层跳连强耦合、每层统一注入 3D 相对旋转位置编码（3D RoPE）**的架构，在数学结构上恰好是构造三维潜空间迭代精化算子（3D Recurrent Latent Operator）的最理想载体。

---

## 2. 核心文献谱系与方法分类表（Method Taxonomy）

以下谱系按四大技术主轴归类，涵盖基础理论、预训练循环化转换、动态自适应深度/视觉循环模型，以及 3D 医学影像分割与基座模型。所有条目均对应经检索核实的原始文献元数据。

### 2.1 主轴 A：Looped / Recursive / Implicit Transformers 与潜空间深度推理

| 论文标题 | 作者与年份 / 发表渠道 | 标识符与核实源 | 核心循环机制 | 权重共享 / 初始化策略 | 关键局限与对本课题的启示 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *Universal Transformers* | Dehghani et al., 2019 (ICLR 2019) | `arXiv:1807.03819` (`✅ verified via arxiv`) | 单层共享 Transformer 在深度维循环迭代 + 动态停止（ACT）+ 时间步编码 | 从零训练全共享单层（$K=1$） | 严格单层全共享表达力受限；ACT 逐 token 停止在现代稠密矩阵算子上难以转化为真实硬件加速 |
| *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations* | Lan et al., 2020 (ICLR 2020) | `arXiv:1909.11942` (`✅ verified via arxiv`) | 跨层共享全部 Attention 与 FFN 参数以压缩模型体积 | 从零预训练全层绑权 | 固定展开深度、无测试时自适应深度；严格绑权导致表征多样性下降，推理 FLOPs 并未减少 |
| *Deep Equilibrium Models* / *Multiscale Deep Equilibrium Models (MDEQ)* | Bai, Kolter, Koltun, 2019 / 2020 (NeurIPS 2019 / NeurIPS 2020) | `arXiv:1909.01377` / `arXiv:2006.08656` (`✅ verified via arxiv`) | 隐式无限深网络：用拟牛顿/Broyden 根求解器寻找不动点 $z^* = f_\theta(z^*, x)$，隐函数定理 $O(1)$ 显存反传 | 从零训练单步/多尺度平衡算子 + 输入持续注入（Input Injection） | 雅可比逆近似与根求解器在 3D 大规模 token 序列上推理延迟高、数值稳定性脆弱，且难以直接继承多层异构预训练 ViT 权重 |
| *Lessons on Parameter Sharing across Layers in Transformers* | Takase & Kiyono, 2021 / 2023 (SustaiNLP 2023) | `arXiv:2104.06022` (`✅ verified via arxiv`) | 系统对比 $M$ 组参数映射到 $N$ 层的三种拓扑：`Sequence` $[0,0,1,1]$、`Cycle` $[0,1,0,1]$、`Cycle(rev)` $[0,1,1,0]$ | 从零训练分组跨层共享 | 未涉及预训练权重继承；但其拓扑分类（相邻局部迭代 `Sequence` vs 周期多块循环 `Cycle`）是设计 `Primus-M` 16 层拆分的基准坐标系 |
| *Looped Transformers as Programmable Computers* | Giannou et al., 2023 (ICML 2023) | `arXiv:2301.13196` (`✅ verified via arxiv`) | 将共享权重 Transformer 输出循环回输入，构造通用指令集/线性代数迭代求解器 | 构造性理论权重 / 从零训练 | 偏重理论表达力证明，未解决大规模真实视觉表征的优化与退化问题 |
| *Looped Transformers are Better at Learning Learning Algorithms* | Yang, Lee, Nowak, Papailiopoulos, 2024 (ICLR 2024) | `arXiv:2311.12424` (`✅ verified via arxiv`) | 循环共享层模拟多步梯度下降等迭代算法，以 $<10\%$ 参数量匹配深层非循环模型 | 从零训练 + 多步展开渐进监督 | 聚焦合成与 In-Context Learning 任务；揭示了循环结构对“多步迭代修正问题”的天然归纳偏置 |
| *MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases* | Liu et al., 2024 (ICML 2024) | `arXiv:2402.14905` (`✅ verified via arxiv`) | 提出紧邻块级权重共享（Immediate Block-wise Weight Sharing，即相邻两块重复执行）以在端侧受限内存下加深网络 | 从零预训练相邻块共享 | 固定 2 次局部重复、无自适应深度；验证了相邻层功能相似性高于远距层 |
| *Training Large Language Models to Reason in a Continuous Latent Space (COCONUT)* | Hao et al., 2024 (arXiv Dec 2024) | `arXiv:2412.06769` (`✅ verified via arxiv`) | 将末层隐状态直接作为下一时间步连续输入嵌入（沿序列轴做连续思考） | 基于预训练 LLM 多阶段课程微调 | 沿自回归**序列时间轴**而非**网络深度轴**循环，不适用于编码器一次性并行的 3D 体素密集预测 |
| *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn)* | Geiping et al., 2025 (NeurIPS 2025) | `arXiv:2502.05171` (`✅ verified via arxiv`) | 经典 **Prelude–Core–Coda** 三段式架构（浅层编码块 $P$ + 共享循环核心块 $K$ 循环 $R$ 次 + 读出块 $C$），每步重注入 Prelude 锚点特征 $e$，训练时随机采样循环步数 $R$ + 截断反传 | 3.5B 参数在 800B tokens 上从零预训练 | **架构范式标杆**：输入锚点持续重注入（Adapter/Concat + Norm）有效抑制深度发散；但原文系从零训练，未给出从非循环预训练编码器无损继承的方案 |
| *Reasoning with Latent Thoughts: On the Power of Looped Transformers* | Saunshi, Dikkala, Li, Kumar, Reddi, 2025 (ICLR 2025) | `arXiv:2502.17416` (`✅ verified via arxiv`) | $k$ 层块循环 $L$ 次（有效深度 $kL$），理论证明 $T$ 次循环等价模拟 $T$ 步思维链；揭示**记忆靠参数量、推理靠有效深度**的二分规律 | 从零训练对比非循环同参/同有效深度基线 | 为“在小样本医学微调中压缩独特参数（防过拟合记忆）同时保留/扩展有效深度（保全局上下文推理）”提供了直接理论支撑 |
| *Scaling Latent Reasoning via Looped Language Models (Ouro / LoopLM)* | Zhu, Zhang, Huang, Bengio, Eshraghian et al., 2025 (arXiv Oct 2025) | `arXiv:2510.25741` (`✅ verified via arxiv`) | 预训练期内建潜空间循环（$R=4$），结合熵正则化 PonderNet 式学习退出门（Exit Gate）实现动态深度分配 | 7.7T tokens 超大规模多阶段从零预训练 | 证明 1.4B/2.6B 循环模型可匹敌 2–3 倍参数稠密模型，但从零多阶段训练成本极高，且退出门对正则系数敏感 |
| *Scaling to Tens of Thousands of Test-Time Iterations with Loop-Native Attention Residuals (InfiLoop)* | Li, Muhtar, He, Su, Yin, Liu, 2026 (arXiv Oct 2026) | `arXiv:2610.11570` (`✅ verified via arxiv`) | 指出传统 `carry-last` 循环存在 **Latent Overthinking（后期噪声更新覆写早期正确推断）**；提出基于内容加权与学习时间衰减的 $O(1)$ 显存流式循环原生残差聚合 | 从零训练紧凑推理模型（7M 参数，稳定扩展至 $>20,000$ 步） | 极其关键的动力学洞察：在循环视觉模型中，不能仅把最后一步隐状态喂给解码器，必须保留历史迭代步的有效状态轨迹 |

---

### 2.2 主轴 B：非循环预训练模型 → 循环模型转换（Loopification：权重继承、微调与蒸馏）

| 论文标题 | 作者与年份 / 发表渠道 | 标识符与核实源 | 预训练 → 循环化转换与权重继承核心技巧 | 训练 / 蒸馏预算与稳定性设计 | 关键局限与对本课题的启示 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *MiniViT: Compressing Vision Transformers with Weight Multiplexing* | Zhang et al., 2022 (CVPR 2022) | `arXiv:2204.07154` (`✅ verified via arxiv`) | **跨层权重复用 + 轻量线性权重变换（Weight Transformation）+ 独立 LayerNorm**，辅以自注意力关系矩阵与隐状态知识蒸馏（Self-Attention Distillation） | 需在 ImageNet 全量数据上由预训练 Teacher 蒸馏训练较长周期 | 视觉 ViT 跨层共享经典基线（DeiT-B 压缩 $9.7\times$、Swin-B 减参 $48\%$ 且提点）；但固定深度展开，不支持测试时可变深度与空间自适应计算 |
| *Weight Copy and Low-Rank Adaptation for Few-Shot Distillation of Vision Transformers (WeCoLoRA)* | Ionescu et al., 2024 / 2025 (WACV 2025) | `arXiv:2404.09326` (`✅ verified via arxiv`) | 按间隔因子抽取预训练 Teacher ViT 层权重拷贝至浅层 Student，并在各模块注入 LoRA 做小样本特征蒸馏 | 面向 Few-Shot 低数据蒸馏场景 | 实质是跳层裁剪+LoRA 蒸馏而非循环迭代，损失了原本深层网络的多步迭代感受野 |
| *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA* | Bae, Fisch, Harutyunyan, Ji, Kim, Schuster, 2024 / 2025 (ICLR 2025) | `arXiv:2410.20672` (`✅ verified via arxiv`) | **预训练循环化里程碑**：将 $N$ 层预训练模型按 $K$ 层块做 `Cycle` 绑权得到共享基底 $W'$，对每层残差 $\Delta W_\ell = W_\ell - W'$ 做**截断奇异值分解（Truncated SVD）** $\Delta W_\ell \approx U_r \Sigma_r V_r^\top$ 以精确初始化循环步专属 LoRA（$B_\ell = U_r\sqrt{\Sigma_r}, A_\ell = \sqrt{\Sigma_r}V_r^\top$） | 仅需少量 Uptraining 即可恢复绝大部分未共享大模型性能；配合早期退出支持深度维连续批处理 | **缺点**：由于每个展开深度步绑定了专属 $\text{LoRA}_\ell$，模型在测试时**难以零样本外推（extrapolate）超过最大训练循环步数**，且尚未考虑 3D 空间异质性 |
| *LoopUS: Recasting Pretrained LLMs into Looped Latent Refinement Models* | Park, Lee, Kim, Bae, 2026 (arXiv May 2026) | `arXiv:2605.11011` (`✅ verified via arxiv`) | 基于**层间表征动力学相似性**将预训练模型拆分为 `Encoder + Looped Block + Decoder`；引入**输入依赖选择性门控（Selective Gate）**抑制隐状态漂移坍缩 | 采用随机深度监督（Random Deep Supervision）节省长循环反传显存 + 置信度头早退 | 为如何科学确定 `Primus-M` 16 层中哪些层做 Prelude/Coda、哪些层合并为 Looped Core 提供了直接方法论参考（先测层间表征余弦相似度/CKA 与单步雅可比范数！） |
| *Training-Free Looped Transformers* | Chen, Li, Liang, Lao, Liu, 2026 (arXiv May 2026) | `arXiv:2605.23872` (`✅ verified via arxiv`) | **ODE 连续动力学视角**：指出 Pre-Norm Transformer 块对应区间 $[0,1]$ 上常微分方程的步长 $h=1$ 前向欧拉步；朴素重复循环会把状态推向 $t>1$ 脱离预训练低损流形。提出**阻尼欧拉子步**：$x_{k+1} = (1 - \frac{1}{K})x_k + \frac{1}{K}g(x_k)$ | **零训练（Training-Free）**直接包裹冻结预训练模型中段连续块即可在推理期细化 $x(t=1)$ | **极佳的 ≤ 2h Pilot 快速探针与初始化基准**！既可零成本测试 `Primus-M` 中段块在阻尼子步下的分割响应，又解释了为何预训练权重直接循环会发散（步长失配而非权重无用） |
| *Closing the Loop: Practical Training Recipes for Looped Language Models* | Marchenko, Bezrukov, Kashurin et al., 2026 (arXiv Sep/Oct 2026) | `arXiv:2610.00673` (`✅ verified via arxiv`) | 极简预训练稠密模型循环化（验证于 `Qwen3-1.7B-Base`）：**零步专属参数**，仅靠**单一共享可学习输入混合标量（Input-Mixing / Anchor Reinjection Scalar）**重注入初始上下文，配合 $\epsilon$-平滑退出门损失（$\epsilon=0.05$） | 无需步专属 LoRA 亦可在相同续训预算下超越稠密续训基线，天然支持任意步数扩展与自推测解码 | 证明了**输入锚点重注入（Input Anchor Reinjection）+ 平滑多步深度监督**是防止预训练模型循环化崩溃的最简核心充分条件 |
| *UpLoop: Upcycling Large Language Models with Gated Loop* | Chen, Liu, Zhang, Li, Pan, Lin, Li, 2026 (arXiv Oct 2026) | `arXiv:2610.25004` (`✅ verified via arxiv`) | 后训练（Post-training）**逐层局部自循环（Layer-wise Local Recurrence）**：不在大跨度块上硬绑权，而在原预训练层的 Attention 与 MLP 残差支路上加隐藏维门控（Hidden-wise Gates）使其原地多步渐进精化 | 完美保留原预训练全部权重，微调期几乎零初始化破坏（在门控初值接近 0 时严格退化为原预训练模型！） | 若目标不是极致削减磁盘参数体积，而是**保留 `COLIPRI` 预训练表征并在不增参数前提下按需扩展局部计算深度**，门控局部循环是极低风险路线；但若要显著减参仍需跨层绑权 |
| *UpLoop: Training Looped Transformers via Upcycling at No Extra Pretraining Compute* | Liang, Zhang, Zhang, Wang, Lin, 2026 (arXiv Oct 2026) | `arXiv:2610.41720` (`✅ verified via arxiv`) | 预训练期由浅入深渐进拷贝已学层并把前期省下的 FLOPs 投入中段共享块的重复循环 | 面向从零预训练阶段的 FLOPs 等预算调度 | 适用于大规模从零预训练，不直接针对已收敛的 `COLIPRI` checkpoint 后训练转换 |

---

### 2.3 主轴 C：自适应推理深度、空间 Token 动态计算与视觉循环 Transformer

| 论文标题 | 作者与年份 / 发表渠道 | 标识符与核实源 | 动态深度 / 视觉循环机制 | 硬件真实加速 vs 理论 FLOPs | 关键局限与对本课题的启示 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *PonderNet: Learning to Ponder* | Banino, Balaguer, Blundell, 2021 (arXiv 2021) | `arXiv:2107.05407` (`✅ verified via arxiv`) | 将循环停止建模为几何先验 KL 正则下的伯努利停止概率分布，端到端无偏梯度训练多步期望损失 | 序列级/样本级动态停止 | 比经典 ACT（Graves 2016）梯度更平滑无偏，被 *Ouro* 等现代循环模型广泛采纳为深度正则框架 |
| *A-ViT: Adaptive Tokens for Efficient Vision Transformer* | Yin et al., 2022 (CVPR 2022 Oral) | `arXiv:2112.07658` (`✅ verified via arxiv`) | 在非循环 ViT 中利用通道第一维激活做无参数 ACT 空间 Token 早退（背景简单区域提前停止更新） | 若仅用 Attention Mask 屏蔽已停 token 而未做物理序列紧缩（Compaction），GPU 实际延迟收益有限 | 证明自然图像背景 token 无需深层计算；在背景占比 $>90\%$ 的 3D CT 体数据中潜力更大，但必须解决**物理 gather/scatter 与 3D RoPE 坐标保持** |
| *Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation (MoR)* | Bae, Kim, Bayat et al., 2025 (NeurIPS 2025) | `arXiv:2507.10524` (`✅ verified via arxiv`) | **参数共享 + Token 级动态循环深度统一框架**：轻量路由器动态决定每个 token 参与的循环深度，**仅对当前仍活跃的 token 执行二次方 Attention 与 KV 缓存**（或复用首步 KV） | **真正实现硬件级吞吐提升**（活跃 token 序列长度随循环步递减，Attention 计算量呈平方级收缩） | 迁移到 3D 密集分割的关键注意：当高不确定边界体素继续循环时，若背景锚点完全从 Key/Value 中丢弃，可能损失器官全局解剖方位感——**Query 仅取活跃边界 token、Key/Value 复用首步全局缓存（KV-Sharing）**更契合 3D 分割！ |
| *LoopViT: Scaling Visual ARC with Looped Transformers* | Shu, Qiu, Zhu, Chen, Liu, Yang, 2026 (EMNLP 2026) | `arXiv:2602.02156` (`✅ verified via arxiv`) | 绑权卷积+注意力混合块多步循环 + 基于预测熵（Predictive Entropy）的无参数动态早退 | 样本级收敛即停，18M 参数在视觉抽象推理 ARC-AGI-1 上击败大参数前馈集成 | 针对小网格符号推理从零训练，未涉及 3D 连续灰度体数据与预训练权重继承 |
| ***RD-ViT: Recurrent-Depth Vision Transformer for Semantic Segmentation with Reduced Data Dependence*** | **Renjie He, 2026 (arXiv May 2026)** | **`arXiv:2605.03999` (`✅ verified via arxiv`)** | **【最接近邻域工作 / 必引对比项】** 将循环深度 ViT 用于 2D/3D 心脏 MRI 分割（ACDC）：单共享块循环 $T$ 次 + LTI 稳定状态注入 + ACT 空间动态计算 + 深度专属 LoRA + 可选 MoE FFN（专家自发分化对应不同心脏解剖结构） | **从零训练（~3.0M 小模型）**；在 3D ACDC 上达到 0.812 Dice（为从零标准 ViT 0.817 的 99.4%，减参 53%）；但 ACT 掩码与逐深度 LoRA+MoE 组合较重 | **核心局限与我们的清晰边界**：(1) **完全从零训练**，恰恰规避了本课题最核心的“如何无损继承大规模 3D 预训练基座（`COLIPRI` 146.6M）权重”；(2) 仅在结构简单、小规模的 ACDC 心脏腔室上验证，3D 性能仍略低于无预训练普通 ViT，更未对标 `nnU-Net Revisited` / `Primus` 强基线与复杂肿瘤/囊肿（如 KiTS23） |
| *Soft Mixture-of-Recursions: Going Deeper with Recursive Vision Transformers (SoftMoR / SR-ViT)* | Lee & Park, 2026 (WACV / arXiv Jul 2026) | `arXiv:2607.00774` (`✅ verified via arxiv`) | 发现硬深度截断或丢弃中间循环特征会导致递归 ViT 深度扩展失效；提出 **Token 级软路由混合所有循环步特征** + 步间轻量残差线性变换（Step Transform）防表征停滞 | ImageNet-1K 上仅用 DeiT-B 约 27% 参数超越其精度，并迁移至 COCO / ADE20K 密集预测 | 仍为从零在 ImageNet 预训练；但其“多循环步多尺度语义软聚合（类似隐式深度特征金字塔）”非常适合喂给 `Primus` 的转置卷积分割解码器 |
| *One Block, Multiple Depths: Recurrent Vision Transformers with Depth-Programmed Experts (reViT)* | Bulat, Ouali, Tzimiropoulos, 2026 (arXiv Oct 2026) | `arXiv:2610.12448` (`✅ verified via arxiv`) | 单循环块内共享 Attention，而将每步 FFN 参数化为小型共享专家库的**连续归一化深度坐标 $t \in [0,1]$ 凸组合（Weight-Space Merging）**；支持单一权重在任意推理深度弹性重采样 | 权重空间融合使单步推理保持**严格单 FFN FLOPs**（无 MoE token 分发开销）；验证了仅靠 DINOv2 末层特征蒸馏即可保留强下游分割迁移力 | **极高借鉴价值**：用连续深度坐标 $t \in [0,1]$ 编程低秩/专家权重轨迹，完美解决了 Bae et al. (2025) 离散步专属 LoRA **无法在测试时弹性插值/外推推理深度**的缺陷！ |
| *LoopSight: Looped Vision Transformers with Gated Prediction Memory* | Wang, Wu, Zhao, Li, Luo, 2026 (arXiv Nov 2026) | `arXiv:2611.28575` (`✅ verified via arxiv`) | 引入与演化计算核心解耦的**门控预测记忆支路（Gated Prediction Memory, GPM）**，通过交叉注意力门控持久化保存已确认的正确预测，防止后续循环覆写 | 与 `LoopViT` 同等参数/FLOPs 下在 ARC 与 ImageNet 上显著提点并消除长循环退化 | 对 3D 肿瘤/囊肿分割极具启发性：大块肾实质在早期循环即可高置信锁定，而把后续循环算力专门用于修正细小囊肿与浸润性肿瘤边界，避免边界精修破坏主体分割 |

---

### 2.4 主轴 D：3D 医学影像分割范式、纯 3D ViT（`Primus`）与多模态预训练基座（`COLIPRI`）

| 论文标题 | 作者与年份 / 发表渠道 | 标识符与核实源 | 核心架构与贡献 | 与“3D 循环 Transformer”耦合的架构特性或痛点 |
| :--- | :--- | :--- | :--- | :--- |
| *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation* | Isensee et al., 2021 (*Nature Methods* 2021) | `DOI:10.1038/s41592-020-01008-z` (`✅ verified via crossref`) | 自适应体素间距、Patch 尺寸、3D U-Net 拓扑与滑动窗口推理自动化标杆 | 多尺度编码-解码金字塔（每阶段空间下采样 $2\times$、通道翻倍）+ 逐层 Skip Connection，决定了传统 U-Net 无法做跨层各向同性循环共享 |
| *UNETR* / *Swin UNETR* | Hatamizadeh et al., 2022 (WACV 2022 / BrainLes 2022) | `arXiv:2103.10504` / `arXiv:2201.01266` (`✅ verified via arxiv`) | ViT / 分层 Swin 编码器每隔若干层抽出特征，经重型 3D 卷积解码器与输入原图跳连融合 | Wald et al. (2025) 实验证实：**直接删掉 UNETR 等混合模型中的 Transformer 块几乎不降精度**，因为重型卷积跳连承担了主要分割工作，且跨层跳连锁定了特定层深度的语义角色 |
| *MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation* | Roy et al., 2023 (MICCAI 2023) | `arXiv:2303.09975` (`✅ verified via arxiv`) | 用倒残差大核 3D ConvNeXt 块构建多尺度医学分割网络，在小样本下强于缺乏归纳偏置的从零训练 ViT | 代表强归纳偏置纯卷积路线；再次印证纯 3D ViT 若无预训练或无结构化参数约束极易在小样本上欠拟合/过拟合 |
| *nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation* | Isensee et al., 2024 (MICCAI 2024) | `arXiv:2404.09556` (`✅ verified via arxiv`) | 系统揭露大量 3D 医学 ViT/Mamba 论文因弱基线与不公平训练配置产生的“伪 SOTA”；确立 `ResEnc-L` / 充分调优 `nnU-Net` 为严苛检验标线 | **顶会审稿铁律来源**：任何在 `Primus` / `nnU-Net` 框架下的改进，必须在完全一致的预处理、增强、Patch 预算与滑窗评估下证明真实收益 |
| ***Primus: Enforcing Attention Usage for 3D Medical Image Segmentation*** | **Wald, Roy, Isensee, Ulrich et al., 2025 (*TMLR*, 2025)** | **`arXiv:2503.01835` (`✅ verified via arxiv`)** | **本课题核心骨干**：彻底移除多尺度卷积编码器与 U-Net 跳连，采用 **$8\times8\times8$ 高分辨率 Patch Embedding + 恒定宽度 EVA-02 Transformer 块（SwiGLU + LayerNorm + LayerScale + DropPath + 3D RoPE）+ 轻量转置卷积解码器**。其中 `Primus-M` 为 16 层、维度 864、12 头、约 146.6M 参数；`PrimusV2` 进一步改进迭代式 Patch Embedding（`PE+`）以弥补局部细粒度词元化瓶颈 | **(1) 天然循环兼容性**：16 层全部运行在恒定 $\mathbb{R}^{N \times 864}$ 空间且每层调用相同的 3D RoPE 几何算子，无中间跳连格式束缚；**(2) 真实痛点**：$8^3$ 小 Patch 导致 3D Token 序列极长（数千至近万 tokens），全局自注意力激活显存与计算开销巨大，且全量 146.6M 独立参数在中小型下游分割集上微调存在参数冗余与过拟合风险 |
| ***Comprehensive language-image pre-training for 3D medical image understanding (COLIPRI)*** | **Wald, Hamamci, ..., Maier-Hein, ..., Pérez-García, 2025 (arXiv Oct 2025)** | **`arXiv:2510.15042` (`✅ verified via arxiv`)** | **本课题预训练权重来源**：以 `Primus-M` 为 3D 视觉编码器，在大规模 3D CT 上联合 **对比图文对齐（C）+ 报告生成（R）+ 掩码图像建模 MAE（M）** 预训练（`COLIPRI-CRM` 等） | **原文揭示的三大下游分割痛点**：(1) 稠密分割高度依赖 MAE 塑造的空间局部-全局几何表征，纯语义对齐特征在体素级定位上脆弱；(2) 多模态目标对分割增益相对温和；(3) **长程全参数微调会出现收益递减甚至过拟合（部分任务长训反而不如短训或从零训练），存在预训练表征遗忘与过参数化微调失配问题** |
| *Bridging Classical and Learning-based Iterative Registration through Deep Equilibrium Models (DEQReg)* | Zhang, Zhao, Tao, 2025 (arXiv Jul 2025) | `arXiv:2507.00582` (`✅ verified via arxiv`) | 将 DEQ 隐式不动点迭代引入 3D 医学图像配准以突破多步展开 RNN 的 3D 显存瓶颈 | 证实“三维医学体数据的迭代精细化（Iterative Volumetric Refinement）”具有明确物理意义与显存价值，但显式有限步权重共享循环比隐式求根器更易与 `torch.compile` / bf16 及预训练 ViT 兼容 |

---

## 3. 视觉与 3D 医学影像交叉领域的真实研究空白（Gap Analysis）

对比上述四大主轴，当前文献中**“已经做过的事”**与**“真正尚未解决的核心空白”**界限极为清晰：

### 3.1 已有工作覆盖了什么？
- **在 LLM 领域**：已验证了从零循环预训练（*Huginn*, *Ouro*）、基于 SVD+LoRA 的预训练权重跨层循环压缩（*Relaxed Recursive Transformers*）、输入锚点混合无额外参数微调（*Closing the Loop*）、ODE 阻尼欧拉无训练中段循环（*Training-Free Looped Transformers*）以及 Token 级动态循环路由（*MoR*）。
- **在 2D 自然图像与小规模医学切片领域**：已验证了从零训练或 ImageNet 全量蒸馏的跨层权重共享 ViT（*MiniViT*, *SR-ViT*, *reViT*, *LoopSight*），以及在小型心脏 MRI（ACDC）上**从零训练**一个 3.0M 参数的循环深度分割小模型（*RD-ViT*, `arXiv:2605.03999`）。

### 3.2 真正缺失的五大核心空白（Genuine Unsolved Gaps）

1. **空白一：预训练 3D 医学基座（`COLIPRI / Primus-M`）的无损/低损循环化继承（Foundation Weight Inheritance vs. Scratch Training）**
   - 现有唯一涉足 3D 医学分割的循环深度工作 `RD-ViT`（`arXiv:2605.03999`）走的是**“抛弃预训练、在小数据上从零训练 3M 小模型”**路线，且其在 3D ACDC 上精度（0.812）甚至略低于从零训练普通 ViT（0.817）。
   - 然而 `Primus`（`arXiv:2503.01835`）与 `COLIPRI`（`arXiv:2510.15042`）已充分证明：在复杂异质性 3D CT 基准（如包含肾脏、多态性肾肿瘤与微小囊肿的 **KiTS23**）上，**3D 空间预训练表征是纯 ViT 匹敌顶尖 CNN 的生命线**。
   - **未解难题**：`Primus-M` 的 16 层中包含 **3D RoPE 旋转相位几何、逐层校准的 LayerScale 缩放向量（$\gamma_\ell$）与 SwiGLU 门控通道分布**，且浅层编码三维局部 CT 衰减边缘、深层对齐全局解剖与放射学报告语义。如何把异构演化的 16 层预训练算子折叠/继承为循环核心算子，而不打碎 `COLIPRI` 的 3D 几何相位与多模态先验，目前在文献中**完全空白**。

2. **空白二：三维稠密体素解码下的“潜空间特征漂移与局部边界覆写”矛盾**
   - LLM 循环化只关心序列末尾下一个离散词元的分类分布；而 `Primus` 没有任何编码器-解码器卷积跳连，**所有 3D 局部体素边界细节与全局器官拓扑必须同时保存在最终输出 Token 张量 $\mathbf{Z}^{(R)} \in \mathbb{R}^{N \times 864}$ 中，直接喂给轻量转置卷积解码器还原为全分辨率 3D 掩码**。
   - 若直接套用 LLM 的 `carry-last` 循环，反复迭代全局自注意力极易产生类似过平滑（over-smoothing）或 *InfiLoop* / *LoopSight* 所揭示的“后期全局更新抹平早期精细边缘”现象，导致微小囊肿（Cyst）漏检或肿瘤-正常肾实质交界模糊。如何在循环迭代中**保护高频三维解剖边界并渐进消歧困难病灶**，是三维稠密预测独有的科学问题。

3. **空白三：将参数共享循环化作为“预训练基座微调的隐式结构正则器”（对抗 `COLIPRI` 长程微调过拟合）**
   - `COLIPRI` 原文明确报告了一个反直觉现象：在部分下游 3D 分割任务上，对 146.6M 参数的 `Primus-M` 进行长程全参数微调会出现**过拟合与预训练知识退化**（几百例三维扫描难以健康约束 16 层完全独立的重型参数自由度）。
   - 现有循环 Transformer 论文几乎只把跨层共享当作“省显存/压模型体积”的压缩工具，却忽视了在**“大规模 3D 预训练 + 中小样本 3D 医疗下游微调”**范式下，权重继承的循环约束（Shared Core + 受限自由度的深度连续调制/门控 + 预训练轨迹自蒸馏）本质上是一种**保持有效感受野深度不变、同时大幅收紧假设空间维度的结构化归纳偏置**。这一“减参反而抗过拟合、保预训练泛化”的假说极具实证证伪与故事张力。

4. **空白四：面向三维医学体数据极端空间稀疏性（$>90\%$ 背景/均质组织）的物理级体素 Token 自适应循环加速**
   - 在三维腹部 CT（如 KiTS23）的一个 3D Patch 内，超过 $90\%\text{–}95\%$ 的 $8\times8\times8$ 体素块属于空气、腹腔脂肪或内部均质的健康器官实质，1–2 次全局迭代即可完全收敛；真正的诊断错误高度集中在 **$<5\%\text{–}10\%$ 的浸润性肿瘤边缘、坏死肿瘤与复杂肾囊肿交界处**。
   - 传统 ACT（如 `A-ViT`、`RD-ViT`）若仅做掩码不缩减张量序列长度，在 GPU 上**没有真实延迟下降**；而直接模仿 LLM `MoR`（`arXiv:2507.10524`）把早期退出的背景 token 彻底剔除出 Attention，又可能让仍在循环的疑难病灶 token 失去周围健康器官的三维解剖参照系。
   - **极具潜力的三维专属机制**：在后续循环步中，**仅将高不确定度/边界活跃 3D Token 物理紧缩（Gather）作为 Query（$N_{\text{active}} \ll N$），而直接复用早期循环步已收敛的全局三维 Key/Value 缓存（带完整 3D RoPE 空间坐标）**！这样既能把 Attention + SwiGLU FFN 的单步计算量从 $O(N^2 + N d^2)$ 真实物理削减至 $O(N_{\text{active}} N + N_{\text{active}} d^2)$，又完整保留了三维全局解剖上下文与解码网格完整性。

5. **空白五：3D 滑动窗口推理（Sliding-Window Inference）下的测试时自适应深度缩放（Test-Time Compute Allocation across 3D Patches）**
   - 3D 医学分割推理天然以滑动窗口遍历整个 CT 体数据：绝大部分滑窗落入纯背景或远离目标器官的胸腹盆腔区域，仅有少数窗口包含肾脏及肿瘤/囊肿复杂病灶。
   - 非循环 `Primus-M` 被迫对每一个滑窗（哪怕是纯空气/肝脏背景窗）死板跑满全部 16 层重型三维自注意力；而具备弹性深度的循环化 `Primus` 天然支持**窗口级早退（空背景窗浅层快速跳过）+ 体素/Token 级边界精修循环（病灶窗在测试时分配更多迭代步）**，直接命中 3D 临床体数据滑窗推理慢的真实工程痛点！

---

## 4. 顶会审稿人红线（CVPR / ICLR / MICCAI Reviewer Red Lines）

在 Round 2 构思具体方案前，必须确立不可触碰的**五条顶会拒稿红线（Kill Arguments）**：

1. **红线一：严禁“LLM 现成循环化公式 + 3D 医学数据集”的平庸搬运（Trivial A+B Medical Port）**
   - *审稿人必杀质问*：“如果只是把 Bae et al. (ICLR 2025) 的 SVD+LoRA 或 Marchenko et al. (2026) 的输入混合直接跑在 KiTS23 的 `Primus-M` 上，除了换个 3D 数据集外，你的方法与 3D 体积图像或密集分割有什么本质关联？”
   - *破局要求*：方法核心设计**必须内生于三维稠密体数据与 `Primus/COLIPRI` 的结构矛盾**（例如：三维空间极端前景-背景不均衡下的 Query-紧缩/KV-锚定局部循环、防止转置卷积解码器高频边界被后期循环覆写的跨步轨迹/记忆读出、3D RoPE 与 LayerScale 在循环展开下的几何/尺度对齐等）。

2. **红线二：严禁“伪效率提升”——只谈独特参数量下降，回避 FLOPs、显存峰值与真实 GPU Wall-Clock 延迟**
   - *审稿人必杀质问*：“在 3D 高分辨率 ViT（$8^3$ patch，数千 tokens）中，推理延迟与训练显存的大头是**激活值（Activations）与二次方自注意力**，而不是那 146M 权重占用的几百 MB 显存！如果你把 4 层循环 4 次凑成有效深度 16，你的 FLOPs 和实测推理耗时完全没少（甚至因为 LoRA/路由分支更慢了），那参数共享在 3D 医学分割里的实际收益到底是什么？”
   - *破局要求*：必须给出诚实且经得起硬件实测（`bash run.sh bench`）的价值闭环——要么通过**滑窗级/Token 级物理紧缩自适应循环**实打实降低平均推理 Wall-Clock 耗时（Pareto 优势），要么在**相同或更低推理耗时下通过隐式正则与测试时病灶精修显著提升少数困难类（Tumor / Cyst）分割精度与边界指标（NSD / HD95）**。

3. **红线三：严禁漏掉“同参数/同深度非循环截断基线（Truncated / Layer-Pruned Non-Looped Baseline）”**
   - *审稿人必杀质问*：“如果你的循环模型保留了 6 层独特权重并循环到 16 步，达到了原 16 层 `Primus-M` 99.5% 的 Dice，我为什么要相信‘循环（Recurrence）’真的起了作用？也许原 `Primus-M` 本来就有层冗余，直接截取前/中/后 6 层**不循环（$R=1$）**微调也能达到 99.5%！”
   - *破局要求*：任何实验与 Pilot 设计**必须包含严格受控的 `R=1`（相同保留权重、不循环）消融基线**，用实测数据证明 $R>1$ 的多步循环相比 $R=1$ 带来了统计显著且集中在复杂病灶/边界上的净增益。

4. **红线四：必须正视 `nnU-Net Revisited`（Isensee et al., MICCAI 2024）的严苛验证准则与分类别细粒度指标**
   - 由于 `Primus` 与 `COLIPRI` 正是出自 Isensee / Wald 团队，审稿人绝不会接受只汇报整体平均 Dice 或只看易饱和的大器官（Kidney Dice 通常 $>0.96$，极易掩盖差异）。必须保持完全一致的数据预处理、增强与滑窗协议，并重点审视最具临床区分度的困难指标：**Tumor Dice、Cyst Dice（或 KiTS23 官方 Hierarchical Evaluation Classes: Kidney+Masses / Tumor+Cyst / Tumor）以及边界表面指标（Surface Dice / NSD）**。

5. **红线五：必须主动引用并清晰区隔 `RD-ViT` (`arXiv:2605.03999`)、`MiniViT` (`CVPR 2022`) 与 `reViT` (`arXiv:2610.12448`)**
   - 绝不能声称“首个面向医学图像分割的循环深度 ViT”（`RD-ViT` 已在从零训练小模型上探索了 ACDC 心脏分割）。必须在定位上明确指出：既有工作均停留在**小规模从零训练或自然图像预训练蒸馏**，未能触及**三维多模态医学基座（`COLIPRI-Primus`）的权重继承、边界抗覆写解码与三维空间物理稀疏动态计算**。

---

## 5. 面向 Round 2 的待交叉验证诊断问题清单（Cross-Check Questions for `BASELINE_STATUS.md`）

在锁定最终 3 个候选研究方案与 `≤ 2h` 快速证伪 Pilot 之前，需在 Round 2 对照 `engineer` 输出的 `outputs/engineer/BASELINE_STATUS.md` 逐项核实以下 6 组工程与基线事实：

1. **`PrimusV1-M` 精确代码结构与参数分布拆解**：
   - 远端 `/home/root123/ddw/primus-baseline` 中 `PrimusV1-M` 的精确层数（是否为 16 层？）、`embed_dim`（864？）、注意力头数（12？）、SwiGLU MLP 维度、是否包含 Register Tokens、3D RoPE 在每个 Block 内的具体注入位置，以及 `LayerScale`（$\gamma_1, \gamma_2$）与 `DropPath` 的具体实现。
   - **参数占比核查**：`patch_embed`（Stem）、16 个 Transformer Blocks、转置卷积 `decoder` 各自占多少参数量与计算量？（若 Decoder 自身极其轻量，则 Transformer Blocks 占绝对主导；反之需评估 Decoder 瓶颈。）

2. **`COLIPRI` 预训练权重格式与跨层差异度可测性**：
   - 当前基线加载的是哪一个具体 `COLIPRI` 权重版本（如 `COLIPRI-CRM`、`COLIPRI-CM` 或纯 `MAE`）？加载时有哪些键匹配/丢弃？
   - 远端是否已有**训练完毕的 KiTS23 fold-0 非循环 `PrimusV1-M` 微调后 checkpoint**？（若已有现成微调好的 Teacher checkpoint，则在 `≤ 2h` Pilot 中不仅能做 `COLIPRI` 预训练权重的循环化微调，还能零额外成本地做：**① 阻尼欧拉无训练/微步循环探针；② 层间 CKA/余弦相似度与 LayerScale 范数诊断；③ 逐层特征轨迹蒸馏（Trajectory Distillation）**！）

3. **KiTS23 Fold-0 基线各项指标与真实误差分布**：
   - 基线当前的精确指标是多少（Kidney / Tumor / Cyst 或官方三个 HEC 层级的 Dice 与 NSD/HD95）？哪一类（如 **Tumor** 或 **Cyst**）方差最大、欠拟合/过拟合最明显、最有提升空间？

4. **训练与滑窗推理的硬件瓶颈画像（`A6000s`: 2 × RTX PRO 6000 Blackwell 96GB）**：
   - 训练时的 3D Patch 尺寸是多少（如 $128^3$ 或 $160^3$？对应 $8^3$ stride 下的三维 Token 总数 $N$ 是多少？）、Batch Size、AMP 精度（fp16 / bf16）、是否启用了 `torch.compile` 与 FlashAttention / SDPA？
   - `bash run.sh bench` 与完整滑窗预测（`predict` + `evaluate`）的单例/全折耗时、吞吐量与显存占用分别是多少？（这直接决定“物理紧缩活跃 Token / 滑窗早退加速”在真实 Wall-Clock 上的收益天花板。）

5. **`≤ 2 小时` 单次 Pilot 的精确算力预算换算**：
   - 在 `A6000s` 单卡（1 × 96GB，支持双卡并行跑 2 个不同 Pilot）或双卡 DDP 下，完整跑完 fold-0 训练需要多少小时 / 多少 epochs？**2 小时预算内能跑多少个 epochs / iterations，且留出验证评估（`predict` + `evaluate`）需要预留多少分钟？**

6. **`BASELINE_ERRORS.md` 中的工程雷区**：
   - 既有代码库中记录了哪些已知兼容性陷阱（例如：`torch.compile` 对动态循环次数或动态张量形状 `gather/scatter` 的重编译/图断裂问题、DDP 下未参与某步前向的参数报错 `find_unused_parameters`、梯度检查点 `gradient_checkpointing` 与共享权重多次调用的冲突、或混合精度数值溢出）？这些硬约束将在 Round 2 直接用于裁剪不可行方案、确保每一个候选方案的 `≤ 2h Pilot` 都能干净稳定落地。
