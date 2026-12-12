# Stage 1 定向查新审计报告（Post-Design Novelty Check · V2）

> **审计目的**：在 Round 4 定稿 `SymBasis-Loop3D v2` 与 `FocusLoop-3D v2` 后，按 `novelty-check/SKILL.md` 规范针对具体机制执行定向网络查新（覆盖 2024–2026 arXiv / ICLR / CVPR / AAAI），补齐 Round 1B 广谱调研遗漏的近邻工作并校准最终创新定位。

---

## 一、核心查新裁决汇总

| 候选方案 | 查新裁决 | 新颖性参考分 | 核心可验证增量（One-Sentence Delta） | 最大撞车风险与必须正面对标的近邻 |
| :--- | :---: | :---: | :--- | :--- |
| **Top #1：`SymBasis-Loop3D v2`** | **`PROCEED`** | **7.5 / 10** *(前提：Stage-0 验证置换对齐增益 ≥15%)* | 首次将“针对 EVA-02 23 张量（含 `mlp.norm`/`attn.norm`）的跨层函数等价置换对齐 + 深度轴高通道秩基底 + 连续深度 $t\in[0,1]$ 权重合成”用于**多模态 3D 医学预训练基座（`COLIPRI-CRM`）的一次性循环化**，同步保持 3D 分割与图文检索/分类空间。 | `Basis Sharing` (`arXiv:2410.03765`, ICLR 2025)、`reViT` (`arXiv:2610.12448`, Oct 2026)、`LoopDVR` (`arXiv:2611.32067`, Nov 2026)、`PLeaS` (CVPR 2025)。若 Stage-0 无法证明置换对齐显著优于未对齐 `Basis Sharing`，则降格为方法拼装。 |
| **Top #2：`FocusLoop-3D v2`** | **`PROCEED WITH CAUTION`** | **6.0 / 10** | 在**继承预训练 3D 多模态基座**前提下，以无监督潜显著性与**新鲜 `10³` 三维晶格锚点 + 静态形状非对称 `1024×2024` 聚焦循环**维持三维全局解剖参照并同步加速训练与推理。 | **`Vision-MoR` (AAAI 2026，新检出重磅近邻！)** 已统一实现 ViT 参数共享循环 + Patch 级动态递归深度/早退；**`ToMe` (ICLR 2023)** 已提出 `softmax(QKᵀ + log s)` 比例注意力，故 $+\gamma_h\ln(m_c)$ **不可宣称原创**，仅能定位为面向三维步幅晶格锚点的 ToMe 比例注意力适配。 |

---

## 二、详细近邻对比矩阵（Closest Prior Work）

### 2.1 `SymBasis-Loop3D v2` 近邻核查

| 文献 | 年份 / 渠道 | 重叠点 | 本方案的关键差异（Delta） |
| :--- | :--- | :--- | :--- |
| *Basis Sharing: Cross-Layer Parameter Sharing for LLM Compression* (`arXiv:2410.03765`) | 2024 / ICLR 2025 | 跨层联合 SVD 共享基底 + 逐层独立系数压缩预训练 Transformer | ① 未做跨层神经元/注意力头置换对齐（未解 SwiGLU/`sub_ln` 坐标错位）；② 离散固定层索引，不支持连续深度 $t\in[0,1]$ 弹性循环重采样；③ 面向纯文本 LLM 压缩，未验证 3D 视觉+多模态基座循环化。 |
| *MASA* (Matrix Dictionary Learning for Layer Sharing) | AAAI 2025/2026 | 跨层共享字典原子构造每层权重 | 同属无置换对齐的离散字典共享，未涉及预训练 3D 多模态视觉编码器及连续深度轨迹循环。 |
| *One Block, Multiple Depths (reViT)* (`arXiv:2610.12448`) | Oct 2026 / arXiv | 连续归一化深度 $t\in[0,1]$ 权重空间融合实现单权重弹性深度推理 | ① **从零训练**随机专家库，未从单一非循环预训练权重解析提取；② 仅对 FFN 做专家混合，Attention 仍硬共享；③ 未面向 3D 医学多模态基座。 |
| *LoopDVR: Looped Transformer for Efficient Dense Visual Recognition* (`arXiv:2611.32067`) | Nov 2026 / arXiv *(新检出)* | 将预训练非循环视觉 Transformer 转为密集识别循环模型（组末初始化 + 特征蒸馏） | ① 采用离散分组硬共享 + 逐层外挂 `Loop Adapter`（仅减参 ~28%，且逐层独立适配器阻碍测试时连续弹性变深）；② 面向 2D 自然图像，未做跨层置换对齐基底分解与 3D 多模态图文对齐保持。 |
| *PLeaS: Merging Models with Permutations and Least Squares* | CVPR 2025 *(新检出)* | 利用置换对称性对齐 Transformer 节点后再做最小二乘权重融合 | 用于**不同模型之间（Cross-Model）**的合并，而非**单一预训练基座内部跨深度层（Cross-Layer）**的深度子空间循环化与弹性深度推理。 |

### 2.2 `FocusLoop-3D v2` 近邻核查

| 文献 | 年份 / 渠道 | 重叠点 | 本方案的关键差异与收窄后定位 |
| :--- | :--- | :--- | :--- |
| ***Vision-MoR: Scaling Vision Transformer via Patch-Level Mixture-of-Recursions*** | **AAAI 2026** *(新检出重磅近邻)* | **在 ViT 中统一参数共享循环 + 空间感知路由 + Patch 级动态循环深度与 Token 早退** | ① `Vision-MoR` 为 2D ViT 从零训练，且依赖可训移位窗口路由器直接令背景 patch 提前离场；② `FocusLoop-3D v2` 面向**预训练 3D 多模态基座继承**，采用无路由器坍缩的潜显著性选点，并在深循环中保留 `10³` 新鲜三维晶格锚点作为全局解剖参照（非对称 `1024×2024` 静态图）。**风险**：审稿人必问与 `Vision-MoR` 的直接对比。 |
| *Token Merging (ToMe): Your ViT But Faster* | ICLR 2023 | **Proportional Attention `softmax(QKᵀ + log s)`** 按 token 代表的合并规模施加对数偏置 | **必须明确引用 ToMe**：`FocusLoop v2` 中的 $+\gamma_h\ln(m_c)$ 并非新公式，而是将 ToMe 比例注意力精确推广至“三维步幅网格锚点与密集活跃点共存时的精确立方体未选重数 $m_c=8-k_c$”。 |
| *RD-ViT* (`arXiv:2605.03999`) | May 2026 / arXiv | 3D 医学分割循环深度 ViT + ACT 空间动态计算 | 从零训练 3M 小模型（仅 3D 心脏 ACDC，精度低于普通 ViT），未涉及大规模预训练权重继承与物理序列紧缩真加速。 |
| *LoopSight* (`arXiv:2611.28575`) | Nov 2026 / arXiv | 门控预测记忆防循环覆写 | 面向 2D ARC/ImageNet，未结合 3D 非对称空间稀疏注意力降算。 |

---

## 三、查新后的定位与实证门控更新

1. **宏观赛道确认存在真实空白**：未检索到任何工作对多模态 3D 医学预训练基座（`COLIPRI / Primus`）执行**任务无关的一次性循环化**并同时保持稠密 3D 分割与跨模态图文对齐能力。
2. **第一顺位进一步锁定 `SymBasis-Loop3D v2`（`PROCEED`）**：创新边界最清晰、与 `Vision-MoR` 无直接撞车、天然契合“一次循环化 → 分割+分类/检索多任务迁移”；且 **Stage-0 仅需 3 分钟零训练**即可检验核心增量（置换对齐是否相对未对齐 `Basis Sharing` 降低 `≥15%` 偏移）。
3. **`FocusLoop-3D v2` 调整为 `PROCEED WITH CAUTION`（二号位）**：正式写作与消融中必须正面引用并对比 `Vision-MoR` (AAAI-26)、`LoopDVR` (Nov 2026) 与 `ToMe` (ICLR-23)，严禁将 $+\gamma_h\ln(m_c)$ 包装为原创注意力公式。
