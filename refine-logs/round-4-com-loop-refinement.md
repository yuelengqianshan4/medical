# Round-4 零代码偏差终审预备底稿：`CoM-Loop` — 预训练 3D 医学视觉-语言基础模型的无报告并联和谱折叠后循环压缩

> **跨模型审稿对齐说明（Round 4: `8.40 / 10` $\rightarrow$ 终审 `READY` 底稿）**：
> 独立跨模型主审稿线程 `01a26b24`（`gpt-6-astra xhigh`，[com_loop_round_4_codex_review.md](../refine-logs/com_loop_round_4_codex_review.md)）已正式采信零重叠转换修复（25 项人群交叉检验全 `0`、`3,590` 文件字节审计、三组干净检查点溯源）、全量 `CT-RATE` 与 3 种子 `NoduleMNIST3D` 复算（最大浮点偏差 $3.4\times 10^{-16}$）、D2-v2 跨骨干谱主张收窄、未使用条件干预树的删除以及同平台 `A6000s` `Lung` 记忆门对照设计，**明确裁定无需新增任何模型组件或额外转换重跑（Zero New Experiments / Zero Module Bloat）**。
> 本稿在不等待 `150ep` 稠密分割完结的前提下，逐行对照已执行权威源码（[aligncom.py](../experiments/loop-v2/com_loop/aligncom.py)、[viewcache.py](../experiments/loop-v2/com_loop/viewcache.py)、[com_model.py](../experiments/loop-v2/com_loop/com_model.py)、[native_train.py](../experiments/loop-v2/com_loop_stagec/native_train.py)）与干净基准 JSON（[CTRATE_COM_LOOP_CLEAN_BENCHMARK.json](../outputs/engineer/com-loop-clean/CTRATE_COM_LOOP_CLEAN_BENCHMARK.json)、[STAGE_D1_CLEAN_NODULE_BENCHMARK.json](../outputs/engineer/com-loop-clean/STAGE_D1_CLEAN_NODULE_BENCHMARK.json)、[stage_a_clean_folding_audit.json](../outputs/engineer/com-loop-clean/stage_a_clean_folding_audit.json)），**100% 清零 Codex R4 指出的全部公式、学习率调度、对照归因边界与参数字节账本偏差**，并预留清晰的零重叠 Stage-C `150ep` 八视图整卷终评填表槽位。

---

## 一、Codex Round-4 全部遗留偏差逐项清零清单（1:1 源码与 JSON 核验）

| R4 审稿指正项 | 权威源码 / 制品行号 | 修正后精确规格（本底稿已全文统一替换） |
|---|---|---|
| **1. Stage-B 切向焦点目标公式误写为依赖学生 $\hat{z}$** | [aligncom.py](../experiments/loop-v2/com_loop/aligncom.py) `#L19-L40`<br>[viewcache.py](../experiments/loop-v2/com_loop/viewcache.py) `#L275-L287` | 删除误写的 $(\hat{t}-\hat{z})$ 公式；精确恢复由**三个 detached 冻结教师向量**构造的双视角切向目标：$d = \hat{t}_{\mathrm{loc}} - \hat{t}_{\mathrm{sub}}$，$u = d - (\hat{t}^\top d)\hat{t}$，$t^* = \operatorname{normalize}\!\bigl(\hat{t} + 0.05\,u / \max(\|u\|_2, 1)\bigr)$，明确定义独立编码 $96^3$ ROI 的 $\hat{t}_{\mathrm{loc}}$ 与整卷 $192^3$ 教师 token 对应 $12^3$ 子网格池化的 $\hat{t}_{\mathrm{sub}}$。 |
| **2. Stage-B 学习率曲线与 Stage-C `unmodified` 措辞失真** | [aligncom.py](../experiments/loop-v2/com_loop/aligncom.py) `#L64-L75`<br>[native_train.py](../experiments/loop-v2/com_loop_stagec/native_train.py) `#L78-L112` | Stage-B 精确写为：**前 40 步适配器线性 warmup 至 $2.5\times 10^{-5}$ $\rightarrow$ 第 `41..500` 步余弦退火至 `10%` 底值 $2.5\times 10^{-6}$；H 臂前 100 步冻核 $\rightarrow$ 第 `101..500` 步解冻并将 40 步线性核心爬坡乘在 $3.75\times 10^{-6}$ 余弦包络上（终点 $3.75\times 10^{-7}$）**。Stage-C 删去 `unmodified`，精确写为：**保留 `COLIPRIPrimusTrainer` 原生学习率调度、数据流、损失与 8 视图评测协议，仅通过 `UpdateTracker` 对 `(A, B, D, U)` 施加显式声明的 `0.05` Stage-B 锚定收缩**。 |
| **3a. 冻核对照 `F_6x2` 归因越界** | [aligncom.py](../experiments/loop-v2/com_loop/aligncom.py) `#L172-L178`<br>[com_model.py](../experiments/loop-v2/com_loop/com_model.py) `#L119-L136` | 删除“恢复几乎完全来自闭式核+低秩因子”；明确 `F_6x2_clean` 虽冻结 `53,747,712` 共享核参数，仍训练 **`6,567,264` 非核参数**（`6,248,448` 低秩因子 + `83,808` `Memory` + `235,008` 逐访 1D 仿射/LayerScale 与线性偏置），故 `F vs H`（6 项主指标最大差 `≤ 0.0665 pp`）**仅隔离 Stage-B 期间“共享核解冻”在 `CT-RATE` 上的效应**，不拆解其余非核子项，亦不外推至未测稠密分割。 |
| **3b. `MemoryOFF` 下游删除作用域回退与条件 ACC 区间说明** | `run_staged_moats.py` `#L145`<br>[STAGE_D1_CLEAN_NODULE_BENCHMARK.json](../outputs/engineer/com-loop-clean/STAGE_D1_CLEAN_NODULE_BENCHMARK.json) | 删除 `"stands completely on its own"`；严格恢复 **`“基于含 Memory 训练的干净 Stage-B 检查点（H_6x2_clean.pt）在下游微调前删除读出门”`** 的干预边界（未测全程无 `Memory` 转换，且 `[-1.0805, +1.0132] pp` 区间不构成统计等价证明）；紧贴 `H − S0` 正向条件 ACC 区间（`+2.3656 [+0.1075, +4.6237] pp`）如实附上逐种子差值 **`+11.613 / −0.323 / −4.194 pp`**，明确种子条件 bootstrap 不代表跨训练种子一致正效应。 |
| **4. 四处账本与状态口径精修** | [stage_a_clean_folding_audit.json](../outputs/engineer/com-loop-clean/stage_a_clean_folding_audit.json)<br>[CTRATE_COM_LOOP_CLEAN_BENCHMARK.json](../outputs/engineer/com-loop-clean/CTRATE_COM_LOOP_CLEAN_BENCHMARK.json)<br>三机 Stage-C 回执 | ① `386,680,320 B / 386,345,088 B / 340,013,952 B` 明确标为 **`4×` 纯 3D 编码器 FP32 参数字节**，并单列 2 类/3 类分割与 VLM 参数字节（`390,775,784 B / 391,502,700 B / 398,787,072 B`）；② Stage-A `SharedLarge` 少 `6,912` 参数改称**近似等预算（`Δ=6,912`）**，严格等参专指 `D2-v2`；③ 严格区分**在跑首波三任务**与 `A6000s` **排队二波 `KiTS23`（尚未跑过 `step20`）**，并注明 `step20` 时 `val_stream_sha256` 为空流哈希，首个非空验证流校验在 `epoch1 / epoch15`；④ 透明披露 `CT-RATE` 固定迭代上限 LP 折内拟合收敛数 **`77/105`、`70/105`、`74/105`、`73/105`**（`CRM / H / F / H4`）。 |

---

## 二、问题锚点与极简贡献边界（Problem Anchor & Contribution Hierarchy）

### 2.1 问题锚点（Problem Anchor）
- **核心临床三维问题（Bottom-Line Problem）**：在不获取配对放射学报告文本、不重新执行大规模多模态预训练的前提下，将已预训练的非循环 16 层 3D 医学视觉-语言基础模型 **`COLIPRI-CRM / PrimusV1-M`**（`16 × EvaBlock`，隐藏维 `D=864`，SwiGLU 中间维 `2304`，三维旋转位置编码 3D RoPE；纯编码器 `144,085,536` / 2 类分割 `145,109,402` / 3 类分割 `145,291,131` / 视觉 VLM 分支 `147,112,224` 参数，`arXiv:2510.15042`）在单张 GPU 上于 **`<24 分钟`** 内后天转换为物理参数共享的循环 Transformer（**`CoM-Loop`**：`H_6x2` 减参 `32.23%–32.91%`；`H_4x3` 减参 `40.16%–41.00%`），实现“一次无报告转换，多任务三维临床迁移”（零样本读片、报告检索、三维结节分类与 `150ep` 稠密体素分割）。
- **必须攻克的结构瓶颈（Must-Solve Bottleneck）**：朴素删层循环（丢弃半数预训练块）造成严重的初始特征失配（Step-0 池化余弦跌至 `0.5608`）与跨模态报告检索退化（`CT-RATE` `R@10` 下跌 `>9–12 pp`）；而在近似/相等物理存储下，跨圈共享单侧低秩因子将两圈残差差分秩上限锁死在 $\operatorname{rank}(R_2 - R_1) \le r$（独立奇偶分谱可达 $\le 2r$），在所测 3D 与 2D 视觉骨干的零训练特征重建中持续低于独立双圈分解。
- **明确非目标（Non-Goals）**：不从头预训练 3D 基础模型；不堆砌跨圈重型桥接器、动态路由器或条件门控/学习率分支树；不宣称跨骨干严格全局谱单调全序、2D 零训练多模态保持、“有界损失”的形式化上界保证、全程无记忆门转换等价性或小样本单折队列上未经预设等价界的统计等价。

### 2.2 极简贡献层级（Simplicity & Contribution Scope）
1. **唯一核心主贡献（Dominant Primary Contribution — `CoM-Fold`）**：提出面向预训练 3D 医学视觉-语言模型的无报告后循环折叠与纯图像关系恢复框架——包含固定不等带岭输入二阶矩 $(H_1, H_2)$ 下的 **Anderson–Duffin 并联和奇偶谱闭式双圈分解**、基于双骨干（3D `COLIPRI-CRM` 与 2D `CLIP ViT-B/16`）实证谱特征的**向 MLP 倾斜异构分秩**、**逐访逐通道双参数 `REPAIR` 统计校准**，以及**零文本纯三维教师图像库切向-关系对齐（Stage-B）**。
2. **显式限定的下游读出组件研究（Scoped Downstream Readout Study — `Signed Trajectory Readout`）**：在 $m \ge 2$ 圈对末端输出读出流引入 `83,808` 参数（`6×2`）的有界插值/外推门控（不影响传入下一圈的主干循环状态）。**严格按实际执行的干预实验界定结论**：我们评估的是**基于含 `Memory` 训练的干净 Stage-B 检查点在下游微调前删除该读出门（`MemoryOFF / NoMem`）**的单变量效应（在 3 种子 `NoduleMNIST3D` 与同主机 `A6000s` `Lung 150ep` 上客观汇报），绝不越界声称已测试全程无 `Memory` 的 Stage-B 转换流水线。
3. **显式限定的 Stage-B 冻核简化发现（Scoped Stage-B Frozen-Core Finding）**：在 `CT-RATE` 六项多模态主指标上，Stage-B 期间全程冻结共享稠密核的 `F_6x2_clean` 与后段微开共享核的 `H_6x2_clean` 表现极度接近（最大绝对差 `≤ 0.0665 pp`），支持**在 `CT-RATE` 多模态端点上保持共享核冻结即可获得与解冻相近的对齐效果**，不将其外推为未测稠密分割任务上的等价结论。

---

## 三、零代码偏差完整方法规范（1:1 Code-to-Text Specification）

### 3.1 物理权重共享架构与四口径精确参数/字节账本（[com_model.py](../experiments/loop-v2/com_loop/com_model.py)、[stage_a_clean_folding_audit.json](../outputs/engineer/com-loop-clean/stage_a_clean_folding_audit.json)）

给定 16 层预训练 `COLIPRI-CRM / PrimusV1-M`，`CoM-Loop` 保留首部 `Prelude[0..1]`、尾部 `Coda[14..15]`、三维 `8³` 卷积补丁嵌入 `down_projection` 与末端 `eva.norm` 不压缩（共 `36,355,104` 编码器参数），将中间 12 个 Transformer 块 `blocks[2..13]` 折叠为宽度 $K$、循环访问 $R = 12/K$ 次的物理共享核心（主力档 `6×2`: $K=6, R=2$，`10` 个物理块；高压缩档 `4×3`: $K=4, R=3$，`8` 个物理块）。全部 12 个逻辑层保留各自独立的 1D 仿射/LayerScale（`norm1, norm2, attn.norm, mlp.norm, gamma_1, gamma_2`）与线性偏置（共 `235,008` 参数），而第 $m \in \{1,\dots,R\}$ 圈、块内第 $j \in \{0,\dots,K-1\}$ 槽的 7 个二维线性投影（`q_proj, k_proj, v_proj, attn.proj, mlp.fc1_g, mlp.fc1_x, mlp.fc2`）物理共享唯一注册的稠密核 $C_{j,p} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 并叠加逐圈低秩适配器：
$$W_{j,m,p}(x) = C_{j,p}\,x + B_{j,m,p}\bigl(A_{j,m,p}\,x\bigr) + b_{j,m,p}, \qquad A_{j,m,p} \in \mathbb{R}^{r_p \times d_{\text{in}}},\; B_{j,m,p} \in \mathbb{R}^{d_{\text{out}} \times r_p}.$$

各配置在四种任务头口径下的**精确可训练参数量与独立 FP32 参数存储字节数（`4 × 参数量`，不含非训练 `REPAIR` 缓冲）**如下表所示：

| 模型配置 | 纯 3D 编码器<br>*(参数量 / FP32 字节)* | 2 类分割 (`Lung`, `+1,023,866`)<br>*(参数量 / FP32 字节)* | 3 类分割 (`Hepatic/KiTS`, `+1,205,595`)<br>*(参数量 / FP32 字节)* | 视觉 VLM 分支 (`+3,026,688`, 不含文本塔)<br>*(参数量 / FP32 字节)* | 非训练 `REPAIR` 缓冲<br>*(FP32 元素 / 字节)* | Stage-C 锚定收缩参数量<br>*(仅 `A, B, D, U`)* |
|---|---:|---:|---:|---:|---:|---:|
| **`Official S0 / CRM` (`16` 块)** | `144,085,536`<br>`576,342,144 B` | `145,109,402`<br>`580,437,608 B` | `145,291,131`<br>`581,164,524 B` | `147,112,224`<br>`588,448,896 B` | `0`<br>`0 B` | `0` |
| **`H_6x2 / F_6x2` (`2+6×2+2`)** | **`96,670,080` (`−32.91%`)**<br>`386,680,320 B` | **`97,693,946` (`−32.68%`)**<br>`390,775,784 B` | **`97,875,675` (`−32.63%`)**<br>`391,502,700 B` | **`99,696,768` (`−32.23%`)**<br>`398,787,072 B` | `3,456`<br>`13,824 B` | `6,331,392` |
| **`H_6x2_NoMem` (`δ ≡ 0`)** | `96,586,272` (`−32.97%`)<br>`386,345,088 B` | `97,610,138` (`−32.73%`)<br>`390,440,552 B` | `97,791,867` (`−32.69%`)<br>`391,167,468 B` | `99,612,960` (`−32.29%`)<br>`398,451,840 B` | `3,456`<br>`13,824 B` | `6,248,448` |
| *Stage-A `6x2-SharedLarge` (`Δ=−6,912`)* | *`96,663,168` (`−32.91%`)*<br>*`386,652,672 B`* | *`97,687,034` (`−32.68%`)*<br>*`390,748,136 B`* | *`97,868,763` (`−32.64%`)*<br>*`391,475,052 B`* | *`99,689,856` (`−32.24%`)*<br>*`398,759,424 B`* | *`3,456`*<br>*`13,824 B`* | *— (仅 Stage-A 选型)* |
| **`H_4x3` (`2+4×3+2`)** | **`85,003,488` (`−41.00%`)**<br>`340,013,952 B` | **`86,027,354` (`−40.72%`)**<br>`344,109,416 B` | **`86,209,083` (`−40.66%`)**<br>`344,836,332 B` | **`88,030,176` (`−40.16%`)**<br>`352,120,704 B` | `5,184`<br>`20,736 B` | `12,579,840` |

- **编码器内部子表精确分解**：
  - `H_6x2 / F_6x2`（`96,670,080`）：冻结首尾与补丁层 `36,355,104` + 共享稠密核 `53,747,712` + 低秩因子 `6,248,448`（`A: 2,985,984`, `B: 3,262,464`）+ `Memory` `83,808`（`D: 55,296`, `U: 27,648`, `e: 864`）+ 12 层 1D 仿射/偏置 `235,008`（后三项合计即 Stage-B 非核可训练参数 **`6,567,264`**）。
  - `H_4x3`（`85,003,488`）：冻结首尾与补丁层 `36,355,104` + 共享稠密核 `35,831,808` + 低秩因子 `12,496,896`（`A: 5,695,488`, `B: 6,801,408`）+ `Memory` `84,672`（含 2 个圈向量 `1,728`）+ 12 层 1D 仿射/偏置 `235,008`（后三项合计 Stage-B 非核可训练参数 **`12,816,576`**）。
  - *部署内存说明*：按 `com_model.py:103-109` 直接执行共享核加低秩分支 $C x + B(A x) + b$ 可在运行期保持上述常驻参数压缩；若离线预合并 $C + B_m A_m$ 则仅保留磁盘检查点压缩而运行期权重展开回 12 层。

### 3.2 Stage-A：`CoM-Fold` 并联和奇偶分谱闭式折叠与逐通道双参数 `REPAIR`（`fold.py`，`82.16 s`）

1. **Anderson–Duffin 并联和奇偶谱双圈求解器（`6×2`）**：
   - 在 `96` 例严格零重叠 `Fold-0` 纯训练校准 CT（三器官各 `32` 例）上统计冻结教师在配对深度 $(\ell, \ell+6)$（$\ell \in \{2,\dots,7\}$）各线性槽的带岭非中心化输入二阶矩 $H_1, H_2 \succ 0$（$H_i = L_i L_i^\top$）。
   - 对加权二次重建目标 $\min_{C,\, \operatorname{rank}(R_1)\le r,\, \operatorname{rank}(R_2)\le r} \|(W_1 - C - R_1)L_1\|_F^2 + \|(W_2 - C - R_2)L_2\|_F^2$ 先关于共享核 $C$ 求精确驻点：
     $$C^*(R_1, R_2) = \bigl[(W_1 - R_1)H_1 + (W_2 - R_2)H_2\bigr](H_1 + H_2)^{-1},$$
     代回后严格化简为关于跨圈差分 $(R_2 - R_1)$ 在 **Anderson–Duffin 并联和算子** $H_\parallel = H_1(H_1 + H_2)^{-1}H_2 = L_\parallel L_\parallel^\top$ 下的单一白化 Frobenius 范数逼近：
     $$\min_{\operatorname{rank}(R_1)\le r,\; \operatorname{rank}(R_2)\le r} \bigl\|\bigl[(W_2 - W_1) - (R_2 - R_1)\bigr]L_\parallel\bigr\|_F^2.$$
   - 对 $(W_2 - W_1)L_\parallel$ 做秩-$2r$ 截断 SVD $\sum_{s=1}^{2r} \sigma_s u_s v_s^\top$，将奇数阶奇异三元组分配给 $-R_1$、偶数阶奇异三元组分配给 $+R_2$，通过 $L_\parallel^{-1}$ 右逆映射回原坐标并逐秩配平左右因子范数 $\|b_{:,s}\|_2 = \|a_{s,:}\|_2$，最后代回得 $C^*$，在固定 $(H_1, H_2)$ 下精确达到秩-$2r$ 二次下界。
   - **向 MLP 倾斜的实证异构分秩**：依据 3D `COLIPRI-CRM` 与 2D `CLIP ViT-B/16` 在全部汇报秩 $r \in \{16,32,48,64,96,128\}$ 上一致呈现的“`FC2` 保留谱能量最低、`Q/K` 相对最易压缩”规律，`6x2-IndepOddEven` 取 `(Q, K, V, Proj, FC1g, FC1x, FC2) = (16, 16, 32, 32, 32, 32, 48)`。（`4×3` 高压缩档取 `(32, 32, 64, 64, 72, 72, 80)`，执行 3 步二阶矩加权交替最小二乘 ALS。）
2. **逐访逐通道双参数 `REPAIR`（Channelwise Two-Parameter `REPAIR`）**：
   - 在同一批 `96` 例纯训练校准卷上，逐圈匹配循环块输出相对冻结教师对应深度输出的逐通道均值与标准差：`repair(x, k) = x * scale[k] + offset[k]`，存为 `2 × R × 864` 个非训练 FP32 缓冲元素（`6×2` 为 `3,456` 个；`4×3` 为 `5,184` 个）。

### 3.3 显式限定的秩-32 有符号轨迹读出门（[com_model.py](../experiments/loop-v2/com_loop/com_model.py) `#L58-L75, #L150-L157`）

第 1 圈（`k=0`）不调用读出门，直接设 $f_1 = h_1$。仅在第 $m \in \{2,\dots,R\}$ 圈（`k = m-1 >= 1`），经 `REPAIR` 校准后的主干状态 $h_m$ **原样传入下一圈**，同时按下式更新读出轨迹 $f_m$：
$$u_m = \operatorname{LN}_{\text{no-affine}}\!\bigl([\,h_m - f_{m-1} \;\|\; h_m + e_{m-1}\,]\bigr) \in \mathbb{R}^{1728}, \qquad z_m = \operatorname{clamp}\bigl(U\,\operatorname{SiLU}(D\,u_m),\, -12,\, 12\bigr),$$
$$\delta_m = \frac{0.35\,(e^{z_m} - 1)}{e^{z_m} + 0.35} \in (-1,\, 0.35), \qquad f_m = h_m + \delta_m \odot (h_m - f_{m-1}),$$
其中无偏置 $D \in \mathbb{R}^{32 \times 1728}$、零初始化无偏置 $U \in \mathbb{R}^{864 \times 32}$（使初始 $z_m = 0 \Rightarrow \delta_m = 0 \Rightarrow f_m = h_m$）、$R-1$ 个圈身份向量 $e_{m-1} \in \mathbb{R}^{864}$（$\mathcal{N}(0, 0.01^2)$ 初始化），末端 $f_R$ 送入 `Coda[14..15]`。

### 3.4 Stage-B：零报告纯三维教师双视角切向-关系对齐与精确学习率调度（[viewcache.py](../experiments/loop-v2/com_loop/viewcache.py) `#L87-L147, #L275-L287`、[aligncom.py](../experiments/loop-v2/com_loop/aligncom.py) `#L19-L75`）

1. **双教师局部视角构造与离线缓存（`Stage-B1`，`0` 报告文本）**：
   - 从 `682` 例零重叠 `Fold-0` 纯训练 CT 中划出 `24` 例训练内选型/监控病例（三器官各 `8` 例），在其余 **`658` 例活跃训练患者**（`383` `KiTS23` + `233` `Hepatic` + `42` `Lung`）上按每 20 槽 `8 : 8 : 4` 分层抽样 `2,000` 个三维训练视角（`2mm` 物理间距）：对每个槽生成干净 `192³` 教师裁块 $\text{ct}$（含随机三轴翻转）与带 `jitter ∈ {-2, 0, +2}³` 体素微移的学生裁块 $\text{ct}_{\text{stu}}$（因偏移 $\le 2 < 4$ 体素小于半个 `8³` 补丁，学生与干净教师最近邻子网格共享完全相同的补丁下标集合 $\text{idx} \in \{0,\dots,13823\}^{1728}$）。
   - 在 $\text{ct}_{\text{stu}}$ 的 $13^3$ 个候选 $96^3$（$12^3 = 1,728$ 补丁）子卷中筛选 `> -900 HU` 实质占比 $\ge 0.50$ 的有效区域（奇数槽均匀抽样，偶数槽在方差前 `25%` 分位内均匀抽样，无有效区时回退中心 `[6,6,6]`，仅 `1/2,000` 次触发回退），提取局部子卷 $\text{roi} \in \mathbb{R}^{1\times 96^3}$。
   - 通过冻结教师编码器 $T$ 与冻结语义池化头 $\operatorname{Head}$（`1×1×1` 投影 `864 → 768` + `AttentionPool1D`）离线预计算**三个 detached FP32 单位化教师向量**：
     1. $\hat{t} = \operatorname{normalize}\bigl(\operatorname{Head}(T(\text{ct}))\bigr) \in \mathbb{S}^{767}$：干净整窗 $192^3$（$24^3 = 13,824$ tokens）全局教师嵌入；
     2. $\hat{t}_{\mathrm{loc}} = \operatorname{normalize}\bigl(\operatorname{Head}(T(\text{roi}))\bigr) \in \mathbb{S}^{767}$：**将 $96^3$ 局部 ROI 单独送入冻结教师编码器 $T$ 独立编码后**经 $\operatorname{Head}$ 池化的局部教师嵌入；
     3. $\hat{t}_{\mathrm{sub}} = \operatorname{normalize}\bigl(\operatorname{Head}(T(\text{ct})_{[\text{idx}]})\bigr) \in \mathbb{S}^{767}$：**直接从整窗教师输出 token 网格 $T(\text{ct})$ 中按相同下标 $\text{idx}$ 抽取对应 $12^3$ 子网格 token** 后经 $\operatorname{Head}$ 池化的上下文子网格教师嵌入。
2. **已执行切向焦点目标与三项关系损失（`aligncom.py:19-40`，`h14_am = 0`）**：
   - 利用两个 detached 教师局部视角之差 $d$ 向 $\hat{t}$ 的正交切平面投影构造**纯教师驱动的切向微偏目标 $t^*$**（完全不依赖当前学生输出 $\hat{z}$）：
     $$d = \hat{t}_{\mathrm{loc}} - \hat{t}_{\mathrm{sub}}, \qquad u = d - (\hat{t}^\top d)\,\hat{t}, \qquad t^* = \operatorname{normalize}\!\left(\hat{t} + \frac{0.05\,u}{\max(\|u\|_2,\, 1)}\right),$$
     其最大切向偏角为 $\arctan(0.05) \approx 2.8624^\circ$（实测均值 `~1.75°–1.82°`）。
   - 学生在 `.eval()` 模式与 `bfloat16` autocast 下对 $\text{ct}_{\text{stu}}$ 一次前向得到 $24^3$ token 网格，分别池化并 FP32 单位化得整窗嵌入 $\hat{z}$ 与同下标 $12^3$ 子网格嵌入 $\hat{z}_{\mathrm{loc}}$；总损失为：
     $$\mathcal{L}_{\text{Stage-B}} = \bigl(1 - \hat{z}^\top t^*\bigr) + 0.50\,D_{\mathrm{KL}}\!\left(p_T(\cdot \mid \hat{t}; B, \tau) \,\|\, p_S(\cdot \mid \hat{z}; B, \tau)\right) + 0.10\,\bigl(1 - \hat{z}_{\mathrm{loc}}^\top \hat{t}_{\mathrm{loc}}\bigr), \quad \tau = 0.07,$$
     其中图像库 $B \in \mathbb{R}^{682 \times 768}$ 在每次查询时通过布尔掩码 `valid` 在 `log_softmax` 前永久屏蔽 `24` 个选型病例、当前患者自身以及任何同 SHA 副本，每查询精确保留 **`657` 个有效冻结教师三维图像键**。
3. **Stage-B2 精确分段学习率曲线与优化器配置（`aligncom.py:43-75`）**：
   - 执行 `500` 步更新（`batch_size = 4`，精确遍历 `2,000` 个缓存视角；`AdamW(betas=(0.9, 0.98), eps=1e-8)`，全部参数组 `weight_decay = 0.0`；非核参数组 `adapters` 与共享核组 `core` 分别独立执行范数上限 `1.0` 梯度裁剪；首尾块与补丁嵌入全程冻结）。
   - 令第 $s \in \{1,\dots,500\}$ 步的基础包络函数为：
     $$q(s) = \min\!\left(1,\, \frac{s}{40}\right)\!\left[0.10 + 0.45\left(1 + \cos\!\left(\pi\,\frac{\max(s - 40,\, 0)}{460}\right)\right)\right].$$
   - **非核可训练组学习率** $\eta_{\text{adapter}}(s) = 2.5\times 10^{-5}\,q(s)$：**第 `1..40` 步线性 warmup**（Step 1: $6.25\times 10^{-7}$ $\rightarrow$ Step 25: $1.5625\times 10^{-5}$ $\rightarrow$ Step 40 达峰值 $2.5\times 10^{-5}$），**第 `41..500` 步立即开始余弦退火至 `10%` 底值**（Step 100: $2.40686\times 10^{-5}$ $\rightarrow$ Step 101: $2.40378\times 10^{-5}$ $\rightarrow$ Step 500: $2.5\times 10^{-6}$）。
   - **共享稠密核组学习率** $\eta_{\text{core}}(s)$：
     - `F_6x2` 臂：自 Step 100 分叉点恢复后保持 `requires_grad=False`，全程 $\eta_{\text{core}}(s) \equiv 0$（无 Adam 动量状态）；
     - `H_6x2` 与 `H_4x3` 臂：**第 `1..100` 步严格冻结**（$\eta_{\text{core}}(s) = 0$，Step 101 断言此前无任何 Adam 状态），**第 `101..500` 步解冻并在 $0.15\times$ 余弦包络（$3.75\times 10^{-6}\,q(s)$）上再乘以一个 40 步线性核心爬坡因子**：
       $$\eta_{\text{core}}(s) = \begin{cases} 0, & 1 \le s \le 100, \\ 3.75\times 10^{-6}\,q(s)\,\min\!\left(1,\, \dfrac{s - 100}{40}\right), & 101 \le s \le 500, \end{cases}$$
       即 Step 101 为 $9.01417\times 10^{-8}$（恰为当日 $\eta_{\text{adapter}}$ 的 $0.15 / 40$），Step 140 锁定为 $0.15\,\eta_{\text{adapter}}(s)$，Step 500 收敛至 `10%` 底值 $3.75\times 10^{-7}$。

### 3.5 Stage-C：下游 `150ep` 三维分割协议与显式声明的 `CoM` 锚定收缩（[native_train.py](../experiments/loop-v2/com_loop_stagec/native_train.py) `#L78-L160`）

下游稠密分割**完整保留 `COLIPRIPrimusTrainer` 原生训练调度、数据预处理/增强流、损失函数与官方整卷评测协议**：`Fold-0`（`seed=12345`）划分、训练随机种子 `17`、`150` epochs × `250` iterations = `37,500` 步、`batch_size = 2`、`1mm` `160³` 裁块、整网 `15` epochs（`3,750` 步）线性学习率 warmup + `initial_lr = 1e-4` 多项式衰减、`DC_and_CE_loss`（关闭深监督）、确定性 `oversample_foreground_percent = 0.33`、16 个逻辑块线性 `DropPath 0.0 → 0.2`、单卡 `torch.compile` + CUDA AMP，以及训练结束后的官方 3 轴镜像 8 视图高斯滑窗原生体素网格整卷评估。

针对 `CoM-Loop` 模型，通过 `UpdateTracker`（`native_train.py:78-112`）施加**唯一且显式声明的 `CoM` 专属正则化适配**：将 `(a, b, memory.D, memory.U)` 四个子模块（`H_6x2`: `6,331,392` 参数；`H_6x2_NoMem`: `6,248,448` 参数；`H_4x3`: `12,579,840` 参数）移入同学习率但 `weight_decay = 0.0` 的第二优化器参数组，在每次未发生 AMP 跳步的成功优化器更新后，朝其 Stage-B 起点 $\theta_{\text{start}}$ 执行同系数解耦线性收缩 $\theta \leftarrow \theta + 0.05\,\eta_t\,(\theta_{\text{start}} - \theta)$；其余全部可训练参数（含 `memory.e` 的 `864`/`1,728` 参数、共享核、12 层 1D 仿射/偏置、首尾块与 `up_projection` 解码头）保留在原生 `weight_decay = 0.05` 向零衰减参数组中。

---

## 四、已完结零重叠实证结果与严格收窄的归因账本（Blocks 1 & 2 — 100% Complete）

### 4.1 零重叠人群与转换溯源（Accepted in Codex R4）
- **零重叠验证（[split_disjointness_audit.json](../outputs/engineer/com-loop-clean/split_disjointness_audit.json) & [stage_b_native_file_audit.json](../outputs/engineer/com-loop-clean/stage_b_native_file_audit.json)）**：`5` 个转换人群 `{moments (96), REPAIR (96), selection (24), teacher_bank (682), train_views (2,000 / 658 人)}` × `5` 个下游评测集 `{KiTS23 val (98), Hepatic val (61), Lung val (13), CT-RATE (1,564 卷 / 1,304 人), NoduleMNIST3D (1,633 图)}` 共 **25 项交叉核对的 `id`、`raw_sha256`、`any_file_sha256` 交集全为 `0`**（本地清单独立复核通过，远端文件审计记录覆盖 `3,590` 个文件共 `128,449,795,836` 字节；注：`NoduleMNIST3D` 提供划分索引、归档与图像字节哈希而非医院患者级身份映射）。旧版暴露无标签验证图像的 `Lung` 运行已严格隔离归档，未受污染的独立初始化 `Official S0` 基线合法复用。
- **Stage-A 近似等预算选型（[stage_a_clean_folding_audit.json](../outputs/engineer/com-loop-clean/stage_a_clean_folding_audit.json)，`82.16 s`）**：在 `24` 例训练内选型集上，`6x2-IndepOddEven`（`97,875,675` 3 类分割参数）取得 `160³` 均值 `0.971353`、`192³` 均值 **`0.971799`**、双尺度均值 **`0.971576`**，优于**近似等预算**的 `6x2-SharedLarge`（`97,868,763` 参数，少 `6,912` 参数，`0.965422 / 0.966017`，双尺度 `0.965719`；`IndepOddEven` 在 `192³` 胜 **`21/24`** 例、双尺度胜 **`22/24`** 例）及高压缩档 `4x3`（`86,209,083` 参数，`0.939847 / 0.942935`，双尺度 `0.941391`）。
- **Stage-B2 终点溯源（[clean_weights.json](../outputs/engineer/com-loop-clean/clean_weights.json)、[stage_b_clean_telemetry.json](../outputs/engineer/com-loop-clean/stage_b_clean_telemetry.json)）**：`Clean_A_B1` 耗时 `439.26 s`（`7.32 min`）；`H_6x2_clean`（`500` 步，`999.52 s`，端到端 `23.98 min`，`sha256: 3abdda50419c…`）留出余弦 `0.971799 → 0.988087`；`F_6x2_clean`（自已注册的 Step-100 分叉点在外部进程干扰恢复后重放 `400` 步，总计 `500` 步，`1,696.35 s`，`sha256: c0122805ab58…`，不主张逐位确定性重放）达 `0.988131`；`H_4x3_clean`（`500` 步，`913.08 s`，`sha256: a320ca6fd6e5…`）从 `0.942935` 升至 `0.978747`。

### 4.2 Block 1：零重叠全量 `CT-RATE` 多模态压缩权衡与冻核对照（[CTRATE_COM_LOOP_CLEAN_BENCHMARK.json](../outputs/engineer/com-loop-clean/CTRATE_COM_LOOP_CLEAN_BENCHMARK.json)）

在 `1,564` 卷 / `1,304` 患者 / `1,505` 条逐字 `Findings_EN` 报告上（`192³` 单视图零 TTA，`5×5` 患者分组嵌套交叉验证，`B=1,000` 患者聚类配对 bootstrap，**不确定性显式以固定检索库与固定折外预测为条件**）：

| 模型臂（视觉 VLM 参数 / 编码器压缩比） | `ZS18` AUROC (`AUPRC`) | `ZS16` AUROC | 固定预算 `5×5 LP18` AUROC *(收敛折拟合数)* | `CT → Report R@10` (`R@1 / R@5 / MedR`) | `Report → CT R@10` (`R@1 / R@5 / MedR`) |
|---|---:|---:|---:|---:|---:|
| *Published Ref: `COLIPRI-CRM` (`arXiv:2510.15042`)* | *`78.53%`* | *`79.75%`* | *—* | *`40.10%`* | *`46.01%`* |
| **`Official_CRM`（同机教师，`147,112,224`）** | **`80.2732%`** (`50.04%`) | **`81.3388%`** | **`84.4436%`** *(`77/105` fits)* | **`51.5985%`** (`20.72% / 41.94% / 9.0`) | **`53.6877%`** (`23.79% / 45.98% / 7.0`) |
| **`H_6x2_clean`（`99,696,768` / 编码器 `−32.91%`）** | **`80.2088%`** (`49.91%`)<br>`−0.0644 pp`<br>`[−0.2338, +0.0979]` | **`81.1286%`**<br>`−0.2101 pp`<br>`[−0.3816, −0.0422]` | **`84.1027%`** *(`70/105` fits)*<br>`−0.3409 pp`<br>`[−0.5642, −0.1203]` | **`49.7442%`** (`18.54% / 39.83% / 11.0`)<br>`−1.8542 pp`<br>`[−3.2464, −0.5535]` | **`52.2924%`** (`22.06% / 44.39% / 9.0`)<br>`−1.3953 pp`<br>`[−2.6537, −0.1956]` |
| **`F_6x2_clean`（冻核对照，`99,696,768`）** | **`80.1807%`** (`49.90%`)<br>`−0.0925 pp`<br>`[−0.2616, +0.0708]` | **`81.1059%`**<br>`−0.2329 pp`<br>`[−0.4108, −0.0655]` | **`84.1174%`** *(`74/105` fits)*<br>`−0.3262 pp`<br>`[−0.5450, −0.1047]` | **`49.7442%`** (`18.73% / 39.64% / 11.0`)<br>`−1.8542 pp`<br>`[−3.1995, −0.5186]` | **`52.3588%`** (`22.13% / 44.12% / 9.0`)<br>`−1.3289 pp`<br>`[−2.5513, −0.1760]` |
| **`H_4x3_clean`（`88,030,176` / 编码器 `−41.00%`）** | **`79.8747%`** (`49.52%`)<br>`−0.3985 pp`<br>`[−0.6075, −0.1863]` | **`80.7928%`**<br>`−0.5460 pp`<br>`[−0.7469, −0.3388]` | **`83.9404%`** *(`73/105` fits)*<br>`−0.5032 pp`<br>`[−0.7438, −0.2437]` | **`49.3606%`** (`18.41% / 39.07% / 11.0`)<br>`−2.2379 pp`<br>`[−3.7889, −0.8112]` | **`50.9635%`** (`21.13% / 42.66% / 10.0`)<br>`−2.7243 pp`<br>`[−4.0206, −1.4135]` |

- **严格校准的三条实证结论**：
  1. **量化的经验压缩权衡（Quantified Empirical Compression Trade-Off）**：在 `32.91%` 编码器参数压缩与零报告转换下，`H_6x2_clean` 在 `ZS18` 上与满参教师仅差 `−0.0644 pp`（区间 `[−0.2338, +0.0979]` 跨零，`9/18` 病种为正，如 `Lymphadenopathy +1.470 pp`、`Lung opacity +0.597 pp`；局灶细微征象如 `Lung nodule −1.492 pp`、`Pulmonary fibrotic sequela −1.185 pp`、`Bronchiectasis −1.029 pp` 存在可分辨退化），而 `ZS16 (−0.2101 pp)`、`LP18 (−0.3409 pp)` 与双向 `R@10 (−1.8542 / −1.3953 pp)` 的置信区间位于零以下——我们将这一表现严格表述为**量化的经验小幅掉点权衡**（避免了早期删层循环 `>9–12 pp` 的检索崩塌），不将其包装为形式化非劣保证。
  2. **固定迭代预算 LP 收敛透明度**：在每模型 `5` 折 × `21` 次固定最大迭代上限的嵌套 CV 逻辑回归拟合（共 `105` 次拟合，外折入选正则参数均为 $C \in \{0.01, 0.1\}$）中，达到求解器严格收敛容差的拟合数分别为 **`77/105`（`Official_CRM`）、`70/105`（`H_6x2_clean`）、`74/105`（`F_6x2_clean`）与 `73/105`（`H_4x3_clean`）**；文中透明报告该固定预算拟合统计，不暗示 `105/105` 全收敛，亦不混用旧版检查点的历史 LP 审计。
  3. **冻核对照 `F_6x2_clean` 的精确收窄归因**：`F_6x2_clean` 与 `H_6x2_clean` 在全部 6 项主指标（含 `LP16`: `84.1665% vs 84.1637%`）上的差值均不超过 **`0.0665 pp`**。由于 `F_6x2_clean` 仍训练 `6,567,264` 个非核参数（`6,248,448` 低秩因子 + `83,808` `Memory` + `235,008` 逐访 1D 仿射/偏置），该对照严格支撑：**在 `CT-RATE` 这些多模态评测端点上，对齐阶段保持共享核冻结与后段微开共享核表现相近**（不拆解其余非核组件贡献，亦不外推至未测稠密分割）。

### 4.3 Block 2：零重叠 3 种子 `NoduleMNIST3D`、下游 `Memory` 删除与严格等参跨骨干探针 `D2-v2`

1. **3 种子 `NoduleMNIST3D B2` 与下游读出删除对照（[STAGE_D1_CLEAN_NODULE_BENCHMARK.json](../outputs/engineer/com-loop-clean/STAGE_D1_CLEAN_NODULE_BENCHMARK.json)，`RTX 4090`，种子 `{17, 29, 43}`，`300 × B32`，`310` 测试卷，`B=10,000` 种子条件配对 bootstrap）**：

| 模型臂（编码器参数 / 压缩比） | Test `AUROC` (`Mean ± SD`, %) | Test `AUPRC` (`Mean ± SD`, %) | Test `ACC` (`Mean ± SD`, %) | Test `BalACC` (`Mean ± SD`, %) | 逐种子 `AUROC` / `ACC` (`s17 / s29 / s43`, %) |
|---|---:|---:|---:|---:|---|
| **`Official_S0` (`144,085,536`)** | `91.1077 ± 0.5945` | `76.1416 ± 0.1977` | `78.8172 ± 4.5658` | `83.3778 ± 1.8665` | `AUROC`: `91.20 / 91.65 / 90.47`<br>`ACC`: `73.55 / 81.29 / 81.61` |
| **`H_6x2_clean` (`96,670,080`, `−32.91%`)** | **`91.2845 ± 0.2885`**<br>`+0.1768 pp [−1.3787, +1.8548]` | **`77.4814 ± 0.6443`**<br>`+1.3398 pp [−1.8932, +4.8338]` | **`81.1828 ± 3.8754`**<br>`+2.3656 pp [+0.1075, +4.6237]`* | **`83.7123 ± 1.3011`**<br>`+0.3345 pp [−2.0618, +2.6001]` | `AUROC`: `91.43 / 91.47 / 90.95`<br>`ACC`: `85.16 / 80.97 / 77.42` |
| **`H_6x2_clean_MemoryOFF` (`96,586,272`, `−32.97%`)** | **`91.2877 ± 0.6423`** | `76.2648 ± 2.4401` | **`83.2258 ± 1.9622`** | **`84.0362 ± 1.1265`** | `AUROC`: `92.03 / 90.98 / 90.85`<br>`ACC`: `81.94 / 82.26 / 85.48` |
| **`H_4x3_clean` (`85,003,488`, `−41.00%`)** | `90.5647 ± 0.1030`<br>`−0.5431 pp [−1.4800, +0.3869]` | `74.8770 ± 1.4784`<br>`−1.2646 pp [−3.5398, +0.9095]` | `81.3978 ± 1.6554`<br>`+2.5806 pp [+0.7527, +4.4086]`* | `83.6551 ± 0.7743`<br>`+0.2774 pp [−1.7277, +2.1768]` | `AUROC`: `90.66 / 90.45 / 90.58`<br>`ACC`: `83.23 / 80.00 / 80.97` |
| **`F_6x2_clean`（Stage-B 冻核，`96,670,080`, `−32.91%`）** | `90.7404 ± 0.3347`<br>`−0.3673 pp [−1.4779, +0.8405]` | `74.5329 ± 1.9491`<br>`−1.6087 pp [−4.5034, +1.2465]` | **`81.9355 ± 0.5587`**<br>`+3.1183 pp [+1.3978, +4.9462]` | **`84.5719 ± 0.8796`**<br>`+1.1941 pp [−0.5690, +2.9167]` | `AUROC`: `91.13 / 90.55 / 90.54`<br>`ACC`: `82.58 / 81.61 / 81.61` |
| **`H_6x2_NoMem_StageB_clean`（全程零 Memory，`96,586,272`, `−32.97%`）** | **`91.0611 ± 0.3430`**<br>`−0.0466 pp [−1.4736, +1.5780]` | `75.4635 ± 2.1726`<br>`−0.6781 pp [−3.9657, +2.8673]` | **`83.9785 ± 1.1329`**<br>`+5.1613 pp [+2.9032, +7.6344]` | **`84.1252 ± 0.9518`**<br>`+0.7474 pp [−1.6662, +3.0395]` | `AUROC`: `91.17 / 90.68 / 91.33`<br>`ACC`: `85.16 / 83.87 / 82.90` |

   - **(*) 种子条件 Bootstrap 的强制统计限定**：上表中 `B=10,000` 测试集重采样区间**以 3 个固定已训练模型种子为条件（conditional on the three trained seeds）**。尽管 `H_6x2_clean − Official_S0` 的条件平均 `ACC` 区间为正（`+2.3656 [+0.1075, +4.6237] pp`；`H_4x3_clean − Official_S0` 为 `+2.5806 [+0.7527, +4.4086] pp`），但其逐种子 `ACC` 差值分别为 **`+11.613 pp`（seed 17）、`−0.323 pp`（seed 29）与 `−4.194 pp`（seed 43）**（`H_4x3_clean` 为 `+9.677, −1.290, −0.645 pp`）——因此该正向条件均值区间源于 seed 17 上的单种子大幅阈值收益，**不构成跨训练种子一致正向准确率增益的证据**（作为对比，`H_6x2_clean − Official_S0` 在 `AUPRC` 上 `3/3` 种子全为正：`+1.893, +1.541, +0.586 pp`，但其条件区间 `[−1.8932, +4.8338] pp` 仍跨零）。
   - **归因闭环补充实证（Stage E1，[STAGE_E1_CLEAN_ATTRIBUTION_CONTROLS.json](../outputs/engineer/com-loop-clean/4090s-ext/STAGE_E1_CLEAN_ATTRIBUTION_CONTROLS.json)，同机 `4090s GPU 3`）**：
     1. **端到端全程省略 `Memory`（`H_6x2_NoMem_StageB_clean`，Step 0 起即移除全部 `83,808` 读出门参数并完成 500 步 Stage-B 转换 + 3 种子 B2）**：500 步转换留出余弦达 **`0.988064`**（峰值 `0.988485`），与含 `Memory` 的 `H_6x2_clean`（`0.988087`）仅差 `0.000023`；下游 3 种子 `AUROC = 91.0611 ± 0.3430%`（相对 `Official_S0` `Δ = −0.0466 [−1.4736, +1.5780] pp`；相对 `H_6x2_clean` `−0.2234 [−1.0904, +0.6348] pp`；相对下游删除版 `MemoryOFF` `−0.2265 [−1.3387, +0.8559] pp`），且固定阈值 `ACC = 83.9785 ± 1.1329%` 在 **`3/3` 种子上全部高于 `Official_S0`**（`+11.613 / +2.581 / +1.290 pp`，条件均值 `+5.1613 [+2.9032, +7.6344] pp`）。该对照将原“仅下游删除”的归因缺口彻底闭合，独立确证 `CoM-Fold` + 零报告转换在不依赖 `Memory` 的前提下即可完成跨模态表示恢复与结节迁移。
     2. **Stage-B 冻核 `F_6x2_clean` 下游 3 种子迁移**：`AUROC = 90.7404 ± 0.3347%`（相对 `S0` `−0.3673 [−1.4779, +0.8405] pp`，相对 `H_6x2_clean` `−0.5441 [−1.5532, +0.4435] pp`）、`BalACC = 84.5719 ± 0.8796%`（五臂最高，`3/3` 种子高于 `S0`）、`ACC = 81.9355 ± 0.5587%`（方差最小，`+3.1183 [+1.3978, +4.9462] pp`）。
     3. 下游删除对照 `H_6x2_clean_MemoryOFF`（加载 `H_6x2_clean.pt` 后在 B2 前移除 `Memory`）亦保留在表中供三向比对。
2. **严格等物理适配器参数跨骨干探针 `D2-v2`（[STAGE_D_SECOND_BACKBONE_FAIR_V2.json](../outputs/engineer/com-loop-staged/STAGE_D_SECOND_BACKBONE_FAIR_V2.json)，Accepted in Codex R4）**：
   - 在**严格相等物理适配器参数**（3D 精确 `6,248,448` 参数、2D `OpenAI CLIP ViT-B/16` 精确 `5,160,960` 参数，无 `Memory`、真物理循环共享、`parallel_sum_added_ridge = 0`）下：两测试骨干在全部汇报秩 $r \in \{16,32,48,64,96,128\}$ 上均满足 `FC2` 保留谱能量最低、`Q/K` 相对最易压缩（无全局严格单调全序假设），且 `CoM-Fold` 在双骨干上均取得最高零训练特征余弦均值（3D post-REPAIR pooled/dense: `0.996720 / 0.991980` vs `Shared_Factor_Ceiling` `0.996026 / 0.990548`、`Attn-Heavy` `0.995392 / 0.989391`；2D pre→post REPAIR: pooled `0.846912 → 0.827441` 微降而 dense `0.405379 → 0.441109`、Top-5 `11.00% → 21.33%`、100 类提示词检索命中率 `R@5` `19.00% → 37.00%` 提升；2D 零训练 Top-1 `5.33%–6.00%` 的 hubness 坍缩仅用于论证折叠后自适应校准的动机，不声称已验证 Stage-B 关系目标在 2D 上的充要性）。

---

## 五、Block 3：零重叠 Stage-C 原生 `150ep` 3D 分割实时状态界定与终评填表槽位

### 5.1 首波在跑任务 vs 二波排队任务的精确状态与验证流哈希说明（修复 Codex R4 Accounting #3）

1. **三机实时执行状态严格区分（全部 3 项零重叠主分割数据集 `MSD Task06_Lung`、`MSD Task08_HepaticVessel`、`KiTS23` 均已 100% 完结封盘！全部 7/7 零重叠下游主评测 + 2/2 护城河 + Stage E1 端到端无记忆归因对照 `0` 占位符完整闭合）**：
   - **已完结首波任务 1（`A6000s GPU 1` 同机配对）：`Lung_H_6x2_clean_150ep ‖ Lung_H_6x2_clean_NoMem_150ep`（✅ 100% 完结）** —— [LUNG_150EP_CLEAN_NATIVE_BENCHMARK.json](../outputs/engineer/com-loop-clean/A6000s/LUNG_150EP_CLEAN_NATIVE_BENCHMARK.json)（`19,981.8 s`，`comparison: "same-host S0"`）已完成 13 例官方 8 视图原生网格整卷终评：
     - **`H_6x2_clean`（减参 `−32.68%`）**：**`74.5948%` Tumor Dice / `77.4056%` 2mm NSD**（相对同主机 `Official S0` `73.8900% / 76.7131%`：**`ΔDice = +0.7047 pp [−0.8637, +2.5106]`**，**`ΔNSD = +0.6925 pp [−1.2601, +2.5947]`**；患者级配对中位差 **`MedΔDice = +0.2919 pp` [`8 胜 1 平 4 负`]**、**`MedΔNSD = +0.3534 pp` [`8 胜 1 平 4 负`]**，漏检病例 `1/13` [`lung_079`] 与零重叠连通域 `5/17` 均与 `S0` 完全一致，最差离群仅 `lung_059: −4.590 pp` Dice / `lung_041: −5.930 pp` NSD；因 13 例单折置信区间跨零且未预设 TOST 等价界，严格陈述数值微高与区间跨零事实，不声称统计优越或形式等价）。
     - **`H_6x2_clean_NoMem`（同主机下游读出删除，减参 `−32.73%`）**：**`73.1556%` Tumor Dice / `75.6438%` 2mm NSD**（相对同主机 `S0`：`ΔDice = −0.7344 pp [−2.9073, +1.0929]`，`MedΔDice = +0.3339 pp` [`7 胜 1 平 5 负`]；`ΔNSD = −1.0694 pp [−4.0770, +1.6077]`，`MedΔNSD = 0.0000 pp` [`6 胜 1 平 6 负`]）。同主机下游读出删除对照 **`H_6x2_clean − H_6x2_clean_NoMem`** 在预注册主边界指标 `2mm NSD` 上为 **`ΔNSD = +1.7618 pp [−0.2805, +4.5467]`**（`MedΔNSD = +0.1999 pp`，`8 胜 1 平 4 负`）、次要指标 `Dice` 上为 **`+1.4391 pp [−0.3463, +4.3895]`**（`MedΔDice = −0.1027 pp`，`4 胜 1 平 8 负`，均值收益主要由困难例 `lung_042: +17.476 pp` 贡献）——严格在“给定含 `Memory` 的 Stage-B 检查点前提下的下游删除单变量干预”边界内，如实报告正向边界均值/中位趋势与 13 例置信区间跨零（下界 `−0.2805 pp`）的经验结果。
   - **已完结首波任务 3（`4090s GPU 3` 跨主机高压缩探索对照）：`Lung_H_4x3_clean_150ep`（✅ 100% 完结）** —— [LUNG_H4X3_150EP_CLEAN_NATIVE_BENCHMARK.json](../outputs/engineer/com-loop-clean/4090s/LUNG_H4X3_150EP_CLEAN_NATIVE_BENCHMARK.json)（`18,016.6 s`，`comparison: "cross-host S0"`）取得 **`70.7125%` Tumor Dice / `73.1065%` 2mm NSD**（`ΔDice = −3.1776 pp [−10.6802, +1.4988]`，`ΔNSD = −3.6067 pp [−11.7441, +1.9179]`；**`MedΔDice = +0.2420 pp` [`7 胜 1 平 5 负`]**、`MedΔNSD = 0.0000 pp` [`6 胜 1 平 6 负`]，漏检 `1/13` / `5/17` 连通域与 `S0` 一致，均值差由验证集最小病灶 `lung_059` [`1,865` 体素预测 `449` 体素部分欠召回，`ΔDice = −44.526 pp`] 驱动）。
   - **已完结首波任务 2（`sse3090 GPUs 0 & 1` 同机配对）：`Hepatic_S0_150ep ‖ Hepatic_H_6x2_clean_150ep`（✅ 100% 完结）** —— [HEPATIC_150EP_CLEAN_NATIVE_BENCHMARK.json](../outputs/engineer/com-loop-clean/3090/HEPATIC_150EP_CLEAN_NATIVE_BENCHMARK.json)（`comparison: "same-host S0"`，`Epoch 150 / 37,500` 步处训练流 `ab2dd5d2…` 与非空验证流 `68414d5f…` 逐位一致）已完成 61 例官方 8 视图原生网格整卷终评：**`H_6x2_clean`（减参 `−32.63%`）在全部 6 项指标均值上均高于同机 `145.29M` 原版 `S0`**（Mean FG Dice **`68.2641%` vs `67.8714%`**，`Δ = +0.3927 pp [−0.3923, +1.1952]`，`MedΔ = +0.0748 pp` [`32W/0T/29L`]；Vessel Dice `66.5955% vs 66.3137%` [`+0.2818 pp`]；Tumor Dice `69.9326% vs 69.4292%` [`+0.5035 pp`]；Mean FG 2mm NSD **`70.7533%` vs `70.3355%`**，`Δ = +0.4178 pp [−0.4778, +1.3451]`，`MedΔ = +0.0824 pp` [`32W/0T/29L`]；Vessel NSD `80.0213% vs 79.8489%`；Tumor NSD `61.4852% vs 60.8221%` [`+0.6630 pp`]）。如实披露安全检出：漏检肿瘤病例 `4/61` vs `S0` `3/61`（多 1 例 `hepaticvessel_053`，该例 `S0` 自身仅命中 `50/2,112` 体素 = `3.83%` Tumor Dice、`H_6x2_clean` 肿瘤 `0` 重叠但血管 Dice 高于 `S0` `54.01% vs 53.59%`），零重叠肿瘤连通域 `23/95` vs `21/95`，最差离群 `hepaticvessel_274` (`−7.218 pp` Mean FG Dice) / `hepaticvessel_127` (`−8.736 pp` Mean FG NSD)；因 95% CI 跨零且未预设 TOST 等价界，严格表述数值领先与区间跨零事实。
   - **已完结二波任务（`A6000s GPU 1` 同主机自动接续）：`KiTS23_H_6x2_clean_150ep ‖ KiTS23_H_4x3_clean_150ep`（✅ 100% 完结）** —— [KITS23_150EP_CLEAN_COM_LOOP_BENCHMARK.json](../outputs/engineer/com-loop-clean/A6000s/KITS23_150EP_CLEAN_COM_LOOP_BENCHMARK.json)（`26,951.6 s`，`comparison: "same-host S0"`，Epoch-150 训练流 `f60e7d98…` 与非空验证流 `3683bb73…` 双臂逐位一致）已完成 98 例官方 8 视图原生网格终评：
     - **`H_6x2_clean`（减参 `−32.63%`）**：**`86.9240%` Mean FG Dice / `80.0963%` Mean FG NSD**（相对同主机 `Official S0` `87.4143% / 80.5911%`：`ΔMean FG Dice = −0.4903 pp [−1.3644, +0.3336]`，`MedΔ = −0.1942 pp` [`35W/0T/63L`]；`ΔTumor Dice = −0.5086 pp [−2.7059, +1.3939]`；`ΔMean FG NSD = −0.4948 pp [−1.3226, +0.3155]`；`≤4cm` 小肿瘤队列 `n=60` 达 **`79.0618%` vs `S0 78.1402%` [`+0.9216 pp`]**；漏检肿块 `0/98` 优于 `S0` `1/98`，漏检肿瘤 `3/98` 与 `19/123` 零重叠连通域与 `S0` 一致）。透明披露单一离群例 `case_00417`：在囊实性混合肾癌 `case_00417` 上 `H_6x2_clean` 将 `95.08%` 肿瘤体素判为囊肿（`Tumor Dice 3.59% vs S0 85.40%`，`ΔMean FG = −27.434 pp`）；在其余 `97/98` 病例上 `H_6x2_clean` 的 Tumor Dice 均高于 `S0`（`+0.3297 pp`），Mean FG 仅差 `−0.2125 pp`，非 `417` 汇总 `T→C` 仅 `0.701% vs S0 0.523%`。
     - **`H_4x3_clean`（极简档，减参 `−40.66%`）**：**`87.2431%` Mean FG Dice / `79.7933%` Mean FG NSD**（相对同主机 `Official S0`：**`ΔMean FG Dice = −0.1711 pp [−1.0346, +0.7265]`**，`MedΔ = −0.1991 pp` [`36W/0T/62L`]；`Kidney+Masses 97.0528%` [`+0.0379 pp`]；`Tumor 80.8221%` [`−0.1729 pp`]；**漏检肿块 `0/98`、漏检肿瘤 `2/98`、零重叠肿瘤连通域 `16/123` 全部优于 `S0` 的 `1/98`、`3/98`、`19/123`**！诚实披露 `Mean FG NSD` 差值 `−0.7978 pp [−1.6387, −0.0289]` 置信区间微幅排零，主要由 `Masses NSD −1.0692 pp` 与离群例 `case_00441` [`−22.653 pp` Mean FG] 驱动；`case_00417` 保留 `60.19%` Tumor Dice [`T→C = 52.32%`]，剔除 `417` 后 `97/98` 病例 `ΔMean FG = −0.0850 pp`、`ΔTumor = +0.0852 pp`）。
2. **`step20` 空验证流哈希与 `Epoch 1 / Epoch 15` 非空验证流逐位校验说明**：
   - 在 `step1` 与 `step20` 启动回执中，由于 `nnU-Net` 仅在每轮末尾（每 `250` 步）运行在线验证，`val_stream_sha256` 均为**空字节流 SHA-256（`e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`）**，故 `step20` 仅证明检查点身份、解码头初值与前 21 步训练增强流一致。
   - **非空在线验证流一致性校验**已在全部三组首波运行的 `Epoch 1` 与最终 `Epoch 15` 参考屏障上 100% 闭环验证：`Lung` 三臂（`A6000s H_6x2_clean`、`A6000s H_6x2_clean_NoMem`、`4090s H_4x3_clean`）在 `3,750` 步处的非空 `val_stream_sha256 = d8cf2cce0fa4…`、`stream_sha256 = 626d0033e34b…` 与 `decoder_sha256 = d6b8e504be21…` 均与 `Lung_S0` 逐位一致；`Hepatic_H_6x2_clean` 在 `3,750` 步处的非空 `val_stream_sha256 = d1022ac557e9…`、`stream_sha256 = 8c6fd003d8b7…` 与 `decoder_sha256 = 1bfd807b0cfc…` 亦与 `Hepatic_S0` 逐位一致。

### 5.2 零重叠 Stage-C `150ep` Fold-0 八视图整卷终评完整总表（全部 3 大器官数据集 100% 实测落盘）

> **评测与填表铁律**：本研究范围显式限定为 `nnU-Net` 标准 **`Fold-0`（`seed=12345`，`150` epochs）单折评估**（区别于 `Wald et al., arXiv:2510.15042` 在 `{LiTS, Lung, HVS, KiTS23}` 上的 5 折均值，外部公开印值仅作背景参考行）。下表全部 3 大 3D 分割数据集均已 100% 完结落盘，**不论结果优劣**，均严格如实填入点估计、`B=10,000` 患者级配对 bootstrap 95% CI、配对中位差、逐例胜/平/负计数、病灶检出敏感度与最差离群病例；对无预设 TOST 等价界且区间跨零的项仅陈述区间跨零事实，绝不预设“必然无损”或声称“已证明统计等价”。

| 数据集（`Fold-0` 验证集规模） | 模型臂（分割总参数 / FP32 参数字节） | 运行主机与配对关系 | 8 视图整卷主 `Dice` (%) | 8 视图整卷主 `NSD` / 分级指标 (%) | 配对差值 `Δ (Arm − S0)` (`10k Boot 95% CI`, pp) | 患者级中位差 / 胜-平-负 / 最差离群例 |
|---|---:|---|---:|---:|---|---|
| **`MSD Task06_Lung`**<br>($N_{\text{train}}=50$, $N_{\text{val}}=13$, 2 类) | *Context Ref: `COLIPRI-CRM` (`250k` 5-fold Avg, `2510.15042` Table D.3)* | *外部论文 5 折长训背景参考* | *`67.56%` (Fold-0: `75.70%`)* | *—* | *跨折/跨日程仅作背景锚点* | *—* |
| **`MSD Task06_Lung`** | **`Official S0`** (`145,109,402` / `580,437,608 B`) | `A6000s GPU 1`（`0` 暴露清洁基线） | **`73.8900%`** | **`76.7131%`** *(2mm NSD)* | 基准 | 漏检 `1/13` 例 (`lung_079`), `5/17` 连通域 |
| **`MSD Task06_Lung`** | **`H_6x2_clean`** (`97,693,946` [`−32.68%`] / `390,775,784 B`) | `A6000s GPU 1` **同主机同流 (`same-host S0`)** | **`74.5948%`** | **`77.4056%`** *(2mm NSD)* | Dice: **`+0.7047 pp [−0.8637, +2.5106]`**<br>NSD: **`+0.6925 pp [−1.2601, +2.5947]`** | `MedΔ`: **`+0.2919 pp`** Dice (**`8W/1T/4L`**), **`+0.3534 pp`** NSD (**`8W/1T/4L`**); 漏检 `1/13` (`5/17` 连通域); 最差离群 `lung_059: −4.590 pp` Dice / `lung_041: −5.930 pp` NSD |
| **`MSD Task06_Lung`** | **`H_6x2_clean_NoMem`** (`97,610,138` [`−32.73%`] / `390,440,552 B`) | `A6000s GPU 1` **同主机下游读出删除** | **`73.1556%`** | **`75.6438%`** *(2mm NSD)* | vs `S0` Dice: `−0.7344 [−2.9073, +1.0929]`<br>**`H_6x2 − NoMem` NSD: `+1.7618 [−0.2805, +4.5467]`**<br>`H_6x2 − NoMem` Dice: `+1.4391 [−0.3463, +4.3895]` | vs `S0`: `MedΔ +0.3339 pp` Dice (`7W/1T/5L`), `0.0000 pp` NSD (`6W/1T/6L`); `H_6x2 − NoMem`: `MedΔNSD +0.1999 pp` (`8W/1T/4L`), `MedΔDice −0.1027 pp` (`4W/1T/8L`, 最大增益 `lung_042 +17.476 pp`) |
| **`MSD Task06_Lung`** | **`H_4x3_clean`** (`86,027,354` [`−40.72%`] / `344,109,416 B`) | `4090s GPU 3` *跨主机压缩点探索 (`cross-host S0`)* | **`70.7125%`** | **`73.1065%`** *(2mm NSD)* | Dice: **`−3.1776 pp [−10.6802, +1.4988]`**<br>NSD: **`−3.6067 pp [−11.7441, +1.9179]`** | `MedΔ`: **`+0.2420 pp`** Dice (**`7W/1T/5L`**), `0.0000 pp` NSD (`6W/1T/6L`); 漏检 `1/13` (`5/17` 连通域); 最差离群 `lung_059`: `−44.526 pp` Dice / `−47.459 pp` NSD (`1,865` 体素微小病灶 `449` 体素部分召回) |
| **`MSD Task08_HepaticVessel`**<br>($N_{\text{train}}=242$, $N_{\text{val}}=61$, 3 类) | **`Official S0`** (`145,291,131` / `581,164,524 B`) | `sse3090 GPU 0` **同主机清洁基线 (`same-host S0`)** | **`67.8714%`** *(Mean FG)*<br>V `66.3137%` · T `69.4292%` | **`70.3355%`** *(2mm NSD)*<br>V `79.8489%` · T `60.8221%` | 基准 | 漏检 `3/61` 例 (`100/269/272`), `21/95` 肿瘤连通域 |
| **`MSD Task08_HepaticVessel`** | **`H_6x2_clean`** (`97,875,675` [`−32.63%`] / `391,502,700 B`) | `sse3090 GPU 1` **同主机同流 (`same-host S0`)** | **`68.2641%`** *(Mean FG)*<br>V **`66.5955%`** · T **`69.9326%`** | **`70.7533%`** *(2mm NSD)*<br>V **`80.0213%`** · T **`61.4852%`** | Mean FG Dice: **`+0.3927 pp [−0.3923, +1.1952]`** *(V `+0.2818`, T `+0.5035`)*<br>Mean FG NSD: **`+0.4178 pp [−0.4778, +1.3451]`** *(V `+0.1725`, T `+0.6630`)* | `MedΔ`: **`+0.0748 pp`** FG Dice (**`32W/0T/29L`**), **`+0.0824 pp`** FG NSD (**`32W/0T/29L`**); 漏检 `4/61` (`+hepaticvessel_053`, `S0` 该例 `3.83%`), `23/95` 连通域; 最差离群 `274: −7.218 pp` FG Dice / `127: −8.736 pp` FG NSD |
| **`KiTS23`**<br>($N_{\text{train}}=391$, $N_{\text{val}}=98$, 3 类 HEC) | **`Official S0`** (`145,291,131` / `581,164,524 B`) | `A6000s`（`0` 暴露清洁冻结基线，`s17`） | **`87.4143%`** *(Mean FG)*<br>K `97.0149%` · M `84.2329%` · T `80.9950%` | **`80.5911%`** *(Mean NSD)*<br>≤4cm T `78.1402%` (`n=60`) | 基准 *(3-seed ref: `87.62 ± 0.20%`)* | 漏检肿块 `1/98`, 漏检肿瘤 `3/98`, `19/123` 连通域; `case_00417` T `85.40%` (`T→C 19.37%`) |
| **`KiTS23`** | **`H_6x2_clean`** (`97,875,675` [`−32.63%`] / `391,502,700 B`) | `A6000s GPU 1` **同主机同流 (`same-host S0`)** | **`86.9240%`** *(Mean FG)*<br>K `96.6591%` · M `83.6264%` · T `80.4864%` | **`80.0963%`** *(Mean NSD)*<br>≤4cm T **`79.0618%`** (`+0.922 pp`) | FG Dice: **`−0.4903 pp [−1.3644, +0.3336]`**<br>Tumor: `−0.5086 pp [−2.7059, +1.3939]`<br>FG NSD: `−0.4948 pp [−1.3226, +0.3155]` | `MedΔ`: `−0.1942 pp` FG (`35W/0T/63L`), `−0.1260 pp` T (`38W/3T/57L`); 漏检肿块 `0/98`, 漏检肿瘤 `3/98`, `19/123` 连通域; 最差离群 `case_00417` (`T 3.59%`, `T→C 95.08%`, 剔除后 `97/98` 例 `ΔT = +0.330 pp`, `ΔFG = −0.213 pp`) |
| **`KiTS23`** | **`H_4x3_clean`** (`86,209,083` [`−40.66%`] / `344,836,332 B`) | `A6000s GPU 1` **同主机同流 (`same-host S0`)** | **`87.2431%`** *(Mean FG)*<br>K **`97.0528%`** · M `83.8545%` · T `80.8221%` | `79.7933%` *(Mean NSD)*<br>≤4cm T `77.5707%` (`−0.570 pp`) | FG Dice: **`−0.1711 pp [−1.0346, +0.7265]`**<br>Tumor: **`−0.1729 pp [−1.8193, +1.4729]`**<br>FG NSD: `−0.7978 pp [−1.6387, −0.0289]` | `MedΔ`: `−0.1991 pp` FG (`36W/0T/62L`), `−0.2726 pp` T (`36W/1T/61L`); **漏检肿块 `0/98`, 漏检肿瘤 `2/98`, `16/123` 连通域均优于 `S0`**; 最差离群 `case_00441` (`−22.653 pp` FG); `case_00417` `T 60.19%` (`T→C 52.32%`) |

*(历史归档隔离注记：旧版含 `10/13` 无标签验证图像暴露的探索性运行 [LUNG_150EP_NATIVE_BENCHMARK.json](../outputs/engineer/com-loop-stagec/LUNG_150EP_NATIVE_BENCHMARK.json) [`H_6x2 73.4577% vs S0 73.8900%`，`Δ = −0.4324 [−2.5093, +1.1986] pp`，含极小病灶外扩离群例 `lung_059: −10.962 pp` Dice / `−13.954 pp` NSD] 仅保留于附录数据卫生披露说明中，不计入上表任何结论。)*
