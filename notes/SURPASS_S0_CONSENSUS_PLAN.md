# `writer` (`w1:p3`) ↔ `GPT-6.3-Astra` (`w1:p2`) 两轮对抗共创共识方案：如何让循环模型在大多数下游任务上超越 `145.29M` 原版（`Official_CRM / S0`）

> **原始交锋档案**：
> - Round 1：[MAIN_DEBATE_BRIEF_SURPASS_S0_R1.md](../outputs/debate/MAIN_DEBATE_BRIEF_SURPASS_S0_R1.md) → `GPT-6.3-Astra` [DEBATE_SURPASS_S0_R1.md](../.aris/workbench/outputs/engineer/DEBATE_SURPASS_S0_R1.md) ‖ `writer` [DEBATE_SURPASS_S0_R1.md](../.aris/workbench/outputs/writer/DEBATE_SURPASS_S0_R1.md)
> - Round 2（交叉质询与融合拍板）：`GPT-6.3-Astra` [DEBATE_SURPASS_S0_R2.md](../.aris/workbench/outputs/engineer/DEBATE_SURPASS_S0_R2.md) ‖ `writer` [DEBATE_SURPASS_S0_R2.md](../.aris/workbench/outputs/writer/DEBATE_SURPASS_S0_R2.md)

---

## 一、核心裁决：为什么“旧循环路线（砍半 `8→16`）”无法实现 `≥ 5/7` 超越原版，但成果 100% 保留？

1. **旧路线（砍掉 8 层 `72M` 预训练权重 → 循环 3 圈凑回 16 层）的两道死锁**：
   - **实测证据 1（`CT-RATE` 三项锁死在原版之下）**：`GPT-6.3-Astra` 在 Round 2 对全部 `1,564` 例真实 `CT-RATE` `192³` 胸片特征做了逐卷复算——旧 `Stage-I v3 (L16)` 虽然在训练裁块上余弦达 `0.968`，但在真实 `192³` 胸片上与原版 `Official_CRM` 的平均余弦跌至 **`0.8798`（平均夹角高达 `27.49°`！）**，其中 `Lung nodule` 单项从 `67.81%` 暴跌至 **`60.40%`（`-7.41 pp`）**；CPU 切向扰动实验进一步证实，只要丢掉 8 层后靠纯模仿原版教师蒸馏，原版就是学生的理论上界，`CT-RATE` 三项（零样本分类、5 折 LP、双向报告检索 = 占总任务 `3/7`）永远不可能稳定反超原版。
   - **实测证据 2（多器官正交特征不可逆丢失）**：前期 `Stage-0` 已证实原版 16 层权重近正交。删去 8 层后循环虽能恢复空间感受野（在所有任务上大胜 8 层浅网 `S2a`），但无法凭空找回被删掉的细粒度解剖滤波器——导致 `KiTS23` `case_00417` 出现 `92%` 肿瘤→囊肿混淆（16 层原版仅 `12.9%`）、`Lung` `lung_051` 欠分割、`Hepatic` 丢失 `hepatic_154` 肿瘤。
2. **旧路线成果不作废**：已完成的 **`73.5M (-49.4%) Elastic-Loop-8`**（`KiTS23 150ep` `1.40×–1.78×` 提速追平/点估计微超原版，多器官显著击败浅网）作为论文中的 **轻量压缩工作点（`Lite` 档，明确独立汇报、绝不跨模型拼胜场）** 完整保留。

---

## 二、双方两轮博弈收敛的全新旗舰循环架构：`R18 / P3*`（`Token-Selective Midpoint-Loop`，零损继承二阶中点选择性循环）

`writer` 与 `GPT-6.3-Astra` 在第二轮互相击穿对方漏洞后，高度一致收敛到**完整保留 16 个预训练块、对连续中层算子 $F = \text{Block}_9 \circ \text{Block}_8$ 做有界二阶中点循环修正（固定主工作点 `L18`）**：

### 1. 统一前向方程（仅净增 `~1.7K–3.5K` 门控参数 = `+0.001%–0.002%`，零主路径外置 LN）
记 `Blocks[0..7]` 输出为 $x = h_8$，共享算子 $F = \text{Block}_9 \circ \text{Block}_8$（共用原权重、原 `LN`、原 `LayerScale`、同一网格 3D RoPE，训练期两次调用共享同一随机 DropPath 掩码）：
1. **原生第一圈（`L16` 精确原版路径）**：$p = F(x)$，$d = \text{fp32}(p) - \text{fp32}(x)$
2. **共享权重中点循环探针与二阶曲率差分（自动抵消常数背景漂移：$R(x)\equiv v_0 \implies q\equiv 0$）**：
   $$u = \text{cast}(x + 0.5\,d), \qquad q = \big(\text{fp32}(F(u)) - \text{fp32}(u)\big) - d \approx \frac{1}{2}J_R(x)\,d$$
3. **软匹配范数限幅 + Token 选择门 × 零初始化通道步长门**：
   - 采用 Tikhonov 软匹配限幅 $c_i = q_i \cdot \frac{\text{rms}(d_i)}{\sqrt{\text{rms}(q_i)^2 + \eta^2\,\text{rms}(d_i)^2 + 10^{-12}}}$（$\eta=0.25$，既保持 $q_i=0 \implies c_i=0$，又消除硬截断 `min(1, ...)` 对 `G16` 的 `5×` 首步梯度不对称；`G16` 对照同步匹配首步中位能量比例 $\gamma_0$）；
   - Token 选择器 $m_i = 2\sigma(w^\top \text{LN}(p_i) + w_\rho \rho_i + b)$（全零初值 $\implies m_i=1$）抑制无病灶背景 token 扰动；
   - 通道阻尼门 $g = 0.25\tanh(8a)$（$a = \mathbf{0} \in \mathbb{R}^{864}$）：
     $$h_i = \text{cast}\big(\text{fp32}(p_i) + g \odot m_i \odot c_i\big), \qquad z = \text{final\_norm}(\text{Blocks}[10..15](h))$$
   - **核心性质**：$a=0$ 时**逐位 100.000% 恒等于原版 `Official_CRM / S0`**（`max_abs_diff == 0`），首步 $\partial\mathcal{L}/\partial a \neq 0$ 无鞍点死锁，`Coda[10..15]` 与解码器全程只跑 1 次，仅增加 `2/16 = +12.5%` 编码块调用（滑窗部署时仅需 `Dynamic-Voronoi Skip@L6` 跳过 `≥ 16.67%` 空窗即可在 `KiTS23`［跳 `35.8%`］与 `Lung`［跳 `34.3%`］上实现**整卷既更快又更准**；单卷 `CT-RATE/Nodule` 与密集 `Hepatic` 诚实明报 `+12.5%` 算力换精度）。

### 2. 两大制度零混杂训练策略
- **有监督四项任务（`Task06_Lung`、`Task08_HepaticVessel`、`NoduleMNIST3D`、`KiTS23`）**：
  - **直接从同一原版权重 `Official_CRM (a=0)` 单出口 `L18` 起步**（100% 剥离 `Stage-I` 跨器官域偏移混杂，同数据流 SHA、同解码器初值 SHA、同 `organ-v4` / `B2` 更新步数与学习率，无 `1/3` 梯度 hook）。
- **无标签 VLM 三项任务（`CT-RATE` `ZS16/18`、`5×5` 患者互斥 `LP16/18`、双向 `Findings_EN R@10` 共用同一预先冻结检查点）**：
  - **原 16 块、投影层、pooler、文本塔全部 `eval` 冻结**，仅在现成零泄漏物理 HU 无标签集（`100×B4 = 400` 卷，`1 Lung : 3 Hepatic/KiTS` 患者不重复均衡抽样，`192³` 原生 `24³` RoPE）上训练门控参数；
  - **整卷切向局灶反稀释目标（解决 `writer` 局部损失绕过整卷输出漏洞，同时数学锁死检索不崩）**：对每卷抽取 $K=2$ 个 `96³`（`12³` RoPE）有效组织子卷，用同一冻结教师提取独立子卷向量 $t_k$ 与整卷对应子网格池化向量 $b_k$，将局灶反稀释残差投影到整卷教师向量 $t$ 的单位球切空间：
    $$v = (I - tt^\top)\,\text{mean}_k(t_k - b_k), \qquad y = \text{normalize}\!\left(t + 0.025\,\frac{v}{\max(1, \|v\|_2)}\right)$$
    最小化 $\mathcal{L} = (1 - s^\top y) + 0.02\,\text{mean}_k(1 - s_k^\top t_k)$。目标 $y$ 与原版教师 $t$ 余弦恒 $\ge 0.99969$（彻底杜绝检索雪崩），同时直接驱动整卷 `Q/K/V` 放大被 `13,824` token 均值池化稀释的局灶微小结节与纤维化特征！

### 3. 三道铁面反证对照（防止“伪循环涨点”）
1. **`G16`（同参数一阶残差重标定对照）**：去掉第二次调用 $F(u)$，用能量对齐的 $\gamma_0 d_i$ 替代 $c_i$，其余参数、数据流、损失 100% 相同——**`R18` 必须击败 `G16`，否则只是通道重标定而非循环收益**；
2. **`P18`（同 18 块算力非反馈并行探针对照）**：第二次调用输入改为不依赖首次输出 $p$ 的 $x + 0.5(x - h_6)$——**`R18` 必须击败 `P18`，证明闭环迭代反馈本身必要**；
3. **`Untied-18`（同初值克隆不共享 `[8',9']` 对照，晋级复验必跑）**：隔离参数共享正则收益。

---

## 三、`≤ 105 分钟` 空闲 `GPU 1` 一剑封喉先导验证契约（直接检验 6 项任务能否反超原版）

| 时间轴 | 模块 | 预计耗时 | 预注册超越原版（`Official_CRM / S0`）计票线 |
| :---: | :--- | :---: | :--- |
| `0–4 min` | 三尺寸 `a=0` 逐位恒等（`max_abs_diff == 0`）、共享随机掩码、首步门梯度与数据 SHA 门禁 | `4 min` | 恒等或梯度断言不过立即停机排障 |
| `4–10 min` | **`NoduleMNIST3D` B2（300 步 `mean_864` 单出口）**：同场跑 `Official`、`G16`、`P18`、`R18` | `6 min` | **票 1**：Test AUROC **`≥ +0.50 pp`（`≥ 91.82%`）** 且胜 `G16 / P18` |
| `10–22 min` | **`CT-RATE` 无标签局灶反稀释适配**（`100×B4` `192³` + `2×96³` 子卷，同流训 `G16 / P18 / R18`，读指标前锁死 SHA） | `12 min` | 记录门分布与局部/整卷特征改变量 |
| `22–42 min` | **`CT-RATE` `1,564` 卷全量单视图评测**（`ZS16/18`、`5×5` 嵌套 `LP16/18`、双向 `Findings_EN R@10`） | `20 min` | **票 2/3/4**：`ZS18 ≥ +0.30 pp`、`LP18 ≥ +0.30 pp`、双向 `R@10` 各 `≥ +0.50 pp`（且均胜 `G16`，保底各 `≥ -0.30 pp`） |
| `42–63 min` | **`Task06_Lung` `organ-v4` 1,000 步**：`R18` 从 `Official (a=0)` 起步，13 例整卷测开/关门 vs `Lung_S0 (68.65%)` | `21 min` | **票 5**：Dice **`≥ +1.00 pp`（`≥ 69.65%`）**、`≥ 7/13` 胜、零新增漏例、NSD 不降 `> 0.5 pp` |
| `63–97 min` | **`Task08_HepaticVessel` `organ-v4` 1,000 步**：`R18` 从 `Official (a=0)` 起步，61 例双区测开/关门 vs `Hepatic_S0 (63.24%)` | `34 min` | **票 6**：双区均不降、Mean Dice **`≥ +0.70 pp`（`≥ 63.94%`）**、`TP=0 ≤ 7/61` |
| `97–105 min` | 汇总六任务主表与晋级判定（`≥ 4/6` 过线即推进 `KiTS23 150ep` `S0-match vs R18` + `2×2 Voronoi` 测速 + 3 种子复验，达成 `≥ 5/7` 超原版闭环） | `8 min` | `≤ 3/6` 过线则严格止损，绝不盲目长训 |
