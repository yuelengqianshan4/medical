# 多智能体联合设计任务：无标签蒸馏 Scaling Analysis（参考 Dooop 思路）

## 1. 用户核心假设与目标（2026-12-14 07:58 PST）
> “参考 Dooop 的蒸馏思路，我怀疑目前 CoM-Fold 未能全面超过原始教师模型，可能是因为蒸馏数据量不足，以及蒸馏数据与下游任务的数据分布不够匹配，而不一定是循环架构本身的能力瓶颈。
> 我想在保持现有模型结构和蒸馏方法不变的情况下，扩大无标签蒸馏数据规模，并让数据的解剖区域和视觉分布更加贴近各个下游任务。
> 请检索合适的公开 CT 数据集，围绕数据规模、数据分布和蒸馏步数设计控制变量实验。全程只使用纯图像，不使用文本报告和人工标签，严格避免测试集泄漏。
> 最终形成一张 Distillation Scaling Analysis 图，分别展示数据规模、数据分布、蒸馏步数与各项下游性能之间的关系，以原始教师模型为基准线，同时汇总所有下游任务的性能对比表。
> 核心目标是探索 CoM-Fold 的性能上限，验证其能否通过更充分、分布更合理的无标签蒸馏，以更少的参数全面赶超原始模型。让 writer 和 engineer 讨论设计方案，进行实验，尽量在下游所有任务上 SOTA。”

---

## 2. 铁律与严格控制变量边界
1. **保持不变**：`CoM-Fold`（`H_6x2`）模型结构与现有无报告 Stage-B 特征蒸馏方法保持不变（不引入文本报告、不引入人工标签）。
2. **零泄漏铁律**：
   * 严禁任何测试/验证集进入校准或蒸馏池——包括 `CT-RATE valid_fixed`、`NoduleMNIST3D` val/test、`MSD Lung` Fold-0 val (13 例)、`MSD HepaticVessel` Fold-0 val (61 例)、`KiTS23` Fold-0/1 val (各 98 例)；
   * 跨公开数据集去重审计（如 `LUNA16` 是 `LIDC-IDRI` 子集，`NoduleMNIST3D` 来自 `LIDC-IDRI` 切块——**必须核查 `LIDC-IDRI` 与 `NoduleMNIST3D` 测试集是否存在患者重叠！绝不能暗中泄漏 `NoduleMNIST3D`！**）。
3. **三机硬件与磁盘红线**：
   * **`A6000s`**：正在跑 48h 长跑与 `3,039` 卷 `CT-RATE valid_fixed` 下载，下完后 `/data2` 仅剩约 ~90 GiB（`/` 仅 45 GiB）——**严禁往 `A6000s /data2` 下载大规模新数据集！**
   * **`4090s`**：**`/data/ddw` 有海量空间（~6.4 TB）**，最适合作为大规模公开 CT 训练集下载、预处理与蒸馏主仓；**【铁律】计算严格只用 `GPU 3`，绝对禁止碰 `GPU 0, 1, 2`！**
   * **`3090`**：`2 × RTX 3090 24 GB`，`/mnt/data4T-2` 空闲约 397 GB，适合并发跑下游 3D 分割/评测与蒸馏分流。
4. **科学诚实与 `HERO-Anti-OverDefense`**：全力探索性能上限、力争下游全任务赶超教师/SOTA，但最终图表与汇总表必须 100% 如实记录每项真实结果与统计区间，不篡改、不做无意义工程脚手架。

---

## 3. Round 1 分工（并行启动）

### A. `writer`（`w1:p3`）→ 写入 `.aris/workbench/outputs/writer/DISTILL_SCALING_DESIGN_R1.md`
1. **文献核查（联网检索）**：
   * 检索并精准总结 **Dooop**（含全称、作者/年份、核心无标签/数据扩展/分布匹配蒸馏思路及其对本任务的直接启示）；
   * 检索最适合的**公开、可稳定镜像/直连下载（HF Mirror / ModelScope / Zenodo / Kaggle / 官方直链）、免繁琐审批**的 3D CT 公开数据集（分别覆盖 **胸部 CT** [如 `CT-RATE train` 纯影像子集、`MosMedData`、`COVID-19-CT`、`STOIC`、`BIMCV`、`NLST` 等]、**腹部/多器官 CT** [如 `AbdomenCT-1K`、`AMOS22`、`FLARE22`、`WORD`、`BTCV`、`Pancreas-CT` 等]、**全身 CT** [如 `TotalSegmentator v2`、`AutoPET` CT 等]），并**逐一做严格的测试集泄漏风险审查**（尤其标出 `LIDC-IDRI / LUNA16` 与 `NoduleMNIST3D` 的重叠红线、`CT-RATE train` 与 `valid_fixed` 的患者级零重叠核验！）。
2. **三轴控制变量实验矩阵设计**：
   * **轴 1（数据规模 Data Scale）**：固定分布 & 固定步数，设计 4~5 个清晰刻度（如 `658 → 1.5k → 3k → 6k+` 例或等效视图数）；
   * **轴 2（解剖分布 Distribution Match）**：固定总数据量 & 固定步数，对比 `腹部主导 (当前 94/6)` vs `胸部主导` vs `胸腹/全身均衡匹配 (Matched)`，看对胸部（`CT-RATE` / `Nodule` / `Lung` / `RRG`）和腹部（`KiTS23` / `Hepatic`）的定向影响；
   * **轴 3（蒸馏步数 Steps）**：固定高规模匹配池，测 `500 → 1k → 2k → 4k → 8k+`（并与现有 `658` 例缩放曲线并排对比，直接揭示“小数据饱和 vs 大数据持续涨点”的 Scaling Law！）。
3. **最终交付图与总表设计**：
   * 精确定义 **`Distillation Scaling Analysis` 三联主图**（3 个子图：Scale / Distribution / Steps，含 `Official Teacher` 水平虚线基准、`RRT-SVD` 对照点、多下游指标折线/柱状）；
   * 定义**全下游任务 SOTA 对比总表**（`CT-RATE` 6 项 + `NoduleMNIST3D` + `Lung` + `Hepatic` + `KiTS23` + `ReportGen` + 效率）。

### B. `engineer`（`w1:p2`）→ 写入 `.aris/workbench/outputs/engineer/DISTILL_SCALING_RESOURCES_R1.md`
1. **三机存量数据与存储/带宽实测盘点**（零干扰正在跑的 GPU 任务）：
   * 实查 `A6000s`、`3090`、`4090s` 各磁盘剩余空间、已有的全部本地 CT 数据集清单（看有哪些现成未进蒸馏池的公开 CT 训练集，以及 `A6000s` / `4090s` 的 HF Mirror / ModelScope / Zenodo 连通性与实测下载带宽）；
   * 评估最优算力/数据分工方案（例如：在 `4090s /data/ddw` 落盘新公开 CT 训练集 + 离线缓存无标签教师特征/视图，算清每增加 1,000 例 CT 所需磁盘、预处理时间、Stage-B 吞吐与全下游复训时间预算）。
2. **第一轮工程可行性边界与防泄漏技术核查**：
   * 指出哪些数据集最容易 2~6 小时内批量到位（例如 `CT-RATE train` 纯影像子集 via `hf-mirror.com`、`TotalSegmentator` via Zenodo、`AbdomenCT-1K` / `AMOS22` 等，按实测可达性排序），以及如何在不挤爆 `A6000s /data2` 的情况下打通蒸馏与 `CT-RATE` 评测闭环。

---

## 4. Round 2 联合对抗挑刺与定稿（由 `main` 串联）
* 双方交出 R1 文档后，互审挑刺 1 轮（`engineer` 挑 `writer` 方案的算力/下载/时间/泄漏漏洞，`writer` 挑 `engineer` 方案的控制变量严格性与顶会叙事漏洞），收敛为最终可执行规范 `notes/DISTILL_SCALING_FINAL_SPEC.md`，立刻启动下载与实验！
