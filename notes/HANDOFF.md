# HANDOFF — CoM-Loop / CoM-Fold 项目当前交接快照（2026-12-13 09:06 PST）

> **给接手模型 / 会话**：先读 `.aris/workbench/RECOVERY.md` → **本文件** → `notes/WORK.md` → 下列核心规范与原始 JSON。本文件是**最新单一权威状态快照**，任何历史早期版本（2026-12-08～12-11 PhaseODE/AMR/Wave1-3）均已归档至 `notes/WORK.md`，不得混淆。

---

## 0. 角色、环境与铁律（严格遵守）

* **ARIS 三窗格（`herdr --session aris`）**：
  * `main`（`w1:p1`，AGY）：统筹、验收、核查、`notes/` & `refine-logs/` & `NARRATIVE_REPORT.md` & Git 提交/推送。
  * `engineer`（`w1:p2`，Codex `GPT-6.3-Astra max`）：独占 `.aris/workbench/outputs/engineer`、代码实现、三机 SSH 实验与轻量化 JSON 同步（本地 `outputs/engineer/`）；**必须严格遵守 `AGENTS.md` 中新增的 `HERO-Anti-OverDefense`（`=== SCOPE LIMITS ===`）反过度防御约束**，杜绝无意义哈希/冗余脚手架/重复审计拖慢推进。
  * `writer`（`w1:p3`，AGY `Gemini 4 Carbon · high`）：独占 `.aris/workbench/outputs/writer`、文献与论文写作（当前 IDLE，待 `P0-1` 落盘后统一修订）。
* **三台远程 GPU 服务器（详见 `notes/SERVER.md`）**：
  1. **`A6000s`（`2 × RTX PRO 6000 96 GB`）**：代码 `/home/root123/ddw/primus-baseline`，数据 `/data2/primus-baseline`（`~764 GiB` 空闲），Python `/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python`。**HF 已登录**：`user: Carpenter-ws`，`HF_ENDPOINT=https://hf-mirror.com`。**严禁往 `/` 系统盘（仅 `45.1 GiB`）写任何大文件或缓存**，全部写 `/data2`（守卫 `/data2 < 80 GiB` 或 `/ < 20 GiB` 自动停机）。
  2. **`3090`（`2 × RTX 3090 24 GB`，独占 `other_compute_pids == []`）**：数据与大容量盘 `/mnt/data4T-2`（`~397 GB` 空闲，严禁挤爆 `/mnt/data4T`）。
  3. **`4090s`（`4 × RTX 4090 48 GB`）**：**【铁律】严格只能使用 `GPU 3`，绝对禁止触碰 `GPU 0, 1, 2`！**
* **Git 与证据铁律**：
  * 仓库：`https://github.com/yuelengqianshan4/medical.git`（`main` 当前基线 commit `263bf2d`）。
  * **严禁提交模型权重、checkpoint 或超大原始日志**（如 `19 MB` 的 `outputs/engineer/com-loop-kv/kv_diagnostics_r1.json`）。
  * **严禁夸大结论**：不得将 `H_6x2` 包装成“全面稳定超越 145M 原版 `S0`”，不得将 `1,564` 卷 RadGenome `_1` 子集冒充 `3,039` 卷官方全量 `CT-RATE valid_fixed`，不得在 `D0` 上宣称“严格零掉点加速”。

---

## 1. 当前核心方法与真实基线战绩（已封盘实测）

* **方法名**：**`CoM-Fold` / `CoM-Loop`** — 面向非循环预训练 3D 医学 VLM（`COLIPRI-CRM / PrimusV1-M`，16 层 `EvaBlock`，`144.09M` 编码器 / `145.29M` 分割）的**无文本报告、闭式双层异协方差 Anderson–Duffin 并行和谱折叠**（`2 + 6×2 + 2`，编码器物理减参至 `96.67M` [`-32.91%`]，另有 `H_4x3` `85.00M` [`-41.00%`]）+ 96 例无标签 `REPAIR` 校准 + 2,000 无标签视图 500 步 Stage-B2 特征蒸馏（全程 **23.98 分钟**、**0 报告**、**25/25 零重叠**）。
* **已封盘主线 7 项任务真实账本（均已由独立 `gpt-6.3-astra max` 逐病例像素与 logits 复算核实）**：
  * **`CT-RATE`（RadGenome 单重建 `1,564` 卷 / `1,304` 患者 / `1,505` 唯一报告，占官方 `3,039` 重建卷 `51.46%`）**：`Official_CRM` vs `H_6x2_clean` → `ZS18 80.273 vs 80.209%` (`−0.064 pp`)、`LP18 84.444 vs 84.103%` (`−0.341 pp`，仅 `70/105` 收敛待修复)、`CT→R R@10 51.598 vs 49.744%` (`−1.854 pp`)、`R→CT R@10 53.688 vs 52.292%` (`−1.395 pp`)、`Lung Nodule ZS −1.492 pp`。
  * **`NoduleMNIST3D`（310 例，64 阳 / 246 阴，3 种子）**：`AUROC 91.108 vs 91.285%`（`+0.177 pp` 打平）；`logit>=0` 下 `ACC` 看似涨（`78.82 → 81.18%`，`NoMem 83.98%`），但实为阈值偏移伴随**阳性灵敏度下降**（`91.15% → 88.02% / NoMem 84.38%`），且 `H6` 3 种子 ACC 为 `+11.61 / −0.32 / −4.19 pp`。
  * **`MSD Task06_Lung`（13 例，150ep 8-view 原生网格）**：`A6000s` 同机 `H_6x2` `74.595% vs 73.890%`（`+0.705 pp`，CI 跨 0，高度依赖 `lung_042 +8.67 pp`）；`4090s GPU 3` 同机 `S0 73.983%` vs `H_4x3 70.713%`（`−3.271 pp`）vs 最新落盘 `F_6x2 71.927%`（`−2.056 pp`，`LUNG_4090_SAMEHOST_F6X2_BENCHMARK.json`）。
  * **`MSD Task08_HepaticVessel`（61 例，150ep 8-view，`3090` 同机）**：`H_6x2` `68.264% vs 67.871%`（`+0.393 pp`，`32W/29L`，CI 跨 0，漏瘤病例 `3/61 → 4/61`）。
  * **`KiTS23`（98 例，150ep 8-view，`A6000s` 同机）**：`S0 87.414%` vs `H_6x2 86.924%`（`−0.490 pp`，`35W/63L`，异常值 `case_00417` 肿瘤 `3.59%`）vs `H_4x3 87.243%`（`−0.171 pp`，但 NSD `−0.798 pp` 显著退化）。
* **4 轮 KV 探索已闭环（严守用户“不能掉点”底线）**：
  * **全部有损近似方案已证伪并弃用**：`KV1 / Y1 / P3 / P1a-b / HiLo-Octree D6_r20-D12 / WF-6x2 / Focal-KV-Rel`（挖掘出 3 条负结果机理规律）。
  * **保留的工程修复 `D0`（`Shared Input Cast + Ephemeral W_eff = C + BA`）**：消除原生低秩分支额外延迟（`192³ B1 89.32 → 79.85 ms` vs `CRM 78.89 ms`；`B4 364.62 vs 364.47 ms`）与训练峰值显存惩罚（`18,729 → 15,057 MiB`，低于 `CRM 15,655 MiB`）；注意其推理增量显存更高（`1,035 vs 557 MiB`）且在 `CT-RATE` 上并非绝对零差（`H6 CT→R` 少命中 1 次 `−0.064 pp`），需做正式四臂端到端效率实验（`P1-4`）。

---

## 2. 独立顶会审计结论与通关补齐路线（2026-12-13 08:25 PST）

全新独立零历史 **`gpt-6.3-astra (max)`** 审计（会话 `01a2702b-4b23-77f3-b8c0-bc3fa6da5cdd`，完整原稿见 [INDEPENDENT_GPT63_MAX_PUBLISHABILITY_AUDIT.md](../refine-logs/INDEPENDENT_GPT63_MAX_PUBLISHABILITY_AUDIT.md)）：
* **现状冷评**：总评 **`Borderline Reject (5.0 / 10)`** — **MICCAI `5.6`（边缘偏拒） / CVPR `4.8`（Reject） / ICLR `4.5`（Reject）**。
* **Top-3 致命硬伤**：
  1. **缺少等预算强竞争基线（头号拒稿杀手）**：未在同一 96 例校准 + 500 步 Stage-B2 下正面对比 `RRT-style（均值核+截断SVD）`、`无协方差 CoM（H1=H2=I）`、`等参非循环剪枝学生`；
  2. **第二底座功能崩塌（CVPR/ICLR 杀手）**：`CLIP ViT-B/16` 零训练 `CIFAR-100` Top-1 从 `68.33%` 掉到 `5.33%`（输给 `Shared Factor` `6.00%`），未做完整 Stage-B 下游恢复；
  3. **医学稳健性 & 效率 & 口径反例**：分割单折单种子 + 个案失败、`Nodule` 灵敏度下降、`LP18` 仅 `70/105` 收敛、`D0` 仅 24 例微基准、文稿数处手写笔误。
* **用户已批准立即按优先级全面推进补齐清单**：
  * **`P0-1`（最高优先级，进行中）**：4 条等预算竞争基线正面单挑（规范见 [P0_1_EQUAL_BUDGET_BASELINES_SPEC.md](P0_1_EQUAL_BUDGET_BASELINES_SPEC.md)）；
  * **`P0-2`（进行中）**：`Lung` 多种子 `{17, 29, 43}` + `KiTS23` 新折（须无重叠重转换）+ `Nodule` 验证集阈值临床指标；
  * **`P0-3`（待 `P0-1` 落盘后一并清洗）**：`LP18 max_iter=2000` 全收敛（已在 `P0-1` 内置）、修正所有文稿笔误与口径、`Memory` 降级为消融项、3,039 卷 `CT-RATE` 重建敏感性；
  * **`P1-4`**：`D0` 正式四臂端到端效率实验（含完整 AdamW + 8-view 整卷实测，需独占 GPU）；
  * **`P1-5`（已排入 `3090` 与 `A6000s` 下载队列）**：① `3090` 双卡跑 `CLIP ViT-B/16` 完整 Stage-B + 10k `CIFAR-100` + `Flickr30k`；② `A6000s` 下载 `MIC-DKFZ/nnFoundationViT (674M, 40层)` + 现成 `nnFoundationViT-ReportGen-CT-RATE` + `Qwen3-VL-2B`，后续开展第二大 3D 底座 + 零重训报告生成（RRG）评测。

---

## 3. 此刻活跃任务与三机排队总表（2026-12-13 09:06 PST）

详细执行规范见 [MASTER_DOWNLOAD_AND_3SERVER_SCHEDULE.md](MASTER_DOWNLOAD_AND_3SERVER_SCHEDULE.md)。

| 管道 / 服务器 | 当前正在执行 | 下一棒自动队列 | 本地同步路径 |
| :--- | :--- | :--- | :--- |
| **`A6000s` CPU/网络下载**（0 GPU，只写 `/data2`） | `engineer` 刚接指令核验 `Carpenter-ws` HF token 并启动 **Batch 1**（`~13 GB`：`nnFoundationViT` + `ReportGen` + `Qwen3-VL-2B` + `CIFAR-100/Flickr30k`） | **Batch 2**：全量 `3,039` 卷 `CT-RATE valid_fixed`（`504.5 GB`）断点续传至 `/data2/primus-baseline/datasets/ctrate_valid_fixed_3039` | `outputs/engineer/com-loop-clean/ctrate_full3039_download_status.json` |
| **`A6000s` GPU 1** | `KiTS23_H_6x2_clean_NoMem_150ep`（**Ep 125/150 = 83%**，预计 ~40 min 收官） | **`P0-1 Phase A`**（已通过 `unit_tests.json`，已放宽纯精度准入至 `free_mib >= 48000`，~2–3h 出 `CT-RATE + 收敛 LP18 + 3 种子 Nodule` → **Stop Gate 汇报后再跑 Phase B**） | `outputs/engineer/com-loop-clean/A6000s-ext/` & `outputs/engineer/com-loop-p01/` |
| **`3090` GPUs 0 & 1**（独占） | `Hepatic_H_4x3_clean` ‖ `Hepatic_H_6x2_clean_NoMem`（均在 **Ep 150 8-view 评测尾声**，~15–30 min 收官） | **`P1-5`（`CLIP ViT-B/16` 完整 Stage-B 4 臂 + 10k CIFAR-100 + Flickr30k）**双卡并行 → 跑完接 `P0-2` `KiTS23` 新折 | `outputs/engineer/com-loop-clean/3090-ext/` & `outputs/engineer/com-loop-p15/` |
| **`4090s` GPU 3 ONLY**（独占，严禁碰 0/1/2） | `Queue 3`：`P0-2` `MSD Task06_Lung` 多种子 **`seed 29 S0`**（已过 Ep 15 屏障，**Ep 20/150**，`val_dice 76.57%`） | 自动续跑 `29_H_6x2` → `43_S0` → `43_H_6x2`（补齐完整 `{17, 29, 43}` 同机三种子） | `outputs/engineer/com-loop-clean/4090s-ext/` |
| **本地巡检 Cron** | `54a4b979-bf9a-4fc8-abe1-bfe737976d10/task-6122`（每小时整点巡检三机、下载、`P0-1`、`P1-5`） | 每落盘一份关键基准即核验汇报并同步交接文档；全部收官后取消 | — |

---

## 4. 下一步明确动作（供恢复后立即承接）
1. **核验即将落盘的 3 份收尾基准**：`3090` `HEPATIC_H4X3` & `HEPATIC_NOMEM`、`A6000s` `KITS23_NOMEM`。
2. **确认 `A6000s` Batch 1 下载完成 & Batch 2 (`3,039` 卷) 稳速续传 + `/data2` & `/` 磁盘健康**。
3. **审计 `P0-1 Phase A` 决胜表（`outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json`）**：第一时间汇报给用户，决定 `Phase B`（最强竞品跑 `KiTS23 150ep`）及后续 `writer` 统一清洗 `P0-3`（修正全部文稿笔误、合入 `D0`、`P0-1`、`P1-5` 与 `.aris/claims.json` 并推送 GitHub）。
