# HANDOFF — CoM-Loop / CoM-Fold 项目当前交接快照（2026-12-14 04:50 PST）

> **给接手模型 / 会话**：先读 `.aris/workbench/RECOVERY.md` → **本文件** → `notes/WORK.md` → 下列核心规范与原始 JSON。本文件是**最新单一权威状态快照**。

---

## 0. 角色、环境与铁律（严格遵守）

* **ARIS 三窗格（`herdr --session aris`）**：
  * `main`（`w1:p1`，AGY）：统筹、验收、核查、`notes/` & `refine-logs/` & `NARRATIVE_REPORT.md` & Git 提交/推送。
  * `engineer`（`w1:p2`，Codex `GPT-6.3-Astra max`）：独占 `.aris/workbench/outputs/engineer`、代码实现、三机 SSH 实验与轻量化 JSON 同步（本地 `outputs/engineer/`）；严格遵守 `AGENTS.md` 中 `HERO-Anti-OverDefense`（`=== SCOPE LIMITS ===`）。
  * `writer`（`w1:p3`，AGY `Gemini 4 Carbon · high`）：独占 `.aris/workbench/outputs/writer`、文献与论文写作（当前 IDLE，待 `A6000s` 已批准长跑与全量评测落盘后一次性清洗重排 `P0-3` 并开启第二轮独立对抗审稿）。
* **用户明确授权边界**：**绝不擅自新增未经讨论的新实验**；`3090` 与 `4090s` 均已完成各自任务并释放待命，仅继续完成 `A6000s` 已批准的 48h 长跑与 `3,039` 卷 `CT-RATE` 评测，随后直接进入文稿清洗与对抗审稿。
* **三台远程 GPU 服务器（详见 `notes/SERVER.md`）**：
  1. **`A6000s`（`2 × RTX PRO 6000 96 GB`）**：代码 `/home/root123/ddw/primus-baseline`，数据 `/data2/primus-baseline`，Python `/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python`。**HF 已登录**：`user: Carpenter-ws`，`HF_ENDPOINT=https://hf-mirror.com`（直连镜像，无代理）。严禁往 `/` 写大文件（守卫 `/data2 < 80 GiB` 或 `/ < 20 GiB` 自动停机）；绝不打扰他人进程。
  2. **`3090`（`2 × RTX 3090 24 GB`）**：**已完结并释放待命**。
  3. **`4090s`（`4 × RTX 4090 48 GB`）**：**GPU 3 已完结并释放待命**（严禁触碰 `GPU 0, 1, 2`）。
* **Git 与证据铁律**：严禁提交权重、checkpoint、token 或多 MB 原始大日志；严禁把 `CT-RATE valid_fixed` 用于校准或蒸馏；严禁混用 RadGenome `1,564` / 官方 `3,039` / COLIPRI `1,551` 口径；严禁宣称 `H_6x2` 全面超越 145M `Official_CRM`。

---

## 1. 已封盘核心战绩（全部零泄漏、配对 bootstrap 核验）

* **方法定位**：**`CoM-Fold` / `CoM-Loop`** — 面向非循环预训练大视觉/多模态基础模型（`COLIPRI 144M`、`CLIP ViT-B/16 86M`、`nnFoundationViT 551M 40L`）的**无文本报告、闭式双层异协方差 Anderson–Duffin 谱折叠**（`-32.9% ~ -35.4%` 物理减参）。
* **护城河 #1 — `P0-1` 3D `COLIPRI` 等预算顶会与强基线单挑（100% 完结大胜）**：
  * **Phase A**（[P0_1_EQUAL_BUDGET_BENCHMARK.json](../outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json)，96 例校准 + 2,000 视图 + 500 步 + `LP18` 105/105 全收敛）：
    * `H_6x2_clean` (`96.67M`)：`ZS18 80.209%` / `LP18 84.103%` / `CT→R 49.744%` / `R→CT 52.292%` / `Nodule AUROC 91.28% / AUPRC 77.48% / Sens@85Spec 85.42%`（9 模型第 1）。
    * vs **ICLR 2025 `RRT_SVD` (`96.67M`)**：**6/6 显著全胜**（`CT→R +14.45`、`R→CT +11.43`、`Nodule ZS +5.05`）。
    * vs **无协方差 `Iso_CoM` (`H1=H2=I`)**：**6/6 全胜 + Nodule AUPRC `+3.72`**（`CT→R +4.67`、`R→CT +3.79`）。
    * vs **非循环剪枝 `NonLoop_Pruned11` (`99.20M`, +2.53M 更多参数)**：**6/6 显著全胜**（`CT→R +5.37`、`R→CT +5.38`）。
    * vs **最强对照 `SharedLarge` (`96.66M`)**：6/6 点估计全胜，检索显著领先（`CT→R +1.02`、`R→CT +0.86`）。
  * **Phase B**（[KITS23_P01_PHASEB_BENCHMARK.json](../outputs/engineer/com-loop-p01/KITS23_P01_PHASEB_BENCHMARK.json)，`A6000s` 同机 150ep `N=98`）：`Official S0 87.414%`（1/98 漏瘤）vs **`H_6x2 86.924% / 80.096%`（0/98 漏瘤，压缩臂第 1）** vs `SharedLarge 86.814%`（1/98）vs `RRT_SVD 86.582%`（1/98，Tumor `−0.581 pp`）。
* **护城河 #2 — `P1-5` / `P1-5b` 第二底座 2D `CLIP ViT-B/16`（100% 翻盘大胜）**：
  * 精确 `-35.07%` 视觉参数（`55.97M` vs `86.19M`）：单域 500 步 CIFAR-100 **`61.09%`**（vs `SharedFactor 58.04%`、`RRT_SVD 7.06%`）；双域无字幕 500 步（[P1_5B_MULTIDOMAIN_CLIP_BENCHMARK.json](../outputs/engineer/com-loop-p15/P1_5B_MULTIDOMAIN_CLIP_BENCHMARK.json)）**8/8 全胜且 CI 严格 >0**（CIFAR `48.89%`、Flickr `I2T 48.80/81.40%`、`T2I 32.74/72.38%`）。
* **护城河 #3（新突破！）— 第三底座 40 层 `551M→356M (-35.38%) nnFoundationViT` 零重训 Step-0 报告生成（RRG）**：
  * [nnf_rrg_pilot.json](../outputs/engineer/com-loop-scale/nnf_rrg_pilot.json)（`N=32` 真实 CT-RATE 患者，完全冻结 `ReportGen-CT-RATE` 适配器与 `Qwen3-VL-2B` LoRA，**0 步训练**）：
    * Step-0 特征对齐：`CoM-Fold` `token_cos = 0.98772 / pooled_cos = 0.99975` vs `RRT_SVD` `0.79762 / 0.98207`；
    * **零重训 RRG**：`Official 551M` `ROUGE-L 0.3897 / BLEU-4 0.2737 / Clinical F1 0.5051`；**`CoM-Fold 356M (Step-0)` `0.4104 / 0.2882 / 0.5436`** — 零训练即全面保真并碾压同参 `RRT_SVD`（`0.3124 / 0.2361 / 0.3923`，Clinical F1 **`+15.13 pp`**，ROUGE-L **`+9.80 pp`**）！
* **护城河 #4 — `P1-4 D0` 独占四臂端到端效率（100% 完结）**：
  * [P1_4_D0_E2E_BENCHMARK.json](../outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json)（`A6000s GPU 1` 100% 独占零中断 `24/24`）：
    * Eager：`H6_D0` `B1/B4 79.50 / 378.89 ms`（打平 `S0 78.72 / 378.70 ms`）；完整 `AdamW` **`271.01 ms / 16,539.5 MiB`**（快于 `S0 272.35 ms`，显存低 `-5.3%` vs `S0`、`-18.2%` vs 原生 `H6`）；13 例整卷 8-view 显存 `-19.9%`、Dice `74.595%` 零差；
    * `torch.compile`：`H6_D0` 13 例整卷 8-view **`436.14 s`（比 `S0 445.65 s` 快 `2.1%`）**，`1,803.3 MiB`，Dice `74.594%`。
* **诚实医学稳健性账本（`P0-2` 全部完结，如实披露相对 `145M S0` 代价）**：
  * `KiTS23` 双折（`N=196`）：Fold-0 `−0.490 pp` Dice / `−0.495 pp` NSD；Fold-1（[KITS23_FOLD1_150EP_CLEAN_BENCHMARK.json](../outputs/engineer/com-loop-p02/KITS23_FOLD1_150EP_CLEAN_BENCHMARK.json)）`−1.175 pp [−2.876,+0.021]` Dice / `−1.481 pp [−2.826,−0.328]` NSD（2 例离群拖累），双折平均 `−0.83 pp` Dice / `−0.99 pp` NSD。
  * `Lung` 三种子（`{17,29,43}`, `N=13`，[LUNG_MULTISEED_S29_S43_CLEAN_BENCHMARK.json](../outputs/engineer/com-loop-clean/4090s-ext/LUNG_MULTISEED_S29_S43_CLEAN_BENCHMARK.json)）：`+0.705 / −5.661 / −0.890 pp`，三随机种子均值 `74.175% vs 72.226%`（**`−1.949 pp [−5.455,+0.794]`** Dice / **`−2.060 pp [−5.846,+1.084]`** NSD）。
  * 3D 消融全闭环：`NoMem` 三器官一致掉点（Lung `−1.44`、Hepatic `−0.64`、KiTS23 `−0.29 pp`）；`F_6x2` Lung `−2.06 pp`；`H_4x3` Hepatic `67.882%` 打平 `S0 67.871%`。

---

## 2. 此刻活跃任务与三机实时总表（2026-12-14 04:50 PST）

| 管道 / 服务器 | 当前正在执行 | 下一棒自动衔接 | 本地同步路径 |
| :--- | :--- | :--- | :--- |
| **`A6000s` GPU 1（100% 独占）** | **`48h` 长跑 Stage 1 推进至 `nn_CoM_500`**（`step 325/500`, `token_cos 0.9912`, `pooled_cos 0.99975`, peak `12.2 GiB`）；此前 `col_H6_500` / `col_RRT_500` 与 `nnf_rrg_pilot (N=32)` 均已落盘 | 自动推进 `nn_RRT_500`、多步缩放（`1k/2k/4k/8k`）与更大规模 `nnFoundationViT` RRG 评测（截止 `12-16 01:50 PST`） | `outputs/engineer/com-loop-scale/queue.json`, `colipri_scaling.json`, `nnf_rrg_pilot.json` |
| **`A6000s` 后台下载**（0 GPU，只写 `/data2`） | **Batch 2 全量 `3,039` 卷 `CT-RATE valid_fixed` 正式过半！** **`1,576 / 3,039`（51.9%，`260.2 GB`）**，`3.62 MiB/s`，`/data2 335.9 GiB` 空闲、`/` `45.40 GiB` 安全 | 下完即在检查点间隙跑 `CTRATE_FULL3039_BENCHMARK.json`（与 1,564 / 1,551 严格分表） | `outputs/engineer/com-loop-clean/ctrate_full3039_download_status.json` |
| **`3090` GPUs 0 & 1** | **已完结并释放待命** | 遵用户指示不擅自加未讨论实验 | — |
| **`4090s` GPU 3** | **已完结并释放待命** | 遵用户指示不擅自加未讨论实验 | — |
| **每小时巡检 Cron** | `54a4b979-bf9a-4fc8-abe1-bfe737976d10/task-6357`（每小时整点自动巡检验收） | 关键里程碑落盘即核验汇报；全部收官后取消 | — |

---

## 3. 收官路线（仅推进已批准实验 → 文稿清洗 → 对抗审稿）

1. **已完成（即将批量推送 GitHub）**：`P0-1 Phase A & B`、`P1-5 / P1-5b`、`P1-4 D0`、`P0-2 KiTS23 Fold-1`、`P0-2 Lung` 三种子、`prep_smoke`、`nnf_rrg_pilot` Step-0。
2. **进行中（仅 `A6000s`）**：48h 步数缩放曲线、`nnFoundationViT (551M→356M)` 缩放 + 更大样本零重训 RRG、以及下载完结后的 `3,039` 卷 `CT-RATE` 全量评测。
3. **全部封盘后**：由 `writer`（`w1:p3`）执行 `P0-3` 纯 JSON 重建全表与文稿清洗，随即开启**第二轮全新零历史 `gpt-6.3-astra (max)` 独立对抗审稿**。
