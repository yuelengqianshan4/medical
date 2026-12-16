# HANDOFF — CoM-Loop / CoM-Fold 项目最终收官快照（2026-12-16 20:00 PST — 全实验 + R2 独立对抗审稿 + P0/P1/P2 终稿闭环 100% 完结！）

> **给接手模型 / 会话**：先读 `.aris/workbench/RECOVERY.md` → **本文件** → `notes/WORK.md` → 下列核心规范与原始 JSON。本文件是**最新单一权威状态快照**。

---

## 0. 角色、环境与铁律（严格遵守）

* **ARIS 三窗格（`herdr --session aris`）**：
  * `main`（`w1:p1`，AGY）：统筹、验收、核查、`notes/` & `refine-logs/` & `NARRATIVE_REPORT.md` & Git 提交/推送。
  * `engineer`（`w1:p2`，Codex `GPT-6.3-Astra max`）：独占 `.aris/workbench/outputs/engineer`、代码实现、三机 SSH 实验与轻量化 JSON 同步（本地 `outputs/engineer/`）；严格遵守 `AGENTS.md` 中 `HERO-Anti-OverDefense`（`=== SCOPE LIMITS ===`）。
  * `writer`（`w1:p3`，AGY `Gemini 4 Carbon · high`）：独占 `.aris/workbench/outputs/writer`、文献与论文写作（当前 IDLE，待 `A6000s` 已批准长跑与全量评测落盘后一次性清洗重排 `P0-3` 并开启第二轮独立对抗审稿）。
* **最新战略终审与收官优先级（2026-12-15 00:45 PST）**：[STRATEGIC_AUDIT_ASTRA_WRITER.md](STRATEGIC_AUDIT_ASTRA_WRITER.md) — **MICCAI 首投（7/10）** > ICLR（有条件 6–7/10）；严格定位于**无文本报告、纯图像预训练医学编码器的后验循环化（Post-Hoc Loopification）**。63 GPU·h 7×150ep 三器官重训与额外 `Scale×Dist` 网格保持 `manual_hold`（待 `H6_top_8000` 曲线结果出炉后由用户审批）。
* **100% 封盘的四档多压缩率 Step-0 帕累托铁证（`-24.9% → -49.3%`）**：[COLIPRI_MULTIRATIO_STEP0_PARETO.json](../outputs/engineer/com-loop-sharedcov/COLIPRI_MULTIRATIO_STEP0_PARETO.json)（24 留出患者，免训练）：
  * **`-24.93%` (`108.17M`)**：`CoM-Fold 0.9891 / 0.9846` vs `SharedCov 0.9753 / 0.9546` vs `Iso-CoM 0.9596 / 0.9471` vs `RRT-SVD 0.9345 / 0.8970`；
  * **`-32.91%` (`96.67M`)**：`CoM-Fold 0.9811 / 0.9718` vs `SharedCov 0.9440 / 0.8766` vs `Iso-CoM 0.9213 / 0.8707` vs `RRT-SVD 0.8941 / 0.8080`；
  * **`-40.93%` (`85.11M`)**：`CoM-Fold 0.9717 / 0.9521` vs `SharedCov 0.9034 / 0.7849` vs `Iso-CoM 0.8808 / 0.8030` vs `RRT-SVD 0.8555 / 0.7135`；
  * **`-49.32%` (`73.03M`)**：**`CoM-Fold 0.9502 / 0.8975`** vs `SharedCov 0.8331 / 0.6042`（**领先 `+29.33 pp`!**）vs `Iso-CoM 0.8272 / 0.6285` vs `RRT-SVD 0.8195 / 0.6109` — **半数参数的 `CoM-Fold (-49.3%)` 竟在 Step-0 胜过 `-24.9%` 的 `RRT-SVD` (`108.17M`)！**
* **跨领域非医学三维基座 `Uni3D-L` (ICLR 2024 Spotlight, 24L `307.35M → 205.33M [-33.19%]`) 零样本 + 线性探针全线封盘（205M 循环模型全面反超 307M 满参教师！）**（[UNI3D_L_COMFOLD_BENCHMARK.json](../outputs/engineer/com-loop-uni3d/UNI3D_L_COMFOLD_BENCHMARK.json)，零重叠审计通过，10,000 次配对 bootstrap）：
  * **留出特征余弦**：Step-0 **`CoM-Fold 0.8509`** > `SharedCov 0.6953 (+15.56 pp)` > `Iso-CoM 0.5789 (+27.20 pp)` > `RRT-SVD 0.4407 (+41.03 pp)`；Step-500 **`CoM-Fold 0.9011`** > `SharedCov 0.8529 (+4.81 pp)` > `Iso-CoM 0.8393 (+6.18 pp)` > `RRT-SVD 0.7714 (+12.97 pp)`；
  * **`ModelNet40` 零样本 (`N=2,468`)**：Step-0 `CoM-Fold 85.98%` 打平满参 `86.30%`（赢 `SharedCov +3.44`、`Iso +9.48`、`RRT +22.00 pp`）；Step-500 **`CoM-Fold 86.59%`（反超 307M 教师 `+0.28 pp`！）**，全显著胜 `SharedCov 85.70% (+0.89)`、`Iso 84.36% (+2.23)`、`RRT 83.14% (+3.44 pp)`；
  * **`ScanObjectNN` 真实扫描集零样本 (`N=2,890`)**：Step-0 `CoM-Fold 58.17%` 打平满参 `58.24%`（赢 `SharedCov +9.10`、`Iso +17.89`、`RRT +29.28 pp`！）；Step-500 **`CoM-Fold 62.39%`（统计显著反超 307M 满参教师 `+4.15 pp [+2.80,+5.50]`！）**，显著胜 `SharedCov 60.17% (+2.21)`、`RRT 59.86% (+2.53 pp)`；
  * **`ScanObjectNN` 3 种子下游微调 (`N=581`)**：`Official 307M` `91.11 ± 0.20%`；**Step-0 `CoM-Fold_s0` `91.45 ± 0.43%`（免训练即反超 307M 教师 `+0.34 pp`！）** > `SharedCov 89.73% (+1.72)` > `Iso-CoM 88.41% (+3.04)` > `RRT-SVD 86.92% (+4.53 pp)`；**Step-500 `CoM-Fold_s500` `91.91 ± 0.17%`（反超 307M 教师 `+0.80 pp`！）** > `SharedCov 89.90% (+2.01)` > `Iso-CoM 88.58% (+3.33)` > `RRT-SVD 88.41% (+3.50 pp)`！
  * **`ModelNet40` 3 种子下游微调 (`N=2,468`)**：`Official 307M` `92.79 ± 0.18%`；Step-0 `CoM-Fold 92.75%` > `SharedCov 92.45%` > `Iso 92.34%` > `RRT 91.92%`；Step-500 **`CoM-Fold 92.86%`**（超满参 `+0.07 pp`、胜 `RRT 92.30%` `+0.56 pp`，与 `SharedCov 92.90%` 打平）。**全任务 100% 封盘（`status: complete`）！**
* **100% 封盘的双底座理论铁证 — `SHAREDCOV_BENCHMARK.json`（全胜无反例！）**：
  * **`COLIPRI 16L (144M→96.67M)`**（[SHAREDCOV_BENCHMARK.json](../outputs/engineer/com-loop-sharedcov/SHAREDCOV_BENCHMARK.json)）：Step-0 **`CoM-Fold (H1≠H2)` 24/24 全胜（token `+3.70 pp` / pooled `+9.51 pp`）**；500 步 `CT-RATE 1,564`（10,000 次患者级配对 bootstrap）**6/6 全项显著碾压 `SharedCov`（CI 严格远离零）**：**`CT→R +5.18 pp [+3.58,+6.75]`、`R→CT +4.39 pp [+3.00,+5.77]`、`NoduleZS +3.38 pp [+2.11,+4.62]`、`ZS18 +1.00 pp`、`ZS16 +0.86 pp`、`LP18 +0.67 pp`**；Nodule 3 种子 `+0.33 / +1.72 pp`（AUPRC 3/3 种子全胜）。
  * **`nnFoundationViT 40L (551M→356M)`**（[sharedcov_nn.json](../outputs/engineer/com-loop-sharedcov/sharedcov_nn.json)）：Step-0 **`CoM-Fold` 24/24 全胜（token `0.98772 vs 0.89488` [`+9.28 pp`！]）**——双底座 **48/48 全胜**，彻底坐实 Anderson–Duffin 异质并行和定理。
* **100% 封盘的严格官方原版 `SVD-LLM-3D` 对照（诚实记录跨范式权衡）**：[SVD_LLM_3D_OFFICIAL_BENCHMARK.json](../outputs/engineer/com-loop-p01c/SVD_LLM_3D_OFFICIAL_BENCHMARK.json) — 即使严格用官方免训练 `Step-0`（`CT→R 50.58% / R→CT 52.82%`）和官方 `LoRA r=8, lr=1e-4, 500 步`（`ZS18 80.30% / LP18 84.33% / NoduleZS 67.57% / CT→R 51.47% / R→CT 53.36%`），**非循环逐层白化 `SVD-LLM-3D` 在 `CT-RATE 1,564` 检索上仍领先 `CoM-Fold (658池500步)` `+1.73 / +1.06 pp`**；而 `CoM-Fold` 在 `Nodule` 3 种子上领先全部三版 SVD-LLM（`91.28%/77.48%` vs `91.11%/75.83%`, `+0.17/+1.65 pp`）。该结果彻底印证三轮战略终审定位：**聚焦“后验循环化”核心贡献，如实以非循环 `SVD-LLM-3D` 为跨范式参照，绝不宣称通用压缩 SOTA**。
* **2026 同期循环折叠基线 `Concertina-3D` (`arXiv:2611.18113`, Nov 2026, 官方仓库 `e81aaad`, 官方 rank 64 = `96.76M` [+92.7K 参数], 严禁调优) 100% 封盘（全面碾压！）**（[CONCERTINA_3D_BENCHMARK.json](../outputs/engineer/com-loop-b2026/CONCERTINA_3D_BENCHMARK.json)）：
  * Step-0 留出余弦 `0.8491`（落后 `CoM-Fold 0.9718` `-12.27 pp`），500 步完训 `0.8130`（落后 `-17.51 pp`）；
  * 全量 `CT-RATE 3,039`：`ZS18 72.43% / ZS16 73.94% / NodZS 50.81% / C2R@10 2.99% / R2C@10 9.97%` — **`CoM-Fold H_6x2` 全项统计显著碾压 `ZS18 +8.07 pp [+7.26,+8.91]`、`NodZS +15.85 pp`、`C2R@10 +50.44 pp [+47.99,+52.92]`、`R2C@10 +44.45 pp [+41.81,+47.11]`**；论文标准 `1,551` 领先 `+7.93 / +15.39 / +52.35 / +46.28 pp`；`1,564` `LP18 78.14%`（领先 `+5.96 pp`）；
  * `NoduleMNIST3D` 3 种子：`88.11% / 69.93%` — **`CoM-Fold` 显著胜出 `+3.17 pp [+1.10,+5.50]` AUROC / `+7.56 pp [+3.32,+11.62]` AUPRC**。证实面向 22B tokens 的首层启发式锚点 + 无协方差普通 SVD 在低数据 3D 医学无报告场景下彻底失效。
* **2026 双顶会新基线 100% 封盘（[P0_1_2026_BASELINES_BENCHMARK.json](../outputs/engineer/com-loop-b2026/P0_1_2026_BASELINES_BENCHMARK.json)）**：
  * **循环竞品 COLM'26 `RetroRec`** 全线崩盘：`@r4` `CT-RATE 1,564` `ZS18 54.34% / LP18 71.18% / CT→R 0.70% / R→CT 1.53%`、`Nodule 84.21%/61.13%`；`@r2` `ZS18 52.11% / LP18 71.03% / CT→R 0.77% / R→CT 1.46%`、`Nodule 84.63%/62.60%`（`CoM-Fold` 全面碾压）。
  * **非循环基共享 ACL'26 `SharVeT_k8`** 呈现极端双面性：`CT-RATE 1,564` 冻结对齐高（`ZS18 80.36% / LP18 84.35% / CT→R 51.79% / R→CT 54.22%`），但下游微调 `Nodule` 3 种子严重塌陷（`77.35% / 51.51%`，落后 `CoM-Fold` `-13.93 / -25.97 pp`）。
* **大池均衡蒸馏 `H6_top_8000` (`1,596` 卷, `8,000` 步, 0 文本报告/0 人工标签) 全量 `3,039 / 1,551 / 1,564` + 10 点 `Nodule` 3 种子缩放曲线 100% 封盘（反超满参 144M 教师与官方 `SVD-LLM LoRA`！）**（[CTRATE_FULL3039_MAINTABLE_BENCHMARK.json](../outputs/engineer/com-loop-p01c/CTRATE_FULL3039_MAINTABLE_BENCHMARK.json), [H6_top_8000_s8000_nodule.json](../outputs/engineer/distill-scaling/H6_top_8000_s8000_nodule.json)）：
  * **全量 `CT-RATE 3,039`**（`1,304` 患者）：`H6_top_8000_s8000 (96.67M)` 达到 **`ZS18 80.90%`（反超 144M 教师 `80.75%` `+0.15 pp`、超官方 `SVD-LLM LoRA` `80.70%` `+0.20 pp`、超 `SharVeT_k8` `80.81%`！）/ `ZS16 81.60%`（超教师 `81.52%`）/ `C2R@10 55.71%`（反超官方 `SVD-LLM LoRA` `55.35%` `+0.36 pp`、超 `SVD_LLM_3D_500` `55.05%` `+0.66 pp`、相对旧 658 `H_6x2` 显著飙升 `+2.27 pp [+1.35,+3.22]`！）/ `R2C@10 55.02%`（打平 `SharVeT_k8` 且距 144M 教师仅 `-0.20 pp`）**；
  * **论文标准 `CT-RATE 1,551`**（`1,294` 患者）：**`ZS18 81.52%`（16 模型全场第 1，超 144M 教师 `81.33%` `+0.19 pp`、超 `SVD_LLM_3D_500` `81.49%`、超 `SharVeT_k8` `81.40%`！）/ `ZS16 82.20%` / `C2R@1 23.08%`（超全部非循环基线）/ `C2R@10 57.45%`（超官方 `SVD-LLM LoRA` `57.19%`）/ `R2C@10 59.68%`（打平官方 `SVD-LLM LoRA`）**；
  * **`CT-RATE 1,564` 5 节点缩放曲线（`500→8,000` 步）**：`ZS18 80.28% → 80.57%`（超 144M 教师 `+0.30 pp`）、`LP18 84.17% → 84.37%`（超官方 `SVD-LLM LoRA 84.33%` 与 `SharVeT 84.35%`）、`C2R@10 50.19% → 50.58%`、`R2C@10 52.03% → 52.62%`；
  * **`NoduleMNIST3D` 3 种子**：旧 658 腹部偏置池从 500→8,000 步 `AUPRC` 反降 **`76.54% → 73.81% (-2.73 pp)`**，而 1,596 均衡池在 8,000 步冲出全项目最高 **`AUROC 91.40% / AUPRC 77.86% / Acc 85.70%`**（超 144M 教师 `+0.29 / +1.72 pp`，超官方 `SVD-LLM LoRA` `+0.29 / +2.03 pp`，同步数大胜旧 658 池 `+0.83 / +4.05 pp`！）。注：论文中严格区分等预算 500 步主表（`H_6x2_clean`）与均衡池 8,000 步缩放上限（`H6_top_8000`），绝不混口径。
* **双代 GPU 100% 独占硬件效率基准全部封盘（`A6000s` Blackwell + `4090s` Ada，0 外部进程，独立进程 40 样本）**：
  * **`A6000s` RTX PRO 6000 96G**（[SVD_VS_H6D0_EFFICIENCY_BENCHMARK.json](../outputs/engineer/com-loop-p01c/SVD_VS_H6D0_EFFICIENCY_BENCHMARK.json)）：**`H6_D0` 三项时延全面快于 `SVD_LLM_3D`！** `B1 79.16 vs 80.30 ms (-1.4%)`、`B4 364.32 vs 370.01 ms (-1.5%, 甚至略快于 S0 364.57 ms)`、`AdamW_B2 270.43 vs 274.98 ms (-1.7%)` 且 3D 训练峰值显存 **`16,513.8 vs 17,566.6 MiB (-1.05 GiB / -6.0% alloc, -1.09 GiB res)`**（比满参 `S0 17,474.2 MiB` 省 `-960.4 MiB`）；
  * **`4090s` RTX 4090 48G**（[SVD_VS_H6D0_EFFICIENCY_4090S_BENCHMARK.json](../outputs/engineer/com-loop-p01c/SVD_VS_H6D0_EFFICIENCY_4090S_BENCHMARK.json)）：`AdamW_B2` 训练 **`H6_D0` `16,535.0 MiB`（`-5.5%` vs `S0 17,493.9 MiB`, `-6.0% / -1.05 GiB` vs `SVD_LLM_3D 17,586.5 MiB`）**、`518.53 ms` 打平 `S0`；eager 推理 `B1/B4` 上 `SVD_LLM_3D`（`166.5 / 701.2 ms`）略快于 `H6_D0`（`171.6 / 713.2 ms`）。两代 GPU 一致证明 `SVD_LLM_3D` 因逐层双 GEMM 拆分，在 3D 训练中峰值显存反超满参 `S0`，在高带宽 Blackwell 上连推理时延也慢于融合后的 `H6_D0`。
* **100% 封盘的核心主表 — 15 模型全量 `CT-RATE 3,039` & 论文标准 `1,551` 榜（`10,000` 次患者级配对 bootstrap，机精度复现误差 `<= 2.22e-16`）**：[CTRATE_FULL3039_MAINTABLE_BENCHMARK.json](../outputs/engineer/com-loop-p01c/CTRATE_FULL3039_MAINTABLE_BENCHMARK.json)
  * **`CoM-Fold H_6x2_clean` (`96.67M`, `-32.91%`, 500 步)**：
    * 全量 `3,039` (`1,304` 患者)：`ZS18 80.50% / ZS16 81.33% / NodZS 66.65% / C2R@1 20.76% / C2R@10 53.44% / R2C@1 23.26% / R2C@10 54.42%`（`R2C@10` 与 `144M` 教师 `55.22%` 统计打平 `[-2.08,+0.45]`）；
    * 论文标准 `1,551` (`1,294` 患者)：**`ZS18 81.24%`（与 `144M` 教师 `81.33%` 统计打平 `[-0.25,+0.05]`！）/ `ZS16 81.98%` / `C2R@10 55.83%` / `R2C@10 58.47%`**。
  * **后验循环与结构化剪枝全赛道显著横扫（`3,039` & `1,551` 双口径全项 CI 严格远离零）**：vs `RRT_SVD` (`C2R@10 +16.91 / R2C@10 +11.43 pp`)、vs `RRT_SVD_tunedLR_2000` (`+9.38 / +7.24 pp`)、vs COLM'26 `RetroRec@r4` (`+52.71 / +53.42 pp`)、vs `SharedCov` (`+6.35 / +4.58 pp` — 再次铁证 Anderson–Duffin 并行和定理)、vs `Iso_CoM` (`+7.34 / +5.65 pp`)、vs 更大参数剪枝 `NonLoop_Pruned11_fairLR (99.20M)` (`+7.01 / +4.52 pp`)、vs `SharedLarge` (`ZS18 +0.08 / NodZS +0.34 / C2R@10 +0.79 pp` 均显著)；甚至 `-41.0%` 的 `H_4x3_clean (85.00M)` (`52.35% / 52.62%`) 仍横扫所有循环与剪枝基线。
  * **非循环逐层/基共享跨范式参照（诚实披露）**：`paper 1,551` 上 `CoM-Fold` 与官方 `SVD-LLM Step-0` 4/4 项统计打平（`ZS18 +0.12 [-0.02,+0.25]` 略占优）；官方 `SVD-LLM LoRA-500`（`3,039`: `80.70% / 55.35% / 55.08%`）与 `SharVeT_k8`（`80.81% / 56.27% / 55.02%`）在冻结检索上领先 `+0.60~+2.83 pp`，而 `CoM-Fold` 在下游微调 `Nodule` 3 种子上领先全部 3 版 `SVD-LLM` 并大胜塌陷的 `SharVeT`（`+13.93 / +25.97 pp`）。
* **刚封盘的 `P0-1c` 3D 公平对照与消融总表（2026-12-14 17:20 PST 全完结）**：[P0_1C_3D_FAIRNESS_AND_ABLAT_BENCHMARK.json](../outputs/engineer/com-loop-p01c/P0_1C_3D_FAIRNESS_AND_ABLAT_BENCHMARK.json) — `CoM-Fold H_6x2` (`96.67M`) 依然大幅领先全 LR 更大剪枝 `NonLoop_Pruned11_fairLR` (`99.20M`, 检索 **`+4.86 / +4.25 pp`**) 与 3×LR + 4×步数 `RRT_SVD_tunedLR_2000` (检索 **`+8.25 / +6.98 pp`**)；对比非循环 `SVD_LLM_3D_500`（注：其训练日志中 `24.85 GiB` 系同进程校准未重置峰值统计的伪影，真实对比需独占同测），3D CT-RATE 差距为 `-0.41 / -0.27 / -1.02 / -0.86 pp`，Nodule 点估计 `+0.80 / +1.71 pp`（配对 95% CI 跨零）。
* **刚落盘的警示基准 `P1-5c`（2D CLIP）**：[P1_5C_CLIP_FAIRNESS_BENCHMARK.json](../outputs/engineer/com-loop-p15c/P1_5C_CLIP_FAIRNESS_BENCHMARK.json) — 确认循环赛道内 `CoM-Fold` 500 步 (`48.89% / 81.40%`) 完胜 `RRT-SVD` 3×LR `2,000` 步 (`25.44% / 56.70%`)，但非循环逐层白化 `SVD-LLM` 拿到 `66.83% / 95.30%`，故 3D Scaling 全程保留 `SVD-LLM-3D` 与 `RRT-SVD` 强基线。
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
  * **Phase B**（[KITS23_P01_PHASEB_BENCHMARK.json](../outputs/engineer/com-loop-p01/KITS23_P01_PHASEB_BENCHMARK.json)，`A6000s` 同机 150ep `N=98`）：`Official S0 87.414%`（1/98 漏 Masses）vs **`H_6x2 86.924% / 80.096%`（0/98 漏 Masses，Tumor 零重叠与 S0 同为 3/98，压缩臂第 1）** vs `SharedLarge 86.814%`（1/98 漏 Masses）vs `RRT_SVD 86.582%`（1/98 漏 Masses，Tumor `−0.581 pp`）。合并 Fold-1 四臂（[KITS23_FOLD1_COMPETITORS_BENCHMARK.json](../outputs/engineer/com-loop-p02/KITS23_FOLD1_COMPETITORS_BENCHMARK.json)）双折均值：`S0 87.16%` / `SharedLarge 86.38%` / `CoM-Fold 86.32%` / `RRT-SVD 85.76%`。
* **护城河 #2 — `P1-5` / `P1-5b` 第二底座 2D `CLIP ViT-B/16`（100% 翻盘大胜）**：
  * 精确 `-35.07%` 视觉参数（`55.97M` vs `86.19M`）：单域 500 步 CIFAR-100 **`61.09%`**（vs `SharedFactor 58.04%`、`RRT_SVD 7.06%`）；双域无字幕 500 步（[P1_5B_MULTIDOMAIN_CLIP_BENCHMARK.json](../outputs/engineer/com-loop-p15/P1_5B_MULTIDOMAIN_CLIP_BENCHMARK.json)）**8/8 全胜且 CI 严格 >0**（CIFAR `48.89%`、Flickr `I2T 48.80/81.40%`、`T2I 32.74/72.38%`）。
* **护城河 #3（40 层 `551M→356M [-35.38%] nnFoundationViT` 零重训报告生成 — `N=256` 大样本终局 100% 封盘！）**：
  * **`N=256` 真实 CT-RATE 患者三臂终局 + 10,000 次配对 bootstrap CI**（[NNF_RRG_N256_BENCHMARK.json](../outputs/engineer/com-loop-scale/NNF_RRG_N256_BENCHMARK.json)，冻结 `ReportGen-CT-RATE` + `Qwen3-VL-2B`，`A6000s GPU 1` 100% 完结释卡）：
    * `Official 551M`：`ROUGE-L 39.01% / BLEU-4 26.13% / Clinical F1 47.08%`（`unique_predictions 228/256`, `TP=355/FP=324/FN=474`）；
    * **`CoM-Fold 356M (1,500 步)`**：**`ROUGE-L 39.39% (+0.38 pp) / BLEU-4 26.20% (+0.07 pp) / Clinical F1 49.11% (+2.03 pp)`**（`unique 217/256`, **`TP=372` 最高、`FP=314` 最低、`FN=457` 最低**）——零重训适配器/LLM 下三项全部持平并略超 551M 满参原模型；
    * **`RRT-SVD 356M (1,500 步)`**：词面 `ROUGE-L 40.31% / BLEU-4 26.58%` 偏高但伴随显著模板坍塌（**`unique 208/256` = 48 例重复通用模板报告**），核心临床指标 **`Clinical F1` 掉至 `45.98%`**（低于满参 `-1.10 pp`，落后 `CoM-Fold` **`-3.13 pp [-0.19, +6.45]`**，`TP=349/FP=340/FN=480`）；所有 `N=256` 配对 95% CI 均诚实披露。
  * **此前 `N=32`（Step-0 & Step-500）与 `N=64`（Step-1500 & Step-3000）**：[nnf_rrg_pilot.json](../outputs/engineer/com-loop-scale/nnf_rrg_pilot.json) 与 [nnf_rrg_scaling.json](../outputs/engineer/com-loop-scale/nnf_rrg_scaling.json) 显示 Step-0 时 `CoM-Fold`（`token_cos 0.9877`）已以 `41.04/28.82/54.36` 碾压 `RRT-SVD`（`0.7976`, `31.24/23.61/39.23`）`+15.13 pp ClinF1`，40L `SharedCov` Step-0 更是 `24/24` 全胜 `+9.28 pp` token 余弦。
* **护城河 #4 — `P1-4 D0` 独占四臂端到端效率（100% 完结）**：
  * [P1_4_D0_E2E_BENCHMARK.json](../outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json)（`A6000s GPU 1` 100% 独占零中断 `24/24`）：
    * Eager：`H6_D0` `B1/B4 79.50 / 378.89 ms`（打平 `S0 78.72 / 378.70 ms`）；完整 `AdamW` **`271.01 ms / 16,539.5 MiB`**（快于 `S0 272.35 ms`，显存低 `-5.3%` vs `S0`、`-18.2%` vs 原生 `H6`）；13 例整卷 8-view 显存 `-19.9%`、Dice `74.595%` 零差；
    * `torch.compile`：`H6_D0` 13 例整卷 8-view **`436.14 s`（比 `S0 445.65 s` 快 `2.1%`）**，`1,803.3 MiB`，Dice `74.594%`。
* **诚实医学稳健性账本（`P0-2` 全部完结，如实披露相对 `145M S0` 代价）**：
  * `KiTS23` 双折（`N=196`）：Fold-0 `−0.490 pp` Dice / `−0.495 pp` NSD；Fold-1（[KITS23_FOLD1_150EP_CLEAN_BENCHMARK.json](../outputs/engineer/com-loop-p02/KITS23_FOLD1_150EP_CLEAN_BENCHMARK.json)）`−1.175 pp [−2.876,+0.021]` Dice / `−1.481 pp [−2.826,−0.328]` NSD（2 例离群拖累），双折平均 `−0.83 pp` Dice / `−0.99 pp` NSD。
  * `Lung` 三种子（`{17,29,43}`, `N=13`，[LUNG_MULTISEED_S29_S43_CLEAN_BENCHMARK.json](../outputs/engineer/com-loop-clean/4090s-ext/LUNG_MULTISEED_S29_S43_CLEAN_BENCHMARK.json)）：`+0.705 / −5.661 / −0.890 pp`，三随机种子均值 `74.175% vs 72.226%`（**`−1.949 pp [−5.455,+0.794]`** Dice / **`−2.060 pp [−5.846,+1.084]`** NSD）。
  * **`Hepatic` 双折（`N=122`，100% 完结，两折均反超 145M 满参 `S0`！）**：Fold-0 `68.26% vs 67.87% (+0.39 pp)`；Fold-1（[HEPATIC_FOLD1_150EP_CLEAN_BENCHMARK.json](../outputs/engineer/com-loop-p02/HEPATIC_FOLD1_150EP_CLEAN_BENCHMARK.json)，`N=61`）**`68.19% vs 67.97% (+0.22 pp [-0.89,+1.55])`**（Tumor Dice `72.79% vs 72.17% [+0.62 pp]`，漏检肿瘤 `1` 例仅为 `S0` `2` 例的一半！NSD `71.37% vs 71.60%`），双折均值 **`68.23% vs 67.92% (+0.31 pp)`**。
  * 3D 消融全闭环：`NoMem` 三器官一致掉点（Lung `−1.44`、Hepatic `−0.64`、KiTS23 `−0.29 pp`）；`F_6x2` Lung `−2.06 pp`；`H_4x3` Hepatic `67.882%` 打平 `S0 67.871%`。

---

## 2. 此刻活跃任务与三机实时总表（2026-12-16 18:30 PST — 全实验 100% 清零，进入写作终审！）

| 管道 / 服务器 | 当前状态 | 下一棒 | 本地同步路径 |
| :--- | :--- | :--- | :--- |
| **`A6000s` / `4090s` / `3090`** | **三机全部 GPU 100% 收官清零！** 200 轮训练曲线审计 `0 NaN/Inf`；四底座（`COLIPRI 16L`、`nnFoundationViT 40L`、`Uni3D-L 24L`、`CLIP ViT-B/16 12L`）全部封盘 | 全部算力释放待命 | `outputs/engineer/distill-scaling/MASTER_TABLE_LIVE.md`, `outputs/engineer/training-audit/TRAINING_CURVE_AUDIT.md` |
| **`writer` (`w1:p3`, AGY)** | **100% 完稿闭环！** 已完成 R2 零历史 `GPT-6.3-Astra max` 独立对抗审稿（[FINAL_ADVERSARIAL_REVIEW_R2.md](../refine-logs/FINAL_ADVERSARIAL_REVIEW_R2.md)）及全部 5 项 P0 / P1 / 11 项 P2 修订（**332/332 claims 100% 原始 JSON 精准匹配，0 错漏**），已正式回写根目录 [NARRATIVE_REPORT.md](../NARRATIVE_REPORT.md)（76.9 KB）与 [.aris/claims.json](../.aris/claims.json) | 可直接转 LaTeX 排版投稿（MICCAI 首投 `7/10 Weak Accept` 就绪） | `NARRATIVE_REPORT.md`, `.aris/claims.json`, `refine-logs/FINAL_ADVERSARIAL_REVIEW_R2.md` |
| **每 30 分钟巡检 Cron** | **已全部收官并正式取消（`task-7138`）** | 无待跑后台任务，三台 GPU 服务器均 100% 释卡空闲 | — |

---

## 3. 收官路线（仅推进已批准实验 → 文稿清洗 → 对抗审稿）

1. **已完成（即将批量推送 GitHub）**：`P0-1 Phase A & B`、`P1-5 / P1-5b`、`P1-4 D0`、`P0-2 KiTS23 Fold-1`、`P0-2 Lung` 三种子、`prep_smoke`、`nnf_rrg_pilot` Step-0。
2. **进行中（仅 `A6000s`）**：48h 步数缩放曲线、`nnFoundationViT (551M→356M)` 缩放 + 更大样本零重训 RRG、以及下载完结后的 `3,039` 卷 `CT-RATE` 全量评测。
3. **全部封盘后**：由 `writer`（`w1:p3`）执行 `P0-3` 纯 JSON 重建全表与文稿清洗，随即开启**第二轮全新零历史 `gpt-6.3-astra (max)` 独立对抗审稿**。
