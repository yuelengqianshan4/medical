# 3090 & 4090s 满负荷补强队列规范（2026-12-14 07:40 PST）

> **目标**：响应用户“3090 与 4090s 把能跑的实验都放上去跑，不能空着”指令，在**绝对不打扰 `A6000s` 48h 缩放/RRG/下载**的前提下，用 `3090`（双卡）与 `4090s`（**严格只用 GPU 3，绝对禁止碰 GPU 0, 1, 2**）本地已有数据，逐项封死审稿最可能挑刺的公平性隐患、第二正牌顶会基线（`SVD-LLM, ICLR 2025`）以及多折/同机 3D 分割对照。
> **执行约束**：严格遵守 `AGENTS.md` 中的 `HERO-Anti-OverDefense`（高动量推进，不做无意义哈希剧场），全部使用零重叠训练数据（严禁碰验证/测试集与报告），本地仅同步轻量化 JSON。

---

## 一、`3090`（2 × RTX 3090 24 GB，数据盘 `/mnt/data4T-2`，严禁挤爆 `/mnt/data4T`）

### Wave 1（~1.5h，双卡并发）：`P1-5c` 2D `CLIP ViT-B/16` 顶会基线与公平性封口
* **共享数据**：100% 复用 `P1-5b` 双域无标签流（50/50 `CIFAR-100 train + Flickr30k train`，0 标签、0 字幕），统一评测 `10k CIFAR-100` + `1k/5k Flickr30k`（含配对 `B=10,000` bootstrap vs `CoM_Fold_CLIP`）。
* **3 条新臂**：
  1. **`SVD_LLM_CLIP`（ICLR 2025 风格非循环激活白化低秩压缩）**：保留全部 12 层不循环，利用相同校准集二阶矩 $X X^\top$ 做白化截断 SVD，视觉编码器参数精确匹配 `55.97M`（`-35.1%`）；**全程 500 步正常 LR 更新**（不冻结前 100 步）。
  2. **`NonLoop_Pruned_CLIP`（非循环深度剪层）**：按校准重要性保留 8/12 层（参数略大于 `55.97M`，保守让步），**全程 500 步正常 LR 更新**（不冻结前 100 步）。
  3. **`RRT_SVD_CLIP_tunedLR`（独立调优公平性验证）**：对 ICLR'25 `RRT_SVD_CLIP` 给 3× 更高学习率（若 3× 不稳则自动回落 2×，择优报告），并在 **500 步与 2,000 步** 双节点评测，直接回答“给 RRT 更大 LR 和 4× 步数能否追上 CoM-Fold”。
* **交付物**：`outputs/engineer/com-loop-p15c/P1_5C_CLIP_FAIRNESS_BENCHMARK.json`

### Wave 2（Wave 1 后自动续跑，双卡并发 ~10h）：`P0-2b` `KiTS23 Fold-1` 压缩竞争基线补全
* **数据**：100% 复用 `3090` 本机已准备好的零重叠 `KiTS23 Fold-1`（489 训练 / 98 验证，与 98 例 Fold-1 验证 ID 严格零交集）。
* **步骤**：基于 `3090`/已有 Fold-1 转换池独立生成零重叠 Fold-1 权重 **`RRT_SVD_fold1_clean`** 与 **`SharedLarge_fold1_clean`**（严格 500 步零报告对齐），随后双卡并发跑满 **150ep（37,500 步）+ 官方 8-view 原生网格评测**，与已有 `S0_fold1` / `H_6x2_fold1_clean` 合并汇总。
* **交付物**：`outputs/engineer/com-loop-p02/KITS23_FOLD1_COMPETITORS_BENCHMARK.json`

### Wave 3（Wave 2 后自动续跑，双卡并发 ~8h）：`P0-2c` `HepaticVessel Fold-1` 零重叠复验
* **数据**：复用 `3090` 本机 `HepaticVessel` 全量数据，独立重做零重叠 Fold-1 转换（排除全部 Fold-1 验证 ID，确保零交集），双卡并发跑 **`S0_fold1` ‖ `H_6x2_fold1_clean`**（150ep + 官方 8-view 原生评测）。
* **交付物**：`outputs/engineer/com-loop-p02/HEPATIC_FOLD1_150EP_CLEAN_BENCHMARK.json`

---

## 二、`4090s`（**【铁律】严格只用 GPU 3，绝对禁止触碰 GPU 0, 1, 2！**）

### Wave 1（~2h，GPU 3 单卡）：`P0-1c` 3D `COLIPRI` 公平性封口 + `SVD-LLM (ICLR 2025)` + `NoREPAIR` 消融
* **共享数据**：100% 复用 `4090s` 本地干净 658 例无重叠池（`2,000` 视图、0 报告），若本机无某项缓存则轻量化就地生成或仅同步对应小文件（绝不动用 `A6000s` GPU）。
* **4 条新臂**：
  1. **`NonLoop_Pruned11_fairLR`**（保留均匀 11 层 `99.20M`，**全程 500 步全权重正常 LR 更新，不冻结前 100 步**，彻底堵死剪枝基线 LR 偏保守质疑）；
  2. **`RRT_SVD_tunedLR`**（`96.67M`，独立 3× 学习率，分别保存并评测 **500 步与 2,000 步**，彻底堵死 RRT 起点低需要更大 LR/更多步数的质疑）；
  3. **`SVD_LLM_3D`（ICLR 2025 风格非循环激活白化低秩 3D 压缩）**：保留 16 层不循环，基于相同 96 例输入二阶矩做白化截断 SVD，编码器参数精确匹配 `96.67M`，**全程 500 步正常 LR 更新**；
  4. **`H_6x2_NoREPAIR`**（去掉 96 例 `REPAIR` 校准直接跑 500 步 Stage-B2，补齐模块消融表中唯一缺失的端到端 `REPAIR` 消融）。
* **评测**：在 `4090s GPU 3` 立即跑完 4 臂的 **`NoduleMNIST3D` 3 种子**；同时把 4 个轻量权重传到 `A6000s` `/data2` 队列目录，供 `A6000s` 在 48h 检查点间隙自动补评 `CT-RATE 1,564` 卷（每臂仅约 2 分钟）。
* **交付物**：`outputs/engineer/com-loop-p01c/P0_1C_3D_FAIRNESS_AND_ABLAT_BENCHMARK.json`

### Wave 2（Wave 1 后自动续跑，GPU 3 串行，每臂 ~3.5h）：`P0-1d` `MSD Lung` 100% 同机补齐与压缩竞品对照
* 在 `4090s GPU 3`（同机已有 `seed 17` `S0 73.983%`、`H_4x3 70.713%`、`F_6x2 71.927%`）依次跑完 3 臂 `seed 17` 150ep + 8-view 原生评测：
  1. **`H_6x2_clean`（seed 17 同机补齐）** → 实现 `Lung` `{17, 29, 43}` **100% 同机三种子**；
  2. **`RRT_SVD_6x2_clean`（seed 17 同机）** → 第二器官 3D 分割正面对比 ICLR'25 `RRT_SVD`；
  3. **`SharedLarge_6x2_clean`（seed 17 同机）** → 第二器官 3D 分割正面对比 `SharedLarge`。
* **交付物**：`outputs/engineer/com-loop-clean/4090s-ext/LUNG_4090_SAMEHOST_COMPETITORS_BENCHMARK.json`

---

## 三、启动验收门槛
* `3090` 与 `4090s GPU 3` 均须在 **15 分钟内点火进入真实训练/计算**（CPU 轻量参数量核验后直接开跑，避免冗余检查耗时），并落盘实时状态文件：
  * `outputs/engineer/com-loop-p15c/queue_3090.json`
  * `outputs/engineer/com-loop-p01c/queue_4090s.json`
* `A6000s` 48h 队列与 `3,039` 卷下载 **100% 保持不动**。
