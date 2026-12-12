# Stage-3 Iteration-2 三合一精准热修任务书（`e2_v2_bench` + `Lung/Hepatic` 梯度与均衡损失修复）

- **看板句柄**：沿用并完成 `fix-organ-grad-after-bench`（交付：`/Users/moon/.gemini/antigravity/scratch/superaris-workspace/.aris/workbench/outputs/engineer/ORGAN_GRAD_HOTFIX.md`）
- **实盘最新真相（`main` 已从 `A6000s` 取证核实）**：
  1. 你之前的本地等待循环所盯的 `outputs/engineer/stage3-iter2/E2_V2/eval.json` 之所以一直没出现，是因为远端 `e2_v2_bench` 在 `06:34:34 UTC` 刚跑完 `calibration.json` 与 `oracle.json`（`passed: true`, `0.000000 pp` 误差）后，因外部瞬时探测进程 `PID 2232345` 短暂触碰 GPU 1 触发 `RuntimeError: GPU 1 exclusivity lost` 退出，而你的本地同步器恰好在 `06:34:01` 停了。
  2. 随后队列依次跑了 `lung_S2a`、`lung_E2`、`hepatic_S0`、`hepatic_S2a`、`hepatic_E2`，并已完成 `wave3_Frozen_S0_150ep`（`86.84%` FG / `80.64%` Tumor / `52.45%` `Cyst+` / `12.81%` `case_00417` tumor→cyst）和正在收尾 `wave3_Frozen_H1_150ep`！
  3. **时间窗口极其关键**：必须在 `wave3_Frozen_H1_150ep` 收尾后（或若 `wave3_e2_v2_75ep` 刚起步前几步，先优雅暂停让路），**优先把修复后的 `e2_v2_bench`（~32 min）与 `lung_*` / `hepatic_*`（B=8，共 ~45 min）跑完拿稳第 2、3 支柱结果**，然后再继续跑 3 小时的 `wave3_e2_v2_75ep → 150ep → s2a_150ep`！

---

## 三处已 100% 查明根因的精准修复（一次改完、单测通过后重入队）

### 修复 1：`bench_iter2.py` —— 防瞬时探测误杀 + 零重训解锁 `fg_auroc = 95.95%` 门控的真实空窗跳过率
1. **防瞬时空载探测误杀（不放松真独占标准）**：
   - 在 `bench_iter2.py` 的 `Guard` 中，查询 `--query-compute-apps=gpu_uuid,pid,used_memory`：若外部 PID 显存 `< 256 MiB` 且 GPU 1 在下一秒复查时该外部 PID 已消失（瞬时 `cudaInit` 探测），记录日志但不报错中断；**只有当外部计算进程占用 `>= 256 MiB` 或连续 2 次采样持续驻留时才抛出 `exclusivity lost`**，并在 `evidence()` 中如实记录 `transient_probe_pids_ignored`。
2. **补充零泄漏 `Core-Foreground` 校准策略（保留原有 8 策略不变，仅新增 2 个只用 32 例训练校准卷标定的策略 `three_tier_core_L8` 与 `three_tier_core_L12`，零重训！）**：
   - **数学病根**：`E2_V2/gate_fit.json` 已实测 `PreCodaGateV2` 在 32 例独立训练校准卷上达到 **`fg_auroc = 0.9595`**，但 `tau_bg` 却被压到了 `0.01169`（仅跳过 `7.46%` 窗口）。原因是 `0.5` 步长重叠的 `160³` 滑窗中，每个体素被 8 个相邻滑窗覆盖，每个体素必处于至少一个滑窗的中心 `80³` 高斯高权核内；而原 `labels.foreground` 把只在边缘角落蹭到 **1 个肾脏体素**（高斯权重 $10^{-8}$）的滑窗也算作必须召回的前景窗，强行把阈值拉低到了第 7 个边缘擦边窗！
   - **零泄漏校准升级**：在 32 例训练校准患者（严禁碰 98 例验证集！）上，同时统计每个滑窗的 **`core_fg`（滑窗中心 `96³` 即 `[32:128, 32:128, 32:128]` 内含前景，或整窗前景体素 `>= 512` 即 1 个 patch token）** 与 **`core_masses`（中心 `112³` 即 `[24:136, 24:136, 24:136]` 内含肿块，或整窗肿块体素 `>= 64`）**，计算：
     `tau_bg_core = float(min(0.50, bound(core_fg, 995), bound(core_masses, 998)))`
   - 在 `bench_iter2.py` 中**保留原有 8 个策略一字不改**，额外并列评测 **`two_tier_core`、`three_tier_core_L8`（`q=0.55`）、`three_tier_core_L12`（`q=0.55`）**（复用同一次 `prefix` 缓存或交错评测，新增耗时仅 ~8 分钟），直接同场测出 `0.9595` AUROC 门控的真实 `35%–48%` 空窗跳过加速比！

### 修复 2：`organ_train.py` —— 彻底消除 `S0 / S2a` 反向断图报错
- **报错现场**：`lung_S0`、`lung_S2a`、`hepatic_S0`、`hepatic_S2a` 均在第 1 步 `loss.backward()` 报 `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`。
- **修复**：
  1. 在 `model_for(arm)` 返回前，对所有三臂显式执行 `net.requires_grad_(True)`（`arm == "E2"` 再 `net.gate.requires_grad_(False)`），并断言 `sum(p.requires_grad for p in net.parameters()) > 0`；
  2. **不要把 `@torch.no_grad()` 装饰的 `positive_dice_stats` 放进 `torch.compile(objective)` 图内**！改为与 `train_iter2.py` 完全一致：**只对纯模型前向 `forward_only(ct)` 调用 `torch.compile(..., dynamic=False, mode="default")`**，在编译图外用 `with torch.enable_grad():` 计算 `segmentation_loss(...)` 与 `loss.backward()`，并在 `with torch.no_grad():` 下单独调用 `positive_dice_stats(deep.detach(), truth)`。
  3. 在 CPU 单测中对 `S0`、`S2a`、`E2` 的 `loss_forward` / `segmentation_loss` 做 1 步真实 backward 断言，确保三臂全部 `p.grad is not None`！

### 修复 3：`organ_loss.py` + `organ_train.py` —— 修复 `Lung / Hepatic` 前 200 步梯度饥饿（保留 `Step-200 > 0.15` 硬门限不降标！）
- **报错现场**：`lung_E2` 与 `hepatic_E2` 顺利跑完 200 步，但 `preclip_grad_norm` 仅 `0.039 ~ 0.10`（比 KiTS23 的 `0.73` 小 10 倍），`primary_seg` 175 步仅从 `1.035` 移到 `0.9965`，触发 `Step-200 gate failed: positive-patch Dice 0.000000`！
- **精确微积分病根**：
  1. `reset_decoder` 把末层偏置设为 **`-2.2`**（初始 $p=0.10$，Sigmoid 导数 $p(1-p)=0.09$），叠加前 100 步极小学习率 warmup；
  2. `160³ = 4,096,000` 体素中背景占 `99.94%`，`0.25 * BCE(pos_weight=12)` 的全图均值里背景负向推力仍比 `12×` 正样本推力大 `2:1`，在前 50 步直接把解码器全局偏置推到 `-4.5`（$p(1-p) \approx 0.011$ 梯度饱和锁死），导致 SoftDice 梯度萎缩 23 倍，正体素在 200 步内跨不过 `logit = 0`！
- **根治配方（保持 `check_step200` `running_pos_dice > 0.15` 严格不变！）**：
  1. `reset_decoder` 中将末层偏置改为 **`final.bias.zero_()`**（与成功收敛的 `KiTS23` 一致，初始 $p=0.5$，Sigmoid 斜率峰值 $p(1-p)=0.25$）；训练学习率设为 `peak_lr = 2.5e-4`，warmup 缩短为 **`40` 步**（第 40 步即达满学习率，保证 Step 151–200 处于满步长收敛区）；
  2. 在 `organ_loss.py` 中升级为 **Batch SoftDice + 正负类严格 `0.5 : 0.5` 类均衡 BCE（Class-Balanced BCE）**：
     - 对每个区域通道 $c$（形状 `(B, C, N)`，`z = logits.float().flatten(2)`，`y = targets.float().flatten(2)`）：
       - **`BatchSoftDice`（跨 batch 聚合交并集，消除单裁块极小病灶分母抖动）**：
         `inter = (p * y).sum(dim=(0, 2))`
         `denom = p.sum(dim=(0, 2)) + y.sum(dim=(0, 2))`
         `has_pos_c = y.sum(dim=(0, 2)) > 0`
         `dice_err_c = torch.where(has_pos_c, 1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5), torch.zeros_like(inter))`
       - **`ClassBalancedBCE`（正类体素均值 + 负类体素均值各占 `0.5`，无论病灶占 `10%` 还是 `0.01%` 绝不被背景淹没！）**：
         `raw_bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")`
         `pos_count = y.sum(dim=(0, 2))`
         `neg_count = (1.0 - y).sum(dim=(0, 2)).clamp_min(1.0)`
         `bce_neg_c = (raw_bce * (1.0 - y)).sum(dim=(0, 2)) / neg_count`
         `bce_pos_c = torch.where(pos_count > 0, (raw_bce * y).sum(dim=(0, 2)) / pos_count.clamp_min(1.0), torch.zeros_like(bce_neg_c))`
         `bal_bce_c = torch.where(pos_count > 0, 0.5 * bce_pos_c + 0.5 * bce_neg_c, bce_neg_c)`
       - 总分割损失：`return (dice_err_c + 0.5 * bal_bce_c).mean()`！（注：`window_losses` 对应改为每窗版本供 `organ_gate` 使用）。
  3. 同步更新 `unit_tests_iter2.py` 的 `sparse_test` 验证新损失在 `positive_fraction = 0.00016`、初始 `0.0` 下正 logit 迅速升至 `> +2.0`、背景 logit 降至 `< -2.0` 且全零预测触发 `check_step200` 拒绝。

---

## 执行顺序与看板回报
1. 先检查 `A6000s` `queue_status.json`：
   - 等 `wave3_Frozen_H1_150ep` 跑完（若已跑完且 `wave3_e2_v2_75ep` 刚启动 `< 300` 步，立即先停掉调度器与刚起步的 `wave3_e2_v2_75ep`，将其重置为 `pending`，**确保 GPU 1 优先执行 `e2_v2_bench` → `lung_{S0,S2a,E2}` → `hepatic_{S0,S2a,E2}` → 再跑 `wave3_e2_v2_75ep / 150ep / s2a_150ep`**！并在 `run_iter2_queue.py` 的 `ready()` 中确认 `wave3_e2_v2_75ep` 与 `wave3_s2a_150ep` 在所有非 `wave3_` 作业进入 `TERMINAL` 前不会抢跑）。
2. 部署上述 3 处修复到远端 `experiments/loop-v2/stage3_iter2/` 并同步镜像回本地 `outputs/engineer/stage3-iter2/code/`，在远端 `CUDA_VISIBLE_DEVICES=''` 跑通 `unit_tests_iter2.py`。
3. 清理旧 `E2_V2/eval.error.json` 及 `Lung_v2_* / Hepatic_*` 失败残余目录，将 `queue_status.json` 中 `e2_v2_bench`、`lung_{S0,S2a,E2}`、`hepatic_{S0,S2a,E2}`（以及若被暂缓的 `wave3_e2_v2_75ep`）重置为 `"pending"`，重启 `stage3_iter2` 调度器与本地 25s JSON 同步进程（确认本地同步器不会在 `PAUSE_IO` 后永久退出！）。
4. 确认 `e2_v2_bench` 已在 GPU 1 正常进入 `bench_measure` 产出首个 `eval_cases/case_*.json` 后，将修复回执写入 `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/.aris/workbench/outputs/engineer/ORGAN_GRAD_HOTFIX.md` 并执行 `superaris report --id fix-organ-grad-after-bench --outcome completed --message '3-in-1 hotfix deployed: core-calibrated e2_v2_bench running on GPU 1, organ S0/S2a autograd & class-balanced loss fixed'`。
