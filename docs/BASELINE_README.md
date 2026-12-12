# PrimusV1-M × KiTS23 Baseline

用微软发布的 COLIPRI-CRM 初始化 PrimusV1-M 的视觉编码器，使用官方 Primus 分割 decoder 并全网络微调。实验使用 KiTS23 fold 0。论文 v3 表 D.3 的短训练参考结果为 fold 0 平均前景 Dice **85.77%**。 [COLIPRI 论文](https://arxiv.org/html/2510.15042v3#A4.T3) · [官方权重](https://huggingface.co/microsoft/colipri)

完整复现的评分审计、多种子命令和基线对照见[实验记录](RESEARCH.md)，逐例错误分析见[验证误差](BASELINE_ERRORS.md)。

## 环境与数据

在本目录运行以下命令。`PRIMUS_DATA_ROOT` 默认为 `/data2/primus-baseline`，`CUDA_VISIBLE_DEVICES` 默认为 `0`。

```bash
bash setup_env.sh
.conda/envs/primus/bin/python prepare.py download
PATH="$PWD/.conda/envs/primus/bin:$PATH" .conda/envs/primus/bin/python prepare.py preprocess
```

Conda 环境名为 `primus`。环境和依赖版本见 [setup_env.sh](setup_env.sh)。模型权重、KiTS23 影像和分割标注均固定在官方发布版本。`prepare.py` 使用 nnU-Net Dataset220 转换器，以及 nnU-Net 的规划和预处理。 [nnU-Net KiTS23 转换器](https://raw.githubusercontent.com/MIC-DKFZ/nnUNet/master/nnunetv2/dataset_conversion/Dataset220_KiTS2023.py)

## 短训与正式运行

折内归一化的三种子复验和原归一化的配对对照共用一个调度入口。在有 CUDA 访问权限的宿主机进入仓库，备好折内数据后执行以下命令。调度器发现可见空闲卡，按实际吞吐与显存余量分配独立训练。首次准备数据、20 GPU 小时预算和结果目录见[实验记录](RESEARCH.md)。

```bash
nnUNet_n_proc_DA=12 bash run.sh parallel --calibrate
```

原论文设置的短训和双卡复现仍可单独执行。

```bash
bash run.sh smoke
bash run.sh predict --smoke
bash run.sh evaluate --smoke
```

短训使用正式训练配置和真实训练 batch，预热 2 步并计时 5 步。每步从拿到 batch 后开始计时，包含数据传入 GPU、前向、反向和优化器更新。短训的 checkpoint、单病例预测和指标均写入 `$PRIMUS_DATA_ROOT/smoke_results`。

```bash
CUDA_VISIBLE_DEVICES=0,1 PRIMUS_NUM_GPUS=2 nnUNet_n_proc_DA=12 bash run.sh reproduce
```

正式运行结果写入 `$PRIMUS_DATA_ROOT/nnUNet_results`，可以用 `nnUNet_results` 环境变量指定目录。`reproduce` 依次执行训练、官方最终验证和评估，将汇总写入结果目录的 `fold0_report.json`。训练保存 nnU-Net plans、日志、checkpoint、epoch 耗时之和、最终验证耗时及完整命令耗时。`fold_0/timing` 记录各阶段的日志和每 5 秒采样的 GPU 负载、显存及功耗。官方最终验证使用 `checkpoint_final.safetensors` 对应的模型，按 `splits_final.json` 预测 fold 0 的 98 个病例。`validation/dice.json` 保存平均前景 Dice、KiTS23 的三个区域 Dice、肾脏、肿瘤、囊肿各自的标签 Dice。分数按 0 到 1 记录。`summary_regions.json` 和 `summary_labels.json` 保存逐病例明细。独立原始影像推理仍可使用 `bash run.sh predict`，结果写入 `predictions/`。

本机已完成 489 例影像下载、预处理、短训和单病例评估。全量预处理耗时 15 分 15 秒，运行日志在 `/data2/primus-baseline/prepare-full.log`。

## 实验配置

| 设置 | 值 |
| --- | --- |
| 数据 | KiTS23，fold 0，391 例训练，98 例验证 |
| 预处理 | 1 mm 各向同性，nnU-Net `CTNormalization` |
| 输入和 batch | `160 × 160 × 160`，全局 batch size 2，正式双卡运行时每卡 1 |
| 视觉编码器 | PrimusV1-M，16 层，12 个注意力头，864 维，`8 × 8 × 8` token，3D RoPE，关闭绝对位置编码，LayerScale 0.1，DropPath 0.2，post-attention normalization |
| Decoder | 官方 `PatchDecode`，输出 kidney + masses、masses、tumor 三个嵌套区域 |
| 损失 | 区域 Dice + BCE，关闭深监督 |
| 优化 | AdamW，betas `(0.9, 0.98)`，weight decay `0.05`，梯度裁剪 `1` |
| 调度 | 150 pseudoepochs，每轮 250 步，前 15 轮线性 warmup，峰值学习率 `1e-4`，随后 polynomial decay |

论文描述了间距、归一化和训练调度。以下游适配计划推荐的 160³ crop 和 nnU-Net 默认五折划分复现实验，划分种子为 `12345`。训练、增强、区域损失和滑窗推理沿用 nnU-Net 实现。 [COLIPRI 附录 C.6](https://arxiv.org/html/2510.15042v3#A3.SS6) · [nnSSL crop 配置](https://huggingface.co/MIC-DKFZ/PrimusM-OpenMind-MAE/blob/main/adaptation_plan.json) · [nnU-Net 微调 trainer](https://raw.githubusercontent.com/MIC-DKFZ/nnUNet/master/nnunetv2/training/nnUNetTrainer/pretraining/pretrainedTrainer.py)

## 吞吐测试和正式验证

```bash
CUDA_VISIBLE_DEVICES=1 PRIMUS_NUM_GPUS=1 bash run.sh bench --output-dir /data2/primus-baseline/benchmarks/single
CUDA_VISIBLE_DEVICES=0,1 PRIMUS_NUM_GPUS=2 bash run.sh bench --output-dir /data2/primus-baseline/benchmarks/ddp
```

测速用同一份全量数据，默认预热 20 步，测两段各 100 步训练和 50 步 patch 验证。报告记录取数时间、各 rank 的显存、每步耗时和优化器更新数。双卡时每卡一个 patch，全局 batch 仍为 2。`nnUNet_n_proc_DA` 按 GPU 设置增强 worker 数，`nnUNet_preprocessed` 可指向暂存的预处理数据。

原始完整复现使用默认双卡 DDP。训练中断时给原双卡命令加 `--c`，从官方 checkpoint 续训。如果训练已经完成，可以单独重做验证和评估。`PRIMUS_DEFER_VALIDATION=1 bash run.sh train` 可将最终滑窗验证推迟到独立命令。

```bash
CUDA_VISIBLE_DEVICES=0,1 PRIMUS_NUM_GPUS=2 bash run.sh validate
bash run.sh evaluate --validation
bash run.sh report
```

`evaluate --validation` 从预测和原始标注一次计算三个区域和三个独立标签的 Dice，并逐病例与 nnU-Net 最终验证的区域混淆计数核对。`bash run.sh report` 汇总阶段耗时、学习曲线和 Dice。结果对照论文 fold 0 的 85.77%，本机验收下限为 84.77%。[逐病例误差分析](BASELINE_ERRORS.md)

| 本机吞吐配置 | 训练 patch/s | patch 验证 patch/s |
| --- | ---: | ---: |
| 单卡 | 9.95 | 35.41 |
| 默认双卡 DDP | 15.83 | 59.05 |
| 双卡 TorchInductor 自动调优 | 15.42 | 61.24 |
| 双卡 CUDA Graph（显式步边界试验） | 16.19 | 60.14 |

默认双卡训练吞吐是单卡的 1.59 倍，计时区间的每卡峰值分配约 6.94 GiB，取数等待约 0.13–0.15 毫秒。Nsight 的 12 步窗口中，两卡分别有 79% 和 84% 的 NCCL 内核时间与其他 CUDA 内核重叠。CUDA Graph 试验的吞吐增益低于 5% 的选型门槛。跨 NUMA 直连试验停在首次广播，正式运行使用 NCCL 的默认共享内存通路。原始测速记录在 `$PRIMUS_DATA_ROOT/benchmarks`。

正式运行的 `checkpoint_best.safetensors` 约 1.74 GB。写入 `/data2` 的机械盘时，测到约 200 MB/s 和 97–100% 磁盘利用率，写入窗口约 9 秒。可将 `nnUNet_results` 指向本地 NVMe，将数据保留在 `PRIMUS_DATA_ROOT`。续训、验证和报告应使用同一个结果目录。

## 本机短训实测

在 RTX PRO 6000 Blackwell、PyTorch 2.10.0＋CUDA 12.8 上，使用全量预处理后的 KiTS23 fold 0 数据短训。模型共有 145,291,131 个参数，其中 144,085,536 个来自 COLIPRI 骨干。7 步 loss 均有限，decoder 参数实际更新。

| 测量 | 实测值 |
| --- | --- |
| 短训阶段总耗时 | 38 秒 |
| 首步，含 `torch.compile` | 23.05 秒 |
| 预热后 5 步平均 | 0.1993 秒/步 |
| 预热后 CUDA 峰值分配 / 保留 | 11.22 / 11.75 GiB |

使用短训 checkpoint 完成了验证病例 `case_00009` 的滑窗推理和 Dice 评估。计时明细、checkpoint 和单病例 Dice 位于 `/data2/primus-baseline/smoke_results`。

## 正式复现结果

2026-12-01 完成一次双卡训练，150 轮共 37,500 步。使用 final checkpoint 对 fold 0 全部 98 例验证。区域平均 Dice 为 **87.30%**，比论文参考值 85.77% 高 **1.53 个百分点**，达到 84.77% 的本机验收线。

| 区域 | Dice | 独立标签 | Dice |
| --- | ---: | --- | ---: |
| 肾脏及肿块 | 96.66% | 肾脏 | 95.76% |
| 肿块 | 83.98% | 肿瘤 | 81.25% |
| 肿瘤 | 81.25% | 囊肿 | 23.68% |

训练墙钟耗时 **1 小时 52 分 28 秒**，其中 epoch 累计 **1 小时 37 分 57 秒**。官方滑窗验证和区域评分耗时 **35 分 02 秒**，独立标签评估耗时 **36 秒**。正式训练轮内每卡平均 GPU 活跃率约 **94%**，峰值显存约 **8.4 GiB/卡**。正式实验汇总在 `/data2/primus-baseline/fold0_report.json`，采样在 `/data2/primus-baseline/reproduce-gpu.csv`，预测、逐病例 Dice 和最终 checkpoint 在 `$PRIMUS_DATA_ROOT/nnUNet_results`。

训练和官方验证正常退出。启动脚本在运行期间被修改，退出时中断了自动收尾。独立标签评估复用原来的 98 个预测并成功生成报告。
