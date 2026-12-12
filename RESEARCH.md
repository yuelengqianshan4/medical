# KiTS23 fold 0 实验记录

COLIPRI-CRM PrimusV1-M 在 KiTS23 fold 0 的三次单卡复验均完成 150 轮、37,500 次训练迭代和 98 例整例验证。三区域平均体积 Dice 为 **87.625%**，种子间样本标准差 **0.201 个百分点**，极差 **0.400 个百分点**。三次均超过预定下限 84.77%，极差小于预定上限 2 个百分点。基线于北京时间 2026-12-02 19:52 冻结，清单关联训练源码、归一化计划、病例、命令、三个 final checkpoint、逐例预测和报告。[冻结记录](experiments/train-stats/provenance/freeze.json)

种子 17 的 98 例验证显示，末段循环 H1 在 15 轮时比同时长原基线高 **0.647 个百分点**，到 150 轮时低 **0.245 个百分点**。150 轮的三区域平均体积 Dice 分别为冻结基线 **87.414%**、共享 **87.170%**、同初值独立 **87.564%**。共享臂的目标距离带漏分贡献仍比冻结基线低 0.127 个百分点，短训时该差值为 −10.228。种子 17 的完整结果未重现短训的主指标优势。末段 H1 于北京时间 12 月 3 日 02:07 停跑。九项登记试验中两项完成、两项中断、五项取消，累计 9.8062 GPU 小时，三种子验收缺少完整配对。当前经三种子验证的模型为冻结基线。[H1 停跑记录](experiments/loop-audit/h1-stopped.json) · [完整训练、短训与资源实测](experiments/loop_runs.md) · [15 轮病例配对](experiments/loop-pilot-s17.json)

新的中段循环保留前六块和后六块各自的预训练权重，中间依次调用第 6、9、6、9 块（零基）。以四个固定训练裁块比较三种取层方式，这一组合与原始预训练模型的末层特征相对 L2 误差最低，为 0.17269。共享与同初值独立模型已分别进入种子 17 的配对短训，沿用同一批 98 例整卷验证和分割门槛。[中段实验与复现命令](experiments/middle_protocol.md) · [原始视觉文献与反例](experiments/middle_sources.md)

整网参数上限调整为冻结基线的 50% 后，主候选采用前两层、三块中段循环四遍、后两层。16 次调用的共享模型有 **64,493,307 个参数，占基线的 44.389%**。同初值独立模型有 145,291,131 个参数，两者的 batch 2 前反传主要矩阵与卷积算量均为 35.171 TFLOP。同样 64,493,307 个参数、每块只执行一次的浅层对照为 15.487 TFLOP。常规训练每次重新计算 K/V；另以同一权重、同一裁块测量首轮 K/V 被后三轮复用时的误差与效率。[实验协议](experiments/half_protocol.md) · [架构计量](experiments/loop-audit/training_cost.json) · [跨深度 K/V 文献](experiments/kv_sources.md)

| 训练设置（每行验证 98 例） | 三区域平均体积 Dice | 肾脏及肿块 | 肿块 | 肿瘤 | 三区域平均表面 Dice |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始双卡，489 例归一化 | 87.30% | 96.66% | 83.98% | 81.25% | 80.34% |
| 单卡种子 17，391 例归一化 | 87.41% | 97.01% | 84.23% | 81.00% | 80.59% |
| 单卡种子 29，391 例归一化 | 87.81% | 97.03% | 84.21% | 82.20% | 80.99% |
| 单卡种子 43，391 例归一化 | 87.65% | 96.59% | 84.15% | 82.20% | 80.94% |
| 三个折内种子的均值 | 87.62% | 96.88% | 84.20% | 81.80% | 80.84% |
| 单卡种子 17，489 例归一化配对对照 | 87.05% | 96.83% | 83.65% | 80.67% | 80.25% |

KiTS23 官方计分器在每个种子的原始影像网格上独立计算体积和表面 Dice。四个单卡作业各自的 294 项逐例区域体积 Dice 均与 nnU-Net 重评相同，最大绝对差为零。[第一批官方复算](experiments/train-stats/provenance/surface_rescore.json) · [种子 43 官方复算](experiments/train-stats/baseline-s43/nnUNet_results/Dataset220_KiTS2023/COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres/fold_0/surface-dice/summary.json) · [验证误差](BASELINE_ERRORS.md)

种子 17 的两种归一化设置均完成单卡重训。从原 489 例归一化改为仅用 391 例训练集拟合，三区域均值变动 **+0.366 个百分点**，相同 98 例的配对 bootstrap 95% 区间为 **[−0.528, +1.274]**。≤4 cm 组的肿瘤 Dice 变动 −0.386 个百分点。正式基线采用折内归一化，避免在归一化拟合中使用验证标注。[病例配对区间](experiments/train-stats/paired_normalization.json) · [原归一化种子 17 的官方评分](experiments/development-stats/baseline-s17/nnUNet_results/Dataset220_KiTS2023/COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres/fold_0/surface-dice/summary.json)

## 研究目标与验收

检验继承非循环预训练权重并共享 Transformer 层，能否在相当的训练及推理成本下改善肿瘤分割。保留默认 fold 0 的 391 例训练与 98 例验证，划分种子 12345。所有选型均使用验证集，最终模型及评估规则锁定后才使用独立测试集。

主指标是 nnU-Net 三个嵌套区域的平均 Dice：先对病例取均值，再对区域等权平均。双空按 nnU-Net 的缺失值处理。另报各区域、独立标签、固定 50 个囊肿阳性病例的 Dice、阴性病例假阳性数，以及按影像直径分组的肿瘤 Dice。各方法用最后一轮权重和相同滑窗、镜像与预处理设置。

预定独立训练种子 17、29、43，历史运行单列。三次各达到仓库下限 84.77%，且极差不超过 2 个百分点，才验收基线。报告每个种子、均值、样本标准差和极差，偏离门槛时检查低分运行的训练及预测记录。验收时保存实际源码、环境版本、完整配置、病例清单、权重位置与评估命令。冻结清单已记录三次实测结果。

最终交付按三种子配对规则选择训练方法。每个方法的单模型代表权重固定用种子 17 的最后一轮，与原归一化配对对照和低成本预实验使用同一个种子。此约定在首批 17、29 出分后、43 出分以及任何 Loop 试验之前记录。最终盲评沿用该代表权重及单模型推理预算。三个随机种子的整例结果逐项报告。[冻结基线的代表权重](experiments/train-stats/baseline-s17/nnUNet_results/Dataset220_KiTS2023/COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres/fold_0/checkpoint_final.safetensors) · [阶段二模型、机制检验与复现命令](experiments/loop_runs.md)

## 预算与停止条件

新增上限 72 GPU 小时。按实际使用卡数乘以墙钟时间计，计入编译、验证和失败作业。基线 20 GPU 小时，预实验 6 GPU 小时，完整对照、消融与复验共 46 GPU 小时。阶段一实际使用 **13.3720 / 20 GPU 小时**，余额 **6.6280 GPU 小时**。四次正式作业占 13.2187 GPU 小时，同机校准占 0.1354 GPU 小时，单卡镜像批处理微测占 64.43 秒（0.0179 GPU 小时）。四次作业均正常退出。历史双卡完整训练及整例验证用时 8,850 秒，约 4.92 GPU 小时，单列于新增预算之外。[阶段一用量](experiments/train-stats/stage1_budget.json) · [调度器记录](experiments/train-stats/baseline_summary.json) 训练开销以新作业测速更新；下一完整作业预计超过余量时停止。CPU 后处理单列墙钟耗时。

基线冻结后，按实测失败模式选一个可否证的假设，锁定原论文、实现、迁移方式、预测的误差变化和对应对照，再投入训练。短训先比较同种子、相同输入及更新数下的候选与基线；主指标及目标误差均无改善时停止该方向。完整复验要求三个配对种子主指标平均提升至少 0.5 个百分点、至少两次改善且目标误差下降。使用非循环等计算对照与等参数对照，记录训练及推理实际耗时、更新数、输入体素、推理调用次数、参数和显存。若等计算非循环模型获得相同改善，机制归因仍待证实。

冻结后的循环模型实验已锁定权重迁移、训练配对、目标误差和停止条件。协议与引用单独归档，便于回查冻结基线与下一阶段的比较口径。[循环实验协议](experiments/loop_protocol.md) · [方法与原始资料](experiments/loop_sources.md)

## 训练与复验命令

在已完成原版预处理的机器上，用以下命令从原始 CT 重新生成配对数据。独立目录 `experiments/fold0-data` 中的 plans 记录实际使用的四个归一化参数。数据指纹保留原规划来源，原比例尺和 resampling 配置沿用论文复现。[参数估计](experiments/normalization_fold.py) · [预处理](experiments/prepare_fold0.py)

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .conda/envs/primus/bin/python \
    experiments/normalization_fold.py --output experiments/score-audit/normalization.json
.conda/envs/primus/bin/python experiments/prepare_fold0.py
```

本机已生成全部 489 例，图像重处理耗时 15 分 41 秒，前景采样耗时 20 秒，数据占 21.4 GiB。13,786,695 个前景采样坐标与原流程逐项一致。训练病例 case_00000 与验证病例 case_00009 的新图像和标签均与原始 NIfTI 独立预处理的结果逐体素一致。[验收日志](experiments/fold0-data/verify.log)

在 GPU 主机的仓库根目录启动并行复验。种子 17、29、43 各用一张卡，全局 batch 2，训练 37,500 次迭代，共输入 75,000 个裁块。三者均使用仅由 391 例训练病例拟合的 CT 归一化。原 489 例归一化使用相同种子 17 和单卡作为第四个配对对照，在前三项已有预算且有空位时派发。历史双卡运行单列为论文复现参照。[归一化复算](experiments/score-audit/normalization.json) · [调度入口](experiments/schedule_baseline.py)

```bash
nnUNet_n_proc_DA=12 bash run.sh parallel --calibrate
```

调度器默认在调用者可见的 GPU 中寻找空闲卡，按物理 GPU UUID 分配。每张卡先安排一个独立作业。初次校准在显存充足的同型号空卡上，比较每卡一份与两份工作负载。所有进程完成预热后同步开始，两段各计 100 步，用总 patch 数除以共同墙钟时间。全机和每卡的有效训练吞吐均提高至少 5%，且通过显存余量检查时，才允许每卡并发两项。记录位于 `experiments/train-stats/calibration`。校准最终选择与上机测得的吞吐以该目录实际输出为准。[校准程序](experiments/calibrate_gpu.py)

三个主任务的结果位于 `experiments/train-stats/baseline-s<种子>/nnUNet_results`，配对对照默认位于 `experiments/development-stats/baseline-s17/nnUNet_results`。重启同一入口会检查完成报告与在途任务；受控训练从已有 checkpoint 恢复。各作业的实际命令、工作目录、用卡、耗时和退出状态保存在 `timing/` 和 `experiments/train-stats/scheduler/`。基线预算为 20 GPU 小时，同一张卡上的并行作业按时间并集计费，累计校准、失败及单独验证。单份报告的 `timings.device_budget` 用于核对该任务独立占用卡时的成本。

首批种子 17 和 29 的启动记录保存了实际命令、物理 GPU、训练源码、两份归一化计划和完整病例划分。本机预训练权重与微软固定提交的 LFS 摘要一致。调度汇总包含三个种子的分数、样本标准差、极差、配对对照及实际吞吐。三个折内种子的最终权重、98 例预测、计分命令和报告均已关联到冻结记录。[启动记录与源码归档](experiments/train-stats/provenance/README.md) · [汇总代码](experiments/baseline_summary.py)

受控种子固定解码器初始化，训练与验证增强分别按种子、rank 和启动时的 epoch 派生 worker 种子，并按固定轮询顺序取批。续训从恢复轮派生新 worker 流，连续训练之间作为主要配对。CPU 重放比较了两批真实训练张量、一批验证张量和完整解码器，种子 17 两次重放相同，改为 29 后结果改变。有序 worker 的 CPU 重放在队列传输前转为 NumPy，正式训练使用 PyTorch 张量传输。同步增强也通过重放，单 rank 实测平均等待 0.670 秒/patch。[重放代码](experiments/seed-check/check.py) · [有序 worker 日志](experiments/seed-check/ordered.log) · [同步增强日志](experiments/seed-check/single.log)

训练迭代与成功的 AdamW 更新分别记录。第 50 轮时两个种子均处理了 12,500 批，种子 17 的 AdamW 成功更新 12,495 次，种子 29 更新 12,496 次。用官方续训入口在单线程 CPU 上分别载入两份 checkpoint，383 个网络张量、382 组 AdamW 状态和 50 轮训练历史均与独立读取的文件一致。此项检验覆盖 CPU 恢复，正式作业在 GPU 上连续训练。混合精度训练跳过参数更新的批次仍执行模型前向和反传。上游 final checkpoint 剥离优化器，报告标明成功更新数的实测覆盖区间及其后未覆盖的迭代数。[种子 17 恢复记录](experiments/seed-check/resume-s17-latest-e50.json) · [种子 29 恢复记录](experiments/seed-check/resume-s29-latest-e50.json) · [复算脚本](experiments/check_resume.py)

折内三份整训报告均确认 37,500 次迭代。种子 29 和 43 最后一次带优化器的存盘均覆盖第 150 轮，382 个参数状态分别记录 **37,486 和 37,487 次成功更新**。种子 17 最后一个可读取的优化器状态覆盖第 149 轮（37,250 次迭代），记录 **37,238 次成功更新**；最后 250 次迭代的成功次数未知。下游等训练计算对照固定迭代数、裁块量和网络运算量，并保留各作业实际记录的成功更新次数。[种子 17 完整报告](experiments/train-stats/baseline-s17/nnUNet_results/fold0_report.json) · [种子 29 完整报告](experiments/train-stats/baseline-s29/nnUNet_results/fold0_report.json)

## 基线后处理实验

针对多余肿瘤预测，采用锁定版本 nnU-Net 的最大连通域规则。每个病例仅处理肿瘤标签 2，移除的体素归入背景，使用上游默认连通性和并列最大分量规则。与原预测逐例配对，重新计算三个区域，固定相同标注及全部 98 例。病例原有的标注及预测文件保持可用于复算。[代码](experiments/tumor_components.py) · [各病例结果](experiments/tumor-component/cases.csv) · [配置与计时](experiments/tumor-component/summary.json)

| 指标 | 原预测 | 最大肿瘤连通域 |
| --- | ---: | ---: |
| 三区域均值 | 87.30% | 87.00% |
| 肾脏及肿块 | 96.66% | 96.47% |
| 肿块 | 83.98% | 83.12% |
| 肿瘤 | 81.25% | 81.39% |
| 影像直径 ≤ 4 cm 的肿瘤（60 例） | 78.28% | 77.55% |
| 肿瘤零重叠 | 4/98 | 7/98 |

规则删除了 239,424 个肿瘤假阳性体素，也删除了 11 例中的 29,274 个真阳性体素。肿瘤 Dice 在 19 例上提高、11 例上下降。细分标签略有改善，但部分被移至背景的体素属于肿块或肾脏，三个区域的综合质量下降。单种子验证已足以排除把该规则作为默认基线后处理。

把同一规则原样应用于三个折内受控种子，各 98 例。种子 17 的三区域均值从 **87.41% 降至 87.14%**，肿瘤零重叠从 3 例增至 6 例。种子 29 从 **87.81% 降至 86.83%**，零重叠从 2 例增至 6 例。两者分别删去 168,256 和 154,938 个肿瘤假阳性体素，同时损失 28,103 和 55,704 个真阳性体素。三个模型的 `case_00137`、`case_00484` 均被这个规则从有肿瘤重叠变为零重叠。种子 43 的三区域均值也从 87.65% 降至 86.85%，删除 153,170 个肿瘤假阳性体素，同时损失 57,341 个真阳性体素。四个模型的主指标都下降，正式基线沿用原始掩码。[种子 43 逐例结果](experiments/train-stats/baseline-s43/tumor-component/cases.csv) · [种子 17 逐例结果](experiments/train-stats/baseline-s17/tumor-component/cases.csv) · [种子 29 逐例结果](experiments/train-stats/baseline-s29/tumor-component/cases.csv)

另一个候选针对 `case_00484` 的孤立误报，在预测前景的六连通分量中，剔除预测肿块体素多于预测肾实质体素的整个分量。该例的肿瘤 Dice 从 3.32% 提至 88.31%。排除提出规则的该例后，其余 97 例的三区域均值从 **88.05% 降至 78.26%**，新增的 11 例肿瘤零重叠全部来自影像直径 >7 cm 组。该规则未通过预设筛选，基线继续使用原始预测。[逐例配对结果](experiments/mass-majority/cases.csv) · [预设条件与分组结果](experiments/mass-majority/summary.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .conda/envs/primus/bin/python \
    experiments/tumor_components.py --output experiments/tumor-component
```

## 局限

三种子稳定性是在同一个公开开发集验证折上测得。98 例病例也参与了分层分析与后处理筛选；跨折泛化和独立测试性能仍待测量。

## 并行与资源

基线有 145,291,131 个可训练参数。单个 160³ 裁块执行一次前向的主矩阵与卷积运算为 2.9321 万亿 MAC。用历史完整验证日志中的 98 个真实输入形状、实际窗口步长 0.5 和 checkpoint 的三个镜像轴重建，得到 9,949 个窗口，每个窗口 8 次前向，共 **79,592 次前向、2.3337 × 10¹⁷ MAC**。逐例网格与折内预处理的数组形状一致。完整验证的墙钟还包含逐元素操作、数据搬运、导出和计分。[单裁块算量](experiments/model_cost.md) · [整折逐例工作量](experiments/score-audit/validation_workload.json)

历史双卡整例验证给两个 rank 各分配 49 例。rank 0 处理 5,546 个窗口，rank 1 处理 4,403 个窗口，最后一例掩码写完的时间相差 **475.5 秒**。单例从 16 个窗口到 612 个窗口，中位数为 80。把相同病例按窗口数从大到小分给累计窗口数较少的卡，离线重排可得到 4,975 和 4,974 个窗口。该排法的真实耗时仍待对照。当前受控方案每张卡独立完成一个种子的全部 98 例，无跨卡验证同步。[工作量复算脚本](experiments/validation_workload.py) · [原双卡验证日志](/data2/primus-baseline/reproduce-fold0.log)

```bash
.conda/envs/primus/bin/python experiments/validation_workload.py /data2/primus-baseline/fold0_report.json
```

种子 43 释放物理 GPU 1 后，用历史 final 和三个固定 160³ 验证裁块比较同一窗口 8 个镜像的分批前向。在相同的逆变换与浮点累加顺序下，每批 1、2、4、8 个镜像每秒分别处理 **4.092、4.757、4.900、4.934 个窗口**，末尾复测每批 1 个为 4.080 窗/秒。每批 8 个比两次串行测速分别快 20.6% 和 21.0%，PyTorch 峰值缓存保留量从 942 MiB 增至 2,932 MiB。每批 2、4、8 的硬标签相较串行均在三例分别翻转 5、10、4 个体素；首尾串行输出逐体素一致。三个批量均超过预定的 5% 吞吐门槛，但未满足硬标签完全一致的条件。正式评估继续采用串行镜像。该裁块测速含初始化与编译共用 64.43 秒（**0.01790 GPU 小时**），在基线 20 GPU 小时中另计；整例还需累加及导出。[原始测速及逐例差值](experiments/mirror-batch/20261202T115018519066Z.json) · [设备耗时](experiments/mirror-batch/elapsed-status.txt) · [复算代码](experiments/mirror_batch.py)

折内归一化数据在两张 RTX PRO 6000 Blackwell 上完成了同步校准，耗费 0.1354 GPU 小时。每个进程使用全局 batch 2，预热 20 步，随后两段各完成 100 次 AdamW 更新。每卡从一个作业增加到两个作业后，全机训练吞吐下降 15.14%，两卡随后分别承载独立种子。六次计时运行的平均取批等待为 0.11–0.16 ms/步。[校准报告](experiments/train-stats/calibration/20261202T051427.405709Z/account.json)

| 并行方式 | 全机训练 patch/s | 卡 0 训练 patch/s | 卡 1 训练 patch/s | 每卡作业组显存峰值（MiB） |
| --- | ---: | ---: | ---: | ---: |
| 每卡一个独立作业 | 19.96 | 9.98 | 9.98 | 12,647 |
| 每卡两个独立作业 | 16.94 | 8.47 | 8.72 | 25,649 |

种子 17 在两种排法、两张卡上的四次短训中，两段平均损失分别约为 0.701461 和 0.602764，同段极差均小于 1.2×10⁻⁷。种子 29 在两卡上的两次结果分别约为 0.591763 和 0.497116。这是同种子短程损失的复验。整折 Dice 的跨种子稳定性仍由 150 轮正式训练判定。

三个正式折内种子 17、29、43 统一用单卡，每个作业独占一张可用 GPU，独立写入对应的结果目录。两张卡均可用时并行运行两个种子。预算允许的第四个作业使用同一单卡拓扑、种子 17 和原 489 例归一化，构成归一化配对对照。历史双卡模型单列。单卡的本地及全局 batch 均为 2，双卡 DDP 的两个 rank 各取 1 个 patch。DDP 的 rank 0 和 1 分担常规与强制前景采样，受控增强与随机深度也使用 rank 派生的随机流。保持 160³ 裁块和全局 batch 时，改变卡数仍会改变送入一次更新的样本和随机掩码。[训练实现](trainers/colipri_trainer.py)

同机两张 RTX PRO 6000 Blackwell 上的历史测速使用原预处理、原取数顺序、编译及每 rank 12 个训练增强 worker，训练预热 20 步后测两段各 100 步，另测 50 步裁块验证。两段全部实际更新 AdamW。表中 allocated / reserved 为 PyTorch 训练计时区间的峰值，板卡显存为 `nvidia-smi` 的采样峰值，1 MiB = 2²⁰ 字节。[单卡原始记录](/data2/primus-baseline/benchmarks/single-default/benchmark.json) · [双卡原始记录](/data2/primus-baseline/benchmarks/ddp-default/benchmark.json)

| 实测项目 | 单卡，一个进程 | 双卡 DDP，两个进程 |
| --- | ---: | ---: |
| 全作业训练吞吐 | 9.95 patch/s | 15.83 patch/s |
| 全作业裁块验证吞吐 | 35.41 patch/s | 59.05 patch/s |
| 平均等待取批 | 0.128 ms/步 | 0.142 ms/步（取两 rank 较慢者） |
| 训练 allocated / reserved 峰值（MiB/卡） | 11,483 / 11,960 | 卡 0 为 7,094 / 7,254，卡 1 为 7,101 / 7,274 |
| 短测全程板卡显存峰值（MiB/卡） | 13,042 | 8,180 / 8,200 |
| 稳态训练板卡活跃率 | 98.2% | 95.9% / 95.2% |

单卡板卡活跃率取训练日志与预热墙钟定位的稳定时段，当地 11:09:56–11:10:34 共 38 个样本。双卡按两段计时窗口逐卡各取 25 个样本。历史双卡完整训练及验证的板卡显存采样峰值为两卡各 **8,568 MiB**，150 个轮内时间窗的活跃率为 93.12% / 93.15%（每卡 1,177 个样本）。单卡和双卡稳态 `utilization.memory` 分别为 22.2%、17.8% / 18.2%，只反映采样窗口内显存读写的时间占比，实际带宽占峰值的比例未知。[单卡采样](/data2/primus-baseline/benchmarks/single-default/gpu.csv) · [双卡采样](/data2/primus-baseline/benchmarks/ddp-default/gpu.csv) · [历史完整作业采样](/data2/primus-baseline/reproduce-gpu.csv)

四个单卡作业的显存采样峰值均为 13,538 MiB，占每卡 97,887 MiB 的 **13.83%**，轮内平均 GPU 活跃率为 97.82%–98.09%。按每卡从训练命令启动到写完最终权重计，四项各完成 75,000 个训练裁块及 15,000 个在线验证裁块，包含初始化和存盘。整例滑窗在此后开始，单独计时。[采样与计时记录](experiments/train-stats/gpu_profile.json) · [按日志复算](experiments/gpu_profile.py)

| 归一化、种子 | 训练裁块/秒 | 训练墙钟（秒） | GPU 轮内平均活跃率 | 轮内采样数 | 单卡采样显存峰值（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 折内 17 | 8.130 | 9,224.77 | 98.04% | 1,786 | 13,538 |
| 折内 29 | 8.389 | 8,939.93 | 98.09% | 1,740 | 13,538 |
| 折内 43 | 8.440 | 8,885.80 | 97.84% | 1,729 | 13,538 |
| 原归一化 17 | 8.211 | 9,134.31 | 97.82% | 1,781 | 13,538 |

种子 17 和 29 的整例滑窗、导出和区域评分分别用时 **2,875.55 秒、2,819.90 秒**。两次各处理 9,949 个窗口及 79,592 次前向，折合 3.460 和 3.528 窗/秒。验证期间板卡采样峰值均为 7,472 MiB，平均活跃率分别为 95.42% 和 94.16%。第二批折内 43 与原归一化 17 的同一验证分别耗时 2,802.96 秒、2,891.89 秒，折合 3.549 和 3.440 窗/秒。验证显存采样峰值为 7,472 和 7,470 MiB，平均活跃率为 93.88% 和 94.49%。[第二批采样与计时](experiments/train-stats/second_wave_gpu_profile.json) 从调度器记录的 GPU 释放时刻到下一任务启动，种子 29 → 种子 43 为 **8.7 秒**，种子 17 → 原归一化对照为 **14.4 秒**；CPU 原图重评与后续训练重叠。[种子 17 工作量](experiments/train-stats/baseline-s17/validation_workload.json) · [种子 29 工作量](experiments/train-stats/baseline-s29/validation_workload.json) · [设备交接记录](experiments/train-stats/scheduler/)

Nsight 的 12 步 DDP 窗口中，通信重叠率 OL 按每卡 NCCL 内核时段与其他 CUDA 内核时段的交集除以该卡 NCCL 内核时段计算。卡 0 和卡 1 的 OL 分别为 79.1%、84.3%，未被其他内核覆盖的通信分别占窗口墙钟 6.6%、3.2%。历史取批等待不足一步的 0.2%。受控种子改为有序取批，单卡并行两作业共用 24 个训练增强 worker，另各有 6 个裁块验证 worker，CPU 和存储竞争应以上线后的步时判断。没有达到校准增益门槛时每卡运行一项；双卡各运行两项时共需 48 个训练增强 worker。每项的全局 batch 固定为 2。历史 CUDA Graph 短测从 15.83 提至 16.19 patch/s，约增 2.3%，低于原定 5% 收益门槛。[Nsight 时间线](/data2/primus-baseline/benchmarks/ddp-nsys/train.sqlite) · [CUDA Graph 测量](/data2/primus-baseline/benchmarks/ddp-graphs-marked/benchmark.json)

**完整作业成本。** 历史 DDP 实测每个作业 8,850.39 秒（4.9169 GPU 小时），其中训练及存盘 6,748.11 秒，98 例滑窗和区域评分 2,102.28 秒。排程前按短测步时与整例阶段单卡串行外推，预计单卡约 13,922 秒（3.87 小时）/作业。首批实测种子 17 和 29 的单卡训练命令含整例验证分别用时 **12,103.07 秒（3.362 GPU 小时）**和 **11,762.50 秒（3.267 GPU 小时）**。第二批折内 43 和原归一化 17 用时 **11,691.03 秒（3.248 GPU 小时）**和 **12,028.54 秒（3.341 GPU 小时）**。首批 CPU 独立重评各另用 39.75 秒和 36.47 秒。下表保留启动前的排程估计，实际消耗按各次调度记录累计。[历史完整报告](/data2/primus-baseline/fold0_report.json) · [种子 17 报告](experiments/train-stats/baseline-s17/nnUNet_results/fold0_report.json) · [种子 29 报告](experiments/train-stats/baseline-s29/nnUNet_results/fold0_report.json)

| 同机两卡排法 | 3 次作业墙钟 / GPU 小时 | 4 次作业墙钟 / GPU 小时 |
| --- | ---: | ---: |
| 一作业一张卡，最多两作业并行（单卡推算） | 2+1 波，7.73 / 11.60 | 2+2 波，7.73 / 15.47 |
| 每作业占两张卡，逐个运行（历史 DDP 时长外推） | 7.38 / 14.75 | 9.83 / 19.67 |

若独立单卡作业全部串行，三次约 11.60 小时，四次约 15.47 小时。持续有两项工作且两卡同时可用时，独立单卡推算每秒完成 1.44×10⁻⁴ 个作业（0.517 个/小时），双卡 DDP 按历史耗时折算为 1.13×10⁻⁴（0.407 个/小时）。三次作业最后一波只有一个种子，四次作业的第二波可在另一张卡完成原归一化对照。本次实际完成两波 2+2 作业，从第一次启动到最后一项 CPU 计分和报告结束共 **24,187.69 秒（6.719 小时）**，吞吐 **0.5953 个完整作业/小时**（1.65 × 10⁻⁴ 个/秒）。四个作业的物理 GPU 用时按同卡时间并集计为 13.2187 GPU 小时。两批在两个设备上独立运行，最后的 CPU 重评与已释放 GPU 上的后续作业重叠。[四项作业与实测吞吐](experiments/train-stats/baseline_summary.json)
