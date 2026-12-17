# 投稿补实验清账

各项以落盘的 JSON 为准。未完成项不参与结论。

## 0 · MSD Lung 原始验分

[原始汇总](com-loop-p02/LUNG_RRT_FETCH_BENCHMARK.json) 已同步。RRT-SVD 完成 37,500 个迭代，37,485 次参数更新，AMP 跳过 15 次。13 例原生网格 8 视图 Dice 72.87%，NSD 76.58%，1 例 TP=0。同机 H6 为 74.01%，S0 为 73.98%。RRT−H6 的 Dice 差 −1.14 pp，配对 95% CI [−5.94, +2.04]。

## A · 逐块重算与 AdamW

[四臂测量](com-loop-p01c/RECOMPUTE_ON_EFFICIENCY_BENCHMARK.json) 已同步。4090s GPU 3 独占，160³ B2 BF16 eager，逐编码块非重入重算，预热 6 步后测量 40 步。

| 模型 | 静态 MiB | 前向结束活跃增量 MiB | 峰值 allocated MiB | 步时 P50 ms |
|---|---:|---:|---:|---:|
| S0 | 1665 | 1794 | 3956 | 665.43 |
| SVD-LLM | 1122 | 1794 | 3310 | 644.03 |
| Naive H6 | 1122 | 2272 | 3846 | 759.89 |
| H6_D0 | 1122 | 2272 | 3750 | 667.26 |

前向增量含保留激活、输出及损失。SVD-LLM 峰值最低且步时最短。D0 相对 Naive H6 降低峰值 96 MiB，节省约 93 ms。

## B · 2D CLIP 同协议

[三臂结果、曲线与配对区间](com-loop-p15c/P1_5C_CLIP_MATCHED_PROTOCOL_BENCHMARK.json) 已同步。三条曲线各 500 步，外围参数逐项保持不变。SVD 和剪枝无 REPAIR，因此各冻结 15,313,920 个参数。SharedCov 冻结 15,316,992 个。下表为 500 步百分数。

| 模型 | CIFAR Top-1 | Flickr 图到文 R@10 | 文到图 R@10 |
|---|---:|---:|---:|
| CoM-Fold | 48.89 | 81.40 | 72.38 |
| SVD-LLM | 62.23 | 96.30 | 87.30 |
| NonLoop 剪枝 | 34.53 | 66.70 | 57.68 |
| SharedCov | 33.47 | 65.90 | 57.80 |

CoM−SVD 的 Top-1 差为 −13.34 pp，95% CI [−14.26, −12.41]。CoM−SharedCov 为 +15.42 pp，95% CI [+14.51, +16.34]。对比采用同一多域训练流的 CoM 归档特征，Flickr 每张图的 5 条字幕同簇抽样，固定检索库。

## C · Concertina 同调度对照

[500 步记录](com-loop-p01c/defusal/Concertina/stage_b.json) 采用和原实验相同的 2,000 视图，96,762,696 参数、r=64。24 例监控池化余弦起点 0.84917，终点 0.96362，原调度终点 0.81295。新协议的损失和两组梯度共 500 步均有限。监控集用于诊断，最终比较用 500 步下游成绩。

[三种子 Nodule](com-loop-p01c/defusal/Concertina/nodule_scored.json) 的 AUROC 为 90.77%，AUPRC 为 75.64%。H6 为 91.28% / 77.48%。H6−Concertina 分别为 +0.52 pp [−0.65, +1.76] 和 +1.84 pp [−0.58, +4.27]。未获得 H6 显著胜出的证据。

## E · H6 损失消融

[NoTangent 三种子 Nodule](com-loop-p01c/defusal/NoTangent/nodule_scored.json) AUROC 为 90.82%，AUPRC 为 76.45%。H6 减 NoTangent 的配对差分别为 +0.47 pp [−0.61, +1.66] 和 +1.03 pp [−1.66, +3.67]，两项区间均跨零。[CosOnly 三种子 Nodule](com-loop-p01c/defusal/CosOnly/nodule_scored.json) 的 AUROC、AUPRC 分别为 90.96% 和 76.15%。H6 减 CosOnly 为 +0.33 pp [−0.40, +1.08] 和 +1.33 pp [−1.06, +3.58]。原固定阈值 ACC 反而是 CosOnly 高，84.09% 对 81.18%，H6 减 CosOnly 为 −2.90 pp [−4.41, −1.51]。[C/E 队列](com-loop-p01c/defusal/ct_queue.json) 在 A6000s GPU 1 的全量报告生成结束、全局锁释放并满足独占与双分区空间门槛后运行。

## D · Uni3D-L 扩展集

[CPU 测试](com-loop-uni3d/defusal/uni_cpu.json) 已核对两种 ScanObjectNN 划分、46,205 个 Objaverse-LVIS 条目和等参 SVD 的前反向。4090s GPU 3 上两项损失消融的三种子 Nodule 已完成。Uni3D-L 已接棒，正在编码 PB_T50_RS 训练样本。完整 LVIS、SVD 和迁移成绩待汇总。

## F · CT-RATE 报告病理一致性

[RadBERT 结果](com-loop-scale/NNF_RRG_N256_STD_CLINICAL_RESCORE.json) 已同步。使用 [CT-CLIP 官方 18 类分类器](https://github.com/ibrahimethemhamamci/CT-CLIP/tree/main/text_classifier) 和 [官方权重](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/tree/main/models)，对 256 名患者的 768 份生成报告及对应参考报告分别提取病理标签。分类阈值 0.5。

| 模型 | micro F1 | macro F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| Official | 50.10% | 45.18% | 375 | 244 | 503 |
| CoM | 52.57% | 46.61% | 388 | 210 | 490 |
| RRT | 47.35% | 41.90% | 335 | 202 | 543 |

CoM−Official 的 micro F1 差 +2.47 pp，配对 95% CI [−0.58, +5.50]。CoM−RRT 为 +5.22 pp，95% CI [+1.82, +8.61]。同一队列包含选步用的前 64 例。512 token 上限截断了 35 份参考和 7/8/8 份预测。结果反映自动抽取的一致性，临床正确性仍需专家判读。

[Q1a 独立复评](com-loop-scale/NNF_RRG_FULL_RADBERT_AND_SHAREDCOV_BENCHMARK.json) 从 256 名患者中排除 64 名选步患者。剩余 192 名患者的 micro F1 分别为 CoM 51.09%、RRT 46.17%、Official 49.12%。10,000 次患者配对重采样后，CoM−RRT 为 +4.92 pp [1.05, 8.93]，CoM−Official 为 +1.97 pp [−1.54, 5.47]。全量报告生成仍在进行。[Q1b 已排队](com-loop-scale/q1/q1b_queue.json)，由进程 2353092 等待 Q1a 和 Q2 完成。SharedCov 使用相同的 658 人训练流，固定第 1,500 步，主分析为独立 192 例。

## 新增分割和迁移对照

- 3090 GPU 0 按 SharedCov、SVD-LLM-3D 顺序执行 Hepatic Fold-0。原生 150 轮，每轮 250 步，批量 2，61 例八视图评测。4 个训练进程和 2 个验证进程按原 12/6 条逻辑流的顺序读取。[第 1 步](com-loop-p02/hep0/SharedCov_6x2_step1.json) 和 [第 20 步检查点](com-loop-p02/hep0/SharedCov_6x2_step20.json) 已对齐 S0、H6 的训练流、验证流和解码器。后者对应预热后 20 个迭代。[逐步曲线](com-loop-p02/hep0/Hepatic_f0_SharedCov_6x2_s17_curve.json) 按轮同步。[第 15 轮](com-loop-p02/hep0/SharedCov_6x2_epoch15.json) 的验证伪 Dice 为 0.55457。
- 3090 GPU 1 已完成 [ViT-L/14 的 50,000 个教师视图](com-loop-p15c/l14/prepared.json)。四个学生固定前后各两层和投影，按同一图像流训练，分别评测初值和 500 步终点。ViT-B/16 与 ViT-L/14 同时改变深度、宽度、切块和预训练权重，跨模型结果无法单独识别深度效应。
- Q3a 在 CLIP 四臂结束后复用相同的图像顺序和教师缓存，先补 RRT-SVD，再补 SVD 快因子冻结外围对照。
- [Q3b 实测参数](com-loop-stagec/q3b/cpu_q3b.json) 为两臂各 97,875,675，包含相同分割头。GPU 1 在 Q3a 后运行 SVD 官方 Step-0 原生 WD，单参数组 0.05，锚定参数为 0。GPU 0 在前两臂后运行 RRT，全程锚定 6,331,392 个因子参数。两臂各用 3 个实际训练加载进程。
- [1C 清理](distill-scaling/EXP_Q_1C_BOUNDARY.json) 后 4090s 保留 2,373 例公开非 CT-RATE CT，另有 24 例留出。旧 1,596 池及其校准分别含 49 和 3 例 CT-RATE，旧权重只作历史参照。4090s 只使用 GPU 3。

## 范围与限制

原 2D 全解冻实验的剪枝基线为 CIFAR Top-1 49.46%、Flickr 图到文 R@10 88.90%。统一冻结和学习率后结论改变，原结果与同协议结果应分别列出。原有 2D、3D 及 Concertina 成绩均保留。

在三台机器的项目数据目录未发现 RAD-ChestCT。[Duke 的 Zenodo 官方页面](https://zenodo.org/records/6406114)要求访问申请，未使用该外院队列。CT-RATE 上的改善不能直接外推到跨院泛化。
