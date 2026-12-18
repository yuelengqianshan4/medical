# 实验总台账　2026-12-08 至 2026-12-18

**结论取决于任务、压缩率与更新范围。** H6 的 COLIPRI 编码器由 144,085,536 压到 96,670,080 参数。在 CT-RATE 全量 3,039 卷上，H6 与原版的 ZS18 分别为 80.50 和 80.75，双向检索 R@10 分别为 53.44 / 54.42 与 56.24 / 55.22。SVD-LLM 全参版、SharVeT 的冻结检索也高于 H6。Nodule 三种子 AUROC 则为 H6 91.28、SVD 全参版 90.48、SharVeT 77.35。详见 §2.5–2.7。

- **分割**　Hepatic 两折等权前景 Dice 比 S0 高 .306 pp。KiTS 两折均低于 S0。Lung seed 17 高 .705 pp，三种子均值低 1.949 pp。病例重抽不能吸收训练种子和硬件的差异。见 §4。
- **生成与多模态**　40L 报告生成在排除选步患者后，CoM 对原版的 RadBERT micro F1 区间跨零。2D 分类优势不保证图文检索优势。Uni3D-L 的几何、彩色长尾及监督迁移应分别读表。见 §6–8。
- **语言模型**　Qwen3-4B Stage 2 的 J-G 相对 A-G 降低 C4 和 FineWeb KL 及 WT2 PPL。Base-7 差 −.64 pp，95% CI [−1.41,+.12]，未检出显著差异，不能据此宣称统计等效。见 §9。

## 范围与读表方式

主表共 **876 条编号记录**，按 67 个实验目的归组，引用 444 个本地 JSON、168 个源码文件。每行对应模型或策略、阶段与切片的一个观察，也包括明确标出的中止和待封盘行。复用参照、同一权重的多个出口及端点均可出现多次，行数不能换算成独立训练次数。另列历史曲线 200 条，不重复计入。

每行的**目的索引**指向「实验目的 / 验证假设」及原始设计或专项记录。先读所在小节的公共配方，再应用该行差异。技术路线的目的来自该组设计，旧运行若只有实现与结果，单列来源缺口。路径均从项目根目录起算，源码冒号后是当前本地副本的行号。数据文件列在表旁或行内。版本冲突时，已执行的训练/评测回执优先于启动默认值，默认值优先于计划值。只有代码与设计材料而没有终评时保留空项。

识别同一实验时合看模态、数据折、学生起点、可训集合、更新日程、评测视图和 seed。除另注外，B 为每次更新的样本数，微批×累积另列。WD 为权重衰减，clip 为梯度范数上限，REPAIR 为逐通道统计校正。总参数、部署参数、解冻后可训量与一次成功更新的元素数是不同口径。Step 0 只评测，更新次数为 0。纯评测沿用相应检查点的训练配方，没有新的优化器。

AUROC、AP、准确率、R@K、Dice、NSD、F1 等以百分数表示，差值 pp 为百分点。余弦、loss、KL、PPL、NMSE、参数与耗时保持各表单位。CI 默认 95%。横线表示此项不适用或源文件未报告，数值 0 单独保留。百分数按原精度计算后显示，差值可能和表中已舍入值相差末位。

| 正文 | ID 范围 | 编号条数 |
| --- | --- | --- |
| [§1　探索基线](#sec-1) | E001–E176 | 176 |
| [§2　COLIPRI 转换与 CT-RATE / Nodule](#sec-2) | C001–C097 | 97 |
| [§3　缩放与机制](#sec-3) | P001–P069 | 69 |
| [§4　原生分割](#sec-4) | S001–S058 | 58 |
| [§5　KV、速度与显存](#sec-5) | K001–K075 | 75 |
| [§6　nnFoundationViT 与报告生成](#sec-6) | N001–N057 | 57 |
| [§7　CLIP](#sec-7) | V001–V252 | 252 |
| [§8　Uni3D-L](#sec-8) | U001–U042 | 42 |
| [§9　Qwen3-4B](#sec-9) | L001–L050 | 50 |

**未封盘快照**　Q9 的独立终点 17/30。Q13b–Q15b 有 CPU 分解或任务清单，GPU 结果待回执。Q17 Part B 已记录 P-G 第 875 步，时间 `2026-12-18T18:14:40.732370+00:00`。进度仅据本地队列和端点，不能由最近一次日志推断远端实时状态。

## 时间线

以下为本地代表文件的留档日，按 America/Los_Angeles 记录。同步或覆盖会改变文件时间，不能拿留档时刻推算训练时长。跨日任务按主文中的阶段、恢复点和终评归并。

| 本地日期 | 代表工作 | 一份原始记录 |
| --- | --- | --- |
| 2026-12-08 | 基础设施与冻结模型，SymBasis、FocusLoop 零步门槛 | `outputs/engineer/stage0_symbasis.json` |
| 2026-12-09 | PhaseODE / AMR，KiTS 短程训练和 E0、E1 | `outputs/engineer/stage1_arm1_phaseode.json` |
| 2026-12-10 | 文本探针、S1c、锚定重跑、无桥与门控 | `outputs/engineer/STAGE3_S1c_eval.json` |
| 2026-12-11 | 跨器官探索、长训路由、成对无标签对齐和迁移复核 | `outputs/engineer/stage3-reaudit/StageI_v3_pair.json` |
| 2026-12-12 | 早期 CoM、划分复核、清洁转换与原生分割 | `outputs/engineer/com-loop-clean/stage_b_clean_telemetry.json` |
| 2026-12-13 | 整卷对照、KV 系列、等预算 Phase A、2D 混合域 | `outputs/engineer/com-loop-p15/P1_5B_MULTIDOMAIN_CLIP_BENCHMARK.json` |
| 2026-12-14 | 独立计时、第二折、调度对照和步数缩放 | `outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json` |
| 2026-12-15 | 全量主表、外部 3D 基线、Uni3D-L、可训范围对照 | `outputs/engineer/com-loop-p01c/CTRATE_FULL3039_MAINTABLE_BENCHMARK.json` |
| 2026-12-16 | 同调度及损失消融、重算与编译、官方 LoRA、Q6 | `outputs/engineer/com-loop-b2026/CONCERTINA_3D_MATCHED_SCHEDULE_BENCHMARK.json` |
| 2026-12-17 | 跨深度、中心、秩与种子对照，点云彩色校准、Qwen3 阶段训练 | `outputs/engineer/com-loop-p15c/CLIP_VITH14_32L_BENCHMARK.json` |
| 2026-12-18 | H/14 扫描与冻结边界，Qwen3 长程配对和 Q17，点云后续快照 | `outputs/engineer/com-loop-p15c/CLIP_BOUNDARY_VS_RANK_DECONFOUND_BENCHMARK.json` |

## 核对发现与适用边界

| 所在节 | 核对结果 | 解释或采用口径 |
| --- | --- | --- |
| §1.2、§1.5 | S1c 对齐默认微批 8，实际为 4，旧转换与 Lung 10/13、Hepatic 45/61 验证患者交叉。 | 更新批量仍为 16。旧转换单列，跨器官归因使用 clean 转换。 |
| §2.4–2.6 | Concertina 默认臂在第 500 步才升到峰值。同调度又调整冻结集合。历史 LP 的 CRM/H6 分别只收敛 77/105、70/105。 | 不把两臂差额全归为调度。收敛 LP 和旧 LP 分列。first 和旧版 1,564 有 2 份 Findings 文本不同。 |
| §3、§7.3 | 1,596 池含 49 份 CT-RATE train_fixed。Q6 与 Q14a 的 seed 17 复用校准样本做修复，29/43 另抽。 | 无验证集训练与无同源训练不能混用。多种子离散度也包含校准、修复与排列变化。 |
| §4 | Q7 稿件 97,876,540，归因回执 97,875,675，相差 865。Hepatic SharedCov 第 45 轮首次检出训练流不一致。 | 采用终评实际参数。该组只报告病例配对，不能当作全程逐批相同的单变量试验。 |
| §5、§6 | D0 代数等价未保证所有嵌入逐位相同。Q1 的总表设备字段未概括 Q1b。 | 分别检查误差、指标和实际后端。计时沿用同一设备、精度、更新与重算方式。 |
| §7.3 | L/14 同为 179,001,344 部署参数，End4 可训 126,955,520，End0 可训 177,340,416。 | 把额外低秩预算与解冻覆盖同时列入，纯位置比较读 Mid 对 End。 |
| §9.2 | Q17 P-G 从 128 恢复，19 步重放不是逐位复现。 | 数据量与 LR 续接，梯度和损失偏移单列，最终端点留空。 |
| §6.1、§9.1 | 40L 本地回执只给出了 576 个中段一维向量的张量数。J-WF 只有适配总额与求解规则。 | 列出可核实的矩阵元素数、分配规则和代码位置，不将张量数当作标量数，不填造逐投影秩。 |
| 附录 A | 历史曲线审计把 6 条 Nodule B2 轨迹按 500 步检查。 | 实际为 300 步端点。保留历史判定、来源和真实预算。 |

## 实验目的 / 验证假设

索引按问题分组。同一设计覆盖的臂在对应表中列明干预变量。在跑项只写预定比较。设计稿和事后核验短报分别按其原文件名列出。

| 索引 | 对应行 | 实验目的 / 验证假设 | 原始设计、规格或专项记录 |
| --- | --- | --- | --- |
| <a id="goal-i0"></a>**I0** | E001–E002 | 核验预训练基线、整卷评测与黑盒硬件吞吐边界，确定后续试验可承受的批量。 | `notes/GPU_INFRA_SPEC.md` |
| <a id="goal-e0"></a>**E0** | E003–E006 | 零步权重对齐、ODE 与稀疏细化能否在有监督投入前通过保真或病灶覆盖门槛？ | `notes/STAGE0_SPEC.md:9-55`、`notes/V3_EXECUTION_SPEC.md:25-55` |
| <a id="goal-e1"></a>**E1** | E007–E013 | 同裁块数比较完整、浅层、分期递推和自适应网格模型。 | `notes/STAGE1_FULL_TEST_SPEC.md:20-73` |
| <a id="goal-e2z"></a>**E2z** | E014–E020 | 多出口在同病人折上是否保留视觉语言表示和临床线性可读性？ | `notes/STAGE2_SPEC.md:7-46`、`notes/STAGE3_VERIFY_SPEC.md` |
| <a id="goal-e2s"></a>**E2s** | E021–E034 | 控制浅网、对齐、相变桥、冻结和循环展开，查清 S1c 的比较基础。 | `notes/STAGE2_SPEC.md`、`notes/STAGE3_VERIFY_SPEC.md`、`.aris/workbench/outputs/engineer/ADVERSARIAL_AUDIT_R1.md` |
| <a id="goal-e3"></a>**E3** | E035–E055 | 固定锚权重、浅网初始化和数据流后检验循环增益，分别评估跳窗的速度与安全。 | `notes/ADVERSARIAL_AUDIT_SYNTHESIS.md`、`notes/STAGE3_CONCURRENT_MASTER_SPEC.md:33-95`、`notes/STAGE3_ITER2_WAVE3_SPEC.md:11-83` |
| <a id="goal-org"></a>**ORG** | E056–E085 | 跨器官小样本稳定性和头部学习速度是否限制迁移？保留各代协议的独立结果。 | `notes/STAGE3_CONCURRENT_MASTER_SPEC.md`、`notes/STAGE3_ITER2_WAVE3_SPEC.md`、`.aris/workbench/outputs/engineer/ORGAN_HALO_ANNEAL_FIX.md`、`.aris/workbench/outputs/writer/ORGAN_V3_STRUCTURAL_DIAGNOSIS.md`、`.aris/workbench/outputs/engineer/ORGAN_V4_5X_DECODER_LR_LAUNCH.md` |
| <a id="goal-w3"></a>**W3** | E086–E109 | 用同检查点的固定深度、跳窗和随机同预算路由检验效率归因。 | `notes/STAGE3_ITER2_WAVE3_SPEC.md`、`notes/STAGE3_REAUDIT_DECISIVE_SPEC.md` |
| <a id="goal-wcl"></a>**WCL** | E110–E151 | 补测非分割任务，比较无监督表示、冻结线性探针及有监督微调。 | `notes/ENGINEER_CLASSIFY_BRIEF.md`、`notes/STAGE3_REAUDIT_DECISIVE_SPEC.md` |
| <a id="goal-old"></a>**OLD** | E152–E176 | 初版折叠保真度和冻核控制如何？转换名单与下游验证折是否相交？ | `notes/COM_LOOP_PHASE1_EXECUTION_SPEC.md`、`.aris/workbench/outputs/engineer/COM_LOOP_PHASE1_R2_RESULTS.md`、`notes/COM_LOOP_CLEAN_ZERO_OVERLAP_SPEC.md:4-9` |
| <a id="goal-c-a"></a>**C-A** | C001–C006 | 同一留出集下，6×2 和 4×3 的折叠起点及冻核/解冻后的保真度差多少？消除下游划分交叉。 | `notes/COM_LOOP_PHASE1_EXECUTION_SPEC.md`、`notes/COM_LOOP_CLEAN_ZERO_OVERLAP_SPEC.md`、`.aris/workbench/outputs/writer/COM_LOOP_STAGE_A_CODE_AUDIT.md` |
| <a id="goal-c-p"></a>**C-P** | C007–C015 | 同预算下，输入二阶矩、因子共享方式和保留深度各能解释多少收益？ | `notes/P0_1_EQUAL_BUDGET_BASELINES_SPEC.md`、`notes/COM_LOOP_4090_SINGLE_GPU3_EXT_SPEC.md` |
| <a id="goal-p1c"></a>**P1c** | C016–C019 | 区分全量学习率、修复和长程调度对 P0-1 排序的贡献，引入同预算非循环白化低秩。 | `notes/QUEUE_3090_4090S_REFILL_SPEC.md`、`notes/P0_1_EQUAL_BUDGET_BASELINES_SPEC.md` |
| <a id="goal-csvd"></a>**CSVD** | C020–C021 | 分离白化起点、冻结基座 LoRA 恢复和全参优化上限。 | `notes/STRATEGIC_AUDIT_ASTRA_WRITER.md`、`.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:282` Q10 |
| <a id="goal-b26"></a>**B26** | C022–C023 | 固定视图预算下，直接层拷贝循环与聚类共享各能恢复多少迁移能力？ | `notes/NEW_BASELINES_2026_SPEC.md`、`.aris/workbench/outputs/engineer/B2026_QUEUE_LAUNCH.md` |
| <a id="goal-con"></a>**CON** | C024–C025 | 比较相邻锚点折叠及输入门控，换成两组日程后是否仍有差异？ | `.aris/workbench/outputs/writer/CONCERTINA_2611_18113_THEORY_DISSECTION.md`、`.aris/workbench/outputs/writer/CONCLUSION_THREAT_AUDIT.md` |
| <a id="goal-loss"></a>**LOSS** | C026–C027 | 去切向项、再去关系及局部项，检验 Stage B 哪些成分支持迁移。 | `.aris/workbench/outputs/writer/CONCLUSION_THREAT_AUDIT.md` |
| <a id="goal-ct1"></a>**CT1** | C028–C050 | 比较同一冻结视觉编码器的零样本、线性可读性和双向匹配，检查优化未收敛造成的偏差。 | `notes/STAGE3_REAUDIT_DECISIVE_SPEC.md`、`notes/P0_1_EQUAL_BUDGET_BASELINES_SPEC.md` |
| <a id="goal-ctf"></a>**CTF** | C051–C072 | 多重建、去头颅及配对重建切分下，主表排序和检索差异能否复现？ | `notes/MASTER_DOWNLOAD_AND_3SERVER_SCHEDULE.md`、`.aris/workbench/outputs/engineer/ENGINEER_FINAL_VERIFICATION.md`、`.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:282` Q10 |
| <a id="goal-nod"></a>**NOD** | C073–C097 | 检验冻结检索之外，小样本二分类微调是否保留排序及高特异性敏感度。 | `notes/COM_LOOP_3SERVER_CLUSTER_SPEC.md`、`notes/COM_LOOP_4090_SINGLE_GPU3_EXT_SPEC.md`、`notes/P0_1_EQUAL_BUDGET_BASELINES_SPEC.md` |
| <a id="goal-p8"></a>**P8** | P001–P020 | 区分循环使用原 2,000 视图和扩大多域池后的长程趋势。 | `notes/A6000S_48H_SCALING_AND_RRG_SPEC.md`、`notes/DISTILL_SCALING_FINAL_SPEC.md`、`notes/STRATEGIC_AUDIT_ASTRA_WRITER.md` |
| <a id="goal-q4"></a>**Q4** | P021–P024 | 固定视图数、关系库及日程后，增加外部数据能否重现扩大池的收益？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:176` Q4 |
| <a id="goal-p0"></a>**P0** | P025–P040 | 在多档压缩率比较静态折叠后 token 与全局表示的恢复程度。 | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:251` Q8、`.aris/workbench/outputs/engineer/ENGINEER_FINAL_VERIFICATION.md` |
| <a id="goal-q6"></a>**Q6** | P041–P046 | 校准样本与顺序改变后，CoM 对 SharedCov 的差异能否复现？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:216` Q6 |
| <a id="goal-q8"></a>**Q8** | P047–P059 | 四档压缩率下，固定 500 步能否改变起点的精度排序？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:251` Q8 |
| <a id="goal-q12"></a>**Q12** | P060–P069 | 固定 SharedCov 适配器，只重解中心，显式分离局部能量中的中心与子空间，并检查 k8 的实测收益。 | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:352` Q12 |
| <a id="goal-seg"></a>**SEG** | S001–S026 | 固定官方训练设置和折内无重叠转换，比较压缩、冻结、去记忆与原版的分割收益和代价。 | `notes/COM_LOOP_STAGEC_NATIVE_PAPER_SPEC.md:27-40`、`notes/COM_LOOP_CLEAN_ZERO_OVERLAP_SPEC.md:43-52`、`notes/COM_LOOP_NEXT_QUEUE_3090_A6000_SPEC.md`、`notes/COM_LOOP_4090_SINGLE_GPU3_EXT_SPEC.md` |
| <a id="goal-q3b"></a>**Q3b** | S027–S031 | 同原生 WD 的非循环分解、锚定 RRT 与不同协方差能否重现肝脏差异？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:151` Q3、`.aris/workbench/outputs/writer/CONCLUSION_THREAT_AUDIT.md` |
| <a id="goal-q7"></a>**Q7** | S032–S038 | KiTS 中去掉初始化锚定与替换协方差各有多大影响？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:232` Q7 |
| <a id="goal-sf"></a>**SF** | S039–S052 | 不同 Fold 及直接竞争者下，效果是否随划分改变？ | `notes/P0_1_EQUAL_BUDGET_BASELINES_SPEC.md`、`notes/QUEUE_3090_4090S_REFILL_SPEC.md` |
| <a id="goal-ls"></a>**LS** | S053–S058 | 同一固定 13 人验证集换训练种子，Lung 的方向是否保持？ | `notes/COM_LOOP_NEXT_QUEUE_3090_A6000_SPEC.md` |
| <a id="goal-k1"></a>**K1** | K001–K014 | 检查跨圈与同圈空间冗余，区分低秩分支开销和注意力开销。 | `notes/COM_LOOP_KV_EXPLORATION_SPEC.md`、`.aris/workbench/outputs/engineer/KV_LOOP_R1_DIAGNOSTICS_AND_IDEAS.md`、`.aris/workbench/outputs/engineer/KV_LOOP_R2_CRITIQUE_AND_PILOT_PLAN.md` |
| <a id="goal-k2"></a>**K2** | K015–K026 | 瞬时合成能否抵消因子开销？增加压缩覆盖层数是否损害 24 例的尾部质量？ | `.aris/workbench/outputs/engineer/KV_LOOP_R3_PILOT2_DESIGN.md` |
| <a id="goal-k2b"></a>**K2B** | K027–K029 | 零步近似过关后，同一 clean 起点训练能否保持真实分类与检索？ | `.aris/workbench/outputs/engineer/KV_LOOP_R3_PILOT2_DESIGN.md`、`.aris/workbench/outputs/writer/KV_LOOP_R4_ZERO_DROP_PIVOT.md` |
| <a id="goal-k4"></a>**K4** | K030–K036 | 代数等价能否保证逐位等价？最小白化尾误差与局部关系蒸馏能否不掉点？ | `.aris/workbench/outputs/engineer/KV_LOOP_R4_CRITIQUE_AND_R4_PREP.md`、`.aris/workbench/outputs/writer/KV_LOOP_R4_ZERO_DROP_PIVOT.md` |
| <a id="goal-perf"></a>**PERF** | K037–K062 | 相同硬件与精度下，瞬态合成和非循环分解的实测吞吐与峰值有何差距？ | `notes/STRATEGIC_AUDIT_ASTRA_WRITER.md`、`.aris/workbench/outputs/writer/CONCLUSION_THREAT_AUDIT.md`、`.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:134` Q2 |
| <a id="goal-q2"></a>**Q2** | K063–K075 | 逐块重算并把记忆移入重算区后，显存结论是否保留？编译结果能否跨进程重复？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:134` Q2、`.aris/workbench/outputs/writer/CONCLUSION_THREAT_AUDIT.md` |
| <a id="goal-n0"></a>**N0** | N001–N008 | 同流扩大到 40 层后，折叠能否保留 token、池化表示和原报告头可读性？延长蒸馏是否持续有益？ | `notes/A6000S_48H_SCALING_AND_RRG_SPEC.md` |
| <a id="goal-nr"></a>**NR** | N009–N033 | 早期样本的报告指标能否在完整检查队列及剔除选步患者后保持？ | `notes/A6000S_48H_SCALING_AND_RRG_SPEC.md`、`.aris/workbench/outputs/writer/CONCLUSION_THREAT_AUDIT.md`、`.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:103` Q1 |
| <a id="goal-q1"></a>**Q1** | N034–N057 | 用同一抽取器重评所有报告。固定第 1,500 步，只换协方差，观察优势能否在去选步的 192 人中维持。 | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:103` Q1、`.aris/workbench/outputs/writer/CONCLUSION_THREAT_AUDIT.md` |
| <a id="goal-d2"></a>**D2** | V001–V007 | 第二视觉骨干的谱与静态折叠是否迁移？等物理参数、真实循环后，保真度能否预测自然图像零样本正确率？ | `notes/COM_LOOP_3SERVER_CLUSTER_SPEC.md`、`.aris/workbench/outputs/engineer/MOAT_D2_FAIR_V2_REPORT.md` |
| <a id="goal-v5"></a>**V5** | V008–V017 | 纯图像蒸馏能否从免训练折叠恢复分类和跨域检索？ | `notes/MASTER_DOWNLOAD_AND_3SERVER_SCHEDULE.md` |
| <a id="goal-v5b"></a>**V5b** | V018–V030 | 混合域与单域结果对照。 | 无独立设计文档（仅源码/结果留底） |
| <a id="goal-v5c"></a>**V5c** | V031–V035 | 同图片流下的白化低秩、剪枝及加大学习率的 RRT 能否追平折叠？ | `notes/QUEUE_3090_4090S_REFILL_SPEC.md` |
| <a id="goal-vm"></a>**VM** | V036–V043 | 冻结外围并统一解冻时点后，B/16 的方法排序是否改变？ | `.aris/workbench/outputs/writer/CONCLUSION_THREAT_AUDIT.md` |
| <a id="goal-q3a"></a>**Q3a** | V044–V056 | 24 层能否恢复图文迁移，差距多大程度取决于因子的更新速度？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:151` Q3 |
| <a id="goal-q11"></a>**Q11** | V057–V067 | 扩至 32 层，沿用 24 层协议，检验更深视觉塔上的分类与检索。 | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:313` Q11 |
| <a id="goal-q10a"></a>**Q10a** | V068–V082 | 在 B/L 使用原配方 LoRA 后，分类和检索优劣是否一致？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:282` Q10 |
| <a id="goal-q13a"></a>**Q13a** | V083–V094 | 物理子空间不变时只重算中心，能解释多少局部误差和任务差距？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:382` Q13 |
| <a id="goal-q14a"></a>**Q14a** | V095–V100 | 改变估矩、修复抽样和蒸馏次序后，24 层结果的方向能否保持？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:402` Q14 |
| <a id="goal-q15a"></a>**Q15a** | V101–V132 | 24 层在何种压缩率下发生共享与分解的排序反转？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:424` Q15 |
| <a id="goal-q16"></a>**Q16** | V133–V188 | 32 层的压缩率交叉点、最优中心和三种子误差是否重复 24 层现象？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:449` Q16 |
| <a id="goal-q18"></a>**Q18** | V189–V252 | 固定部署总量，比较保留边界、保护中层和改投到低秩分支的效果。 | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:502` Q18 |
| <a id="goal-u0"></a>**U0** | U001–U011 | 验证非医学 3D 编码器压缩，补测真实扫描扰动和彩色长尾识别及非循环对照。 | `.aris/workbench/outputs/engineer/ENGINEER_FINAL_VERIFICATION.md:21`、`.aris/workbench/outputs/writer/CONCLUSION_THREAT_AUDIT.md:9-23` |
| <a id="goal-q10b"></a>**Q10b** | U012–U013 | 锁定基座只调低秩支路后，逐层分解的下游优势是否保留？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:282` Q10 |
| <a id="goal-q5"></a>**Q5** | U014–U021 | 彩色点云估矩和蒸馏能否恢复 LVIS 性能，几何任务付出多少代价？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:197` Q5 |
| <a id="goal-q9"></a>**Q9** | U022–U039 | 单轮迁移结论经 50 轮增强微调后是否保持？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:267` Q9 |
| <a id="goal-q13b"></a>**Q13b** | U040 | 跨模态检验最优中心的贡献。 | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:382` Q13 |
| <a id="goal-q14b"></a>**Q14b** | U041 | 校准与蒸馏次序改变后排序是否稳健？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:402` Q14 |
| <a id="goal-q15b"></a>**Q15b** | U042 | 随压缩率增加，点云共享与非循环低秩分解何处交叉？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:424` Q15 |
| <a id="goal-l0"></a>**L0** | L002–L027 | 在相同物理预算下分离锚点、白化子空间、门控、秩分配和层位置对未训练分布误差的影响。 | `.aris/workbench/outputs/llm_qwen3_plan/QWEN3_4B_COMFOLD_VS_CONCERTINA_PLAN.md` |
| <a id="goal-q17a"></a>**Q17a** | L001，L048 | 共享均值矩的门控起点及固定子空间的误差，能否解释异矩收益？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:477` Q17 |
| <a id="goal-l1a"></a>**L1a** | L028–L029 | 在短预算的同门控对照中，J-G 对 A-G 的起点收益能否保留？ | `.aris/workbench/outputs/llm_qwen3_plan/QWEN3_4B_COMFOLD_VS_CONCERTINA_PLAN.md` |
| <a id="goal-l1b"></a>**L1b** | L030–L037 | 去门、均分秩和移位能否解释短程改善？ | `.aris/workbench/outputs/llm_qwen3_plan/QWEN3_4B_COMFOLD_VS_CONCERTINA_PLAN.md` |
| <a id="goal-l2"></a>**L2** | L038–L039 | 预算放大八倍后，分布收益能否转化为 Base-7 的显著收益？ | `.aris/workbench/outputs/llm_qwen3_plan/QWEN3_4B_COMFOLD_VS_CONCERTINA_PLAN.md` |
| <a id="goal-lp"></a>**LP** | L040–L047 | 验证逻辑缓存一致性和按需合成对 prefill、decode 的真实成本。 | `.aris/workbench/outputs/llm_qwen3_plan/QWEN3_4B_COMFOLD_VS_CONCERTINA_PLAN.md` |
| <a id="goal-q17b"></a>**Q17b** | L049–L050 | 保持门和适配器初值不变，单独更新中心后，长程 KL 与 Base-7 有无改善？ | `.aris/workbench/outputs/writer/EXPERIMENT_DESIGN_QUEUE.md:477` Q17 |

<a id="sec-1"></a>

## 1　12 月 8–12 日 · 探索基线和版本沿革

### 1.1　原始模型、硬件和零步筛查

实现见 `experiments/loop-v2/infra/pilot_runner.py:97-121`、`experiments/loop-v2/infra/pilot_runner.py:487-536`。

数据见 `outputs/engineer/infra_benchmark.json`。

| ID | 目的索引 | 测量 | 设置 | 结果 |
| --- | --- | --- | --- | --- |
| E001 | [I0](#goal-i0) | 冻结 S0 | seed17，原网格 8-view，参考 Dice/NSD | 87.4143 / 80.5911 |
| E002 | [I0](#goal-i0) | 吞吐扫描 | FLASH_ATTENTION B12 | 10.877 patches/s，allocated 59.32 GiB |

实现见 `experiments/loop-v2/stage0_symbasis.py:590-613`、`experiments/loop-v2/stage0_focusloop.py:992`、`experiments/loop-v2/stage0_focusloop.py:1288-1358`、`experiments/loop-v2/v3/stage0_phaseode.py:221-245`、`experiments/loop-v2/v3/stage0_amr.py:255-280`。

数据见 `outputs/engineer/stage0_symbasis.json`、`outputs/engineer/stage0_focusloop.json`、`outputs/engineer/stage0_v3.json`。

| ID | 目的索引 | 零步筛查 | 约束或比较 | 观察 |
| --- | --- | --- | --- | --- |
| E003 | [E0](#goal-e0) | SymBasis | 相对 L2，上限 .291 | 离散 .5922、连续 .6188，均超出 |
| E004 | [E0](#goal-e0) | FocusLoop | 40 例，每轮 1024 token，肿瘤召回门槛 92% | 30.29%，标签 Oracle 82.22% |
| E005 | [E0](#goal-e0) | PhaseODE v3 | 4 例选型、8 例盲测 | L16 误差 .3807 |
| E006 | [E0](#goal-e0) | AMR v3 | 每轮 1536 token | 肿瘤召回 8.24% |

### 1.2　KiTS23 短程分割与多任务探针

KiTS23 Fold0，391/98，seed17。PhaseODE 对齐 72,463,981 个编码器参数，含 171,072 个传输参数。B16=每卡8×2，累积1，1,000 步。目标为 T5/T9/T13 三处通道标准化 MSE 之和，加末层 token 与原生池化各一项 1−cos。每个更新均匀抽深度。AdamW 1e−4 常数，β=(.9,.98)，WD=.05，clip1。监督用 BF16、区域 Dice+BCE，同 β/WD/clip，15,000 裁块，938 次更新，末批全局8，94 步预热至 2.828427e−4 后 poly .9。单视图滑窗，与原生 8-view 单列。

实现见 `experiments/loop-v2/stage1/align.py:26`、`experiments/loop-v2/stage1/align.py:252-265`、`experiments/loop-v2/stage1/train.py:345-347`、`experiments/loop-v2/stage1/train.py:459`。

数据见 `outputs/engineer/stage1_arm1_align.json`。

| ID | 目的索引 | 记录 | 层数 | 可训 | FG | 肿瘤 | NSD | 编码 B1 ms | 滑窗 GPU s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E007 | [E1](#goal-e1) | `outputs/engineer/stage1_arm0.json` | L16 | 145291131 | 50.57 | 31.77 | 34.97 | 30.92 | — |
| E008 | [E1](#goal-e1) | `outputs/engineer/stage1_arm1_phaseode.json` | L8 | 73669576 | 43.57 | 24.82 | 28.11 | 16.52 | — |
| E009 | [E1](#goal-e1) | `outputs/engineer/stage1_arm1_phaseode.json` | L16 | 73669576 | 45.20 | 26.74 | 29.48 | 32.21 | — |
| E010 | [E1](#goal-e1) | `outputs/engineer/stage1_arm1_phaseode.json` | L10 | 73669576 | 44.55 | 25.84 | 29.23 | 20.13 | — |
| E011 | [E1](#goal-e1) | `outputs/engineer/stage1_arm1_phaseode.json` | L18 | 73669576 | 45.15 | 26.73 | 29.29 | 35.29 | — |
| E012 | [E1](#goal-e1) | `outputs/engineer/stage1_arm2_shallow8.json` | L8 | 73470843 | 44.34 | 27.13 | 28.17 | 15.86 | — |
| E013 | [E1](#goal-e1) | `outputs/engineer/stage1_arm3_amr.json` | L16 | 64525280 | 45.08 | 25.11 | 29.34 | 20.36 | — |

实现见 `experiments/loop-v2/stage3_clean/transfer_text.py:84-99`。

数据见 `outputs/engineer/STAGE2_E0.json`、`outputs/engineer/STAGE2_E0_TEXT_UNLOCKED.json`。

实现见 `outputs/engineer/stage3_m2a.py:91-112`。

首份 E0 缺官方文本资产，以下用解锁回执。98 位验证患者 311 个 160³ 标签中心裁块，每人每类最多一个，肿瘤、囊肿、肾和背景。检索是四个类别提示对图库。临床探针仅训练折拟合，StandardScaler 与 LogisticRegression（C=1，max_iter=1,000，seed 17）。

| ID | 目的索引 | 模型 | 四类 Top-1 | 宏 AUROC | T→I R1/R5 | 囊肿/ccRCC/高 ISUP AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| E014 | [E2z](#goal-e2z) | CRM_L16 | 23.47 | 51.52 | 25.00 / 25.00 | 58.00 / 55.64 / 57.28 |
| E015 | [E2z](#goal-e2z) | aligned_L8 | 21.54 | 50.52 | 25.00 / 25.00 | 58.67 / 52.70 / 60.70 |
| E016 | [E2z](#goal-e2z) | aligned_L10 | 21.54 | 50.47 | 25.00 / 25.00 | 57.17 / 52.12 / 59.21 |
| E017 | [E2z](#goal-e2z) | aligned_L16 | 22.19 | 50.42 | 25.00 / 25.00 | 55.62 / 52.75 / 58.33 |
| E018 | [E2z](#goal-e2z) | Arm0_L16 | 21.22 | 56.82 | 37.50 / 75.00 | 55.38 / 49.61 / 57.81 |
| E019 | [E2z](#goal-e2z) | Arm1_L16 | 21.22 | 59.29 | 12.50 / 75.00 | 54.83 / 49.95 / 61.23 |
| E020 | [E2z](#goal-e2z) | Arm2_L8 | 21.22 | 57.23 | 37.50 / 75.00 | 55.62 / 52.56 / 61.49 |

Stage 2–3 E1 延用对齐损失与 AdamW，默认 B16=微批8×积2，S2a 固定 L8。S1c 对齐实际为 4×4，四分之一损失反传，末尾只做一次裁剪和更新，记录见 `.aris/workbench/outputs/engineer/ADVERSARIAL_AUDIT_R1.md:48`。监督 B4×1，3,750 步、4,950 前景、375 预热至 1.414214e−4，poly .9。S1f 冻结核心，仅 3,182,427 可训，LoRA r16。S1c 的 L8 为 [3]、[6,9]、[11] 加插值 LN 与 β=4,2,4，L16 为 [3,6,9,11]×3，β=1,1,1，保留桥、阻尼和注入。两深度不构成可续算前缀。S1c 有 1/r 共享梯度钩与 .1 同增强 CT 池化锚。AdamW 的梯度缩放还影响裁剪，不能换算成精确的三分之一 LR。

实现见 `experiments/loop-v2/stage2/e1_models.py:36-54`、`experiments/loop-v2/stage2/e1_models.py:155-179`、`experiments/loop-v2/stage2/e1_models.py:257-302`、`experiments/loop-v2/stage2/e1_align.py:62-110`、`experiments/loop-v2/stage2/e1_align.py:153`、`experiments/loop-v2/stage2/e1_train.py:405-451`。

数据见 `outputs/engineer/STAGE3_S1c_train.json`、`outputs/engineer/STAGE2_E1_DECISION.json`。

| ID | 目的索引 | 记录 | 层数 | 可训 | FG | 肿瘤 | NSD | 编码 B1 ms | 滑窗 GPU s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E021 | [E2s](#goal-e2s) | `outputs/engineer/STAGE2_S0.json` | L16 | 145291131 | 75.71 | 63.68 | 62.60 | 30.12 | 344.6 |
| E022 | [E2s](#goal-e2s) | `outputs/engineer/STAGE2_S1f.json` | L8 | 3182427 | 26.01 | 11.74 | 14.47 | 16.07 | 179.7 |
| E023 | [E2s](#goal-e2s) | `outputs/engineer/STAGE2_S1f.json` | L10 | 3182427 | 41.03 | 23.05 | 25.35 | 19.60 | 225.0 |
| E024 | [E2s](#goal-e2s) | `outputs/engineer/STAGE2_S1f.json` | L16 | 3182427 | 46.18 | 25.57 | 31.48 | 31.82 | 349.9 |
| E025 | [E2s](#goal-e2s) | `outputs/engineer/STAGE2_S2.json` | L8 | 73470843 | 63.38 | 45.46 | 48.25 | 16.11 | 159.6 |
| E026 | [E2s](#goal-e2s) | `outputs/engineer/STAGE2_S2a.json` | L8 | 73470843 | 67.68 | 52.00 | 53.64 | 15.32 | 152.6 |
| E027 | [E2s](#goal-e2s) | `outputs/engineer/STAGE3_S1c_eval.json` | L8 | 73669576 | 66.54 | 50.93 | 53.53 | 33.54 | 254.1 |
| E028 | [E2s](#goal-e2s) | `outputs/engineer/STAGE3_S1c_eval.json` | L10 | 73669576 | 69.95 | 56.01 | 57.28 | 22.28 | 307.3 |
| E029 | [E2s](#goal-e2s) | `outputs/engineer/STAGE3_S1c_eval.json` | L16 | 73669576 | 76.56 | 63.58 | 62.88 | 63.74 | 482.1 |

| ID | 目的索引 | 无完整终评的独立尝试 | 状态 |
| --- | --- | --- | --- |
| E030 | [E2s](#goal-e2s) | `outputs/engineer/STAGE2_S1.json` | stopped |
| E031 | [E2s](#goal-e2s) | `outputs/engineer/STAGE2_S1c.json` | stopped |
| E032 | [E2s](#goal-e2s) | `outputs/engineer/STAGE2_E2.json` | not_eligible |
| E033 | [E2s](#goal-e2s) | `outputs/engineer/STAGE3_S1.json` | train_timed_out |
| E034 | [E2s](#goal-e2s) | `outputs/engineer/STAGE3_S1c.json` | align_failed_oom |

### 1.3　锚定、真前缀、动态路由和迭代

数据见 `outputs/engineer/stage3-wave0/S0_anchor01/train.json`、`outputs/engineer/stage3-wave0/S2a_anchor01/train.json`。

| ID | 目的索引 | 记录 | 层数 | 可训 | FG | 肿瘤 | NSD | 编码 B1 ms | 滑窗 GPU s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E035 | [E3](#goal-e3) | `outputs/engineer/stage3-wave0/S0_anchor01/eval.json` | L16 | 145291131 | 75.86 | 63.57 | 62.91 | 30.27 | 298.7 |
| E036 | [E3](#goal-e3) | `outputs/engineer/stage3-wave0/S2a_anchor01/eval.json` | L8 | 73470843 | 72.09 | 57.31 | 57.99 | 15.40 | 147.1 |

Wave 0 在 S0 与 S2a 加 .1 锚。Arm B 从浅网初始化，73,470,843 可训，L16+.1 锚，无梯度除法。E2 Clean 真前缀去桥，先 391 人、B16=4×4、seed17 对齐 1,000 步，AdamW 1e−4，β=(.9,.98)，WD=.05，clip1。三出口各求 token 与池化 1−cos，求和再加 .2 中段 LN MSE。监督 73,500,221 参数、E1 日程，L16+.5 L8+.1 锚+.2 gate，核心梯度除 3。

E2-V2 同一起点，监督 73,498,491 主干，去除共享梯度除法。L16+.25 L12+.20 L8+.10 锚。58,371 门控参数排除在骨干训练与裁剪外。独立门控训练 64 个训练卷、6,172 窗，B16、6 轮、AdamW .002、WD=.01、逐步余弦，前景加权 BCE+病灶 BCE+前景内难例 BCE。另 32 个训练卷校准。不同回执的滑窗计时和主干计时不能相加。

实现见 `experiments/loop-v2/stage3_clean/train_clean.py:178-248`、`experiments/loop-v2/stage3_clean/train_clean.py:383-465`、`experiments/loop-v2/stage3_iter2/train_iter2.py:222-281`、`experiments/loop-v2/stage3_iter2/gate_fit_iter2.py:200-282`、`experiments/loop-v2/stage3_iter2/gate_fit_iter2.py:317-378`。

数据见 `outputs/engineer/stage3-wave12/E2_Clean/align.json`、`outputs/engineer/stage3-wave12/E2_Clean/train.json`、`outputs/engineer/stage3-wave12/Arm_B/train.json`、`outputs/engineer/stage3-iter2/E2_V2/train.json`、`outputs/engineer/stage3-iter2/E2_V2/gate_fit.json`。

数据见 `outputs/engineer/stage3-wave12/Arm_B/eval.json`。

数据见 `outputs/engineer/stage3-wave12/E2_Clean/eval.json`。

数据见 `outputs/engineer/stage3-iter2/E2_V2/eval.json`。

| ID | 目的索引 | 批次 | 策略 | FG Dice | 肿瘤 | NSD | 推理及还原 s | 安全判据 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E037 | [E3](#goal-e3) | Arm_B | fixed_L16 | 77.86 | 66.03 | 64.37 | 285.55 | — |
| E038 | [E3](#goal-e3) | E2_Clean | fixed_L8 | 72.26 | 57.76 | 59.29 | 165.34 | — |
| E039 | [E3](#goal-e3) | E2_Clean | S0_L16 | 75.71 | 63.68 | 62.60 | 308.70 | — |
| E040 | [E3](#goal-e3) | E2_Clean | fixed_L16 | 75.48 | 62.48 | 61.63 | 309.95 | — |
| E041 | [E3](#goal-e3) | E2_Clean | two_tier | 75.48 | 62.48 | 61.63 | 301.50 | — |
| E042 | [E3](#goal-e3) | E2_Clean | three_tier_conservative | 74.24 | 60.54 | 60.51 | 271.46 | — |
| E043 | [E3](#goal-e3) | E2_Clean | fixed_L12 | 74.66 | 61.26 | 61.05 | 236.90 | — |
| E044 | [E3](#goal-e3) | E2_Clean | three_tier_fast | 73.35 | 59.10 | 59.81 | 221.58 | — |
| E045 | [E3](#goal-e3) | E2_Clean | three_tier_balanced | 73.73 | 59.68 | 60.11 | 254.83 | — |
| E046 | [E3](#goal-e3) | E2_V2 | three_tier_L12_balanced | 75.83 | 62.63 | 63.43 | 224.85 | — |
| E047 | [E3](#goal-e3) | E2_V2 | fixed_L8 | 72.44 | 58.14 | 59.90 | 153.73 | — |
| E048 | [E3](#goal-e3) | E2_V2 | S0_L16 | 75.71 | 63.68 | 62.60 | 279.80 | — |
| E049 | [E3](#goal-e3) | E2_V2 | three_tier_L8_balanced | 75.13 | 61.76 | 62.68 | 181.52 | — |
| E050 | [E3](#goal-e3) | E2_V2 | fixed_L16 | 76.73 | 63.65 | 64.26 | 282.24 | — |
| E051 | [E3](#goal-e3) | E2_V2 | three_tier_core_L12 | 75.83 | 62.63 | 63.42 | 217.16 | — |
| E052 | [E3](#goal-e3) | E2_V2 | fixed_L12 | 75.05 | 61.72 | 62.72 | 218.06 | — |
| E053 | [E3](#goal-e3) | E2_V2 | two_tier | 76.73 | 63.65 | 64.27 | 268.19 | — |
| E054 | [E3](#goal-e3) | E2_V2 | three_tier_L8_fast | 73.65 | 59.86 | 61.35 | 172.98 | — |
| E055 | [E3](#goal-e3) | E2_V2 | three_tier_core_L8 | 74.97 | 61.47 | 62.55 | 176.06 | — |

Wave2 Lung 先以 B4×1,500、150 步 warmup，峰值 1.414214e−4、poly .9，BCE−batch Dice。后续器官短训均按对应 JSON 的 schedule 和 loss。原始配置是阳性样本 Dice+.25 BCE，正权 12。类别平衡版是批 Dice+.5(.5 正 BCE+.5 负 BCE)。V2 批 Dice+.5 全体 BCE，首步正权 25，第 2–149 步为 1+12(1+cos(πs/150))，第 150 步起为 1。V3 改为阳性样本区域 Dice+.5 全体 BCE，Step1 正权20，2–199 取 1+9.5(1+cos(πs/200))，≥200 精确 1，E2 三出口权 (1,.25,.20)/1.45。V3 bias −4，V4 bias −1.5 且解码 LR×5。V3/4 先冻编码器100步，再独立升温40步。E2 共 73,556,862，扣除 58,371 个门控参数后骨干 73,498,491。V4 的 Lung 1.25 mm、Hepatic 1.5×1.5×2.5 mm，50% 强制前景，肝脏用两嵌套区域，与 §4 不同。

实现见 `experiments/loop-v2/stage3_clean/transfer_lung.py:75-119`、`experiments/loop-v2/stage3_clean/transfer_lung.py:214-249`、`experiments/loop-v2/stage3_iter2/organ_train.py:27-60`、`experiments/loop-v2/stage3_iter2/organ_train.py:114-141`、`experiments/loop-v2/stage3_iter2/organ_loss.py:17-52`。

| ID | 目的索引 | Wave2 旧版 | 策略 | Dice | NSD |
| --- | --- | --- | --- | --- | --- |
| E056 | [ORG](#goal-org) | `outputs/engineer/stage3-wave12/Wave2/Lung_E2.json` | fixed | 0.00 | 0.00 |
| E057 | [ORG](#goal-org) | `outputs/engineer/stage3-wave12/Wave2/Lung_E2.json` | routed | 0.00 | 0.00 |
| E058 | [ORG](#goal-org) | `outputs/engineer/stage3-wave12/Wave2/Lung_S0.json` | fixed | 0.00 | 0.00 |
| E059 | [ORG](#goal-org) | `outputs/engineer/stage3-wave12/Wave2/Lung_S2a.json` | fixed | 0.00 | 0.00 |

| ID | 目的索引 | 原始回执 | 版本 | 状态 | 完成步/预算 | 网络参数 | 解码 bias | 策略 | FG Dice | NSD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E060 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/Hepatic_E2.json` | organ-v4-lpft-5xheadlr-neg1p5bias | complete | 1000/1000 | 73556862 | -1.5 | fixed_L16 | 62.15 | 56.92 |
| E061 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/Hepatic_E2.json` | organ-v4-lpft-5xheadlr-neg1p5bias | complete | 1000/1000 | 73556862 | -1.5 | fixed_L12 | 62.07 | 56.72 |
| E062 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/Hepatic_E2.json` | organ-v4-lpft-5xheadlr-neg1p5bias | complete | 1000/1000 | 73556862 | -1.5 | routed | 61.57 | 56.62 |
| E063 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/Hepatic_S0.json` | organ-v4-lpft-5xheadlr-neg1p5bias | complete | 1000/1000 | 145291131 | -1.5 | fixed_L16 | 63.24 | 58.30 |
| E064 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/Hepatic_S2a.json` | organ-v4-lpft-5xheadlr-neg1p5bias | complete | 1000/1000 | 73470843 | -1.5 | fixed_L8 | 59.99 | 54.62 |
| E065 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/Lung_v2_E2.json` | organ-v4-lpft-5xheadlr-neg1p5bias | complete | 1000/1000 | 73556862 | -1.5 | fixed_L16 | 65.59 | 75.55 |
| E066 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/Lung_v2_E2.json` | organ-v4-lpft-5xheadlr-neg1p5bias | complete | 1000/1000 | 73556862 | -1.5 | fixed_L12 | 67.25 | 76.12 |
| E067 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/Lung_v2_E2.json` | organ-v4-lpft-5xheadlr-neg1p5bias | complete | 1000/1000 | 73556862 | -1.5 | routed | 68.18 | 76.25 |
| E068 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/Lung_v2_S0.json` | organ-v4-lpft-5xheadlr-neg1p5bias | complete | 1000/1000 | 145291131 | -1.5 | fixed_L16 | 68.65 | 77.83 |
| E069 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/Lung_v2_S2a.json` | organ-v4-lpft-5xheadlr-neg1p5bias | complete | 1000/1000 | 73470843 | -1.5 | fixed_L8 | 65.22 | 72.01 |
| E070 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/all3-f8762838fcfc/local-previous/Lung_v2_S0.json` | 原始配置 | failed | 0/1000 | 145291131 | -2.2 | — | — | — |
| E071 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-halo-anneal/previous/Lung_v2_E2.json` | organ-batch-softdice-class-balanced-bce-v1 | failed_step200 | 200/1000 | 73556862 | 0 | — | — | — |
| E072 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-halo-anneal/previous/Lung_v2_S0.json` | organ-batch-softdice-class-balanced-bce-v1 | complete | 1000/1000 | 145291131 | 0 | fixed_L16 | 33.39 | 12.17 |
| E073 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-halo-anneal/previous/Lung_v2_S2a.json` | organ-batch-softdice-class-balanced-bce-v1 | failed_step200 | 200/1000 | 73470843 | 0 | — | — | — |
| E074 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-halo-anneal/previous/b2709b7fedd7/Lung_v2_S2a.json` | organ-batch-softdice-cosine-posweight-bce-v1 | failed_step200 | 200/1000 | 73470843 | 0 | — | — | — |
| E075 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-v2-archive/Hepatic_S0.json` | organ-batch-softdice-cosine-posweight-bce-v1 | complete | 1000/1000 | 145291131 | 0 | fixed_L16 | 46.16 | 33.79 |
| E076 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-v2-archive/Lung_v2_E2.json` | organ-batch-softdice-cosine-posweight-bce-v1 | complete | 1000/1000 | 73556862 | 0 | fixed_L16 | 0.00 | 0.00 |
| E077 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-v2-archive/Lung_v2_E2.json` | organ-batch-softdice-cosine-posweight-bce-v1 | complete | 1000/1000 | 73556862 | 0 | fixed_L12 | 0.00 | 0.00 |
| E078 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-v2-archive/Lung_v2_E2.json` | organ-batch-softdice-cosine-posweight-bce-v1 | complete | 1000/1000 | 73556862 | 0 | routed | 0.00 | 0.00 |
| E079 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-v2-archive/Lung_v2_S0.json` | organ-batch-softdice-cosine-posweight-bce-v1 | complete | 1000/1000 | 145291131 | 0 | fixed_L16 | 58.45 | 56.58 |
| E080 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-v2-archive/Lung_v2_S2a.json` | organ-batch-softdice-cosine-posweight-bce-v1 | complete | 1000/1000 | 73470843 | 0 | fixed_L8 | 0.00 | 0.00 |
| E081 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-v3-archive/Lung_v2_E2.json` | organ-v3-lpft-sampledice-neg4bias-convexexit | complete | 1000/1000 | 73556862 | -4 | fixed_L16 | 32.10 | 62.51 |
| E082 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-v3-archive/Lung_v2_E2.json` | organ-v3-lpft-sampledice-neg4bias-convexexit | complete | 1000/1000 | 73556862 | -4 | fixed_L12 | 30.75 | 57.97 |
| E083 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-v3-archive/Lung_v2_E2.json` | organ-v3-lpft-sampledice-neg4bias-convexexit | complete | 1000/1000 | 73556862 | -4 | routed | 31.19 | 57.96 |
| E084 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-v3-archive/Lung_v2_S0.json` | organ-v3-lpft-sampledice-neg4bias-convexexit | complete | 1000/1000 | 145291131 | -4 | fixed_L16 | 36.59 | 69.06 |
| E085 | [ORG](#goal-org) | `outputs/engineer/stage3-iter2/recovery/organ-v3-archive/Lung_v2_S2a.json` | organ-v3-lpft-sampledice-neg4bias-convexexit | complete | 1000/1000 | 73470843 | -4 | fixed_L8 | 33.71 | 62.40 |

`organ-v4-lpft-5xheadlr-neg1p5bias`　预算 B8×1,000，seed17，decoder_peak_lr=0.00125，encoder_peak_lr=0.00025，warmup=40，encoder_frozen_steps=100，encoder_warmup=40，poly=0.9，clip_norm=1，optimizer=AdamW，parameter_groups=['decoder', 'encoder']，betas=[0.9, 0.98]，weight_decay=0.05，precision=BF16 FlashAttention。

`原始配置`　预算 B8×1,000，seed17，peak_lr=0.0002，warmup=100，poly=0.9，clip_norm=1，optimizer=AdamW，betas=[0.9, 0.98]，weight_decay=0.05，precision=BF16 FlashAttention。

`organ-batch-softdice-class-balanced-bce-v1`　预算 B8×1,000，seed17，peak_lr=0.00025，warmup=40，poly=0.9，clip_norm=1，optimizer=AdamW，betas=[0.9, 0.98]，weight_decay=0.05，precision=BF16 FlashAttention。

`organ-batch-softdice-cosine-posweight-bce-v1`　预算 B8×1,000，seed17，peak_lr=0.00025，warmup=40，poly=0.9，clip_norm=1，optimizer=AdamW，betas=[0.9, 0.98]，weight_decay=0.05，precision=BF16 FlashAttention。

`organ-v3-lpft-sampledice-neg4bias-convexexit`　预算 B8×1,000，seed17，peak_lr=0.00025，warmup=40，encoder_frozen_steps=100，encoder_warmup=40，poly=0.9，clip_norm=1，optimizer=AdamW，parameter_groups=['decoder', 'encoder']，betas=[0.9, 0.98]，weight_decay=0.05，precision=BF16 FlashAttention。

### 1.4　长训、冻结复测、临床与迁移

实现见 `experiments/loop-v2/stage3_reaudit/bench_150ep_l8l12.py:227-256`、`experiments/loop-v2/stage3_reaudit/bench_150ep_l8l12.py:411-468`、`experiments/loop-v2/stage3_reaudit/split_head_150ep_diag.py:137-138`、`experiments/loop-v2/stage3_reaudit/split_head_150ep_diag.py:350-388`、`experiments/loop-v2/stage3_reaudit/split_head_150ep_diag.py:511-534`。

Wave3 的 E2-V2/S2a+.1 锚，B4×18,750 步，预热 1,875，峰值 1.414214e−4，poly .9，其余同 E1。冻结 S0/H1 是现成检查点评测。第一表 fast_1view，正式比较按 §4 的原生 8-view。SplitHead 固定共同起点，续训 1,000 步，fresh AdamW (.9,.98)，WD=.05，clip1，余弦 2e−5→2e−6，沿用 V2 目标。固定 L16，B8 滑窗重叠 .5。

数据见 `outputs/engineer/stage3-iter2/Wave3/E2_V2_train.json`、`outputs/engineer/stage3-iter2/Wave3/S2a_0.1A_train.json`、`outputs/engineer/stage3-reaudit/SplitHead_150ep_Diagnostic.json`。

| ID | 目的索引 | 评测来源 | FG Dice | 肿瘤 |
| --- | --- | --- | --- | --- |
| E086 | [W3](#goal-w3) | `outputs/engineer/stage3-iter2/Wave3/E2_V2_150ep_eval.json` | 87.95 | 81.64 |
| E087 | [W3](#goal-w3) | `outputs/engineer/stage3-iter2/Wave3/E2_V2_75ep_eval.json` | 83.56 | 74.24 |
| E088 | [W3](#goal-w3) | `outputs/engineer/stage3-iter2/Wave3/Frozen_H1_150ep_eval.json` | 86.71 | 80.31 |
| E089 | [W3](#goal-w3) | `outputs/engineer/stage3-iter2/Wave3/Frozen_S0_150ep_eval.json` | 86.84 | 80.64 |
| E090 | [W3](#goal-w3) | `outputs/engineer/stage3-iter2/Wave3/S2a_0.1A_150ep_eval.json` | 84.91 | 77.62 |
| E091 | [W3](#goal-w3) | shared | 88.25 | 82.29 |
| E092 | [W3](#goal-w3) | split | 88.25 | 82.29 |

实现见 `experiments/loop-v2/stage3_reaudit/bench_150ep.py:66-105`、`experiments/loop-v2/stage3_reaudit/bench_150ep.py:241-276`、`experiments/loop-v2/stage3_reaudit/gate_fit_150ep.py:148-228`。

同检查点门控使用训练集 6,172 窗。每门 58,371 参数，AdamW，lr .002，WD .01，B16，6 轮余弦退火，seed 17。前景 BCE 权重 1+3·mass，加 mass BCE，E2 再加前景条件下的难窗 BCE。

数据见 `outputs/engineer/stage3-reaudit/Wave3_150ep_SameCkpt_Bench.json`。

数据见 `outputs/engineer/stage3-reaudit/Wave3_150ep_L8L12_Exclusive_Bench.json`。

| ID | 目的索引 | 批次 | 策略 | FG Dice | 肿瘤 | NSD | 推理及还原 s | 安全判据 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E093 | [W3](#goal-w3) | Wave3_150ep_SameCkpt_Bench | S0_Fixed_L16 | 86.84 | 80.63 | — | 409.42 | False |
| E094 | [W3](#goal-w3) | Wave3_150ep_SameCkpt_Bench | S0_L6_Gate_Skip | 86.84 | 80.63 | — | 333.43 | False |
| E095 | [W3](#goal-w3) | Wave3_150ep_SameCkpt_Bench | E2_Fixed_L16 | 87.95 | 81.63 | — | 413.92 | True |
| E096 | [W3](#goal-w3) | Wave3_150ep_SameCkpt_Bench | E2_Fixed_L12 | 87.92 | 81.77 | — | 318.98 | True |
| E097 | [W3](#goal-w3) | Wave3_150ep_SameCkpt_Bench | E2_Fixed_L8 | 86.86 | 80.39 | — | 222.82 | True |
| E098 | [W3](#goal-w3) | Wave3_150ep_SameCkpt_Bench | E2_Skip_Only | 87.95 | 81.63 | — | 360.97 | True |
| E099 | [W3](#goal-w3) | Wave3_150ep_SameCkpt_Bench | E2_Depth_Only | 87.88 | 81.62 | — | 338.22 | True |
| E100 | [W3](#goal-w3) | Wave3_150ep_SameCkpt_Bench | E2_Three_Tier_Voronoi | 87.88 | 81.62 | — | 308.17 | True |
| E101 | [W3](#goal-w3) | Wave3_150ep_SameCkpt_Bench | E2_Equal_Budget_Random | 87.95 | 81.86 | — | 309.14 | True |
| E102 | [W3](#goal-w3) | Wave3_150ep_SameCkpt_Bench | E2_Three_Tier_Whole | 87.88 | 81.62 | — | 326.95 | True |
| E103 | [W3](#goal-w3) | Wave3_150ep_L8L12_Exclusive_Bench | S0_Fixed_L16 | 86.83 | 80.62 | — | 293.96 | False |
| E104 | [W3](#goal-w3) | Wave3_150ep_L8L12_Exclusive_Bench | E2_Fixed_L16 | 87.95 | 81.63 | — | 292.77 | True |
| E105 | [W3](#goal-w3) | Wave3_150ep_L8L12_Exclusive_Bench | E2_Fixed_L12 | 87.92 | 81.77 | — | 225.95 | True |
| E106 | [W3](#goal-w3) | Wave3_150ep_L8L12_Exclusive_Bench | E2_Fixed_L8 | 86.86 | 80.39 | — | 158.10 | True |
| E107 | [W3](#goal-w3) | Wave3_150ep_L8L12_Exclusive_Bench | E2_Two_Tier_Voronoi_L12 | 87.92 | 81.77 | — | 210.44 | True |
| E108 | [W3](#goal-w3) | Wave3_150ep_L8L12_Exclusive_Bench | E2_Three_Tier_Voronoi_L8_L12 | 87.35 | 81.04 | — | 165.53 | True |
| E109 | [W3](#goal-w3) | Wave3_150ep_L8L12_Exclusive_Bench | E2_Equal_Budget_Random_L8_L12 | 87.07 | 80.73 | — | 165.13 | True |

实现见 `experiments/loop-v2/stage3_iter2/classify_iter2.py:30-93`、`experiments/loop-v2/stage3_iter2/classify_iter2.py:241-274`、`experiments/loop-v2/stage3_iter2/classify_iter2.py:436-499`、`experiments/loop-v2/stage3_reaudit/stage1_v3_pair.py:102-127`、`experiments/loop-v2/stage3_reaudit/stage1_v3_pair.py:297-311`、`experiments/loop-v2/stage3_reaudit/ctrate_eval.py:344-398`。

数据见 `outputs/engineer/stage3-wave12/Wave2/vlm.json`、`outputs/engineer/stage3-iter2/Classification/vlm_and_nodule3d.json`、`outputs/engineer/stage3-reaudit/StageI_v3_pair.json`、`outputs/engineer/stage3-reaudit/CTRATE_OFFICIAL_BENCHMARK.json`。

ROI0 取胸部子集。Nodule B1 在验证集以 C=.01/.1/1/10/100 选线性探针。B2 单 seed 17，训练 1,158，B32×300，使用 §2.7 的头预热和微调，区分后续三种子。

实现见 `experiments/loop-v2/stage3_clean/transfer_vlm.py:86-145`、`experiments/loop-v2/stage3_clean/transfer_vlm.py:189-227`。

| ID | 目的索引 | Wave2 | 四类宏 AUROC | 26 ZS | 26 LP |
| --- | --- | --- | --- | --- | --- |
| E110 | [WCL](#goal-wcl) | Official_CRM | 51.53 | 90.53 | 88.76 |
| E111 | [WCL](#goal-wcl) | S0 | 54.19 | 57.99 | 47.93 |
| E112 | [WCL](#goal-wcl) | S0_0.1A | 52.88 | 52.66 | 66.27 |
| E113 | [WCL](#goal-wcl) | S2 | 52.67 | 58.58 | 55.03 |
| E114 | [WCL](#goal-wcl) | S2a | 56.77 | 55.62 | 60.95 |
| E115 | [WCL](#goal-wcl) | S2a_0.1A | 52.63 | 51.48 | 45.56 |
| E116 | [WCL](#goal-wcl) | Arm_B | 52.62 | 52.66 | 50.30 |
| E117 | [WCL](#goal-wcl) | S1c | 53.06 | 56.21 | 69.23 |
| E118 | [WCL](#goal-wcl) | Stage_I_v2_Clean_L8 | 50.78 | 75.74 | 67.46 |
| E119 | [WCL](#goal-wcl) | Stage_I_v2_Clean_L12 | 50.75 | 89.35 | 80.47 |
| E120 | [WCL](#goal-wcl) | Stage_I_v2_Clean_L16 | 50.52 | 88.17 | 89.35 |
| E121 | [WCL](#goal-wcl) | E2_Clean_L8 | 52.78 | 50.89 | 60.95 |
| E122 | [WCL](#goal-wcl) | E2_Clean_L12 | 52.47 | 49.11 | 60.95 |
| E123 | [WCL](#goal-wcl) | E2_Clean_L16 | 52.34 | 49.11 | 65.68 |

| ID | 目的索引 | ROI0 | 胸部 26 ZS | 112 三提示均值 | 26 LP |
| --- | --- | --- | --- | --- | --- |
| E124 | [WCL](#goal-wcl) | StageI_S2a_aligned_L8 | 93.49 | 88.78 | 89.94 |
| E125 | [WCL](#goal-wcl) | Official_CRM_L16 | 91.12 | 91.55 | 88.76 |
| E126 | [WCL](#goal-wcl) | StageI_v2_Clean_L8 | 76.92 | 78.41 | 67.46 |
| E127 | [WCL](#goal-wcl) | StageI_v2_Clean_L12 | 91.12 | 85.62 | 80.47 |
| E128 | [WCL](#goal-wcl) | StageI_v2_Clean_L16 | 92.90 | 85.14 | 89.35 |

| ID | 目的索引 | B1 模型 | 出口 | attention 768 测试 AUC | mean 864 测试 AUC |
| --- | --- | --- | --- | --- | --- |
| E129 | [WCL](#goal-wcl) | Official_CRM | 16 | 89.19 | 89.36 |
| E130 | [WCL](#goal-wcl) | Pruned_S2 | 8 | 89.44 | 89.01 |
| E131 | [WCL](#goal-wcl) | StageI_S2a_aligned | 8 | 88.26 | 88.31 |
| E132 | [WCL](#goal-wcl) | StageI_v2_Clean | 8 | 89.75 | 89.28 |
| E133 | [WCL](#goal-wcl) | StageI_v2_Clean | 12 | 88.08 | 89.32 |
| E134 | [WCL](#goal-wcl) | StageI_v2_Clean | 16 | 87.82 | 89.11 |

| ID | 目的索引 | B2 模型 | 出口 | 选步 | AUROC | Acc | bAcc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E135 | [WCL](#goal-wcl) | Official_CRM | L16 | 120 | 91.32 | 72.58 | 80.99 |
| E136 | [WCL](#goal-wcl) | StageI_S2a_aligned | L8 | 300 | 91.08 | 83.87 | 84.64 |
| E137 | [WCL](#goal-wcl) | StageI_v2_Clean | L8 | 300 | 90.20 | 83.55 | 82.70 |
| E138 | [WCL](#goal-wcl) | StageI_v2_Clean | L12 | 300 | 90.95 | 83.87 | 82.90 |
| E139 | [WCL](#goal-wcl) | StageI_v2_Clean | L16 | 300 | 91.16 | 83.87 | 82.90 |
| E140 | [WCL](#goal-wcl) | StageI_v2_Clean | confidence_routed | 300 | 91.29 | 83.87 | 82.90 |

Stage I v3 物理 HU 重建，同流 B16=4×4，1,000 步，seed17，AdamW 1e−4 (.9,.98)，WD .05，clip1。每出口 token、池化与投影各 1−cos，加权均值（浅网单出口，三出口 .2/.3/1）再加 .2 中段 LN MSE。CT-RATE 1,564 的短提示与去重图库同 §2，LP 是早期验证库内探索性五折。

| ID | 目的索引 | 11 行矩阵 | ZS18 | ZS16 | LP18 | I→R | R→I |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E141 | [WCL](#goal-wcl) | Official_CRM_L16 | 80.27 | 81.34 | 84.44 | 51.60 | 53.69 |
| E142 | [WCL](#goal-wcl) | Pruned_S2_L8 | 73.74 | 74.87 | 79.88 | 10.23 | 18.80 |
| E143 | [WCL](#goal-wcl) | StageI_S2a_v2_L8 | 72.57 | 72.67 | 79.89 | 5.31 | 15.28 |
| E144 | [WCL](#goal-wcl) | StageI_v2_Clean_L8 | 69.21 | 69.58 | 78.65 | 2.43 | 8.24 |
| E145 | [WCL](#goal-wcl) | StageI_v2_Clean_L12 | 71.73 | 71.93 | 79.37 | 3.39 | 11.96 |
| E146 | [WCL](#goal-wcl) | StageI_v2_Clean_L16 | 72.22 | 72.47 | 79.55 | 3.52 | 13.02 |
| E147 | [WCL](#goal-wcl) | S2a_v3_aligned_L8 | 78.60 | 79.29 | 82.44 | 34.40 | 40.73 |
| E148 | [WCL](#goal-wcl) | StageI_v3_L8 | 77.76 | 78.90 | 82.25 | 32.29 | 39.14 |
| E149 | [WCL](#goal-wcl) | StageI_v3_L12 | 78.94 | 79.86 | 83.07 | 38.75 | 44.19 |
| E150 | [WCL](#goal-wcl) | StageI_v3_L16 | 79.16 | 80.00 | 83.13 | 38.68 | 44.45 |
| E151 | [WCL](#goal-wcl) | SegTuned_E2_V2_150ep_L16 | 59.30 | 59.55 | 74.23 | 0.64 | 1.46 |

### 1.5　12 月 12 日前后 · 初代 CoM 转换与历史对照

实现见 `experiments/loop-v2/com_loop/folddata.py:18-57`、`experiments/loop-v2/com_loop/com_model.py:91-117`、`experiments/loop-v2/com_loop/com_model.py:175-185`、`experiments/loop-v2/com_loop/b2b_control.py:27-107`、`experiments/loop-v2/com_loop/benchmark.py:107-180`、`experiments/loop-v2/com_loop/benchmark.py:242-306`。

数据见 `outputs/engineer/com-loop/stage_a_folding_audit.json`、`outputs/engineer/com-loop/stage_b_train_telemetry_r1_stopped.json`、`outputs/engineer/com-loop/stage_b_train_telemetry.json`、`outputs/engineer/com-loop/CTRATE_COM_LOOP_BENCHMARK.json`、`outputs/engineer/com-loop/NODULE_COM_LOOP_BENCHMARK.json`、`outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json`、`outputs/engineer/com-loop-stagec/LUNG_150EP_NATIVE_BENCHMARK.json`。

旧名单取 Stage I v3 的 seed 17 划分，Lung Fold 0 验证 13 人中有 8 人进入蒸馏、2 人进入监控，Hepatic 61 人中相应为 43 和 2。下列历史分割仅保留探索意义。直接载入原版的 S0 不依赖转换。R1 的 SharedB 用同一 A 取相反符号，矩阵 WD=.05，峰值 1e−4，止于 75 步。R2 使用 §2.1 的新因子、平衡、峰值与损失，保留旧数据流，G16 为独立 16 层对照。这里的 LP18 对应早期迭代上限，Nodule 预算同 §2.7。

| ID | 目的索引 | 旧版 Stage A | 秩 | 参数 encoder | 160³ | 192³ |
| --- | --- | --- | --- | --- | --- | --- |
| E152 | [OLD](#goal-old) | 6x2-SharedLarge | 24,24,44,48,52,52,64 | 96663168 | 0.96559 | 0.96616 |
| E153 | [OLD](#goal-old) | 6x2-IndepOddEven | 16,16,32,32,32,32,48 | 96670080 | 0.97272 | 0.97241 |
| E154 | [OLD](#goal-old) | 4x3 | 32,32,64,64,72,72,80 | 85003488 | 0.94190 | 0.94547 |

| ID | 目的索引 | 版本 | 臂 | 非核 | 核总量 | 解冻 | 步 | 留出池化 cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E155 | [OLD](#goal-old) | R1 | H_6x2 | 6567264 | 53747712 | True | 25 | 0.981476 |
| E156 | [OLD](#goal-old) | R1 | H_6x2 | 6567264 | 53747712 | True | 50 | 0.976227 |
| E157 | [OLD](#goal-old) | R1 | H_6x2 | 6567264 | 53747712 | True | 75 | 0.965913 |
| E158 | [OLD](#goal-old) | R2 | H_6x2 | 6567264 | 53747712 | True | 500 | 0.988626 |
| E159 | [OLD](#goal-old) | R2 | F_6x2 | 6567264 | 53747712 | False | 500 | 0.988831 |
| E160 | [OLD](#goal-old) | R2 | H_4x3 | 12816576 | 35831808 | True | 500 | 0.980663 |
| E161 | [OLD](#goal-old) | R2 | G16 | 6567264 | 53747712 | True | 500 | 0.998116 |

| ID | 目的索引 | 旧 1564 | ZS18 | ZS16 | LP18 | 结节 | I→R | R→I |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E162 | [OLD](#goal-old) | Official_CRM | 80.27 | 81.34 | 84.44 | 67.81 | 51.60 | 53.69 |
| E163 | [OLD](#goal-old) | H_6x2 | 80.31 | 81.18 | 84.13 | 66.13 | 49.81 | 52.16 |
| E164 | [OLD](#goal-old) | F_6x2 | 80.27 | 81.14 | 84.11 | 66.21 | 49.81 | 52.43 |
| E165 | [OLD](#goal-old) | H_4x3 | 79.87 | 80.76 | 83.90 | 64.61 | 48.72 | 51.16 |
| E166 | [OLD](#goal-old) | G16 | 80.39 | 81.40 | 84.44 | 67.80 | 52.37 | 54.02 |

| ID | 目的索引 | 历史任务 | 臂 | AUROC 或 FG Dice | AP 或 NSD |
| --- | --- | --- | --- | --- | --- |
| E167 | [OLD](#goal-old) | Nodule s17 | Official_S0 | 90.40 | 76.63 |
| E168 | [OLD](#goal-old) | Nodule s17 | H_6x2 | 92.32 | 78.92 |
| E169 | [OLD](#goal-old) | Nodule s17 | F_6x2 | 91.18 | 76.99 |
| E170 | [OLD](#goal-old) | Nodule s17 | H_4x3 | 90.79 | 77.62 |
| E171 | [OLD](#goal-old) | Nodule s17/29/43 | Official_S0 | 90.67 | 75.48 |
| E172 | [OLD](#goal-old) | Nodule s17/29/43 | H_6x2 | 91.23 | 75.99 |
| E173 | [OLD](#goal-old) | Nodule s17/29/43 | H_6x2_MemoryOFF | 90.66 | 76.35 |
| E174 | [OLD](#goal-old) | Nodule s17/29/43 | H_4x3 | 90.65 | 77.92 |
| E175 | [OLD](#goal-old) | Lung official_8view | S0 | 73.890 | 76.713 |
| E176 | [OLD](#goal-old) | Lung official_8view | H_6x2 | 73.458 | 75.773 |

<a id="sec-2"></a>

## 2　COLIPRI · 清洁折叠、蒸馏与等预算对照

### 2.1　输入和共享协议 C

以下实验按本节的公共设置复现。表中单列的差异覆盖公共设置。源文件路径均相对仓库根目录。只在同一切分、同一指标和同一训练协议内比较。

- **样本与划分**　Fold 0 取 nnU-Net seed 12345 训练名单交集，排除重复 hepaticvessel_287。KiTS 391、Hepatic 241、Lung 50，共 682。每域留出 8 人监控，余 658 人提供蒸馏视图。96 个器官均衡训练窗用于估矩和 REPAIR。留出 24 人参与候选选择和监控，不能当作最终独立测试。初版按旧名单转换的结果单列在历史表。
- **缓存**　PCG64 seed 17。500×4 条 192³ 学生视图，KiTS/Hepatic/Lung 各 800/800/400，三轴翻转和每轴 −2/0/+2 体素抖动。教师提供干净全局、96³ 局部及对应子网格目标。局部候选要求 HU>−900 的比例≥0.5，轮换均匀与高方差四分位，失败回中心。语义头冻结。682 行库含 24 行审计数据，屏蔽留出、自己及等摘要行，实际每样本 657 个有效键。以回执里的 targets_sha256 和样本清单定位同一缓存。
- **折叠**　16 个逻辑块、宽 864。保留块 0、1、14、15，H6 把 i 与 i+6 配对（i=2…7），H4 用 i、i+4、i+8。投影顺序固定为 Q/K/V/O/fc1_g/fc1_x/fc2。FP32 未中心化二阶矩，对角加入 0.001 tr(H)/d。双圈用 FP64 并联和，取加权差矩阵前 2r 个方向，奇偶分配给两侧独立因子，逐秩平衡范数。SharedLarge 共享较长一侧，fc2 共享右侧。H4 做 3 次 ALS。REPAIR 在每圈末按通道对齐教师均值和标准差，分母下限 1e−6，存为缓冲区。Memory 为 D(1728→32)、SiLU、U(32→864) 和圈嵌入，U 零起点，δ=0.35·expm1(z)/(exp(z)+0.35)，z 裁至 ±12。
- **训练**　网络置 eval 以关掉随机深度，保留梯度。冻结 stem、首尾块及语义头。FP32 归约，BF16 autocast，AdamW β=(0.9,0.98)，ε=1e−8，全组 WD=0，适配器与核分别裁剪至 1，B=4、累积 1。第 s 步 q=min(1,s/40)·[0.1+0.45(1+cos(π·max(s−40,0)/460))]。适配器、1D 与 Memory 用 2.5e−5 q，稠密核 1–100 冻结，101–140 再乘 min(1,(s−100)/40)，峰值 3.75e−6。F6 复用 H6 的 100 步断点后一直冻核。每 25 步监控，主评测用第 500 步。
- **损失**　令 t 为单位教师全局向量，d=单位局部教师−单位子网格教师，u=d−t(tᵀd)。目标 t′=normalize(t+0.05u/max(1,‖u‖))。损失为 1−cos(z,t′)+0.50 KL(p_t‖p_z)+0.10[1−cos(z_local,t_local)]。p 以原始单位全局向量对掩码库打分，τ=0.07。无 h14 项，无文本报告参与训练。

实现见 `experiments/loop-v2/com_loop/com_model.py:14-18`、`experiments/loop-v2/com_loop/com_model.py:61-75`、`experiments/loop-v2/com_loop/com_model.py:111-136`、`experiments/loop-v2/com_loop/fold.py:16-76`、`experiments/loop-v2/com_loop/fold.py:77-95`、`experiments/loop-v2/com_loop/fold.py:142-195`、`experiments/loop-v2/com_loop/viewcache.py:16-19`、`experiments/loop-v2/com_loop/viewcache.py:35-74`、`experiments/loop-v2/com_loop/viewcache.py:87-142`、`experiments/loop-v2/com_loop/aligncom.py:19-39`、`experiments/loop-v2/com_loop/aligncom.py:43-75`、`experiments/loop-v2/com_loop/aligncom.py:169-217`、`experiments/loop-v2/com_loop_clean/recover_clean.py:60-103`。

数据见 `outputs/engineer/com-loop-clean/split_disjointness_audit.json`、`outputs/engineer/com-loop-clean/stage_a_clean_folding_audit.json`、`outputs/engineer/com-loop-clean/stage_b1_teacher_cache.json`、`outputs/engineer/com-loop-clean/stage_b_clean_telemetry.json`。

缓存对应 `d9bc695e13d31edf67508687334c55ab731eddcc09bb75b8008bb0167f469229`。表内 encoder 不含任务头，seg 为该阶段登记的含头口径。留出列为各尺度的池化平均余弦。

| ID | 目的索引 | Stage A 候选 | 秩 | encoder | seg | 160³ | 192³ | 两尺度均值 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C001 | [C-A](#goal-c-a) | 6x2-SharedLarge | 24,24,44,48,52,52,64 | 96663168 | 97868763 | 0.965422 | 0.966017 | 0.965719 |
| C002 | [C-A](#goal-c-a) | 6x2-IndepOddEven | 16,16,32,32,32,32,48 | 96670080 | 97875675 | 0.971353 | 0.971799 | 0.971576 |
| C003 | [C-A](#goal-c-a) | 4x3 | 32,32,64,64,72,72,80 | 85003488 | 86209083 | 0.939847 | 0.942935 | 0.941391 |

| ID | 目的索引 | Stage B | 非核可训 | 核参数总量 | 解冻后可训合计 | 本臂执行更新 | 终点 | 末窗总损失 | 终点监控余弦 | 最佳步 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C004 | [C-A](#goal-c-a) | H_6x2 | 6567264 | 53747712 | 60314976 | 500 | 500 | 0.087820 | 0.988087 | 350 |
| C005 | [C-A](#goal-c-a) | F_6x2 | 6567264 | 53747712 | 6567264 | 400 | 500 | 0.088964 | 0.988131 | 350 |
| C006 | [C-A](#goal-c-a) | H_4x3 | 12816576 | 35831808 | 48648384 | 500 | 500 | 0.100369 | 0.978747 | 500 |

### 2.2　P0-1 等预算、共享协方差及无记忆

P0-1 与 C 共用视图库。RRT_SVD 采用算术均值和两侧普通 SVD，Iso_CoM 取 H₀=H₁=I，SharedLarge 改用共享单边因子。SharedCov 保持 H6 秩、奇偶分裂、Memory、REPAIR，仅置 H₀=H₁=(原 H₀+原 H₁)/2。剪枝按 96 窗比较候选，选 [0,1,2,3,5,7,9,11,13,14,15]。它有 99,197,856 个编码参数，比 H6 多 2,527,776。用训练回执的实际更新数区分剪枝与折叠的训练协议。NoMem_StageB 在蒸馏前关门，MemoryOFF 在现成权重上关门，检验的问题不同。

实现见 `outputs/engineer/com-loop-p01/code/nets01.py:11-12`、`outputs/engineer/com-loop-p01/code/nets01.py:67-109`、`outputs/engineer/com-loop-p01/code/nets01.py:119-164`、`outputs/engineer/com-loop-p01/code/train01.py:37-45`、`outputs/engineer/com-loop-p01/code/train01.py:64-116`、`.aris/workbench/outputs/engineer/strategic/sharedcov.py:23-27`、`.aris/workbench/outputs/engineer/strategic/sharedcov.py:45-76`、`.aris/workbench/outputs/engineer/strategic/sharedcov.py:100-119`。

数据见 `outputs/engineer/com-loop-p01/stage_a_p01_audit.json`、`outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json`、`outputs/engineer/com-loop-sharedcov/SHAREDCOV_BENCHMARK.json`、`outputs/engineer/com-loop-clean/4090s-ext/STAGE_E1_CLEAN_ATTRIBUTION_CONTROLS.json`。

| ID | 目的索引 | P0-1 A | 编码器参数 | 192³ Step 0 | 192³ Step 500 | 向量/适配器更新 | 核更新 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C007 | [C-P](#goal-c-p) | RRT_SVD_6x2_clean | 96670080 | 0.80812 | 0.94230 | 500 | 400 |
| C008 | [C-P](#goal-c-p) | Iso_CoM_6x2_clean | 96670080 | 0.87085 | 0.96562 | 500 | 400 |
| C009 | [C-P](#goal-c-p) | SharedLarge_6x2_clean | 96663168 | 0.96602 | 0.98599 | 500 | 400 |
| C010 | [C-P](#goal-c-p) | NonLoop_Pruned11_clean | 99197856 | 0.87388 | 0.95304 | 500 | 400 |

数据见 `outputs/engineer/com-loop-p01/stage_b_p01_telemetry.json`、`outputs/engineer/com-loop-clean/CTRATE_COM_LOOP_CLEAN_BENCHMARK.json`、`outputs/engineer/com-loop-clean/A6000s-ext/CTRATE_NOMEM_STAGEB_BENCHMARK.json`。

| P0-1 训练分组 | 向量/适配 | 核 | 解冻后可训 |
| --- | --- | --- | --- |
| RRT_SVD_6x2_clean | 6567264 | 53747712 | 60314976 |
| Iso_CoM_6x2_clean | 6567264 | 53747712 | 60314976 |
| SharedLarge_6x2_clean | 6560352 | 53747712 | 60308064 |
| NonLoop_Pruned11_clean | 215424 | 98537472 | 98752896 |

首版 clean 与取消记忆的 1,564 卷结果如下。复用参照只列一次，LP 另见 §2.5 的收敛版。

| ID | 目的索引 | clean 原始归档 | ZS18 | ZS16 | LP18 | 结节 | I→R | R→I |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C011 | [C-P](#goal-c-p) | Official_CRM | 80.27 | 81.34 | 84.44 | 67.81 | 51.60 | 53.69 |
| C012 | [C-P](#goal-c-p) | H_6x2_clean | 80.21 | 81.13 | 84.10 | 66.32 | 49.74 | 52.29 |
| C013 | [C-P](#goal-c-p) | F_6x2_clean | 80.18 | 81.11 | 84.12 | 66.33 | 49.74 | 52.36 |
| C014 | [C-P](#goal-c-p) | H_4x3_clean | 79.87 | 80.79 | 83.94 | 64.79 | 49.36 | 50.96 |
| C015 | [C-P](#goal-c-p) | H_6x2_NoMem_StageB_clean | 80.21 | 81.13 | 84.14 | 66.34 | 49.62 | 52.36 |

### 2.3　公平性重跑、因子与损失

以下继承 C 的 seed 17、B4×1 和损失。除另注外，更新 500 步。表中 3.75e−6 是系数，解冻结束时余弦已衰减，实际第 140 步峰值约 3.371513e−6。

实现见 `.aris/workbench/outputs/engineer/refill/arms3.py:8-69`、`.aris/workbench/outputs/engineer/refill/ct3.py:11-68`、`.aris/workbench/outputs/engineer/refill/calibration.py:32-66`、`.aris/workbench/outputs/engineer/refill/svdlow.py:4-16`、`.aris/workbench/outputs/engineer/scaling/close_svd.py:23-86`、`.aris/workbench/outputs/engineer/scaling/close_svd.py:88-102`、`.aris/workbench/outputs/engineer/scaling/close_svd.py:112-162`。

数据见 `outputs/engineer/com-loop-p01c/P0_1C_3D_FAIRNESS_AND_ABLAT_BENCHMARK.json`、`outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_step0.json`、`outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_lora500.json`、`outputs/engineer/com-loop-p01c/SVD_LLM_3D_OFFICIAL_BENCHMARK.json`、`outputs/engineer/com-loop-p01/stage_b_p01_telemetry.json`。

| ID | 目的索引 | 3D 臂 | 部署参数 | 可训量 | 训练差异 |
| --- | --- | --- | --- | --- | --- |
| C016 | [P1c](#goal-p1c) | NonLoop_Pruned11_fairLR | 99197856 | 99197856 | 两处修复，全编码器从首步单组 2.5e−5 q，全局 clip 1 |
| C017 | [P1c](#goal-p1c) | H_6x2_NoREPAIR | 96670080 | 6567264→60314976 | scale=1、offset=0，保留 Memory |
| C018 | [P1c](#goal-p1c) | RRT_SVD_tunedLR | 96670080 | 6567264→60314976 | 7.5e−5/1.125e−5，余弦分母 1960，500 与 2000 为同一轨迹，循环四遍，8000 次曝光 |
| C019 | [P1c](#goal-p1c) | SVD_LLM_3D_500 | 96670080 | 96670080 | 全参同 fairLR。校准同进程峰值不能代替独立训练峰值 |

SVD-LLM 在块 2–13 的 84 个投影上独立分解，注意力秩 190，只有块 2 Q/K 为 191。三 MLP 投影块 2–8 为 389，9–13 为 388。96 例 192³，48 个 Gram 先加 .001 均值对角岭，分解再加 1e−5 相对岭，FP64 Cholesky+SVD。原仓库优化超参用于此处的影像目标，不能视作原语言任务复现。

| ID | 目的索引 | 与全参版同部署预算 | 可训 | 更新 | 差异 |
| --- | --- | --- | --- | --- | --- |
| C020 | [CSVD](#goal-csvd) | official_step0 | 0 | 0 | 直接评估白化分解 |
| C021 | [CSVD](#goal-csvd) | official_lora500 | 1945712 | 500 | 168 个 U/V，按 §7 协议 L，FP16，AdamW 1e−4，100 步线性预热及线性衰减，仅训 r8，合并 |

### 2.4　外部结构

实现见 `.aris/workbench/outputs/engineer/b2026/base26.py:10-53`、`.aris/workbench/outputs/engineer/b2026/base26.py:55-135`、`.aris/workbench/outputs/engineer/b2026/prep26.py:34-79`、`.aris/workbench/outputs/engineer/b2026/prep26.py:123-140`、`.aris/workbench/outputs/engineer/b2026/train26.py:18-35`、`.aris/workbench/outputs/engineer/b2026/train26.py:42-55`、`.aris/workbench/outputs/engineer/b2026/train26.py:102-144`、`.aris/workbench/outputs/engineer/b2026/train26.py:160-165`、`.aris/workbench/outputs/engineer/b2026/muon.py:34-40`、`.aris/workbench/outputs/engineer/b2026/muon.py:228-283`。

数据见 `outputs/engineer/com-loop-b2026/stage_a_2026_audit.json`、`outputs/engineer/com-loop-b2026/stage_b_2026_telemetry.json`、`outputs/engineer/com-loop-b2026/P0_1_2026_BASELINES_BENCHMARK.json`。

RetroRec 保留 0,1,8…15，中间 6 块循环，1728→864 无偏置适配，全部 91,713,312 可训。非 down 二维走 Muon，LR .001，momentum .95，Nesterov，Newton–Schulz 5 次，其余辅助 Adam 5e−5，β=(.9,.95)，ε=1e−8。两组 WD=1e−4，合并 clip=1。步 j 从 1 起，前两步倍率 .001/.5005，第 3–201 步满 LR，再线性下降。m=max(1,ceil(4(1−√(1−min(375,j)/375))))，按 514229+j 抽 λ∼LogNormal(log m−.125,.5)，p=1+Poisson(λ)，无梯度/有梯度循环各 max(0,p−m)/min(m,p)。@r1/2/4/8 共用权重，r4 主评，Nodule 取 2 与 4。

SharVeT 96 例中 seed 2023 取 2,048 token，谱聚类 seed 17。O/FC2 私有秩 288/419，64 原始 Gram，Cholesky 失败 6 组加移位。96,500,189，吸收 σ 后 96,454,080。只训 224 个 σ 和输入缩放向量共 165,917 元素。AdamW .001，β=(.9,.999)，ε=1e−8，WD=.01，clip 1，无预热，LinearLR 末倍率 .8，末更新 LR .0008004。C 损失另加 5×逐层特征 MSE 和 1e−8×注意力缩放向量范数和。以下零基层号对应实际分簇。

| 共享投影 | 各簇的层号→秩 |
| --- | --- |
| Q | 10,13,15→466 · 7,9,11,14→476 · 5→259 · 4→259 · 0,2,3,6→476 · 8→259 · 1→259 · 12→259 |
| K | 11,13→397 · 1,2,3→427 · 6→259 · 0,15→397 · 4,5→397 · 9,10→397 · 14→259 · 7,8,12→427 |
| V | 13,14,15→434 · 0,3,4→434 · 7→259 · 5→259 · 8,9,10→434 · 11→259 · 1,2→407 · 6,12→407 |
| G | 0→288 · 1→288 · 2→288 · 3→288 · 4→288 · 5→288 · 6→288 · 7→288 · 8→288 · 9→288 · 10→288 · 11→288 · 12→288 · 13→288 · 14→288 · 15→288 |
| X | 11→377 · 0,1→515 · 5,7→515 · 8,9,10,12→516 · 14,15→515 · 13→377 · 6→377 · 2,3,4→516 |

| ID | 目的索引 | 外部结构 | 训练参数 | 末步 | 末次 LR | 末次 loss | grad | 监控余弦（按 r） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C022 | [B26](#goal-b26) | RetroRec_2x6x2_clean | 91713312 | 500 | 4.33e-06,2.165e-07 | 0.480658 | 5.1032 | 1=0.73497、2=0.75074、4=0.76704、8=0.76743 |
| C023 | [B26](#goal-b26) | SharVeT_k8_clean | 165917 | 500 | 0.0008004 | 0.128943 | 0.0421 | 0=0.99485 |

实现见 `.aris/workbench/outputs/engineer/concertina/model_con.py:8-53`、`.aris/workbench/outputs/engineer/concertina/train_con.py:24-25`、`.aris/workbench/outputs/engineer/concertina/train_con.py:55-85`、`.aris/workbench/outputs/engineer/defusal/matched.py:13-29`、`.aris/workbench/outputs/engineer/defusal/matched.py:55-109`。

数据见 `outputs/engineer/com-loop-b2026/CONCERTINA_3D_BENCHMARK.json`、`outputs/engineer/com-loop-b2026/CONCERTINA_3D_MATCHED_SCHEDULE_BENCHMARK.json`、`outputs/engineer/com-loop-p01c/STAGEB_LOSS_ABLATION_BENCHMARK.json`。

Concertina 的复现来源见 `CONCERTINA_3D_BENCHMARK.json` 的 `provenance.checklist`，其中列出论文段落与 `myboker/concertina@e81aaada` 源码行。3D 适配用 2…13 的六个相邻对。各对首层锚点，七投影次访普通残差 SVD r64，独立 Norm，逐 token 门偏置 8。无 REPAIR，96,762,696，较 H6 多 92,616。默认臂全训 AdamW β=(.9,.999)，ε=1e−8，WD=.1，clip=1，LR=3e−4 j/500，预算在预热结束时耗尽。matched 同起点，冻结外围，适配 6,659,880，核心 53,747,712，解冻后 60,407,592，用 C 双组日程。训练模式、可训集合和 LR 都变了，不能只归因于 warmup。

NoTangent 从有 REPAIR 的 H6 起点令 t_sub=t_local，保留 KL、ROI。CosOnly 只留干净全局余弦。其余同 C。

| ID | 目的索引 | 500 步终点 | 编码器 | 最终可训 | 末次 LR / 核 | loss | grad / 核 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C024 | [CON](#goal-con) | Concertina_3D | 96762696 | 96762696 | 0.0003 | 0.609061 | 4.63838 | `outputs/engineer/com-loop-b2026/CONCERTINA_3D_BENCHMARK.json` |
| C025 | [CON](#goal-con) | Concertina_matched | 96762696 | 60407592 | 2.5e-06 / 3.75e-07 | 0.092498 | 1.36302 / 1.55482 | `outputs/engineer/com-loop-p01c/defusal/Concertina/stage_b.json` |

| ID | 目的索引 | 500 步终点 | 编码器 | 最终可训 | 末次 LR / 核 | loss | grad / 核 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C026 | [LOSS](#goal-loss) | H6_NoTangent | 96670080 | 60314976 | 2.5e-06 / 3.75e-07 | 0.077858 | 2.05181 / 2.13861 | `outputs/engineer/com-loop-p01c/defusal/NoTangent/stage_b.json` |
| C027 | [LOSS](#goal-loss) | H6_CosOnly | 96670080 | 60314976 | 2.5e-06 / 3.75e-07 | 0.018766 | 0.38404 / 0.40398 | `outputs/engineer/com-loop-p01c/defusal/CosOnly/stage_b.json` |

### 2.5　CT-RATE 首重建与嵌套 LP

首重建 1,564 卷、1,304 人，ZS18/16 为病种宏 AUROC，肺结节为单类 AUROC。短提示 `{abnormality} present` 与 `no {abnormality} present`，固定文本塔。患者分组 5×5 嵌套 LP，训练折标准化，C∈{.01,.1,1,10}，内层取平均 AUROC，外层 OOF。L-BFGS-B，gtol=1e−4、ftol=1e−8、maxcor=8。历史 max_iter=350 的 CRM/H6 只收敛 77/105、70/105。P0-1 上限 2,000 版各 105/105。下表 LP 默认收敛版。检索为影像→报告、报告→影像 R@10，固定去重 Findings_EN 图库，配对按患者簇重抽。

实现见 `outputs/engineer/com-loop-p01/code/ctstats.py:62-123`、`outputs/engineer/com-loop-p01/code/ctstats.py:127-160`、`outputs/engineer/com-loop-p01/code/ctstats.py:281-336`。

数据见 `outputs/engineer/com-loop-clean/CTRATE_COM_LOOP_CLEAN_BENCHMARK.json`、`outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json`、`outputs/engineer/com-loop-b2026/P0_1_2026_BASELINES_BENCHMARK.json`、`outputs/engineer/com-loop-p01c/P0_1C_3D_FAIRNESS_AND_ABLAT_BENCHMARK.json`、`outputs/engineer/com-loop-p01c/SVD_LLM_3D_OFFICIAL_BENCHMARK.json`、`outputs/engineer/com-loop-sharedcov/SHAREDCOV_BENCHMARK.json`。

| ID | 目的索引 | 1,564 臂 | ZS18 | ZS16 | LP18 | 结节 | I→R | R→I | LP18 旧 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C028 | [CT1](#goal-ct1) | Official_CRM | 80.27 | 81.34 | 84.44 | 67.81 | 51.60 | 53.69 | 84.44 | `outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json` |
| C029 | [CT1](#goal-ct1) | H_6x2_clean | 80.21 | 81.13 | 84.10 | 66.32 | 49.74 | 52.29 | 84.10 | `outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json` |
| C030 | [CT1](#goal-ct1) | H_4x3_clean | 79.87 | 80.79 | 83.94 | 64.79 | 49.36 | 50.96 | 83.94 | `outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json` |
| C031 | [CT1](#goal-ct1) | H_6x2_NoMem_StageB_clean | 80.21 | 81.13 | 84.14 | 66.34 | 49.62 | 52.36 | 84.14 | `outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json` |
| C032 | [CT1](#goal-ct1) | RRT_SVD_6x2_clean | 78.59 | 79.56 | 82.94 | 61.27 | 35.29 | 40.86 | 82.94 | `outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json` |
| C033 | [CT1](#goal-ct1) | Iso_CoM_6x2_clean | 79.74 | 80.73 | 83.63 | 64.29 | 45.08 | 48.50 | 83.63 | `outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json` |
| C034 | [CT1](#goal-ct1) | SharedLarge_6x2_clean | 80.15 | 81.05 | 84.05 | 66.07 | 48.72 | 51.43 | 84.05 | `outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json` |
| C035 | [CT1](#goal-ct1) | NonLoop_Pruned11_clean | 79.85 | 80.39 | 83.43 | 63.74 | 44.37 | 46.91 | 83.43 | `outputs/engineer/com-loop-p01/P0_1_EQUAL_BUDGET_BENCHMARK.json` |
| C036 | [CT1](#goal-ct1) | RetroRec_2x6x2_clean@r4 | 54.34 | 54.80 | 71.23 | 51.23 | 0.70 | 1.53 | 71.18 | `outputs/engineer/com-loop-b2026/P0_1_2026_BASELINES_BENCHMARK.json` |
| C037 | [CT1](#goal-ct1) | RetroRec_2x6x2_clean@r2 | 52.11 | 52.65 | 71.06 | 51.18 | 0.77 | 1.46 | 71.03 | `outputs/engineer/com-loop-b2026/P0_1_2026_BASELINES_BENCHMARK.json` |
| C038 | [CT1](#goal-ct1) | SharVeT_k8_clean | 80.36 | 81.42 | 84.35 | 67.79 | 51.79 | 54.22 | 84.35 | `outputs/engineer/com-loop-b2026/P0_1_2026_BASELINES_BENCHMARK.json` |
| C039 | [CT1](#goal-ct1) | H_6x2_NoREPAIR_500 | 80.22 | 81.14 | 84.11 | 66.38 | 49.74 | 52.29 | — | `outputs/engineer/com-loop-p01c/P0_1C_3D_FAIRNESS_AND_ABLAT_BENCHMARK.json` |
| C040 | [CT1](#goal-ct1) | NonLoop_Pruned11_fairLR_500 | 80.04 | 80.53 | 83.54 | 63.40 | 44.88 | 48.04 | — | `outputs/engineer/com-loop-p01c/P0_1C_3D_FAIRNESS_AND_ABLAT_BENCHMARK.json` |
| C041 | [CT1](#goal-ct1) | RRT_SVD_tunedLR_500 | 79.13 | 79.99 | 83.02 | 62.02 | 37.21 | 43.72 | — | `outputs/engineer/com-loop-p01c/P0_1C_3D_FAIRNESS_AND_ABLAT_BENCHMARK.json` |
| C042 | [CT1](#goal-ct1) | RRT_SVD_tunedLR_2000 | 79.39 | 80.31 | 83.40 | 60.88 | 41.50 | 45.32 | — | `outputs/engineer/com-loop-p01c/P0_1C_3D_FAIRNESS_AND_ABLAT_BENCHMARK.json` |
| C043 | [CT1](#goal-ct1) | SVD_LLM_3D_500 | 80.62 | 81.55 | 84.37 | 67.31 | 50.77 | 53.16 | — | `outputs/engineer/com-loop-p01c/P0_1C_3D_FAIRNESS_AND_ABLAT_BENCHMARK.json` |
| C044 | [CT1](#goal-ct1) | SVD_LLM_3D_official_step0 | 80.08 | 81.16 | 84.26 | 67.21 | 50.58 | 52.82 | — | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_OFFICIAL_BENCHMARK.json` |
| C045 | [CT1](#goal-ct1) | SVD_LLM_3D_official_lora500 | 80.30 | 81.32 | 84.33 | 67.57 | 51.47 | 53.36 | — | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_OFFICIAL_BENCHMARK.json` |
| C046 | [CT1](#goal-ct1) | Concertina 默认 | 72.48 | 74.31 | 78.14 | 54.62 | 3.32 | 12.16 | — | `outputs/engineer/com-loop-b2026/CONCERTINA_3D_BENCHMARK.json` |
| C047 | [CT1](#goal-ct1) | Concertina matched | 79.39 | 80.57 | 83.61 | 66.13 | 43.03 | 46.91 | — | `outputs/engineer/com-loop-b2026/CONCERTINA_3D_MATCHED_SCHEDULE_BENCHMARK.json` |
| C048 | [CT1](#goal-ct1) | NoTangent | 80.21 | 81.13 | 84.10 | 66.37 | 49.74 | 52.29 | — | `outputs/engineer/com-loop-p01c/STAGEB_LOSS_ABLATION_BENCHMARK.json` |
| C049 | [CT1](#goal-ct1) | CosOnly | 80.21 | 81.10 | 84.09 | 66.41 | 50.06 | 52.43 | — | `outputs/engineer/com-loop-p01c/STAGEB_LOSS_ABLATION_BENCHMARK.json` |
| C050 | [CT1](#goal-ct1) | SharedCov | 79.21 | 80.27 | 83.44 | 62.94 | 44.57 | 47.91 | — | `outputs/engineer/com-loop-sharedcov/SHAREDCOV_BENCHMARK.json` |

### 2.6　CT-RATE valid_fixed 全量

实现见 `outputs/engineer/com-loop-prep/code/data3039.py:23-50`、`outputs/engineer/com-loop-prep/code/data3039.py:63-80`、`.aris/workbench/outputs/engineer/finale/com_loop_p01c/full3039_maintable.py:40-60`、`.aris/workbench/outputs/engineer/finale/com_loop_p01c/full3039_maintable.py:147-253`。

数据见 `outputs/engineer/com-loop-clean/CTRATE_FULL3039_BENCHMARK.json`、`outputs/engineer/com-loop-p01c/CTRATE_FULL3039_MAINTABLE_BENCHMARK.json`。

原始 HU 转 RAS，线性重采样 2 mm，截断 ±1,000 并除以 1,000，中心 192³。paper 排除 13 检查后取最小 Columns，平局取较小重建号。first 取第一重建，与旧 1,564 影像标签匹配，但 328_a_1 和 628_a_1 的 Findings 有差异。每行四数依次 ZS18 / ZS16 / I→R R10 / R→I R10。配对 10,000 次，seed17，患者簇，去重文本按所对应患者的平均重数，固定图库。

| 切片 | 卷 | 人 | 唯一报告 |
| --- | --- | --- | --- |
| all | 3039 | 1304 | 1505 |
| paper | 1551 | 1294 | 1493 |
| nohead | 2975 | 1294 | 1493 |
| first | 1564 | 1304 | 1505 |
| paired_1 | 1419 | 1182 | 1374 |
| paired_2 | 1419 | 1182 | 1374 |

| ID | 目的索引 | 臂 | all | paper | nohead | first | paired_1 | paired_2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C051 | [CTF](#goal-ctf) | H_6x2_clean | 80.50 / 81.33 / 53.44 / 54.42 | 81.24 / 81.98 / 55.83 / 58.47 | 80.86 / 81.70 / 54.08 / 54.45 | 80.53 / 81.43 / 51.53 / 55.75 | 80.69 / 81.63 / 54.12 / 57.71 | 80.95 / 81.73 / 57.29 / 60.19 |
| C052 | [CTF](#goal-ctf) | Official_CRM | 80.75 / 81.52 / 56.24 / 55.22 | 81.33 / 82.06 / 58.22 / 60.01 | 81.12 / 81.88 / 56.91 / 55.26 | 80.83 / 81.62 / 54.92 / 57.67 | 81.02 / 81.84 / 57.93 / 59.97 | 81.15 / 81.88 / 59.41 / 61.35 |
| C053 | [CTF](#goal-ctf) | H_4x3_clean | 80.12 / 80.96 / 52.35 / 52.62 | 80.88 / 81.68 / 54.29 / 57.07 | 80.48 / 81.33 / 53.01 / 52.58 | 80.18 / 81.09 / 50.32 / 54.55 | 80.36 / 81.30 / 52.71 / 56.70 | 80.57 / 81.37 / 56.45 / 57.86 |
| C054 | [CTF](#goal-ctf) | SharedLarge_6x2_clean | 80.42 / 81.26 / 52.65 / 53.95 | 81.15 / 81.91 / 54.87 / 57.94 | 80.77 / 81.61 / 53.31 / 54.05 | 80.46 / 81.37 / 50.58 / 55.42 | 80.62 / 81.58 / 53.98 / 57.35 | 80.85 / 81.64 / 56.94 / 59.32 |
| C055 | [CTF](#goal-ctf) | RRT_SVD_6x2_clean | 78.91 / 79.80 / 36.53 / 42.99 | 79.71 / 80.55 / 40.30 / 47.02 | 79.26 / 80.15 / 37.01 / 43.13 | 79.10 / 80.07 / 34.65 / 42.92 | 79.28 / 80.30 / 36.65 / 44.83 | 79.26 / 80.07 / 40.03 / 46.22 |
| C056 | [CTF](#goal-ctf) | H6_scaled | 80.54 / 81.36 / 53.54 / 54.55 | 81.26 / 81.99 / 55.51 / 58.81 | 80.89 / 81.71 / 54.12 / 54.59 | 80.58 / 81.45 / 51.41 / 55.88 | 80.72 / 81.64 / 54.19 / 57.71 | 80.97 / 81.74 / 57.93 / 60.26 |
| C057 | [CTF](#goal-ctf) | SharedCov_6x2 | 79.49 / 80.50 / 47.09 / 49.83 | 80.51 / 81.43 / 50.68 / 54.32 | 79.88 / 80.89 / 47.70 / 50.10 | 79.53 / 80.66 / 45.08 / 49.70 | 79.70 / 80.87 / 46.86 / 52.18 | 80.03 / 80.93 / 50.81 / 54.95 |
| C058 | [CTF](#goal-ctf) | Iso_CoM_6x2_clean | 79.95 / 80.91 / 46.10 / 48.77 | 80.72 / 81.62 / 49.71 / 53.58 | 80.31 / 81.27 / 46.79 / 48.89 | 80.05 / 81.10 / 43.48 / 49.50 | 80.21 / 81.30 / 46.30 / 51.60 | 80.39 / 81.26 / 50.74 / 53.28 |
| C059 | [CTF](#goal-ctf) | NonLoop_Pruned11_fairLR_500 | 80.22 / 80.64 / 46.43 / 49.90 | 81.07 / 81.44 / 49.71 / 54.39 | 80.62 / 81.02 / 46.99 / 50.17 | 80.35 / 80.80 / 44.63 / 49.63 | 80.53 / 81.00 / 47.36 / 51.89 | 80.67 / 81.03 / 50.46 / 55.17 |
| C060 | [CTF](#goal-ctf) | RRT_SVD_tunedLR_2000 | 79.72 / 80.49 / 44.06 / 47.18 | 80.45 / 81.15 / 47.45 / 51.91 | 80.05 / 80.81 / 44.57 / 47.29 | 79.86 / 80.68 / 42.14 / 47.24 | 80.05 / 80.89 / 44.33 / 49.78 | 80.05 / 80.76 / 47.78 / 51.75 |
| C061 | [CTF](#goal-ctf) | SVD_LLM_3D_official_step0 | 80.47 / 81.34 / 54.39 / 54.88 | 81.12 / 81.93 / 56.74 / 59.21 | 80.84 / 81.71 / 55.09 / 55.12 | 80.50 / 81.39 / 52.69 / 56.01 | 80.70 / 81.62 / 55.60 / 58.08 | 80.94 / 81.77 / 58.63 / 60.19 |
| C062 | [CTF](#goal-ctf) | SVD_LLM_3D_official_lora500 | 80.70 / 81.50 / 55.35 / 55.08 | 81.31 / 82.08 / 57.19 / 59.68 | 81.06 / 81.87 / 56.17 / 55.32 | 80.74 / 81.56 / 53.84 / 57.21 | 80.94 / 81.78 / 56.66 / 59.24 | 81.13 / 81.92 / 59.41 / 60.48 |
| C063 | [CTF](#goal-ctf) | SVD_LLM_3D_500 | 80.93 / 81.69 / 55.05 / 55.08 | 81.49 / 82.22 / 57.58 / 59.21 | 81.29 / 82.04 / 55.80 / 55.12 | 80.99 / 81.77 / 53.52 / 57.08 | 81.20 / 82.00 / 56.52 / 59.10 | 81.34 / 82.08 / 59.34 / 60.70 |
| C064 | [CTF](#goal-ctf) | RetroRec_2x6x2_clean@r4 | 53.80 / 53.91 / 0.72 / 1.00 | 55.85 / 56.07 / 0.77 / 1.27 | 53.76 / 53.88 / 0.74 / 1.07 | 54.91 / 54.91 / 0.64 / 1.46 | 54.58 / 54.56 / 0.70 / 1.53 | 53.54 / 53.78 / 0.85 / 0.80 |
| C065 | [CTF](#goal-ctf) | SharVeT_k8_clean | 80.81 / 81.62 / 56.27 / 55.02 | 81.40 / 82.15 / 57.96 / 59.95 | 81.16 / 81.96 / 56.94 / 55.12 | 80.83 / 81.67 / 54.73 / 57.48 | 81.00 / 81.87 / 57.43 / 59.17 | 81.25 / 82.02 / 59.90 / 61.21 |
| C066 | [CTF](#goal-ctf) | H6_top_8000_s8000 | 80.90 / 81.60 / 55.71 / 55.02 | 81.52 / 82.20 / 57.45 / 59.68 | 81.26 / 81.97 / 56.44 / 55.06 | 81.01 / 81.74 / 54.48 / 58.01 | 81.18 / 81.94 / 56.87 / 59.83 | 81.28 / 81.97 / 58.84 / 61.06 |
| C067 | [CTF](#goal-ctf) | H6_top_8000_s2000 | 80.72 / 81.45 / 54.85 / 54.88 | 81.39 / 82.07 / 56.74 / 58.34 | 81.08 / 81.82 / 55.50 / 54.86 | 80.77 / 81.55 / 53.77 / 56.94 | 80.92 / 81.74 / 56.66 / 58.88 | 81.15 / 81.85 / 58.07 / 60.26 |
| C068 | [CTF](#goal-ctf) | H6_top_8000_s4000 | 80.86 / 81.56 / 55.74 / 54.29 | 81.50 / 82.17 / 57.70 / 59.41 | 81.22 / 81.93 / 56.44 / 54.45 | 80.98 / 81.71 / 54.54 / 57.48 | 81.15 / 81.91 / 57.22 / 59.46 | 81.23 / 81.91 / 58.99 / 60.92 |
| C069 | [CTF](#goal-ctf) | Concertina 默认 | 72.43 / 73.94 / 2.99 / 9.97 | 73.31 / 74.98 / 3.48 / 12.19 | — | — | — | — |
| C070 | [CTF](#goal-ctf) | Concertina matched | 79.73 / 80.66 / 45.74 / 49.24 | 80.49 / 81.36 / 48.23 / 52.44 | — | — | — | — |
| C071 | [CTF](#goal-ctf) | NoTangent | 80.50 / 81.34 / 53.57 / 54.49 | 81.23 / 81.98 / 56.09 / 58.34 | — | — | — | — |
| C072 | [CTF](#goal-ctf) | CosOnly | 80.51 / 81.32 / 53.18 / 54.55 | 81.25 / 81.97 / 55.58 / 58.74 | — | — | — | — |

| all，本臂−H6 pp | ZS18 | I→R R10 | R→I R10 |
| --- | --- | --- | --- |
| Official_CRM | 0.25 [0.11, 0.39] | 2.80 [1.80, 3.82] | 0.80 [-0.45, 2.08] |
| H_4x3_clean | -0.38 [-0.51, -0.26] | -1.09 [-2.02, -0.16] | -1.79 [-3.02, -0.55] |
| SharedLarge_6x2_clean | -0.08 [-0.13, -0.03] | -0.79 [-1.39, -0.20] | -0.47 [-1.38, 0.45] |
| RRT_SVD_6x2_clean | -1.59 [-1.93, -1.27] | -16.91 [-18.90, -14.97] | -11.43 [-13.58, -9.34] |
| H6_scaled | 0.04 [0.02, 0.06] | 0.10 [-0.29, 0.49] | 0.13 [-0.20, 0.47] |
| SharedCov_6x2 | -1.01 [-1.21, -0.80] | -6.35 [-7.69, -5.05] | -4.58 [-6.25, -2.94] |
| Iso_CoM_6x2_clean | -0.55 [-0.77, -0.34] | -7.34 [-8.72, -5.96] | -5.65 [-7.38, -3.92] |
| NonLoop_Pruned11_fairLR_500 | -0.27 [-0.53, -0.03] | -7.01 [-8.55, -5.52] | -4.52 [-6.30, -2.76] |
| RRT_SVD_tunedLR_2000 | -0.78 [-1.05, -0.51] | -9.38 [-10.96, -7.80] | -7.24 [-9.03, -5.46] |
| SVD_LLM_3D_official_step0 | -0.03 [-0.15, 0.10] | 0.95 [0.00, 1.91] | 0.47 [-0.72, 1.67] |
| SVD_LLM_3D_official_lora500 | 0.20 [0.08, 0.32] | 1.91 [1.02, 2.82] | 0.66 [-0.52, 1.85] |
| SVD_LLM_3D_500 | 0.43 [0.31, 0.56] | 1.61 [0.69, 2.55] | 0.66 [-0.45, 1.83] |
| RetroRec_2x6x2_clean@r4 | -26.70 [-28.08, -25.34] | -52.71 [-55.22, -50.26] | -53.42 [-56.00, -50.78] |
| SharVeT_k8_clean | 0.31 [0.19, 0.43] | 2.83 [1.87, 3.84] | 0.60 [-0.55, 1.78] |
| H6_top_8000_s8000 | 0.40 [0.29, 0.50] | 2.27 [1.35, 3.22] | 0.60 [-0.46, 1.68] |

### 2.7　NoduleMNIST3D B2

实现见 `experiments/loop-v2/com_loop_portable/run_staged_moats.py:181-205`、`experiments/loop-v2/com_loop_portable/run_staged_moats.py:237-291`、`experiments/loop-v2/com_loop_clean/clean_shards.py:45-90`、`outputs/engineer/com-loop-p01/code/nodstats.py:31-87`、`outputs/engineer/com-loop-p01/code/nodstats.py:101-170`。

数据见 `outputs/engineer/com-loop-clean/STAGE_D1_CLEAN_NODULE_BENCHMARK.json`、`outputs/engineer/com-loop-clean/4090s-ext/STAGE_E1_CLEAN_ATTRIBUTION_CONTROLS.json`。

17/29/43，各自重置。28³→64³，均值池化 864 维接线性头。B32×1、300 步，类别权 n/(2n_c) 的 BCE。AdamW β=(.9,.999)，WD=.01，无 clip。1–60 只训头 1e−3，61–300 头 5e−4 余弦至零，编码器 1e−4 min(1,(s−60)/30)，无余弦。每 60 步看 val 165（42 阳性），选 AUROC 最佳后测 test 310（64 阳性）。AP 合并同值。旧准确率按 logit≥0，Youden 只用验证集，平局取较高阈值。S80/S85 为特异性达标的经验 ROC 最大敏感度，非部署阈值。seed17，10,000 次配对重抽。下表按三种子均值，P0-1、B26、Concertina、损失消融各自的 nodule.arms 同名参照只列一次。

| ID | 目的索引 | B2 | AUROC | AP | Acc | bAcc | S80 | S85 | Youden bAcc | 按种子 AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C073 | [NOD](#goal-nod) | Official_S0 | 91.11 | 76.14 | 78.82 | 83.38 | 88.54 | 84.90 | — | 91.20 / 91.65 / 90.47 |
| C074 | [NOD](#goal-nod) | H_6x2_clean | 91.28 | 77.48 | 81.18 | 83.71 | 89.06 | 85.42 | — | 91.43 / 91.47 / 90.95 |
| C075 | [NOD](#goal-nod) | H_4x3_clean | 90.56 | 74.88 | 81.40 | 83.66 | 87.50 | 84.90 | — | 90.66 / 90.45 / 90.58 |
| C076 | [NOD](#goal-nod) | F_6x2_clean | 90.74 | 74.53 | 81.94 | 84.57 | 89.58 | 82.81 | — | 91.13 / 90.55 / 90.54 |
| C077 | [NOD](#goal-nod) | H_6x2_NoMem_StageB_clean | 91.06 | 75.46 | 83.98 | 84.13 | 86.98 | 82.81 | — | 91.17 / 90.68 / 91.33 |
| C078 | [NOD](#goal-nod) | Iso_CoM_6x2_clean | 90.14 | 73.76 | 83.12 | 83.20 | 84.90 | 82.81 | 83.51 | 90.80 / 89.55 / 90.09 |
| C079 | [NOD](#goal-nod) | NonLoop_Pruned11_clean | 91.25 | 75.72 | 84.19 | 84.65 | 88.54 | 83.85 | 83.37 | 92.77 / 89.50 / 91.49 |
| C080 | [NOD](#goal-nod) | RRT_SVD_6x2_clean | 90.60 | 75.01 | 82.80 | 83.96 | 88.02 | 83.33 | 84.58 | 90.53 / 90.96 / 90.33 |
| C081 | [NOD](#goal-nod) | SharedLarge_6x2_clean | 90.64 | 74.92 | 81.18 | 83.33 | 88.54 | 84.90 | 84.92 | 90.81 / 91.32 / 89.80 |
| C082 | [NOD](#goal-nod) | RetroRec_2x6x2_clean@r2 | 84.63 | 62.60 | 80.00 | 78.34 | 76.56 | 68.75 | 77.89 | 83.64 / 87.55 / 82.70 |
| C083 | [NOD](#goal-nod) | RetroRec_2x6x2_clean@r4 | 84.21 | 61.13 | 77.63 | 79.16 | 78.65 | 70.83 | 79.92 | 85.25 / 84.11 / 83.26 |
| C084 | [NOD](#goal-nod) | SharVeT_k8_clean | 77.35 | 51.51 | 69.68 | 70.68 | 63.54 | 53.12 | 69.22 | 77.90 / 77.02 / 77.11 |
| C085 | [NOD](#goal-nod) | Concertina_3D | 88.11 | 69.93 | 83.01 | 81.40 | 84.90 | 78.12 | 82.09 | 87.97 / 88.72 / 87.65 |
| C086 | [NOD](#goal-nod) | Concertina | 90.77 | 75.64 | 82.69 | 84.28 | 88.54 | 82.29 | 84.09 | 91.59 / 91.15 / 89.57 |
| C087 | [NOD](#goal-nod) | NoTangent | 90.82 | 76.45 | 81.72 | 83.86 | 86.46 | 82.29 | 83.33 | 90.22 / 91.50 / 90.73 |
| C088 | [NOD](#goal-nod) | CosOnly | 90.96 | 76.15 | 84.09 | 84.39 | 87.50 | 83.85 | 83.36 | 91.19 / 90.23 / 91.45 |
| C089 | [NOD](#goal-nod) | H_6x2_clean_MemoryOFF | 91.29 | 76.26 | 83.23 | 84.04 | — | — | — | — |
| C090 | [NOD](#goal-nod) | H_6x2_NoREPAIR_500 | 90.63 | 76.13 | 82.37 | 83.11 | — | — | — | 91.27 / 91.09 / 89.54 |
| C091 | [NOD](#goal-nod) | NonLoop_Pruned11_fairLR_500 | 90.89 | 75.79 | 82.26 | 84.39 | — | — | — | 90.35 / 91.57 / 90.74 |
| C092 | [NOD](#goal-nod) | RRT_SVD_tunedLR_500 | 90.62 | 74.76 | 81.72 | 84.05 | — | — | — | 90.45 / 90.82 / 90.61 |
| C093 | [NOD](#goal-nod) | RRT_SVD_tunedLR_2000 | 90.14 | 72.78 | 80.00 | 81.43 | — | — | — | 91.16 / 90.58 / 88.69 |
| C094 | [NOD](#goal-nod) | SVD_LLM_3D_500 | 90.48 | 75.77 | 83.87 | 84.83 | — | — | — | 90.43 / 90.22 / 90.80 |
| C095 | [NOD](#goal-nod) | SVD_LLM_3D_official_step0 | 91.00 | 75.66 | 82.37 | 83.88 | — | — | — | — |
| C096 | [NOD](#goal-nod) | SVD_LLM_3D_official_lora500 | 91.11 | 75.83 | 83.33 | 83.91 | — | — | — | — |
| C097 | [NOD](#goal-nod) | SharedCov | 90.96 | 75.76 | 82.58 | 83.82 | — | — | — | — |

<a id="sec-3"></a>

## 3　COLIPRI · 缩放、机制与压缩率

### 3.1　步数与样本池

实现见 `outputs/engineer/com-loop-scale/code/colscale.py:8-16`、`outputs/engineer/com-loop-scale/code/colscale.py:20-110`、`.aris/workbench/outputs/engineer/scaling/matrix.py:17-74`、`.aris/workbench/outputs/engineer/scaling/matrix.py:79-109`、`.aris/workbench/outputs/engineer/scaling/matrix.py:111-211`、`.aris/workbench/outputs/engineer/scaling/matrix.py:218-242`。

数据见 `outputs/engineer/com-loop-scale/colipri_scaling.json`、`outputs/engineer/distill-scaling/H6_1596_VS_658_QUICK.json`、`outputs/engineer/distill-scaling/H6_top_8000_curve.json`、`outputs/engineer/distill-scaling/EXP_Q_1C_BOUNDARY.json`。

658 池从原 Stage A 出发，B4×1 重播，500 后维持末 LR 2.5e−6/3.75e−7，保留 AdamW 状态。1,596 池另取 32,000 视图，按 C 框架将余弦分母换成 7,960。seed 17，40 步预热、101–140 步解冻。校准与关系库也变，且含 49 例 CT-RATE train_fixed。与 valid_fixed 有别，但不能用作零 CT-RATE 证据，更不能把两条曲线差只归因于人数。三种子 Nodule 同 §2.7。

| ID | 目的索引 | 658 重播 | 步 | 留出 cos | ZS18 | LP18 | 结节 | I→R | R→I |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P001 | [P8](#goal-p8) | col_H6_1000 | 1000 | 0.988269 | 80.22 | 84.11 | 66.29 | 49.68 | 52.23 |
| P002 | [P8](#goal-p8) | col_H6_2000 | 2000 | 0.988298 | 80.23 | 84.17 | 66.27 | 49.55 | 52.43 |
| P003 | [P8](#goal-p8) | col_H6_4000 | 4000 | 0.988264 | 80.22 | 84.19 | 66.25 | 49.94 | 52.09 |
| P004 | [P8](#goal-p8) | col_H6_500 | 500 | 0.988117 | 80.21 | 84.14 | 66.33 | 49.55 | 52.36 |
| P005 | [P8](#goal-p8) | col_H6_8000 | 8000 | 0.988128 | 80.21 | 84.21 | 66.24 | 49.81 | 52.23 |
| P006 | [P8](#goal-p8) | col_RRT_1000 | 1000 | 0.945623 | 78.67 | 82.98 | 61.34 | 36.25 | 42.06 |
| P007 | [P8](#goal-p8) | col_RRT_2000 | 2000 | 0.949778 | 78.80 | 83.06 | 61.28 | 37.40 | 42.99 |
| P008 | [P8](#goal-p8) | col_RRT_4000 | 4000 | 0.954839 | 78.99 | 83.14 | 61.14 | 39.13 | 44.25 |
| P009 | [P8](#goal-p8) | col_RRT_500 | 500 | 0.942290 | 78.60 | 82.94 | 61.27 | 35.36 | 40.80 |
| P010 | [P8](#goal-p8) | col_RRT_8000 | 8000 | 0.960400 | 79.10 | 83.21 | 60.86 | 40.54 | 45.58 |

| ID | 目的索引 | H6 池 | 步 | ZS18 | ZS16 | LP18 | 结节 | I→R | R→I | Nodule AUROC/AP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P011 | [P8](#goal-p8) | 1596 | 500 | 80.28 | 81.22 | 84.17 | 66.62 | 50.19 | 52.03 | 90.63 / 75.74 |
| P012 | [P8](#goal-p8) | 658 | 500 | 80.21 | — | 84.14 | 66.33 | 49.55 | 52.36 | 90.88 / 76.54 |
| P013 | [P8](#goal-p8) | 1596 | 1000 | 80.50 | 81.31 | 84.27 | 65.85 | 50.58 | 52.09 | 90.90 / 75.20 |
| P014 | [P8](#goal-p8) | 658 | 1000 | 80.22 | — | 84.11 | 66.29 | 49.68 | 52.23 | 91.17 / 76.26 |
| P015 | [P8](#goal-p8) | 1596 | 2000 | 80.37 | 81.19 | 84.30 | 65.46 | 50.38 | 52.56 | 90.46 / 74.90 |
| P016 | [P8](#goal-p8) | 658 | 2000 | 80.23 | — | 84.17 | 66.27 | 49.55 | 52.43 | 90.77 / 75.18 |
| P017 | [P8](#goal-p8) | 1596 | 4000 | 80.54 | 81.35 | 84.37 | 65.78 | 50.38 | 52.36 | 91.26 / 76.16 |
| P018 | [P8](#goal-p8) | 658 | 4000 | 80.22 | — | 84.19 | 66.25 | 49.94 | 52.09 | 90.50 / 74.29 |
| P019 | [P8](#goal-p8) | 1596 | 8000 | 80.57 | 81.37 | 84.37 | 66.28 | 50.58 | 52.62 | 91.40 / 77.86 |
| P020 | [P8](#goal-p8) | 658 | 8000 | 80.21 | — | 84.21 | 66.24 | 49.81 | 52.23 | 90.57 / 73.81 |

### 3.2　Q4 无 CT-RATE 训练池

实现见 `.aris/workbench/outputs/engineer/defusal/q4.py:25-81`、`.aris/workbench/outputs/engineer/defusal/q4.py:84-151`、`.aris/workbench/outputs/engineer/defusal/q4.py:161-216`、`.aris/workbench/outputs/engineer/defusal/q4.py:228-267`、`.aris/workbench/outputs/engineer/defusal/q4ct.py:34-82`。

数据见 `outputs/engineer/distill-scaling/ZERO_CTRATE_SCALING_DECONFOUND_BENCHMARK.json`。

重用 clean 起点，三池均为 32,000 视图、B4×1、8,000 步、训练 CT-RATE=0，固定 658 库每行 657 有效键。H6 用 C 的 8k 余弦版，LoRA 用 §7 协议 L 延长到 8,000 步，100 预热后线性衰减，两臂学习率与可训范围有别。四数顺序沿用 §2.6。

| 池 | 来源及人数 | 训练与本池留出交集 |
| --- | --- | --- |
| 658 | hepatic 233、kits 383、lung 42 | 0 |
| 1547 | covid 305、total 500、lung 42、hepatic 163、amos 269、kits 268 | 0 |
| 2373 | kits 285、hepatic 172、lung 42、total 1069、amos 500、covid 305 | 0 |

| ID | 目的索引 | Q4 端点 | 1564 | 3039 | 1551 | Nodule AUROC/AP | 末步 loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P021 | [Q4](#goal-q4) | H6_658_fresh8k | 80.34 / 81.21 / 49.23 / 52.09 | 80.64 / 81.40 / 53.54 / 54.42 | 81.31 / 82.02 / 55.64 / 58.47 | 90.74 / 77.27 | 0.067878 |
| P022 | [Q4](#goal-q4) | H6_1547_zeroCTRATE_8k | 80.48 / 81.32 / 50.38 / 52.62 | 80.82 / 81.50 / 55.31 / 55.15 | 81.46 / 82.12 / 56.93 / 59.41 | 90.33 / 74.46 | 0.187986 |
| P023 | [Q4](#goal-q4) | H6_2373_zeroCTRATE_8k | 80.52 / 81.38 / 50.32 / 53.16 | 80.86 / 81.54 / 55.05 / 55.22 | 81.53 / 82.19 / 57.00 / 59.21 | 90.40 / 75.03 | 0.062873 |
| P024 | [Q4](#goal-q4) | SVD_LLM_LoRA_1547_zeroCTRATE_8k | 80.40 / 81.29 / 51.34 / 53.49 | 80.85 / 81.53 / 56.20 / 55.42 | 81.43 / 82.10 / 58.28 / 59.95 | 91.03 / 76.99 | 0.257156 |

### 3.3　Step 0、Q6 与 Q8

实现见 `.aris/workbench/outputs/engineer/uni3d_comfold/pareto.py:9-58`、`.aris/workbench/outputs/engineer/uni3d_comfold/pareto.py:65-87`、`.aris/workbench/outputs/engineer/defusal/q68.py:37-58`、`.aris/workbench/outputs/engineer/defusal/q68.py:94-146`、`.aris/workbench/outputs/engineer/defusal/q68.py:157-216`、`.aris/workbench/outputs/engineer/defusal/q68.py:244-286`、`.aris/workbench/outputs/engineer/defusal/q68.py:320-429`。

数据见 `outputs/engineer/com-loop-sharedcov/COLIPRI_MULTIRATIO_STEP0_PARETO.json`、`outputs/engineer/com-loop-clean/COM_LOOP_3SEED_CONVERSION_ROBUSTNESS.json`、`outputs/engineer/com-loop-clean/COLIPRI_MULTIRATIO_STEP500_CTRATE_PARETO.json`。

16 次逻辑调用，两端各保留 8−k 块，中间两访跨 k 配对。24 留出，0 步只读。Q6 的 17 复用原 96 例校准兼修复。29/43 各域无放回抽 32，再从余人独立抽 64 修复，并按种子重排 2,000 视图，故种子波动包含修复集变化。Q8 固定 17，复用 k6 的同口径主臂。训练同 C，B4×1，500 步。下表 LP18 单列，四数仍用 §2.6 顺序。CT 按患者、Nodule 按样本在固定种子内配对，10,000 次，seed17。

| ID | 目的索引 | k | 参数 | 减参 % | 七秩 | 方法 | token | pooled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P025 | [P0](#goal-p0) | 6 | 96670080 | 32.91 | 16/16/32/32/32/32/48 | CoM-Fold | 0.981059 | 0.971754 |
| P026 | [P0](#goal-p0) | 6 | 96670080 | 32.91 | 16/16/32/32/32/32/48 | SharedCov | 0.944025 | 0.876643 |
| P027 | [P0](#goal-p0) | 6 | 96670080 | 32.91 | 16/16/32/32/32/32/48 | Iso-CoM | 0.921262 | 0.870745 |
| P028 | [P0](#goal-p0) | 6 | 96670080 | 32.91 | 16/16/32/32/32/32/48 | RRT-SVD | 0.894135 | 0.807986 |
| P029 | [P0](#goal-p0) | 5 | 108166464 | 24.93 | 27/27/54/54/54/54/81 | CoM-Fold | 0.989050 | 0.984558 |
| P030 | [P0](#goal-p0) | 5 | 108166464 | 24.93 | 27/27/54/54/54/54/81 | SharedCov | 0.975319 | 0.954580 |
| P031 | [P0](#goal-p0) | 5 | 108166464 | 24.93 | 27/27/54/54/54/54/81 | Iso-CoM | 0.959583 | 0.947127 |
| P032 | [P0](#goal-p0) | 5 | 108166464 | 24.93 | 27/27/54/54/54/54/81 | RRT-SVD | 0.934472 | 0.896997 |
| P033 | [P0](#goal-p0) | 7 | 85108608 | 40.93 | 8/8/16/16/16/16/24 | CoM-Fold | 0.971741 | 0.952100 |
| P034 | [P0](#goal-p0) | 7 | 85108608 | 40.93 | 8/8/16/16/16/16/24 | SharedCov | 0.903402 | 0.784924 |
| P035 | [P0](#goal-p0) | 7 | 85108608 | 40.93 | 8/8/16/16/16/16/24 | Iso-CoM | 0.880826 | 0.802988 |
| P036 | [P0](#goal-p0) | 7 | 85108608 | 40.93 | 8/8/16/16/16/16/24 | RRT-SVD | 0.855526 | 0.713518 |
| P037 | [P0](#goal-p0) | 8 | 73026432 | 49.32 | 1/1/2/2/2/2/3 | CoM-Fold | 0.950205 | 0.897520 |
| P038 | [P0](#goal-p0) | 8 | 73026432 | 49.32 | 1/1/2/2/2/2/3 | SharedCov | 0.833065 | 0.604183 |
| P039 | [P0](#goal-p0) | 8 | 73026432 | 49.32 | 1/1/2/2/2/2/3 | Iso-CoM | 0.827199 | 0.628483 |
| P040 | [P0](#goal-p0) | 8 | 73026432 | 49.32 | 1/1/2/2/2/2/3 | RRT-SVD | 0.819467 | 0.610930 |

数据见 `outputs/engineer/com-loop-clean/q68/q68_cpu.json`。

可训数按 `q68.py` 的分组计算。k=6 回执中的 6,567,264 个非核参数，扣除 83,808 个 Memory 与 6,248,448 个低秩参数，12 个逻辑层每层余 19,584 个一维参数。其余档保持同一层型，适配组为 83,808+2k×(19,584+Σ rᵢ·(inᵢ+outᵢ))，核心组为 k×8,957,952。Q12 的 k=8 沿用同一参数表。

| k | 单端冻结块 | 部署 | 低秩 A/B | 前 100 步可训 | 新解冻核 | 第 101 步起可训 | 始终固定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 3 | 108166464 | 8786880 | 9066528 | 44789760 | 53856288 | 54310176 |
| 6 | 2 | 96670080 | 6248448 | 6567264 | 53747712 | 60314976 | 36355104 |
| 7 | 1 | 85108608 | 3644928 | 4002912 | 62705664 | 66708576 | 18400032 |
| 8 | 0 | 73026432 | 520704 | 917856 | 71663616 | 72581472 | 444960 |

| Q6 新训练 | 校准 / 修复 | 步 | token 0→500 | 末步 loss | 末步梯度 适配 / 核 | 外围不变 |
| --- | --- | --- | --- | --- | --- | --- |
| k6_CoM-Fold_s29 | 96 / 64 | 500 | 0.980730→0.983461 | 0.084709 | 2.5866 / 2.8025 | True |
| k6_SharedCov_s29 | 96 / 64 | 500 | 0.943064→0.959545 | 0.128849 | 3.5888 / 3.6346 | True |
| k6_CoM-Fold_s43 | 96 / 64 | 500 | 0.980752→0.983211 | 0.129224 | 2.0407 / 2.2186 | True |
| k6_SharedCov_s43 | 96 / 64 | 500 | 0.943084→0.958681 | 0.165982 | 2.3531 / 2.3962 | True |

| ID | 目的索引 | Q6 训练键 | all | paper | LP18 all | LP18 paper | 0→500 留出池化 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P041 | [Q6](#goal-q6) | H_6x2_clean | 80.50 / 81.33 / 53.44 / 54.42 | 81.24 / 81.98 / 55.83 / 58.47 | 84.37 | 84.78 | 复用 |
| P042 | [Q6](#goal-q6) | SharedCov_6x2 | 79.49 / 80.50 / 47.09 / 49.83 | 80.51 / 81.43 / 50.68 / 54.32 | 83.69 | 84.17 | 复用 |
| P043 | [Q6](#goal-q6) | k6_CoM-Fold_s29 | 80.59 / 81.41 / 52.78 / 54.55 | 81.34 / 82.07 / 55.32 / 58.20 | 84.37 | 84.80 | 0.96900→0.98770 |
| P044 | [Q6](#goal-q6) | k6_SharedCov_s29 | 79.50 / 80.51 / 46.30 / 49.77 | 80.44 / 81.37 / 49.39 / 53.78 | 83.68 | 84.16 | 0.86164→0.96663 |
| P045 | [Q6](#goal-q6) | k6_CoM-Fold_s43 | 80.49 / 81.31 / 53.24 / 54.22 | 81.25 / 81.98 / 55.58 / 58.14 | 84.37 | 84.79 | 0.96889→0.98765 |
| P046 | [Q6](#goal-q6) | k6_SharedCov_s43 | 79.47 / 80.44 / 46.07 / 49.63 | 80.45 / 81.33 / 49.58 / 54.19 | 83.67 | 84.15 | 0.86323→0.96626 |

| Q8 新训练 | 校准 / 修复 | 步 | token 0→500 | 末步 loss | 末步梯度 适配 / 核 | 外围不变 |
| --- | --- | --- | --- | --- | --- | --- |
| k5_CoM-Fold_s17 | 96 / 96 | 500 | 0.989055→0.989703 | 0.068976 | 1.7852 / 1.6737 | True |
| k5_SharedCov_s17 | 96 / 96 | 500 | 0.975327→0.981137 | 0.068033 | 1.4223 / 1.2729 | True |
| k5_RRT-SVD_s17 | 96 / 96 | 500 | 0.934483→0.943135 | 0.057414 | 0.8314 / 0.9423 | True |
| k7_CoM-Fold_s17 | 96 / 96 | 500 | 0.971759→0.975088 | 0.067782 | 1.5799 / 1.8658 | True |
| k7_SharedCov_s17 | 96 / 96 | 500 | 0.903415→0.915442 | 0.144245 | 1.9091 / 2.1948 | True |
| k7_RRT-SVD_s17 | 96 / 96 | 500 | 0.855538→0.857651 | 0.223990 | 2.6478 / 3.9192 | True |
| k8_CoM-Fold_s17 | 96 / 96 | 500 | 0.950201→0.956741 | 0.074607 | 0.8240 / 1.0749 | True |
| k8_SharedCov_s17 | 96 / 96 | 500 | 0.833074→0.826420 | 0.522422 | 1.4036 / 2.5763 | True |
| k8_RRT-SVD_s17 | 96 / 96 | 500 | 0.819481→0.799178 | 0.496529 | 1.5645 / 3.1466 | True |

| ID | 目的索引 | Q8 训练键 | all | paper | LP18 all | LP18 paper | 0→500 留出池化 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P047 | [Q8](#goal-q8) | H_6x2_clean | 80.50 / 81.33 / 53.44 / 54.42 | 81.24 / 81.98 / 55.83 / 58.47 | 84.37 | 84.78 | 复用 |
| P048 | [Q8](#goal-q8) | SharedCov_6x2 | 79.49 / 80.50 / 47.09 / 49.83 | 80.51 / 81.43 / 50.68 / 54.32 | 83.69 | 84.17 | 复用 |
| P049 | [Q8](#goal-q8) | k5_CoM-Fold_s17 | 80.58 / 81.44 / 55.48 / 54.68 | 81.26 / 82.07 / 57.70 / 59.41 | 84.52 | 84.89 | 0.98456→0.99213 |
| P050 | [Q8](#goal-q8) | k5_SharedCov_s17 | 80.33 / 81.25 / 53.08 / 54.15 | 81.09 / 81.96 / 55.00 / 58.07 | 84.32 | 84.74 | 0.95467→0.98668 |
| P051 | [Q8](#goal-q8) | k5_RRT-SVD_s17 | 79.87 / 80.69 / 46.53 / 48.70 | 80.64 / 81.44 / 50.48 / 54.39 | 83.86 | 84.19 | 0.89710→0.96864 |
| P052 | [Q8](#goal-q8) | k7_CoM-Fold_s17 | 80.27 / 80.99 / 51.53 / 52.82 | 80.98 / 81.59 / 53.64 / 56.80 | 84.11 | 84.52 | 0.95218→0.98083 |
| P053 | [Q8](#goal-q8) | k7_SharedCov_s17 | 77.69 / 78.75 / 28.66 / 39.00 | 78.92 / 79.97 / 33.33 / 40.99 | 82.50 | 82.91 | 0.78500→0.91859 |
| P054 | [Q8](#goal-q8) | k7_RRT-SVD_s17 | 76.75 / 77.24 / 18.39 / 28.84 | 77.79 / 78.33 / 20.95 / 31.21 | 81.83 | 82.29 | 0.71362→0.88428 |
| P055 | [Q8](#goal-q8) | k8_CoM-Fold_s17 | 79.53 / 80.30 / 45.08 / 48.64 | 80.31 / 81.00 / 47.97 / 52.78 | 83.62 | 84.14 | 0.89744→0.96108 |
| P056 | [Q8](#goal-q8) | k8_SharedCov_s17 | 66.79 / 66.99 / 1.22 / 3.32 | 67.83 / 68.16 / 1.16 / 4.42 | 77.63 | 77.70 | 0.60447→0.77173 |
| P057 | [Q8](#goal-q8) | k8_RRT-SVD_s17 | 65.56 / 65.84 / 1.25 / 2.99 | 67.41 / 67.82 / 1.55 / 4.35 | 77.64 | 77.30 | 0.61102→0.75950 |
| P058 | [Q8](#goal-q8) | H_4x3_clean | 80.12 / 80.96 / 52.35 / 52.62 | 80.88 / 81.68 / 54.29 / 57.07 | 84.05 | 84.45 | 复用 |
| P059 | [Q8](#goal-q8) | RRT_SVD_6x2_clean | 78.91 / 79.80 / 36.53 / 42.99 | 79.71 / 80.55 / 40.30 / 47.02 | 83.15 | 83.50 | 复用 |

### 3.4　Q12 中心单变量

实现见 `.aris/workbench/outputs/engineer/defusal/q12/math12.py:6-89`、`.aris/workbench/outputs/engineer/defusal/q12/b12.py:20-91`、`.aris/workbench/outputs/engineer/defusal/q12/b12.py:92-140`、`.aris/workbench/outputs/engineer/defusal/q12/score12.py:9-92`、`.aris/workbench/outputs/engineer/defusal/q12/score12.py:129-140`。

数据见 `outputs/engineer/com-loop-clean/COLIPRI_CENTER_ONLY_ABLATION_K8_PARTA_CPU.json`、`outputs/engineer/com-loop-clean/COLIPRI_CENTER_ONLY_ABLATION_K8.json`。

96 例 seed17 的正则矩，FP64。平衡与修复前检验 C_new=C_SharedCov+(I−Q_A)(C_H−W_avg)。超额=SharedCov−CoM，中心=SharedCov−OptCenter，子空间=OptCenter−CoM。平方误差闭合是逐投影的局部性质。k8 仅 OptCenter 新训，C 同流 500 步，另外两臂复用 Q8。

| ID | 目的索引 | k | 投影数 | 总超额 | 中心 | 子空间 | 中心 % | 最大 FP64 差 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P060 | [Q12](#goal-q12) | 8 | 56 | 3813.30565 | 3769.32378 | 43.98187 | 98.85 | 2.442490654e-15 |
| P061 | [Q12](#goal-q12) | 5 | 35 | 223.32534 | 189.76695 | 33.55839 | 84.97 | 4.260480857e-15 |
| P062 | [Q12](#goal-q12) | 6 | 42 | 500.74760 | 448.22798 | 52.51962 | 89.51 | 2.803313137e-15 |
| P063 | [Q12](#goal-q12) | 7 | 49 | 1045.11021 | 978.32873 | 66.78148 | 93.61 | 2.844946501e-15 |

| ID | 目的索引 | k8 阶段 | 臂 | all | paper | LP18 all | LP18 paper |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P064 | [Q12](#goal-q12) | step0 | k8_SharedCov_s17 | 61.09 / 61.53 / 0.72 / 2.26 | 60.92 / 61.35 / 0.71 / 2.48 | 76.26 | 76.73 |
| P065 | [Q12](#goal-q12) | step0 | k8_SharedCov_OptCenter_s17 | 77.40 / 78.32 / 27.11 / 39.53 | 78.45 / 79.26 / 31.21 / 40.99 | 82.77 | 83.26 |
| P066 | [Q12](#goal-q12) | step0 | k8_CoM-Fold_s17 | 77.80 / 78.55 / 30.77 / 41.66 | 78.70 / 79.39 / 34.75 / 42.73 | 82.96 | 83.45 |
| P067 | [Q12](#goal-q12) | step500 | k8_SharedCov_s17 | 66.79 / 66.99 / 1.22 / 3.32 | 67.83 / 68.16 / 1.16 / 4.42 | 77.63 | 77.70 |
| P068 | [Q12](#goal-q12) | step500 | k8_SharedCov_OptCenter_s17 | 79.36 / 80.19 / 43.57 / 48.37 | 80.23 / 80.93 / 47.26 / 52.65 | 83.51 | 84.12 |
| P069 | [Q12](#goal-q12) | step500 | k8_CoM-Fold_s17 | 79.53 / 80.30 / 45.08 / 48.64 | 80.31 / 81.00 / 47.97 / 52.78 | 83.62 | 84.14 |

| Nodule 子集 | 配置 | AUROC | AP | Acc | bAcc |
| --- | --- | --- | --- | --- | --- |
| Q8 | k7_CoM-Fold_s17 | 89.04 | 73.83 | 79.14 | 80.31 |
| Q8 | k7_SharedCov_s17 | 89.02 | 74.11 | 77.74 | 80.20 |
| Q8 | k7_RRT-SVD_s17 | 89.31 | 74.11 | 79.68 | 80.84 |
| Q8 | k8_CoM-Fold_s17 | 89.52 | 72.26 | 82.37 | 82.53 |
| Q8 | k8_SharedCov_s17 | 87.87 | 71.56 | 81.51 | 78.14 |
| Q8 | k8_RRT-SVD_s17 | 88.74 | 71.47 | 82.69 | 80.04 |
| Q12 | k8_SharedCov_s17 | 87.87 | 71.56 | 81.51 | 78.14 |
| Q12 | k8_SharedCov_OptCenter_s17 | 89.72 | 74.21 | 80.43 | 81.89 |
| Q12 | k8_CoM-Fold_s17 | 89.52 | 72.26 | 82.37 | 82.53 |

<a id="sec-4"></a>

## 4　3D CT · 下游整卷分割

### 4.1　原生 150 轮及归因对照

**协议 S**　generate_crossval_split(seed=12345,n_splits=5)。KiTS23 F0/F1 各 391/98，Hepatic F0/F1 各 242/61，Lung F0 50/13。Fold1 单独排除本折验证病例后转换，区分转换用去重人数和分割训练人数。CTNormalization 仅拟合训练折，1 mm，各轴 160。seed17，原生前景过采样配置 .33，有序增强，B2×累积1，150 轮×250=37,500 步，75,000 裁块，每轮验证 50 步。全网统一学习率，15 轮线性至 1e−4，余下 offset poly，末轮 1.20976e−6。DropPath 逐逻辑层 0→.2。单卡 AMP，无深监督，KiTS 区域 Dice+BCE，另两库 Dice+CE。fused AdamW、β=(.9,.98)、clip 1 依原生契约与运行记录，外部父类源码未随本地仓库保存。

S0 全参 WD .05。H6 中 A/B 与 Memory D/U 共 6,331,392 参数 WD=0，成功更新后按 .05×LR 向初值插值，余组 WD=.05。SharedCov、折叠 RRT 同样锚定，H6-nativeWD 与 SVD Step 0 全参 WD=.05。Arm 名中的 clean 标识转换数据版本，NoMem 是分割消融。8-view 原网格滑窗，步长 .5、Gaussian、三轴镜像。1-view 单列。NSD 容差 Lung 和 Hepatic 为 2 mm，KiTS 的肾与病灶/病灶/肿瘤各 1.033077/1.132880/1.149820 mm。双空排除，单空得 0。病例配对重抽 10,000 次，seed 17。CI 未包含重复训练方差。

实现见 `experiments/loop-v2/com_loop_stagec/native_prepare.py:40-52`、`experiments/loop-v2/com_loop_stagec/native_prepare.py:64-126`、`experiments/loop-v2/com_loop_stagec/native_train.py:78-111`、`experiments/loop-v2/com_loop_stagec/native_train.py:132-162`、`trainers/colipri_trainer.py:11-40`、`trainers/colipri_trainer.py:79-88`、`experiments/loop-v2/com_loop_stagec/native_eval.py:58-86`、`experiments/loop-v2/com_loop_stagec/native_eval.py:127-161`、`experiments/loop-v2/com_loop_stagec/native_eval.py:184-211`、`experiments/loop-v2/com_loop_stagec/native_eval.py:226-287`、`.aris/workbench/outputs/engineer/refill/fold1.py:4-36`、`.aris/workbench/outputs/engineer/defusal/overflow7.py:105-116`、`.aris/workbench/outputs/engineer/defusal/q3b.py:49-50`、`.aris/workbench/outputs/engineer/defusal/q3b.py:110-122`、`.aris/workbench/outputs/engineer/defusal/q3b.py:205-214`、`.aris/workbench/outputs/engineer/defusal/hepatic_complete.py:57-64`。

数据见 `outputs/engineer/com-loop-clean/A6000s/KITS23_150EP_CLEAN_COM_LOOP_BENCHMARK.json`、`outputs/engineer/com-loop-clean/3090/HEPATIC_150EP_CLEAN_NATIVE_BENCHMARK.json`、`outputs/engineer/com-loop-p02/HEPATIC_FOLD0_SHAREDCOV_BENCHMARK.json`、`outputs/engineer/com-loop-p02/KITS23_FOLD1_150EP_CLEAN_BENCHMARK.json`、`outputs/engineer/com-loop-p15c/H_6x2_fold1_clean_conversion.json`、`outputs/engineer/com-loop-p15c/Hepatic_disjoint.json`。

下表同一参照若有多份回执，仅在同组首次列出。病例级 paired_vs_S0 存在时给出前景 Dice 差与区间。各结构 Dice 按所列次序，KiTS 肾与病灶/病灶/肿瘤，Hepatic 血管/肿瘤，Lung 肿瘤。漏检为阳性病例零重叠，未提供时留空。

数据见 `outputs/engineer/com-loop-clean/A6000s/LUNG_150EP_CLEAN_NATIVE_BENCHMARK.json`、`outputs/engineer/com-loop-clean/4090s/LUNG_H4X3_150EP_CLEAN_NATIVE_BENCHMARK.json`、`outputs/engineer/com-loop-clean/4090s-ext/LUNG_4090_SAMEHOST_S0_VS_H4X3_BENCHMARK.json`、`outputs/engineer/com-loop-clean/4090s-ext/LUNG_4090_SAMEHOST_F6X2_BENCHMARK.json`、`outputs/engineer/com-loop-p02/LUNG_RRT_FETCH_BENCHMARK.json`、`outputs/engineer/com-loop-clean/3090-ext/HEPATIC_H4X3_150EP_CLEAN_NATIVE_BENCHMARK.json`、`outputs/engineer/com-loop-clean/3090-ext/HEPATIC_NOMEM_150EP_CLEAN_NATIVE_BENCHMARK.json`、`outputs/engineer/com-loop-clean/A6000s-ext/KITS23_NOMEM_150EP_CLEAN_BENCHMARK.json`。

| ID | 目的索引 | 组/视图 | 臂 | 例 | FG Dice | NSD | 分区 Dice | 漏检 | 417 T→C % | ΔDice pp [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S001 | [SEG](#goal-seg) | L0 A 8v | S0 | 13 | 73.890 | 76.713 | 73.89 | 1 | — | — |
| S002 | [SEG](#goal-seg) | L0 A 8v | H_6x2_clean | 13 | 74.595 | 77.406 | 74.59 | 1 | — | 0.70 [-0.86, 2.51] |
| S003 | [SEG](#goal-seg) | L0 A 8v | H_6x2_clean_NoMem | 13 | 73.156 | 75.644 | 73.16 | 1 | — | -0.73 [-2.91, 1.09] |
| S004 | [SEG](#goal-seg) | L0 H4 8v | S0 | 13 | 73.890 | 76.713 | 73.89 | 1 | — | — |
| S005 | [SEG](#goal-seg) | L0 H4 8v | H_4x3_clean | 13 | 70.712 | 73.106 | 70.71 | 1 | — | -3.18 [-10.68, 1.50] |
| S006 | [SEG](#goal-seg) | L0 同机 8v | S0 | 13 | 73.983 | 77.453 | 73.98 | 1 | — | — |
| S007 | [SEG](#goal-seg) | L0 同机 8v | H_4x3_clean | 13 | 70.712 | 73.106 | 70.71 | 1 | — | -3.27 [-9.58, 0.73] |
| S008 | [SEG](#goal-seg) | L0 冻核 8v | S0 | 13 | 73.983 | 77.453 | 73.98 | 1 | — | — |
| S009 | [SEG](#goal-seg) | L0 冻核 8v | F_6x2_clean | 13 | 71.927 | 75.276 | 71.93 | 1 | — | -2.06 [-5.61, 0.07] |
| S010 | [SEG](#goal-seg) | L0 RRT 8v | S0 | 13 | 73.983 | 77.453 | 73.98 | 1 | — | — |
| S011 | [SEG](#goal-seg) | L0 RRT 8v | H_6x2_clean | 13 | 74.010 | 77.113 | 74.01 | 1 | — | — |
| S012 | [SEG](#goal-seg) | L0 RRT 8v | RRT_SVD_6x2_clean | 13 | 72.868 | 76.578 | 72.87 | 1 | — | — |
| S013 | [SEG](#goal-seg) | H0 H4 8v | S0 | 61 | 67.871 | 70.336 | 66.31 / 69.43 | 3 | — | — |
| S014 | [SEG](#goal-seg) | H0 H4 8v | H_6x2_clean | 61 | 68.264 | 70.753 | 66.60 / 69.93 | 4 | — | — |
| S015 | [SEG](#goal-seg) | H0 H4 8v | H_4x3_clean | 61 | 67.882 | 70.479 | 66.05 / 69.72 | 4 | — | 0.01 [-0.74, 0.78] |
| S016 | [SEG](#goal-seg) | H0 无记忆 8v | S0 | 61 | 67.871 | 70.336 | 66.31 / 69.43 | 3 | — | — |
| S017 | [SEG](#goal-seg) | H0 无记忆 8v | H_6x2_clean | 61 | 68.264 | 70.753 | 66.60 / 69.93 | 4 | — | — |
| S018 | [SEG](#goal-seg) | H0 无记忆 8v | H_6x2_clean_NoMem | 61 | 67.626 | 70.481 | 66.31 / 68.94 | 4 | — | -0.25 [-1.02, 0.48] |
| S019 | [SEG](#goal-seg) | K0 8v | S0 | 98 | 87.414 | 80.591 | 97.01 / 84.23 / 81.00 | 3 | 19.37 | — |
| S020 | [SEG](#goal-seg) | K0 8v | H_6x2_clean | 98 | 86.924 | 80.096 | 96.66 / 83.63 / 80.49 | 3 | 95.08 | -0.49 [-1.36, 0.33] |
| S021 | [SEG](#goal-seg) | K0 8v | H_4x3_clean | 98 | 87.243 | 79.793 | 97.05 / 83.85 / 80.82 | 2 | 52.32 | -0.17 [-1.03, 0.73] |
| S022 | [SEG](#goal-seg) | K0 8v | H_6x2_clean_NoMem | 98 | 86.635 | 79.901 | 96.65 / 83.16 / 80.09 | 2 | 86.53 | -0.78 [-2.16, 0.35] |
| S023 | [SEG](#goal-seg) | K0 1v | S0 | 98 | 86.838 | 79.542 | 96.48 / 83.39 / 80.64 | 3 | 12.81 | — |
| S024 | [SEG](#goal-seg) | K0 1v | H_6x2_clean | 98 | 86.932 | 79.777 | 96.52 / 83.44 / 80.84 | 3 | 91.91 | 0.09 [-0.89, 1.10] |
| S025 | [SEG](#goal-seg) | K0 1v | H_4x3_clean | 98 | 86.601 | 78.961 | 96.73 / 83.13 / 79.94 | 2 | 57.01 | -0.24 [-0.96, 0.54] |
| S026 | [SEG](#goal-seg) | K0 1v | H_6x2_clean_NoMem | 98 | 86.362 | 79.248 | 96.34 / 82.70 / 80.05 | 2 | 87.11 | -0.48 [-1.89, 0.74] |

数据见 `outputs/engineer/com-loop-stagec/HEPATIC_FOLD0_ATTRIBUTION_COMPLETE_BENCHMARK.json`。

| ID | 目的索引 | 组/视图 | 臂 | 例 | FG Dice | NSD | 分区 Dice | 漏检 | 417 T→C % | ΔDice pp [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S027 | [Q3b](#goal-q3b) | H0 8v | S0 | 61 | 67.871 | 70.336 | 66.31 / 69.43 | 3 | — | — |
| S028 | [Q3b](#goal-q3b) | H0 8v | H_6x2_clean | 61 | 68.264 | 70.753 | 66.60 / 69.93 | 4 | — | 0.39 [-0.39, 1.20] |
| S029 | [Q3b](#goal-q3b) | H0 8v | SharedCov_6x2 | 61 | 67.509 | 70.086 | 66.11 / 68.91 | 4 | — | -0.36 [-1.27, 0.48] |
| S030 | [Q3b](#goal-q3b) | H0 8v | RRT_SVD_6x2_clean | 61 | 67.108 | 69.998 | 65.25 / 68.96 | 4 | — | -0.76 [-1.92, 0.24] |
| S031 | [Q3b](#goal-q3b) | H0 8v | SVD_LLM_3D_official_step0_nativeWD | 61 | 67.454 | 70.091 | 66.44 / 68.47 | 6 | — | -0.42 [-1.51, 0.55] |

数据见 `outputs/engineer/com-loop-stagec/KITS23_FOLD0_ATTRIBUTION_MATRIX_BENCHMARK.json`。

| ID | 目的索引 | 组/视图 | 臂 | 例 | FG Dice | NSD | 分区 Dice | 漏检 | 417 T→C % | ΔDice pp [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S032 | [Q7](#goal-q7) | K0 8v | S0 | 98 | 87.414 | 80.591 | 97.01 / 84.23 / 81.00 | 3 | 19.37 | — |
| S033 | [Q7](#goal-q7) | K0 8v | H_6x2_clean | 98 | 86.924 | 80.096 | 96.66 / 83.63 / 80.49 | 3 | 95.08 | -0.49 [-1.36, 0.33] |
| S034 | [Q7](#goal-q7) | K0 8v | H_4x3_clean | 98 | 87.243 | 79.793 | 97.05 / 83.85 / 80.82 | 2 | 52.32 | — |
| S035 | [Q7](#goal-q7) | K0 8v | RRT_SVD_6x2_clean | 98 | 86.582 | 79.505 | 96.48 / 83.36 / 79.91 | 2 | 96.29 | — |
| S036 | [Q7](#goal-q7) | K0 8v | SharedCov_6x2 | 98 | 87.650 | 80.201 | 96.92 / 84.37 / 81.67 | 1 | 69.52 | 0.24 [-1.00, 1.73] |
| S037 | [Q7](#goal-q7) | K0 8v | H_6x2_clean_nativeWD | 98 | 87.294 | 80.317 | 96.67 / 83.84 / 81.37 | 3 | 58.64 | -0.12 [-0.80, 0.61] |
| S038 | [Q7](#goal-q7) | K0 8v | SVD_LLM_3D_official_step0_nativeWD | 98 | 88.043 | 80.822 | 97.31 / 84.84 / 81.98 | 1 | 58.60 | 0.63 [-0.51, 2.09] |

数据见 `outputs/engineer/com-loop-p01/KITS23_P01_PHASEB_BENCHMARK.json`、`outputs/engineer/com-loop-p02/KITS23_FOLD1_COMPETITORS_BENCHMARK.json`、`outputs/engineer/com-loop-p02/HEPATIC_FOLD1_150EP_CLEAN_BENCHMARK.json`。

| ID | 目的索引 | 组/视图 | 臂 | 例 | FG Dice | NSD | 分区 Dice | 漏检 | 417 T→C % | ΔDice pp [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S039 | [SF](#goal-sf) | K0 P0-1 8v | S0 | 98 | 87.414 | 80.591 | 97.01 / 84.23 / 81.00 | 3 | 19.37 | — |
| S040 | [SF](#goal-sf) | K0 P0-1 8v | H_6x2_clean | 98 | 86.924 | 80.096 | 96.66 / 83.63 / 80.49 | 3 | 95.08 | -0.49 [-1.36, 0.33] |
| S041 | [SF](#goal-sf) | K0 P0-1 8v | SharedLarge_6x2_clean | 98 | 86.814 | 79.806 | 96.33 / 83.33 / 80.78 | 2 | 88.43 | -0.60 [-1.84, 0.63] |
| S042 | [SF](#goal-sf) | K0 P0-1 8v | RRT_SVD_6x2_clean | 98 | 86.582 | 79.505 | 96.48 / 83.36 / 79.91 | 2 | 96.29 | -0.83 [-2.29, 0.48] |
| S043 | [SF](#goal-sf) | K0 P0-1 1v | S0 | 98 | 86.838 | 79.542 | 96.48 / 83.39 / 80.64 | 3 | 12.81 | — |
| S044 | [SF](#goal-sf) | K0 P0-1 1v | H_6x2_clean | 98 | 86.932 | 79.777 | 96.52 / 83.44 / 80.84 | 3 | 91.91 | 0.09 [-0.89, 1.10] |
| S045 | [SF](#goal-sf) | K0 P0-1 1v | SharedLarge_6x2_clean | 98 | 86.626 | 79.270 | 96.37 / 83.14 / 80.36 | 1 | 90.91 | -0.21 [-1.35, 1.03] |
| S046 | [SF](#goal-sf) | K0 P0-1 1v | RRT_SVD_6x2_clean | 98 | 86.311 | 78.769 | 96.40 / 82.54 / 79.99 | 3 | 86.67 | -0.53 [-1.96, 1.03] |
| S047 | [SF](#goal-sf) | K1 8v | S0_fold1 | 98 | 86.896 | 78.208 | 95.99 / 83.08 / 81.62 | 2 | — | — |
| S048 | [SF](#goal-sf) | K1 8v | H_6x2_fold1_clean | 98 | 85.721 | 76.727 | 95.31 / 81.12 / 80.73 | 2 | — | -1.18 [-2.88, 0.02] |
| S049 | [SF](#goal-sf) | K1 8v | RRT_SVD_fold1_clean | 98 | 84.946 | 76.242 | 94.73 / 80.12 / 79.99 | 2 | — | -1.95 [-3.60, -0.65] |
| S050 | [SF](#goal-sf) | K1 8v | SharedLarge_fold1_clean | 98 | 85.951 | 77.008 | 95.52 / 81.80 / 80.54 | 2 | — | -0.94 [-2.22, -0.01] |
| S051 | [SF](#goal-sf) | H1 8v | S0 | 61 | 67.971 | 71.599 | 63.77 / 72.17 | 2 | — | — |
| S052 | [SF](#goal-sf) | H1 8v | H_6x2_fold1_clean | 61 | 68.190 | 71.373 | 63.59 / 72.79 | 1 | — | 0.22 [-0.89, 1.55] |

数据见 `outputs/engineer/com-loop-p02/HEPATIC_FOLD0_FOLD1_150EP_BENCHMARK.json`。

| Hepatic 两折等权 | FG Dice | NSD | 血管 Dice | 肿瘤 Dice |
| --- | --- | --- | --- | --- |
| S0 | 67.921 | 70.967 | 65.043 | 70.800 |
| H_6x2 | 68.227 | 71.063 | 65.090 | 71.363 |

H6−S0 肝脏两折等权 Dice +.306、NSD +.096 pp。KiTS 两折均值方向为负，F0 的 H6−S0 −.490 pp，F1 −1.175 pp。Hepatic F0 SharedCov 训练流仅确认至第 40 轮一致，45 轮首次检查出差异，不能单独归因为中心或协方差。

| 合同步数 37,500 | 臂 | 实测总参数 | 成功更新 | AMP 跳过 |
| --- | --- | --- | --- | --- |
| Q3b | S0 | 145291131 | 37487 | 13 |
| Q3b | H_6x2_clean | 97875675 | 37486 | 14 |
| Q3b | SharedCov_6x2 | 97875675 | 37487 | 13 |
| Q3b | RRT_SVD_6x2_clean | 97875675 | 37485 | 15 |
| Q3b | SVD_LLM_3D_official_step0_nativeWD | 97875675 | 37485 | 15 |
| Q7 | SharedCov_6x2 | 97875675 | 37484 | 16 |
| Q7 | H_6x2_clean_nativeWD | 97875675 | 37485 | 15 |
| Q7 | SVD_LLM_3D_official_step0_nativeWD | 97875675 | 37486 | 14 |

Q7 设计第 241–243 行为 97,876,540，三臂 checks.parameters 均为 97,875,675，相差 865。SVD 单臂中间文件与最终步数不同，采用归因矩阵的 checks。

数据见 `outputs/engineer/com-loop-clean/4090s-ext/LUNG_MULTISEED_S29_S43_CLEAN_BENCHMARK.json`。

| ID | 目的索引 | 组/视图 | 臂 | 例 | FG Dice | NSD | 分区 Dice | 漏检 | 417 T→C % | ΔDice pp [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S053 | [LS](#goal-ls) | 17 A6000s | S0 | 13 | 73.890 | 76.713 | 73.89 | 1 | — | — |
| S054 | [LS](#goal-ls) | 17 A6000s | H_6x2_clean | 13 | 74.595 | 77.406 | 74.59 | 1 | — | — |
| S055 | [LS](#goal-ls) | 29 4090s | S0 | 13 | 75.058 | 78.381 | 75.06 | 1 | — | — |
| S056 | [LS](#goal-ls) | 29 4090s | H_6x2_clean | 13 | 69.397 | 72.960 | 69.40 | 1 | — | — |
| S057 | [LS](#goal-ls) | 43 4090s | S0 | 13 | 73.577 | 76.676 | 73.58 | 1 | — | — |
| S058 | [LS](#goal-ls) | 43 4090s | H_6x2_clean | 13 | 72.687 | 75.225 | 72.69 | 1 | — | — |

Lung seed17 复用 A6000s，29/43 为另一主机，单种子内同机配对。三种子固定并对同组病例一起重抽，前景 Dice 均值 S0 74.175、H6 72.226，差 −1.949 [−5.455,+.794] pp，单看 seed17 的 +.705 pp 会掩盖方向变化。

<a id="sec-5"></a>

## 5　KV 探针与端到端效率

### 5.1　局部近似与真实迁移

实现见 `outputs/engineer/com-loop-kv/code/probes.py:3-70`、`outputs/engineer/com-loop-kv/r2/pilot.py:9-74`、`outputs/engineer/com-loop-kv/r2/pilot.py:97-101`、`outputs/engineer/com-loop-kv/r2/pilot.py:176-242`、`outputs/engineer/com-loop-kv/r3/pilot2_core.py:12-71`。

数据见 `outputs/engineer/com-loop-kv/kv_diagnostics_r1.json`、`outputs/engineer/com-loop-kv/pilot1_gate1a.json`、`outputs/engineer/com-loop-kv/r3/pilot2_eager.json`、`outputs/engineer/com-loop-kv/r3/pilot2_gate2a.json`。

R1 用 24 留出 CT，160³/192³，原版、H6 和 H4。跨圈 K、V、输出低相似，近邻 2³ 内 K 约 .97、V 约 .92–.94。Pilot-1 在 H6 上验证 P0 打包 QKV 和 Gate/Up，diag 块对角，ax/qkv 仅训练时重算。P0off 去读出。P1c 中心，P1a Haar，P1b 精确差，系数 1。P2plain 宽 72，pad 补 80，P2 对合并八点加 ln8，mix 混入 .1 V1。P3 数据门未开。Pilot-2 的 D0 按层瞬时合成 C+BA，共享转换。D6、D10、D12 对末 6/10/12 个中段块做同圈八叉树 KV，活跃比例 10/15/20%。仅零步 BF16 Flash，数据驻卡。160³ B2 为读出反传 VJP，不含优化器。峰值含同进程驻留项。

| ID | 目的索引 | K1 方法 | 192 B1 ms | 192 B4 | 160 B1 | 160 B2 VJP | 峰值 MiB | dense | p01 均值 | 池化对教师 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K001 | [K1](#goal-k1) | P1a | 74.43 | 350.84 | 37.20 | 255.60 | 17890 | 0.96790 | 0.86416 | 0.87010 |
| K002 | [K1](#goal-k1) | P1b | 77.33 | 359.91 | 38.76 | 267.03 | 18154 | 0.96769 | 0.86553 | 0.87551 |
| K003 | [K1](#goal-k1) | P0off | 88.33 | — | 42.67 | — | — | 1.00000 | 1.00000 | 0.98809 |
| K004 | [K1](#goal-k1) | P2mix | 77.75 | 364.79 | 38.85 | 264.33 | 18412 | 0.99332 | 0.95783 | 0.96261 |
| K005 | [K1](#goal-k1) | CRM | 78.41 | 367.43 | 38.37 | 260.02 | 16751 | 0.98341 | 0.92000 | 1.00000 |
| K006 | [K1](#goal-k1) | P0diag | 89.44 | 411.68 | 43.27 | 293.72 | 18113 | 1.00000 | 1.00000 | 0.98809 |
| K007 | [K1](#goal-k1) | P2plain | 77.22 | — | 38.43 | — | — | 0.98785 | 0.93913 | 0.95717 |
| K008 | [K1](#goal-k1) | P0 | 89.08 | 411.06 | 42.93 | 292.28 | 18107 | 1.00000 | 1.00000 | 0.98809 |
| K009 | [K1](#goal-k1) | P2 | 77.56 | 364.44 | 38.69 | 263.23 | 18410 | 0.99327 | 0.95752 | 0.96253 |
| K010 | [K1](#goal-k1) | P1c | 73.92 | 347.51 | 36.93 | 254.07 | 17888 | 0.96926 | 0.86907 | 0.86927 |
| K011 | [K1](#goal-k1) | H6 | 89.13 | 427.63 | 44.06 | 300.82 | 20006 | 1.00000 | 1.00000 | 0.98809 |
| K012 | [K1](#goal-k1) | P2pad | 77.56 | — | 38.68 | — | — | 0.98785 | 0.93913 | 0.95717 |
| K013 | [K1](#goal-k1) | P0qkv | — | — | — | 297.28 | 18056 | — | — | — |
| K014 | [K1](#goal-k1) | P0ax | — | — | — | 295.00 | 18685 | — | — | — |

| ID | 目的索引 | K2 方法 | 192 B1 ms | 192 B4 | 160 B1 | 160 B2 VJP | 峰值 MiB | dense | p01 均值 | 池化对教师 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K015 | [K2](#goal-k2) | D6_r20 | 69.15 | 319.52 | 35.28 | 233.62 | 15834 | 0.99322 | 0.95716 | 0.96260 |
| K016 | [K2](#goal-k2) | D10_r10 | 59.46 | 279.14 | 31.05 | 206.27 | 15671 | 0.98000 | 0.90449 | 0.93794 |
| K017 | [K2](#goal-k2) | D10_r15 | 60.77 | 284.88 | 31.62 | 213.32 | 15713 | 0.98547 | 0.92421 | 0.94881 |
| K018 | [K2](#goal-k2) | CRM | 78.89 | 364.47 | 38.43 | 259.22 | 16372 | 0.98341 | 0.92000 | 1.00000 |
| K019 | [K2](#goal-k2) | D12_r20 | 58.37 | 274.20 | 30.90 | 205.74 | 15711 | 0.98830 | 0.93859 | 0.96008 |
| K020 | [K2](#goal-k2) | D6_r15 | 68.39 | 316.52 | 34.81 | 232.52 | 15807 | 0.99129 | 0.94657 | 0.95293 |
| K021 | [K2](#goal-k2) | D0 | 79.85 | 364.62 | 39.56 | 261.68 | 15952 | 0.99999 | 0.99995 | 0.98808 |
| K022 | [K2](#goal-k2) | H6 | 89.32 | 427.10 | 43.72 | 299.34 | 19626 | 1.00000 | 1.00000 | 0.98809 |
| K023 | [K2](#goal-k2) | D10_r20 | 62.04 | 289.71 | 32.42 | 215.17 | 15752 | 0.98885 | 0.93922 | 0.95942 |
| K024 | [K2](#goal-k2) | D6_r10 | 67.57 | 313.19 | 34.45 | 228.38 | 15785 | 0.98805 | 0.93547 | 0.94408 |
| K025 | [K2](#goal-k2) | D12_r15 | 56.82 | 268.30 | 30.00 | 203.60 | 15664 | 0.98440 | 0.92056 | 0.94840 |
| K026 | [K2](#goal-k2) | D12_r10 | 55.19 | 261.48 | 29.25 | 195.11 | 15615 | 0.97769 | 0.89577 | 0.93494 |

| Pilot-2 同场 192³ B1 | 均值 ms | 中位 ms | 峰值 MiB |
| --- | --- | --- | --- |
| CRM_eager | 78.960 | 78.992 | 2168.0 |
| CRM_inductor | 59.966 | 59.914 | 1812.5 |
| D6_r20_eager | 69.515 | 69.517 | 2639.9 |
| D6_r20_inductor | 51.130 | 51.061 | 1886.9 |

上述编译计时为静态编码器，读出在图外，预热 3 次去冷启动。两臂编译对比只有 192³ B1。D6_r20 留出 Lung p01 中位 .95614。

数据见 `outputs/engineer/com-loop-kv/r3/STAGE2B_D6R20_BENCHMARK.json`。

实现见 `outputs/engineer/com-loop-kv/r3/stage2b/train_d6.py:20-155`、`outputs/engineer/com-loop-kv/r4/wfsolve.py:7-52`、`outputs/engineer/com-loop-kv/r4/train4.py:17-65`、`outputs/engineer/com-loop-kv/r4/train4.py:85-151`、`outputs/engineer/com-loop-kv/r4/ops4.py:19-43`。

D6_r20 从原 Stage A 出发，保留 Memory，第二访 6 块、每头一个 ln8 起点的可训标量，新增 72 走适配组，按 C 跑 500 步。相对 H6 双向检索 −4.99/−3.99 pp，肺结节 −2.05 pp，Nodule 三种子 AUROC −.13 pp。

| ID | 目的索引 | Stage 2B，1,564 | ZS18 | ZS16 | LP18 | 结节 | I→R | R→I |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K027 | [K2B](#goal-k2b) | Official_CRM | 80.27 | 81.34 | 84.44 | 67.81 | 51.60 | 53.69 |
| K028 | [K2B](#goal-k2b) | H_6x2_clean | 80.21 | 81.13 | 84.10 | 66.32 | 49.74 | 52.29 |
| K029 | [K2B](#goal-k2b) | D6_r20_stageb_clean | 79.70 | 80.49 | 83.43 | 64.27 | 44.76 | 48.31 |

数据见 `outputs/engineer/com-loop-kv/r4/R4_ZERO_DROP_BENCHMARK.json`、`outputs/engineer/com-loop-kv/r4/r4_0_both.json`、`outputs/engineer/com-loop-kv/r4/r4_1.json`、`outputs/engineer/com-loop-kv/r4/r4_2.json`。

| ID | 目的索引 | R4，相对各自原版 pp | ZS18 | ZS16 | LP18 | 结节 | I→R | R→I |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K030 | [K4](#goal-k4) | h6 D0 | -0.00080 | -0.00050 | 0.00287 | 0.00595 | -0.06394 | 0.06645 |
| K031 | [K4](#goal-k4) | h4 D0 | -0.00822 | -0.00886 | -0.00069 | 0.00033 | -0.19182 | -0.06645 |
| K032 | [K4](#goal-k4) | H6 Focal | 0.01534 | 0.01502 | 0.01729 | -0.03634 | 0.00000 | 0.00000 |

R4-0 中 h6、h4 均为 identical=false。有限精度改变了运算顺序，不能宣称 1,564 卷逐位零误差。R4-1 用 48 个矩，在 42 个位置精确离散配秩，白化尾和从 400.3951 降到 314.5199。按六槽七投影，秩为 27/30/24/4/40/29/4、32/33/33/4/46/37/4、36/38/39/4/46/39/4、48/47/49/5/49/43/4、55/54/56/7/51/46/4、59/58/61/4/51/45/4。监控未过，未代入 Focal。后者沿用 C 原秩，同窗在线教师，另加 .20×12 头池化空间 KL 与 .10×块 13 最显著 32 查询的 QK 关系 KL，按 √d 缩放，训练 500 步。三种子 Nodule AUROC 89.74%，相对 H6 −1.55 pp。

| ID | 目的索引 | R4-1 起点 | 192 mean | 192 p10 | 160 mean | 160 p10 |
| --- | --- | --- | --- | --- | --- | --- |
| K033 | [K4](#goal-k4) | fixed | 0.971799 | 0.952931 | 0.971353 | 0.939900 |
| K034 | [K4](#goal-k4) | fixed_d0 | 0.971816 | 0.953017 | 0.971404 | 0.940058 |
| K035 | [K4](#goal-k4) | wf | 0.968732 | 0.949254 | 0.963091 | 0.922798 |
| K036 | [K4](#goal-k4) | wf_d0 | 0.968887 | 0.949602 | 0.963196 | 0.923422 |

### 5.2　完整更新、显存与编译

数据见 `outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json`、`outputs/engineer/com-loop-p14/SVD_VS_H6D0_EFFICIENCY_BENCHMARK.json`、`outputs/engineer/com-loop-p01c/SVD_VS_H6D0_EFFICIENCY_4090S_BENCHMARK.json`。

实现见 `outputs/engineer/com-loop-p14/code/bench14.py:19-135`、`outputs/engineer/com-loop-p14/code/lung14.py:31-127`、`.aris/workbench/outputs/engineer/strategic/efficiency.py:20-116`、`.aris/workbench/outputs/engineer/strategic/efficiency.py:141-167`。

P1-4 用 FP32 主权重，FP16 AMP、TF32 关，默认 SDPA，cuDNN benchmark 关。compile 为 Inductor fullgraph、dynamic=False、禁混序归约，优化器图外。驻卡 192³ 编码含投影与 AttentionPool1D，训练 160³ B2 同初始 Lung 解码器，Dice+CE，fused AdamW LR=1e−4，β=(.9,.98)，WD=.05，clip=1。预热 6、同步测 40 次有效更新，延迟 P50/P95 ms。Lung 13 卷只跑一次 8-view。NonLoop 用 Stage B 编码器接 S0 头，仅计时。

| ID | 目的索引 | FP16 模式 | 臂 | B1 | B4 | 完整 B2 | 峰值 MiB | Lung s | Dice/NSD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K037 | [PERF](#goal-perf) | eager | S0 | 78.72 / 79.18 | 378.70 / 379.20 | 272.35 / 273.03 | 17472.7 | 465.74 | 73.8902 / 76.7134 |
| K038 | [PERF](#goal-perf) | eager | H6 | 88.99 / 89.13 | 441.24 / 441.48 | 309.03 / 309.75 | 20209.3 | 495.47 | 74.5949 / 77.4053 |
| K039 | [PERF](#goal-perf) | eager | H6_D0 | 79.50 / 79.69 | 378.89 / 383.34 | 271.01 / 271.39 | 16539.5 | 476.39 | 74.5953 / 77.4056 |
| K040 | [PERF](#goal-perf) | eager | NonLoop_Pruned11 | 54.51 / 54.84 | 269.42 / 269.68 | 191.61 / 192.02 | 12380.8 | 402.29 | — |
| K041 | [PERF](#goal-perf) | compile | S0 | 60.14 / 60.32 | 258.52 / 259.38 | 197.15 / 197.44 | 11369.2 | 445.65 | 73.8901 / 76.7131 |
| K042 | [PERF](#goal-perf) | compile | H6 | 68.58 / 68.66 | 291.71 / 292.97 | 213.19 / 214.68 | 11123.7 | 469.73 | 74.5948 / 77.4061 |
| K043 | [PERF](#goal-perf) | compile | H6_D0 | 60.36 / 60.58 | 256.45 / 257.41 | 197.85 / 198.16 | 11141.8 | 436.14 | 74.5942 / 77.4050 |
| K044 | [PERF](#goal-perf) | compile | NonLoop_Pruned11 | 41.17 / 41.26 | 182.92 / 183.54 | 137.69 / 138.23 | 7990.1 | 335.77 | — |

下表改为 BF16 eager，seed17，无重算。每臂每工作负载独立进程，同训练步，预热 6 次后显式重置，40 次，每行同时列 allocated/reserved 峰值 MiB。

| ID | 目的索引 | 硬件 | 臂 | 工作负载 | P50 / P95 ms | allocated | reserved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K045 | [PERF](#goal-perf) | PRO 6000 | H6_D0 | B1 | 79.20 / 79.73 | 1071.0 | 1412.0 |
| K046 | [PERF](#goal-perf) | PRO 6000 | H6_D0 | B4 | 364.37 / 364.66 | 3062.7 | 4326.0 |
| K047 | [PERF](#goal-perf) | PRO 6000 | H6_D0 | AdamW_B2 | 270.47 / 270.69 | 16513.8 | 17714.0 |
| K048 | [PERF](#goal-perf) | PRO 6000 | SVD_LLM_3D | B1 | 80.33 / 80.58 | 982.2 | 1264.0 |
| K049 | [PERF](#goal-perf) | PRO 6000 | SVD_LLM_3D | B4 | 370.07 / 370.31 | 2702.0 | 3748.0 |
| K050 | [PERF](#goal-perf) | PRO 6000 | SVD_LLM_3D | AdamW_B2 | 275.02 / 275.26 | 17566.6 | 18808.0 |
| K051 | [PERF](#goal-perf) | PRO 6000 | S0 | B1 | 78.62 / 78.73 | 1160.2 | 1484.0 |
| K052 | [PERF](#goal-perf) | PRO 6000 | S0 | B4 | 364.61 / 364.76 | 2880.0 | 3990.0 |
| K053 | [PERF](#goal-perf) | PRO 6000 | S0 | AdamW_B2 | 270.43 / 270.66 | 17474.2 | 18988.0 |
| K054 | [PERF](#goal-perf) | 4090s | H6_D0 | B1 | 171.61 / 171.74 | 1071.0 | 1412.0 |
| K055 | [PERF](#goal-perf) | 4090s | H6_D0 | B4 | 713.28 / 713.86 | 3062.7 | 4326.0 |
| K056 | [PERF](#goal-perf) | 4090s | H6_D0 | AdamW_B2 | 518.60 / 520.18 | 16535.0 | 17760.0 |
| K057 | [PERF](#goal-perf) | 4090s | SVD_LLM_3D | B1 | 166.53 / 166.62 | 982.2 | 1264.0 |
| K058 | [PERF](#goal-perf) | 4090s | SVD_LLM_3D | B4 | 701.29 / 701.87 | 2702.0 | 3748.0 |
| K059 | [PERF](#goal-perf) | 4090s | SVD_LLM_3D | AdamW_B2 | 500.66 / 502.24 | 17586.5 | 18918.0 |
| K060 | [PERF](#goal-perf) | 4090s | S0 | B1 | 170.40 / 170.68 | 1160.2 | 1484.0 |
| K061 | [PERF](#goal-perf) | 4090s | S0 | B4 | 713.09 / 714.64 | 2880.0 | 3990.0 |
| K062 | [PERF](#goal-perf) | 4090s | S0 | AdamW_B2 | 518.58 / 520.43 | 17493.9 | 19004.0 |

实现见 `.aris/workbench/outputs/engineer/defusal/recompute.py:80-145`、`.aris/workbench/outputs/engineer/defusal/q2.py:91-173`、`.aris/workbench/outputs/engineer/defusal/q2.py:192-261`。

数据见 `outputs/engineer/com-loop-p01c/RECOMPUTE_ON_EFFICIENCY_BENCHMARK.json`、`outputs/engineer/com-loop-p01c/ADA_CKPTMEM_BENCHMARK.json`、`outputs/engineer/com-loop-p01c/BLACKWELL_RECOMPUTE_AND_COMPILE5_BENCHMARK.json`。

16 块非重入 checkpoint，BF16 B2 完整训练步。静态=权重+缓冲+已初始化 Adam 状态。前向存活增量含保存的激活、头、logits 与 loss，峰值增量还含梯度、临时区及重算。ckptMem 把记忆放进重算。另做 160³ B4 FP16 fullgraph 推理，每次新进程与编译缓存，6 预热、40 次计时。

| ID | 目的索引 | 设备 | 臂 | P50 / P95 ms | 静态 | 梯度 | 前向存活增量 | 增量峰值 | 总 allocated | reserved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K063 | [Q2](#goal-q2) | Ada | S0 | 665.43 / 667.51 | 1665.0 | 553.5 | 1794.4 | 2172.4 | 3956.4 | 4832.0 |
| K064 | [Q2](#goal-q2) | Ada | SVD_LLM_3D | 644.03 / 645.50 | 1122.4 | 372.7 | 1794.4 | 2066.3 | 3310.1 | 4158.0 |
| K065 | [Q2](#goal-q2) | Ada | Naive_H6 | 759.89 / 760.80 | 1122.4 | 372.7 | 2272.5 | 2553.1 | 3845.8 | 4796.0 |
| K066 | [Q2](#goal-q2) | Ada | H6_D0 | 667.26 / 667.84 | 1122.4 | 372.7 | 2272.3 | 2456.4 | 3750.0 | 4912.0 |
| K067 | [Q2](#goal-q2) | Ada | train_H6_D0_ckptMem | 667.20 / 669.75 | 1122.4 | 372.7 | 1794.9 | 2380.9 | 3673.6 | 4160.0 |
| K068 | [Q2](#goal-q2) | Blackwell | train_S0 | 343.13 / 345.51 | 1665.0 | 553.5 | 1794.4 | 2121.6 | 3904.2 | 4880.0 |
| K069 | [Q2](#goal-q2) | Blackwell | train_SVD_LLM_3D | 349.22 / 350.37 | 1122.4 | 372.7 | 1795.5 | 2021.2 | 3266.3 | 4174.0 |
| K070 | [Q2](#goal-q2) | Blackwell | train_Naive_H6 | 393.87 / 394.18 | 1122.4 | 372.7 | 2271.5 | 2504.4 | 3796.8 | 4770.0 |
| K071 | [Q2](#goal-q2) | Blackwell | train_H6_D0 | 341.72 / 341.89 | 1122.4 | 372.7 | 2272.8 | 2470.3 | 3765.4 | 4642.0 |
| K072 | [Q2](#goal-q2) | Blackwell | train_H6_D0_ckptMem | 342.90 / 343.27 | 1122.4 | 372.7 | 1795.0 | 2384.2 | 3678.1 | 4338.0 |

| ID | 目的索引 | Blackwell 编译臂 | 五个进程各 P50 ms | 最小/中位/最大 |
| --- | --- | --- | --- | --- |
| K073 | [Q2](#goal-q2) | S0 | 113.61 / 112.94 / 112.61 / 112.77 / 112.82 | 112.61 / 112.82 / 113.61 |
| K074 | [Q2](#goal-q2) | SVD_LLM_3D | 111.05 / 110.63 / 110.48 / 110.52 / 110.53 | 110.48 / 110.53 / 111.05 |
| K075 | [Q2](#goal-q2) | H6_D0 | 113.59 / 113.13 / 113.24 / 113.16 / 113.13 | 113.13 / 113.16 / 113.59 |

<a id="sec-6"></a>

## 6　3D CT · nnFoundationViT 40L 与冻结报告生成

### 6.1　扩大视觉底座与无报告对齐

checkpoint_final.pth，40×1,056，MLP 2,816。2+18×2+2，i=2…19 与 i+18，物理 22 块，551,364,704→356,317,280。七秩 32/32/64/64/64/64/96，无 Memory，FP32 合成 C+BA。冻结外围，训练 504 个因子 45,821,952 元素及中段 576 个向量，再解冻 126 核 240,869,376 元素。CPU 回执 finite_gradients=1206 为张量数，未直接记录一维向量总元素数。

用 C 的 658 人与 2,000 个 192³ 视图，96 例校准，24 留出。教师 BF16，FP32 二阶矩除以 96×24³，岭 .001 tr(H)/d。FP64 并联和与奇偶 2r，RRT 无权 r。第 19/37 块顺序 REPAIR，std 下限 1e−6。SharedCov 仅改为两正则矩平均，24/24 留出 Step-0 token 均低于 CoM。

seed17，每裁块 z-score，B2×1 循环回放，每 1,000 步一遍。在线同窗教师，不读报告和 CT-RATE 训练样本。L=1−token cosine 均值+.25(1−mean-pool cosine)，无温度。BF16 AMP、逐块 checkpoint，AdamW fused β=(.9,.98)，WD=0，适配与核心各 clip 1。沿用 C 的 40 步预热、冻核 100、101–140 解冻、2.5e−5/3.75e−6，但余弦分母 9,960。恢复优化器，矩阵 BF16、向量 FP32 保存后回读。6,000 目标的 CoM 曲线仅到 3,475，队列磁盘保护退出，6,000/10,000 无端点。

实现见 `outputs/engineer/com-loop-scale/code/nnfold.py:19-29`、`outputs/engineer/com-loop-scale/code/nnfold.py:40-85`、`outputs/engineer/com-loop-scale/code/nnfold.py:101-136`、`outputs/engineer/com-loop-scale/code/nnfold.py:151-236`、`outputs/engineer/com-loop-scale/code/nnfold.py:264-292`、`outputs/engineer/com-loop-scale/code/nnfold.py:306-357`、`outputs/engineer/com-loop-scale/code/nnfold_cpu.py:15-25`、`outputs/engineer/com-loop-scale/code/nnfold_cpu.py:51-75`、`outputs/engineer/com-loop-scale/code/campaign.py:26-48`、`outputs/engineer/com-loop-scale/code/campaign.py:59-63`、`outputs/engineer/com-loop-scale/code/campaign.py:90-100`、`.aris/workbench/outputs/engineer/accuracy20/com_loop_final/code/sharedcov.py:23-33`、`.aris/workbench/outputs/engineer/accuracy20/com_loop_final/code/sharedcov.py:154-175`。

数据见 `outputs/engineer/com-loop-prep/prep_smoke.json`、`outputs/engineer/com-loop-scale/state/nnfold_cpu.json`、`outputs/engineer/com-loop-clean/stage_b1_teacher_cache.json`、`outputs/engineer/com-loop-sharedcov/sharedcov_nn.json`、`outputs/engineer/com-loop-scale/nnf_rrg_pilot.json`、`outputs/engineer/com-loop-scale/nnf_rrg_scaling.json`、`outputs/engineer/com-loop-scale/queue.json`、`outputs/engineer/com-loop-scale/state/nn_CoM_6000_curve.json`。

| ID | 目的索引 | 转换端点 | token | pooled | 末 25 步 loss | 适配/核 LR |
| --- | --- | --- | --- | --- | --- | --- |
| N001 | [N0](#goal-n0) | nn_CoM_0 | 0.987725 | 0.999753 | — | — |
| N002 | [N0](#goal-n0) | nn_CoM_500 | 0.992218 | 0.999842 | 0.008627 | 2.48818e-05/3.73227e-06 |
| N003 | [N0](#goal-n0) | nn_RRT_0 | 0.797622 | 0.982075 | — | — |
| N004 | [N0](#goal-n0) | nn_RRT_500 | 0.955775 | 0.998693 | 0.045573 | 2.48818e-05/3.73227e-06 |
| N005 | [N0](#goal-n0) | nn_CoM_1500 | 0.992855 | 0.999797 | 0.007071 | 2.3828e-05/3.5742e-06 |
| N006 | [N0](#goal-n0) | nn_CoM_3000 | 0.994035 | 0.999864 | 0.005976 | 2.04427e-05/3.06641e-06 |
| N007 | [N0](#goal-n0) | nn_RRT_1500 | 0.971239 | 0.999304 | 0.028978 | 2.3828e-05/3.5742e-06 |
| N008 | [N0](#goal-n0) | nn_RRT_3000 | 0.978143 | 0.999571 | 0.021381 | 2.04427e-05/3.06641e-06 |

### 6.2　同一报告头的样本扩展

valid_fixed 每检查选最小 Columns，同值按较小重建号。早期按可用文件元数据顺序取非头颅每人首例，32/64 为前缀，扩至 256。LPS、无器官掩码，整卷 resized_direct 到 192³ 并 z-score，传 target_spacing=(1,1,1)。视觉输出 1×1056×24³。冻结 ReportGen-CT-RATE 适配器与 Qwen3-VL-2B-Instruct LoRA，FP32 SDPA，B1，固定 QUESTION/SYSTEM_TEXT，贪心 do_sample=False，无温度、top_p、top_k，最多 2,048 新 token，去 thinking。参考用 format_report_v1(Findings_EN,Impressions_EN)。ROUGE-L 为非词干化 F1 均值，BLEU-4 用 NLTK corpus，18 组临床关键词带规则否定，micro F1。

N64 用于确定 1,500 步。N256 三臂各复用 64，全量各复用 256，再生成 1,308，均无 2,048 截断。剔除选步 64 人涉及的 73 检查，得到独立 1,491 检查、1,240 人。N256 CoM−RRT 关键词 F1 +3.13 [−.19,6.45] pp。

实现见 `outputs/engineer/com-loop-prep/code/data3039.py:23-50`、`outputs/engineer/com-loop-prep/code/rrg.py:18-68`、`outputs/engineer/com-loop-scale/code/rrg_eval.py:14-63`、`outputs/engineer/com-loop-scale/code/rrg_eval.py:72-136`、`.aris/workbench/outputs/engineer/finale/com_loop_scale/code/rrg256.py:10-37`、`.aris/workbench/outputs/engineer/finale/com_loop_scale/code/rrg256.py:92-135`、`.aris/workbench/outputs/engineer/finale/com_loop_scale/code/rrg256.py:146-171`、`.aris/workbench/outputs/engineer/rrg_full/rrg_full.py:32-63`、`.aris/workbench/outputs/engineer/rrg_full/rrg_full.py:134-157`、`.aris/workbench/outputs/engineer/rrg_full/rrg_full.py:194-225`、`.aris/workbench/outputs/engineer/rrg_full/rrg_full.py:229-285`。

数据见 `outputs/engineer/com-loop-scale/NNF_RRG_N256_BENCHMARK.json`、`outputs/engineer/com-loop-scale/NNF_RRG_FULL_BENCHMARK.json`。

| ID | 目的索引 | 切片/N | 生成模型 | RL | B4 | 关键词 F1 | TP/FP/FN | 唯一输出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N009 | [NR](#goal-nr) | 32 | rrg_CoM_0_32 | 41.04 | 28.82 | 54.36 | 53/37/52 | 32 |
| N010 | [NR](#goal-nr) | 32 | rrg_CoM_500_32 | 42.36 | 31.00 | 52.53 | 52/41/53 | 31 |
| N011 | [NR](#goal-nr) | 32 | rrg_Official_0_32 | 38.97 | 27.37 | 50.51 | 50/43/55 | 31 |
| N012 | [NR](#goal-nr) | 32 | rrg_RRT_0_32 | 31.24 | 23.61 | 39.23 | 41/63/64 | 32 |
| N013 | [NR](#goal-nr) | 32 | rrg_RRT_500_32 | 39.08 | 26.32 | 42.27 | 41/48/64 | 30 |
| N014 | [NR](#goal-nr) | 64 | rrg_CoM_1500_64 | 42.68 | 28.57 | 52.13 | 104/83/108 | 58 |
| N015 | [NR](#goal-nr) | 64 | rrg_CoM_3000_64 | 40.81 | 27.22 | 48.87 | 97/88/115 | 59 |
| N016 | [NR](#goal-nr) | 64 | rrg_Official_0_64 | 41.28 | 26.87 | 48.29 | 92/77/120 | 60 |
| N017 | [NR](#goal-nr) | 64 | rrg_RRT_1500_64 | 39.54 | 24.88 | 45.73 | 91/95/121 | 55 |
| N018 | [NR](#goal-nr) | 64 | rrg_RRT_3000_64 | 39.66 | 24.15 | 48.77 | 99/95/113 | 55 |
| N019 | [NR](#goal-nr) | 256 | Official | 39.01 | 26.13 | 47.08 | 355/324/474 | 228 |
| N020 | [NR](#goal-nr) | 256 | CoM | 39.39 | 26.20 | 49.11 | 372/314/457 | 217 |
| N021 | [NR](#goal-nr) | 256 | RRT | 40.31 | 26.58 | 45.98 | 349/340/480 | 208 |
| N022 | [NR](#goal-nr) | official_1564 | Official | 38.62 | 26.11 | 47.92 | 2230/2226/2621 | 1317 |
| N023 | [NR](#goal-nr) | official_1564 | CoM | 38.77 | 26.21 | 48.43 | 2249/2188/2602 | 1302 |
| N024 | [NR](#goal-nr) | official_1564 | RRT | 39.14 | 25.95 | 45.69 | 2071/2144/2780 | 1230 |
| N025 | [NR](#goal-nr) | paper_1551 | Official | 38.70 | 26.16 | 48.05 | 2221/2207/2596 | 1306 |
| N026 | [NR](#goal-nr) | paper_1551 | CoM | 38.86 | 26.29 | 48.61 | 2242/2165/2575 | 1290 |
| N027 | [NR](#goal-nr) | paper_1551 | RRT | 39.29 | 26.04 | 45.85 | 2066/2129/2751 | 1219 |
| N028 | [NR](#goal-nr) | unique_patients_1294 | Official | 39.52 | 26.76 | 47.48 | 1760/1776/2118 | 1068 |
| N029 | [NR](#goal-nr) | unique_patients_1294 | CoM | 39.79 | 27.02 | 48.29 | 1789/1743/2089 | 1056 |
| N030 | [NR](#goal-nr) | unique_patients_1294 | RRT | 40.15 | 26.58 | 45.76 | 1664/1730/2214 | 991 |
| N031 | [NR](#goal-nr) | nonoverlap_excl64 | Official | 38.53 | 26.09 | 47.89 | 2123/2137/2484 | 1253 |
| N032 | [NR](#goal-nr) | nonoverlap_excl64 | CoM | 38.60 | 26.07 | 48.24 | 2129/2091/2478 | 1242 |
| N033 | [NR](#goal-nr) | nonoverlap_excl64 | RRT | 39.17 | 26.01 | 45.70 | 1966/2030/2641 | 1169 |

### 6.3　Q1 临床标签与 SharedCov

实现见 `.aris/workbench/outputs/engineer/defusal/rescore.py:9-74`、`.aris/workbench/outputs/engineer/defusal/q1a.py:9-47`、`.aris/workbench/outputs/engineer/defusal/q1a.py:49-75`、`.aris/workbench/outputs/engineer/defusal/q1a.py:80-129`、`.aris/workbench/outputs/engineer/defusal/q1b_gpu0.py:28-95`、`.aris/workbench/outputs/engineer/defusal/q1b.py:98-160`、`.aris/workbench/outputs/engineer/defusal/q1b.py:197-201`、`.aris/workbench/outputs/engineer/defusal/q1b_score.py:3-31`。

数据见 `outputs/engineer/com-loop-scale/q1/q1b_conversion.json`、`outputs/engineer/com-loop-scale/NNF_RRG_N256_STD_CLINICAL_RESCORE.json`、`outputs/engineer/com-loop-scale/NNF_RRG_FULL_RADBERT_AND_SHAREDCOV_BENCHMARK.json`。

SharedCov 复用 96 校准/658 人流，Step 0→1,500 的 token .894883→.983409，pooled .995264→.999658。只覆盖 256 人。RadBertClassifier.pth、zzxslp/RadBERT-RoBERTa-4m，同一小写 tokenizer，B8，pad/truncate 到 512，pooler_output→18 标签，sigmoid≥.5。参考与生成同抽取器，macro 含全部类别、分母 0 记 0。N256 参考/原版/CoM/RRT 截断 35/7/8/8。RadBERT 一致性不等同于医生审核。每切片 seed 17、10,000 次患者簇配对重抽，按同一患者的所有检查重算语料指标。总表 device=cpu_fp32 仅概括 Q1a，q1b_execution 记录 SharedCov 在 GPU 上评分和 CPU 上重抽。

| ID | 目的索引 | 切片 | 检查/人 | 模型 | micro | macro | P | R | B1 | METEOR | CoM−本臂 micro pp [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N034 | [Q1](#goal-q1) | selection_64 | 64/64 | Official | 52.63 | 46.83 | 66.67 | 43.48 | 48.58 | 44.61 | 3.63 [-2.77, 9.59] |
| N035 | [Q1](#goal-q1) | selection_64 | 64/64 | CoM | 56.26 | 48.24 | 70.00 | 47.04 | 49.62 | 45.23 | 参照 |
| N036 | [Q1](#goal-q1) | selection_64 | 64/64 | RRT | 50.24 | 44.52 | 65.61 | 40.71 | 47.34 | 42.98 | 6.02 [-0.79, 12.77] |
| N037 | [Q1](#goal-q1) | selection_64 | 64/64 | SharedCov | 52.31 | 43.56 | 63.13 | 44.66 | 49.76 | 43.65 | 3.95 [-2.90, 10.73] |
| N038 | [Q1](#goal-q1) | disjoint_excl64_192 | 192/192 | Official | 49.12 | 44.25 | 58.37 | 42.40 | 51.23 | 43.57 | 1.97 [-1.54, 5.47] |
| N039 | [Q1](#goal-q1) | disjoint_excl64_192 | 192/192 | CoM | 51.09 | 45.31 | 62.85 | 43.04 | 50.21 | 43.18 | 参照 |
| N040 | [Q1](#goal-q1) | disjoint_excl64_192 | 192/192 | RRT | 46.17 | 40.34 | 61.05 | 37.12 | 50.01 | 43.97 | 4.92 [1.05, 8.93] |
| N041 | [Q1](#goal-q1) | disjoint_excl64_192 | 192/192 | SharedCov | 47.85 | 42.27 | 61.40 | 39.20 | 49.76 | 43.12 | 3.24 [-0.48, 6.83] |
| N042 | [Q1](#goal-q1) | nested_256 | 256/256 | Official | 50.10 | 45.18 | 60.58 | 42.71 | 50.57 | 43.83 | 2.47 [-0.58, 5.50] |
| N043 | [Q1](#goal-q1) | nested_256 | 256/256 | CoM | 52.57 | 46.61 | 64.88 | 44.19 | 50.07 | 43.69 | 参照 |
| N044 | [Q1](#goal-q1) | nested_256 | 256/256 | RRT | 47.35 | 41.90 | 62.38 | 38.15 | 49.31 | 43.72 | 5.22 [1.82, 8.61] |
| N045 | [Q1](#goal-q1) | nested_256 | 256/256 | SharedCov | 49.18 | 43.19 | 61.94 | 40.77 | 49.76 | 43.26 | 3.40 [0.11, 6.68] |
| N046 | [Q1](#goal-q1) | official_1564 | 1564/1304 | Official | 50.54 | 45.02 | 60.03 | 43.64 | 51.42 | 43.45 | -0.25 [-1.39, 0.93] |
| N047 | [Q1](#goal-q1) | official_1564 | 1564/1304 | CoM | 50.30 | 44.46 | 60.37 | 43.10 | 51.16 | 43.61 | 参照 |
| N048 | [Q1](#goal-q1) | official_1564 | 1564/1304 | RRT | 45.56 | 39.73 | 60.64 | 36.48 | 49.90 | 42.98 | 4.74 [3.35, 6.12] |
| N049 | [Q1](#goal-q1) | paper_1551 | 1551/1294 | Official | 50.85 | 45.33 | 60.26 | 43.98 | 51.46 | 43.52 | -0.25 [-1.44, 0.90] |
| N050 | [Q1](#goal-q1) | paper_1551 | 1551/1294 | CoM | 50.60 | 44.73 | 60.52 | 43.47 | 51.23 | 43.68 | 参照 |
| N051 | [Q1](#goal-q1) | paper_1551 | 1551/1294 | RRT | 45.82 | 39.98 | 60.81 | 36.76 | 49.99 | 43.11 | 4.78 [3.37, 6.12] |
| N052 | [Q1](#goal-q1) | unique_patients_1294 | 1294/1294 | Official | 50.46 | 44.69 | 60.68 | 43.19 | 51.69 | 44.26 | 0.22 [-1.16, 1.59] |
| N053 | [Q1](#goal-q1) | unique_patients_1294 | 1294/1294 | CoM | 50.68 | 44.97 | 61.32 | 43.19 | 51.55 | 44.48 | 参照 |
| N054 | [Q1](#goal-q1) | unique_patients_1294 | 1294/1294 | RRT | 46.37 | 40.79 | 62.38 | 36.89 | 50.20 | 43.81 | 4.32 [2.73, 5.86] |
| N055 | [Q1](#goal-q1) | nonoverlap_excl64 | 1491/1240 | Official | 50.42 | 44.90 | 59.74 | 43.62 | 51.55 | 43.42 | -0.44 [-1.65, 0.81] |
| N056 | [Q1](#goal-q1) | nonoverlap_excl64 | 1491/1240 | CoM | 49.99 | 44.16 | 60.03 | 42.83 | 51.15 | 43.51 | 参照 |
| N057 | [Q1](#goal-q1) | nonoverlap_excl64 | 1491/1240 | RRT | 45.38 | 39.43 | 60.60 | 36.27 | 49.99 | 42.98 | 4.61 [3.22, 6.07] |

独立 192 人 CoM−SharedCov 区间跨零，嵌套 256 人为正。独立 1,491 检查 CoM−原版 micro F1 −.44 [−1.65,.81] pp，CoM−RRT 召回 +6.56 [5.09,8.07] pp，精确率 −.57 [−2.38,1.23] pp，ROUGE-L −.57 [−1.38,.28] pp。

<a id="sec-7"></a>

## 7　2D 图文 · CLIP B/16、L/14、H/14

### 7.1　D2 与混合域蒸馏

D2 初测在 NoduleMNIST3D 训练/验证各前 128 例取轴、冠、矢中心切片作 RGB。取前 64 校准例拟合 REPAIR。两输入矩与并联和均加 1e−6 tr(H₀+H₁)/d，写回稠密矩阵。注意力倾斜秩 56/56/48/48/24/16，只有 4,730,880 个适配参数，CoM 为 5,160,960。FAIR_V2 改成实际物理共享，seed 17，CIFAR-100 train 前 128、修复 64、test 每类前 3 共 300。三种非平凡臂 55,964,160→55,967,232。两次均 0 步，无优化或任务 CI。

实现见 `experiments/loop-v2/com_loop_portable/run_staged_moats.py:453-461`、`experiments/loop-v2/com_loop_portable/run_staged_moats.py:667-687`、`experiments/loop-v2/com_loop_portable/run_staged_moats.py:728-772`、`experiments/loop-v2/com_loop_portable/run_staged_moats.py:813-873`、`experiments/loop-v2/com_loop_portable/native_clip_d2.py:121-206`、`experiments/loop-v2/com_loop_portable/fair_d2.py:19-31`、`experiments/loop-v2/com_loop_portable/fair_d2.py:74-96`、`experiments/loop-v2/com_loop_portable/fair_d2.py:152-199`、`experiments/loop-v2/com_loop_portable/fair_d2.py:223-284`。

数据见 `outputs/engineer/com-loop-staged/STAGE_D_SECOND_BACKBONE_SPECTRUM_AND_FOLDING.json`、`outputs/engineer/com-loop-staged/STAGE_D_SECOND_BACKBONE_FAIR_V2.json`。

| ID | 目的索引 | B/16 零步 | pooled | dense | Top-1 % | 类别提示 T2I R1 % |
| --- | --- | --- | --- | --- | --- | --- |
| V001 | [D2](#goal-d2) | D2 CoM | 0.90465 | 0.73705 | — | — |
| V002 | [D2](#goal-d2) | D2 attention-heavy | 0.8846 | — | — | — |
| V003 | [D2](#goal-d2) | D2 共线 | 0.87434 | — | — | — |
| V004 | [D2](#goal-d2) | D2 均值 | 0.20726 | — | — | — |
| V005 | [D2](#goal-d2) | FAIR_V2 教师 | — | — | 68.33 | — |
| V006 | [D2](#goal-d2) | FAIR_V2 CoM 修复前→后 | 0.84691→0.82744 | 0.40538→0.44111 | 3.33→5.33 | 10 |
| V007 | [D2](#goal-d2) | FAIR_V2 SharedFactor，21/21/43/43/80/80 | — | — | 6 | 12 |

**协议 V**　OpenAI B/16、L/14 与 LAION CLIP-ViT-H-14-laion2B-s32B-b79K 的固定文本塔，224² RGB。CIFAR-100 test 10,000 图，双三次缩放，类别下划线换空格，单提示 `a photo of a {class}.`。Flickr30k test 1,000 图与 5,000 描述，短边 224、中心裁剪。I2T 任一正描述命中，T2I 按配对图。FP32 固定图库稳定排序。95% CI 用图像级配对 bootstrap 10,000 次，五描述同抽。CIFAR/Flickr 一般 seed 17/18，Q3a 六臂重算为 17/17。

- P1-5 先剔除 CIFAR train 与 test 像素完全相同的 10 张，剩 49,990 张按 seed 17 打乱循环补齐至 50,000，校准取剔除后原序前 128，REPAIR 取前 64。P1-5b 起取打乱后前 25,000 与按文件名排序再以 seed 17 打乱的 Flickr train 29,000 中前 25,000 交替，每步 50+50，首 128/64 用于估矩/修复。无增强、标签或字幕。单域回执另记 Flickr 截断 1 张。
- 六秩顺序 Q/K/V/Out/FC1/FC2。共用 §2 的双圈闭式解与逐秩平衡，未中心化 Gram 各加 .001 tr(H)/d 一次。无 Memory。两圈末顺序拟合通道均值/总体标准差，std 下限 1e−6，修复参数固定计入总量。SharedFactor 共享因子，SharedCov 平均二阶矩，RRT 对均值核心的残差作普通 SVD。
- seed 17，B100×1，BF16，500 步。L=1−pooled cosine+0.15(1−patch cosine)+0.50 KL(教师‖学生)，patch 排除 CLS，教师×教师ᵀ与学生×教师ᵀ为同批相似度，τ=.07。AdamW fused β=(.9,.98)，ε=1e−8，WD=0，两组分别 clip=1。适配组 A/B 与中间全部一维参数，核心组 C。采用 §2 的 q(s)、2.5e−5 和 3.75e−6、40 步预热、冻核 100 步、40 步解冻。外围、stem、位置和类别向量、投影、REPAIR 固定。
- **LoRA 协议 L**　Q10、Q11 及后续 LoRA 以估矩岭 .001 后再加相对岭 1e−5。U/V 各自 r8、α16、dropout .05、bias none，A Kaiming uniform，B=0，仅训增量，合并后 Δ参数=0。FP16 GradScaler，AdamW β=(.9,.999)，ε=1e−8，WD=0，全局 clip=1，seed 17。100 步线性预热后线性衰减，第 1/101/500 步实际 LR 0/1e−4/2.5e−7，末更新后为 0。使用所属模态原蒸馏目标。

实现见 `outputs/engineer/com-loop-p15/code/prepare15.py:23-96`、`outputs/engineer/com-loop-p15/code/prepare15.py:160-212`、`outputs/engineer/com-loop-p15/code/prepare15b.py:14-49`、`outputs/engineer/com-loop-p15/code/common15.py:66-143`、`outputs/engineer/com-loop-p15/code/p15.py:17-75`、`outputs/engineer/com-loop-p15/code/score15.py:11-59`、`outputs/engineer/com-loop-p15/code/score15b.py:4-76`、`.aris/workbench/outputs/engineer/defusal/q11/locked.py:142-199`、`.aris/workbench/outputs/engineer/defusal/q10_lora.py:8-60`、`.aris/workbench/outputs/engineer/defusal/q10_lora.py:92-127`、`.aris/workbench/outputs/engineer/defusal/q10a.py:25-59`、`.aris/workbench/outputs/engineer/defusal/q10a.py:99-154`。

| V 默认范围 | 教师→学生视觉参数 | 秩 | 适配 / 核 / 固定 | SVD 注意力、MLP | L 可训 |
| --- | --- | --- | --- | --- | --- |
| B 1+5×2+1 | 86,192,640→55,967,232 | 16/16/32/32/48/48 | 5260800 / 35389440 / 15316992 | 220，前两层 Q 221，352 | 1359392 |
| L 2+10×2+2 | 303,966,208→196,491,264 | 21/21/43/43/64/64 | 18616320 / 125829120 / 52045824 | 293，80 处加一 12 次，469/470 | 3624832 |
| H 2+14×2+2 | 632,076,800→408,010,240 | 34/34/68/68/102/102 | 51645440 / 275251200 / 81113600 | 379，112 处加一 86 次，607 | 6385376 |

### 7.2　单域、混合域、可训范围、骨干深度及 LoRA

P1-5c SVD/剪枝从首步按适配 LR 训全视觉塔，无修复。B 剪掉 10/9/8/7，57,841,152 参数。B 旧版与 matched SVD 仅加 1e−5 岭，Q10a 的 Step 0 历史与重算 I2T R1 为 38.2/38.3%。RRT tunedLR 为 7.5e−5 和 1.125e−5，余弦分母 1,960，循环四遍，500 是 2,000 步轨迹中途点。

matched 冻外围，SVD/剪枝只给一维向量快组，中段矩阵从 101 解冻。B 两者适配/核心分别 99,840/40,553,472、59,904/42,467,328，均固定 15,313,920。L 剪掉 19/18/17/2/4/16/21/20，向量/矩阵 159,744/150,994,944，SVD 266,240/144,183,296。FastFactor 将 240 个中间因子从第 1 步按向量 LR 更新。H 剪掉 25/26/24/23/27/22/28/21/20/19/29，向量/矩阵 282,880/334,233,600。B/L/H 预训练数据、宽度、深度同时变化。

实现见 `.aris/workbench/outputs/engineer/refill/clipc.py:15-66`、`.aris/workbench/outputs/engineer/refill/lowclip.py:8-37`、`.aris/workbench/outputs/engineer/refill/svdlow.py:4-16`、`.aris/workbench/outputs/engineer/refill/clipscore.py:4-49`、`.aris/workbench/outputs/engineer/defusal/clipmatched.py:43-161`、`.aris/workbench/outputs/engineer/defusal/vision14.py:11`、`.aris/workbench/outputs/engineer/defusal/vision14.py:116-146`、`.aris/workbench/outputs/engineer/defusal/vision14.py:196-227`、`.aris/workbench/outputs/engineer/defusal/fit14.py:11-152`、`.aris/workbench/outputs/engineer/defusal/q3a.py:12-95`、`.aris/workbench/outputs/engineer/defusal/q3a.py:108-162`、`.aris/workbench/outputs/engineer/defusal/q11/h14.py:24`、`.aris/workbench/outputs/engineer/defusal/q11/h14.py:79-109`、`.aris/workbench/outputs/engineer/defusal/q11/foldh.py:10-12`、`.aris/workbench/outputs/engineer/defusal/q11/foldh.py:52-163`、`.aris/workbench/outputs/engineer/defusal/q11/run_h14.py:46-146`。

数据见 `outputs/engineer/com-loop-p15/P1_5_CLIP_STAGEB_BENCHMARK.json`。

| ID | 目的索引 | 配置/步 | CIFAR T1 | T5 | I2T R1/5/10 | T2I R1/5/10 |
| --- | --- | --- | --- | --- | --- | --- |
| V008 | [V5](#goal-v5) | Official_CLIP_ViT_B16_raw | 68.36 | 89.45 | 82.20 / 96.60 / 99.00 | 62.08 / 85.70 / 91.90 |
| V009 | [V5](#goal-v5) | RRT_SVD_CLIP_raw | 1.00 | 5.10 | 0.10 / 0.40 / 0.80 | 0.08 / 0.62 / 1.14 |
| V010 | [V5](#goal-v5) | RRT_SVD_CLIP_repair | 1.12 | 5.32 | 0.10 / 0.70 / 1.10 | 0.36 / 1.54 / 2.74 |
| V011 | [V5](#goal-v5) | RRT_SVD_CLIP_500 | 7.06 | 26.07 | 0.20 / 1.00 / 2.40 | 0.64 / 2.30 / 4.34 |
| V012 | [V5](#goal-v5) | SharedFactor_CLIP_raw | 2.43 | 8.83 | 0.10 / 0.50 / 1.20 | 0.22 / 1.00 / 2.02 |
| V013 | [V5](#goal-v5) | SharedFactor_CLIP_repair | 5.50 | 18.57 | 0.20 / 1.30 / 2.20 | 0.26 / 1.06 / 2.08 |
| V014 | [V5](#goal-v5) | SharedFactor_CLIP_500 | 58.04 | 85.59 | 0.30 / 2.40 / 4.00 | 0.96 / 3.54 / 5.62 |
| V015 | [V5](#goal-v5) | CoM_Fold_CLIP_raw | 3.32 | 11.36 | 0.10 / 0.80 / 1.40 | 0.20 / 1.48 / 2.66 |
| V016 | [V5](#goal-v5) | CoM_Fold_CLIP_repair | 7.25 | 21.46 | 0.30 / 1.20 / 1.70 | 0.32 / 1.34 / 2.42 |
| V017 | [V5](#goal-v5) | CoM_Fold_CLIP_500 | 61.09 | 87.55 | 0.70 / 2.30 / 4.10 | 1.66 / 4.32 / 7.32 |

数据见 `outputs/engineer/com-loop-p15/P1_5B_MULTIDOMAIN_CLIP_BENCHMARK.json`。

| ID | 目的索引 | 配置/步 | CIFAR T1 | T5 | I2T R1/5/10 | T2I R1/5/10 |
| --- | --- | --- | --- | --- | --- | --- |
| V018 | [V5b](#goal-v5b) | Official_CLIP_ViT_B16_raw | 68.36 | 89.45 | 82.20 / 96.60 / 99.00 | 62.08 / 85.70 / 91.90 |
| V019 | [V5b](#goal-v5b) | RRT_SVD_CLIP_raw | 1.00 | 5.10 | 0.10 / 0.40 / 0.80 | 0.08 / 0.62 / 1.14 |
| V020 | [V5b](#goal-v5b) | RRT_SVD_CLIP_repair | 1.21 | 5.52 | 0.10 / 0.70 / 1.10 | 0.44 / 1.58 / 2.90 |
| V021 | [V5b](#goal-v5b) | RRT_SVD_CLIP_500 | 4.61 | 17.58 | 2.70 / 7.80 / 12.90 | 2.92 / 10.54 / 16.20 |
| V022 | [V5b](#goal-v5b) | SharedFactor_CLIP_raw | 1.80 | 7.24 | 0.40 / 1.50 / 2.50 | 0.20 / 2.02 / 3.72 |
| V023 | [V5b](#goal-v5b) | SharedFactor_CLIP_repair | 4.65 | 15.59 | 0.60 / 1.80 / 3.50 | 1.10 / 3.26 / 5.48 |
| V024 | [V5b](#goal-v5b) | SharedFactor_CLIP_500 | 44.23 | 76.31 | 40.80 / 68.40 / 76.70 | 29.32 / 55.38 / 67.18 |
| V025 | [V5b](#goal-v5b) | CoM_Fold_CLIP_raw | 2.84 | 8.53 | 0.40 / 1.30 / 2.70 | 0.56 / 2.30 / 4.28 |
| V026 | [V5b](#goal-v5b) | CoM_Fold_CLIP_repair | 4.87 | 17.26 | 0.70 / 2.70 / 4.90 | 1.32 / 4.52 / 7.36 |
| V027 | [V5b](#goal-v5b) | CoM_Fold_CLIP_500 | 48.89 | 80.40 | 48.80 / 74.00 / 81.40 | 32.74 / 60.96 / 72.38 |
| V028 | [V5b](#goal-v5b) | RRT_SVD_CLIP_cifar_only_500 | 7.06 | 26.07 | 0.20 / 1.00 / 2.40 | 0.64 / 2.30 / 4.34 |
| V029 | [V5b](#goal-v5b) | SharedFactor_CLIP_cifar_only_500 | 58.04 | 85.59 | 0.30 / 2.40 / 4.00 | 0.96 / 3.54 / 5.62 |
| V030 | [V5b](#goal-v5b) | CoM_Fold_CLIP_cifar_only_500 | 61.09 | 87.55 | 0.70 / 2.30 / 4.10 | 1.66 / 4.32 / 7.32 |

数据见 `outputs/engineer/com-loop-p15c/P1_5C_CLIP_FAIRNESS_BENCHMARK.json`。

| ID | 目的索引 | 配置/步 | CIFAR T1 | T5 | I2T R1/5/10 | T2I R1/5/10 |
| --- | --- | --- | --- | --- | --- | --- |
| V031 | [V5c](#goal-v5c) | CoM_Fold_CLIP_500 | 48.89 | 80.40 | 48.80 / 74.00 / 81.40 | 32.74 / 60.96 / 72.38 |
| V032 | [V5c](#goal-v5c) | SVD_LLM_CLIP_500 | 66.83 | 90.93 | 71.70 / 92.10 / 95.30 | 53.70 / 81.78 / 88.28 |
| V033 | [V5c](#goal-v5c) | NonLoop_Pruned_CLIP_500 | 49.46 | 84.31 | 52.00 / 80.10 / 88.90 | 37.04 / 65.94 / 76.64 |
| V034 | [V5c](#goal-v5c) | RRT_SVD_CLIP_tunedLR_500 | 11.40 | 38.98 | 9.40 / 24.50 / 32.00 | 7.78 / 22.22 / 32.32 |
| V035 | [V5c](#goal-v5c) | RRT_SVD_CLIP_tunedLR_2000 | 25.44 | 59.89 | 20.70 / 45.80 / 56.70 | 15.28 / 37.20 / 48.52 |

数据见 `outputs/engineer/com-loop-p15c/P1_5C_CLIP_MATCHED_PROTOCOL_BENCHMARK.json`。

| ID | 目的索引 | 配置/步 | CIFAR T1 | T5 | I2T R1/5/10 | T2I R1/5/10 |
| --- | --- | --- | --- | --- | --- | --- |
| V036 | [VM](#goal-vm) | CoM_Fold_CLIP_0 | 4.87 | 17.26 | 0.70 / 2.70 / 4.90 | 1.32 / 4.52 / 7.36 |
| V037 | [VM](#goal-vm) | CoM_Fold_CLIP_500 | 48.89 | 80.40 | 48.80 / 74.00 / 81.40 | 32.74 / 60.96 / 72.38 |
| V038 | [VM](#goal-vm) | SVD_LLM_CLIP_0 | 37.08 | 68.81 | 38.20 / 64.20 / 75.10 | 33.16 / 59.44 / 69.80 |
| V039 | [VM](#goal-vm) | SVD_LLM_CLIP_500 | 62.23 | 88.70 | 71.10 / 91.20 / 96.30 | 52.30 / 79.90 / 87.30 |
| V040 | [VM](#goal-vm) | NonLoop_Pruned_CLIP_0 | 4.75 | 17.29 | 5.50 / 13.90 / 19.00 | 7.96 / 20.66 / 29.60 |
| V041 | [VM](#goal-vm) | NonLoop_Pruned_CLIP_500 | 34.53 | 71.05 | 27.50 / 54.90 / 66.70 | 22.20 / 45.86 / 57.68 |
| V042 | [VM](#goal-vm) | SharedCov_CLIP_0 | 4.62 | 17.13 | 0.90 / 2.90 / 5.30 | 1.80 / 6.20 / 9.40 |
| V043 | [VM](#goal-vm) | SharedCov_CLIP_500 | 33.47 | 68.78 | 30.20 / 55.80 / 65.90 | 21.82 / 45.72 / 57.80 |

数据见 `outputs/engineer/com-loop-p15c/CLIP_VITL14_24L_BENCHMARK.json`。

| ID | 目的索引 | 配置/步 | CIFAR T1 | T5 | I2T R1/5/10 | T2I R1/5/10 |
| --- | --- | --- | --- | --- | --- | --- |
| V044 | [Q3a](#goal-q3a) | Official_L14_0 | 77.31 | 93.60 | 85.20 / 97.50 / 99.10 | 64.92 / 87.20 / 92.06 |
| V045 | [Q3a](#goal-q3a) | CoM_Fold_CLIP_0 | 18.95 | 43.23 | 2.60 / 6.60 / 9.80 | 3.78 / 10.28 / 15.14 |
| V046 | [Q3a](#goal-q3a) | CoM_Fold_CLIP_500 | 73.41 | 93.69 | 76.90 / 94.00 / 97.00 | 60.46 / 84.56 / 90.64 |
| V047 | [Q3a](#goal-q3a) | SharedCov_CLIP_0 | 9.68 | 27.51 | 3.40 / 11.00 / 17.00 | 7.50 / 18.10 / 25.88 |
| V048 | [Q3a](#goal-q3a) | SharedCov_CLIP_500 | 56.66 | 87.44 | 59.30 / 84.60 / 90.90 | 45.58 / 73.76 / 82.98 |
| V049 | [Q3a](#goal-q3a) | NonLoop_Pruned_CLIP_0 | 19.67 | 43.56 | 19.20 / 39.90 / 53.30 | 20.28 / 43.54 / 55.10 |
| V050 | [Q3a](#goal-q3a) | NonLoop_Pruned_CLIP_500 | 48.27 | 84.68 | 64.30 / 87.00 / 93.80 | 46.12 / 73.02 / 82.44 |
| V051 | [Q3a](#goal-q3a) | SVD_LLM_CLIP_0 | 41.56 | 73.88 | 61.70 / 85.50 / 91.00 | 55.44 / 80.92 / 87.96 |
| V052 | [Q3a](#goal-q3a) | SVD_LLM_CLIP_500 | 70.36 | 93.10 | 81.10 / 97.10 / 98.60 | 62.62 / 86.08 / 91.66 |
| V053 | [Q3a](#goal-q3a) | RRT_SVD_CLIP_0 | 1.33 | 5.60 | 0.10 / 0.50 / 1.10 | 0.68 / 2.34 / 4.40 |
| V054 | [Q3a](#goal-q3a) | RRT_SVD_CLIP_500 | 11.63 | 37.49 | 11.00 / 26.30 / 35.30 | 8.38 / 25.06 / 36.12 |
| V055 | [Q3a](#goal-q3a) | SVD_LLM_CLIP_fastFactor_frozenPeriph_0 | 41.56 | 73.88 | 61.70 / 85.50 / 91.00 | 55.44 / 80.92 / 87.96 |
| V056 | [Q3a](#goal-q3a) | SVD_LLM_CLIP_fastFactor_frozenPeriph_500 | 77.80 | 95.45 | 83.80 / 96.90 / 99.20 | 65.02 / 87.22 / 92.82 |

数据见 `outputs/engineer/com-loop-p15c/CLIP_VITH14_32L_BENCHMARK.json`。

| ID | 目的索引 | 配置/步 | CIFAR T1 | T5 | I2T R1/5/10 | T2I R1/5/10 |
| --- | --- | --- | --- | --- | --- | --- |
| V057 | [Q11](#goal-q11) | Official_H14_0 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V058 | [Q11](#goal-q11) | CoM_Fold_CLIP_0 | 67.16 | 90.50 | 62.30 / 85.50 / 91.10 | 55.36 / 77.60 / 84.18 |
| V059 | [Q11](#goal-q11) | CoM_Fold_CLIP_500 | 83.66 | 97.30 | 88.10 / 98.50 / 99.40 | 75.16 / 92.80 / 96.32 |
| V060 | [Q11](#goal-q11) | SharedCov_CLIP_0 | 39.04 | 73.59 | 27.90 / 51.00 / 62.00 | 29.96 / 51.38 / 60.96 |
| V061 | [Q11](#goal-q11) | SharedCov_CLIP_500 | 80.95 | 96.79 | 84.20 / 96.50 / 98.70 | 70.84 / 90.94 / 95.06 |
| V062 | [Q11](#goal-q11) | RRT_SVD_CLIP_0 | 1.00 | 7.10 | 0.40 / 1.00 / 1.70 | 1.14 / 3.86 / 6.40 |
| V063 | [Q11](#goal-q11) | RRT_SVD_CLIP_500 | 61.00 | 90.54 | 51.70 / 78.30 / 87.30 | 44.30 / 71.64 / 80.78 |
| V064 | [Q11](#goal-q11) | NonLoop_Pruned_CLIP_0 | 48.03 | 78.73 | 39.40 / 67.30 / 77.70 | 42.98 / 68.72 / 78.14 |
| V065 | [Q11](#goal-q11) | NonLoop_Pruned_CLIP_500 | 70.74 | 95.04 | 76.70 / 94.00 / 96.60 | 66.26 / 87.04 / 92.36 |
| V066 | [Q11](#goal-q11) | SVD_LLM_H14_step0 | 72.60 | 94.98 | 85.60 / 97.10 / 98.90 | 73.56 / 92.28 / 95.72 |
| V067 | [Q11](#goal-q11) | SVD_LLM_H14_official_lora500 | 82.29 | 96.93 | 89.50 / 98.70 / 99.50 | 75.38 / 93.74 / 96.86 |

数据见 `outputs/engineer/com-loop-p15c/CLIP_12L_24L_OFFICIAL_SVDLLM_LORA_BENCHMARK.json`。

| ID | 目的索引 | 配置/步 | CIFAR T1 | T5 | I2T R1/5/10 | T2I R1/5/10 |
| --- | --- | --- | --- | --- | --- | --- |
| V068 | [Q10a](#goal-q10a) | B16 · Official | 68.36 | 89.45 | 82.20 / 96.60 / 99.00 | 62.08 / 85.70 / 91.90 |
| V069 | [Q10a](#goal-q10a) | B16 · CoM_Fold | 48.89 | 80.40 | 48.80 / 74.00 / 81.40 | 32.74 / 60.96 / 72.38 |
| V070 | [Q10a](#goal-q10a) | B16 · RRT_SVD | 4.61 | 17.58 | 2.70 / 7.80 / 12.90 | 2.92 / 10.54 / 16.20 |
| V071 | [Q10a](#goal-q10a) | B16 · SharedCov | 33.47 | 68.78 | 30.20 / 55.80 / 65.90 | 21.82 / 45.72 / 57.80 |
| V072 | [Q10a](#goal-q10a) | B16 · NonLoop_Pruned | 34.53 | 71.05 | 27.50 / 54.90 / 66.70 | 22.20 / 45.86 / 57.68 |
| V073 | [Q10a](#goal-q10a) | B16 · archived_SVD_step0 | 37.08 | 68.81 | 38.20 / 64.20 / 75.10 | 33.16 / 59.44 / 69.80 |
| V074 | [Q10a](#goal-q10a) | B16 · SVD_step0 | 37.08 | 68.81 | 38.30 / 64.20 / 75.10 | 33.16 / 59.52 / 69.82 |
| V075 | [Q10a](#goal-q10a) | B16 · SVD_LLM_B16_official_lora500 | 56.78 | 86.13 | 68.00 / 90.00 / 94.40 | 48.60 / 77.72 / 85.64 |
| V076 | [Q10a](#goal-q10a) | L14 · Official | 77.31 | 93.60 | 85.20 / 97.50 / 99.10 | 64.92 / 87.20 / 92.06 |
| V077 | [Q10a](#goal-q10a) | L14 · CoM_Fold | 73.41 | 93.69 | 76.90 / 94.00 / 97.00 | 60.46 / 84.56 / 90.64 |
| V078 | [Q10a](#goal-q10a) | L14 · RRT_SVD | 11.63 | 37.49 | 11.00 / 26.30 / 35.30 | 8.38 / 25.06 / 36.12 |
| V079 | [Q10a](#goal-q10a) | L14 · SharedCov | 56.66 | 87.44 | 59.30 / 84.60 / 90.90 | 45.58 / 73.76 / 82.98 |
| V080 | [Q10a](#goal-q10a) | L14 · NonLoop_Pruned | 48.27 | 84.68 | 64.30 / 87.00 / 93.80 | 46.12 / 73.02 / 82.44 |
| V081 | [Q10a](#goal-q10a) | L14 · SVD_step0 | 41.56 | 73.88 | 61.70 / 85.50 / 91.00 | 55.44 / 80.92 / 87.96 |
| V082 | [Q10a](#goal-q10a) | L14 · SVD_LLM_L14_official_lora500 | 70.29 | 93.09 | 81.80 / 96.40 / 98.40 | 62.60 / 86.12 / 91.76 |

混合域较单域 CIFAR −12.20 [−13.07,−11.31] pp，I2T R10 +77.30 [74.60,79.90] pp。B matched 的 CoM−SVD 分类 −13.34 [−14.26,−12.41] pp。L 的 CoM 对 matched +3.05，对 FastFactor −4.39 pp。H 对 LoRA 分类 +1.37 [0.83,1.92] pp，I2T R1 −1.40 [−3.00,0.20] pp。

### 7.3　中心、种子、压缩率与冻结边界

默认对称布局两端各留 D/2−k 块，k 为配对数。OptCenter 在改变中心前固定 SharedCov 的 A/B，随后各自修复并训练。Q13a 的 B/L/H 局部超额能量中，中心项分别占 88.61/87.45/85.20%，闭合相对误差均低于 1e−10。B 只有分解。L/H 从 OptCenter 到 CoM 的分类差 +3.09 [2.46,3.71] / +0.50 [0.10,0.91] pp。

Q14a 与 Q16 固定 50,000 张池，转换 seed 17 复用原模型，64 张 REPAIR 与校准全重合。29/43 每域另抽 96，前 64 估矩、后 32 修复，重合 0，重排两域训练顺序。Torch 和 LoRA 初始化仍用 17。± 为跨转换种子样本 SD。配对 CI 先对三个固定模型逐图取均值再抽图。L 的 CoM−LoRA 分类 +3.44 [2.84,4.03] pp，I2T R1 −3.50 [−5.23,−1.80] pp。

Q18 的 EndN 在两端共保留 N 个冻结块，MidN 把同数块移到两访之间，End0 全深度配对。**只有同 k 同秩的 Mid−End 接近纯位置对照**，B/L/H 分类差 +6.33/+3.31/+0.52 pp。End0 同时提高训练覆盖和秩。35% 档 End0 对 LoRA 分类 +3.79/+7.52/+2.17 pp，B 的 I2T R1 仍为 62.8 对 68.0。L 对教师分类 CI [−0.20,1.22] pp。默认边界在约 43% 压缩时分类已落后 LoRA。高压缩 H End0 对 LoRA 分类 +2.02 pp，但双向 R1 均更低。

实现见 `.aris/workbench/outputs/engineer/defusal/overnight/math13.py:20-88`、`.aris/workbench/outputs/engineer/defusal/overnight/audit13.py:14-75`、`.aris/workbench/outputs/engineer/defusal/overnight/clip13.py:14-29`、`.aris/workbench/outputs/engineer/defusal/overnight/clip13.py:40-77`、`.aris/workbench/outputs/engineer/defusal/overnight/clip13.py:125-142`、`.aris/workbench/outputs/engineer/defusal/overnight/clip13.py:155-227`、`.aris/workbench/outputs/engineer/defusal/overnight/stats13.py:8-49`、`.aris/workbench/outputs/engineer/defusal/overnight/common13.py:7-13`、`.aris/workbench/outputs/engineer/defusal/overnight/tasks16.py:11-29`、`.aris/workbench/outputs/engineer/defusal/overnight/model16.py:44-156`、`.aris/workbench/outputs/engineer/defusal/overnight/score16.py:22-56`、`.aris/workbench/outputs/engineer/defusal/overnight/tasks18.py:21-81`、`.aris/workbench/outputs/engineer/defusal/overnight/tasks18.py:113-152`、`.aris/workbench/outputs/engineer/defusal/overnight/model18.py:16-54`、`.aris/workbench/outputs/engineer/defusal/overnight/model18.py:76-175`、`.aris/workbench/outputs/engineer/defusal/overnight/model18.py:201-244`、`.aris/workbench/outputs/engineer/defusal/overnight/score18.py:31-108`。

#### Q13a　物理子空间不变时只重算中心，能解释多少局部误差和任务差距？

数据见 `outputs/engineer/com-loop-p15c/CLIP_PYTHAGOREAN_AND_OPTCENTER_BENCHMARK.json`。

新训练臂的秩按层顺序连续压缩，×m 表示该六元组连续重复 m 次。适配与核相加为解冻后可训数。LoRA 核为 0，固定数含其整个原始学生。其余复用 §7.1–7.2。

| 训练键 | 部署 | 适配/LoRA | 核 | 可训合计 | 固定 | 修复处 | 秩表 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| k10_s17_SharedCov_OptCenter | 196491264 | 18616320 | 125829120 | 144445440 | 52045824 | 见布局 | 21/21/43/43/64/64 |
| k14_s17_SharedCov_OptCenter | 408010240 | 51645440 | 275251200 | 326896640 | 81113600 | 见布局 | 34/34/68/68/102/102 |

| ID | 目的索引 | 配置/步 | CIFAR T1 | T5 | I2T R1/5/10 | T2I R1/5/10 |
| --- | --- | --- | --- | --- | --- | --- |
| V083 | [Q13a](#goal-q13a) | 10 step0 · SharedCov | 9.68 | 27.51 | 3.40 / 11.00 / 17.00 | 7.50 / 18.10 / 25.88 |
| V084 | [Q13a](#goal-q13a) | 10 step0 · SharedCov_OptCenter | 17.50 | 41.08 | 2.10 / 6.00 / 9.80 | 3.50 / 10.14 / 15.14 |
| V085 | [Q13a](#goal-q13a) | 10 step0 · CoM-Fold | 18.95 | 43.23 | 2.60 / 6.60 / 9.80 | 3.78 / 10.28 / 15.14 |
| V086 | [Q13a](#goal-q13a) | 10 step500 · SharedCov | 56.66 | 87.44 | 59.30 / 84.60 / 90.90 | 45.58 / 73.76 / 82.98 |
| V087 | [Q13a](#goal-q13a) | 10 step500 · SharedCov_OptCenter | 70.32 | 93.03 | 74.80 / 91.60 / 95.60 | 57.04 / 82.28 / 89.12 |
| V088 | [Q13a](#goal-q13a) | 10 step500 · CoM-Fold | 73.41 | 93.69 | 76.90 / 94.00 / 97.00 | 60.46 / 84.56 / 90.64 |
| V089 | [Q13a](#goal-q13a) | 14 step0 · SharedCov | 39.04 | 73.59 | 27.90 / 51.00 / 62.00 | 29.96 / 51.38 / 60.96 |
| V090 | [Q13a](#goal-q13a) | 14 step0 · SharedCov_OptCenter | 61.27 | 87.12 | 49.80 / 74.60 / 83.00 | 46.24 / 68.72 / 77.08 |
| V091 | [Q13a](#goal-q13a) | 14 step0 · CoM-Fold | 67.16 | 90.50 | 62.30 / 85.50 / 91.10 | 55.36 / 77.60 / 84.18 |
| V092 | [Q13a](#goal-q13a) | 14 step500 · SharedCov | 80.95 | 96.79 | 84.20 / 96.50 / 98.70 | 70.84 / 90.94 / 95.06 |
| V093 | [Q13a](#goal-q13a) | 14 step500 · SharedCov_OptCenter | 83.16 | 97.14 | 87.10 / 97.70 / 99.00 | 74.12 / 92.56 / 95.92 |
| V094 | [Q13a](#goal-q13a) | 14 step500 · CoM-Fold | 83.66 | 97.30 | 88.10 / 98.50 / 99.40 | 75.16 / 92.80 / 96.32 |

#### Q14a　改变估矩、修复抽样和蒸馏次序后，24 层结果的方向能否保持？

数据见 `outputs/engineer/com-loop-p15c/CLIP_VITL14_3SEED_CONVERSION_ROBUSTNESS.json`。

新训练臂的秩按层顺序连续压缩，×m 表示该六元组连续重复 m 次。适配与核相加为解冻后可训数。LoRA 核为 0，固定数含其整个原始学生。其余复用 §7.1–7.2。

| 训练键 | 部署 | 适配/LoRA | 核 | 可训合计 | 固定 | 修复处 | 秩表 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| k10_s29_CoM-Fold | 196491264 | 18616320 | 125829120 | 144445440 | 52045824 | 见布局 | 21/21/43/43/64/64 |
| k10_s29_SharedCov | 196491264 | 18616320 | 125829120 | 144445440 | 52045824 | 见布局 | 21/21/43/43/64/64 |
| k10_s29_SVD-LLM_LoRA500 | 196491264 | 3624832 | 0 | 3624832 | 196491264 | 见布局 | 293/293/293/293/469/470×1 293/293/294/293/469/470×1 293/293/293/293/469/470×1 293/294/293/293/469/470×1 293/293/293/294/469/470×1 293/293/293/293/469/470×1 293/293/294/293/469/470×1 293/293/293/293/469/470×1 293/294/293/293/469/470×1 293/293/293/294/469/470×1 293/293/293/293/469/470×1 293/293/294/293/469/470×1 293/293/293/293/469/470×1 293/294/293/293/469/470×1 293/293/293/294/469/470×1 293/293/293/293/469/470×1 293/293/294/293/469/470×1 293/293/293/293/469/470×1 293/294/293/293/469/470×1 293/293/293/294/469/470×1 |
| k10_s43_CoM-Fold | 196491264 | 18616320 | 125829120 | 144445440 | 52045824 | 见布局 | 21/21/43/43/64/64 |
| k10_s43_SharedCov | 196491264 | 18616320 | 125829120 | 144445440 | 52045824 | 见布局 | 21/21/43/43/64/64 |
| k10_s43_SVD-LLM_LoRA500 | 196491264 | 3624832 | 0 | 3624832 | 196491264 | 见布局 | 293/293/293/293/469/470×1 293/293/294/293/469/470×1 293/293/293/293/469/470×1 293/294/293/293/469/470×1 293/293/293/294/469/470×1 293/293/293/293/469/470×1 293/293/294/293/469/470×1 293/293/293/293/469/470×1 293/294/293/293/469/470×1 293/293/293/294/469/470×1 293/293/293/293/469/470×1 293/293/294/293/469/470×1 293/293/293/293/469/470×1 293/294/293/293/469/470×1 293/293/293/294/469/470×1 293/293/293/293/469/470×1 293/293/294/293/469/470×1 293/293/293/293/469/470×1 293/294/293/293/469/470×1 293/293/293/294/469/470×1 |

| ID | 目的索引 | 配置/步 | CIFAR T1 | T5 | I2T R1/5/10 | T2I R1/5/10 |
| --- | --- | --- | --- | --- | --- | --- |
| V095 | [Q14a](#goal-q14a) | 10 step0 · CoM-Fold | 18.77±0.48 | 41.95±1.72 | 2.63±0.45 / 7.17±0.67 / 10.83±1.54 | 4.23±0.74 / 11.37±1.67 / 16.29±1.85 |
| V096 | [Q14a](#goal-q14a) | 10 step0 · SharedCov | 9.47±0.20 | 27.83±0.29 | 3.23±0.29 / 9.53±1.56 / 15.37±1.60 | 7.37±0.13 / 17.76±0.61 / 25.13±1.01 |
| V097 | [Q14a](#goal-q14a) | 10 step0 · SVD-LLM_LoRA500 | 42.19±1.50 | 73.51±1.32 | 59.97±1.66 / 85.57±0.31 / 91.47±0.64 | 54.48±0.85 / 80.75±0.25 / 88.01±0.47 |
| V098 | [Q14a](#goal-q14a) | 10 step500 · CoM-Fold | 73.02±0.59 | 93.60±0.29 | 77.57±0.59 / 94.20±0.35 / 96.93±0.12 | 59.39±0.97 / 84.65±0.08 / 90.91±0.24 |
| V099 | [Q14a](#goal-q14a) | 10 step500 · SharedCov | 56.44±0.59 | 87.17±0.53 | 59.10±0.44 / 85.03±0.51 / 91.10±0.44 | 45.74±0.52 / 73.82±0.14 / 83.04±0.16 |
| V100 | [Q14a](#goal-q14a) | 10 step500 · SVD-LLM_LoRA500 | 69.58±1.03 | 92.95±0.41 | 81.07±0.64 / 96.53±0.15 / 98.57±0.21 | 62.71±0.34 / 86.21±0.09 / 91.82±0.20 |

#### Q15a　24 层在何种压缩率下发生共享与分解的排序反转？

数据见 `outputs/engineer/com-loop-p15c/CLIP_VITL14_MULTIRATIO_PARETO_BENCHMARK.json`。

新训练臂的秩按层顺序连续压缩，×m 表示该六元组连续重复 m 次。适配与核相加为解冻后可训数。LoRA 核为 0，固定数含其整个原始学生。其余复用 §7.1–7.2。

| 训练键 | 部署 | 适配/LoRA | 核 | 可训合计 | 固定 | 修复处 | 秩表 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| k8_s17_CoM-Fold | 225327104 | 22233088 | 100663296 | 122896384 | 102430720 | 见布局 | 32/32/64/64/96/96 |
| k8_s17_SharedCov | 225327104 | 22233088 | 100663296 | 122896384 | 102430720 | 见布局 | 32/32/64/64/96/96 |
| k8_s17_RRT-SVD | 225327104 | 22233088 | 100663296 | 122896384 | 102430720 | 见布局 | 32/32/64/64/96/96 |
| k8_s17_SVD-LLM_LoRA500 | 225327104 | 2934560 | 0 | 2934560 | 225327104 | 见布局 | 312/312/312/313/499/499×2 312/312/313/312/499/499×2 312/313/312/312/499/499×2 313/312/312/312/499/499×1 313/312/312/313/499/499×1 312/312/312/313/499/499×2 312/312/313/312/499/499×2 312/313/312/312/499/499×2 313/312/312/312/499/499×1 313/312/312/313/499/499×1 |
| k11_s17_CoM-Fold | 173127680 | 7862272 | 138412032 | 146274304 | 26853376 | 见布局 | 8/8/16/16/24/24 |
| k11_s17_SharedCov | 173127680 | 7862272 | 138412032 | 146274304 | 26853376 | 见布局 | 8/8/16/16/24/24 |
| k11_s17_RRT-SVD | 173127680 | 7862272 | 138412032 | 146274304 | 26853376 | 见布局 | 8/8/16/16/24/24 |
| k11_s17_SVD-LLM_LoRA500 | 173127680 | 3928352 | 0 | 3928352 | 173127680 | 见布局 | 270/270/270/270/432/432×10 270/270/270/271/432/432×1 270/270/270/270/432/432×10 270/270/270/271/432/432×1 |
| k12_s17_CoM-Fold | 157104128 | 4448256 | 150994944 | 155443200 | 1660928 | 见布局 | 4/4/8/8/12/12 |
| k12_s17_SharedCov | 157104128 | 4448256 | 150994944 | 155443200 | 1660928 | 见布局 | 4/4/8/8/12/12 |
| k12_s17_RRT-SVD | 157104128 | 4448256 | 150994944 | 155443200 | 1660928 | 见布局 | 4/4/8/8/12/12 |
| k12_s17_SVD-LLM_LoRA500 | 157104128 | 4265888 | 0 | 4265888 | 157104128 | 见布局 | 262/263/263/263/421/421×3 263/262/263/263/421/421×3 263/263/262/263/421/421×3 263/263/263/262/421/421×2 263/263/263/263/421/421×1 262/263/263/263/421/421×3 263/262/263/263/421/421×3 263/263/262/263/421/421×3 263/263/263/262/421/421×2 263/263/263/263/421/421×1 |

| ID | 目的索引 | 配置/步 | CIFAR T1 | T5 | I2T R1/5/10 | T2I R1/5/10 |
| --- | --- | --- | --- | --- | --- | --- |
| V101 | [Q15a](#goal-q15a) | 8 step0 · CoM-Fold | 40.92 | 71.39 | 25.60 / 45.70 / 55.10 | 24.92 / 47.12 / 56.86 |
| V102 | [Q15a](#goal-q15a) | 8 step0 · SharedCov | 23.37 | 51.64 | 19.90 / 37.30 / 45.80 | 20.22 / 41.24 / 51.00 |
| V103 | [Q15a](#goal-q15a) | 8 step0 · RRT-SVD | 1.35 | 5.53 | 0.10 / 0.90 / 1.40 | 1.08 / 3.64 / 6.10 |
| V104 | [Q15a](#goal-q15a) | 8 step0 · SVD-LLM_LoRA500 | 52.55 | 81.87 | 73.00 / 93.10 / 96.30 | 59.24 / 84.30 / 90.44 |
| V105 | [Q15a](#goal-q15a) | 8 step500 · CoM-Fold | 76.77 | 94.91 | 81.90 / 96.60 / 98.60 | 63.60 / 86.44 / 92.08 |
| V106 | [Q15a](#goal-q15a) | 8 step500 · SharedCov | 69.79 | 92.88 | 76.20 / 94.60 / 96.80 | 57.68 / 84.24 / 90.32 |
| V107 | [Q15a](#goal-q15a) | 8 step500 · RRT-SVD | 22.95 | 56.60 | 27.20 / 53.40 / 64.10 | 22.52 / 48.44 / 60.44 |
| V108 | [Q15a](#goal-q15a) | 8 step500 · SVD-LLM_LoRA500 | 72.92 | 93.84 | 83.00 / 97.20 / 99.30 | 63.82 / 87.08 / 92.50 |
| V109 | [Q15a](#goal-q15a) | 10 step0 · CoM-Fold | 18.95 | 43.23 | 2.60 / 6.60 / 9.80 | 3.78 / 10.28 / 15.14 |
| V110 | [Q15a](#goal-q15a) | 10 step0 · SharedCov | 9.68 | 27.51 | 3.40 / 11.00 / 17.00 | 7.50 / 18.10 / 25.88 |
| V111 | [Q15a](#goal-q15a) | 10 step0 · RRT-SVD | 1.33 | 5.60 | 0.10 / 0.50 / 1.10 | 0.68 / 2.34 / 4.40 |
| V112 | [Q15a](#goal-q15a) | 10 step0 · SVD-LLM_LoRA500 | 41.56 | 73.88 | 61.70 / 85.50 / 91.00 | 55.44 / 80.92 / 87.96 |
| V113 | [Q15a](#goal-q15a) | 10 step500 · CoM-Fold | 73.41 | 93.69 | 76.90 / 94.00 / 97.00 | 60.46 / 84.56 / 90.64 |
| V114 | [Q15a](#goal-q15a) | 10 step500 · SharedCov | 56.66 | 87.44 | 59.30 / 84.60 / 90.90 | 45.58 / 73.76 / 82.98 |
| V115 | [Q15a](#goal-q15a) | 10 step500 · RRT-SVD | 11.63 | 37.49 | 11.00 / 26.30 / 35.30 | 8.38 / 25.06 / 36.12 |
| V116 | [Q15a](#goal-q15a) | 10 step500 · SVD-LLM_LoRA500 | 70.29 | 93.09 | 81.80 / 96.40 / 98.40 | 62.60 / 86.12 / 91.76 |
| V117 | [Q15a](#goal-q15a) | 11 step0 · CoM-Fold | 6.74 | 19.33 | 1.00 / 2.20 / 4.00 | 0.96 / 3.36 / 5.80 |
| V118 | [Q15a](#goal-q15a) | 11 step0 · SharedCov | 2.28 | 9.09 | 0.20 / 1.00 / 2.00 | 1.14 / 3.74 / 6.30 |
| V119 | [Q15a](#goal-q15a) | 11 step0 · RRT-SVD | 1.17 | 6.14 | 0.00 / 0.50 / 1.10 | 0.70 / 1.70 / 2.98 |
| V120 | [Q15a](#goal-q15a) | 11 step0 · SVD-LLM_LoRA500 | 36.69 | 71.13 | 52.10 / 78.90 / 86.80 | 48.64 / 75.90 / 84.40 |
| V121 | [Q15a](#goal-q15a) | 11 step500 · CoM-Fold | 62.46 | 88.72 | 59.60 / 84.20 / 91.80 | 45.68 / 73.96 / 83.10 |
| V122 | [Q15a](#goal-q15a) | 11 step500 · SharedCov | 23.37 | 60.28 | 17.60 / 38.20 / 49.70 | 14.88 / 34.78 / 46.46 |
| V123 | [Q15a](#goal-q15a) | 11 step500 · RRT-SVD | 5.35 | 19.08 | 3.00 / 9.20 / 14.90 | 3.54 / 10.80 / 16.98 |
| V124 | [Q15a](#goal-q15a) | 11 step500 · SVD-LLM_LoRA500 | 67.94 | 92.31 | 79.20 / 95.90 / 98.20 | 60.76 / 85.42 / 91.18 |
| V125 | [Q15a](#goal-q15a) | 12 step0 · CoM-Fold | 3.91 | 13.51 | 0.20 / 0.90 / 1.70 | 0.64 / 2.74 / 4.34 |
| V126 | [Q15a](#goal-q15a) | 12 step0 · SharedCov | 1.28 | 5.56 | 0.10 / 0.50 / 1.30 | 0.68 / 2.28 / 3.84 |
| V127 | [Q15a](#goal-q15a) | 12 step0 · RRT-SVD | 0.93 | 5.20 | 0.10 / 0.50 / 0.80 | 0.44 / 1.50 / 2.50 |
| V128 | [Q15a](#goal-q15a) | 12 step0 · SVD-LLM_LoRA500 | 32.11 | 64.90 | 43.20 / 72.40 / 83.10 | 40.06 / 67.36 / 78.24 |
| V129 | [Q15a](#goal-q15a) | 12 step500 · CoM-Fold | 53.18 | 84.84 | 47.20 / 70.60 / 79.40 | 35.20 / 63.00 / 73.56 |
| V130 | [Q15a](#goal-q15a) | 12 step500 · SharedCov | 9.72 | 35.38 | 6.10 / 16.80 / 26.20 | 5.22 / 16.66 / 24.96 |
| V131 | [Q15a](#goal-q15a) | 12 step500 · RRT-SVD | 3.70 | 14.04 | 1.50 / 6.50 / 10.30 | 1.74 / 7.20 / 11.38 |
| V132 | [Q15a](#goal-q15a) | 12 step500 · SVD-LLM_LoRA500 | 62.27 | 90.30 | 74.90 / 93.90 / 97.60 | 57.92 / 83.58 / 90.10 |

#### Q16　32 层的压缩率交叉点、最优中心和三种子误差是否重复 24 层现象？

数据见 `outputs/engineer/com-loop-p15c/CLIP_VITH14_32L_MULTIRATIO_AND_3SEED_BENCHMARK.json`。

新训练臂的秩按层顺序连续压缩，×m 表示该六元组连续重复 m 次。适配与核相加为解冻后可训数。LoRA 核为 0，固定数含其整个原始学生。其余复用 §7.1–7.2。

| 训练键 | 部署 | 适配/LoRA | 核 | 可训合计 | 固定 | 修复处 | 秩表 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| k11_s17_CoM-Fold | 467852800 | 52405760 | 216268800 | 268674560 | 199178240 | [15, 26] | 44/44/88/88/132/132 |
| k11_s17_SharedCov | 467852800 | 52405760 | 216268800 | 268674560 | 199178240 | [15, 26] | 44/44/88/88/132/132 |
| k11_s17_SharedCov_OptCenter | 467852800 | 52405760 | 216268800 | 268674560 | 199178240 | [15, 26] | 44/44/88/88/132/132 |
| k11_s17_RRT-SVD | 467852800 | 52405760 | 216268800 | 268674560 | 199178240 | [15, 26] | 44/44/88/88/132/132 |
| k11_s17_SVD-LLM_LoRA500 | 467852800 | 5061440 | 0 | 5061440 | 467852800 | 见布局 | 397/397/397/398/635/635×2 397/397/398/397/635/635×3 397/398/397/397/635/635×3 398/397/397/397/635/635×2 398/397/397/398/635/635×1 397/397/397/398/635/635×2 397/397/398/397/635/635×3 397/398/397/397/635/635×3 398/397/397/397/635/635×2 398/397/397/398/635/635×1 |
| k15_s17_CoM-Fold | 354910720 | 18240000 | 294912000 | 313152000 | 41758720 | [15, 30] | 11/11/22/22/33/33 |
| k15_s17_SharedCov | 354910720 | 18240000 | 294912000 | 313152000 | 41758720 | [15, 30] | 11/11/22/22/33/33 |
| k15_s17_SharedCov_OptCenter | 354910720 | 18240000 | 294912000 | 313152000 | 41758720 | [15, 30] | 11/11/22/22/33/33 |
| k15_s17_RRT-SVD | 354910720 | 18240000 | 294912000 | 313152000 | 41758720 | [15, 30] | 11/11/22/22/33/33 |
| k15_s17_SVD-LLM_LoRA500 | 354910720 | 6701792 | 0 | 6701792 | 354910720 | 见布局 | 339/339/339/339/543/543×14 339/339/339/340/543/543×1 339/339/339/339/543/543×14 339/339/339/340/543/543×1 |
| k16_s17_CoM-Fold | 320949760 | 3973120 | 314572800 | 318545920 | 2403840 | [15, 31] | 2/2/4/4/6/6 |
| k16_s17_SharedCov | 320949760 | 3973120 | 314572800 | 318545920 | 2403840 | [15, 31] | 2/2/4/4/6/6 |
| k16_s17_SharedCov_OptCenter | 320949760 | 3973120 | 314572800 | 318545920 | 2403840 | [15, 31] | 2/2/4/4/6/6 |
| k16_s17_RRT-SVD | 320949760 | 3973120 | 314572800 | 318545920 | 2403840 | [15, 31] | 2/2/4/4/6/6 |
| k16_s17_SVD-LLM_LoRA500 | 320949760 | 7090208 | 0 | 7090208 | 320949760 | 见布局 | 323/323/323/323/518/518×15 323/323/323/324/518/518×1 323/323/323/323/518/518×15 323/323/323/324/518/518×1 |
| k14_s29_CoM-Fold | 408010240 | 51645440 | 275251200 | 326896640 | 81113600 | [15, 29] | 34/34/68/68/102/102 |
| k14_s29_SharedCov | 408010240 | 51645440 | 275251200 | 326896640 | 81113600 | [15, 29] | 34/34/68/68/102/102 |
| k14_s29_SVD-LLM_LoRA500 | 408010240 | 6385376 | 0 | 6385376 | 408010240 | 见布局 | 379/380/380/380/607/607×4 380/379/380/380/607/607×3 380/380/379/380/607/607×3 380/380/380/379/607/607×3 380/380/380/380/607/607×1 379/380/380/380/607/607×4 380/379/380/380/607/607×3 380/380/379/380/607/607×3 380/380/380/379/607/607×3 380/380/380/380/607/607×1 |
| k14_s43_CoM-Fold | 408010240 | 51645440 | 275251200 | 326896640 | 81113600 | [15, 29] | 34/34/68/68/102/102 |
| k14_s43_SharedCov | 408010240 | 51645440 | 275251200 | 326896640 | 81113600 | [15, 29] | 34/34/68/68/102/102 |
| k14_s43_SVD-LLM_LoRA500 | 408010240 | 6385376 | 0 | 6385376 | 408010240 | 见布局 | 379/380/380/380/607/607×4 380/379/380/380/607/607×3 380/380/379/380/607/607×3 380/380/380/379/607/607×3 380/380/380/380/607/607×1 379/380/380/380/607/607×4 380/379/380/380/607/607×3 380/380/379/380/607/607×3 380/380/380/379/607/607×3 380/380/380/380/607/607×1 |
| k14_s17_CoM-Fold | 408010240 | 51645440 | 275251200 | 326896640 | 81113600 | [15, 29] | 34/34/68/68/102/102 |
| k14_s17_SharedCov | 408010240 | 51645440 | 275251200 | 326896640 | 81113600 | [15, 29] | 34/34/68/68/102/102 |
| k14_s17_SharedCov_OptCenter | 408010240 | 51645440 | 275251200 | 326896640 | 81113600 | 见布局 | 34/34/68/68/102/102 |
| k14_s17_RRT-SVD | 408010240 | 51645440 | 275251200 | 326896640 | 81113600 | [15, 29] | 34/34/68/68/102/102 |
| k14_s17_SVD-LLM_LoRA500 | 408010240 | 6385376 | 0 | 6385376 | 408010240 | 见布局 | 379/380/380/380/607/607×4 380/379/380/380/607/607×3 380/380/379/380/607/607×3 380/380/380/379/607/607×3 380/380/380/380/607/607×1 379/380/380/380/607/607×4 380/379/380/380/607/607×3 380/380/379/380/607/607×3 380/380/380/379/607/607×3 380/380/380/380/607/607×1 |

| ID | 目的索引 | 配置/步 | CIFAR T1 | T5 | I2T R1/5/10 | T2I R1/5/10 |
| --- | --- | --- | --- | --- | --- | --- |
| V133 | [Q16](#goal-q16) | 11 step0 · CoM_Fold_CLIP | 71.42 | 92.66 | 78.80 / 94.50 / 96.50 | 66.76 / 87.12 / 92.28 |
| V134 | [Q16](#goal-q16) | 11 step0 · SharedCov_OptCenter_CLIP | 68.66 | 91.64 | 74.00 / 93.00 / 95.30 | 63.14 / 84.90 / 90.60 |
| V135 | [Q16](#goal-q16) | 11 step0 · SharedCov_CLIP | 54.97 | 85.43 | 57.70 / 83.20 / 89.70 | 54.32 / 78.48 / 85.58 |
| V136 | [Q16](#goal-q16) | 11 step0 · RRT_SVD_CLIP | 1.09 | 9.09 | 0.80 / 1.80 / 3.30 | 1.42 / 5.24 / 8.56 |
| V137 | [Q16](#goal-q16) | 11 step0 · SVD_LLM_H14_official_lora500 | 76.97 | 95.88 | 87.20 / 98.20 / 99.20 | 74.86 / 93.02 / 96.50 |
| V138 | [Q16](#goal-q16) | 11 step0 · Official_H14 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V139 | [Q16](#goal-q16) | 11 step500 · CoM_Fold_CLIP | 84.00 | 97.30 | 89.70 / 98.00 / 99.40 | 75.96 / 93.32 / 96.34 |
| V140 | [Q16](#goal-q16) | 11 step500 · SharedCov_OptCenter_CLIP | 83.54 | 97.28 | 88.80 / 97.90 / 99.40 | 74.92 / 93.14 / 96.10 |
| V141 | [Q16](#goal-q16) | 11 step500 · SharedCov_CLIP | 82.57 | 97.08 | 88.00 / 97.30 / 98.70 | 73.48 / 92.32 / 95.62 |
| V142 | [Q16](#goal-q16) | 11 step500 · RRT_SVD_CLIP | 70.07 | 93.77 | 67.30 / 89.40 / 94.10 | 57.64 / 81.84 / 88.26 |
| V143 | [Q16](#goal-q16) | 11 step500 · SVD_LLM_H14_official_lora500 | 83.30 | 97.05 | 89.90 / 98.90 / 99.60 | 75.94 / 93.72 / 96.74 |
| V144 | [Q16](#goal-q16) | 11 step500 · Official_H14 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V145 | [Q16](#goal-q16) | 14 step0 · CoM_Fold_CLIP | 67.16 | 90.50 | 62.30 / 85.50 / 91.10 | 55.36 / 77.60 / 84.18 |
| V146 | [Q16](#goal-q16) | 14 step0 · SharedCov_OptCenter_CLIP | 61.27 | 87.12 | 49.80 / 74.60 / 83.00 | 46.24 / 68.72 / 77.08 |
| V147 | [Q16](#goal-q16) | 14 step0 · SharedCov_CLIP | 39.04 | 73.59 | 27.90 / 51.00 / 62.00 | 29.96 / 51.38 / 60.96 |
| V148 | [Q16](#goal-q16) | 14 step0 · RRT_SVD_CLIP | 1.00 | 7.10 | 0.40 / 1.00 / 1.70 | 1.14 / 3.86 / 6.40 |
| V149 | [Q16](#goal-q16) | 14 step0 · SVD_LLM_H14_official_lora500 | 72.60 | 94.98 | 85.60 / 97.10 / 98.90 | 73.56 / 92.28 / 95.72 |
| V150 | [Q16](#goal-q16) | 14 step0 · Official_H14 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V151 | [Q16](#goal-q16) | 14 step500 · CoM_Fold_CLIP | 83.66 | 97.30 | 88.10 / 98.50 / 99.40 | 75.16 / 92.80 / 96.32 |
| V152 | [Q16](#goal-q16) | 14 step500 · SharedCov_OptCenter_CLIP | 83.16 | 97.14 | 87.10 / 97.70 / 99.00 | 74.12 / 92.56 / 95.92 |
| V153 | [Q16](#goal-q16) | 14 step500 · SharedCov_CLIP | 80.95 | 96.79 | 84.20 / 96.50 / 98.70 | 70.84 / 90.94 / 95.06 |
| V154 | [Q16](#goal-q16) | 14 step500 · RRT_SVD_CLIP | 61.00 | 90.54 | 51.70 / 78.30 / 87.30 | 44.30 / 71.64 / 80.78 |
| V155 | [Q16](#goal-q16) | 14 step500 · SVD_LLM_H14_official_lora500 | 82.29 | 96.93 | 89.50 / 98.70 / 99.50 | 75.38 / 93.74 / 96.86 |
| V156 | [Q16](#goal-q16) | 14 step500 · Official_H14 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V157 | [Q16](#goal-q16) | 15 step0 · CoM_Fold_CLIP | 34.78 | 65.23 | 7.40 / 19.10 / 26.20 | 9.24 / 19.72 / 25.60 |
| V158 | [Q16](#goal-q16) | 15 step0 · SharedCov_OptCenter_CLIP | 33.87 | 65.79 | 6.00 / 16.70 / 23.80 | 7.32 / 16.92 / 22.94 |
| V159 | [Q16](#goal-q16) | 15 step0 · SharedCov_CLIP | 1.50 | 14.04 | 0.50 / 1.80 / 3.40 | 1.52 / 4.76 / 7.52 |
| V160 | [Q16](#goal-q16) | 15 step0 · RRT_SVD_CLIP | 1.06 | 6.42 | 0.20 / 0.40 / 1.10 | 0.46 / 1.90 / 3.66 |
| V161 | [Q16](#goal-q16) | 15 step0 · SVD_LLM_H14_official_lora500 | 67.35 | 93.54 | 78.90 / 94.60 / 97.60 | 68.80 / 89.36 / 93.70 |
| V162 | [Q16](#goal-q16) | 15 step0 · Official_H14 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V163 | [Q16](#goal-q16) | 15 step500 · CoM_Fold_CLIP | 78.84 | 96.22 | 79.80 / 94.40 / 96.80 | 66.56 / 87.92 / 93.10 |
| V164 | [Q16](#goal-q16) | 15 step500 · SharedCov_OptCenter_CLIP | 78.12 | 95.80 | 78.00 / 93.50 / 96.20 | 64.50 / 86.54 / 92.16 |
| V165 | [Q16](#goal-q16) | 15 step500 · SharedCov_CLIP | 60.76 | 90.59 | 50.60 / 77.30 / 85.00 | 42.86 / 69.10 / 78.66 |
| V166 | [Q16](#goal-q16) | 15 step500 · RRT_SVD_CLIP | 20.05 | 53.69 | 9.90 / 24.30 / 32.10 | 7.38 / 20.28 / 29.28 |
| V167 | [Q16](#goal-q16) | 15 step500 · SVD_LLM_H14_official_lora500 | 80.52 | 96.81 | 88.00 / 98.10 / 99.20 | 74.50 / 93.02 / 96.32 |
| V168 | [Q16](#goal-q16) | 15 step500 · Official_H14 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V169 | [Q16](#goal-q16) | 16 step0 · CoM_Fold_CLIP | 4.36 | 23.68 | 1.30 / 3.90 / 6.70 | 1.80 / 5.08 / 8.06 |
| V170 | [Q16](#goal-q16) | 16 step0 · SharedCov_OptCenter_CLIP | 9.26 | 31.15 | 1.10 / 4.70 / 7.70 | 1.82 / 5.32 / 8.74 |
| V171 | [Q16](#goal-q16) | 16 step0 · SharedCov_CLIP | 1.58 | 7.08 | 0.20 / 0.60 / 1.20 | 0.58 / 2.04 / 3.38 |
| V172 | [Q16](#goal-q16) | 16 step0 · RRT_SVD_CLIP | 1.00 | 5.66 | 0.10 / 0.40 / 1.10 | 0.18 / 1.04 / 1.96 |
| V173 | [Q16](#goal-q16) | 16 step0 · SVD_LLM_H14_official_lora500 | 62.76 | 92.49 | 74.10 / 91.70 / 95.80 | 64.54 / 86.24 / 91.62 |
| V174 | [Q16](#goal-q16) | 16 step0 · Official_H14 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V175 | [Q16](#goal-q16) | 16 step500 · CoM_Fold_CLIP | 71.34 | 94.43 | 65.00 / 86.20 / 92.20 | 54.42 / 79.18 / 86.66 |
| V176 | [Q16](#goal-q16) | 16 step500 · SharedCov_OptCenter_CLIP | 70.79 | 94.36 | 62.90 / 85.40 / 91.60 | 53.44 / 78.60 / 86.34 |
| V177 | [Q16](#goal-q16) | 16 step500 · SharedCov_CLIP | 20.90 | 56.55 | 7.40 / 21.70 / 29.20 | 6.22 / 18.70 / 26.42 |
| V178 | [Q16](#goal-q16) | 16 step500 · RRT_SVD_CLIP | 9.64 | 35.20 | 3.00 / 10.00 / 17.10 | 3.08 / 10.74 / 16.88 |
| V179 | [Q16](#goal-q16) | 16 step500 · SVD_LLM_H14_official_lora500 | 78.89 | 96.70 | 86.20 / 97.50 / 99.10 | 72.92 / 92.34 / 95.94 |
| V180 | [Q16](#goal-q16) | 16 step500 · Official_H14 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V181 | [Q16](#goal-q16) | 14 三种子 step0 · CoM_Fold_CLIP | 65.59±1.64 | 89.53±1.09 | 60.17±2.10 / 84.57±1.01 / 90.53±0.67 | 53.86±1.39 / 76.29±1.25 / 83.44±0.87 |
| V182 | [Q16](#goal-q16) | 14 三种子 step0 · SharedCov_CLIP | 37.54±1.86 | 72.22±1.48 | 26.10±1.56 / 50.40±0.66 / 61.20±0.75 | 28.96±0.95 / 50.20±1.11 / 59.29±1.47 |
| V183 | [Q16](#goal-q16) | 14 三种子 step0 · SVD_LLM_H14_official_lora500 | 72.32±0.95 | 94.77±0.26 | 85.10±0.44 / 97.20±0.17 / 98.87±0.15 | 73.42±0.16 / 92.11±0.21 / 95.65±0.10 |
| V184 | [Q16](#goal-q16) | 14 三种子 step0 · Official_H14 | 84.72±0.00 | 97.39±0.00 | 90.60±0.00 / 99.20±0.00 / 99.70±0.00 | 77.62±0.00 / 94.20±0.00 / 96.60±0.00 |
| V185 | [Q16](#goal-q16) | 14 三种子 step500 · CoM_Fold_CLIP | 83.75±0.12 | 97.29±0.04 | 88.00±0.10 / 98.37±0.12 / 99.53±0.15 | 74.87±0.30 / 92.91±0.23 / 96.17±0.13 |
| V186 | [Q16](#goal-q16) | 14 三种子 step500 · SharedCov_CLIP | 80.83±0.11 | 96.82±0.07 | 83.47±0.67 / 96.47±0.15 / 98.73±0.25 | 70.61±0.20 / 90.55±0.34 / 94.77±0.26 |
| V187 | [Q16](#goal-q16) | 14 三种子 step500 · SVD_LLM_H14_official_lora500 | 82.06±0.20 | 96.88±0.04 | 88.87±0.71 / 98.53±0.29 / 99.60±0.10 | 75.59±0.26 / 93.62±0.11 / 96.68±0.18 |
| V188 | [Q16](#goal-q16) | 14 三种子 step500 · Official_H14 | 84.72±0.00 | 97.39±0.00 | 90.60±0.00 / 99.20±0.00 / 99.70±0.00 | 77.62±0.00 / 94.20±0.00 / 96.60±0.00 |

#### Q18　固定部署总量，比较保留边界、保护中层和改投到低秩分支的效果。

数据见 `outputs/engineer/com-loop-p15c/CLIP_BOUNDARY_VS_RANK_DECONFOUND_BENCHMARK.json`。

新训练臂的秩按层顺序连续压缩，×m 表示该六元组连续重复 m 次。适配与核相加为解冻后可训数。LoRA 核为 0，固定数含其整个原始学生。其余复用 §7.1–7.2。

| 训练键 | 部署 | 适配/LoRA | 核 | 可训合计 | 固定 | 修复处 | 秩表 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B16_Mid2_5x2 | 55967232 | 5260800 | 35389440 | 40650240 | 15316992 | [4, 11] | 16/16/32/32/48/48×5 |
| B16_End0_6x2_eq35 | 55967232 | 12358656 | 42467328 | 54825984 | 1141248 | [5, 11] | 31/32/63/63/95/95×6 |
| L14_Mid4_10x2 | 196491264 | 18616320 | 125829120 | 144445440 | 52045824 | [9, 23] | 21/21/43/43/64/64×10 |
| L14_End2_11x2_eq35 | 196491264 | 31225856 | 138412032 | 169637888 | 26853376 | [11, 22] | 32/33/65/66/98/98×1 33/33/65/66/98/98×1 32/33/65/66/98/98×1 33/33/65/66/98/98×1 32/33/65/66/98/98×1 33/33/65/66/98/98×1 33/32/65/66/98/98×1 33/33/65/66/98/98×1 33/32/65/66/98/98×1 33/33/65/66/98/98×2 |
| L14_End0_12x2_eq35 | 196491264 | 43835392 | 150994944 | 194830336 | 1660928 | [11, 23] | 42/43/85/85/126/126×3 42/43/85/86/126/126×1 42/43/85/85/126/126×2 43/42/85/85/126/126×1 43/42/85/86/126/126×1 43/42/85/85/126/126×3 43/43/85/86/126/126×1 |
| H14_Mid4_14x2 | 408010240 | 51645440 | 275251200 | 326896640 | 81113600 | [13, 31] | 34/34/68/68/102/102×14 |
| H14_End2_15x2_eq35 | 408010240 | 71339520 | 294912000 | 366251520 | 41758720 | [15, 30] | 43/44/87/87/132/132×1 44/43/88/87/132/132×1 44/44/88/87/132/132×1 44/43/88/87/132/132×1 44/44/88/87/132/132×1 44/43/88/87/132/132×1 44/44/88/87/132/132×1 44/43/88/87/132/132×1 44/44/87/88/132/132×1 43/44/87/88/132/132×1 44/44/87/88/132/132×1 43/44/87/88/132/132×1 44/44/87/88/132/132×1 43/44/87/88/132/132×1 44/44/87/88/132/132×1 |
| H14_End0_16x2_eq35 | 408010240 | 91033600 | 314572800 | 405606400 | 2403840 | [15, 31] | 52/52/104/105/158/158×1 53/52/105/105/158/158×4 53/52/104/105/158/158×1 53/52/105/105/158/158×2 52/53/105/105/158/158×2 52/53/105/104/158/158×1 52/53/105/105/158/158×5 |
| L14_CoM_End4_41 | 179001344 | 1126400 | 125829120 | 126955520 | 52045824 | [11, 21] | 1/1/2/2/3/3×10 |
| L14_CoM_End2_41 | 179001344 | 13735936 | 138412032 | 152147968 | 26853376 | [11, 22] | 13/14/27/28/43/43×1 14/14/28/28/43/43×1 14/14/27/28/43/43×1 14/14/28/28/43/43×1 14/14/27/28/43/43×1 14/13/28/28/43/43×1 14/14/28/27/43/43×1 14/14/28/28/43/43×1 14/14/28/27/43/43×1 14/14/28/28/43/43×2 |
| L14_CoM_End0_41 | 179001344 | 26345472 | 150994944 | 177340416 | 1660928 | [11, 23] | 24/25/49/50/76/76×1 25/25/50/50/76/76×2 25/25/49/50/76/76×1 25/25/50/50/76/76×2 24/25/49/50/76/76×1 25/25/50/50/76/76×2 25/25/49/50/76/76×1 25/25/50/50/76/76×2 |
| L14_SharedCov_End4_41 | 179001344 | 1126400 | 125829120 | 126955520 | 52045824 | [11, 21] | 1/1/2/2/3/3×10 |
| SVD_LLM_L14_End4_41_official_lora500 | 179001344 | 3543392 | 0 | 3543392 | 179001344 | 见布局 | 258/258/258/259/412/412×2 258/258/259/258/412/412×3 258/259/258/258/412/412×3 259/258/258/258/412/412×1 259/258/258/259/412/412×1 258/258/258/259/412/412×2 258/258/259/258/412/412×3 258/259/258/258/412/412×3 259/258/258/258/412/412×1 259/258/258/259/412/412×1 |
| H14_CoM_End4_43 | 358336000 | 1971200 | 275251200 | 277222400 | 81113600 | [15, 29] | 1/1/2/2/3/3×14 |
| H14_CoM_End2_43 | 358336000 | 21665280 | 294912000 | 316577280 | 41758720 | [15, 30] | 13/13/26/27/39/39×1 14/13/27/27/39/39×2 14/13/27/26/39/39×1 13/14/27/27/39/39×3 13/13/27/26/39/39×1 14/13/27/27/39/39×3 13/14/26/27/39/39×1 13/14/27/27/39/39×3 |
| H14_CoM_End0_43 | 358336000 | 41359360 | 314572800 | 355932160 | 2403840 | [15, 31] | 23/24/47/48/71/71×1 24/24/48/48/71/71×1 24/24/47/48/71/71×1 24/24/48/48/71/71×1 24/24/48/47/71/71×1 23/24/48/48/71/71×1 24/24/48/47/71/71×1 24/24/48/48/71/71×2 24/24/47/48/71/71×1 24/23/48/48/71/71×1 24/24/47/48/71/71×1 24/24/48/48/71/71×1 24/24/48/47/71/71×1 24/24/48/48/71/71×2 |
| H14_SharedCov_End4_43 | 358336000 | 1971200 | 275251200 | 277222400 | 81113600 | [15, 29] | 1/1/2/2/3/3×14 |
| SVD_LLM_H14_End4_43_official_lora500 | 358336000 | 6198560 | 0 | 6198560 | 358336000 | 见布局 | 321/322/321/322/515/515×7 322/321/322/321/515/515×6 322/321/322/322/515/515×1 321/322/321/322/515/515×7 322/321/322/321/515/515×6 322/321/322/322/515/515×1 |

| ID | 目的索引 | 配置/步 | CIFAR T1 | T5 | I2T R1/5/10 | T2I R1/5/10 |
| --- | --- | --- | --- | --- | --- | --- |
| V189 | [Q18](#goal-q18) | B16_35 step0 · Official_B16 | 68.36 | 89.45 | 82.20 / 96.60 / 99.00 | 62.08 / 85.70 / 91.90 |
| V190 | [Q18](#goal-q18) | B16_35 step0 · B16_End2_5x2 | 4.87 | 17.26 | 0.70 / 2.70 / 4.90 | 1.32 / 4.52 / 7.36 |
| V191 | [Q18](#goal-q18) | B16_35 step0 · B16_Mid2_5x2 | 9.71 | 28.19 | 0.90 / 4.70 / 8.00 | 2.76 / 7.92 / 11.82 |
| V192 | [Q18](#goal-q18) | B16_35 step0 · B16_End0_6x2_eq35 | 5.94 | 19.97 | 2.10 / 7.70 / 12.10 | 4.14 / 11.34 / 16.36 |
| V193 | [Q18](#goal-q18) | B16_35 step0 · B16_SharedCov_End2 | 4.62 | 17.13 | 0.90 / 2.90 / 5.30 | 1.80 / 6.20 / 9.40 |
| V194 | [Q18](#goal-q18) | B16_35 step0 · B16_SVDLLM_End2 | 37.08 | 68.81 | 38.30 / 64.20 / 75.10 | 33.16 / 59.52 / 69.82 |
| V195 | [Q18](#goal-q18) | B16_35 step500 · Official_B16 | 68.36 | 89.45 | 82.20 / 96.60 / 99.00 | 62.08 / 85.70 / 91.90 |
| V196 | [Q18](#goal-q18) | B16_35 step500 · B16_End2_5x2 | 48.89 | 80.40 | 48.80 / 74.00 / 81.40 | 32.74 / 60.96 / 72.38 |
| V197 | [Q18](#goal-q18) | B16_35 step500 · B16_Mid2_5x2 | 55.22 | 83.87 | 50.00 / 75.90 / 83.50 | 34.44 / 61.80 / 73.40 |
| V198 | [Q18](#goal-q18) | B16_35 step500 · B16_End0_6x2_eq35 | 60.57 | 86.73 | 62.80 / 85.40 / 91.10 | 46.02 / 73.04 / 81.22 |
| V199 | [Q18](#goal-q18) | B16_35 step500 · B16_SharedCov_End2 | 33.47 | 68.78 | 30.20 / 55.80 / 65.90 | 21.82 / 45.72 / 57.80 |
| V200 | [Q18](#goal-q18) | B16_35 step500 · B16_SVDLLM_End2 | 56.78 | 86.13 | 68.00 / 90.00 / 94.40 | 48.60 / 77.72 / 85.64 |
| V201 | [Q18](#goal-q18) | L14_35 step0 · Official_L14 | 77.31 | 93.60 | 85.20 / 97.50 / 99.10 | 64.92 / 87.20 / 92.06 |
| V202 | [Q18](#goal-q18) | L14_35 step0 · L14_End4_10x2 | 18.95 | 43.23 | 2.60 / 6.60 / 9.80 | 3.78 / 10.28 / 15.14 |
| V203 | [Q18](#goal-q18) | L14_35 step0 · L14_Mid4_10x2 | 47.05 | 75.65 | 17.10 / 34.70 / 44.30 | 17.14 / 35.54 / 43.94 |
| V204 | [Q18](#goal-q18) | L14_35 step0 · L14_End2_11x2_eq35 | 32.64 | 59.99 | 6.60 / 17.00 / 21.90 | 9.58 / 21.20 / 28.18 |
| V205 | [Q18](#goal-q18) | L14_35 step0 · L14_End0_12x2_eq35 | 38.79 | 66.91 | 27.50 / 49.40 / 58.60 | 24.88 / 46.46 / 56.48 |
| V206 | [Q18](#goal-q18) | L14_35 step0 · L14_SharedCov_End4 | 9.68 | 27.51 | 3.40 / 11.00 / 17.00 | 7.50 / 18.10 / 25.88 |
| V207 | [Q18](#goal-q18) | L14_35 step0 · L14_SVDLLM_End4 | 41.56 | 73.88 | 61.70 / 85.50 / 91.00 | 55.44 / 80.92 / 87.96 |
| V208 | [Q18](#goal-q18) | L14_35 step500 · Official_L14 | 77.31 | 93.60 | 85.20 / 97.50 / 99.10 | 64.92 / 87.20 / 92.06 |
| V209 | [Q18](#goal-q18) | L14_35 step500 · L14_End4_10x2 | 73.41 | 93.69 | 76.90 / 94.00 / 97.00 | 60.46 / 84.56 / 90.64 |
| V210 | [Q18](#goal-q18) | L14_35 step500 · L14_Mid4_10x2 | 76.72 | 94.71 | 79.30 / 94.70 / 98.00 | 61.88 / 85.88 / 92.36 |
| V211 | [Q18](#goal-q18) | L14_35 step500 · L14_End2_11x2_eq35 | 76.84 | 94.77 | 81.30 / 96.30 / 98.40 | 63.02 / 86.42 / 92.22 |
| V212 | [Q18](#goal-q18) | L14_35 step500 · L14_End0_12x2_eq35 | 77.81 | 94.97 | 82.20 / 97.20 / 98.70 | 64.38 / 88.06 / 93.30 |
| V213 | [Q18](#goal-q18) | L14_35 step500 · L14_SharedCov_End4 | 56.66 | 87.44 | 59.30 / 84.60 / 90.90 | 45.58 / 73.76 / 82.98 |
| V214 | [Q18](#goal-q18) | L14_35 step500 · L14_SVDLLM_End4 | 70.29 | 93.09 | 81.80 / 96.40 / 98.40 | 62.60 / 86.12 / 91.76 |
| V215 | [Q18](#goal-q18) | H14_35 step0 · Official_H14 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V216 | [Q18](#goal-q18) | H14_35 step0 · H14_End4_14x2 | 67.16 | 90.50 | 62.30 / 85.50 / 91.10 | 55.36 / 77.60 / 84.18 |
| V217 | [Q18](#goal-q18) | H14_35 step0 · H14_Mid4_14x2 | 73.35 | 93.42 | 76.00 / 92.40 / 96.20 | 64.98 / 86.14 / 91.26 |
| V218 | [Q18](#goal-q18) | H14_35 step0 · H14_End2_15x2_eq35 | 71.08 | 92.91 | 75.00 / 93.30 / 96.50 | 64.30 / 85.84 / 90.92 |
| V219 | [Q18](#goal-q18) | H14_35 step0 · H14_End0_16x2_eq35 | 73.67 | 93.92 | 82.90 / 95.90 / 97.80 | 69.74 / 89.62 / 94.04 |
| V220 | [Q18](#goal-q18) | H14_35 step0 · H14_SharedCov_End4 | 39.04 | 73.59 | 27.90 / 51.00 / 62.00 | 29.96 / 51.38 / 60.96 |
| V221 | [Q18](#goal-q18) | H14_35 step0 · H14_SVDLLM_End4 | 72.60 | 94.98 | 85.60 / 97.10 / 98.90 | 73.56 / 92.28 / 95.72 |
| V222 | [Q18](#goal-q18) | H14_35 step500 · Official_H14 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V223 | [Q18](#goal-q18) | H14_35 step500 · H14_End4_14x2 | 83.66 | 97.30 | 88.10 / 98.50 / 99.40 | 75.16 / 92.80 / 96.32 |
| V224 | [Q18](#goal-q18) | H14_35 step500 · H14_Mid4_14x2 | 84.18 | 97.20 | 88.90 / 98.80 / 99.80 | 75.54 / 93.44 / 96.40 |
| V225 | [Q18](#goal-q18) | H14_35 step500 · H14_End2_15x2_eq35 | 84.42 | 97.39 | 89.00 / 98.40 / 99.50 | 76.06 / 93.50 / 96.42 |
| V226 | [Q18](#goal-q18) | H14_35 step500 · H14_End0_16x2_eq35 | 84.46 | 97.61 | 89.00 / 98.20 / 99.70 | 76.28 / 93.58 / 96.52 |
| V227 | [Q18](#goal-q18) | H14_35 step500 · H14_SharedCov_End4 | 80.95 | 96.79 | 84.20 / 96.50 / 98.70 | 70.84 / 90.94 / 95.06 |
| V228 | [Q18](#goal-q18) | H14_35 step500 · H14_SVDLLM_End4 | 82.29 | 96.93 | 89.50 / 98.70 / 99.50 | 75.38 / 93.74 / 96.86 |
| V229 | [Q18](#goal-q18) | L14_41 step0 · Official_L14 | 77.31 | 93.60 | 85.20 / 97.50 / 99.10 | 64.92 / 87.20 / 92.06 |
| V230 | [Q18](#goal-q18) | L14_41 step0 · L14_CoM_End4_41 | 2.30 | 8.99 | 0.10 / 1.40 / 2.80 | 0.50 / 1.78 / 3.12 |
| V231 | [Q18](#goal-q18) | L14_41 step0 · L14_CoM_End2_41 | 12.38 | 31.34 | 0.90 / 3.80 / 5.90 | 2.42 / 6.56 / 9.42 |
| V232 | [Q18](#goal-q18) | L14_41 step0 · L14_CoM_End0_41 | 19.36 | 44.56 | 3.50 / 10.20 / 14.50 | 5.36 / 13.40 / 18.08 |
| V233 | [Q18](#goal-q18) | L14_41 step0 · L14_SharedCov_End4_41 | 0.94 | 5.28 | 0.10 / 0.60 / 1.00 | 0.68 / 2.68 / 4.62 |
| V234 | [Q18](#goal-q18) | L14_41 step0 · SVD_LLM_L14_End4_41_official_lora500 | 32.12 | 64.17 | 44.90 / 73.20 / 80.70 | 43.88 / 71.18 / 80.54 |
| V235 | [Q18](#goal-q18) | L14_41 step500 · Official_L14 | 77.31 | 93.60 | 85.20 / 97.50 / 99.10 | 64.92 / 87.20 / 92.06 |
| V236 | [Q18](#goal-q18) | L14_41 step500 · L14_CoM_End4_41 | 41.39 | 76.71 | 39.30 / 64.50 / 73.60 | 29.98 / 55.16 / 65.72 |
| V237 | [Q18](#goal-q18) | L14_41 step500 · L14_CoM_End2_41 | 69.88 | 92.00 | 69.70 / 90.80 / 95.10 | 53.66 / 80.56 / 88.22 |
| V238 | [Q18](#goal-q18) | L14_41 step500 · L14_CoM_End0_41 | 74.85 | 94.29 | 79.10 / 94.30 / 96.90 | 60.84 / 85.90 / 91.92 |
| V239 | [Q18](#goal-q18) | L14_41 step500 · L14_SharedCov_End4_41 | 5.88 | 20.04 | 3.40 / 10.60 / 16.30 | 3.80 / 11.96 / 18.74 |
| V240 | [Q18](#goal-q18) | L14_41 step500 · SVD_LLM_L14_End4_41_official_lora500 | 65.71 | 91.59 | 78.70 / 95.10 / 97.70 | 60.08 / 84.22 / 90.56 |
| V241 | [Q18](#goal-q18) | H14_43 step0 · Official_H14 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V242 | [Q18](#goal-q18) | H14_43 step0 · H14_CoM_End4_43 | 2.62 | 29.96 | 1.20 / 3.40 / 5.90 | 1.72 / 5.68 / 8.48 |
| V243 | [Q18](#goal-q18) | H14_43 step0 · H14_CoM_End2_43 | 39.60 | 70.76 | 10.10 / 24.10 / 33.00 | 12.10 / 24.58 / 31.58 |
| V244 | [Q18](#goal-q18) | H14_43 step0 · H14_CoM_End0_43 | 52.93 | 82.15 | 32.40 / 57.90 / 66.80 | 28.94 / 48.16 / 57.32 |
| V245 | [Q18](#goal-q18) | H14_43 step0 · H14_SharedCov_End4_43 | 2.08 | 8.33 | 0.20 / 1.00 / 1.80 | 0.58 / 1.94 / 3.46 |
| V246 | [Q18](#goal-q18) | H14_43 step0 · SVD_LLM_H14_End4_43_official_lora500 | 65.70 | 92.98 | 76.90 / 92.80 / 95.90 | 67.12 / 87.84 / 92.62 |
| V247 | [Q18](#goal-q18) | H14_43 step500 · Official_H14 | 84.72 | 97.39 | 90.60 / 99.20 / 99.70 | 77.62 / 94.20 / 96.60 |
| V248 | [Q18](#goal-q18) | H14_43 step500 · H14_CoM_End4_43 | 70.13 | 94.02 | 64.40 / 86.50 / 91.70 | 54.68 / 78.86 / 86.30 |
| V249 | [Q18](#goal-q18) | H14_43 step500 · H14_CoM_End2_43 | 79.59 | 96.38 | 82.00 / 94.90 / 97.10 | 67.88 / 89.00 / 93.88 |
| V250 | [Q18](#goal-q18) | H14_43 step500 · H14_CoM_End0_43 | 81.97 | 96.95 | 85.30 / 97.80 / 99.00 | 71.58 / 91.68 / 95.40 |
| V251 | [Q18](#goal-q18) | H14_43 step500 · H14_SharedCov_End4_43 | 16.91 | 49.37 | 7.30 / 18.90 / 27.60 | 6.00 / 17.80 / 25.56 |
| V252 | [Q18](#goal-q18) | H14_43 step500 · SVD_LLM_H14_End4_43_official_lora500 | 79.95 | 96.62 | 87.40 / 98.20 / 99.20 | 73.74 / 92.70 / 96.08 |

<a id="sec-8"></a>

## 8　3D 点云 · Uni3D-L

### 8.1　几何校准与完整下游

BAAI/Uni3D，EVA02-L，24×1,024，16 头，MLP 2,730，512 组×64 点。3+9×2+3 的 i=3…11 与 i+9 配对，15 个物理块。307,350,312→205,328,872，含未调用的图像分支 2,678,760，剔除 logit scale。实际活动 304,671,552→202,650,112。七秩同 H6。Memory 99,328，宽 32，U 零起点。四个循环臂均保留 Memory 和 REPAIR。

**协议 U**　ModelNet40 train 9,843，经两套 test 2,468 去重检查。default_rng(17) 置换后顺取 96/24/2,000 个互斥对象用于校准/留出/蒸馏。10,000 点，XYZ 中心化、单位最大半径，训练 RGB 固定 100/255，测试原 RGB/255，ScanObjectNN 用 .4。FP32 缓存分组与教师。H=XᵀX/(96×513) 加 .001 tr(H)/d。CoM/SharedCov/Iso/RRT 的中心和因子按 §2，第 11、20 块顺序 REPAIR，std 下限 1e−6。

单卡 BF16，FP32 主权重与损失，seed 17，B4×1，一遍 500 步，L=1−mean cos(512 patch)+1−cos(projected CLS)，无温度。AdamW fused β=(.9,.98)，WD=0，全局 clip 1，按 §2 的 q(s) 和 2.5e−5/3.75e−6。先训中段向量、A/B 和 Memory 共 11,550,352，101 步解冻 63 个核心矩阵 113,227,776，合计 124,778,128。逐步 BF16 监控，0/500 固定步 FP32 端点。旧 SVD-LLM 中间 18 层独立白化，72 个注意力/54 个 MLP 总秩 20,462/21,984，按相邻整数商差均布在 284–285/407–408。双出口修复，无 Memory。100 步只训 344,016 个向量元素，随后按核 LR 加训 252 个因子 124,434,112。

EVA02-E-14-plus 文本塔，64 模板，归一→均值→归一。ZS 看余弦。顺序为 MN test、Scan 合集、OBJ_BG、OBJ_ONLY、PB_T50_RS、LVIS。Scan 合集含 BG 训练对象，仅作零样本。BG 与 ONLY 各 2,309/581，PB 11,416/2,882，LVIS 46,205 个对象 1,156 类。ridge 用单位 CLS，训练集中心化、带截距、α=1，列顺序 MN/BG/ONLY/PB。对象配对 bootstrap seed 17、10,000 次、95% 百分位，PB 按扰动实例。初版直接重抽，full 合并命中模式做多项抽样。单轮 LP→FT 只在 MN/BG，种子 17/29/43，无增强、固定 BN，ridge 初始化头 41,000/15,375 参数，单位 CLS 头 logits ×10 后 CE。BF16，B32=16×2 含尾批，308/73 更新。AdamW fused β=(.9,.98)，WD=.05，clip 1，主干/头 1e−5/1e−3，31/8 步预热，余弦至 .1 倍。报末轮 Top-1 三种子均值±样本 SD。

实现见 `.aris/workbench/outputs/engineer/uni3d_comfold/uni_core.py:15-34`、`.aris/workbench/outputs/engineer/uni3d_comfold/uni_core.py:51-117`、`.aris/workbench/outputs/engineer/uni3d_comfold/foldpair.py:7-60`、`.aris/workbench/outputs/engineer/uni3d_comfold/cloud.py:17-21`、`.aris/workbench/outputs/engineer/uni3d_comfold/cloud.py:36-68`、`.aris/workbench/outputs/engineer/uni3d_comfold/cloud.py:94-101`、`.aris/workbench/outputs/engineer/uni3d_comfold/stage_u.py:29-96`、`.aris/workbench/outputs/engineer/uni3d_comfold/distill.py:23-51`、`.aris/workbench/outputs/engineer/uni3d_comfold/distill.py:55-89`、`.aris/workbench/outputs/engineer/uni3d_comfold/distill.py:101-151`、`.aris/workbench/outputs/engineer/uni3d_comfold/distill.py:168-197`、`.aris/workbench/outputs/engineer/uni3d_comfold/evaluate.py:6-51`、`.aris/workbench/outputs/engineer/uni3d_comfold/evaluate.py:64-95`、`.aris/workbench/outputs/engineer/uni3d_comfold/transfer.py:3-5`、`.aris/workbench/outputs/engineer/uni3d_comfold/transfer.py:33-111`、`.aris/workbench/outputs/engineer/uni3d_comfold/transfer.py:128-136`、`.aris/workbench/outputs/engineer/uni3d_comfold/finish_transfer.py:61-114`、`.aris/workbench/outputs/engineer/defusal/uplus.py:16-25`、`.aris/workbench/outputs/engineer/defusal/uplus.py:37-113`、`.aris/workbench/outputs/engineer/defusal/uplus.py:159-172`、`.aris/workbench/outputs/engineer/defusal/uplus.py:233-319`。

数据见 `outputs/engineer/com-loop-uni3d/UNI3D_L_COMFOLD_BENCHMARK.json`、`outputs/engineer/com-loop-uni3d/UNI3D_L_FULL_DOWNSTREAM_BENCHMARK.json`。

| ID | 目的索引 | 模型 | token | pooled | ZS T1，Q5 省略 Scan 合集 | ridge T1 | MN FT | BG FT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U001 | [U0](#goal-u0) | Official_Uni3D_L | 1.000000 | 1.000000 | 86.30 / 58.24 / 63.51 / 60.76 / 46.88 / 53.17 | 93.27 / 89.33 / 87.44 / 79.60 | 92.79±0.18 | 91.11±0.20 |
| U002 | [U0](#goal-u0) | CoM-Fold_s0 | 0.999251 | 0.850914 | 85.98 / 58.17 / 60.24 / 57.66 / 46.43 / 43.38 | 92.83 / 89.33 / 87.95 / 80.08 | 92.75±0.35 | 91.45±0.43 |
| U003 | [U0](#goal-u0) | SharedCov_s0 | 0.997570 | 0.695307 | 82.54 / 49.07 / 49.40 / 50.09 / 37.96 / 29.50 | 92.46 / 86.40 / 85.89 / 79.04 | 92.45±0.39 | 89.73±0.55 |
| U004 | [U0](#goal-u0) | Iso-CoM_s0 | 0.994909 | 0.578918 | 76.50 / 40.28 / 36.66 / 42.34 / 28.11 / 30.80 | 91.09 / 84.68 / 85.71 / 78.14 | 92.34±0.14 | 88.41±0.55 |
| U005 | [U0](#goal-u0) | RRT-SVD_s0 | 0.993602 | 0.440661 | 63.98 / 28.89 / 23.75 / 30.98 / 17.70 / 15.07 | 89.75 / 83.65 / 84.34 / 77.06 | 91.92±0.41 | 86.92±0.52 |
| U006 | [U0](#goal-u0) | CoM-Fold_s500 | 0.998988 | 0.901064 | 86.59 / 62.39 / 64.72 / 61.96 / 49.13 / 44.58 | 92.83 / 90.53 / 87.61 / 80.22 | 92.86±0.55 | 91.91±0.17 |
| U007 | [U0](#goal-u0) | SharedCov_s500 | 0.997041 | 0.852919 | 85.70 / 60.17 / 59.04 / 60.76 / 45.66 / 37.87 | 92.75 / 86.23 / 87.44 / 78.97 | 92.90±0.52 | 89.90±0.85 |
| U008 | [U0](#goal-u0) | Iso-CoM_s500 | 0.994342 | 0.839253 | 84.36 / 60.93 / 58.86 / 60.24 / 43.93 / 41.58 | 93.27 / 85.37 / 87.61 / 78.83 | 92.79±0.51 | 88.58±0.72 |
| U009 | [U0](#goal-u0) | RRT-SVD_s500 | 0.992361 | 0.771380 | 83.14 / 59.86 / 55.77 / 60.41 / 42.68 / 32.23 | 91.94 / 84.85 / 85.89 / 78.14 | 92.30±0.36 | 88.41±0.78 |
| U010 | [U0](#goal-u0) | SVD-LLM_s0 | 0.999413 | 0.943471 | 85.86 / 60.24 / 63.86 / 64.03 / 49.76 / 50.94 | 92.54 / 90.19 / 87.26 / 80.08 | 92.61±0.39 | 92.08±0.30 |
| U011 | [U0](#goal-u0) | SVD-LLM_s500 | 0.999410 | 0.954915 | 86.02 / 60.97 / 64.89 / 65.06 / 50.49 / 51.11 | 92.63 / 90.19 / 86.92 / 79.60 | 92.54±0.35 | 91.97±0.10 |

### 8.2　SVD-LLM LoRA 与彩色激励

Q10b 新 Step 0 在 .001 岭后另加 1e−5 相对岭，252 个因子各装 LoRA。按 §7 协议 L，3,480,512 个可训参数，逐块非重入重算，B4×500，同 U 损失。合并后 205,328,872。LoRA−CoM 在 LVIS +6.60 [6.26,6.94] pp，OBJ_ONLY +3.79 [1.03,6.54] pp，Scan 合集 −1.35 [−2.63,−0.03] pp。初版 optional_lvis=excluded 只描述初版范围。

实现见 `.aris/workbench/outputs/engineer/defusal/q10b.py:5-20`、`.aris/workbench/outputs/engineer/defusal/q10b.py:55-90`、`.aris/workbench/outputs/engineer/defusal/q10b.py:118-171`、`.aris/workbench/outputs/engineer/defusal/q10_lora.py:8-59`、`.aris/workbench/outputs/engineer/defusal/q10_lora.py:92-143`。

数据见 `outputs/engineer/com-loop-uni3d/UNI3D_L_OFFICIAL_SVDLLM_LORA_BENCHMARK.json`。

| ID | 目的索引 | 模型 | token | pooled | ZS T1，Q5 省略 Scan 合集 | ridge T1 | MN FT | BG FT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U012 | [Q10b](#goal-q10b) | SVD_LLM_UNI3D_official_step0 | 0.999413 | 0.943478 | 85.86 / 60.21 / 63.86 / 64.03 / 49.69 / 50.94 | 92.54 / 90.19 / 87.26 / 80.08 | 92.63±0.39 | 92.08±0.30 |
| U013 | [Q10b](#goal-q10b) | SVD_LLM_UNI3D_official_lora500 | 0.999391 | 0.956830 | 86.10 / 61.04 / 65.06 / 65.75 / 50.31 / 51.18 | 92.59 / 89.67 / 87.09 / 79.53 | 92.48±0.46 | 91.85±0.10 |

Q5，Cap3D 5,120 个唯一 UID，和 LVIS 交集 0，跨库未查几何重复。16,384 点，RGB 从 [−1,1] 映射到 [0,1]，seed 17 切 96/24/5,000。按 U，B10×1，500 步，固定 80,550,744 参数。SVD 用 Q10b 双岭和 L。CoM 对旧 XYZ 的 LVIS +1.42 [1.13,1.72] pp，其余四项下降。数据源、颜色、对象数与批量同时改变。

实现见 `.aris/workbench/outputs/engineer/defusal/q5data.py:43-93`、`.aris/workbench/outputs/engineer/defusal/q5.py:48-120`、`.aris/workbench/outputs/engineer/defusal/q5.py:125-156`、`.aris/workbench/outputs/engineer/defusal/uni_relay.py:36-61`。

数据见 `outputs/engineer/com-loop-uni3d/UNI3D_L_RGB_CALIBRATION_BENCHMARK.json`。

| ID | 目的索引 | 模型 | token | pooled | ZS T1，Q5 省略 Scan 合集 | ridge T1 | MN FT | BG FT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U014 | [Q5](#goal-q5) | CoM-Fold_RGB_s0 | — | — | 83.23 / 55.77 / 56.11 / 42.05 / 45.29 | — | — | — |
| U015 | [Q5](#goal-q5) | SharedCov_RGB_s0 | — | — | 77.31 / 44.75 / 44.92 / 33.00 / 33.16 | — | — | — |
| U016 | [Q5](#goal-q5) | RRT-SVD_RGB_s0 | — | — | 63.86 / 24.27 / 33.56 / 18.95 / 15.93 | — | — | — |
| U017 | [Q5](#goal-q5) | SVD-LLM_RGB_s0 | — | — | 84.81 / 57.49 / 58.35 / 44.76 / 51.31 | — | — | — |
| U018 | [Q5](#goal-q5) | CoM-Fold_RGB_s500 | — | — | 83.71 / 56.97 / 57.14 / 42.47 / 46.01 | — | — | — |
| U019 | [Q5](#goal-q5) | SharedCov_RGB_s500 | — | — | 80.39 / 48.19 / 51.98 / 39.56 / 40.93 | — | — | — |
| U020 | [Q5](#goal-q5) | RRT-SVD_RGB_s500 | — | — | 76.82 / 41.65 / 46.99 / 32.30 / 32.73 | — | — | — |
| U021 | [Q5](#goal-q5) | SVD-LLM_RGB_s500 | — | — | 85.01 / 58.86 / 58.52 / 45.21 / 51.53 | — | — | — |

### 8.3　长微调与待接续项

原版、几何池 CoM/Shared/RRT 500 与 Q10b。BG/PB 2,048 点、RGB=.4，17/29/43，每轮 RNG=1,000×seed+epoch，各轴缩放 [.8,1.25]、平移 [−.1,.1]。主干 train，随机 15 类头，原始投影直接分类，BF16，CE smoothing .1。B64=16×4 丢尾，36/178 更新每轮，共 1,800/8,900。AdamW fused β=(.9,.999)，WD=.05，无梯度裁剪。主干/头 5e−5/5e−4，预热 5 轮，余弦至第 50 轮 0。只列已有末轮回执。旧 300 轮方案 training_steps=0。

实现见 `.aris/workbench/outputs/engineer/defusal/q9.py:6-52`、`.aris/workbench/outputs/engineer/defusal/q9.py:55-136`、`.aris/workbench/outputs/engineer/defusal/q9.py:145-149`、`.aris/workbench/outputs/engineer/defusal/multiepoch.py:27-32`、`.aris/workbench/outputs/engineer/defusal/multiepoch.py:61-66`、`.aris/workbench/outputs/engineer/defusal/multiepoch.py:108-115`。

数据见 `outputs/engineer/com-loop-uni3d/relay/q9_queue.json`、`outputs/engineer/com-loop-uni3d/multiepoch/SCANOBJECTNN_MULTIEPOCH.json`。

| ID | 目的索引 | Q9 进度，数据集/臂/种子见文件名 | 状态 | 记录轮数 | Top-1 | 平均类准确率 |
| --- | --- | --- | --- | --- | --- | --- |
| U022 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_CoM-Fold_s500_17.json` | complete | 50 | 92.43 | 91.24 |
| U023 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_CoM-Fold_s500_29.json` | complete | 50 | 91.91 | 90.66 |
| U024 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_CoM-Fold_s500_43.json` | complete | 50 | 92.25 | 90.86 |
| U025 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_Official_Uni3D_L_17.json` | complete | 50 | 92.77 | 92.54 |
| U026 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_Official_Uni3D_L_29.json` | complete | 50 | 93.63 | 93.27 |
| U027 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_Official_Uni3D_L_43.json` | complete | 50 | 92.94 | 91.49 |
| U028 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_RRT-SVD_s500_17.json` | complete | 50 | 90.02 | 88.73 |
| U029 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_RRT-SVD_s500_29.json` | complete | 50 | 90.53 | 89.31 |
| U030 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_RRT-SVD_s500_43.json` | complete | 50 | 91.22 | 89.63 |
| U031 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_SVD_LLM_UNI3D_official_lora500_17.json` | complete | 50 | 93.12 | 92.39 |
| U032 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_SVD_LLM_UNI3D_official_lora500_29.json` | complete | 50 | 92.77 | 91.46 |
| U033 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_SVD_LLM_UNI3D_official_lora500_43.json` | complete | 50 | 93.63 | 92.61 |
| U034 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_SharedCov_s500_17.json` | complete | 50 | 91.05 | 90.05 |
| U035 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_SharedCov_s500_29.json` | complete | 50 | 92.43 | 91.84 |
| U036 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_OBJ_BG_SharedCov_s500_43.json` | complete | 50 | 91.22 | 89.66 |
| U037 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_PB_T50_RS_CoM-Fold_s500_17.json` | complete | 50 | 88.24 | 87.37 |
| U038 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_PB_T50_RS_Official_Uni3D_L_17.json` | complete | 50 | 88.27 | 87.14 |
| U039 | [Q9](#goal-q9) | `outputs/engineer/com-loop-uni3d/relay/q9_PB_T50_RS_SharedCov_s500_17.json` | training | 17 | — | — |

本地终点评测 17/30，队列行见 `q9_queue.json`。尚未封盘的单种子不补成三种子均值。

实现见 `.aris/workbench/outputs/engineer/defusal/overnight/common13.py:7-14`、`.aris/workbench/outputs/engineer/defusal/overnight/tasks13.py:3-19`、`.aris/workbench/outputs/engineer/defusal/overnight/audit13.py:6-13`、`.aris/workbench/outputs/engineer/defusal/overnight/audit13.py:32-81`、`.aris/workbench/outputs/engineer/defusal/overnight/math13.py:20-76`、`.aris/workbench/outputs/engineer/defusal/overnight/uni13.py:13-57`、`.aris/workbench/outputs/engineer/defusal/overnight/uni13.py:76-138`、`.aris/workbench/outputs/engineer/defusal/overnight/uni13.py:140-220`、`.aris/workbench/outputs/engineer/defusal/overnight/uni13.py:256-276`、`.aris/workbench/outputs/engineer/defusal/overnight/stats13.py:8-32`、`.aris/workbench/outputs/engineer/defusal/overnight/stats13.py:92-144`。

数据见 `outputs/engineer/com-loop-uni3d/overnight/relay.json`、`outputs/engineer/com-loop-uni3d/overnight/relay_cpu.json`、`outputs/engineer/com-loop-uni3d/overnight/ledger.json`、`outputs/engineer/com-loop-uni3d/overnight/energies_k7.json`、`outputs/engineer/com-loop-uni3d/overnight/energies_k9.json`、`outputs/engineer/com-loop-uni3d/overnight/energies_k11.json`、`outputs/engineer/com-loop-uni3d/overnight/energies_k12.json`。

Q13b–15b 的本地 relay 状态为 `armed`。CPU 清单登记 19 个新任务，已有 CPU 分解，GPU 下游留空。沿用 U 或 L，B4×500，0/500 比较 6 个 ZS 与 4 个 ridge。

| ID | 目的索引 | 待接续 | 单变量或范围 | GPU 主结果 |
| --- | --- | --- | --- | --- |
| U040 | [Q13b](#goal-q13b) | Q13b | k9 seed17，保持 SharedCov 252 个 A/B，仅换中心，再比较单轮 FT | 未封盘 |

| ID | 目的索引 | 待接续 | 单变量或范围 | GPU 主结果 |
| --- | --- | --- | --- | --- |
| U041 | [Q14b](#goal-q14b) | Q14b | k9 复用17，增29/43，固定留出24，重排96+2000，模型 RNG17 | 未封盘 |

| ID | 目的索引 | 待接续 | 单变量或范围 | GPU 主结果 |
| --- | --- | --- | --- | --- |
| U042 | [Q15b](#goal-q15b) | Q15b | k7/9/11/12，CoM、Shared、RRT、LoRA，复用 k9 | 未封盘 |

| CPU k | 物理参数 | 秩基数 × (1,1,2,2,2,2,3) | 中心占比 % |
| --- | --- | --- | --- |
| 7 | 232341768 | 24 | 92.65 |
| 9 | 205328872 | 16 | 95.32 |
| 11 | 174150848 | 6 | 98.22 |
| 12 | 157404856 | 1 | 99.68 |

<a id="sec-9"></a>

## 9　因果语言模型 · Qwen3-4B

### 9.1　校准、配对与训练

Qwen/Qwen3-4B，revision `1cfa9a7208912126459214e8b04321603b3df60c`，36 层，4,022,468,096 参数、398 张量，词嵌入与输出绑定。各相邻对共享 7 个投影的核心，每访独立 RMSNorm，Q/K norm 后 RoPE，θ=10⁶。36 个逻辑 cache 槽，旋转后的 K 和未展开的 V。门的 Wg=0，两个偏置为 [8,0]/[0,8]，FP32 softmax，即使首访秩为 0 仍保留两列。A-G 对照上游 e81aaada 的 CPU logit 差为 0。

- Stage 0 校准 FineWeb-Edu 282 文档、256 个 1,024 窗、B1，共 262,144 输入。每层 QKV/O/Gate-Up/Down 四个 FP32 未中心化 Gram，共 144，TF32 关，岭 .001 tr(H)/d。无 REPAIR、无参数更新。A 首层作核，原生 BF16 差矩阵再 FP32 SVD。A-S-FP64、B1/B5 用 FP64 普通分解。I 单位矩，P 平均矩，J 异矩并联和，PO-G 仅在 P-G 子空间内重解最优中心。非 A 双因子按秩配平。
- 常规单边 (0,64)，A-*-32 为 (0,32)，J-B、I-B、P-B 或 J-BG 双边 (32,32)，G 表示门控，S 静态。J-WF 用离散 8…512 分配固定 66,060,288 个适配参数，逐投影秩映射以原转换产物为准，本地汇总未给出全部向量。B1、B2-S 为 (0,128)，B2 为 (64,64)。B3/B4/B6 分别保留稠密层 0,35 / 0,1 / 16,17，余层 (16,16)。B5 保留 0,35，余层 (0,32)。L-End 或 L-Mid 留 0,1,34,35 或 16–19，余层 (32,32)，另有门控版本。
- FineWeb-Edu 10BT 依分片字典序、8,192 文档块内 seed 17 洗牌，13 词与短样本去污染，4,027→31,751 文档。1,025 IDs，步幅 1,024，短训练用长流前 4,096 窗。BF16 学生、配对非重入重算，训练无 cache、无 D0。学生全训，绑权只更新一次，FP32 主权重及 AdamW 状态初值零矩，β=(.9,.999)，ε=1e−8，WD=.1，clip 1。微批 2×累积 8，每步 16,384 个目标。128 行分块全词表 FP32 前向 KL(教师‖学生，T=1)+.25 CE，按目标数加权。
- Stage 1a/1b 256 步共 4,194,304 目标，warmup 16，dev@0/16/64/128/192/256。Stage 2 从转换起点重开 2,048 步，共 33,554,432 目标，warmup 128，dev@0/128/512/1024/1536/2048。两档峰值 3e−4，余弦到 0。
- dev、FineWeb、C4 selection/report 各 64 packs、65,536 targets。WT2 test 58 packs、262 窗、268,288 targets。按 token 聚合 KL/NLL，PPL=exp(NLL)。lm-eval 0.4.9.2 Base-7 共 22,348 题，原始 acc 等权宏均值，PIQA/HellaSwag/WinoGrande 用 validation，其余 ARC easy/challenge、OpenBookQA、LAMBADA OpenAI 用 test，B24，LAMBADA B8，无 chat 或附加 BOS。配对 bootstrap 10,000、seed17，分布按 pack、Base-7 按任务内题目，另做置换或 McNemar，预定 18 项用 Holm。

实现见 `experiments/llm-qwen3/study_runtime.py:85-101`、`experiments/llm-qwen3/study_runtime.py:124-169`、`experiments/llm-qwen3/qwen3_comfold/topology.py:107-125`、`experiments/llm-qwen3/qwen3_comfold/topology.py:158-188`、`experiments/llm-qwen3/qwen3_comfold/moments.py:11-58`、`experiments/llm-qwen3/qwen3_comfold/convert.py:15-86`、`experiments/llm-qwen3/qwen3_comfold/solver.py:21-31`、`experiments/llm-qwen3/qwen3_comfold/solver.py:75-138`、`experiments/llm-qwen3/qwen3_comfold/solver.py:159-171`、`experiments/llm-qwen3/qwen3_comfold/solver.py:205-234`、`experiments/llm-qwen3/qwen3_comfold/modeling.py:19-77`、`experiments/llm-qwen3/qwen3_comfold/modeling.py:131-162`、`experiments/llm-qwen3/verify_anchor.py:17-54`。

实现见 `experiments/llm-qwen3/prepare_stage2.py:23-64`、`experiments/llm-qwen3/study_score.py:7-9`、`experiments/llm-qwen3/study_score.py:25-56`、`experiments/llm-qwen3/study_score.py:200-227`、`experiments/llm-qwen3/overnight_worker.py:64-119`、`experiments/llm-qwen3/qwen3_comfold/trainer.py:16-33`、`experiments/llm-qwen3/qwen3_comfold/trainer.py:69-87`、`experiments/llm-qwen3/qwen3_comfold/trainer.py:113-129`、`experiments/llm-qwen3/qwen3_comfold/trainer.py:279-309`、`experiments/llm-qwen3/qwen3_comfold/trainer.py:331-390`、`experiments/llm-qwen3/qwen3_comfold/distill_loss.py:7-48`、`experiments/llm-qwen3/study_benchmarks.py:17-58`、`experiments/llm-qwen3/qwen3_comfold/eval_lmeval.py:21-64`、`experiments/llm-qwen3/qwen3_comfold/stats.py:35-118`、`experiments/llm-qwen3/qwen3_comfold/stats.py:121-160`、`experiments/llm-qwen3/study_pipeline.py:114-170`、`experiments/llm-qwen3/overnight_queue.py:126-144`。

数据见 `outputs/engineer/llm-qwen3/PREP_STATUS.json`、`outputs/engineer/llm-qwen3/AG_UPSTREAM_PARITY.json`、`outputs/engineer/llm-qwen3/STAGE0_COLLECTION.json`、`outputs/engineer/llm-qwen3/STAGE0_PROTOCOL.json`、`outputs/engineer/llm-qwen3/STAGE2_DATA.json`、`outputs/engineer/llm-qwen3/H1.json`、`outputs/engineer/llm-qwen3/H2.json`、`outputs/engineer/llm-qwen3/STAGE1B_PAIRED.json`、`outputs/engineer/llm-qwen3/STAGE2_PAIRED.json`。

Stage 0 参数为部署量。后续各行同名布局即全量可训数。文件内取 `summary.{c4,fineweb,dev,wikitext2,base7}`，各 KL 和 NLL 单位为 nat。

| ID | 目的索引 | STAGE0 | 参数 / 张量 | C4 KL | FW KL | dev KL | dev NLL | WT2 PPL | Base-7 % | 最大 NMSE | 端点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L001 | [Q17a](#goal-q17a) | P-G | 2273787896 / 1028 | 12.51984 | 12.89522 | 12.92995 | 15.51689 | 16686631.216 | 26.61 | 0.5194 | `outputs/engineer/llm-qwen3/STAGE0_P-G.json` |

| ID | 目的索引 | STAGE0 | 参数 / 张量 | C4 KL | FW KL | dev KL | dev NLL | WT2 PPL | Base-7 % | 最大 NMSE | 端点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L002 | [L0](#goal-l0) | A-G-32 | 2240757752 / 1028 | 13.46881 | 13.42836 | 13.37268 | 15.06243 | 4618753.525 | 27.74 | 2.1576 | `outputs/engineer/llm-qwen3/STAGE0_A-G-32.json` |
| L003 | [L0](#goal-l0) | A-G | 2273787896 / 1028 | 14.68943 | 14.88571 | 14.81638 | 16.42379 | 20568074.241 | 27.56 | 2.7271 | `outputs/engineer/llm-qwen3/STAGE0_A-G.json` |
| L004 | [L0](#goal-l0) | A-S-32 | 2238840320 / 524 | 13.47034 | 13.42909 | 13.37137 | 15.06020 | 4620275.073 | 27.60 | 2.1575 | `outputs/engineer/llm-qwen3/STAGE0_A-S-32.json` |
| L005 | [L0](#goal-l0) | A-S-FP64 | 2271870464 / 524 | 14.68198 | 14.89442 | 14.80677 | 16.41337 | 20465715.691 | 27.10 | 2.7383 | `outputs/engineer/llm-qwen3/STAGE0_A-S-FP64.json` |
| L006 | [L0](#goal-l0) | A-S | 2271870464 / 524 | 14.68118 | 14.88413 | 14.81036 | 16.41775 | 20400303.743 | 26.96 | 2.7269 | `outputs/engineer/llm-qwen3/STAGE0_A-S.json` |
| L007 | [L0](#goal-l0) | B1 | 2337930752 / 524 | 13.63020 | 13.71431 | 13.77790 | 15.47021 | 3189980.538 | 27.16 | 1.4029 | `outputs/engineer/llm-qwen3/STAGE0_B1.json` |
| L008 | [L0](#goal-l0) | B2-S | 2337930752 / 524 | 8.09009 | 7.41455 | 7.89179 | 10.25771 | 50656.858 | 27.11 | 0.2997 | `outputs/engineer/llm-qwen3/STAGE0_B2-S.json` |
| L009 | [L0](#goal-l0) | B2 | 2337930752 / 776 | 8.10427 | 7.42552 | 7.88207 | 10.24662 | 50288.402 | 27.09 | 0.2997 | `outputs/engineer/llm-qwen3/STAGE0_B2.json` |
| L010 | [L0](#goal-l0) | B3 | 2337930752 / 755 | 4.94039 | 5.06603 | 5.05773 | 7.18339 | 2493.469 | 26.79 | 0.1958 | `outputs/engineer/llm-qwen3/STAGE0_B3.json` |
| L011 | [L0](#goal-l0) | B4 | 2337930752 / 755 | 5.04556 | 5.19137 | 5.18304 | 7.33195 | 2522.191 | 26.90 | 0.1875 | `outputs/engineer/llm-qwen3/STAGE0_B4.json` |
| L012 | [L0](#goal-l0) | B5 | 2337930752 / 517 | 14.57031 | 14.77074 | 14.88402 | 16.49375 | 12816993.725 | 27.90 | 19.7535 | `outputs/engineer/llm-qwen3/STAGE0_B5.json` |
| L013 | [L0](#goal-l0) | B6 | 2337930752 / 755 | 9.79124 | 9.71851 | 9.96239 | 12.17686 | 230345.050 | 27.14 | 0.3864 | `outputs/engineer/llm-qwen3/STAGE0_B6.json` |
| L014 | [L0](#goal-l0) | I-B | 2271870464 / 776 | 14.14837 | 14.63321 | 14.51767 | 16.18222 | 13545324.456 | 27.23 | 0.7148 | `outputs/engineer/llm-qwen3/STAGE0_I-B.json` |
| L015 | [L0](#goal-l0) | I-S | 2271870464 / 524 | 14.17082 | 14.59588 | 14.50267 | 16.16748 | 13415603.803 | 27.13 | 0.7146 | `outputs/engineer/llm-qwen3/STAGE0_I-S.json` |
| L016 | [L0](#goal-l0) | J-B | 2271870464 / 776 | 9.80264 | 9.69661 | 9.65633 | 11.89602 | 346465.669 | 27.20 | 0.3538 | `outputs/engineer/llm-qwen3/STAGE0_J-B.json` |
| L017 | [L0](#goal-l0) | J-BG | 2273787896 / 1280 | 9.80586 | 9.71127 | 9.64883 | 11.88788 | 345621.156 | 27.27 | 0.3537 | `outputs/engineer/llm-qwen3/STAGE0_J-BG.json` |
| L018 | [L0](#goal-l0) | J-G | 2273787896 / 1028 | 9.80552 | 9.69589 | 9.64239 | 11.87948 | 348236.206 | 27.24 | 0.3537 | `outputs/engineer/llm-qwen3/STAGE0_J-G.json` |
| L019 | [L0](#goal-l0) | J-S | 2271870464 / 524 | 9.81089 | 9.71204 | 9.64300 | 11.88019 | 349285.363 | 27.39 | 0.3537 | `outputs/engineer/llm-qwen3/STAGE0_J-S.json` |
| L020 | [L0](#goal-l0) | J-WF | 2271870464 / 524 | 8.69769 | 8.73770 | 8.51534 | 10.68008 | 119521.913 | 26.59 | 0.3986 | `outputs/engineer/llm-qwen3/STAGE0_J-WF.json` |
| L021 | [L0](#goal-l0) | L-End-G | 2468085696 / 1182 | 4.54804 | 4.59406 | 4.60409 | 6.80474 | 1319.592 | 27.68 | 0.1705 | `outputs/engineer/llm-qwen3/STAGE0_L-End-G.json` |
| L022 | [L0](#goal-l0) | L-End | 2466381312 / 734 | 4.54933 | 4.59473 | 4.60517 | 6.80587 | 1322.046 | 27.73 | 0.1705 | `outputs/engineer/llm-qwen3/STAGE0_L-End.json` |
| L023 | [L0](#goal-l0) | L-Mid-G | 2468085696 / 1182 | 8.61319 | 8.45554 | 8.37055 | 10.56834 | 83564.512 | 27.56 | 0.3537 | `outputs/engineer/llm-qwen3/STAGE0_L-Mid-G.json` |
| L024 | [L0](#goal-l0) | L-Mid | 2466381312 / 734 | 8.61197 | 8.44452 | 8.37102 | 10.56935 | 83876.470 | 27.39 | 0.3538 | `outputs/engineer/llm-qwen3/STAGE0_L-Mid.json` |
| L025 | [L0](#goal-l0) | P-B | 2271870464 / 776 | 12.54364 | 12.90597 | 12.95833 | 15.54696 | 16928243.425 | 26.55 | 0.5191 | `outputs/engineer/llm-qwen3/STAGE0_P-B.json` |
| L026 | [L0](#goal-l0) | P-S | 2271870464 / 524 | 12.52146 | 12.89408 | 12.93600 | 15.52327 | 16697101.350 | 26.53 | 0.5194 | `outputs/engineer/llm-qwen3/STAGE0_P-S.json` |
| L027 | [L0](#goal-l0) | T0 | 4022468096 / 398 | 0.00000 | 0.00000 | 0.00000 | 2.67983 | 14.967 | 59.03 | — | `outputs/engineer/llm-qwen3/STAGE0_T0.json` |

| ID | 目的索引 | STAGE1A | 参数 / 张量 | C4 KL | FW KL | dev KL | dev NLL | WT2 PPL | Base-7 % | 最大 NMSE | 端点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L028 | [L1a](#goal-l1a) | A-G | 2273787896 / 1028 | 3.93218 | 3.93878 | 3.90629 | 6.04172 | 1092.737 | 26.15 | — | `outputs/engineer/llm-qwen3/STAGE1A_A-G.json` |
| L029 | [L1a](#goal-l1a) | J-G | 2273787896 / 1028 | 1.56644 | 1.36280 | 1.37020 | 3.62816 | 82.155 | 33.39 | — | `outputs/engineer/llm-qwen3/STAGE1A_J-G.json` |

| ID | 目的索引 | STAGE1B | 参数 / 张量 | C4 KL | FW KL | dev KL | dev NLL | WT2 PPL | Base-7 % | 最大 NMSE | 端点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L030 | [L1b](#goal-l1b) | A-S | 2271870464 / 524 | 3.48194 | 3.44625 | 3.41436 | 5.56744 | 773.802 | 27.07 | — | `outputs/engineer/llm-qwen3/STAGE1B_A-S.json` |
| L031 | [L1b](#goal-l1b) | B2 | 2337930752 / 776 | 1.44055 | 1.24380 | 1.26011 | 3.52690 | 67.309 | 34.26 | — | `outputs/engineer/llm-qwen3/STAGE1B_B2.json` |
| L032 | [L1b](#goal-l1b) | B3 | 2337930752 / 755 | 1.42576 | 1.23193 | 1.24509 | 3.50964 | 52.437 | 34.58 | — | `outputs/engineer/llm-qwen3/STAGE1B_B3.json` |
| L033 | [L1b](#goal-l1b) | I-B | 2271870464 / 776 | 4.23379 | 4.28739 | 4.24093 | 6.35064 | 1460.266 | 26.80 | — | `outputs/engineer/llm-qwen3/STAGE1B_I-B.json` |
| L034 | [L1b](#goal-l1b) | J-B | 2271870464 / 776 | 1.52074 | 1.31719 | 1.32691 | 3.58961 | 76.181 | 33.30 | — | `outputs/engineer/llm-qwen3/STAGE1B_J-B.json` |
| L035 | [L1b](#goal-l1b) | J-BG | 2273787896 / 1280 | 1.52616 | 1.32391 | 1.33220 | 3.59372 | 71.111 | 33.72 | — | `outputs/engineer/llm-qwen3/STAGE1B_J-BG.json` |
| L036 | [L1b](#goal-l1b) | J-S | 2271870464 / 524 | 1.52856 | 1.31515 | 1.33108 | 3.59006 | 72.768 | 33.39 | — | `outputs/engineer/llm-qwen3/STAGE1B_J-S.json` |
| L037 | [L1b](#goal-l1b) | P-B | 2271870464 / 776 | 3.38547 | 3.33423 | 3.30871 | 5.45554 | 670.508 | 27.22 | — | `outputs/engineer/llm-qwen3/STAGE1B_P-B.json` |

| ID | 目的索引 | STAGE2 | 参数 / 张量 | C4 KL | FW KL | dev KL | dev NLL | WT2 PPL | Base-7 % | 最大 NMSE | 端点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L038 | [L2](#goal-l2) | A-G | 2273787896 / 1028 | 1.09501 | 0.91611 | 0.92768 | 3.21380 | 34.722 | 38.23 | — | `outputs/engineer/llm-qwen3/STAGE2_A-G.json` |
| L039 | [L2](#goal-l2) | J-G | 2273787896 / 1028 | 1.07843 | 0.87444 | 0.89043 | 3.17591 | 33.954 | 37.59 | — | `outputs/engineer/llm-qwen3/STAGE2_J-G.json` |

H1 原始 26 臂含 T0，P-G 后加。C4 的 J-G−A-G 为 −4.8839，J-S−A-S 为 −4.8703，Holm p 均 .0018，Base-7 区间均跨零。B3 相对 B2 的 C4 selection 降 33.97%，NMSE .19578 对 B4 .18746、B2 .29974，未到五倍。Stage 1a 的 dev KL 差 −2.5361 [−2.5906,−2.4825]，Base-7 +7.23 [6.27,8.18] pp。1b 的 J-S−A-S dev KL/NLL 为 −2.0833/−1.9774，交互 −.4124 [−.4264,−.3983]。

**Stage 2**　J-G−A-G 的 C4 KL −.01658 [−.02360,−.00978]，FineWeb −.04166 [−.04859,−.03471]，WT2 PPL −.768 [−1.103,−.406]。Base-7 为 37.59 对 38.23，差 −.64 [−1.41,+.12] pp，p=.104。未检出差异，未做等效性检验。

### 9.2　推理与 Q17

实现见 `experiments/llm-qwen3/study_score.py:142-197`、`experiments/llm-qwen3/qwen3_comfold/profile_systems.py:90-166`。

数据见 `outputs/engineer/llm-qwen3/PARITY_A-G_bfloat16.json`、`outputs/engineer/llm-qwen3/PARITY_J-B_bfloat16.json`、`outputs/engineer/llm-qwen3/PARITY_J-S-D0_bfloat16.json`。

A-G、J-B 的 BF16 cache 校验未过，静态 D0 也有数值偏移。主比较统一 FP32，另列 T0 BF16。预热 3，重复 30，prefill 取 B1，decode 为 512+128 的总吞吐。

| ID | 目的索引 | 配置 | dtype | 上下文长度=中位 ms | decode B1/B4 targets/s |
| --- | --- | --- | --- | --- | --- |
| L040 | [LP](#goal-lp) | `outputs/engineer/llm-qwen3/PROFILE_A-G.json` | torch.float32 | 512=114.11 / 768=161.96 / 1024=220.59 / 1536=362.64 / 1792=435.27 / 2048=532.01 / 4096=1457.89 | 22.90 / 77.29 |
| L041 | [LP](#goal-lp) | `outputs/engineer/llm-qwen3/PROFILE_J-B-D0.json` | torch.float32 | 512=130.38 / 768=174.85 / 1024=229.17 / 1536=361.56 / 1792=428.07 / 2048=528.13 / 4096=1440.66 | 22.88 / 81.65 |
| L042 | [LP](#goal-lp) | `outputs/engineer/llm-qwen3/PROFILE_J-B.json` | torch.float32 | 512=106.21 / 768=153.03 / 1024=209.14 / 1536=347.77 / 1792=416.93 / 2048=524.52 / 4096=1457.86 | 28.00 / 117.38 |
| L043 | [LP](#goal-lp) | `outputs/engineer/llm-qwen3/PROFILE_J-G.json` | torch.float32 | 512=113.77 / 768=161.89 / 1024=220.51 / 1536=362.63 / 1792=435.32 / 2048=531.84 / 4096=1452.02 | 23.01 / 77.32 |
| L044 | [LP](#goal-lp) | `outputs/engineer/llm-qwen3/PROFILE_J-S-D0.json` | torch.float32 | 512=115.37 / 768=159.16 / 1024=213.48 / 1536=345.20 / 1792=411.46 / 2048=509.42 / 4096=1421.29 | 31.64 / 108.62 |
| L045 | [LP](#goal-lp) | `outputs/engineer/llm-qwen3/PROFILE_J-S.json` | torch.float32 | 512=102.92 / 768=147.97 / 1024=203.91 / 1536=338.98 / 1792=406.67 / 2048=494.27 / 4096=1385.65 | 34.22 / 139.52 |
| L046 | [LP](#goal-lp) | `outputs/engineer/llm-qwen3/PROFILE_T0.json` | torch.float32 | 512=98.36 / 768=142.01 / 1024=196.70 / 1536=328.19 / 1792=398.96 / 2048=492.73 / 4096=1368.35 | 48.18 / 183.60 |
| L047 | [LP](#goal-lp) | `outputs/engineer/llm-qwen3/PROFILE_T0_BF16.json` | torch.bfloat16 | 512=26.01 / 768=33.69 / 1024=37.73 / 1536=58.19 / 1792=61.34 / 2048=69.90 / 4096=136.61 | 49.18 / 191.36 |

实现见 `experiments/llm-qwen3/q17_pythagorean_cpu.py:33-105`、`experiments/llm-qwen3/q17_pythagorean_cpu.py:144-219`、`experiments/llm-qwen3/q17_prepare_and_test.py:83-123`、`experiments/llm-qwen3/q17_prepare_and_test.py:132-167`、`experiments/llm-qwen3/q17_worker.py:17-69`、`experiments/llm-qwen3/q17_relay.py:175-247`、`experiments/llm-qwen3/q17_relay.py:274-282`。

数据见 `outputs/engineer/llm-qwen3/QWEN3_PYTHAGOREAN_126PROJ_CPU.json`、`outputs/engineer/llm-qwen3/Q17_UNIT_GATES.json`、`outputs/engineer/llm-qwen3/Q17_CPU_TESTS.json`、`outputs/engineer/llm-qwen3/Q17_RESUME.json`、`outputs/engineer/llm-qwen3/Q17_STATUS.json`。

| ID | 目的索引 | Q17 Part A | A-G | P-G | PO-G | J-G | 中心项 | 子空间项 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L048 | [Q17a](#goal-q17a) | 126 投影，r64，局部静态风险 | 998069.77 | 248881.31 | 202941.59 | 200846.54 | 45939.72 (95.64%) | 2095.05 (4.36%) |

超额合计 48,034.77，最大相对闭合误差 3.76e−15。P-G 与 PO-G 同为 2,273,787,896 参数，1,028 张量，含 66,060,288 个适配参数与 1,917,432 个门参数。两者的 252 个适配、504 个门及 146 个其余张量相同，126 个核改变。对称方程和正交检查 <1e−11，未移位式 2.027e−11，按源码独立 1e−10 判据通过。局部风险不代表下游任务分。

| ID | 目的索引 | Q17 Part B，Stage 2 配置 | 回执时间 UTC | 状态 | 更新 | 目标 token | 末步 loss | 最终配对 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L049 | [Q17b](#goal-q17b) | P-G | 2026-12-18T18:14:40.732370+00:00 | train | 875 | 14336000 | 2.19675 | 待封盘 |
| L050 | [Q17b](#goal-q17b) | PO-G | 2026-12-18T18:14:40.732370+00:00 | 待接续 | — | — | — | 待封盘 |

P-G 从更新 128 恢复。重放 129–147 的 19 步中，targets 与 LR 均一致，loss 仅 1 步逐位一致，梯度范数无一步逐位一致，最大绝对差分别 .20463 和 72.7954。只能确认流与日程续接。

## 附录 A　历史训练曲线索引

数据见 `outputs/engineer/training-audit/TRAINING_CURVE_AUDIT.json`、`outputs/engineer/training_curve_schema.json`。

历史快照 `outputs/engineer/training-audit/TRAINING_CURVE_AUDIT.md` 生成于 2026-12-16 02:27:56 UTC。200 条曲线中当时有效 176 条，PASS 137、WARN 33、FAIL 6，另有 24 条已替代。记录中的 NaN/Inf 总数为 0。旧快照不覆盖之后的全部训练。每个 run_id 保留原判，末尾的“旧”表示该快照标记 superseded。预算、起止 loss、最大梯度、峰值和末次 LR 都取自该次审计保存的采样点。稀疏采样的峰值不一定等于调度上限。同一训练的短快照、里程碑及不同曲线字段不另计为独立实验。

六条有效 FAIL 均为 `SVD_LLM_3D_official_{step0,lora500}_b2_s{17,29,43}_curve`。审计类别记成 §2.3 的 Stage B，预算读成 500，曲线本身是 §2.7 的 Nodule B2，实际 300/300。保留原判供溯源，不能据此推断训练中途退出。历史“训练中”同样以正文的最终回执更新结论。

| 序 | 目的 | 原始 run_id | 当时判定 | 横轴起止/预算 (点数) | loss 首→末 | 最大 grad | LR 峰/末 | 原始 JSON |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 001 | [C-A](#goal-c-a) | `3D_StageB_clean::H_6x2` | PASS | step 25–500/500 (20) | 0.11175→0.08782 | 2.4928 | lr_adapter 2.49738e-05/2.5e-06、lr_core 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-clean/stage_b_clean_telemetry.json` |
| 002 | [C-A](#goal-c-a) | `3D_StageB_clean::F_6x2` | PASS | step 25–500/500 (20) | 0.11175→0.08896 | 2.4928 | lr_adapter 2.49738e-05/2.5e-06、lr_core 0/0 | `outputs/engineer/com-loop-clean/stage_b_clean_telemetry.json` |
| 003 | [C-A](#goal-c-a) | `3D_StageB_clean::H_4x3` | PASS | step 25–500/500 (20) | 0.15205→0.10037 | 3.0171 | lr_adapter 2.49738e-05/2.5e-06、lr_core 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-clean/stage_b_clean_telemetry.json` |
| 004 | [C-P](#goal-c-p) | `3D_StageB_4090ext::H_6x2` | PASS | step 25–500/500 (20) | 0.11165→0.08778 | 2.4938 | lr_adapter 2.49738e-05/2.5e-06、lr_core 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-clean/4090s-ext/conversion.json` |
| 005 | [C-A](#goal-c-a) | `3D_StageB_clean_interrupted::F_6x2` | FAIL 旧 | step 25–300/500 (12) | 0.11175→0.09453 | 2.4928 | lr_adapter 2.49738e-05/1.14611e-05、lr_core 0/0 | `outputs/engineer/com-loop-clean/stage_b_interrupted_1797102457059956118.json` |
| 006 | [SF](#goal-sf) | `3D_StageB_Fold1::H_6x2` | PASS | step 25–500/500 (20) | 0.10534→0.09216 | 2.5203 | lr_adapter 2.49738e-05/2.5e-06、lr_core 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-p02/stage_b.json` |
| 007 | [C-P](#goal-c-p) | `3D_StageB_P01::RRT_SVD_6x2_clean` | WARN | step 1–500/500 (500) | 1.17401→0.08245 | 12.9527 | lr_adapter 2.5e-05/2.5e-06、lr_core 3.37151e-06/3.75e-07 | `outputs/engineer/com-loop-p01/stage_b_p01_telemetry.json` |
| 008 | [C-P](#goal-c-p) | `3D_StageB_P01::Iso_CoM_6x2_clean` | WARN | step 1–500/500 (500) | 0.54602→0.06338 | 10.788 | lr_adapter 2.5e-05/2.5e-06、lr_core 3.37151e-06/3.75e-07 | `outputs/engineer/com-loop-p01/stage_b_p01_telemetry.json` |
| 009 | [C-P](#goal-c-p) | `3D_StageB_P01::SharedLarge_6x2_clean` | WARN | step 1–500/500 (500) | 0.14215→0.0742 | 11.3382 | lr_adapter 2.5e-05/2.5e-06、lr_core 3.37151e-06/3.75e-07 | `outputs/engineer/com-loop-p01/stage_b_p01_telemetry.json` |
| 010 | [C-P](#goal-c-p) | `3D_StageB_P01::NonLoop_Pruned11_clean` | WARN | step 1–500/500 (500) | 0.53158→0.11788 | 8.9042 | lr_adapter 2.5e-05/2.5e-06、lr_core 3.37151e-06/3.75e-07 | `outputs/engineer/com-loop-p01/stage_b_p01_telemetry.json` |
| 011 | [P1c](#goal-p1c) | `3D_StageB_P01c::H_6x2_NoREPAIR_500` | PASS | step 1–500/500 (21) | 0.16731→0.07563 | 3.7718 | lr 2.49738e-05/2.5e-06、core_lr 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-p01c/H_6x2_NoREPAIR_500.json` |
| 012 | [P1c](#goal-p1c) | `3D_StageB_P01c::Lung_f0_RRT_SVD_6x2_clean_s17_curve` | WARN | step 1–37500/500 (37500) | 0.64919→0.00069 | 207.328 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-p01c/Lung_f0_RRT_SVD_6x2_clean_s17_curve.json` |
| 013 | [P1c](#goal-p1c) | `3D_StageB_P01c::NonLoop_Pruned11_fairLR_500` | PASS | step 1–500/500 (21) | 0.5317→0.09185 | 10.8005 | lr 2.49738e-05/2.5e-06、core_lr 0/0 | `outputs/engineer/com-loop-p01c/NonLoop_Pruned11_fairLR_500.json` |
| 014 | [P1c](#goal-p1c) | `3D_StageB_P01c::RRT_SVD_tunedLR_2000` | PASS | step 1–2000/2000 (81) | 1.1742→0.04579 | 6.0052 | lr 7.49957e-05/7.5e-06、core_lr 1.11715e-05/1.125e-06 | `outputs/engineer/com-loop-p01c/RRT_SVD_tunedLR_2000.json` |
| 015 | [P1c](#goal-p1c) | `3D_StageB_P01c::RRT_SVD_tunedLR_500` | WARN | step 1–500/500 (21) | 1.1742→0.10208 | 6.0052 | lr 7.49957e-05/6.62344e-05、core_lr 1.11715e-05/9.93516e-06 | `outputs/engineer/com-loop-p01c/RRT_SVD_tunedLR_500.json` |
| 016 | [P1c](#goal-p1c) | `3D_StageB_P01c::SVD_LLM_3D_500` | PASS | step 1–500/500 (21) | 0.14623→0.07704 | 8.6321 | lr 2.49738e-05/2.5e-06、core_lr 0/0 | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_500.json` |
| 017 | [NOD](#goal-nod) | `3D_StageB_P01c::SVD_LLM_3D_official_lora500_b2_s17_curve` | FAIL | step 1–300/500 (300) | 0.66815→0.31669 | 7.4093 | lr 0.001/0 | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_lora500_b2_s17_curve.json` |
| 018 | [NOD](#goal-nod) | `3D_StageB_P01c::SVD_LLM_3D_official_lora500_b2_s29_curve` | FAIL | step 1–300/500 (300) | 0.75135→0.30473 | 9.2207 | lr 0.001/0 | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_lora500_b2_s29_curve.json` |
| 019 | [NOD](#goal-nod) | `3D_StageB_P01c::SVD_LLM_3D_official_lora500_b2_s43_curve` | FAIL | step 1–300/500 (300) | 0.76996→0.36682 | 7.7938 | lr 0.001/0 | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_lora500_b2_s43_curve.json` |
| 020 | [CSVD](#goal-csvd) | `3D_StageB_P01c::SVD_LLM_3D_official_lora500_curve` | WARN | step 1–500/500 (500) | 0.14623→0.07107 | 3.3574 | lr 0.0001/2.5e-07 | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_lora500_curve.json` |
| 021 | [NOD](#goal-nod) | `3D_StageB_P01c::SVD_LLM_3D_official_step0_b2_s17_curve` | FAIL | step 1–300/500 (300) | 0.66833→0.21166 | 8.7943 | lr 0.001/0 | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_step0_b2_s17_curve.json` |
| 022 | [NOD](#goal-nod) | `3D_StageB_P01c::SVD_LLM_3D_official_step0_b2_s29_curve` | FAIL | step 1–300/500 (300) | 0.75095→0.371 | 7.4111 | lr 0.001/0 | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_step0_b2_s29_curve.json` |
| 023 | [NOD](#goal-nod) | `3D_StageB_P01c::SVD_LLM_3D_official_step0_b2_s43_curve` | FAIL | step 1–300/500 (300) | 0.77019→0.33583 | 7.8041 | lr 0.001/0 | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_step0_b2_s43_curve.json` |
| 024 | [SF](#goal-sf) | `3D_StageB_Fold1::H_6x2_fold1_clean` | WARN | step 1–500/500 (500) | 0.10908→0.03961 | — | lr 2.5e-05/2.5e-06、core_lr 3.37151e-06/3.75e-07 | `outputs/engineer/com-loop-p15c/H_6x2_fold1_clean_conversion.json` |
| 025 | [SF](#goal-sf) | `3D_StageB_Fold1::RRT_SVD_fold1_clean` | PASS | step 1–500/500 (21) | 1.30558→0.08268 | — | lr 2.49738e-05/2.5e-06、core_lr 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-p15c/RRT_SVD_fold1_clean_conversion.json` |
| 026 | [SF](#goal-sf) | `3D_StageB_Fold1::SharedLarge_fold1_clean` | PASS | step 1–500/500 (21) | 0.1269→0.0523 | — | lr 2.49738e-05/2.5e-06、core_lr 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-p15c/SharedLarge_fold1_clean_conversion.json` |
| 027 | [P8](#goal-p8) | `3D_Scale::train_H6_500` | PASS | step 25–500/500 (20) | 0.11167→0.08767 | 2.4925 | adapter_lr 2.49738e-05/2.5e-06、core_lr 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-scale/state/train_H6_500.json` |
| 028 | [P8](#goal-p8) | `3D_Scale::train_H6_1000` | WARN | step 525–1000/1000 (20) | 0.0707→0.0806 | 1.8407 | adapter_lr 2.5e-06/2.5e-06、core_lr 3.75e-07/3.75e-07 | `outputs/engineer/com-loop-scale/state/train_H6_1000.json` |
| 029 | [P8](#goal-p8) | `3D_Scale::train_H6_2000` | WARN | step 1025–2000/2000 (40) | 0.06551→0.07007 | 1.7088 | adapter_lr 2.5e-06/2.5e-06、core_lr 3.75e-07/3.75e-07 | `outputs/engineer/com-loop-scale/state/train_H6_2000.json` |
| 030 | [P8](#goal-p8) | `3D_Scale::train_H6_4000` | WARN | step 2025–4000/4000 (80) | 0.05839→0.05571 | 1.4705 | adapter_lr 2.5e-06/2.5e-06、core_lr 3.75e-07/3.75e-07 | `outputs/engineer/com-loop-scale/state/train_H6_4000.json` |
| 031 | [P8](#goal-p8) | `3D_Scale::train_H6_8000` | WARN | step 4025–8000/8000 (160) | 0.04913→0.04103 | 1.0975 | adapter_lr 2.5e-06/2.5e-06、core_lr 3.75e-07/3.75e-07 | `outputs/engineer/com-loop-scale/state/train_H6_8000.json` |
| 032 | [P8](#goal-p8) | `3D_Scale::train_RRT_500` | PASS | step 25–500/500 (20) | 0.75411→0.18096 | 5.2641 | adapter_lr 2.49738e-05/2.5e-06、core_lr 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-scale/state/train_RRT_500.json` |
| 033 | [P8](#goal-p8) | `3D_Scale::train_RRT_1000` | WARN | step 525–1000/1000 (20) | 0.16165→0.16034 | 3.0769 | adapter_lr 2.5e-06/2.5e-06、core_lr 3.75e-07/3.75e-07 | `outputs/engineer/com-loop-scale/state/train_RRT_1000.json` |
| 034 | [P8](#goal-p8) | `3D_Scale::train_RRT_2000` | WARN | step 1025–2000/2000 (40) | 0.14669→0.13267 | 2.9044 | adapter_lr 2.5e-06/2.5e-06、core_lr 3.75e-07/3.75e-07 | `outputs/engineer/com-loop-scale/state/train_RRT_2000.json` |
| 035 | [P8](#goal-p8) | `3D_Scale::train_RRT_4000` | WARN | step 2025–4000/4000 (80) | 0.12643→0.10041 | 2.5369 | adapter_lr 2.5e-06/2.5e-06、core_lr 3.75e-07/3.75e-07 | `outputs/engineer/com-loop-scale/state/train_RRT_4000.json` |
| 036 | [P8](#goal-p8) | `3D_Scale::train_RRT_8000` | WARN | step 4025–8000/8000 (160) | 0.09981→0.06991 | 2.1679 | adapter_lr 2.5e-06/2.5e-06、core_lr 3.75e-07/3.75e-07 | `outputs/engineer/com-loop-scale/state/train_RRT_8000.json` |
| 037 | [K2B](#goal-k2b) | `3D_KV_R3::D6_r20_500` | WARN | step 1–500/500 (500) | 0.2657→0.07456 | 8.4112 | lr_adapter 2.5e-05/2.5e-06、lr_core 3.37151e-06/3.75e-07 | `outputs/engineer/com-loop-kv/r3/stage2b_training.json` |
| 038 | [K2B](#goal-k2b) | `3D_KV_R3::previous_4181650` | FAIL 旧 | step 1–10/500 (10) | 0.2657→0.30231 | 7.9026 | lr_adapter 6.25e-06/6.25e-06、lr_core 0/0 | `outputs/engineer/com-loop-kv/r3/stage2b/previous_training_4181650.json` |
| 039 | [K4](#goal-k4) | `3D_KV_R4::focal_native_500` | WARN | step 1–500/500 (500) | 0.18352→0.10415 | 9.7047 | lr_adapter 2.5e-05/2.5e-06、lr_core 3.37151e-06/3.75e-07 | `outputs/engineer/com-loop-kv/r4/focal_native/train.json` |
| 040 | [V5b](#goal-v5b) | `2D_CLIP_multidomain::CoM_Fold_CLIP_500` | PASS | step 1–500/500 (22) | 1.65945→0.37772 | 12.2159 | lr 2.49738e-05/2.5e-06、core_lr 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-p15/b/train_CoM_Fold_CLIP_500.json` |
| 041 | [V5b](#goal-v5b) | `2D_CLIP_multidomain::RRT_SVD_CLIP_500` | PASS | step 1–500/500 (22) | 1.78766→0.95452 | 11.6344 | lr 2.49738e-05/2.5e-06、core_lr 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-p15/b/train_RRT_SVD_CLIP_500.json` |
| 042 | [V5b](#goal-v5b) | `2D_CLIP_multidomain::SharedFactor_CLIP_500` | PASS | step 1–500/500 (22) | 1.69593→0.43842 | 11.9789 | lr 2.49738e-05/2.5e-06、core_lr 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-p15/b/train_SharedFactor_CLIP_500.json` |
| 043 | [V5](#goal-v5) | `2D_CLIP_single::CoM_Fold_CLIP_500` | PASS | step 1–500/500 (22) | 0.42786→0.13228 | 6.2033 | lr 2.49738e-05/2.5e-06、core_lr 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-p15/train_CoM_Fold_CLIP_500.json` |
| 044 | [V5](#goal-v5) | `2D_CLIP_single::RRT_SVD_CLIP_500` | PASS | step 1–500/500 (22) | 0.67213→0.31384 | 5.3024 | lr 2.49738e-05/2.5e-06、core_lr 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-p15/train_RRT_SVD_CLIP_500.json` |
| 045 | [V5](#goal-v5) | `2D_CLIP_single::SharedFactor_CLIP_500` | PASS | step 1–500/500 (22) | 0.4538→0.1462 | 5.0493 | lr 2.49738e-05/2.5e-06、core_lr 3.29579e-06/3.75e-07 | `outputs/engineer/com-loop-p15/train_SharedFactor_CLIP_500.json` |
| 046 | [V5c](#goal-v5c) | `2D_CLIP_P15c::NonLoop_Pruned_CLIP_500` | PASS | step 1–500/500 (21) | 1.4436→0.31166 | 17.267 | lr 2.49738e-05/2.5e-06、core_lr 0/0 | `outputs/engineer/com-loop-p15c/NonLoop_Pruned_CLIP_500.json` |
| 047 | [V5c](#goal-v5c) | `2D_CLIP_P15c::RRT_SVD_CLIP_tunedLR_2000` | PASS | step 1–2000/2000 (81) | 1.78766→0.46775 | 5.0984 | lr 7.49957e-05/7.5e-06、core_lr 1.11715e-05/1.125e-06 | `outputs/engineer/com-loop-p15c/RRT_SVD_CLIP_tunedLR_2000.json` |
| 048 | [V5c](#goal-v5c) | `2D_CLIP_P15c::RRT_SVD_CLIP_tunedLR_500` | WARN | step 1–500/500 (21) | 1.78766→0.79606 | 5.0984 | lr 7.49957e-05/6.62344e-05、core_lr 1.11715e-05/9.93516e-06 | `outputs/engineer/com-loop-p15c/RRT_SVD_CLIP_tunedLR_500.json` |
| 049 | [V5c](#goal-v5c) | `2D_CLIP_P15c::SVD_LLM_CLIP_500` | WARN | step 1–500/500 (21) | 0.89958→0.17375 | 200.501 | lr 2.49738e-05/2.5e-06、core_lr 0/0 | `outputs/engineer/com-loop-p15c/SVD_LLM_CLIP_500.json` |
| 050 | [N0](#goal-n0) | `nnFoundationViT::nn_CoM_0_to_3000` | WARN | step 0–3000/3000 (4) | 0.01228→0.00598 | 0.1757 | lr_adapter 2.48818e-05/2.04427e-05、lr_core 3.73227e-06/3.06641e-06 | `outputs/engineer/com-loop-scale/state/nn_CoM_3000.json` |
| 051 | [N0](#goal-n0) | `nnFoundationViT::nn_RRT_0_to_3000` | WARN | step 0–3000/3000 (4) | 0.20238→0.02138 | 0.1222 | lr_adapter 2.48818e-05/2.04427e-05、lr_core 3.73227e-06/3.06641e-06 | `outputs/engineer/com-loop-scale/state/nn_RRT_3000.json` |
| 052 | [SEG](#goal-seg) | `Seg150_Hepatic::com-loop-clean/3090/Hepatic_H_6x2_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.63554→-0.73807 | 2.1015 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/3090/Hepatic_H_6x2_clean_150ep.json` |
| 053 | [SEG](#goal-seg) | `Seg150_Hepatic::com-loop-clean/3090-ext/Hepatic_H_4x3_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.63026→-0.73265 | 2.2243 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/3090-ext/Hepatic_H_4x3_clean_150ep.json` |
| 054 | [SEG](#goal-seg) | `Seg150_Hepatic::com-loop-clean/3090-ext/Hepatic_H_6x2_clean_NoMem_150ep` | PASS | epoch 1–150/150 (31) | 0.63559→-0.73966 | 2.2069 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/3090-ext/Hepatic_H_6x2_clean_NoMem_150ep.json` |
| 055 | [SEG](#goal-seg) | `Seg150_Lung::com-loop-clean/4090s/Lung_H_4x3_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.25115→-0.85194 | 2.1509 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/4090s/Lung_H_4x3_clean_150ep.json` |
| 056 | [SEG](#goal-seg) | `Seg150_Lung::com-loop-clean/4090s-ext/Lung_F_6x2_clean_150ep` | WARN 旧 | epoch —–—/150 (0) | —→— | — | — | `outputs/engineer/com-loop-clean/4090s-ext/Lung_F_6x2_clean_150ep.json` |
| 057 | [SEG](#goal-seg) | `Seg150_Lung::com-loop-clean/4090s-ext/Lung_S0_150ep` | PASS | epoch 1–150/150 (31) | 0.25662→-0.86782 | 2.0744 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/4090s-ext/Lung_S0_150ep.json` |
| 058 | [LS](#goal-ls) | `Seg150_Lung::com-loop-clean/4090s-ext/s29/Lung_H_6x2_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.6129→-0.84569 | 1.7425 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/4090s-ext/s29/Lung_H_6x2_clean_150ep.json` |
| 059 | [LS](#goal-ls) | `Seg150_Lung::com-loop-clean/4090s-ext/s29/Lung_S0_150ep` | PASS | epoch 1–150/150 (31) | 0.62144→-0.83038 | 2.0612 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/4090s-ext/s29/Lung_S0_150ep.json` |
| 060 | [LS](#goal-ls) | `Seg150_Lung::com-loop-clean/4090s-ext/s43/Lung_H_6x2_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.50629→-0.86076 | 1.9617 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/4090s-ext/s43/Lung_H_6x2_clean_150ep.json` |
| 061 | [LS](#goal-ls) | `Seg150_Lung::com-loop-clean/4090s-ext/s43/Lung_S0_150ep` | PASS | epoch 1–150/150 (31) | 0.51555→-0.86989 | 1.687 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/4090s-ext/s43/Lung_S0_150ep.json` |
| 062 | [SEG](#goal-seg) | `Seg150_Lung::com-loop-clean/4090s-ext/solo_f/Lung_F_6x2_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.25272→-0.85466 | 2.9528 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/4090s-ext/solo_f/Lung_F_6x2_clean_150ep.json` |
| 063 | [SEG](#goal-seg) | `Seg150_KiTS23::com-loop-clean/A6000s/KiTS23_H_4x3_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.65364→-0.83082 | 2.6299 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/A6000s/KiTS23_H_4x3_clean_150ep.json` |
| 064 | [SEG](#goal-seg) | `Seg150_KiTS23::com-loop-clean/A6000s/KiTS23_H_6x2_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.65498→-0.8373 | 3.2815 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/A6000s/KiTS23_H_6x2_clean_150ep.json` |
| 065 | [SEG](#goal-seg) | `Seg150_Lung::com-loop-clean/A6000s/Lung_H_6x2_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.25269→-0.85566 | 2.6089 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/A6000s/Lung_H_6x2_clean_150ep.json` |
| 066 | [SEG](#goal-seg) | `Seg150_Lung::com-loop-clean/A6000s/Lung_H_6x2_clean_NoMem_150ep` | PASS | epoch 1–150/150 (31) | 0.25275→-0.85449 | 2.7708 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/A6000s/Lung_H_6x2_clean_NoMem_150ep.json` |
| 067 | [SEG](#goal-seg) | `Seg150_KiTS23::com-loop-clean/A6000s-ext/KiTS23_H_6x2_clean_NoMem_150ep` | PASS | epoch 1–150/150 (31) | 0.65501→-0.82906 | 2.5875 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-clean/A6000s-ext/KiTS23_H_6x2_clean_NoMem_150ep.json` |
| 068 | [SEG](#goal-seg) | `Seg150_KiTS23::com-loop-clean/A6000s-ext/recovery/kits_nomem_3951307/KiTS23_H_6x2_clean_NoMem_150ep` | FAIL 旧 | epoch 1–20/150 (5) | 0.65501→-0.57144 | 1.8169 | lr 0.0001/9.73293e-05 | `outputs/engineer/com-loop-clean/A6000s-ext/recovery/kits_nomem_3951307/KiTS23_H_6x2_clean_NoMem_150ep.json` |
| 069 | [SEG](#goal-seg) | `Seg150_KiTS23::com-loop-clean/A6000s-ext/recovery/kits_nomem_551526/KiTS23_H_6x2_clean_NoMem_150ep` | FAIL 旧 | epoch 1–10/150 (3) | 0.65501→-0.0058 | 0.7904 | lr 6.66667e-05/6.66667e-05 | `outputs/engineer/com-loop-clean/A6000s-ext/recovery/kits_nomem_551526/KiTS23_H_6x2_clean_NoMem_150ep.json` |
| 070 | [SEG](#goal-seg) | `Seg150_KiTS23::com-loop-p01/phaseb/KiTS23_RRT_SVD_6x2_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.65154→-0.83473 | 3.0089 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-p01/phaseb/KiTS23_RRT_SVD_6x2_clean_150ep.json` |
| 071 | [SEG](#goal-seg) | `Seg150_KiTS23::com-loop-p01/phaseb/KiTS23_SharedLarge_6x2_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.65414→-0.8385 | 2.6453 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-p01/phaseb/KiTS23_SharedLarge_6x2_clean_150ep.json` |
| 072 | [SEG](#goal-seg) | `Seg150_Lung::com-loop-p01c/H_6x2_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.25269→-0.8552 | 2.5871 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-p01c/H_6x2_clean_150ep.json` |
| 073 | [SF](#goal-sf) | `Seg150_KiTS23::com-loop-p02/3090/KiTS23_H_6x2_fold1_clean_150ep` | PASS | epoch 1–150/150 (31) | 0.65319→-0.84841 | 2.3614 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-p02/3090/KiTS23_H_6x2_fold1_clean_150ep.json` |
| 074 | [SF](#goal-sf) | `Seg150_KiTS23::com-loop-p02/3090/KiTS23_S0_fold1_150ep` | PASS | epoch 1–150/150 (31) | 0.65659→-0.85332 | 1.8572 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-p02/3090/KiTS23_S0_fold1_150ep.json` |
| 075 | [SEG](#goal-seg) | `Seg150_Hepatic::com-loop-stagec/Hepatic_H_6x2_150ep` | FAIL 旧 | epoch 1–15/150 (4) | 0.63504→-0.40576 | 2.1175 | lr 0.0001/0.0001 | `outputs/engineer/com-loop-stagec/Hepatic_H_6x2_150ep.json` |
| 076 | [SEG](#goal-seg) | `Seg150_Hepatic::com-loop-stagec/Hepatic_S0_150ep` | PASS | epoch 1–150/150 (31) | 0.64627→-0.75014 | 2.1977 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-stagec/Hepatic_S0_150ep.json` |
| 077 | [SEG](#goal-seg) | `Seg150_KiTS23::com-loop-stagec/KiTS23_H_4x3_150ep` | FAIL 旧 | epoch 1–10/150 (3) | 0.65337→-0.0027 | 1.0445 | lr 6.66667e-05/6.66667e-05 | `outputs/engineer/com-loop-stagec/KiTS23_H_4x3_150ep.json` |
| 078 | [SEG](#goal-seg) | `Seg150_KiTS23::com-loop-stagec/KiTS23_H_6x2_150ep` | FAIL 旧 | epoch 1–10/150 (3) | 0.6548→-0.00786 | 0.8666 | lr 6.66667e-05/6.66667e-05 | `outputs/engineer/com-loop-stagec/KiTS23_H_6x2_150ep.json` |
| 079 | [SEG](#goal-seg) | `Seg150_Lung::com-loop-stagec/Lung_H_6x2_150ep` | PASS | epoch 1–150/150 (31) | 0.25239→-0.85462 | 3.3236 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-stagec/Lung_H_6x2_150ep.json` |
| 080 | [SEG](#goal-seg) | `Seg150_Lung::com-loop-stagec/Lung_S0_150ep` | PASS | epoch 1–150/150 (31) | 0.25662→-0.86929 | 2.9387 | lr 0.0001/1.20976e-06 | `outputs/engineer/com-loop-stagec/Lung_S0_150ep.json` |
| 081 | [SEG](#goal-seg) | `Seg150_Lung::com-loop-stagec/lung-controls/Lung_H_4x3_150ep` | FAIL 旧 | epoch 1–15/150 (4) | 0.25129→-0.54077 | 1.9218 | lr 0.0001/0.0001 | `outputs/engineer/com-loop-stagec/lung-controls/Lung_H_4x3_150ep.json` |
| 082 | [SEG](#goal-seg) | `Seg150_Lung::com-loop-stagec/lung-controls/Lung_H_6x2_NoMem_150ep` | FAIL 旧 | epoch 1–15/150 (4) | 0.25245→-0.58247 | 1.85 | lr 0.0001/0.0001 | `outputs/engineer/com-loop-stagec/lung-controls/Lung_H_6x2_NoMem_150ep.json` |
| 083 | [SEG](#goal-seg) | `Seg150_Hepatic::com-loop-stagec/telemetry/3090-initial/Hepatic_H_6x2_150ep` | FAIL 旧 | epoch 1–1/150 (1) | 0.63504→0.63504 | 0.8594 | lr 6.66667e-06/6.66667e-06 | `outputs/engineer/com-loop-stagec/telemetry/3090-initial/Hepatic_H_6x2_150ep.json` |
| 084 | [SEG](#goal-seg) | `Seg150_Hepatic::com-loop-stagec/telemetry/3090-initial/Hepatic_S0_150ep` | FAIL 旧 | epoch 1–1/150 (1) | 0.64627→0.64627 | 0.8611 | lr 6.66667e-06/6.66667e-06 | `outputs/engineer/com-loop-stagec/telemetry/3090-initial/Hepatic_S0_150ep.json` |
| 085 | [SF](#goal-sf) | `Seg150_KiTS23_inprog::RRT_SVD_fold1_clean` | WARN | epoch 1–15/150 (4) | 0.65025→-0.36382 | 1.3376 | lr 0.0001/0.0001 | `outputs/engineer/com-loop-p15c/KiTS23_epoch15.json` |
| 086 | [SF](#goal-sf) | `Seg150_KiTS23_inprog::SharedLarge_fold1_clean` | WARN | epoch 1–15/150 (4) | 0.65237→-0.35502 | 1.3629 | lr 0.0001/0.0001 | `outputs/engineer/com-loop-p15c/KiTS23_epoch15.json` |
| 087 | [NOD](#goal-nod) | `Nodule_clean::H_4x3_clean_seed17` | PASS | step 1–300/300 (7) | 0.66657→0.28047 | 3.484 | — | `outputs/engineer/com-loop-clean/4090s/nodule_shards/seed17_H_4x3_clean.json` |
| 088 | [NOD](#goal-nod) | `Nodule_clean::H_6x2_clean_seed17` | PASS | step 1–300/300 (7) | 0.66601→0.2462 | 3.4043 | — | `outputs/engineer/com-loop-clean/4090s/nodule_shards/seed17_H_6x2_clean.json` |
| 089 | [NOD](#goal-nod) | `Nodule_clean::H_6x2_clean_MemoryOFF_seed17` | PASS | step 1–300/300 (7) | 0.66599→0.24937 | 3.8877 | — | `outputs/engineer/com-loop-clean/4090s/nodule_shards/seed17_H_6x2_clean_MemoryOFF.json` |
| 090 | [NOD](#goal-nod) | `Nodule_clean::Official_S0_seed17` | PASS | step 1–300/300 (7) | 0.66675→0.23781 | 4.2709 | — | `outputs/engineer/com-loop-clean/4090s/nodule_shards/seed17_Official_S0.json` |
| 091 | [NOD](#goal-nod) | `Nodule_clean::H_4x3_clean_seed29` | PASS | step 1–300/300 (7) | 0.75068→0.29266 | 2.8077 | — | `outputs/engineer/com-loop-clean/4090s/nodule_shards/seed29_H_4x3_clean.json` |
| 092 | [NOD](#goal-nod) | `Nodule_clean::H_6x2_clean_seed29` | PASS | step 1–300/300 (7) | 0.74967→0.3471 | 1.8199 | — | `outputs/engineer/com-loop-clean/4090s/nodule_shards/seed29_H_6x2_clean.json` |
| 093 | [NOD](#goal-nod) | `Nodule_clean::H_6x2_clean_MemoryOFF_seed29` | PASS | step 1–300/300 (7) | 0.74968→0.2854 | 1.9031 | — | `outputs/engineer/com-loop-clean/4090s/nodule_shards/seed29_H_6x2_clean_MemoryOFF.json` |
| 094 | [NOD](#goal-nod) | `Nodule_clean::Official_S0_seed29` | PASS | step 1–300/300 (7) | 0.75203→0.36064 | 2.8931 | — | `outputs/engineer/com-loop-clean/4090s/nodule_shards/seed29_Official_S0.json` |
| 095 | [NOD](#goal-nod) | `Nodule_clean::H_4x3_clean_seed43` | PASS | step 1–300/300 (7) | 0.76988→0.25257 | 2.2619 | — | `outputs/engineer/com-loop-clean/4090s/nodule_shards/seed43_H_4x3_clean.json` |
| 096 | [NOD](#goal-nod) | `Nodule_clean::H_6x2_clean_seed43` | PASS | step 1–300/300 (7) | 0.76703→0.35311 | 3.6037 | — | `outputs/engineer/com-loop-clean/4090s/nodule_shards/seed43_H_6x2_clean.json` |
| 097 | [NOD](#goal-nod) | `Nodule_clean::H_6x2_clean_MemoryOFF_seed43` | PASS | step 1–300/300 (7) | 0.76702→0.26678 | 2.802 | — | `outputs/engineer/com-loop-clean/4090s/nodule_shards/seed43_H_6x2_clean_MemoryOFF.json` |
| 098 | [NOD](#goal-nod) | `Nodule_clean::Official_S0_seed43` | PASS | step 1–300/300 (7) | 0.76827→0.28812 | 2.7271 | — | `outputs/engineer/com-loop-clean/4090s/nodule_shards/seed43_Official_S0.json` |
| 099 | [NOD](#goal-nod) | `Nodule_clean_ext::F_6x2_clean_seed17` | PASS | step 1–300/300 (7) | 0.66594→0.29274 | 3.3017 | — | `outputs/engineer/com-loop-clean/4090s-ext/seed17_F_6x2_clean.json` |
| 100 | [NOD](#goal-nod) | `Nodule_clean_ext::H_6x2_NoMem_StageB_clean_seed17` | PASS | step 1–300/300 (7) | 0.666→0.24357 | 3.4339 | — | `outputs/engineer/com-loop-clean/4090s-ext/seed17_H_6x2_NoMem_StageB_clean.json` |
| 101 | [NOD](#goal-nod) | `Nodule_clean_ext::F_6x2_clean_seed29` | PASS | step 1–300/300 (7) | 0.7497→0.28128 | 1.9085 | — | `outputs/engineer/com-loop-clean/4090s-ext/seed29_F_6x2_clean.json` |
| 102 | [NOD](#goal-nod) | `Nodule_clean_ext::H_6x2_NoMem_StageB_clean_seed29` | PASS | step 1–300/300 (7) | 0.74966→0.30292 | 2.3223 | — | `outputs/engineer/com-loop-clean/4090s-ext/seed29_H_6x2_NoMem_StageB_clean.json` |
| 103 | [NOD](#goal-nod) | `Nodule_clean_ext::F_6x2_clean_seed43` | PASS | step 1–300/300 (7) | 0.76702→0.28902 | 2.6521 | — | `outputs/engineer/com-loop-clean/4090s-ext/seed43_F_6x2_clean.json` |
| 104 | [NOD](#goal-nod) | `Nodule_clean_ext::H_6x2_NoMem_StageB_clean_seed43` | PASS | step 1–300/300 (7) | 0.76704→0.35706 | 2.828 | — | `outputs/engineer/com-loop-clean/4090s-ext/seed43_H_6x2_NoMem_StageB_clean.json` |
| 105 | [NOD](#goal-nod) | `Nodule_P01::Iso_CoM_6x2_clean_seed17` | PASS | step 1–300/300 (7) | 0.66688→0.32487 | 3.5517 | — | `outputs/engineer/com-loop-p01/state/Iso_CoM_6x2_clean_seed17.json` |
| 106 | [NOD](#goal-nod) | `Nodule_P01::Iso_CoM_6x2_clean_seed29` | PASS | step 1–300/300 (7) | 0.75115→0.27637 | 3.2354 | — | `outputs/engineer/com-loop-p01/state/Iso_CoM_6x2_clean_seed29.json` |
| 107 | [NOD](#goal-nod) | `Nodule_P01::Iso_CoM_6x2_clean_seed43` | PASS | step 1–300/300 (7) | 0.76655→0.32791 | 3.9074 | — | `outputs/engineer/com-loop-p01/state/Iso_CoM_6x2_clean_seed43.json` |
| 108 | [NOD](#goal-nod) | `Nodule_P01::NonLoop_Pruned11_clean_seed17` | PASS | step 1–300/300 (7) | 0.66555→0.25071 | 3.8726 | — | `outputs/engineer/com-loop-p01/state/NonLoop_Pruned11_clean_seed17.json` |
| 109 | [NOD](#goal-nod) | `Nodule_P01::NonLoop_Pruned11_clean_seed29` | PASS | step 1–300/300 (7) | 0.75076→0.25489 | 3.7597 | — | `outputs/engineer/com-loop-p01/state/NonLoop_Pruned11_clean_seed29.json` |
| 110 | [NOD](#goal-nod) | `Nodule_P01::NonLoop_Pruned11_clean_seed43` | PASS | step 1–300/300 (7) | 0.76842→0.27514 | 2.2446 | — | `outputs/engineer/com-loop-p01/state/NonLoop_Pruned11_clean_seed43.json` |
| 111 | [NOD](#goal-nod) | `Nodule_P01::RRT_SVD_6x2_clean_seed17` | PASS | step 1–300/300 (7) | 0.66641→0.2535 | 3.4337 | — | `outputs/engineer/com-loop-p01/state/RRT_SVD_6x2_clean_seed17.json` |
| 112 | [NOD](#goal-nod) | `Nodule_P01::RRT_SVD_6x2_clean_seed29` | PASS | step 1–300/300 (7) | 0.74882→0.32385 | 1.8448 | — | `outputs/engineer/com-loop-p01/state/RRT_SVD_6x2_clean_seed29.json` |
| 113 | [NOD](#goal-nod) | `Nodule_P01::RRT_SVD_6x2_clean_seed43` | PASS | step 1–300/300 (7) | 0.77041→0.37191 | 2.9966 | — | `outputs/engineer/com-loop-p01/state/RRT_SVD_6x2_clean_seed43.json` |
| 114 | [NOD](#goal-nod) | `Nodule_P01::SharedLarge_6x2_clean_seed17` | PASS | step 1–300/300 (7) | 0.66643→0.32236 | 3.6697 | — | `outputs/engineer/com-loop-p01/state/SharedLarge_6x2_clean_seed17.json` |
| 115 | [NOD](#goal-nod) | `Nodule_P01::SharedLarge_6x2_clean_seed29` | PASS | step 1–300/300 (7) | 0.74916→0.30161 | 2.7059 | — | `outputs/engineer/com-loop-p01/state/SharedLarge_6x2_clean_seed29.json` |
| 116 | [NOD](#goal-nod) | `Nodule_P01::SharedLarge_6x2_clean_seed43` | PASS | step 1–300/300 (7) | 0.76766→0.31498 | 2.891 | — | `outputs/engineer/com-loop-p01/state/SharedLarge_6x2_clean_seed43.json` |
| 117 | [NOD](#goal-nod) | `Nodule_P01c::H_6x2_NoREPAIR_500_seed17` | PASS | step 1–300/300 (7) | 0.66686→0.28703 | 3.1078 | — | `outputs/engineer/com-loop-p01c/H_6x2_NoREPAIR_500_seed17.json` |
| 118 | [NOD](#goal-nod) | `Nodule_P01c::H_6x2_NoREPAIR_500_seed29` | PASS | step 1–300/300 (7) | 0.74895→0.25889 | 2.0098 | — | `outputs/engineer/com-loop-p01c/H_6x2_NoREPAIR_500_seed29.json` |
| 119 | [NOD](#goal-nod) | `Nodule_P01c::H_6x2_NoREPAIR_500_seed43` | PASS | step 1–300/300 (7) | 0.767→0.3182 | 4.0625 | — | `outputs/engineer/com-loop-p01c/H_6x2_NoREPAIR_500_seed43.json` |
| 120 | [NOD](#goal-nod) | `Nodule_P01c::NonLoop_Pruned11_fairLR_500_seed17` | PASS | step 1–300/300 (7) | 0.66844→0.24426 | 4.2911 | — | `outputs/engineer/com-loop-p01c/NonLoop_Pruned11_fairLR_500_seed17.json` |
| 121 | [NOD](#goal-nod) | `Nodule_P01c::NonLoop_Pruned11_fairLR_500_seed29` | PASS | step 1–300/300 (7) | 0.75103→0.25933 | 4.401 | — | `outputs/engineer/com-loop-p01c/NonLoop_Pruned11_fairLR_500_seed29.json` |
| 122 | [NOD](#goal-nod) | `Nodule_P01c::NonLoop_Pruned11_fairLR_500_seed43` | PASS | step 1–300/300 (7) | 0.76947→0.3355 | 3.0668 | — | `outputs/engineer/com-loop-p01c/NonLoop_Pruned11_fairLR_500_seed43.json` |
| 123 | [NOD](#goal-nod) | `Nodule_P01c::RRT_SVD_tunedLR_2000_seed17` | PASS | step 1–300/300 (7) | 0.66891→0.30356 | 5.3978 | — | `outputs/engineer/com-loop-p01c/RRT_SVD_tunedLR_2000_seed17.json` |
| 124 | [NOD](#goal-nod) | `Nodule_P01c::RRT_SVD_tunedLR_2000_seed29` | PASS | step 1–300/300 (7) | 0.74962→0.33728 | 2.5877 | — | `outputs/engineer/com-loop-p01c/RRT_SVD_tunedLR_2000_seed29.json` |
| 125 | [NOD](#goal-nod) | `Nodule_P01c::RRT_SVD_tunedLR_2000_seed43` | WARN | step 1–300/300 (7) | 0.76984→0.28404 | 2.5412 | — | `outputs/engineer/com-loop-p01c/RRT_SVD_tunedLR_2000_seed43.json` |
| 126 | [NOD](#goal-nod) | `Nodule_P01c::RRT_SVD_tunedLR_500_seed17` | PASS | step 1–300/300 (7) | 0.66823→0.28643 | 2.7883 | — | `outputs/engineer/com-loop-p01c/RRT_SVD_tunedLR_500_seed17.json` |
| 127 | [NOD](#goal-nod) | `Nodule_P01c::RRT_SVD_tunedLR_500_seed29` | WARN | step 1–300/300 (7) | 0.74932→0.22772 | 2.0452 | — | `outputs/engineer/com-loop-p01c/RRT_SVD_tunedLR_500_seed29.json` |
| 128 | [NOD](#goal-nod) | `Nodule_P01c::RRT_SVD_tunedLR_500_seed43` | PASS | step 1–300/300 (7) | 0.77065→0.34385 | 1.8276 | — | `outputs/engineer/com-loop-p01c/RRT_SVD_tunedLR_500_seed43.json` |
| 129 | [NOD](#goal-nod) | `Nodule_P01c::SVD_LLM_3D_500_seed17` | PASS | step 1–300/300 (7) | 0.66967→0.23807 | 3.1309 | — | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_500_seed17.json` |
| 130 | [NOD](#goal-nod) | `Nodule_P01c::SVD_LLM_3D_500_seed29` | PASS | step 1–300/300 (7) | 0.75109→0.26489 | 2.6658 | — | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_500_seed29.json` |
| 131 | [NOD](#goal-nod) | `Nodule_P01c::SVD_LLM_3D_500_seed43` | PASS | step 1–300/300 (7) | 0.77025→0.30091 | 3.2682 | — | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_500_seed43.json` |
| 132 | [CSVD](#goal-csvd) | `Nodule_P01c::SVD_LLM_3D_official_lora500_seed17` | PASS | step 1–300/300 (300) | 0.66815→0.31669 | 7.3973 | — | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_lora500_seed17.json` |
| 133 | [CSVD](#goal-csvd) | `Nodule_P01c::SVD_LLM_3D_official_lora500_seed29` | PASS | step 1–300/300 (300) | 0.75135→0.30473 | 9.0476 | — | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_lora500_seed29.json` |
| 134 | [CSVD](#goal-csvd) | `Nodule_P01c::SVD_LLM_3D_official_lora500_seed43` | PASS | step 1–300/300 (300) | 0.76996→0.36682 | 7.6893 | — | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_lora500_seed43.json` |
| 135 | [CSVD](#goal-csvd) | `Nodule_P01c::SVD_LLM_3D_official_step0_seed17` | PASS | step 1–300/300 (300) | 0.66833→0.21166 | 8.7522 | — | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_step0_seed17.json` |
| 136 | [CSVD](#goal-csvd) | `Nodule_P01c::SVD_LLM_3D_official_step0_seed29` | PASS | step 1–300/300 (300) | 0.75095→0.371 | 7.3632 | — | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_step0_seed29.json` |
| 137 | [CSVD](#goal-csvd) | `Nodule_P01c::SVD_LLM_3D_official_step0_seed43` | PASS | step 1–300/300 (300) | 0.77019→0.33583 | 7.7745 | — | `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_step0_seed43.json` |
| 138 | [K2B](#goal-k2b) | `Nodule_KV_R3::D6_r20_seed17` | PASS | step 1–300/300 (7) | 0.66671→0.21566 | 2.7138 | — | `outputs/engineer/com-loop-kv/r3/stage2b/nodule_5b46ef2ca206ae8577b1ae3ab7a3cb8aaf5c2ed4c2cf10b5f39fd089e1183137_17.json` |
| 139 | [K2B](#goal-k2b) | `Nodule_KV_R3::D6_r20_seed29` | PASS | step 1–300/300 (7) | 0.74929→0.32824 | 2.5347 | — | `outputs/engineer/com-loop-kv/r3/stage2b/nodule_5b46ef2ca206ae8577b1ae3ab7a3cb8aaf5c2ed4c2cf10b5f39fd089e1183137_29.json` |
| 140 | [K2B](#goal-k2b) | `Nodule_KV_R3::D6_r20_seed43` | PASS | step 1–300/300 (7) | 0.76603→0.30772 | 3.2392 | — | `outputs/engineer/com-loop-kv/r3/stage2b/nodule_5b46ef2ca206ae8577b1ae3ab7a3cb8aaf5c2ed4c2cf10b5f39fd089e1183137_43.json` |
| 141 | [K4](#goal-k4) | `Nodule_KV_R4::focal_seed17` | PASS | step 1–300/300 (7) | 0.66581→0.26038 | 3.4221 | — | `outputs/engineer/com-loop-kv/r4/focal_native/b2_e655b85033d704b3a2d0dfdc8b9f0043d18e6f4fec0a5f17e86f5d462ad62208_17.json` |
| 142 | [K4](#goal-k4) | `Nodule_KV_R4::focal_seed29` | PASS | step 1–300/300 (7) | 0.74977→0.28537 | 3.0857 | — | `outputs/engineer/com-loop-kv/r4/focal_native/b2_e655b85033d704b3a2d0dfdc8b9f0043d18e6f4fec0a5f17e86f5d462ad62208_29.json` |
| 143 | [K4](#goal-k4) | `Nodule_KV_R4::focal_seed43` | PASS | step 1–300/300 (7) | 0.76712→0.2991 | 3.6897 | — | `outputs/engineer/com-loop-kv/r4/focal_native/b2_e655b85033d704b3a2d0dfdc8b9f0043d18e6f4fec0a5f17e86f5d462ad62208_43.json` |
| 144 | [OLD](#goal-old) | `Nodule_StageD_legacy::H_4x3_seed17` | PASS 旧 | step 1–300/300 (7) | 0.66677→0.20678 | 3.929 | — | `outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` |
| 145 | [OLD](#goal-old) | `Nodule_StageD_legacy::H_6x2_seed17` | PASS 旧 | step 1–300/300 (7) | 0.6659→0.24478 | 3.7288 | — | `outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` |
| 146 | [OLD](#goal-old) | `Nodule_StageD_legacy::H_6x2_MemoryOFF_seed17` | PASS 旧 | step 1–300/300 (7) | 0.66589→0.32633 | 3.7257 | — | `outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` |
| 147 | [OLD](#goal-old) | `Nodule_StageD_legacy::Official_S0_seed17` | PASS 旧 | step 1–300/300 (7) | 0.66675→0.29806 | 4.2337 | — | `outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` |
| 148 | [OLD](#goal-old) | `Nodule_StageD_legacy::H_4x3_seed29` | PASS 旧 | step 1–300/300 (7) | 0.75068→0.27357 | 3.0145 | — | `outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` |
| 149 | [OLD](#goal-old) | `Nodule_StageD_legacy::H_6x2_seed29` | PASS 旧 | step 1–300/300 (7) | 0.74919→0.30293 | 2.4424 | — | `outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` |
| 150 | [OLD](#goal-old) | `Nodule_StageD_legacy::H_6x2_MemoryOFF_seed29` | PASS 旧 | step 1–300/300 (7) | 0.74919→0.28213 | 2.1483 | — | `outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` |
| 151 | [OLD](#goal-old) | `Nodule_StageD_legacy::Official_S0_seed29` | PASS 旧 | step 1–300/300 (7) | 0.75203→0.29538 | 2.2707 | — | `outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` |
| 152 | [OLD](#goal-old) | `Nodule_StageD_legacy::H_4x3_seed43` | PASS 旧 | step 1–300/300 (7) | 0.76948→0.35285 | 4.1948 | — | `outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` |
| 153 | [OLD](#goal-old) | `Nodule_StageD_legacy::H_6x2_seed43` | PASS 旧 | step 1–300/300 (7) | 0.76644→0.27359 | 2.8742 | — | `outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` |
| 154 | [OLD](#goal-old) | `Nodule_StageD_legacy::H_6x2_MemoryOFF_seed43` | PASS 旧 | step 1–300/300 (7) | 0.76642→0.23944 | 2.7952 | — | `outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` |
| 155 | [OLD](#goal-old) | `Nodule_StageD_legacy::Official_S0_seed43` | PASS 旧 | step 1–300/300 (7) | 0.76827→0.31063 | 3.3041 | — | `outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` |
| 156 | [PERF](#goal-perf) | `P14_MicroBench::compile_H6` | PASS | sample 1–40/40 (40) | 0.28838→0.08648 | 0.5274 | — | `outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json` |
| 157 | [PERF](#goal-perf) | `P14_MicroBench::compile_H6_D0` | PASS | sample 1–40/40 (40) | 0.28839→0.08648 | 0.5274 | — | `outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json` |
| 158 | [PERF](#goal-perf) | `P14_MicroBench::compile_NonLoop_Pruned11` | PASS | sample 1–40/40 (40) | 0.30201→0.09414 | 0.544 | — | `outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json` |
| 159 | [PERF](#goal-perf) | `P14_MicroBench::compile_S0` | PASS | sample 1–40/40 (40) | 0.29078→0.08546 | 0.5341 | — | `outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json` |
| 160 | [PERF](#goal-perf) | `P14_MicroBench::eager_H6` | PASS | sample 1–40/40 (40) | 0.28904→0.08946 | 0.53 | — | `outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json` |
| 161 | [PERF](#goal-perf) | `P14_MicroBench::eager_H6_D0` | PASS | sample 1–40/40 (40) | 0.28904→0.08945 | 0.53 | — | `outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json` |
| 162 | [PERF](#goal-perf) | `P14_MicroBench::eager_NonLoop_Pruned11` | PASS | sample 1–40/40 (40) | 0.30679→0.09495 | 0.5513 | — | `outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json` |
| 163 | [PERF](#goal-perf) | `P14_MicroBench::eager_S0` | PASS | sample 1–40/40 (40) | 0.29051→0.08686 | 0.5296 | — | `outputs/engineer/com-loop-p14/P1_4_D0_E2E_BENCHMARK.json` |
| 164 | [P8](#goal-p8) | `DistillScaling::H6_top_8000_curve` | WARN | step 1–8000/— (8000) | 0.30651→0.06796 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_curve.json` |
| 165 | [P8](#goal-p8) | `DistillScaling::H6_top_8000_first10` | PASS | step 1–10/— (10) | 0.30651→0.08743 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_first10.json` |
| 166 | [P8](#goal-p8) | `DistillScaling::H6_top_8000_s1000` | WARN | step 1–1000/— (1000) | 0.30651→0.05655 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s1000.json` |
| 167 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s1000_b2_s17_curve` | PASS | step 1–300/— (300) | 0.66652→0.24169 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s1000_b2_s17_curve.json` |
| 168 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s1000_b2_s29_curve` | PASS | step 1–300/— (300) | 0.74834→0.29447 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s1000_b2_s29_curve.json` |
| 169 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s1000_b2_s43_curve` | PASS | step 1–300/— (300) | 0.76723→0.2959 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s1000_b2_s43_curve.json` |
| 170 | [P8](#goal-p8) | `DistillScaling::H6_top_8000_s2000` | WARN | step 1–2000/— (2000) | 0.30651→0.10427 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s2000.json` |
| 171 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s2000_b2_s17_curve` | PASS | step 1–300/— (300) | 0.66584→0.28126 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s2000_b2_s17_curve.json` |
| 172 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s2000_b2_s29_curve` | PASS | step 1–300/— (300) | 0.74839→0.27129 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s2000_b2_s29_curve.json` |
| 173 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s2000_b2_s43_curve` | PASS | step 1–300/— (300) | 0.76622→0.30418 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s2000_b2_s43_curve.json` |
| 174 | [P8](#goal-p8) | `DistillScaling::H6_top_8000_s4000` | WARN | step 1–4000/— (4000) | 0.30651→0.04772 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s4000.json` |
| 175 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s4000_b2_s17_curve` | PASS | step 1–300/— (300) | 0.66571→0.27507 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s4000_b2_s17_curve.json` |
| 176 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s4000_b2_s29_curve` | PASS | step 1–300/— (300) | 0.74842→0.37547 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s4000_b2_s29_curve.json` |
| 177 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s4000_b2_s43_curve` | PASS | step 1–300/— (300) | 0.76724→0.30703 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s4000_b2_s43_curve.json` |
| 178 | [P8](#goal-p8) | `DistillScaling::H6_top_8000_s500` | WARN | step 1–500/— (500) | 0.30651→0.12077 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s500.json` |
| 179 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s500_b2_s17_curve` | PASS | step 1–300/— (300) | 0.66601→0.22338 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s500_b2_s17_curve.json` |
| 180 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s500_b2_s29_curve` | PASS | step 1–300/— (300) | 0.74851→0.32395 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s500_b2_s29_curve.json` |
| 181 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s500_b2_s43_curve` | PASS | step 1–300/— (300) | 0.76722→0.33731 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s500_b2_s43_curve.json` |
| 182 | [P8](#goal-p8) | `DistillScaling::H6_top_8000_s8000` | WARN | step 1–8000/— (8000) | 0.30651→0.06796 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s8000.json` |
| 183 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s8000_b2_s17_curve` | PASS | step 1–300/— (300) | 0.66527→0.22111 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s8000_b2_s17_curve.json` |
| 184 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s8000_b2_s29_curve` | PASS | step 1–300/— (300) | 0.74888→0.2835 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s8000_b2_s29_curve.json` |
| 185 | [NOD](#goal-nod) | `DistillScaling::H6_top_8000_s8000_b2_s43_curve` | PASS | step 1–300/— (300) | 0.76702→0.3218 | — | — | `outputs/engineer/distill-scaling/H6_top_8000_s8000_b2_s43_curve.json` |
| 186 | [NOD](#goal-nod) | `DistillScaling::col_H6_1000_b2_s17_curve` | PASS | step 1–300/— (300) | 0.66589→0.34813 | — | — | `outputs/engineer/distill-scaling/col_H6_1000_b2_s17_curve.json` |
| 187 | [NOD](#goal-nod) | `DistillScaling::col_H6_1000_b2_s29_curve` | PASS | step 1–300/— (300) | 0.74959→0.33168 | — | — | `outputs/engineer/distill-scaling/col_H6_1000_b2_s29_curve.json` |
| 188 | [NOD](#goal-nod) | `DistillScaling::col_H6_1000_b2_s43_curve` | PASS | step 1–300/— (300) | 0.767→0.28892 | — | — | `outputs/engineer/distill-scaling/col_H6_1000_b2_s43_curve.json` |
| 189 | [NOD](#goal-nod) | `DistillScaling::col_H6_2000_b2_s17_curve` | PASS | step 1–300/— (300) | 0.66576→0.23602 | — | — | `outputs/engineer/distill-scaling/col_H6_2000_b2_s17_curve.json` |
| 190 | [NOD](#goal-nod) | `DistillScaling::col_H6_2000_b2_s29_curve` | PASS | step 1–300/— (300) | 0.74966→0.31851 | — | — | `outputs/engineer/distill-scaling/col_H6_2000_b2_s29_curve.json` |
| 191 | [NOD](#goal-nod) | `DistillScaling::col_H6_2000_b2_s43_curve` | PASS | step 1–300/— (300) | 0.76703→0.31284 | — | — | `outputs/engineer/distill-scaling/col_H6_2000_b2_s43_curve.json` |
| 192 | [NOD](#goal-nod) | `DistillScaling::col_H6_4000_b2_s17_curve` | PASS | step 1–300/— (300) | 0.66559→0.36739 | — | — | `outputs/engineer/distill-scaling/col_H6_4000_b2_s17_curve.json` |
| 193 | [NOD](#goal-nod) | `DistillScaling::col_H6_4000_b2_s29_curve` | WARN | step 1–300/— (300) | 0.74965→0.34336 | — | — | `outputs/engineer/distill-scaling/col_H6_4000_b2_s29_curve.json` |
| 194 | [NOD](#goal-nod) | `DistillScaling::col_H6_4000_b2_s43_curve` | PASS | step 1–300/— (300) | 0.76702→0.32422 | — | — | `outputs/engineer/distill-scaling/col_H6_4000_b2_s43_curve.json` |
| 195 | [NOD](#goal-nod) | `DistillScaling::col_H6_500_b2_s17_curve` | PASS | step 1–300/— (300) | 0.66598→0.28583 | — | — | `outputs/engineer/distill-scaling/col_H6_500_b2_s17_curve.json` |
| 196 | [NOD](#goal-nod) | `DistillScaling::col_H6_500_b2_s29_curve` | PASS | step 1–300/— (300) | 0.74964→0.34117 | — | — | `outputs/engineer/distill-scaling/col_H6_500_b2_s29_curve.json` |
| 197 | [NOD](#goal-nod) | `DistillScaling::col_H6_500_b2_s43_curve` | PASS | step 1–300/— (300) | 0.76704→0.27126 | — | — | `outputs/engineer/distill-scaling/col_H6_500_b2_s43_curve.json` |
| 198 | [NOD](#goal-nod) | `DistillScaling::col_H6_8000_b2_s17_curve` | PASS | step 1–300/— (300) | 0.66539→0.28282 | — | — | `outputs/engineer/distill-scaling/col_H6_8000_b2_s17_curve.json` |
| 199 | [NOD](#goal-nod) | `DistillScaling::col_H6_8000_b2_s29_curve` | PASS | step 1–300/— (300) | 0.74963→0.31097 | — | — | `outputs/engineer/distill-scaling/col_H6_8000_b2_s29_curve.json` |
| 200 | [NOD](#goal-nod) | `DistillScaling::col_H6_8000_b2_s43_curve` | PASS | step 1–300/— (300) | 0.76692→0.34543 | — | — | `outputs/engineer/distill-scaling/col_H6_8000_b2_s43_curve.json` |
