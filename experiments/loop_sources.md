# 从预训练 Primus 到共享层的实验依据

基线中，距参考异类体素中心 1.14982–5 mm、被分为肾实质的肿瘤漏检损失，种子 17 有 **77.73%**、种子 29 有 **76.74%** 来自预测已部分覆盖的参考肿瘤分量。这一结果支持检验局部补全，同时保留整分量零重叠、反向误报和整例 Dice。距离带由真值定义，只用于评估。预测时可用的线索是图像、特征与模型输出。[本地逐例分层](train-stats/tumor_boundary_gap.json)

### 1. Bae 等，Relaxed Recursive Transformers，ICLR 2025

将已预训练的 18 层 Gemma 转为 9 个不同层，按原顺序整组调用两遍（Cycle）。硬共享的 Stepwise 从原网络两端及中间等距选层，Average 对各调用位置对应的原始权重取均值，Lower 取原始前半层。表 F.1 中，同样追加 15B token 后，Gemma 的平均少样本准确率为 Stepwise **51.7%**、Average **46.7%**、完整非共享网络 **60.1%**。同参数量的浅层非共享模型为 38.2%，该对照从随机权重训练，初始化优势也计入差距。加入每次调用独有的 LoRA 时，作者以共享均值加各原层残差的截断 SVD 初始化。此时 Average 更好，Stepwise 加适配器有时反而退化。对 Primus，纯共享和带适配器是不同实验。作者后续工程的 `selection_initialize` 和 `average_initialize` 可核查硬共享转换，原论文的 SVD 公式见 §2.3。[方法与表 F.1](https://arxiv.org/html/2410.20672v3#A6) · [LoRA 初始化与消融](https://arxiv.org/html/2410.20672v3#S2.SS3) · [作者后续实现](https://github.com/raymin0223/mixture_of_recursions/blob/main/model/sharing_strategy/llama.py)

### 2. Bae 等，Mixture-of-Recursions，NeurIPS 2025

Middle-Cycle 保留独立的首尾层，中间一组层按顺序循环。Sequence 则连续重复同一层后再进入下一层。附录 E 表 8 同列完整非共享、浅层非共享与共享模型。在 360M、两次循环时，验证 NLL 分别为完整非共享 **2.8471**、Cycle **2.8487**、Middle-Cycle **2.8295**、Sequence **2.9467**。135M 两次循环时 Cycle **3.0071** 又优于 Middle-Cycle **3.0330**。这组拓扑消融从头训练 10B token，保留首尾也增加独立参数。它提供能用于 Primus 的分组对照，未验证复用预训练医学影像权重后的排序。作者代码对 Middle-Cycle 的 Stepwise 初始化在原中间层区间等距取索引，并单独控制是否共享归一化权重。[分组和表 8](https://arxiv.org/html/2507.10524v2#A5) · [共享参数的实现](https://github.com/raymin0223/mixture_of_recursions/blob/main/model/sharing_strategy/llama.py)

### 3. Zhang 等，MiniViT，CVPR 2022

每组相邻视觉 Transformer 层共享注意力及前馈权重，保留逐层 LayerNorm，再考察逐层变换与预训练教师蒸馏。ImageNet 表 1 的 Swin-T 从 28M 非共享模型的 **81.2%** Top-1 降至 12M 纯共享的 **79.0%**，加蒸馏为 **79.8%**，加变换为 **79.2%**，两者并用为 **81.4%**。论文在 ImageNet-1K 从头训练学生。对 Primus，如同时引入蒸馏和共享，非共享学生也需使用相同教师与监督，才能区分改进来源。这项分类结果没有测量肿瘤边界。[论文 §3.4–4.2、表 1](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhang_MiniViT_Compressing_Vision_Transformers_With_Weight_Multiplexing_CVPR_2022_paper.pdf#page=5) · [微软官方实现](https://github.com/microsoft/Cream/tree/main/MiniViT)

### 4. Kirillov 等，PointRend，CVPR 2020

固定分割骨干的架构，推理时逐级上采样粗预测，按输出不确定性选点，结合高分辨率特征和粗预测重估这些点的类别。Cityscapes 上，SemanticFPN 加该头后，8 像素边界带 mIoU 从 **47.0% 升至 48.6%**，整图从 **77.7% 升至 78.6%**。这是可与全局共享编码器比较的局部细化机制。KiTS23 的三个区域是嵌套的二值输出，原作互斥类别前两名分数差不能直接作为三域不确定性。可分别观察它能否补回已勾出肿瘤的邻近漏分，以及是否沿肾实质边缘扩大误报。置信度高的整灶漏检可能得不到采样。[论文](https://openaccess.thecvf.com/content_CVPR_2020/html/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.html) · [边界对照，补充表 1](https://openaccess.thecvf.com/content_CVPR_2020/supplemental/Kirillov_PointRend_Image_Segmentation_CVPR_2020_supplemental.pdf#page=1) · [作者的语义分割实现](https://github.com/facebookresearch/detectron2/blob/main/projects/PointRend/point_rend/semantic_seg.py)

### 5. Uhm 等，KiTS23 多尺度预测的自动局部修正，MICCAI KiTS 2023

在作者的 98 例验证集，完整方法的肿瘤 Dice 为 **82.6%**，三区域均值为 **88.7%**。表 1 的级联基线分别为 **80.4%**、**88.0%**。完整提交需运行两个低分辨率和一个全分辨率 3D U-Net，并对两组跨尺度预测分别修正、再合并。论文未报告每例耗时，也未单独消融形态修正。算法使用两尺度病灶连通域的空间重叠、肿块标签和局部凸包作先验。实现优先配对 Dice 超过 0.3 的肿瘤分量。整例无肿瘤候选时会把已有肿块作为肿瘤，因此有机会挽回误分为囊肿的病灶，也可能误报真囊肿。推理只读预测标签，两个尺度都把病灶判为肾实质且附近无肿块候选时，缺少可供恢复的病灶线索。该研究没有报告本项目的 1.15–5 mm 漏分贡献，验证病例与本折的身份对应也未核实。[原论文 §2.3、表 1](https://arxiv.org/pdf/2312.05528#page=4) · [作者的肿瘤修正规则](https://github.com/khuhm/KiTS23-2nd-place/blob/main/nnunetv2/custom/post_process_tumor.py#L355-L425) · [三网推理与融合命令](https://github.com/khuhm/KiTS23-2nd-place/blob/main/README.md)

同一输入下，若 Primus 仍执行 16 次同宽度 Transformer 块调用，权重共享减少独立参数量，每裁块的主要矩阵乘法量保持不变。比较时分别记录实际块调用数、独立参数量和墙钟成本。观察到的近边界 FN 变化需与单例等权的肿瘤 Dice 和误报变化一起解释。[本机 Primus 的参数与计算量](model_cost.md)

## 文献与本项目假设的对应关系

| 本项目问题 | 文献提供的依据 | 本地假设和必要对照 | 观测与否证 |
|---|---|---|---|
| 部分已覆盖的肿瘤仍有邻近肾实质的漏分 | Bae 等的 RRT 比较等距取层与平均初始化，MoR 比较循环分组。MiniViT 的纯共享降低过视觉分类准确率 | H1 复用预训练末段两个块。原 16 层控制总调用数，同初值独立臂控制初值，浅层控制参数量 | 比较 98 例三区域 Dice 与中间距离带的肿瘤→肾实质漏分贡献。两者均无改善时停止 H1。完整三种子门槛见[分割协议](loop_protocol.md) |
| 硬共享改变原预训练表示，可能抹去不同深度的变换 | RRT 式 4–5 用逐次调用的低秩矩阵逼近各原层相对公共均值的残差 | 检验均值加 rank-16 残差能否在保留参数节省的同时更接近原预训练编码器。比较原编码器、H1 硬共享、仅均值、均值加残差 | 在三个固定训练裁块上，末端特征相对 L2 的均值须相对 H1 至少降低 20%，至少两例改善，参数节省至少 10% 才入选。[初始化筛选协议](relaxed-init/protocol.md) |
| 灶内已有命中时，重复表征更新能否补回边界 | PointRend 用图像细节与输出不确定性重估像素，其边界带收益支持把局部误差单独测量 | 在与 H1 相同的已训练模型中读出第 14、16 次编码结果，并对原模型作相同的截断对照，以区分普通深度效应。独立的 PointRend 头属于另一种机制 | 四个固定训练窗分别测漏分与反向误报、精确率与召回率。只有整卷配对指标参与模型选择。[解释性读出协议](pass-depth/README.md) |
| 如何保留全部预训练层的原始输出，同时允许模型学习再应用一次末段 | ReZero 用零初始化残差门控制新增变换强度，Net2Net 研究初始函数保持的网络扩展 | H2 保留原 16 个块，额外复用末两块并从零学习标量门，设置同初值、同 18 次调用的独立对照。四窗的固定门值探针提示漏分与误报可能同时变化 | H1 停止且预算能覆盖两个短训臂时才进入 GPU 试验。门控共享须同时优于原基线和 18 次调用的独立臂，且目标漏分下降。[备用训练与停止规则](gated-pass/training_protocol.md) · [ReZero 原文](https://proceedings.mlr.press/v161/bachlechner21a.html) · [Net2Net 原文](https://research.google/pubs/net2net-accelerating-learning-via-knowledge-transfer/) |

## 种子 17 的短训优势能否延续

在相同的 98 例上，共享模型相对原基线的三区域平均 Dice 差由第 15 轮的 +0.647 变为第 150 轮的 −0.245 个百分点，肿瘤 Dice 差由 +7.327 变为 −0.173 个百分点。与同初值、同调用数的独立臂相比，第 150 轮共享臂的三区域均值低 0.394 个百分点，目标距离带漏分贡献高 0.1925 个百分点。两项差值的病例配对 95% 区间分别为 [−1.323, +0.467] 和 [−0.626, +1.012] 个百分点。这个种子的短训排序到末轮发生了反转。独立副本能分别学习是一个可能解释，但这两组区间也容许相反方向的差异。H1 的稳定性仍由预登记的三种子对照判定。[15 轮配对](loop-pilot-s17.json) · [150 轮对冻结基线](loop-audit/full-s17-vs-baseline.json) · [150 轮对同初值独立臂](loop-audit/full-s17-vs-untied.json)

Lan 等在 ALBERT-base 固定深度、词嵌入宽度 128、预训练 125,000 步的消融中得到五项语言任务的开发集平均分。各层独立为 **81.6**，仅共享注意力为 **81.7**，仅共享前馈网络为 **80.2**，两者均共享为 **80.1**。作者的完整共享实现以同一参数组执行多次注意力和前馈计算。这项结果表明，选择共享哪一部分会影响参数压缩的代价。Primus 只在末段共享两个完整块，已有对照把注意力和前馈参数一起共享或解开，单凭这些结果无法定位差异来自哪个子层。[ALBERT §4.1、§4.5 表 4](https://arxiv.org/pdf/1909.11942v6#page=7) · [作者的分组实现](https://github.com/google-research/albert/blob/master/modeling.py#L1013-L1034)

Dong 与 Yang 在 NAS-Bench-201 测量卷积架构的早期 CIFAR-10 验证准确率与完整训练验证准确率的相关系数。同样读取第 12 轮，采用 200 轮余弦退火曲线时相关系数为 **0.7520**，将退火周期设为 12 轮时为 **0.9110**。可见同样的短训轮数，在不同学习率进程中提供的选型信息不同。Primus 的 15 轮预实验保留 150 轮计划的初始升温段，记录各臂在这一阶段达到的分割水平。长期收益须用末轮整卷分割直接测量。该分类基准的相关系数只适用于其搜索空间。[NAS-Bench-201 附录 A、表 6](https://arxiv.org/pdf/2001.00326v2#page=13) · [作者的逐轮结果接口](https://github.com/D-X-Y/NAS-Bench-201/blob/master/nas_201_api/api_201.py)
