# 保留首尾、共享中段的视觉证据

**LoopDVR 对独立末层给出了直接的检测消融。Vision-MoR 采用独立首尾。Raptor 显示，保住分类精度时，像素级分割仍可能明显退化。** 三项研究均使用二维自然图像，KiTS23 三维肾肿瘤 Dice 仍需配对验证。

| 研究 | 原论文结果 | 实现与证据范围 |
| --- | --- | --- |
| Vision-MoR，AAAI 2026 | 式 10 保留独立首尾，在中段循环并按图块路由。X-Large 的 ImageNet-1K 分类 Top-1 为 80.4%，COCO RetinaNet 检测 AP 为 39.1。 | 表 4 的标题提到实例分割，但表头和正文只给出检测指标，未单列 mask AP。作者论文与主页中未查到可核验的作者代码，也未见首尾位置的单独消融。[论文，式 10、表 4](https://ojs.aaai.org/index.php/AAAI/article/download/42471/46432) · [共同一作主页](https://dlyuangod.github.io/zhengqingyuan/) |
| LoopDVR，2026 | 附表 S3 中，末组执行两次的 12 层模型为 49.6 box AP。前五组不变、末组只执行一次的 11 层模型为 50.6。改用非均匀分组并恢复到 12 层后为 50.9。表 2 中，LoopSeg-S 与 ECInsSeg-S 的 COCO 实例 mask AP 均为 43.0，参数分别为 7.4M 和 10.3M。 | 方法以组末的预训练权重初始化共享块，另加逐层适配器并蒸馏。末层消融测的是检测 AP，实例掩码数值来自完整方法。作者提供推理、COCO 评估及权重。[论文，表 2、附表 S3](https://arxiv.org/html/2611.32067v1) · [作者代码](https://github.com/Intellindust-AI-Lab/LoopDVR) |
| Raptor，2025/2026 | 表 1 的 DINOv2 ViT-B 在 ImageNet-1K 分类上为 84.5%，两块循环学生为 81.2±0.2%。同一学生在 ADE20K 二维语义分割线性探针上从教师的 47.5 降到 39.6±0.6 mIoU，增加到四个循环块恢复至 43.6±0.1。 | 训练复现教师逐层激活轨迹，块边界由表征相似度确定。作者报告三次训练并发布训练、线性探针代码及权重。[论文，表 1](https://arxiv.org/html/2512.19941v6) · [作者代码](https://github.com/KempnerInstitute/raptor) |

**位置反例。** 语言模型 MoR 附表 10 中，135M 档、从头训练 10B tokens、两次循环时，全栈循环与独立首尾的验证 NLL 分别为 3.0071、3.0330，少样本平均准确率分别为 38.51%、37.96%。同文附表 11 的 730M 档、三次循环、同为十组独立层时，独立首尾以 26 次执行取得 2.7552 NLL，全栈循环以 30 次执行取得 2.7573。保留首尾的收益取决于规模、预算与任务。[MoR，附录 F 表 10、11](https://arxiv.org/html/2507.10524v3#A6) · [作者代码](https://github.com/raymin0223/mixture_of_recursions)

**腹部 CT 上的另一种迭代。** Yu 等在 82 例 NIH 胰腺 CT 上，用三个方向的二维网络融合预测，将上轮分割概率图作为下轮的空间先验。平均胰腺 Dice 从粗分割的 78.23% 到细化一轮的 82.73%，完整迭代达到 84.50%。这支持对同一模型比较一次和多次执行后输出的做法。Primus 中段循环传递隐藏特征，未把分割概率图送回输入，肿瘤边界是否改善须单独测量。[Yu 等，CVPR 2018，第 4.3 节](https://openaccess.thecvf.com/content_cvpr_2018/papers/Yu_Recurrent_Saliency_Transformation_CVPR_2018_paper.pdf#page=6)
