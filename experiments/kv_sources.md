# 中段循环能否跨深度复用 K/V

MoR–Swin 给出了与本项目最接近的视觉消融。它在同一张图上多次更新空间 token，比较每轮重新投影 K/V 和后续轮次读取首轮 K/V 两种做法。作者在 ImageNet-1K 报告了显存与分类准确率的取舍。KiTS23 的 3D 肿瘤分割仍需本地测量。[MoR–Swin §2.5、表 5](https://www.mdpi.com/2313-433X/12/8/377)

| 研究 | 实际复用的内容与对照结果 |
|---|---|
| MoR–Swin，双向二维窗口注意力 | MoR–Swin-B 表 5 的三组 Top-1 分别为无缓存 83.0%、每轮用更新特征重算 Q/K/V 并只保留活跃 token 83.0%、再启用首轮 K/V 复用 82.7%。在 512²、FP16、batch 64 的峰值显存测量中，后两组相对同一无缓存对照约下降 25% 和 40%。其 ADE20K 主结果使用逐轮重算，未提供冻结首轮 K/V 的分割 mIoU 对照。表 7 又列出从默认配置移除 selective KV 的一行，与 §2.5 定义的默认关闭状态难以对应。这里仅采用表 5 明确列出的配置；作者提供补充实验和伪代码，论文未列公开代码仓库。[原文表 4、5、7](https://www.mdpi.com/2313-433X/12/8/377) · [作者补充材料](https://www.mdpi.com/article/10.3390/jimaging12080377/s1) |
| Mixture-of-Recursions，因果语言模型 | *Recursion-wise caching* 在各深度分别存储到达该深度的 token 的新 K/V。*Recursive KV sharing* 则给后续轮次提供首轮所有 token 在对应物理层的 K/V。专家选择路由在固定训练 token 数下因共享而掉分，token 选择路由能从额外上下文获益。作者实现基于 LlamaForCausalLM，共享路径先对共享缓存计算，再掩出本轮参与的输出。[原文 §2.2.2、§4.3](https://arxiv.org/html/2507.10524v3#S4.SS3) · [作者实现说明](https://github.com/raymin0223/mixture_of_recursions#-mor-architecture) · [作者的路由源码](https://github.com/raymin0223/mixture_of_recursions/blob/main/model/mor_model/expert_choice_router.py) |
| Cross-Layer Attention，因果语言模型 | CLA2 由一对相邻层中的第一层投影 K/V，第二层用自己的 Q 读取它们，解码器只需保存一份历史前缀 K/V，每 token 的缓存可再减半。作者将预训练 MQA 转为 CLA2 后又训练 210 亿 token；1B 模型 WikiText 困惑度仍由 18.64 升至 19.71。[NeurIPS 论文 §2、§4、表 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9e23d020c18e4c40d81c6a0fc7a46f68-Paper-Conference.pdf) |
| KV Replay，循环语言模型预印本 | 24 个物理层循环六次，每三轮共用一组 K/V。只在推理时启用该策略，GSM8K Pass@8 为 4.6%；训练时也按相同规则共享后为 9.2%。每种配置仅一个训练种子，且绝对分数很低。作者区分了可精确计算的历史缓存字节数与实测整卡峰值，后者还包含权重、临时激活和分配器开销。[原文表 3、4](https://arxiv.org/html/2611.19446v1#S5) |
| 从预训练骨干改造的循环视觉语言模型 | 在自回归语言骨干的循环段内，训练时逐轮重算、仅共享 K、同时共享 K/V 的九项任务均分依次为 55.75、55.02、52.81。三组每 token 缓存相对基础模型分别为 2.55、1.64、0.727 倍。该表比较单个种子在视觉问答等任务的结果，提供了独立检验 K 与 V 的理由。[原文附录 A.3 表 8](https://arxiv.org/html/2610.22075v1#A1.SS3) |

**对 Primus 的可测预测。** 固定中段共享权重、同一批训练裁块与解码头，在 A、B 第二次出现时仍从当前特征计算 Q。预测「只复用各自首轮 K、重算 V」相对原模型的最终分割 logits 误差，小于「同时复用各自首轮 K/V」。以每窗相对 L2 误差的等权均值比较，两者持平或顺序反转即可推翻。Primus 每窗一次性处理全部空间 token；两种改法均保留 QKᵀ 和注意力加权 V 的运算，同时须把首轮激活保留到第二轮。吞吐和峰值显存须在相同窗、batch 与精度下实测，语言模型的每 token 缓存比例只适用于其前缀解码设计。[现有中段布局](middle_protocol.md) · [双向视觉消融](https://www.mdpi.com/2313-433X/12/8/377) · [仅共享 K 的消融](https://arxiv.org/html/2610.22075v1#A1.SS3)
