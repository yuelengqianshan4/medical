# KiTS23 fold 0 基线的论文与实现依据

COLIPRI v3 表 D.3 中，CRM 初始化的 Primus-M 微调 37,500 步后，KiTS23 第 0 折的前景平均 Dice 为 **85.77%**。本机首次完整运行在公开训练集的 98 例验证病例上得到 **87.30%** 的三区域平均 Dice，比论文值高 1.53 个百分点。相同预测的三个独立标签平均 Dice 为 **66.90%**，其中囊肿为 23.68%。[论文表 D.3](https://arxiv.org/html/2510.15042v3#A4.T3) · [本机首次完整验证结果](/data2/primus-baseline/nnUNet_results/Dataset220_KiTS2023/COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres/fold_0/validation/dice.json)

| KiTS23 论文配置 | 更新次数 | fold 0 Dice | 五折平均 Dice |
| --- | ---: | ---: | ---: |
| Primus-M，MAE 初始化 | 37,500 | 85.03% | 85.34% |
| Primus-M，COLIPRI-CM 初始化 | 37,500 | 85.69% | 86.03% |
| Primus-M，COLIPRI-CRM 初始化 | 37,500 | 85.77% | 85.79% |
| Primus-M，COLIPRI-CRM 初始化 | 250,000 | 88.65% | 87.68% |

作者采用同一 CRM 架构加长微调，在 fold 0 提高了 2.88 个百分点。后续实验需保留训练计算量相当的对照，才能判断参数共享或迭代本身的贡献。五折间的差异包含病例构成变化，训练种子的影响应在固定病例划分上单独估计。[COLIPRI v3，§4.2、§5.5、表 D.3](https://arxiv.org/html/2510.15042v3#A4.T3)

## 训练设置

| 项目 | 本机设置及依据 |
| --- | --- |
| 架构与初始化 | PrimusV1-M，16 层、12 头、宽度 864、8³ token、3D 旋转位置编码。训练器对 `image_encoder.backbone.` 的键和形状逐项核对并载入权重，为三个分割区域初始化输出投影。CRM 的预训练结合图文对比、报告生成和掩码自编码。[Primus 原论文](https://arxiv.org/abs/2503.01835v1) · [Primus 作者实现说明](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/primus.md) · [微软公开权重](https://huggingface.co/microsoft/colipri) · [本地训练器](trainers/colipri_trainer.py) |
| 输入 | 按 COLIPRI 附录 C.6 重采样至 1 mm 等方，使用 nnU-Net 的前景强度百分位截断与标准化。首次训练 plans 的截断范围为 −58 至 302 HU，均值 103.136 HU，标准差 73.343 HU。160³ crop 采纳了同架构 OpenMind 模型推荐的下游设置。[论文附录 C.6](https://arxiv.org/html/2510.15042v3#A3.SS6) · [OpenMind 适配计划](https://huggingface.co/MIC-DKFZ/PrimusM-OpenMind-MAE/blob/main/adaptation_plan.json) · [本地 plans](/data2/primus-baseline/nnUNet_results/Dataset220_KiTS2023/COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres/plans.json) |
| 微调 | 论文短程为 150 个 pseudoepoch，每轮 250 步、峰值学习率 0.0001。本地沿用 nnU-Net 的预训练微调器，全局 batch 为 2，AdamW 的 betas 为 (0.9, 0.98)，weight decay 为 0.05。前 15 轮线性预热，随后作多项式衰减。[论文 §4.2](https://arxiv.org/html/2510.15042v3#S4.SS2) · [固定版本的微调器](https://github.com/MIC-DKFZ/nnUNet/blob/9920db74331c3a8a6813357c9ba4fde5e5104998/nnunetv2/training/nnUNetTrainer/pretraining/pretrainedTrainer.py) |
| 数据与版本 | KiTS23 将 489 例分配至公开训练集，另留 110 例挑战测试。本地由排序后的 489 个病例名生成五折，划分种子 12345，第 0 折为 391 例训练、98 例验证。数据与权重的仓库版本在 `prepare.py` 固定，nnU-Net 版本在 `setup_env.sh` 固定。[挑战数据说明](https://kits-challenge.org/kits23/) · [数据准备](prepare.py) · [依赖版本](setup_env.sh) |

## 评价协议与误差解释

nnU-Net 的 Dataset220 将肾脏及肿块定义为标签 {1,2,3}，肿块定义为 {2,3}，肿瘤定义为 {2}。恢复互斥标签时按 1、3、2 的顺序覆盖。本地用最终检查点滑窗预测，对每个区域先按病例平均 Dice，再等权平均三个区域。双方均空时，该病例在这个区域的平均值中排除。另报肾、肿瘤、囊肿三个独立标签的 Dice。[Dataset220 转换器](https://github.com/MIC-DKFZ/nnUNet/blob/9920db74331c3a8a6813357c9ba4fde5e5104998/nnunetv2/dataset_conversion/Dataset220_KiTS2023.py) · [固定版本的评分实现](https://github.com/MIC-DKFZ/nnUNet/blob/9920db74331c3a8a6813357c9ba4fde5e5104998/nnunetv2/evaluation/evaluate_predictions.py) · [本地评估入口](run.py)

KiTS23 挑战也使用这三个区域，同时计算体积 Dice 与表面 Dice。两掩码均空计 1，仅一方为空计 0。表面容差依次约为 1.033、1.133、1.150 mm。每个区域先按病例平均，再对三区域等权平均。各队分别按体积 Dice 和表面 Dice 排名，两个名次的均值决定总排名，同分以肿瘤区域的平均体积 Dice 决胜。本机 87.30% 对应公开开发集 fold 0 上的体积 Dice。[官方评分实现](https://github.com/neheller/kits23/blob/c1088353084c17b8882a11db71429e7c022b7785/kits23/evaluation/metrics.py) · [标签及表面容差](https://github.com/neheller/kits23/blob/c1088353084c17b8882a11db71429e7c022b7785/kits23/configuration/labels.py) · [官方排名实现](https://github.com/neheller/kits23/blob/c1088353084c17b8882a11db71429e7c022b7785/kits23/evaluation/ranking.py)

彭思达建议通过分析失败原因并写实验记录来训练科研能力。本项目中，肿块区域合并了肿瘤与囊肿，二者之间的误判可以保持肿块 Dice 不变。由此应在有囊肿和无囊肿病例上分别统计漏检、误检与两类互判，再判断哪种误差值得干预。单个汇总值不足以挑选改造机制。[科研经验](https://github.com/pengsida/learning_research/blob/master/getting_advanced_in_research.md) · [本机逐标签评估](/data2/primus-baseline/nnUNet_results/Dataset220_KiTS2023/COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres/fold_0/validation/summary_labels.json)

## 最终独立测试协议

KiTS23 官方将 599 例分为 489 例公开训练和 110 例独立测试。官网下载脚本只遍历训练病例，本项目的 `run.sh predict` 也只读取公开集 fold 0 的 98 例验证病例。三种子稳定性、误差分析与后续选型均属开发验证。[挑战数据与赛程](https://kits-challenge.org/kits23/) · [官方下载器](https://github.com/neheller/kits23/blob/c1088353084c17b8882a11db71429e7c022b7785/kits23/download.py) · [本地验证预测入口](run.py)

2023 年测试影像通过限时链接发给参赛队，收件窗口是 7 月 21 至 28 日。组织者 Nicholas Heller 于 2024 年 5 月说明，测试标签保密，赛后可按团队个案提供测试影像作推理，并由组织者评分。官方论坛给出的历史联络邮箱为 `helle246@umn.edu`。截至 2026 年 12 月 2 日，该地址的可用性、常设测试影像下载及新的自动评分入口均待确认。[组织者的个案评估说明，2024-05-16](https://github.com/neheller/kits23/issues/18) · [官方论坛的联络说明及后续反馈](https://discourse.kits-challenge.org/t/how-to-obtain-test-data-in-the-kits23-dataset/506)

三种子验证用于选择方法。各方法的单模型代表固定为种子 17、fold 0、第 150 轮的 `checkpoint_final.safetensors`。待组织者确认可受理的模型数和交付方式后，按约定评估锁定模型。每例输入一幅三维增强 CT，交付一幅与原影像同名、同形状和同仿射矩阵的 `.nii.gz`，整数标签为 0 背景、1 肾、2 肿瘤、3 囊肿。官方检查器读取原始影像目录，逐例核对同名输出。仿射矩阵逐项绝对差之和须不超过 0.001。2023 年的历史交付物是仅含这些掩码的 tar 包。[代表权重约定](RESEARCH.md) · [官方预测交付说明](https://kits-challenge.org/kits23/) · [官方格式检查器](https://github.com/neheller/kits23/blob/c1088353084c17b8882a11db71429e7c022b7785/kits23/check_submission_folder.py)

独立目录推理使用已安装的 `nnUNetv2_predict_from_modelfolder` 入口。以精度选择最终模型。半参数模型短训止步时，`experiments/loop-half-pilot.json` 锁定冻结基线的种子 17，并单列受参数上限约束的短训权重与验证表现。若进入完整训练，`experiments/loop-full-half.json` 记录三种子比较和入选权重。取得组织者授权影像后，在仓库根目录用 Bash 执行下例。`RAW_CT` 为原名 `病例号.nii.gz` 的单通道 CT 目录，`MASK_DIR` 为本次专用的新输出目录，`GPU_ID` 为可用 GPU 的 UUID 或编号。临时软链接只补上输入通道号，输出自动恢复原名。

```bash
(
    set -eu
    shopt -s failglob
    raw=$(realpath "${RAW_CT:?}")
    channels=$(mktemp -d)
    trap 'rm -rf -- "$channels"' EXIT
    for ct in "$raw"/*.nii.gz; do
        name=${ct##*/}
        ln -s "$ct" "$channels/${name%.nii.gz}_0000.nii.gz"
    done
    selection=experiments/loop-half-pilot.json
    if [[ -s experiments/loop-full-half.json ]]; then
        selection=experiments/loop-full-half.json
    fi
    model=$(.conda/envs/primus/bin/python -B experiments/loop-audit/raw_inference.py \
        --selection-file "$selection" --print-model)
    export CUDA_VISIBLE_DEVICES="${GPU_ID:?}" nnUNet_extTrainer="$PWD/trainers" nnUNet_compile=true
    export PYTHONPATH="$PWD/trainers${PYTHONPATH:+:$PYTHONPATH}"
    .conda/envs/primus/bin/python -c '
from torch.backends import cudnn
from nnunetv2.inference.predict_from_raw_data import predict_entry_point_modelfolder
cudnn.benchmark = True
cudnn.deterministic = False
predict_entry_point_modelfolder()
' -m "$model" -f 0 -chk checkpoint_final.safetensors -step_size 0.5 \
      -device cuda -i "$channels" -o "${MASK_DIR:?}"
)
```

该入口默认尝试五折，命令显式选 fold 0，由归档计划读取 391 例训练集的 CT 统计，保留 160³ 滑窗、高斯加权、三轴镜像共八种视图及标签覆盖顺序 1、3、2。预测在单卡逐视图运行。独立入口需显式打开编译，命令也沿用训练内验证的 cuDNN 搜索设置。程序按 checkpoint 内的训练器名从 `trainers/` 重建网络，再严格载入微调末轮权重。Loop 的共享结构由其构建方法恢复，训练时的 COLIPRI 主干迁移无需重做。正式种子 17 的冻结基线、共享、同初值独立三份 150 轮末轮权重均由官方预测器在 CPU 上严格载入，三者均使用 fold 0 和相同镜像轴。[固定版推理入口](https://github.com/MIC-DKFZ/nnUNet/blob/9920db74331c3a8a6813357c9ba4fde5e5104998/nnunetv2/inference/predict_from_raw_data.py) · [Loop 架构及训练专用迁移](trainers/loop_trainer.py) · [真实基线配置与权重](experiments/train-stats/provenance/freeze.json)

两例公开验证影像已从原始 CT 经官方预测预处理器重新生成输入，未提供分割。与折内归一化训练时的归档逐块比较，`case_00009` 的 39,592,476 个和 `case_00180` 的 59,036,451 个 FP32 体素逐位相同。两例的体素间距、裁剪前后形状、裁剪框与原始及重定向仿射矩阵也相同。测量覆盖这两例的网络输入及还原所需的几何信息。[复算命令与两例实测](experiments/loop-audit/raw_preprocessing.json)

从原始公开验证 CT 到最终掩码也做了端到端复验。选择窗口数最少的验证病例中编号最小的 `case_00010`，冻结和共享两份种子 17 末轮权重分别通过官方目录推理入口完成 16 个窗口、每窗 8 个镜像前向。CPU 使用 FP32 网络前向，上游滑窗累加沿用 FP16，每项限制四核。两臂导出与原 CT 相同的 50 × 512 × 512 网格与仿射矩阵。在全部 13,107,200 个体素上，相对各自实验中的 CUDA 掩码，冻结基线有 10 个标签不同，肿瘤体素完全相同；共享臂有 7 个不同，其中肿瘤标签增加和减少各 1 个体素。CPU 墙钟分别为 2,115.57 和 2,115.08 秒。该例用于复验公开验证输入和文件导出，最终入选模型另以 CUDA 路径复查。[基线命令、掩码与逐标签比较](/data2/primus-baseline/loop/raw-baseline-s17-cpu/result.json) · [共享臂端到端结果](/data2/primus-baseline/loop/raw-shared-s17-cpu/result.json) · [复算代码](experiments/loop-audit/raw_inference.py)

最终报告记录组织者实际返回的病例数、各区域与总体体积 Dice 和表面 Dice，以及评分来源。盲评不可用时，结果记为“独立测试未评估”。历史挑战另要求外部预训练权重在 2023 年 4 月 14 日前已公开，本项目使用的 COLIPRI 权重晚于该截止日。若取得组织者评分，结果应标为赛后研究盲评；历史榜单只用于说明当年比赛结果。[原赛事权重使用规则](https://kits-challenge.org/kits23/) · [本项目权重来源](experiments/train-stats/provenance/record.json)

## 局限

作者报告前景平均 Dice，表 D.3 未列出逐例编号、逐区域分数、空掩码计分或训练种子。160³ crop 的依据来自同架构适配计划。因此该对照能检验复现的性能量级，独立复算作者每个病例的分数仍缺少材料。首次运行与论文间的 1.53 个百分点也混合了抽样与实现差异。按论文方法，前景强度统计来自整个公开开发集，解释折内验证结果时应保留这一条件。[论文 §4.2、附录 C.6、表 D.3](https://arxiv.org/html/2510.15042v3#A3.SS6)

COLIPRI 的预训练影像来自 CT-RATE 和 NLST 两个胸部 CT 队列。作者对两库的每次采集各选一个重建版本，并按受试者划分 CT-RATE。表 D.5 只对 CT-RATE 测试集中用来检索影像的报告去重。KiTS23 的 489 个公开病例来自 M Health Fairview 在 2010 至 2022 年间治疗的疑似肾恶性肿瘤患者。上述资料均未报告预训练队列与 KiTS23 的逐患者匹配结果或可供交叉核对的清单。因此，公开证据既未确认患者重叠，也不足以排除重叠。[COLIPRI 附录 A.1](https://arxiv.org/html/2510.15042v3#A1.SS1) · [表 D.5](https://arxiv.org/html/2510.15042v3#A4.T5) · [微软模型卡](https://huggingface.co/microsoft/colipri/blob/a345d50400952ece0c15839a784cc2d3f0696a9c/model_card.md) · [KiTS23 官方队列说明](https://kits-challenge.org/kits23/)
