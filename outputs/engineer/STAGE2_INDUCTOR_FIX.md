# Stage-2 S1 / S1c Inductor 排障记录

**补丁已应用于 A6000s。** 已通过 SSH 直接读取 S1、S1c 的故障日志，并在服务器的 primus 环境中核对 Inductor 源码。两臂都在学生损失反传、首次编译反向图时进入同一条融合断言。本次只做代码排障和 CPU 验证，GPU 训练启动数为 0。

## 断言与归因

| 臂 | A6000s 原始日志（相对 `/data2/primus-baseline/loop-v2/stage2/`） | 故障时已有记录 |
|---|---|---|
| S1 | `S1/train.log` | 监督训练，84.622 秒后失败。未写入第一次参数更新后的 `compile_after_first_step`。训练使用共享叶参数的 `1/r` hook。 |
| S1c | `S1c/align.log` | 无标签对齐，126.524 秒后失败。L8/L10/L16 的第 0 步探针均已落盘，最后记录的 `optimizer_step=0`。对齐模型未安装梯度缩放 hook。 |

完整 traceback 的上层调用分别为 S1 的 `e1_train.py:438`（修复前行号，`loss.backward()`）和 S1c 的 `e1_align.py:169`（`(loss / 2).backward()`）。两者均进入 AOTAutograd 的 `_backward_impl`，继而进入 `torch/_inductor/compile_fx.py:2396` 的 `compile_fx_backward`。日志第 96–99 行给出了以下断言。此前同步的两份运行记录也保留了相同的最后 3,200 字节。[S1 运行记录](STAGE2_S1.json) · [S1c 运行记录](STAGE2_S1c.json)

```text
torch/_inductor/graph.py:2348             Scheduler(self.operations)
torch/_inductor/scheduler.py:4152        fuse_nodes_once → get_possible_fusions
torch/_inductor/scheduler.py:4268        check_all_pairs → can_fuse
torch/_inductor/scheduler.py:4957        node1.can_fuse_with(node2)
torch/_inductor/scheduler.py:2135        self.sub_node_can_fuse(self.node2, other, (self.node1,))
torch/_inductor/scheduler.py:2098        assert not isinstance(node1, FusedMixOrderReductions)
torch._inductor.exc.InductorError: AssertionError:
```

**确切触发条件**是调度器检查候选融合对时，把一个已经是 `FusedMixOrderReductions` 的节点作为 `sub_node_can_fuse` 的第一个参数。该函数断言此位置不能接收这种类型。S1c 的对齐路径说明触发同一断言无需 `1/r` hook。完整日志能定位学生反向图及具体调度器断言，但没有记录融合对的 FX 节点名，未能归因到唯一的模型算子。远端已安装的调度器在 `scheduler.py:237` 检查 `config.triton.mix_order_reduction`，实测该键在作用域外、内、退出后依次为 `True → False → True`。同函数还要求两个候选节点都位于 GPU，CPU 验证可检验梯度与模型行为，无法复现这一 Triton 融合断言。

## 补丁与修改文件

[统一补丁](STAGE2_INDUCTOR_FIX.patch) 相对远端 `experiments/loop-v2/stage2/`，修补前远端 `e1_train.py` 与本地底稿逐字节匹配（SHA-256 前缀 `15d8e17ad50f`）。已在远端检查正向应用、应用补丁并检查反向 diff；修补后该文件 SHA-256 前缀为 `932bf3063064`。

| 补丁目标 | 改动 |
|---|---|
| `e1_train.py` | 在共享的 `arm_job` 内，仅为 `(S1, train)` 和 `(S1c, align)` 临时关闭 Inductor 的混合顺序归约融合。按已安装版本查找具体配置键，退出阶段时恢复配置。设置随该阶段生效，覆盖延迟编译的反向图。 |
| `e1_retry_inductor.py`（新增） | 为这两个已知失败事件提供补跑入口。核对原始事件 ID 和已用时，在同级 `stage2-inductor-retry/` 单独保存日志、账本与模型，使用原 GPU 锁、样本流凭据和 watchdog。原 3,150 秒限额扣除失败尝试后，S1 可用 3,065.378 秒，S1c 可用 3,023.476 秒。 |

同目录还同步了补丁文件 `STAGE2_INDUCTOR_FIX.patch` 和 CPU 验证脚本 `STAGE2_INDUCTOR_SMOKE.py`。

修复只改变内核融合选择。损失、模型前向、共享参数的访问次数与梯度缩放公式均沿用原实现。生产入口仍使用原有 `torch.compile`、BF16 和 Flash Attention。不同融合方式可能产生浮点舍入差异。

## CPU 单步验证

验证在 A6000s 的现有 primus 环境中运行，PyTorch 2.10.0+cu128，FP32，`CUDA_VISIBLE_DEVICES=''`，可见 CUDA 设备数为 0。使用远端 Stage-2 `Elastic`、Stage-1 `PhaseODE` 的 L16 循环、逻辑 LayerNorm、桥接和实际 hook 实现。合成 CT 为 `1×1×2×2×2`，替代原生块的宽度为 8。S1 走 `forward_joint`、简化分割损失和池化锚定；S1c 走真实 `AlignObjective` 和合成教师目标。每臂从相同参数和输入各运行一次 eager 和 CPU Inductor 前反向，按名称核对参数梯度，并检查每个共享块有非零梯度。[CPU smoke 脚本](STAGE2_INDUCTOR_SMOKE.py)

| A6000s CPU | eager loss | 应用补丁后的 CPU Inductor loss | 梯度张量数 | 梯度最大绝对差 |
|---|---:|---:|---:|---:|
| S1 | 0.954498351 | 0.954498351 | 72 | 1.4901 × 10⁻⁷ |
| S1c | 8.332730293 | 8.332729340 | 70 | 3.2783 × 10⁻⁷ |

两臂均通过，远端验证命令退出码为 0。梯度对照容差为 `atol=2e-5, rtol=2e-4`。本地 macOS arm64 的 PyTorch 2.15 也通过同一缩小模型验证。Blackwell/Triton 的端到端结果留待卡空闲后补跑。

在 A6000s 的仓库根目录，可单独复测 CPU：

```bash
stage=experiments/loop-v2/stage2
py="$PWD/.conda/envs/primus/bin/python"
export CUDA_VISIBLE_DEVICES='' TORCHINDUCTOR_COMPILE_THREADS=1
"$py" -Bu "$stage/STAGE2_INDUCTOR_SMOKE.py" "$stage" "$stage/../stage1" S1 train &&
"$py" -Bu "$stage/STAGE2_INDUCTOR_SMOKE.py" "$stage" "$stage/../stage1" S1c align
```

## COLIPRI tokenizer

本次在 A6000s 用只读 `find` 检查了 primus 仓库、用户 HF 与 ModelScope 缓存、`/data2/hf_cache`、权重目录、用户模型目录和项目各阶段的 HF 缓存。未找到 COLIPRI 对应的 BERT 词表或 tokenizer。命中的 tokenizer 文件来自 Qwen2-VL 和 AD-Copilot；后者配置中 `tokenizer_class=Qwen2Tokenizer`。仓库内命中 COLIPRI 名称的是分割计划和训练结果目录。全程未联网下载。[既有 E0 清点](STAGE2_E0.json)

## 卡空闲后的补跑命令

从本地工作区执行下面整段即可使用已部署的补丁重试 S1/train（卡 0）和 S1c/align（卡 1）。命令不会提交其他臂或 E2。两卡应已空闲，原 KiTS23 RAM 暂存和 Stage-1 资产应可用。若远端代码不匹配、配置键不可用或有计算进程，命令会停止。默认 `e1_matrix.py --run` 会因矩阵已收口和原失败账本拒绝派发。补丁已通过远端检查，命令经过本地语法检查和模拟账本分派。以下 GPU 补跑未执行。

```bash
ssh -T A6000s 'bash -se' <<'REMOTE'
set -euo pipefail
cd /home/root123/ddw/primus-baseline
stage=experiments/loop-v2/stage2
fix="$stage/STAGE2_INDUCTOR_FIX.patch"
git apply --reverse --check --directory="$stage" "$fix"

py="$PWD/.conda/envs/primus/bin/python"
export PATH="${py%/*}:$PATH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID PRIMUS_SEED=17
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd "$stage"
CUDA_VISIBLE_DEVICES='' "$py" -B - <<'PY'
from e1_train import compile_policy
from torch._inductor import config
with compile_policy("S1", "train"):
    [(key, value)] = [(k, v) for k, v in config.get_config_copy().items()
                      if k.rsplit(".", 1)[-1] in ("mix_order_reduction", "mix_order_reductions")]
    if value:
        raise RuntimeError(f"{key} is still enabled")
    print(f"{key}={value}")
PY
)
for gpu in 0 1; do
    active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -n "$active" ]]; then echo "GPU $gpu occupied: $active" >&2; exit 1; fi
done
CUDA_VISIBLE_DEVICES=0 "$py" -Bu "$stage/e1_retry_inductor.py" --arm S1 & s1=$!
CUDA_VISIBLE_DEVICES=1 "$py" -Bu "$stage/e1_retry_inductor.py" --arm S1c & s1c=$!
rc=0
wait "$s1" || rc=1
wait "$s1c" || rc=1
exit "$rc"
REMOTE
```

重试日志位于 `/data2/primus-baseline/loop-v2/stage2-inductor-retry/S1/train.log` 和 `S1c/align.log`（同一重试根目录）。每臂仅能创建一次该阶段日志；原实验收据和决策报告保持历史状态。
