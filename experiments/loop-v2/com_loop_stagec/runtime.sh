#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd /home/root123/ddw/primus-baseline/experiments/loop-v2/com_loop_stagec
export OUT=/data2/primus-baseline/loop-v2/nnunet_stagec
export TMPDIR=$OUT/tmp TMP=$OUT/tmp TEMP=$OUT/tmp TORCHINDUCTOR_CACHE_DIR=$OUT/inductor TRITON_CACHE_DIR=$OUT/triton HF_HOME=$OUT/hf XDG_CACHE_HOME=$OUT/cache HOME=$OUT/home TORCH_HOME=$OUT/cache/torch CUDA_CACHE_PATH=$OUT/cache/cuda MPLCONFIGDIR=$OUT/cache/mpl NUMBA_CACHE_DIR=$OUT/cache/numba
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=17 HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
export PY=/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python
export COM_UUID=GPU-6ef3e516-41be-9607-5a42-2f987784592a
export ROOT=/home/root123/ddw/primus-baseline
export PATH="$ROOT/.conda/envs/primus/bin:$PATH"
export PYTHONPATH="$PWD:$ROOT:$ROOT/experiments/loop-v2/com_loop:$ROOT/trainers"
export PRIMUS_DATA_ROOT="$OUT" PRIMUS_SEED=17 PRIMUS_NUM_GPUS=1
export nnUNet_raw="$OUT/nnUNet_raw" nnUNet_preprocessed="$OUT/nnUNet_preprocessed" nnUNet_results="$OUT/nnUNet_results"
export nnUNet_extTrainer="$ROOT/trainers" nnUNet_n_proc_DA=12 nnUNet_def_n_proc=2 nnUNet_compile=true
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=8
unset PRIMUS_DEFER_VALIDATION
