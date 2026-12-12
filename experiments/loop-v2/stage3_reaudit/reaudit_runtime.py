"""Shared paths and process setup for the A6000s post-reaudit runs."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

PROJECT = Path("/home/root123/ddw/primus-baseline")
LOOP = PROJECT / "experiments/loop-v2"
CODE = LOOP / "stage3_reaudit"
LEGACY = ITER2 = LOOP / "stage3_iter2"
DATA = Path("/data2/primus-baseline")
ROOT = DATA / "loop-v2/stage3-reaudit"
CACHE = ROOT / "cache"
GLOBAL_PAUSE = DATA / "loop-v2/locks/PAUSE_IO"
WAVE = DATA / "loop-v2/stage3-iter2/Wave3"
PYTHON = PROJECT / ".conda/envs/primus/bin/python"
CACHE_DIRS = {
    "TMPDIR":"tmp", "TMP":"tmp", "TEMP":"tmp", "TORCHINDUCTOR_CACHE_DIR":"inductor",
    "TRITON_HOME":"triton-home", "TRITON_CACHE_DIR":"triton", "CUDA_CACHE_PATH":"cuda",
    "XDG_CACHE_HOME":"xdg", "XDG_CONFIG_HOME":"xdg-config", "XDG_DATA_HOME":"xdg-data",
    "TORCH_HOME":"torch", "TORCH_EXTENSIONS_DIR":"torch-ext", "TORCH_COMPILE_DEBUG_DIR":"torch-debug",
    "MPLCONFIGDIR":"mpl", "NUMBA_CACHE_DIR":"numba", "HF_HOME":"hf", "HF_HUB_CACHE":"hf/hub",
    "CCACHE_DIR":"ccache", "PYTHONPYCACHEPREFIX":"pycache", "PRIMUS_CHECKPOINT_SPOOL":"spool",
    "WANDB_DIR":"wandb", "JOBLIB_TEMP_FOLDER":"joblib", "HF_DATASETS_CACHE":"hf/datasets",
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".partial", delete=False) as f:
            tmp = f.name
            json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)


def environment():
    if DATA.stat().st_dev == Path("/").stat().st_dev:
        raise RuntimeError("Dedicated /data2 mount is required")
    ROOT.mkdir(parents=True, exist_ok=True)
    settings = {}
    for key, rel in CACHE_DIRS.items():
        p = CACHE / rel
        p.mkdir(parents=True, exist_ok=True)
        if p.stat().st_dev != DATA.stat().st_dev or not p.resolve().is_relative_to(ROOT.resolve()):
            raise RuntimeError(f"Cache escapes the experiment data partition: {p}")
        settings[key] = str(p)
    for k in ("nnUNet_preprocessed", "nnUNet_raw"):
        settings[k] = str(DATA / k)
    settings.update(nnUNet_results=str(ROOT/"nnUNet_results"), PRIMUS_DATA_ROOT=str(DATA),
                    CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONDONTWRITEBYTECODE="1",
                    PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                    OPENBLAS_NUM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="4",
                    TORCHINDUCTOR_MIX_ORDER_REDUCTION="0", TORCHINDUCTOR_MIX_ORDER_REDUCTIONS="0",
                    HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled")
    return settings


def setup_paths():
    os.environ.update(environment())
    tempfile.tempdir = str(CACHE / "tmp")
    sys.dont_write_bytecode = True
    os.chdir(ROOT)
    for p in (CODE, LEGACY, LOOP/"stage3_clean", LOOP/"stage2", LOOP/"stage1", LOOP/"infra",
              LOOP, PROJECT/"trainers", PROJECT):
        if str(p) not in sys.path:
            sys.path.append(str(p))


def bootstrap():
    setup_paths()
    from torch._inductor import config
    keys = [k for k in config.get_config_copy() if k.split(".")[-1] in
            ("mix_order_reduction", "mix_order_reductions")]
    if not keys:
        raise RuntimeError("Cannot establish mixed-order reduction setting in this torch version")
    for key in keys:
        setattr(config, key, False)
    if any(config.get_config_copy()[k] is not False for k in keys):
        raise RuntimeError("Mixed-order reductions are enabled")
    import pilot_runner
    pilot_runner.CACHE = CACHE
    pilot_runner.BENCH = ROOT / "infra"
    return {k:False for k in keys}
