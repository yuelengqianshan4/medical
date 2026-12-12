"""Process-wide paths, compiler policy and the preprocessing/benchmark I/O barrier."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid

PROJECT = Path("/home/root123/ddw/primus-baseline")
LOOP = PROJECT / "experiments/loop-v2"
DATA = Path("/data2/primus-baseline")
ROOT = DATA / "loop-v2/stage3-iter2"
CACHE = ROOT / "cache"
CODE = LOOP / "stage3_iter2"
PYTHON = PROJECT / ".conda/envs/primus/bin/python"
PAUSE_IO = ROOT / "PAUSE_IO"
IO_LOCK = ROOT / "locks/background_io.lock"
CACHE_DIRS = {
    "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp",
    "TORCHINDUCTOR_CACHE_DIR": "inductor", "TRITON_CACHE_DIR": "triton",
    "TRITON_HOME": "triton-home", "CUDA_CACHE_PATH": "cuda",
    "XDG_CACHE_HOME": "xdg", "XDG_CONFIG_HOME": "xdg-config", "XDG_DATA_HOME": "xdg-data",
    "TORCH_HOME": "torch", "TORCH_EXTENSIONS_DIR": "torch-ext",
    "TORCH_COMPILE_DEBUG_DIR": "torch-debug", "MPLCONFIGDIR": "mpl",
    "NUMBA_CACHE_DIR": "numba", "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub",
    "PRIMUS_CHECKPOINT_SPOOL": "spool", "CCACHE_DIR": "ccache",
    "PYTHONPYCACHEPREFIX": "pycache",
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".partial", delete=False) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup_paths():
    """Call before importing torch, including from the parent of compiler workers."""
    if DATA.stat().st_dev == Path("/").stat().st_dev:
        raise RuntimeError("The dedicated /data2 mount is required")
    ROOT.mkdir(exist_ok=True, parents=True)
    for key, suffix in CACHE_DIRS.items():
        location = CACHE / suffix
        location.mkdir(exist_ok=True, parents=True)
        if not location.resolve().is_relative_to(ROOT.resolve()) or location.stat().st_dev != DATA.stat().st_dev:
            raise RuntimeError(f"Cache resolved outside /data2: {location}")
        os.environ[key] = str(location)
    for key in ("nnUNet_preprocessed", "nnUNet_raw"):
        os.environ[key] = str(DATA / key)
    os.environ.update(PRIMUS_DATA_ROOT=str(DATA), nnUNet_results=str(ROOT / "nnUNet_results"),
                      PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                      TORCHINDUCTOR_MIX_ORDER_REDUCTION="0", CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2",
                      OMP_NUM_THREADS="2", TORCHINDUCTOR_COMPILE_THREADS="8")
    sys.dont_write_bytecode = True
    tempfile.tempdir = str(CACHE / "tmp")
    # Relative compiler outputs such as crash dumps also belong on the data disk.
    os.chdir(ROOT)
    for path in (LOOP/"stage3_clean", LOOP/"stage2", LOOP/"stage1", LOOP/"infra",
                 LOOP, PROJECT/"trainers", PROJECT):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    import pilot_runner
    pilot_runner.CACHE = CACHE
    pilot_runner.BENCH = ROOT / "infra"


def bootstrap():
    setup_paths()
    from torch._inductor import config
    config.triton.mix_order_reduction = False
    if config.get_config_copy().get("triton.mix_order_reduction") is not False:
        raise RuntimeError("Mixed-order reductions must be disabled in this experiment")


@contextmanager
def io_slot():
    """One in-flight unit of CPU resampling. New units yield to a pending benchmark."""
    IO_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with IO_LOCK.open("a+b") as lock:
        while True:
            while PAUSE_IO.exists():
                time.sleep(.5)
            fcntl.flock(lock, fcntl.LOCK_SH)
            if not PAUSE_IO.exists():
                break
            fcntl.flock(lock, fcntl.LOCK_UN)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


@contextmanager
def quiet_io(deadline=None):
    """Publish intent, drain every shared I/O slot, then admit the benchmark."""
    IO_LOCK.parent.mkdir(parents=True, exist_ok=True)
    owner = f"{os.getpid()} {uuid.uuid4().hex}"
    with PAUSE_IO.open("x") as flag:
        flag.write(owner)
    try:
        with IO_LOCK.open("a+b") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("Timed out draining background I/O before benchmark")
                    time.sleep(.1)
            yield
    finally:
        if PAUSE_IO.exists() and PAUSE_IO.read_text() == owner:
            PAUSE_IO.unlink()
