"""Supervise the single authorized Stage-1 matrix and publish each completed arm."""
import argparse
import ctypes
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/home/root123/ddw/primus-baseline')
HERE = ROOT / 'experiments/loop-v2/stage1'
OUT = Path('/data2/primus-baseline/loop-v2/stage1')
PY = ROOT / '.conda/envs/primus/bin/python'
STATUS = OUT / 'matrix_status.json'
ARMS = {0:'stage1_arm0.json', 2:'stage1_arm2_shallow8.json',
        1:'stage1_arm1_phaseode.json', 3:'stage1_arm3_amr.json'}
HARDWARE = {'0':{'free_mib':97237,'utilization_pct':0},'1':{'free_mib':97237,'utilization_pct':0},
            'total_mib_per_card':97887, 'gpu_model':'NVIDIA RTX PRO 6000 Blackwell Server Edition',
            'data2_free':'1.6T', 'shm_free':'231G', 'root_free':'54G'}


def utc():
    return datetime.now(timezone.utc).isoformat()


def write(path, obj):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text())


def environment():
    cache = OUT / 'cache'
    env = os.environ.copy()
    locations = {'TMPDIR':'tmp','XDG_CACHE_HOME':'xdg','TORCHINDUCTOR_CACHE_DIR':'inductor',
                 'TRITON_CACHE_DIR':'triton','CUDA_CACHE_PATH':'cuda','TORCH_EXTENSIONS_DIR':'torch_ext',
                 'TORCH_HOME':'torch','HF_HOME':'hf','MPLCONFIGDIR':'mpl','NUMBA_CACHE_DIR':'numba',
                 'PRIMUS_CHECKPOINT_SPOOL':'spool','TORCHELASTIC_ERROR_DIR':'elastic'}
    for name, child in locations.items():
        path = cache / child
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
               TORCHINDUCTOR_COMPILE_THREADS='8', PRIMUS_DATA_ROOT='/data2/primus-baseline', PRIMUS_SEED='17')
    for name in ('nnUNet_raw','nnUNet_preprocessed','nnUNet_results'):
        env[name] = '/data2/primus-baseline/' + name
    env['PATH'] = str(PY.parent) + ':' + env['PATH']
    return env


def available_cards():
    class Memory(ctypes.Structure):
        _fields_ = [(s, ctypes.c_ulonglong) for s in ('total','free','used')]
    class Util(ctypes.Structure):
        _fields_ = [('gpu', ctypes.c_uint), ('memory',ctypes.c_uint)]
    lib = ctypes.CDLL('libnvidia-ml.so.1')
    if lib.nvmlInit_v2():
        raise RuntimeError('Unable to read NVML for rank placement')
    samples = []
    try:
        for i in (0, 1):
            handle, mem, util = ctypes.c_void_p(), Memory(), Util()
            if (lib.nvmlDeviceGetHandleByIndex_v2(i,ctypes.byref(handle)) or
                    lib.nvmlDeviceGetMemoryInfo(handle,ctypes.byref(mem)) or
                    lib.nvmlDeviceGetUtilizationRates(handle,ctypes.byref(util))):
                raise RuntimeError(f'Cannot read GPU {i} before rank placement')
            samples.append({'gpu':i,'free_gib':mem.free/2**30,'used_gib':mem.used/2**30,'util':util.gpu})
    finally:
        lib.nvmlShutdown()
    return samples


def launch(state, key, filename, arguments, *, gpu1_only=False, resume=False):
    if key in state['finished']:
        return
    if not (HERE / filename).is_file():
        raise FileNotFoundError(HERE / filename)
    cards = available_cards()
    if cards[1]['free_gib'] < 38:
        raise RuntimeError(f'GPU 1 currently lacks headroom for B8: {cards[1]}')
    dual = not gpu1_only and cards[0]['free_gib'] >= 55 and not (
            cards[0]['used_gib'] > 3 and cards[0]['util'] >= 65)
    nproc = 2 if dual else 1
    env = environment()
    env['CUDA_VISIBLE_DEVICES'] = '0,1' if dual else '1'
    cmd = [str(PY)]
    if dual:
        cmd += ['-m','torch.distributed.run','--standalone','--nproc_per_node=2','--max_restarts=0']
    cmd += [str(HERE/filename), *map(str, arguments)]
    if resume:
        cmd.append('--resume')
    state.update(status='running', phase=key, phase_started_utc=utc(), devices=env['CUDA_VISIBLE_DEVICES'])
    entry = {'phase':key, 'started_utc':utc(), 'devices':env['CUDA_VISIBLE_DEVICES'],
             'placement':cards,'command':cmd,'same_run_continuation':resume}
    state['history'].append(entry)
    write(STATUS, state)
    log_path = OUT / 'logs' / (key+'.log')
    t = time.monotonic()
    with log_path.open('ab', buffering=0) as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        entry['pid'] = proc.pid
        write(STATUS,state)
        ret = proc.wait()
    entry.update(exit_code=ret,wall_seconds=time.monotonic()-t,ended_utc=utc())
    if ret:
        raise RuntimeError(f'{key} exited {ret}; inspect {log_path}')
    if filename == 'train.py':
        arm_folder = OUT / key.split('_')[0]
        if read(arm_folder / 'progress.json').get('status') == 'paused':
            if not (arm_folder / 'checkpoint_resume.pt').is_file():
                raise RuntimeError('Paused training lost its optimizer/data cursor')
            write(STATUS,state)
            return launch(state,key,filename,arguments,gpu1_only=True,resume=True)
    state['finished'].append(key)
    write(STATUS,state)


def seal(state, arm):
    dst = OUT / ARMS[arm]
    if dst.exists():
        return
    train = read(OUT / f'arm{arm}/train.json')
    val = read(OUT / f'arm{arm}/eval.json')
    if train.get('status') != 'complete' or val.get('status') != 'complete':
        raise ValueError(f'Incomplete train or validation evidence for Arm {arm}')
    payload = {'arm':arm,'status':'complete','completed_utc':utc(),'training':train,'evaluation':val,
               'matrix_protocol':'Stage-1 four-arm diagnostic, seed 17, train-only fold-0 normalization'}
    if arm == 3:
        audit = read(OUT / 'arm3/router40.json')
        if audit['cases'] != 40:
            raise ValueError('Incomplete trained router audit')
        payload['router40'] = audit
    write(dst,payload)
    state['delivered'].append(ARMS[arm])
    write(STATUS,state)


def run(resume_phase):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'logs').mkdir(exist_ok=True)
    with (OUT/'matrix.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if STATUS.is_file():
            state = read(STATUS)
            if state['status'] == 'complete':
                return
            if not resume_phase:
                raise RuntimeError('The matrix already has a recorded invocation')
            if state.get('phase') != resume_phase:
                raise RuntimeError('Continuation must identify the recorded interrupted phase')
        else:
            state = {'schema':'stage1-full-diagnostic-foreground-v2','status':'starting','created_utc':utc(),
                     'protocol':'33% foreground train + fused GPU augmentation; 8 global 50%-foreground online steps',
                     'initial_hardware':HARDWARE,'order':[0,2,1,3],'finished':[],'history':[],'delivered':[]}
            write(STATUS,state)
        try:
            for arm in (0,2,1,3):
                if arm == 1:
                    launch(state,'arm1_alignment','align.py',[])
                    if not (OUT/'stage1_arm1_align.json').is_file():
                        raise FileNotFoundError(OUT/'stage1_arm1_align.json')
                    if 'stage1_arm1_align.json' not in state['delivered']:
                        state['delivered'].append('stage1_arm1_align.json')
                        write(STATUS,state)
                key = f'arm{arm}_train'
                argv = ['--arm', arm]
                if arm == 1:
                    argv += ['--alignment', OUT/'arm1_aligned.safetensors']
                continuing = resume_phase == key and (OUT / f'arm{arm}/checkpoint_resume.pt').is_file()
                launch(state,key,'train.py',argv,resume=continuing)
                launch(state,f'arm{arm}_eval','evaluate.py',['--arm',arm])
                if arm == 3:
                    launch(state,'arm3_router40','router40.py',[],gpu1_only=True)
                seal(state,arm)
            state.update(status='complete',phase='complete',finished_utc=utc())
            write(STATUS,state)
        except BaseException as err:
            state.update(status='interrupted',error=str(err),traceback=traceback.format_exc(limit=4))
            write(STATUS,state)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume-phase')
    run(parser.parse_args().resume_phase)
