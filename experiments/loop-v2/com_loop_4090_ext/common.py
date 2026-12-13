"""One physical device, immutable clean inputs and atomic receipts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
D = Path('/data/ddw/medical_data/loop-v2')
X = D / 'com_loop_4090_ext'
OLD = D / 'com_loop_clean'
LUNG = D / 'nnunet_stagec_clean'
U = 'GPU-d0550b2a-2978-fa35-2377-0286cd174eec'
F = 'F_6x2_clean'
N = 'H_6x2_NoMem_StageB_clean'
WEIGHTS = D.parent / 'weights/model.safetensors'
F_SHA = 'c0122805ab58b6c5dc7a04a5fcd7a79d0f1512a468c60af20b05c0ec3a742c83'
KIND = '6x2-IndepOddEven'
RESULT = X / 'STAGE_E1_CLEAN_ATTRIBUTION_CONTROLS.json'
sys.path[:0] = [str(HERE), str(HERE.parent/'com_loop_clean'), str(HERE.parent/'com_loop')]
if not __debug__:
    raise RuntimeError("Assertions required")

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(p):
    return json.loads(Path(p).read_bytes())

def save(p, obj):
    tmp = p.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2)+'\n')
    tmp.replace(p)

def gpu(owned=()):
    def query(kind, fields):
        return subprocess.check_output(['nvidia-smi','-i',U,'--query-'+kind+'='+fields,
            '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
    i,uuid,used,free,util,temp = map(str.strip, query('gpu',
        'index,uuid,memory.used,memory.free,utilization.gpu,temperature.gpu').split(','))
    assert i=='3' and uuid==U
    pids=set(map(int,query('compute-apps','pid').split()))
    return dict(time=time.time(), physical_index=3, uuid=uuid, used_mib=int(used),
                free_mib=int(free),util=int(util),temp_c=int(temp),
                our_compute_pids=sorted(pids.intersection(owned)),
                other_compute_pids=sorted(pids.difference(owned)))

def idle(g):
    return not g['other_compute_pids'] and g['used_mib']<2000 and g['util']==0 and g['temp_c']<89

def devices():
    assert os.environ['CUDA_VISIBLE_DEVICES']==U
    row=gpu()
    assert idle(row),row
    import torch
    import torch._inductor.config as cfg
    flags=[k for k in ('mix_order_reduction','mix_order_reductions') if hasattr(cfg.triton,k)]
    assert flags
    for k in flags:
        setattr(cfg.triton,k,False)
    assert torch.cuda.device_count()==1
    assert 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==U
    torch.cuda.set_per_process_memory_fraction(.92,0)
    return row
