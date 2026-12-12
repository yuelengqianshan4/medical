from admission import permitted
import os,sys,subprocess,json,signal,time,traceback,shutil
from pathlib import Path
from folddata import *
from com_model import *
from torch.nn.attention import sdpa_kernel, SDPBackend
import torch._inductor.config as cfg
UUID='GPU-6ef3e516-41be-9607-5a42-2f987784592a'
PCI='00000000:B8:00.0'
def query(flag,fields):
    txt=subprocess.check_output(['nvidia-smi','-i',PCI,'--query-'+flag+'='+fields,'--format=csv,noheader,nounits'],text=True,timeout=8)
    return [[z.strip() for z in row.split(',')] for row in txt.splitlines() if row.strip()]
mode=None
samples=[]
def admissible(g,stage):
    if stage=='Clean_recovery':
        return permitted(g['free_mib'],g['used_mib'],g['temperature'])
    return g['used_mib']<2000 and g['util']==0 and not g['other_compute_pids']
def gpu():
    idx,bus,uuid,mem,free,util,temp=query('gpu','index,pci.bus_id,uuid,memory.used,memory.free,utilization.gpu,temperature.gpu')[0]
    assert idx=='1' and bus==PCI and uuid==UUID,(idx,bus,uuid)
    pids=[int(r[0]) for r in query('compute-apps','pid') if int(r[0])!=os.getpid()]
    if mode!='Clean_recovery':assert not pids,('external compute on physical GPU 1',pids)
    return dict(index=idx,bus=bus,uuid=uuid,used_mib=int(mem),free_mib=int(free),util=int(util),temperature=int(temp),other_compute_pids=pids)
def remaining():return float(os.environ['COM_END'])-time.time()
last=0.
def check():
    global last
    if remaining()<5:raise TimeoutError('6000s hard deadline')
    now=time.monotonic()
    if now-last>10:
        last=now
        g=gpu()
        if g['temperature']>=89:raise RuntimeError('GPU thermal stop')
        if g['free_mib']<2048:raise RuntimeError('GPU capacity stop')
        if shutil.disk_usage(OUT).free<60*2**30:raise OSError('data2 capacity stop')
        row=dict(**g,stage=mode,pid=os.getpid(),remaining_s=remaining(),time=time.time(),peak_gib=torch.cuda.max_memory_allocated()/2**30)
        samples.append(row)
        write('heartbeat.json',row)
        write('gpu_history_'+mode+'.json',dict(samples=samples,other_compute_pids=sorted({p for s in samples for p in s['other_compute_pids']})))
        if g['temperature']>=82: time.sleep(4 if g['temperature']>=85 else 2)
def launch(stage,fn):
    global mode
    mode=stage
    fraction=.72 if stage=='Clean_recovery' else .91
    status=dict(status='checking',stage=stage,pid=os.getpid(),start=time.time(),deadline=float(os.environ['COM_END']))
    def record(**kw):
        status.update(kw,remaining_s=remaining())
        write('campaign.json',status)
        write('campaign_'+stage+'.json',status)
    try:
        assert os.environ['CUDA_VISIBLE_DEVICES']==UUID and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
        receipt=json.loads((OUT/'unit_tests.json').read_text())
        assert receipt['status']=='passed'
        code={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in ['.py','.sh']}
        assert code==receipt['code'], 'Untested code'
        start=gpu()
        assert admissible(start,stage),start
        flags={}
        for k in ['mix_order_reduction','mix_order_reductions']:
            if hasattr(cfg.triton,k):
                setattr(cfg.triton,k,False)
                flags[k]=getattr(cfg.triton,k)
        assert flags and not any(flags.values())
        assert torch.cuda.device_count()==1
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(fraction,0)
        torch.manual_seed(17)
        np.random.seed(17)
        import random
        random.seed(17)
        record(status='running',memory_fraction=fraction,other_compute_pids=start['other_compute_pids'],preflight=start,code=code,exclusive_timing=False,
               active_guard_sha256=sha(__file__), admission_sha256=sha(Path(__file__).with_name('admission.py')),inductor=flags,compile=False)
        print('RUN',stage,start,remaining(),flush=True)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            fn()
        torch.cuda.synchronize()
        record(status='complete',other_compute_pids=sorted(set(start['other_compute_pids'])|{p for s in samples for p in s['other_compute_pids']}),elapsed_s=time.time()-status['start'],peak_gib=torch.cuda.max_memory_allocated()/2**30)
    except BaseException as e:
        record(status='stopped',error=str(e),traceback=traceback.format_exc())
        raise
