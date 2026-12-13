"""Immutable input paths, per-device checks and process isolation for the follow-on runs."""
import fcntl
from hashlib import sha256, file_digest
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
X=REPO.parent
D=X.parent
BASE=D/'nnunet_stagec'
CLEAN=D/'nnunet_stagec_clean'
PARENT=D/'com_loop_clean'
sys.path.insert(0,str(HERE.parent/'com_loop_clean'))
import clean_seg as cs
import clean_seg_native as ns

H4,H6,OFF=ns.H4,ns.H6,ns.NO_MEM
S='S0'
G0='GPU-e77fe9cd-a977-adb4-5858-aad32af4554c'
G1='GPU-8b1e5f43-d000-451b-e5f2-261565830cf8'
A6='GPU-6ef3e516-41be-9607-5a42-2f987784592a'
G3='GPU-d0550b2a-2978-fa35-2377-0286cd174eec'
CARDS={'/mnt/data4T-2/ddw/medical_data/loop-v2':{G0:0,G1:1},
       '/data2/primus-baseline/loop-v2':{A6:1},'/data/ddw/medical_data/loop-v2':{G3:3}}
H6_SHA='3abdda50419cfd3e3ed06748ae05c793b59c710ec44d60cdf3858cf88e6f233e'
H4_SHA='a320ca6fd6e5d1eeaa4ec2f6b6e735a3bc1c649f42152488442f984a86814474'
SPECS={H4:dict(kind='4x3',sha256=H4_SHA,path=str(PARENT/(H4+'.pt'))),
       H6:dict(kind='6x2-IndepOddEven',sha256=H6_SHA,path=str(PARENT/(H6+'.pt'))),
       S:dict(kind='Official_CRM',sha256=cs.S0_HASH,path=str(D.parent/'weights/model.safetensors'))}
SPECS[OFF]=SPECS[H6]
if not __debug__ or X.name!='com_loop_next' or str(D) not in CARDS:
    raise RuntimeError('Expected isolated queue checkout with assertions enabled')

def sha(path):
    with Path(path).open('rb') as f:
        return file_digest(f,'sha256').hexdigest()

def load(p):
    return json.loads(p.read_bytes()) if p.is_file() else {}

def save(p,obj):
    tmp=p.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)

def device(uuid,owned=()):
    index=CARDS[str(D)][uuid]
    def query(kind,fields):
        return subprocess.check_output(['nvidia-smi','-i',uuid,'--query-'+kind+'='+fields,
            '--format=csv,noheader,nounits'],text=True,timeout=10).strip()
    i,u,free,used,util,temp=map(str.strip,query('gpu','index,uuid,memory.free,memory.used,utilization.gpu,temperature.gpu').split(','))
    assert i==str(index) and u==uuid
    pids=set(map(int,query('compute-apps','pid').split()))
    return dict(time=time.time(),uuid=u,index=index,free_mib=int(free),used_mib=int(used),
                util=int(util),temp=int(temp),ours=sorted(pids.intersection(owned)),
                other_compute_pids=sorted(pids.difference(owned)))

def idle(row):
    return not row['other_compute_pids'] and row['used_mib']<2000 and row['util']==0 and row['temp']<89

def exclusive(row):
    if row['other_compute_pids'] or row['temp']>=89 or row['free_mib']<750:
        raise RuntimeError(f'Capacity, occupancy or temperature stop {row}')

def options(out,u,seed=17,fraction=.88):
    return SimpleNamespace(root=REPO,out=out,uuid=u,gpu=CARDS[str(D)][u],reference=BASE,
                           seed=seed,mem_fraction=fraction,mode='hepatic' if u in (G0,G1) else 'lung4')

def prepare(a,dataset):
    a.out.mkdir(exist_ok=True)
    env=cs.environment(a)
    name={'Hepatic':'Dataset008_HepaticVessel','Lung':'Dataset006_Lung','KiTS23':'Dataset220_KiTS2023'}[dataset]
    src=(BASE/'nnUNet_preprocessed'/name).resolve(strict=True)
    assert src.is_relative_to(D)
    dest=a.out/'nnUNet_preprocessed'/name
    if not dest.exists():
        dest.symlink_to(src,target_is_directory=True)
    assert dest.resolve(strict=True)==src and (dest/'COLIPRIPlans.json').is_file()
    assert len(load(dest/'splits_final.json')[0]['val'])==dict(Hepatic=61,Lung=13,KiTS23=98)[dataset]
    env.update(PRIMUS_SEED=str(a.seed),MALLOC_ARENA_MAX='2',MALLOC_TRIM_THRESHOLD_='131072',
        MALLOC_MMAP_THRESHOLD_='131072',nnUNet_n_proc_DA='12',TMP=str(a.out/'tmp'),TEMP=str(a.out/'tmp'))
    if dataset=='Hepatic':
        env.update(TORCHINDUCTOR_COMPILE_THREADS='3',nnUNet_def_n_proc='2')
    return env

def child(script,params,env,u,log):
    assert u in CARDS[str(D)]
    with log.open('ab') as fd:
        return subprocess.Popen([sys.executable,'-B','-u',str(script),*map(str,params)],cwd=HERE,
            stdout=fd,stderr=subprocess.STDOUT,env=dict(env,CUDA_VISIBLE_DEVICES=u,NVIDIA_VISIBLE_DEVICES=u),
            start_new_session=True)

def verify_worker(u):
    assert u in CARDS[str(D)] and os.environ['CUDA_VISIBLE_DEVICES']==u
    import torch
    assert torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==u

def locked():
    lock=(X/'next.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def stop(*_):
        raise InterruptedError('coordinator received stop')
    signal.signal(signal.SIGTERM,stop)
    return lock

def provenance():
    return dict(pid=os.getpid(),git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        code={f.name:sha(f) for f in HERE.glob('*.py')},original=cs.sources(),created=time.time())

def observe_worker(a,dataset,arm):
    verify_worker(a.uuid)
    original=ns.trainer_type
    def trainer(nt,name,kind):
        parent=original(nt,name,kind)
        class Observed(parent):
            def train_step(self,batch):
                result=super().train_step(batch)
                if self.steps==22:
                    self.publish('training',past_step20=22,loss22=float(result['loss']))
                return result
        Observed.__name__=parent.__name__
        return Observed
    # Local module binding in this child only. Trainer and optimizer files remain unchanged.
    ns.trainer_type=trainer
    ns.worker(a,dataset,arm,SPECS[arm])
