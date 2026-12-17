"""Single-device binding shared by the parent and exclusively launched child."""
import os, sys, runpy, time, json, subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'code'))
import shared
from shared import X,D,sha,write,load,available
CARDS=(('GPU-c85904f8-365c-2afc-1488-c700fed667f4','00000000:27:00.0'),
       ('GPU-6ef3e516-41be-9607-5a42-2f987784592a','00000000:B8:00.0'))
QDIR=D/'com_loop_next'
R1=X/'kv_diagnostics_r1.json'
PILOT=X/'pilot1_gate1a.json'
def snap(index,ours=()):
    uuid,pci=CARDS[index]
    def query(kind,fields):
        return subprocess.check_output(['nvidia-smi','-i',uuid,'--query-'+kind+'='+fields,
              '--format=csv,noheader,nounits'],text=True,timeout=7).strip()
    i,u,b,free,used,util,temp,power,clock=map(str.strip,query('gpu',
       'index,uuid,pci.bus_id,memory.free,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm').split(','))
    assert (int(i),u,b)==(index,uuid,pci)
    ids=set(map(int,query('compute-apps','pid').split()))
    return dict(utc_epoch=time.time(),device_uuid=uuid,bus=b,index=index,free_mib=int(free),used_mib=int(used),
        util=int(util),temp_c=int(temp),power_w=power,sm_mhz=clock,ours=sorted(ids.intersection(ours)),
        other_compute_pids=sorted(ids.difference(ours)))
def queue_permission(q,r,alive):
    ids=q.get('pid'),q.get('child')
    exited=all(type(p) is int and p>1 and not alive(p) for p in ids)
    correct=q.get('uuid')==r.get('gpu_uuid')==CARDS[1][0] and r.get('arm')=='H_6x2_clean_NoMem' and r.get('dataset')=='KiTS23'
    complete=q.get('status')=='complete' and q.get('phase')=='done' and r.get('status')=='done' and r.get('epoch')==150 and r.get('steps')==37500
    return dict(allowed=exited and correct and complete,pid=ids[0],child=ids[1],exited=exited,
                queue=q.get('status'),phase=q.get('phase'),train=r.get('status'),epoch=r.get('epoch'),steps=r.get('steps'))
def queue_check():
    try:
        q=load(QDIR/'queue2.json')
        r=load(QDIR/'KiTS23_H_6x2_clean_NoMem_150ep.json')
        return queue_permission(q,r,lambda p:Path(f'/proc/{p}').exists())
    except (OSError,ValueError):
        return dict(allowed=False,queue='unreadable')
def branch_id():
    return {p.name:sha(p) for p in HERE.glob('*.py')}
if __name__=='__main__':
    index=int(os.environ['KV_INDEX'])
    assert index in (0,1)
    shared.GPU,shared.BDF=CARDS[index]
    shared.now=lambda owned=():snap(index,owned)
    assert os.environ['CUDA_VISIBLE_DEVICES']==shared.GPU and (index==0 or queue_check()['allowed'])
    task=sys.argv[1]
    assert task in ('r1','gate1a')
    runpy.run_path(str(X/'code/runner.py' if task=='r1' else HERE/'gate.py'),run_name='__main__')
