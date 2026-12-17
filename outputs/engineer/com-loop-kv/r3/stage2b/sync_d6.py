"""Local only. Pull lightweight Stage-2B receipts, never models, arrays or caches."""
import sys,subprocess,time,json,pathlib,hashlib
root=pathlib.Path(__file__).resolve().parent.parent
source='A6000s:/data2/primus-baseline/loop-v2/com_loop_kv/r3/'
names=['stage2b_'+n+'.json' for n in ('wait','exclusive','cpu','training','evaluation','ctrate','nodule','hardware')]+['STAGE2B_D6R20_BENCHMARK.json']
def read(k):
    p=root/k
    return json.loads(p.read_bytes()) if p.exists() else {}
def pulse():
    cmd=['rsync','-acz','--timeout=45','-e','ssh -a -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10']
    subprocess.run([*cmd,*['--include=/'+k for k in names],'--include=/stage2b/','--include=/stage2b/*.json','--exclude=*',source,str(root)+'/'],check=True,timeout=85)
    w=read(names[0])
    h=read(names[1])
    g=w.get('gpu',{})
    key=w.get('status','unknown')
    stamp=time.strftime('%H:%M:%S',time.gmtime())
    if key=='waiting':
        print(stamp,key,g.get('other_compute_pids'),g.get('used_mib'),g.get('util'),flush=True)
        return 'wait'
    t=read(names[3]);e=read(names[4])
    m=(t.get('monitor') or [{}])[-1]
    print(stamp,key,h.get('status'),h.get('current'),(h.get('samples') or [{}])[-1].get('temp_c'),len(t.get('steps',[])),m.get('step'),m.get('mean'),m.get('hepaticvessel_242'),m.get('lung_median'),e.get('current'),e.get('progress'),flush=True)
    if key=='stopped':return 'error'
    if h.get('status')=='complete' and h.get('lock_released') and key=='complete':
        p=root/names[-1]
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==h['result_sha256']:return 'done'
    return 'running'
if __name__=='__main__':
    while True:
        try:
            s=pulse()
            if s in ('error','done'):sys.exit(0 if s=='done' else 2)
        except (OSError,subprocess.SubprocessError,ValueError) as e:
            s='retry'
            print(e,flush=True)
        time.sleep(40 if s=='wait' else 20)

