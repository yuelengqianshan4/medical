from public1 import *
import concurrent.futures as cf,queue,csv,ast,zipfile,re,traceback,signal
from collections import defaultdict
Mi=2**20
rows=[cifar,annotations,zipfileinfo]
small=[]
for name in ['MIC-DKFZ_nnFoundationViT-ReportGen-CT-RATE','MIC-DKFZ_nnFoundationViT','Qwen_Qwen3-VL-2B-Instruct']:
    src=json.loads((X/(name+'.meta.json')).read_bytes())
    for path in src['files']:
        if path.startswith('test_predictions/') or path in ('.gitattributes','nnFoundation_banner.webp'):continue
        r=data(name,path)
        if r['size']>50*Mi:rows.append(r)
        else:small.append(r)
allrows=rows+small
stop=threading.Event()
lock=threading.RLock()
status=X/'batch1_status.json'
stats=dict(start=time.time(),pid=os.getpid(),io_class='idle',nice=os.nice(0),endpoint=os.environ['HF_ENDPOINT'],gpu_used=False,public_only=True,workers_limit=4,bytes_s_per_worker=4000000,workers_active=0,downloaded_bytes=0,manifest=str(X/'batch1_manifest.json'),files={},errors=[],total_bytes=sum(v['size'] for v in allrows))
def key(r):return str(Path(r['path']).relative_to(R))
def entry(r):return stats['files'][key(r)]
def ready(r):return Path(r['path'])
def work(r):return Path(r['path']+'.partial')
def note(err):
    with lock:stats['errors'].append(err)
def tick(state):
    with lock:
        for r in allrows:
            if r['size']<50*Mi or r==cifar:
                p=ready(r)
                f=X/((p.name if p.parent==V else p.parent.name+'__'+p.name)+'.json')
                if f.exists():
                    x=json.loads(f.read_bytes())
                    entry(r).update({k:v for k,v in x.items() if k in ('written','status','sha256','reason')})
        stats.update(status=state,updated=time.time(),downloaded_bytes=sum(x.get('written',0) for x in stats['files'].values()),**free())
        atom(status,stats)
def big(r):
    verify=Path(str(work(r))+'.ranges')
    with lock:
        cur=entry(r)
        cur.update(status='running',written=0)
    ready(r).parent.mkdir(parents=True,exist_ok=True)
    assert ready(r).parent.resolve()==ready(r).parent and ready(r).parent.stat().st_dev==R.stat().st_dev
    if ready(r).exists():
        assert ready(r).stat().st_size==r['size']
        actual=digest(ready(r),r['sha'])
        with lock:cur.update(status='complete',sha256=actual,written=r['size'])
        return
    fd=os.open(work(r),os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    rg=queue.Queue()
    done=set()
    if verify.exists():
        meta=json.loads(verify.read_bytes())
        assert meta['row']==r and os.fstat(fd).st_size==r['size']
        done=set(meta['done'])
    os.ftruncate(fd,r['size'])
    for off in range(0,r['size'],32*Mi):
        end=min(off+32*Mi,r['size'])
        if off in done:cur['written']+=end-off
        else:rg.put((off,end))
    bad=[]
    def run(i):
        if i==3:
            while Path('/proc/1269760').exists() and not stop.is_set():
                if (X/'cifar-100-python.tar.gz.json').exists() and json.loads((X/'cifar-100-python.tar.gz.json').read_bytes())['status'] in ('complete','blocked'): break
                time.sleep(1)
        with lock:stats['workers_active']+=1
        try:
            with opts() as s:
                while not stop.is_set():
                    try:start,end=rg.get_nowait()
                    except queue.Empty:return
                    ptr=start
                    def emit(chunk):
                        nonlocal ptr
                        if os.pwrite(fd,chunk,ptr)!=len(chunk):raise OSError('short write')
                        ptr+=len(chunk)
                        with lock:cur['written']+=len(chunk)
                    for attempt in range(6):
                        if stop.is_set():return
                        try:
                            guard()
                            if ptr<end:get(s,r,ptr,end,emit,stop)
                            if ptr!=end:raise IOError('partial')
                            with lock:
                                done.add(start)
                                atom(verify,dict(row=r,done=sorted(done)))
                            break
                        except Halt:raise
                        except Exception as e:
                            with lock:cur.update(retry_count=cur.get('retry_count',0)+1,last_error=type(e).__name__,offset=ptr)
                            if attempt==5:raise
                            stop.wait(min(12,2**attempt))
        except Exception as e:
            bad.append(str(e) if isinstance(e,Halt) else type(e).__name__)
            if isinstance(e,Halt) and str(e)=='disk_guard':stop.set()
        finally:
            with lock:stats['workers_active']-=1
    try:
        with cf.ThreadPoolExecutor(4) as ex:list(ex.map(run,range(4)))
        if bad:raise Halt(bad[0])
        if stop.is_set() or cur['written']!=r['size']:raise Halt('incomplete')
        os.fsync(fd)
    finally:os.close(fd)
    cur.update(status='validating')
    actual=digest(work(r),r['sha'])
    work(r).replace(ready(r))
    cur.update(status='complete',sha256=actual,completed=time.time())
def make_flickr():
    for split in ['test','val']:
        guard()
        d=V/('flickr30k_'+split)
        d.mkdir(exist_ok=True)
        labels=[]
        with zipfile.ZipFile(ready(zipfileinfo)) as zf:
            names={Path(z).name:z for z in zf.namelist() if z.lower().endswith('.jpg') and '__MACOSX' not in z}
            for row in csv.DictReader(ready(annotations).open()):
                if row['split']!=split:continue
                name=row['filename']
                assert re.fullmatch(r'\d+\.jpg',name) and name in names
                captions=ast.literal_eval(row['raw'])
                assert len(captions)==5 and all(isinstance(x,str) and x.strip() for x in captions)
                labels.append(dict(filename=name,img_id=int(row['img_id']),split=split,captions=captions))
            assert len(labels)==len({e['filename'] for e in labels})==(1000 if split=='test' else 1014)
            for e in sorted(labels,key=lambda v:zf.getinfo(names[v['filename']]).header_offset):
                guard()
                src=zf.read(names[e['filename']])
                assert src[:2]==b'\xff\xd8'
                out=d/e['filename']
                if out.exists():assert out.read_bytes()==src
                else:
                    t=out.with_suffix('.tmp')
                    t.write_bytes(src);t.replace(out)
        atom(V/('flickr30k_'+split+'.json'),labels)
        stats['flickr30k_'+split]=dict(images=len(labels),captions=len(labels)*5,folder=str(d))
        tick('running')
def dispatch():
    for r in rows[2:]:
        if stop.is_set():break
        stats['current']=key(r)
        try:
            big(r)
            if r==zipfileinfo:make_flickr()
        except Exception as e:
            kind=str(e) if isinstance(e,Halt) else type(e).__name__
            entry(r).update(status='blocked',reason=kind)
            note(dict(file=key(r),reason=kind,line=traceback.extract_tb(e.__traceback__)[-1].lineno))
            if kind=='disk_guard':stop.set()
        tick('running')
    if not stop.is_set():
        stats['current']='configs'
        with lock:stats['workers_active']=3
        with cf.ThreadPoolExecutor(3) as ex:list(ex.map(single,small))
        with lock:stats['workers_active']=0
    while Path('/proc/1269760').exists() and not stop.is_set():time.sleep(2)
if __name__=='__main__':
    with (X/'batch1.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        signal.signal(signal.SIGTERM,lambda *args:stop.set())
        for r in allrows:stats['files'][key(r)]=dict(status='queued',size=r['size'])
        atom(X/'batch1_manifest.json',allrows)
        tick('running')
        t=threading.Thread(target=dispatch)
        t.start()
        while t.is_alive():
            try:guard()
            except Halt:stop.set()
            tick('running')
            t.join(5)
        tick('checking')
        tick('complete' if not stats['errors'] and all(z['status']=='complete' for z in stats['files'].values()) and stats.get('flickr30k_test') else 'blocked')
