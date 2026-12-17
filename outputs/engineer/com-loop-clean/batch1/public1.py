import requests,os,time,json,hashlib,shutil,threading,fcntl,sys
from urllib.parse import quote,urlparse
from pathlib import Path
X=Path('/data2/primus-baseline/datasets/batch1')
R=X.parent.parent
V=X.parent/'vision2d'
assert Path.cwd()==X and os.nice(0)==19 and not os.environ.get('CUDA_VISIBLE_DEVICES')
assert all(d.resolve()==d and d.stat().st_dev==Path('/data2').stat().st_dev!=Path('/').stat().st_dev for d in (X,V,R/'weights'))
def free():
    return dict(data2_free_gib=shutil.disk_usage('/data2').free/2**30,root_free_gib=shutil.disk_usage('/').free/2**30)
class Halt(Exception):pass
def guard():
    f=free()
    if f['data2_free_gib']<80 or f['root_free_gib']<20:raise Halt('disk_guard')
def atom(p,x):
    p=Path(p)
    t=p.with_suffix('.tmp'+str(os.getpid())+str(threading.get_ident()))
    t.write_text(json.dumps(x,indent=2))
    t.replace(p)
def info(row,code='get'):
    return {k:row[k] for k in ('source','path','size','sha')}
def data(repo,name):
    f=X/(repo+'.meta.json')
    d=json.loads(f.read_bytes())
    source='https://hf-mirror.com/'+d['repo'].removeprefix('models/')+'/resolve/'+d['revision']+'/'+quote(name)
    size,sha=d['files'][name]
    path=V/name if repo=='nlphuji_flickr30k' else R/'weights'/d['repo'].split('/')[-1]/name
    return dict(source=source,size=size,sha=sha,path=str(path))
def digest(path,old):
    h=hashlib.sha256()
    other=hashlib.md5() if len(old)==32 else hashlib.sha1(('blob '+str(path.stat().st_size)+'\x00').encode())
    with path.open('rb') as fp:
        for chunk in iter(lambda:fp.read(2**20),b''):
            guard()
            h.update(chunk)
            if len(old)!=64:other.update(chunk)
    if set(old) != {'*'} and (h if len(old)==64 else other).hexdigest()!=old:
        raise Halt('digest_mismatch_'+path.name)
    return h.hexdigest()
def opts():
    s=requests.Session()
    s.trust_env=False
    return s
def get(s,row,left,right,emit,stop=None):
    with s.get(row['source'],headers={'Range':f'bytes={left}-{right-1}','Accept-Encoding':'identity'},allow_redirects=True,stream=True,timeout=(9,38)) as r:
        if r.status_code in (401,403): raise Halt('restricted_'+str(r.status_code))
        if r.status_code==206:
            if r.headers.get('Content-Range')!=f'bytes {left}-{right-1}/{row["size"]}':raise ValueError('range')
        elif r.status_code!=200 or left!=0 or right!=row['size']:raise IOError('range_refused')
        start=time.monotonic()
        total=0
        for chunk in r.iter_content(128*1024):
            guard()
            if stop and stop.is_set():raise Halt('aborted')
            total+=len(chunk)
            if total>right-left:raise ValueError('overflow')
            time.sleep(max(0,total/4000000-(time.monotonic()-start)))
            emit(chunk)
        if total!=right-left: raise IOError('short')
cifar=dict(source='https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz',path=str(V/'cifar-100-python.tar.gz'),size=169001437,sha='eb9058c3a382ffc7106e4002c42a8d85')
annotations=data('nlphuji_flickr30k','flickr_annotations_30k.csv')
zipfileinfo=data('nlphuji_flickr30k','flickr30k-images.zip')
def single(row):
    path=Path(row['path'])
    p=path.with_name(path.name+'.partial')
    st=X/((path.name if path.parent==V else path.parent.name+'__'+path.name)+'.json')
    def tick(state,**kw):
        atom(st,dict(status=state,time=time.time(),pid=os.getpid(),written=path.stat().st_size if path.exists() else p.stat().st_size if p.exists() else 0,**row,**kw))
    try:
        guard()
        path.parent.mkdir(exist_ok=True,parents=True)
        if not path.exists():
            with opts() as s:
                for i in range(4):
                    try:
                        with p.open('ab') as fp:
                            off=p.stat().st_size
                            due=[0]
                            def emit(chunk):
                                fp.write(chunk)
                                if time.time()>due[0]:
                                    tick('running')
                                    due[0]=time.time()+4
                            if off<row['size']:get(s,row,off,row['size'],emit)
                        break
                    except Halt:raise
                    except Exception:
                        if i==3:raise
                        time.sleep(2**i)
            assert p.stat().st_size==row['size']
            sha=digest(p,row['sha'])
            p.replace(path)
        else:
            assert path.stat().st_size==row['size']
            sha=digest(path,row['sha'])
        tick('complete',sha256=sha)
        return True
    except Exception as e:
        tick('blocked',reason=str(e) if isinstance(e,Halt) else type(e).__name__)
        return False
if __name__=='__main__':
    import concurrent.futures as cf
    with (X/'early.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with cf.ThreadPoolExecutor(2) as ex:
            print(list(ex.map(single,[cifar,annotations])),flush=True)
