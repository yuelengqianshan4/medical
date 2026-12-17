from public1 import *
import signal
old=1269760
second=1282534
def ours(pid,filename):
    p=Path('/proc')/str(pid)
    return p.exists() and (p/'cwd').resolve()==X and (p/'cmdline').read_bytes().split(b'\0')[-2]==filename.encode()
def paused(pid):
    return any(x.startswith('State:') and 'T (stopped)' in x for x in (Path('/proc')/str(pid)/'status').read_text().splitlines())
assert ours(old,'public1.py') and paused(old) and ours(second,'cifar_recover.py') and not paused(second)
success=False
try:
    os.kill(second,signal.SIGSTOP)
    time.sleep(.25)
    assert paused(second) and paused(old)
    guard()
    name,rev,files=json.loads(Path('tar_lookups.json').read_bytes())['hits'][0]
    u='https://hf-mirror.com/datasets/'+name+'/resolve/'+rev+'/cifar-100-python.tar.gz'
    with opts() as s,s.get(u,headers={'Range':'bytes=0-131071'},stream=True,timeout=(9,10)) as r:
        print('header',r.status_code,r.headers.get('Content-Range'),flush=True)
        assert r.status_code==206 and r.headers['Content-Range'].endswith('/169001437')
        buf=next(r.iter_content(131072))
        time.sleep(.034)
        with Path(cifar['path']+'.partial').open('rb') as f:assert buf==f.read(len(buf))
    alt=Path(cifar['path']+'.hf')
    assert single(dict(cifar,source=u,path=str(alt)))
    assert digest(alt,cifar['sha'])
    assert ours(old,'public1.py') and paused(old) and ours(second,'cifar_recover.py') and paused(second)
    record=json.loads(Path(X/(alt.name+'.json')).read_bytes())
    record.update(path=cifar['path'],initial_pid=old)
    alt.replace(Path(cifar['path']))
    os.kill(second,signal.SIGKILL)
    os.kill(old,signal.SIGKILL)
    atom(X/'cifar-100-python.tar.gz.json',record)
    success=True
    print('verified',record['sha256'],flush=True)
finally:
    if not success and ours(second,'cifar_recover.py') and paused(second):
        os.kill(second,signal.SIGCONT)
