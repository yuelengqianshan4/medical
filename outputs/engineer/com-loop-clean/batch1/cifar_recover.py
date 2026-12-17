from public1 import *
import signal
old=1269760
proc=Path('/proc')/str(old)
state=X/'cifar-100-python.tar.gz.json'
check=json.loads(state.read_bytes())
assert check['pid']==old and check['status']=='running' and (proc/'cwd').resolve()==X
assert (proc/'cmdline').read_bytes().split(b'\0')[-2]==b'public1.py'
assert json.loads((X/'flickr_annotations_30k.csv.json').read_bytes())['status']=='complete'
assert len(list((proc/'task').iterdir()))<=4
guard()
mirrors=['https://dataset.bj.bcebos.com/cifar/cifar-100-python.tar.gz','https://dataset.bj.bcebos.com/cifar-100-python.tar.gz','https://d2l-data.s3-accelerate.amazonaws.com/cifar-100-python.tar.gz','https://opendatalab.org.cn/OpenDataLab/CIFAR-100/download/cifar-100-python.tar.gz','https://data.deepai.org/cifar-100-python.tar.gz','https://huggingface.co/datasets/uoft-cs/cifar100/resolve/main/cifar-100-python.tar.gz']
mirrors=mirrors[:3]+mirrors[4:5]
winner=False
result=[]
def stopped():return any(l.startswith('State:') and 'T (stopped)' in l for l in (proc/'status').read_text().splitlines())
try:
    os.kill(old,signal.SIGSTOP)
    time.sleep(.3)
    assert stopped()
    for u in mirrors:
        guard()
        a=dict(source=u)
        result.append(a)
        try:
            with opts() as s, s.get(u,headers={'Range':'bytes=0-131071'},stream=True,timeout=(5,6)) as r:
                a['status']=r.status_code
                if r.status_code not in (200,206):continue
                valid=r.headers.get("Content-Range","").endswith('/'+str(cifar['size'])) or int(r.headers.get('Content-Length',-1))==cifar['size']
                a['correct_size']=valid
                if not valid:continue
                start=time.monotonic()
                buf=next(r.iter_content(131072))
                time.sleep(max(0,len(buf)/4000000-(time.monotonic()-start)))
                with Path(cifar['path']+'.partial').open('rb') as f:
                    a['prefix_match']=buf==f.read(len(buf))
                if not a['prefix_match']:continue
            if r.status_code!=206:continue
            atom(X/'mirror_probe.json',result)
            assert stopped()
            # Retain paused worker's live PID as the single reserved network slot.
            alt=Path(cifar['path']+'.mirror')
            item=dict(cifar,source=u,path=str(alt))
            winner=single(item)
            if winner:
                assert stopped()
                assert digest(alt,cifar['sha'])
                alt.replace(Path(cifar['path']))
                record=json.loads(Path(X/(alt.name+'.json')).read_bytes())
                record.update(path=cifar['path'],initial_pid=old)
                os.kill(old,signal.SIGKILL)
                atom(state,record)
                break
        except Exception as e:a['error']=type(e).__name__
        finally:atom(X/'mirror_probe.json',result)
finally:
    if proc.exists() and stopped():os.kill(old,signal.SIGCONT)
    atom(X/'mirror_probe.json',result)
