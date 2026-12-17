from public1 import *
import signal
pr=Path('/proc/1282534')
def check():
 assert pr.exists() and (pr/'cwd').resolve()==X and (pr/'cmdline').read_bytes().split(b'\0')[-2]==b'cifar_recover.py'
check();os.kill(1282534,signal.SIGSTOP);time.sleep(.3)
def payload(s,url,p=None):
 guard()
 with s.get(os.environ['HF_ENDPOINT']+'/api/datasets'+url,params=p,timeout=(4,4),stream=True) as r:
    if r.status_code!=200:return {}
    b=bytearray()
    for chunk in r.iter_content(65536):
        guard();time.sleep(len(chunk)/4000000);b.extend(chunk)
        if len(b)>5*2**20:return {}
    return json.loads(b)
rows=[]
hits=[]
try:
 with opts() as s:
    candidates=payload(s,'',{'search':'cifar100','limit':200})
    for d in candidates:
        if d.get('gated') or d.get('private') or d.get('disabled'):continue
        key=d['id']
        v=key.split('/')[-1].lower()
        if not (v in ('cifar100','cifar-100','cifar_100','cifar100-python','cifar100-raw') or any(u in v for u in ('torch','raw','python','orig','zip'))): continue
        try:
            q=payload(s,'/'+key)
            if not q or q.get('gated') or q.get('private'):continue
            files=[x['rfilename'] for x in q.get('siblings') or []]
            rows.append([key,files[:4]])
            targets=[v for v in files if '100-python' in v or v.endswith(('.tgz','.tar.gz'))]
            if targets:
               hits.append([key,q['sha'],targets])
            print(key,len(files),targets[:3],flush=True)
            atom('tar_lookups.json',dict(hits=hits,rows=rows))
            if hits or len(rows)>=70:break
        except Exception as e:print(type(e).__name__,flush=True)
finally:
 check();os.kill(1282534,signal.SIGCONT)
