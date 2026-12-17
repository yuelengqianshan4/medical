"""CT-RATE validated, revision-pinned download. Only writes inside the selected /data2 volume."""
import concurrent.futures as cf
import os,sys,json,threading,queue,shutil,hashlib,time,datetime,fcntl,struct,stat,re,signal,zlib
from pathlib import Path
from urllib.parse import urlsplit,urljoin
os.umask(0o077)
ROOT=Path('/data2/primus-baseline/datasets/ctrate_valid_fixed_3039')
CTRL=ROOT/'.download'
MAN=CTRL/'ctrate_full3039_valid_fixed_manifest.json'
SHA='23b7b2ed13958a283e9649cbd8b4531df6f90001d2fad61e82d5795933ac0a63'
REV='7d13bc33e987314ed0fbf285ae324fbcab6c99b3'
REPO='ibrahimhamamci/CT-RATE'
END='https://hf-mirror.com'
FIRST='dataset/valid_fixed/valid_1/valid_1_a/valid_1_a_1.nii.gz'
TASK='com-loop-ctrate-full3039-a6000s-dl'
OUT=ROOT/'ctrate_full3039_download_status.json'
GI=2**30
MI=2**20
PAR=4
BPS=4*MI
class Refusal(Exception): pass
class Again(Exception): pass
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def verify(v,code):
    if not v: raise Refusal(code)
def space():
    return (shutil.disk_usage('/').free,shutil.disk_usage('/data2').free)
def check(a,b):
    verify(a>=20*GI,'ROOT_FREE_BELOW_20_GIB')
    verify(b>=20*GI,'DATA2_FREE_BELOW_20_GIB')
def atomic(path,d):
    tmp=path.with_suffix('.tmp.'+str(os.getpid()))
    with tmp.open('x') as f:
        json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    os.replace(tmp,path)
def get_list(p):
    data=p.read_bytes()
    verify(hashlib.sha256(data).hexdigest()==SHA,'LIST_SHA')
    m=json.loads(data)
    items=m['required_csv']+m['volumes']
    verify(m['repository']==REPO and m['revision']==REV and len(m['required_csv'])==3 and len(m['volumes'])==3039 and len({x['path'] for x in items})==3042,'MANIFEST_COUNTS')
    verify(all(x['size']>0 and x['path'].startswith('dataset/') and '..' not in x['path'] for x in items) and sum(x['size'] for x in items)==504549706429,'MANIFEST_SIZES')
    verify(m['volumes'][0]['path']==FIRST,'FIRST_VOLUME')
    return m
def header(fname,b):
    if fname.endswith('.csv'):
        head=b.split(b'\n',1)[0].lower()
        verify(b',' in head and b'volume' in head and b'html' not in head,'NOT_OFFICIAL_CSV')
        return
    try:
        h=zlib.decompressobj(16+zlib.MAX_WBITS).decompress(b,352)
    except zlib.error: raise Refusal('GZIP_HEADER')
    verify(len(h)>=348 and (int.from_bytes(h[:4],'little')==348 or int.from_bytes(h[:4],'big')==348) and h[344:347]==b'n+1','NIFTI_HEADER')
def verify_existing(path,size):
    verify(path.is_file() and not path.is_symlink() and path.stat().st_size==size,'CLOSED_FILE_SIZE')
    with path.open('rb') as f:header(path.name.split('.part')[0],f.read(65536))
def response_meta(r,size,offset,probe):
    if r.status_code in (401,403):raise Refusal('HTTP_'+str(r.status_code)+'_'+('GatedRepo' if r.headers.get('X-Error-Code')=='GatedRepo' else 'ACCESS_DENIED'))
    if r.status_code in (408,425,429,500,502,503,504):raise Again('HTTP_'+str(r.status_code))
    if r.status_code not in (206,200): raise Refusal('HTTP_'+str(r.status_code))
    verify(r.headers.get('Content-Encoding','identity') in ('identity',''),'ENCODING')
    if r.status_code==206:
        match=re.fullmatch('bytes ([0-9]+)-([0-9]+)/([0-9]+)',r.headers.get('Content-Range',''))
        verify(match and int(match[1])==offset and int(match[3])==size and int(match[2])<size,'INVALID_CONTENT_RANGE')
        if not probe:verify(int(match[2])==size-1,'PARTIAL_RANGE_RESPONSE')
    elif r.headers.get('Content-Length'):
        verify(int(r.headers['Content-Length'])==size,'WRONG_CONTENT_LENGTH')
def start_response(sess,item,offset=0,probe=False):
    name,size=item['path'],item['size']
    url=END+'/datasets/'+REPO+'/resolve/'+REV+'/'+name
    expected=None
    for i in range(7):
        parts=urlsplit(url)
        verify(parts.scheme=='https' and parts.hostname and not parts.username and not parts.password,'UNSAFE_REDIRECT')
        h={'Accept-Encoding':'identity'}
        if probe:h['Range']='bytes=0-65535'
        elif offset:h['Range']='bytes='+str(offset)+'-'
        # Credentials are never attached to storage or redirected requests.
        if i==0:
            verify(parts.netloc=='hf-mirror.com','INVALID_ENDPOINT')
            h['Authorization']='Bearer '+auth()
        r=sess.get(url,stream=True,allow_redirects=False,headers=h,timeout=(12,50))
        if r.is_redirect:
            with r:
                sha=r.headers.get('X-Linked-ETag','').strip('"')
                if re.fullmatch('[0-9a-f]{64}',sha):expected=sha
                url=urljoin(url,r.headers['Location'])
                continue
        try:
            response_meta(r,size,offset,probe)
            return r,expected
        except BaseException:
            r.close()
            raise
    raise Refusal('REDIRECT_LIMIT')
def auth():
    from huggingface_hub import get_token
    t=get_token()
    verify(t and not any(c.isspace() for c in t),'HF_LOGIN_NOT_VISIBLE')
    return t
def session():
    import requests
    s=requests.Session()
    s.trust_env=False
    return s
def error_kind(ex):
    return str(ex) if isinstance(ex,(Refusal,Again)) else type(ex).__name__
def first_probe(m):
    v=m['volumes'][0]
    started=time.monotonic()
    with session() as s:
        r,etag=start_response(s,v,probe=True)
        with r:
            data=next(r.iter_content(65536),b'')
            header(v['path'],data)
            return dict(method='GET',file=v['path'],http_status=r.status_code,verified_nifti_gzip_header=True,read_bytes=len(data),expected_size=v['size'],elapsed_s=round(time.monotonic()-started,3),stamp=now(),etag_available=bool(etag))
from http.client import IncompleteRead
from urllib3.exceptions import IncompleteRead as PoolIncompleteRead, ReadTimeoutError, ProtocolError
from requests.exceptions import ChunkedEncodingError, ReadTimeout, ConnectionError as RequestConnectionError
TRANSIENT=(ChunkedEncodingError,IncompleteRead,PoolIncompleteRead,ReadTimeout,ReadTimeoutError,ProtocolError,RequestConnectionError,TimeoutError,ConnectionResetError)
class Job:
    def __init__(self,m):
        self.m=m
        self.stop=threading.Event()
        self.mu=threading.RLock()
        self.begin=time.monotonic()
        self.next_check=0
        self.at=0
        self.oldbytes=0
        self.active={}
        self.retries=0
        self.bytes=0
        self.network=0
        self.done_vol=0
        self.done_csv=0
        self.reason=None
        self.minfree=list(space())
        self.todo=queue.Queue()
        self.d=dict(task_id=TASK,selected_host='A6000s',target_path=str(ROOT),repository=REPO,revision=REV,endpoint=END,manifest=dict(file=str(MAN),sha256=SHA,local_file='outputs/engineer/com-loop-clean/ctrate_full3039_valid_fixed_manifest.json',volume_count=3039,required_csv=m['required_csv'],total_bytes=m['total_bytes']),pid=os.getpid(),download_pid=None,download_in_progress=False,expected_volumes=3039,expected_csv=3,started_utc=now(),state_interval_s=5,threads=PAR,limit_mib_s_per_thread=BPS//MI,nice=os.nice(0),io_class='idle',gpu_used=False,evaluation_started=False,cache=os.environ['HF_HUB_CACHE'],tmp=os.environ['TMPDIR'],root_free_start_bytes=self.minfree[0],data2_free_start_bytes=self.minfree[1],root_stop_gib=20,data2_stop_gib=20,status='checking',verified_volume_samples=[],completed_csv_paths=[],resume_policy='Pinned revision, persistent adjacent .part, range requests and atomic rename',integrity='Manifest length and binary format. LFS digest verified when supplied by endpoint.',sha256_verified_files=0)
    def trip(self,reason):
        with self.mu:
            if not self.reason:self.reason=reason
            self.stop.set()
    def guard(self):
        if self.stop.is_set(): raise Refusal('STOP')
        t=time.monotonic()
        if t>self.next_check:
            with self.mu:
                a,b=space()
                self.minfree[0]=min(self.minfree[0],a)
                self.minfree[1]=min(self.minfree[1],b)
                check(a,b)
                verify(b>=20*GI+64*MI,'PROJECTED_DATA2_LOW')
                self.next_check=t+1
    def publish(self,state):
        with self.mu:
            t=time.monotonic()
            a,b=space()
            rate=(self.network-self.oldbytes)/(t-self.at) if self.at and t>self.at else 0.
            self.d.update(updated_utc=now(),timestamp=time.time(),status=state,reason=self.reason,root_free_bytes=a,data2_free_bytes=b,root_free_delta_bytes=a-self.d['root_free_start_bytes'],root_free_min_bytes=min(self.minfree[0],a),data2_free_min_bytes=min(self.minfree[1],b),root_free_gib=round(a/GI,4),data2_free_gib=round(b/GI,4),total_files=3039,downloaded_files=self.done_vol,downloaded_volumes=self.done_vol,completed_csv=self.done_csv,downloaded_bytes=self.bytes,network_bytes_this_run=self.network,rate_bytes_per_second=round(rate,2),mean_mib_s=round(self.network/max(t-self.begin,.01)/MI,4),inflight=self.active,retries=self.retries,download_pid=os.getpid() if state=='running' else None,download_in_progress=state=='running')
            self.at=t
            self.oldbytes=self.network
            atomic(OUT,self.d)
    def closed(self,item,full):
        with self.mu:
            key=item['path']
            self.bytes+=item['size']
            self.active.pop(key,None)
            if key.endswith('.csv'):
                self.done_csv+=1
                self.d['completed_csv_paths'].append(key)
            else:
                self.done_vol+=1
                if len(self.d['verified_volume_samples'])<6:self.d['verified_volume_samples'].append(dict(path=key,bytes=item['size'],sha256=full,verified_utc=now()))
    def setup(self):
        items=self.m['required_csv']+[self.m['volumes'][0]]+sorted(self.m['volumes'][1:],key=lambda z:z['size'])[:3]
        initial=set(i['path'] for i in items)
        for j in self.m['volumes']:
            if j['path'] not in initial:items.append(j)
        for i in items:
            self.guard()
            p=ROOT/i['path']
            verify(p.resolve()==p,'UNSAFE_TARGET')
            if p.exists():
                verify_existing(p,i['size'])
                self.closed(i,None)
            else:self.todo.put(i)
    def fetch(self,sess,item):
        self.guard()
        name=item['path']
        size=item['size']
        dest=ROOT/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        part=dest.with_name(dest.name+'.part')
        verify(not part.is_symlink() and part.resolve()==part and dest.parent.stat().st_dev==ROOT.stat().st_dev,'UNSAFE_PART_PATH')
        offset=part.stat().st_size if part.exists() else 0
        verify(0<=offset<=size,'OVERSIZE_PART')
        digest=hashlib.sha256()
        if offset:
            with part.open('rb') as f:
                for b in iter(lambda:f.read(MI),b''):
                    self.guard()
                    digest.update(b)
        with self.mu:
            reserved=sum(v['expected_bytes']-v['written_bytes'] for k,v in self.active.items() if k!=name)
            a,b=space()
            check(a,b)
            verify(b-reserved-(size-offset)-64*MI>=20*GI,'PROJECTED_DATA2_LOW')
            self.active[name]=dict(expected_bytes=size,written_bytes=offset,resumed_from=offset)
        exp=None
        if offset<size:
            r,exp=start_response(sess,item,offset=offset)
            with r,part.open('ab',buffering=MI) as f:
                skip=offset if r.status_code==200 else 0
                started=time.monotonic()
                moved=0
                for chunk in r.iter_content(256*1024):
                    self.guard()
                    moved+=len(chunk)
                    with self.mu:self.network+=len(chunk)
                    if skip:
                        n=min(len(chunk),skip)
                        skip-=n
                        chunk=chunk[n:]
                    if chunk:
                        verify(offset+len(chunk)<=size,'SIZE_OVERFLOW')
                        if offset==0:header(name,chunk)
                        f.write(chunk)
                        digest.update(chunk)
                        offset+=len(chunk)
                        with self.mu:self.active[name]['written_bytes']=offset
                    delay=moved/BPS-(time.monotonic()-started)
                    if delay>0:self.stop.wait(delay)
        if offset!=size:raise Again('SHORT_READ')
        verify_existing(part,size)
        dg=digest.hexdigest()
        if exp:
            verify(exp==dg,'SHA256_MISMATCH')
            with self.mu:self.d['sha256_verified_files']+=1
        self.guard()
        os.replace(part,dest)
        with self.mu:
            with (CTRL/'completed.jsonl').open('a') as rec:
                print(json.dumps(dict(path=name,size=size,sha256=dg,verified_lfs_sha=bool(exp),closed=now())),file=rec)
            self.closed(item,dg)
    def retry(self,name,fn):
        failures=0
        delay=15
        while True:
            self.guard()
            written=self.active.get(name,{}).get('written_bytes',0)
            try:
                return fn()
            except Refusal:raise
            except Exception as e:
                if isinstance(e,OSError) and e.errno in (28,13,30,122):raise
                if not isinstance(e,TRANSIENT+(Again,)):
                    failures+=1
                    if failures>=6:raise
                with self.mu:
                    if self.active.get(name,{}).get('written_bytes',0)>written:delay=15
                    self.retries+=1
                    self.d['last_retry']=dict(path=name,reason=error_kind(e),at=now(),backoff_s=delay)
                self.stop.wait(delay)
                delay=min(30,2*delay)
    def thread(self):
        try:
            with session() as sess:
                while not self.stop.is_set():
                    try:item=self.todo.get_nowait()
                    except queue.Empty:return
                    self.retry(item['path'],lambda:self.fetch(sess,item))
        except BaseException as e:self.trip(error_kind(e))
    def run(self):
        signal.signal(signal.SIGTERM,lambda *args:self.trip('SIGTERM'))
        signal.signal(signal.SIGINT,lambda *args:self.trip('SIGINT'))
        self.publish('checking')
        try:
            self.guard()
            gate=Path('/data2/primus-baseline/datasets/batch1/batch1_status.json')
            self.d.update(batch1_signal=str(gate))
            while True:
                self.guard()
                try:
                    earlier=json.loads(gate.read_bytes())
                except (FileNotFoundError,ValueError):earlier={}
                self.d.update(batch1_status=earlier.get('status','pending'),batch1_workers=earlier.get('workers_active'))
                if earlier.get('status') in ('complete','blocked') and earlier.get('workers_active')==0:break
                self.publish('waiting_batch1')
                self.stop.wait(8)
            self.begin=time.monotonic()
            self.d.update(transfer_stage_started=now())
            self.publish('checking')
            self.guard()
            self.d['access_probe']=self.retry(FIRST,lambda:first_probe(self.m))
            self.setup()
            self.publish('running')
            with cf.ThreadPoolExecutor(max_workers=PAR) as ex:
                fs=[ex.submit(self.thread) for i in range(PAR)]
                while any(not f.done() for f in fs):
                    try:
                        if not self.stop.is_set():self.guard()
                        if time.monotonic()-self.at>5:self.publish('stopping' if self.stop.is_set() else 'running')
                    except BaseException as e:self.trip(error_kind(e))
                    time.sleep(.5)
            verify(self.done_vol==3039 and self.done_csv==3 and self.bytes==self.m['total_bytes'],'INCOMPLETE')
        except BaseException as e:self.trip(error_kind(e))
        state='complete' if not self.reason else 'blocked' if ('HTTP_40' in self.reason or self.reason.startswith('HF_')) else 'stopped'
        self.publish(state)
        print(state,self.reason,self.done_vol,self.done_csv,flush=True)
        return 1 if self.reason else 0
DISK_STOPS={'ROOT_FREE_BELOW_20_GIB','DATA2_FREE_BELOW_20_GIB','PROJECTED_DATA2_LOW'}
def supervise(m):
    attempt=0
    while True:
        job=Job(m)
        job.d.update(supervised=True,restarts=attempt,retry_bounds_s=[15,30])
        rc=job.run()
        if rc==0 or job.reason in DISK_STOPS or job.reason in ('SIGINT','SIGTERM'):
            return rc
        delay=15 if attempt==0 or job.network else 30
        job.d.update(restart_in_s=delay)
        job.publish('retrying' if not job.reason.startswith(('HTTP_40','HF_')) else 'blocked')
        time.sleep(delay)
        attempt+=1

def main():
    verify(os.getcwd()==str(CTRL) and Path(__file__).resolve().parent==CTRL and ROOT.resolve()==ROOT,'DIR')
    disk=Path('/data2').stat().st_dev
    verify(ROOT.stat().st_dev==disk!=Path('/').stat().st_dev and CTRL.stat().st_dev==disk,'UNSAFE_DEVICE')
    for key in ['TMPDIR','TMP','TEMP','HOME','HF_HOME','HF_HUB_CACHE','HF_XET_CACHE','XDG_CACHE_HOME']:
        p=Path(os.environ[key])
        verify(p.resolve()==p and Path('/data2') in p.parents,'BAD_CACHE')
    verify(not os.environ['CUDA_VISIBLE_DEVICES'] and os.environ['HF_ENDPOINT']==END and os.nice(0)==19,'PRIORITY')
    with (CTRL/'download.lock').open('a') as lock:
        if sys.argv[1:]!=['--selfcheck']:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m=get_list(MAN)
        if sys.argv[1:]==['--selfcheck']:
            check(20*GI,20*GI)
            for f in [(20*GI-1,90*GI),(20*GI,20*GI-1)]:
                try:check(*f)
                except Refusal:continue
                raise AssertionError
            class Resp:
                status_code=206
                headers={'Content-Range':'bytes 5-19/20'}
            response_meta(Resp,20,5,False)
            try:response_meta(Resp,20,6,False)
            except Refusal:pass
            else:raise AssertionError
            from unittest.mock import Mock,patch
            job=Job(m)
            job.stop.wait=Mock()
            seq=[Again('HTTP_502'),Again('HTTP_503'),Again('HTTP_504'),ChunkedEncodingError(),RequestConnectionError(),IncompleteRead(b''),ReadTimeout()]*2+[123]
            assert job.retry('sample',Mock(side_effect=seq))==123
            assert [c.args[0] for c in job.stop.wait.call_args_list]==[15]+[30]*13
            with patch(__name__+'.space',return_value=(21*GI,20*GI+65*MI)):
                job.active['busy']=dict(expected_bytes=2*MI,written_bytes=0)
                try:job.retry('test',lambda:job.fetch(None,dict(path='test',size=MI)))
                except Refusal as e:assert str(e)=='PROJECTED_DATA2_LOW'
                else:raise AssertionError
            assert job.retries==14
            with patch(__name__+'.Job') as make, patch('time.sleep') as sleep:
                a,b,c=Mock(reason='HTTP_502',network=0),Mock(reason='ConnectionError',network=0),Mock(reason=None)
                a.run.return_value=b.run.return_value=1
                c.run.return_value=0
                make.side_effect=[a,b,c]
                assert supervise(m)==0 and [v.args[0] for v in sleep.call_args_list]==[15,30]
                a.reason='PROJECTED_DATA2_LOW'
                make.side_effect=[a]
                assert supervise(m)==1
            print('retry recovery and inflight disk reservation passed')
            print('manifest, device, range, both filesystem cutoffs OK',len(m['volumes']),space())
            return 0
        verify(not sys.argv[1:],'INVALID_OPTION')
        return supervise(m)
if __name__=='__main__':
    try:ret=main()
    except BaseException as e:
        print('safe_exit',error_kind(e))
        ret=1
    sys.exit(ret)
