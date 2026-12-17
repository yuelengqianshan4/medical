"""Publish only validated public vision files over SSH to the existing 3090 data mount."""
import os,sys,json,time,hashlib,shutil,subprocess,fcntl
from pathlib import Path
V=Path('/data2/primus-baseline/datasets/vision2d')
S=V.parent/'batch1'
dest='/mnt/data4T-2/ddw/datasets/vision2d'
host='sse3090@192.168.164.199'
ssh=['ssh','-a','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=yes']
remote=['nice','-n','19','ionice','-c','3']
out=S/'vision_3090_handoff.json'
def publish(state,**kw):
    d.update(status=state,updated=time.time(),**kw)
    p=out.with_suffix('.tmp')
    p.write_text(json.dumps(d,indent=2)+'\n')
    p.replace(out)
def ship(keys,limit=4096):
    assert shutil.disk_usage('/data2').free>=80*2**30 and shutil.disk_usage('/').free>=20*2**30
    for k in keys:
        path=V/k
        assert not k.startswith(('/', '-')) and '..' not in k and (path.is_file() or path.is_dir()) and path.resolve()==path
    cmd=['rsync','-rt','--safe-links','--partial-dir=.incoming','--timeout=58','--bwlimit='+str(limit),'--rsync-path=nice -n 19 ionice -c 3 rsync','-e',' '.join(ssh),'--']+keys+[host+':'+dest+'/']
    subprocess.run(cmd,cwd=V,check=True,timeout=550)
def check(probe):
    return subprocess.check_output(ssh+[host,'cd '+dest+' && nice -n 19 ionice -c 3 '+probe],text=True,timeout=50).strip()
def send():
    f=V/'cifar-100-python.tar.gz'
    if f.is_file() and 'cifar100' not in d['done']:
        assert f.stat().st_size==169001437
        with f.open('rb') as fp:md=hashlib.file_digest(fp,'md5').hexdigest()
        assert md=='eb9058c3a382ffc7106e4002c42a8d85'
        ship([f.name])
        assert check('md5sum '+f.name).split()[0]==md
        d['done']['cifar100']=dict(md5=md,bytes=f.stat().st_size)
        publish('waiting')
    for split,count in [('test',1000),('val',1014)]:
        name='flickr30k_'+split
        f=V/(name+'.json')
        if f.is_file() and name not in d['done']:
            vs=json.loads(f.read_bytes())
            assert len(vs)==count and len(set(k['filename'] for k in vs))==count
            assert all(v['split']==split and len(v['captions'])==5 and Path(v['filename']).name==v['filename'] and (V/name/v['filename']).is_file() for v in vs)
            import shlex
            ship([name])
            assert int(check('find '+name+' -type f -name "*.jpg" | wc -l'))==count
            ship([f.name])
            digest=hashlib.sha256(f.read_bytes()).hexdigest()
            assert check('sha256sum '+f.name).split()[0]==digest
            d['done'][name]=dict(records=count,labels_sha256=digest,captions=count*5)
            publish('waiting')
    if len(d['done'])==3:
        publish('complete')
        return True
    publish('waiting')
    return False
lk=(S/'vision_3090.lock').open('a')
fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
d=dict(pid=os.getpid(),gpu_used=False,root=dest,done=json.loads(out.read_bytes())['done'] if out.is_file() else {},started=time.time())
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.nice(0)==19
assert check('pwd -P')==dest
while True:
    try:
        if send():break
    except subprocess.SubprocessError as e:
        publish('waiting_network',reason=type(e).__name__)
        time.sleep(28)
    except BaseException as e:
        publish('blocked',reason=type(e).__name__)
        raise
    time.sleep(7)
