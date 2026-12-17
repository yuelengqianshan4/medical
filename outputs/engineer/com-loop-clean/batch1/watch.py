import time,subprocess,json,os,fcntl
from pathlib import Path
d=Path(__file__).resolve().parent
os.chdir(d)
def sync():
    subprocess.run(['rsync','-rtz','--timeout=50','-e','ssh -a -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=12','--rsync-path=nice -n 19 ionice -c 3 rsync','--include=/*.json','--include=/*.log','--exclude=*','A6000s:/data2/primus-baseline/datasets/batch1/',str(d)+'/'],check=True,timeout=75)
with (d/'watch.lock').open('a') as lk:
    fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            sync()
            x=json.loads((d/'batch1_status.json').read_bytes())
            print(time.time(),x['status'],x['current'],x['downloaded_bytes'],x['workers_active'],flush=True)
            if x['status'] in ('complete','blocked') and x['workers_active']==0:break
        except Exception as e:print('retry',type(e).__name__,flush=True)
        time.sleep(28)
