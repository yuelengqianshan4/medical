"""Mirror only the authorized small transfer status, never datasets or credentials."""
from pathlib import Path
import time,os,json,subprocess,fcntl,sys,datetime
HERE=Path(__file__).resolve().parent
DST=HERE.parent/'ctrate_full3039_download_status.json'
base='/data2/primus-baseline/datasets/ctrate_valid_fixed_3039'
remote=base+'/'+DST.name
def main():
    lock=(HERE/'sync.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            req=subprocess.run(['ssh','-a','-o','StrictHostKeyChecking=yes','-o','BatchMode=yes','-o','ConnectTimeout=12','A6000s','nice -n 19 ionice -c 3 cat '+remote],capture_output=True,timeout=24,check=True)
            assert len(req.stdout)<128000
            d=json.loads(req.stdout)
            assert d['task_id']=='com-loop-ctrate-full3039-a6000s-dl' and d['manifest']['sha256']=='23b7b2ed13958a283e9649cbd8b4531df6f90001d2fad61e82d5795933ac0a63' and d['target_path']==base
            d.update(progress_monitor_running=d['status'] in ('checking','running','stopping','waiting_batch1','retrying') or (d.get('supervised',False) and d['status'] in ('stopped','blocked') and d.get('reason') not in ('ROOT_FREE_BELOW_20_GIB','DATA2_FREE_BELOW_20_GIB','PROJECTED_DATA2_LOW','SIGINT','SIGTERM')),synced_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sync_interval_s=60,local_sync_pid=os.getpid())
            tmp=HERE/'status_pending.json'
            tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
            os.replace(tmp,DST)
            print(d['updated_utc'],d['status'],d['downloaded_volumes'],d['completed_csv'],round(d['mean_mib_s'],3),flush=True)
            if not d['progress_monitor_running'] or '--once' in sys.argv:return
        except Exception as ex:
            print('sync',type(ex).__name__,flush=True)
            if '--once' in sys.argv:raise SystemExit(1)
        time.sleep(60)
if __name__=='__main__':main()
