"""Local R4 JSON/log follower. No weights, spectra tensors, CT features or patient data files."""
import fcntl,time,os,sys,subprocess,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
R=HERE.parent
lock=(HERE/'mirror.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def read(p):
    return json.loads(p.read_bytes()) if p.is_file() else {}
def fetch():
    subprocess.run(['rsync','-rtz','--timeout=45','-e','ssh -a -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=9',
        '--include=*/','--include=*.json','--include=*.log','--exclude=*',
        'A6000s:/data2/primus-baseline/loop-v2/com_loop_kv/r4/',str(R)+'/'],timeout=75,check=True)
print('mirror',os.getpid(),flush=True)
def main():
    while True:
        try:
            fetch()
            s=read(R/'r4_status.json')
            print(int(time.time()),s.get('status'),s.get('phase'),s.get('child'),s.get('gpu',{}).get('temp_c'),flush=True)
            if '--once' in sys.argv or (s.get('released') and s.get('status')=='complete' and (R/'handoff.json').exists()):
                fetch()
                return
        except (ValueError,OSError,subprocess.SubprocessError) as e:
            print('sync retry',repr(e),flush=True)
        time.sleep(22)
if __name__=='__main__':main()

