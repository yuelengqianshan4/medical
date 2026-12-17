from pathlib import Path
import sys,fcntl,os,json
root=Path(__file__).resolve().parent
with (root/'sync.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    d=json.loads((root.parent/'ctrate_full3039_download_status.json').read_bytes())
    if d.get('pid')!=2888277 or d.get('reason') not in ('PROJECTED_DATA2_LOW','DATA2_FREE_BELOW_35_GIB'):sys.exit(0)
os.execv(sys.executable,[sys.executable,'-Bu',str(root/'sync3039.py')])
