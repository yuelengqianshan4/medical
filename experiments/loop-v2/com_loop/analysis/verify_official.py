"""CPU audit used for the R2 archive. Run from com_loop with runtime.sh sourced."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from com_model import *
from folddata import *
import benchmark as b
import time
from threadpoolctl import threadpool_limits
assert os.environ["CUDA_VISIBLE_DEVICES"]==""
b.DEVICE="cpu"
t=time.monotonic()
rows,f,c,r=b._cohort(lambda:None)
print('CPU frozen archive and report tower ok',time.monotonic()-t,flush=True)
with threadpool_limits(1):
 row,draws=b._score(OUT/'ctrate_Official_CRM_cpu_audit.npz',f,c)
assert not torch.cuda.is_initialized()
write('r2_official_cpu_check.json',dict(status='complete',scope='independent CPU evaluator check only, no model selection',source_archive=r['official_sha256'],runtime_s=time.monotonic()-t,
 points=row['points'],ci95=row['ci95'],folds=row['folds'],patients=r['patients'],n_volumes=len(rows),text=r['text'],file_sha256=row['archive_sha256']))
print({k:v for k,v in row['points'].items() if '/' not in k})