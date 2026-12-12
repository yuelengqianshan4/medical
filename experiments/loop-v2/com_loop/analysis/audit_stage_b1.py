"""CPU audit used for the R2 archive. Run from com_loop with runtime.sh sourced."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from folddata import *
import viewcache
b=viewcache._receipt(OUT)
assert b["cache_sha256"]=="a723a558814e2fb7e176c5a9dccda79d6b0e80e7767b67afe944645b66d84a34"
assert not torch.cuda.is_initialized()
with (OUT/viewcache.VIEWS).open("rb") as f:
 for i,h in enumerate(b['per_step_clean_student_sha256']):
  chunk=f.read(viewcache.STEP_BYTES)
  assert len(chunk)==viewcache.STEP_BYTES and hashlib.sha256(chunk).hexdigest()==h[1], i
 assert i==499 and not f.read(1)
with np.load(OUT/viewcache.TARGETS,allow_pickle=False) as d:
 assert d['bank'].shape==(682,768) and d['targets'].shape==(2000,3,768) and (d['mask'].sum(1)==657).all()
 assert np.isfinite(d['targets']).all() and np.isfinite(d['bank']).all()
info=dict(status="verified",cache_sha256=b["cache_sha256"],file_bytes=(OUT/viewcache.VIEWS).stat().st_size,verified_steps=i+1,teacher_forward_count=0,held=b['inputs']['holdout'],manifest_sha=sha(OUT/viewcache.MANIFEST),targets_sha=b['targets_sha256'])
write("stage_b1_r2_reuse.json",info)
print('R2 B1 reuse',b['cache_sha256'],i+1,info['file_bytes'])