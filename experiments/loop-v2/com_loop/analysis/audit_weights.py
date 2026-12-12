"""CPU audit used for the R2 archive. Run from com_loop with runtime.sh sourced."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from folddata import *
assert os.environ['CUDA_VISIBLE_DEVICES']==''
a=json.loads((OUT/'stage_a_folding_audit.json').read_text())
d=json.loads((OUT/'stage_b_train_telemetry.json').read_text())
assert d['phase']=='R2'
best=a["selected_6x2"]
def load(path):
 return torch.load(path,weights_only=True,map_location='cpu',mmap=True)
def core_audit(x,y):
 keys=[k for k in x if k.startswith('core.')]
 assert len(keys) in (28,42)
 ss=drift=peak=0.
 for k in keys:
  base=x[k]
  delta=y[k]-base
  ss+=float(base.square().sum())
  drift+=float(delta.square().sum())
  peak=max(peak,float(delta.abs().max()))
 return {'keys':len(keys),'max_abs':peak,'relative_l2':(drift/ss)**.5,'unchanged':peak==0.}
fork=OUT/'H_6x2_step100_fork.pt'
assert sha(fork)=='6a593405d1dc5f36c04e808e91ac1aa4fd273adc23e008a8a27b190be32a4a72'
s=torch.load(fork,map_location='cpu',weights_only=False,mmap=True)
assert s['next_step']==101
assert all(id not in s['optimizer']['state'] for id in s['optimizer']['param_groups'][-1]['params'])
ref=load(OUT/'checkpoints'/(best+'.pt'))
audit=dict(fork_sha256=sha(fork),step100_core=core_audit(ref,s['model']),step100_core_adam_state=0,source_kind=best,
           prefix_equal=d['arms']['H_6x2']['intervals'][:4]==d['arms']['F_6x2']['intervals'][:4],
           step101=d['arms']['F_6x2']['step101_comparison'],weights={})
assert audit['step100_core']['unchanged'] and audit['prefix_equal']
for arm,e in d['arms'].items():
 if e['status']!='complete':continue
 assert e['endpoint_step']==500 and len(e['intervals'])==20
 assert abs(e["best_cos"]-max([e['holdout_step0']]+[x["holdout_cos"] for x in e['intervals']]))<1.e-9
 row={}
 for dst,field,key in [('endpoint','endpoint','endpoint_sha256'),('peak','best_weight','best_sha256')]:
  p=OUT/e[field]
  assert sha(p)==e[key]
  w=load(p)
  assert all(v.isfinite().all().item() for v in w.values() if torch.is_floating_point(v))
  row[dst]=e[key]
  if arm!='G16':
   c=core_audit(load(OUT/'checkpoints/4x3.pt') if arm=='H_4x3' else ref,w)
   if dst=='endpoint':
    assert c['unchanged']==(arm=='F_6x2'),c
   row[dst+'_core']=c
 audit['weights'][arm]=row
print('AUDIT',[(k,r.get('endpoint_core')) for k,r in audit['weights'].items()])
assert not torch.cuda.is_initialized()
write('r2_weight_audit.json',audit)
