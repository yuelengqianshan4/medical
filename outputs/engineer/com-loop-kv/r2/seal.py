"""Bind the tested source and parameters before automatically enabling the pilot."""
from binding import *
assert not os.getenv('CUDA_VISIBLE_DEVICES')
d=load('gate_cpu.json')
assert d['synthetic_only'] and d['input_size']==32 and d['gpu_bytes']==0
assert d['code']==branch_id() and d['r1_code']==shared.code_id()
assert d['status']=='passed' and d['criteria_test'] and d['synthetic_p3_gate']
assert d['results']['serial']['forward_bitwise'] and d['results']['serial']['input_grad_bitwise']
assert all(d['results'][s]['forward_bitwise'] and d['results'][s]['input_grad_rel']<1e-5 for s in ['P0','P0diag','P0_ax','P0_qkv'])
for p in HERE.glob('*.py'):compile(p.read_text(),str(p),'exec')
state=load(X/'pilot_watch.json')
assert state['status'] not in ('stopped','complete')
assert Path('/proc/%s'%state['pid']).exists()
d.update(armed=True,supervisor=state['pid'],locked_inputs='24 clean monitors, GPU only; P3 conditional 12 active training controls',
         chain=['kv_diagnostics_r1.json','pilot1_gate1a.json'],enable_time=time.time())
write('gate_ready.json',d)
print('READY',state['pid'],d['code'],flush=True)
