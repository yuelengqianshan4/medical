"""Audit fine routes of the final Arm 3 checkpoint once on the Stage-0 lesion manifest."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent/'v3'),str(HERE.parent/'infra')]
from amr_audit import _manifest, _stage0_helpers, _prepared_batches, STRATA, PASSES, MANIFEST_SHA
from data_stage import resolve_data_dir
from models import build_model
from pilot_runner import atomic_json

OUT = Path('/data2/primus-baseline/loop-v2/stage1')
OLD = OUT.parent / 'stage0/focusloop_stage0.json'


def main():
    result_path = OUT/'arm3/router40.json'
    if result_path.is_file():
        if json.loads(result_path.read_text()).get('status') == 'complete':
            return
    t = time.monotonic()
    from types import SimpleNamespace
    data = Path(resolve_data_dir()).resolve()
    if not data.is_relative_to('/dev/shm/loop_v2_kits23'):
        raise RuntimeError('Missing RAM-staged crop data')
    records,_ = _manifest(OLD)
    old = _stage0_helpers(SimpleNamespace(data_dir=data), HERE.parent/'stage0_focusloop.py')
    v3 = json.loads((OUT.parent/'v3/stage0_v3.json').read_text())['amr']['result']
    init = v3['audit40']['settings']['beta=0.75,lambda_sem=0']['mean_over_adaptive_passes']
    device = torch.device('cuda',0)
    model = build_model(3,device)
    ck = torch.load(OUT/'arm3/checkpoint_final.pt',map_location='cpu',weights_only=True,mmap=True)
    model.load_state_dict(ck['model'],strict=True)
    del ck
    model.eval().requires_grad_(False)
    route = torch.compile(model.routes,mode='default',fullgraph=True,dynamic=False)
    rows = {}
    part = OUT/'arm3/router40_progress.json'
    if part.is_file():
        rows = json.loads(part.read_text())['per_case']
    todo = [r for r in records if r['case'] not in rows]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for cohort in _prepared_batches(todo,old,2,4):
            image = torch.cat([c[0] for c in cohort]).to(device)
            routes = torch.stack(route(image)).cpu().numpy()
            for j,(_,counts,meta) in enumerate(cohort):
                case = meta['case']
                stages = {}
                for i,p in enumerate(PASSES):
                    indices = routes[i,j]
                    if indices.size != 1536 or np.unique(indices).size!=1536:
                        raise ValueError(f'Unexpected fine route for {case} {p}')
                    counts_at = {}
                    for s in STRATA:
                        hit = int(counts[s][indices].sum(dtype=np.int64)) if counts[s] is not None else None
                        n = meta['strata'][s]['target_voxels']
                        counts_at[s] = {'hits':hit,'target':n,'recall':hit/n if n else None}
                    stages[p] = counts_at
                rows[case] = {'crop':meta['record'],'passes':stages}
            atomic_json(part,{'completed_cases':len(rows),'per_case':rows})
    if len(rows)!=40:
        raise ValueError('Incomplete forty-patient audit')
    def pool(passes,s):
        obs = [r['passes'][p][s] for r in rows.values() for p in passes]
        num = sum(x['hits'] or 0 for x in obs)
        den = sum(x['target'] or 0 for x in obs)
        return {'hits':num,'target':den,'recall':num/den if den else None}
    mean = {s:pool(PASSES,s) for s in STRATA}
    result = {'status':'complete','cases':len(rows),'k_fine':1536,'manifest_sha256':MANIFEST_SHA,
              'aggregation':'micro target voxels, summed over patients and each of r2,r3,r4',
              'source_checkpoint':str(OUT/'arm3/checkpoint_final.pt'),'per_case':rows,
              'per_pass':{p:{s:pool([p],s) for s in STRATA} for p in PASSES},
              'three_pass_pooled':mean,'zero_training_pooled':{s:init[s]['pooled_recall'] for s in STRATA},
              'delta_percentage_points':{s:100*(mean[s]['recall']-init[s]['pooled_recall']) for s in STRATA},
              'router_parameter_count':sum(x.numel() for x in model.router.parameters()),
              'router_weight_l2':float(model.router.weight.float().norm()),
              'learned_beta':model.beta.detach().float().cpu().tolist(),'wall_seconds':time.monotonic()-t}
    atomic_json(result_path,result)
    print('Completed trained Arm 3 routing audit on 40 manifest crops',flush=True)


if __name__ == '__main__':
    main()
