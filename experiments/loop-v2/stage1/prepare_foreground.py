"""Read staged label masks once to index the three atomic KiTS classes."""
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

import blosc2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'infra'))
from data_stage import resolve_data_dir, DATASET

OUT = Path('/data2/primus-baseline/loop-v2/stage1/fg_atomic_v1')


def index_case(case, data):
    image = blosc2.open(str(data/(case+'_seg.b2nd')),mode='r',dparams={'nthreads':1})
    shape=tuple(int(n) for n in image.shape[1:])
    flat=np.asarray(image[0]).reshape(-1)
    foreground=np.flatnonzero(flat>0)
    labels=flat[foreground]
    arrays={}
    counts={}
    for key in (1,2,3):
        locations=foreground[labels==key]
        n=locations.size
        k=min(n,max(10000,(n+99)//100))
        if k<n:
            rng=np.random.default_rng(np.random.SeedSequence([17,int(case.split('_')[-1]),key]))
            locations=locations[np.sort(rng.choice(n,size=k,replace=False))]
        arrays[str(key)]=locations.astype(np.uint32,copy=False)
        counts[str(key)]={'voxels':int(n),'coordinates':int(k)}
    arrays['shape']=np.array(shape,dtype=np.int64)
    arrays['voxel_counts']=np.array([counts[str(k)]['voxels'] for k in (1,2,3)],dtype=np.int64)
    dest=OUT/(case+'.npz')
    tmp=dest.with_suffix('.tmp.npz')
    np.savez(tmp,**arrays)
    os.replace(tmp,dest)
    return case,counts


if __name__=='__main__':
    start=time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    data=Path(resolve_data_dir()).resolve()
    if not data.is_relative_to('/dev/shm/loop_v2_kits23'):
        raise RuntimeError(f'Expected published RAM staged data: {data}')
    fold=json.loads((DATASET/'splits_final.json').read_text())[0]
    cases=sorted(set(fold['train'])|set(fold['val']))
    if len(cases)!=489:
        raise ValueError('Incorrect training/online-validation case list')
    manifest={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for case,counts in pool.map(lambda c:index_case(c,data),cases):
            manifest[case]=counts
    target=OUT/'manifest.json'
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps({'cases':manifest,'seed':17,'mapping':{'1':'kidney','2':'tumor','3':'cyst'},
        'source':str(data),'wall_seconds':time.monotonic()-start},indent=2)+'\n')
    os.replace(tmp,target)
    print('Foreground coordinate sets:',len(manifest),'cases;',round(time.monotonic()-start,2),'s',flush=True)
