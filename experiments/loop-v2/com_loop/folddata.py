import os, json, hashlib, numpy as np, torch, collections
from pathlib import Path
OUT=Path(os.environ['OUT'])
assert str(OUT)=='/data2/primus-baseline/loop-v2/com_loop'
SRC=OUT.parent/'stage3-reaudit/stage1_v3'
ORG=['kits','hepatic','lung']
PREVIOUS=set('case_00538 hepaticvessel_210 lung_038 case_00069 hepaticvessel_185 lung_016 case_00155 hepaticvessel_067 lung_093 case_00461 hepaticvessel_200 lung_054 case_00583 hepaticvessel_097 lung_069 case_00047 hepaticvessel_383 lung_092'.split())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(4<<20),b''): h.update(x)
    return h.hexdigest()
def write(name,obj):
    p=OUT/name
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1))
    tmp.replace(p)
def split():
    mp=SRC/'training_patient_manifest.json'
    cp=SRC/'crop_plan.json'
    assert sha(mp)=='369be5f4588b01c5b1cd93c3f98ee9a43a73957709e0b458b8010afc14dc12ea'
    assert sha(cp)=='1269ed6c559529e58c4d33e02076a483e35dfc545a0f9f8125c60a73162edbec'
    plan=json.loads(cp.read_bytes())
    first={}
    for slot,case,o,fl in plan['samples']: first.setdefault(case,[slot,o,fl])
    by={}
    seen=set()
    for task,case,s in sorted(json.loads(mp.read_bytes())['rows']):
        if s in seen:
            assert case=='hepaticvessel_287'
            continue
        seen.add(s)
        meta=plan['images'][case]
        f=Path(meta['path'])
        assert f.is_file() and f.resolve().is_relative_to(SRC.parent) and s==meta['source_sha256']
        by[case]=dict(task=task,case=case,sha=s,path=str(f),padding=meta['padding'],sha_npy=meta['file_sha256'],crop=first[case])
    assert collections.Counter(x['task'] for x in by.values())==dict(kits=391,hepatic=241,lung=50)
    assert PREVIOUS<=by.keys()
    held,cal=[],[]
    for org in ORG:
        names=sorted([case for case,p in by.items() if p['task']==org],key=lambda case:hashlib.sha256(f'17|{org}|{case}'.encode()).hexdigest())
        h=[c for c in names if c not in PREVIOUS][:8]
        held+=h
        cal+=[c for c in names if c not in h][:32]
    assert len(held)==24 and len(cal)==96 and not set(held)&(set(cal)|PREVIOUS)
    return by,held,cal
def batch(by,names,sz):
    out=np.empty((len(names),1,sz,sz,sz),np.float32)
    for row,c in zip(out,names):
        p=by[c]
        _,o,fl=p['crop']
        x=np.load(p['path'],mmap_mode='r',allow_pickle=False)
        orig=np.asarray(o)+(160-sz)//2
        lo=np.maximum(0,orig)
        hi=np.minimum(x.shape,orig+sz)
        y=np.full((sz,)*3,p['padding'],dtype=np.float32)
        y[tuple(map(slice,lo-orig,hi-orig))]=x[tuple(map(slice,lo,hi))]
        row[0]=np.flip(y,axis=tuple(i for i,v in enumerate(fl) if v))
    assert np.isfinite(out).all() and np.abs(out).max()<=1.001
    return torch.from_numpy(out)
