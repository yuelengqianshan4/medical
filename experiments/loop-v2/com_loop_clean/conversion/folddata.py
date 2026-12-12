"""Fold-0 is the only authority. Old image caches supply pixels, never partitions."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE_CLEAN=Path(__file__).resolve().parent
TREE=HERE_CLEAN.parents[1]
sys.path.extend([str(TREE/'com_loop'),str(TREE/'stage3_reaudit')])
import os, json, hashlib, numpy as np, torch, collections
from pathlib import Path
OUT=Path(os.environ['OUT'])
assert str(OUT)=='/data2/primus-baseline/loop-v2/com_loop_clean'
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

def read(p):
    return json.loads(p.read_bytes())

def clean_code():
    return {p.name:sha(p) for p in sorted(HERE_CLEAN.iterdir()) if p.suffix in ('.py','.sh')}

BASE=OUT.parent
PREP=BASE/'nnunet_stagec'
PINS={
    PREP/'prepare_KiTS23.json':'9ba0c7ac6bcf1f0f08267b85cab0ff56d9bcfac6812cba3d6819e84e0c13219e',
    PREP/'prepare_Lung.json':'3d7936d1f5873da4581606d1864fb4657e7456729391f35f5e573528e0d92db5',
    PREP/'prepare_Hepatic.json':'a22a845a614ca130c30add471b34a09fdf961e99e5a878d6f2d8d5d9f93919d8',
    SRC/'source_inventory.json':'0ea59893c72662a88135df6d3dbe225237eb982da1d5690c951793bc45292258',
    SRC/'crop_plan.json':'1269ed6c559529e58c4d33e02076a483e35dfc545a0f9f8125c60a73162edbec',
    SRC/'physical_hu.json':'e0c712a24ccd419986de71f35b876521ee585c93efd85c3db774e92569e59947',
    SRC.parent/'ctrate_manifest.json':'79d3c2244e5f275e84eb2dc72921cba42fcd0551299fb4845bdb948a7294227d',
    BASE/'datasets/nodulemnist3d.npz':'5dc6f82bdb2b91f300263522aab82f7c034d0b264692f6d5f4c70179ad27f76b'
}
def verify():
    assert __debug__
    for p,h in PINS.items():
        assert sha(p)==h,p
    return {p.name:h for p,h in PINS.items()}

def split():
    a=read(OUT/'split_disjointness_audit.json')
    p=OUT/'clean_patients.json'
    assert a['status']=='complete' and a['manifests']==verify() and sha(p)==a['patients_sha256']
    d=read(p)
    for v in d['by'].values():
        stat=Path(v['path']).stat()
        assert [stat.st_size,stat.st_mtime_ns]==v['stamp']
    return d['by'],d['holdout'],d['calibration']

def select(by):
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

def audit(receipt=None):
    import stage1_v3_data as raw
    import viewcache
    pins=verify()
    inv=read(SRC/'source_inventory.json')['rows']
    rows={x['patient_id']:x for x in inv}
    assert len(rows)==len(inv)==855
    for x in inv:
        st=Path(x['path']).stat()
        assert (st.st_size,st.st_mtime_ns)==(x['bytes'],x['mtime_ns'])
    plan_doc=read(SRC/'crop_plan.json')
    plan=plan_doc['images']
    first={}
    for sample in plan_doc['samples']:
        first.setdefault(sample[1],sample)
    ph={v['patient_id']:v for v in read(SRC/'physical_hu.json')['rows']}
    eligible=set()
    groups={}
    for task,label in zip(ORG,['KiTS23','Hepatic','Lung']):
        doc=read(PREP/f'prepare_{label}.json')
        assert (doc['status'],doc['seed'],doc['fold'])==('complete',12345,0)
        actual=read(Path(doc['path'])/'splits_final.json')[0]
        tr,va=map(set,[doc['train'],doc['val']])
        assert tr==set(actual['train']) and va==set(actual['val']) and not tr & va
        assert (len(tr),len(va))==raw.COUNTS[task]
        assert tr|va=={k for k,v in rows.items() if v['task']==task}
        eligible.update(tr)
        groups[label]=(va,{rows[k]['sha256'] for k in va},{plan[k]['file_sha256'] for k in va if k in plan})
    ct=read(SRC.parent/'ctrate_manifest.json')['rows']
    ids={str(x['patient_id']) for x in ct}
    assert (len(ct),len(ids))==(1564,1304)
    groups['CT-RATE']=(ids|{x['volume'] for x in ct},{x['source_sha256'] for x in ct},{x['cache_sha256'] for x in ct})
    ni,nh=set(),set()
    with np.load(BASE/'datasets/nodulemnist3d.npz',allow_pickle=False) as z:
        for part,n in [('train',1158),('val',165),('test',310)]:
            images=z[part+'_images']
            assert len(images)==n
            for i,x in enumerate(images):
                ni.add(f'NoduleMNIST3D/{part}/{i}')
                nh.add(hashlib.sha256(x.tobytes()).hexdigest())
    groups['NoduleMNIST3D']=(ni,nh|{pins['nodulemnist3d.npz']},set())
    assert all(len(h)==64 and int(h,16) for _,rawset,cached in groups.values() for h in rawset|cached)
    assert rows['hepaticvessel_287']['sha256']==rows['hepaticvessel_286']['sha256']
    assert {'hepaticvessel_287','hepaticvessel_286'}<=eligible
    eligible.remove('hepaticvessel_287')
    assert len(eligible)==len({rows[k]['sha256'] for k in eligible})==682
    assert all(not eligible & ids and not {rows[k]['sha256'] for k in eligible} & (rawset|cached)
               for ids,rawset,cached in groups.values())
    new=sorted(eligible-plan.keys())
    assert collections.Counter(rows[k]['task'] for k in new)==dict(hepatic=45,lung=10)
    raw.CACHE=OUT/'cache'
    def build(k):
        x=rows[k]
        if k in plan:
            v=plan[k]
            assert ph[k]['raw_sha256']==x['sha256'] and ph[k]['image_sha256']==v['file_sha256']
        else:
            v=raw.build_patient(x,[16000+new.index(k)])
        f=Path(v['path'])
        assert f.resolve().is_relative_to(SRC.parent if k in plan else raw.CACHE)
        assert v['source_sha256']==x['sha256']
        st=f.stat()
        if k in plan:
            assert [st.st_size,st.st_mtime_ns]==[ph[k]['image_bytes'],ph[k]['image_mtime_ns']]
        else:
            assert sha(f)==v['file_sha256']
        slot,patient,o,fl=first[k] if k in plan else v['samples'][0]
        assert patient==k
        return k,dict(task=x['task'],case=k,sha=x['sha256'],path=str(f),padding=v['padding'],
                      sha_npy=v['file_sha256'],crop=[slot,o,fl],stamp=[st.st_size,st.st_mtime_ns])
    if receipt is None:
        print('Fold-0 verified, adding',len(new),'images',flush=True)
        with ThreadPoolExecutor(12) as pool:
            by=dict(pool.map(build,sorted(eligible,key=lambda k:(rows[k]['task'],k))))
        by,held,cal=select(by)
        write('clean_patients.json',dict(by=by,holdout=held,calibration=cal))
    else:
        by,held,cal=split()
    assert set(by)==eligible and all(v['sha']==rows[k]['sha256'] for k,v in by.items())
    slots,_=viewcache._plan(list(by.values()),held)
    keys=list(by)
    train=[keys[i] for i in slots]
    assert len(train)==2000 and set(train)==eligible-set(held)
    if receipt is not None:
        assert receipt['bank_case_order']==keys and [v['case'] for v in receipt['train_windows']]==train
        assert set(v['case'] for v in receipt['holdout_windows'])==set(held)
        a=read(OUT/'stage_a_folding_audit.json')
        assert a['holdout']==held and a['calibration']==cal
    checks={}
    for stage,cases in dict(moments=cal,REPAIR=cal,selection=held,teacher_bank=keys,train_views=train).items():
        hashes={by[k]['sha'] for k in cases}
        cache={by[k]['sha_npy'] for k in cases}
        cross={}
        for label,(ids,rh,ch) in groups.items():
            counts=dict(id=len(set(cases)&ids),raw_sha256=len(hashes&rh),any_file_sha256=len((hashes|cache)&(rh|ch)))
            assert not any(counts.values()),(stage,label,counts)
            cross[label]=counts
        checks[stage]=dict(n=len(cases),patients=len(set(cases)),intersections=cross)
    write('split_disjointness_audit.json',dict(status='complete',fold=0,seed=12345,manifests=pins,
          patients_sha256=sha(OUT/'clean_patients.json'),checks=checks,held=held,cal=cal,
          scope='Pinned inventory SHA256 with raw size/mtime checks. CT-RATE 1564 volumes, 1304 patient IDs. NoduleMNIST3D archive + image bytes and split/index only; original patient linkage unavailable.',
          counts=dict(kits=391,hepatic=241,lung=50),excluded_duplicate='hepaticvessel_287',new_images=new,
          b1_materialized=receipt is not None,cache_sha256=None if receipt is None else receipt['cache_sha256']))
    print('25 disjointness checks passed',flush=True)

if __name__=='__main__':
    audit()
