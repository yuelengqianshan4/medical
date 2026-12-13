"""Frozen-core Nodule B2, end-to-end Memory deletion and paired D1 contrasts."""
from common import *
import copy
import random
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
import clean_shards as cs
import viewcache as vc
import aligncom as ac
import folddata

cn, d1 = cs.cn, cs.d1
SEEDS = (17,29,43)
REF = ('Official_S0','H_6x2_clean','H_6x2_clean_MemoryOFF')
INIT = X/'checkpoints'/f'{KIND}.pt'
B1 = 'c6f5aebc9845db4fe5a13eef7fe3636d62e94d4bf00bcf78fbecf50a17f8f456'
B2 = X/'conversion.json'
SOURCE = D/'datasets/nodulemnist3d.npz'
OLD_D1 = OLD/cn.REPORT

def inputs(check_all=False):
    assert sha(OLD/'clean_weights.json')=='ab56e2f5707e2d00224ae66168cce27970cf901d21f1cfb3d7546312b67b984f'
    w=read(OLD/'clean_weights.json')
    assert sha(X/(F+'.pt'))==F_SHA==w['arms'][F]['sha256']
    assert sha(WEIGHTS)==d1.EXPECTED_SHA['Official_S0'] and sha(SOURCE)==d1.EXPECTED_SHA['nodule']
    assert sha(d1.__file__)==cn.PROTOCOL_SHA
    assert sha(OLD_D1)=='5ffbac98d335823facfdf5b080405a320d5888d2a0c0509c600bf825f652744d'
    refs=read(OLD_D1)
    cn.validate(refs)
    assert refs['device_uuid']==U and refs['status']=='complete'
    for seed in SEEDS:
        for arm in REF:
            f=f'seed{seed}_{arm}.json'
            s=read(OLD/'nodule_shards'/f)
            assert cs.checksum([s['meta'],s['result']])==s['sha256']==refs['shard_sha256'][f]
            assert s['result']==refs['per_seed'][str(seed)]['models'][arm]
            assert s['meta']['stream_sha256']==cn.STREAMS[str(seed)]
    a=read(X/'stage_a_folding_audit.json')
    assert sha(X/'stage_a_folding_audit.json')=='af8576fbb8416146cc3eb0d02a84e4e97acda047c770b039ebb79dc952cef719'
    assert a['selected_6x2']==KIND and sha(INIT)==a['candidates'][KIND]['checkpoint_sha256']
    assert sha(X/'clean_patients.json')==w['patients_sha256']
    assert sha(X/'split_disjointness_audit.json')==w['audit_sha256']
    split=read(X/'split_disjointness_audit.json')
    cross=[r for v in split['checks'].values() for r in v['intersections'].values()]
    assert len(cross)==25 and all(not any(r.values()) for r in cross)
    pts=read(X/'clean_patients.json')
    held=pts['holdout']
    assert held==a['holdout'] and len(set(held))==24
    b=vc._receipt(X/'replay')
    assert b['cache_sha256']==split['cache_sha256']==B1==w['b1_sha256']
    assert b['inputs']['holdout']==sorted(held) and b['bank_case_order']==list(pts['by'])
    slots,_=vc._plan(list(pts['by'].values()),held)
    assert [v['case'] for v in b['train_windows']]==[b['bank_case_order'][i] for i in slots]
    assert len(slots)==2000 and not set(held)&{v['case'] for v in b['train_windows']}
    for k in held:
        assert sha(X/'replay'/k/'ct.npy')==pts['by'][k]['sha_npy'],k
    if check_all:
        with (X/'replay'/vc.VIEWS).open('rb') as f:
            for _,digest in b['per_step_clean_student_sha256']:
                assert vc._sha(f.read(vc.STEP_BYTES))==digest
            assert f.tell()==500*vc.STEP_BYTES and not f.read(1)
    return pts,refs

def build(base, path, nomem):
    import com_model
    net=com_model.Loop(base,KIND)
    state=torch.load(path, map_location='cpu',weights_only=True)
    if nomem:
        # Delete before the first forward, before optimizer creation and before save.
        net.memory=d1.ZeroMemory()
        state={k:v for k,v in state.items() if not k.startswith('memory.')}
    net.load_state_dict(state,strict=True)
    assert any(k.startswith('memory.') for k in net.state_dict()) != nomem
    return net

def checkpoint_phase(self,x,r,k):
    from torch.utils.checkpoint import checkpoint
    start=2+self.width*k
    for block in self.eva.blocks[start:start+self.width]:
        if k==1 and torch.is_grad_enabled():
            x=checkpoint(block,x,rope=r,use_reentrant=False,preserve_rng_state=True)
        else:
            x=block(x,rope=r)
    return x

def check_recompute():
    from types import SimpleNamespace
    import com_model
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin=torch.nn.Linear(8,8)
        def forward(self,x,rope):
            return x+torch.tanh(self.lin(x)+rope)
    layers=[Block() for _ in range(6)]
    toy=SimpleNamespace(width=6,eva=SimpleNamespace(blocks=[None,None]+layers*2))
    data=torch.randn(2,4,8)
    r=torch.randn(2,4,8)
    def test(fn):
        for b in layers:
            b.zero_grad(set_to_none=True)
        out=fn(toy,fn(toy,data,r,0),r,1)
        out.square().mean().backward()
        return [out.detach()]+[p.grad.detach().clone() for b in layers for p in b.parameters()]
    expected=test(com_model.Loop.phase)
    actual=test(checkpoint_phase)
    assert all(torch.equal(a,b) for a,b in zip(expected,actual))

def conversion(base,head,pts):
    ids=pts['holdout']
    cts=[folddata.batch(pts['by'],ids[i:i+4]).cuda() for i in range(0,24,4)]
    @torch.no_grad()
    def measure(net):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return torch.cat([torch.nn.functional.normalize(head(net(x)).float(),dim=1) for x in cts])
    head=head.eval().cuda().requires_grad_(False)
    teacher=copy.deepcopy(base).eval().cuda()
    target=measure(teacher)
    del teacher
    evaluations=[]
    def health(net):
        scores=(measure(net)*target).sum(1)
        evaluations.append(dict(step=25*len(evaluations),mean=scores.mean().item(),scores=scores.tolist()))
        return evaluations[-1]['mean']
    stream=vc.ViewStream(X/'replay')
    assert (stream.bank.norm(dim=-1)-1.).abs().max().item()<1e-4
    stream.bank=torch.nn.functional.normalize(stream.bank.detach(),dim=-1)
    run=X/'stage_b'
    run.mkdir(exist_ok=True)
    doc=dict(status='running',model=N,arms={},seed=17,holdout=ids,evaluations=evaluations,
             memory_parameters=0,memory_disabled_from_step=0,recompute='non-reentrant blocks 8..13, preserve RNG, B4 unchanged',stage_a_sha256=sha(INIT),
             optimizer='original aligncom._run_arm H_6x2, 500 steps, B4, 2.5e-5/3.75e-6, WD 0',
             aligncom_sha256=sha(ac.__file__),b1_sha256=B1,stream_sha256=stream.receipt['student_hash_list_sha256'])
    def emit():
        save(B2,doc)
    def factory(arm):
        assert arm=='H_6x2'
        net=build(base,INIT,True).cuda()
        net.phase=checkpoint_phase.__get__(net)
        return net
    # Retain the native thawing arm name for the exact step-101 optimizer behavior.
    ac._run_arm('H_6x2',run,factory,head,health,lambda:None,stream,doc,emit,{})
    arm=doc['arms']['H_6x2']
    assert arm['endpoint_step']==arm['updates_executed']==500 and len(evaluations)==21
    assert all(r['gate_delta'][k]==0 for r in arm['intervals'] for k in ('p10','p50','p90'))
    path=X/(N+'.pt')
    if not path.exists():
        os.link(run/arm['endpoint'],path)
    assert sha(path)==arm['endpoint_sha256']
    assert not any(k.startswith('memory.') for k in torch.load(path,map_location='meta',weights_only=True))
    doc.update(status='complete',endpoint=path.name,endpoint_sha256=sha(path))
    emit()

def nodule(base,arm,refs):
    path=X/(arm+'.pt')
    digest=F_SHA if arm==F else read(B2)['endpoint_sha256']
    assert sha(path)==digest
    device=torch.device('cuda',0)
    data=d1.load_nodules(SOURCE)
    held={s:([d1.prepare_nodule(x,device) for x in data[s][0].split(32)],data[s][1].numpy())
          for s in ('val','test')}
    assert held['test'][1].astype(int).tolist()==refs['test_labels']
    raw,labels=[t.to(device) for t in data['train']]
    for seed in SEEDS:
        ids,aug,maps,stream=d1.b2_plan(len(raw),seed)
        assert stream==cn.STREAMS[str(seed)]
        target=X/f'seed{seed}_{arm}.json'
        meta=dict(arm=arm,seed=seed,stream_sha256=stream,input_sha256=digest,device_uuid=U,
                  protocol_sha256=cn.PROTOCOL_SHA,dataset_sha256=refs['dataset_sha256'])
        if not target.exists():
            factory=cs.verified_factory(lambda:build(base,path,arm==N),seed,device)
            result=cs.TRAIN(arm,factory,raw,labels,ids.to(device),aug.to(device),maps.to(device),held,seed,device)
            save(target,dict(meta=meta,result=result,sha256=cs.checksum([meta,result])))
        shard=read(target)
        result=shard['result']
        assert shard['meta']==meta and shard['sha256']==cs.checksum([meta,result])
        assert len(result['test_logits'])==310 and result['train_trace'][-1]['step']==300
        assert all(r['enc_grad']>0 for r in result['train_trace'] if r['step']>60)
        print(arm,seed,result['test'],flush=True)

def summarize(refs):
    labels=np.array(refs['test_labels'])
    rows={}
    for seed in SEEDS:
        models={a:refs['per_seed'][str(seed)]['models'][a] for a in REF}
        for a in (F,N):
            s=read(X/f'seed{seed}_{a}.json')
            assert s['sha256']==cs.checksum([s['meta'],s['result']])
            assert s['meta']['stream_sha256']==cn.STREAMS[str(seed)] and s['meta']['arm']==a and s['meta']['seed']==seed
            models[a]=s['result']
        rows[str(seed)]=dict(stream_sha256=cn.STREAMS[str(seed)],models=models)
    summary={}
    def logits(a):
        return [np.array(r['models'][a]['test_logits'],dtype=float) for r in rows.values()]
    for a in (*REF,F,N):
        summary[a]=dict(parameters=rows['17']['models'][a]['parameters'])
        for m in ('auroc','auprc','acc','balanced_acc'):
            vals=[100*r['models'][a]['test'][m] for r in rows.values()]
            summary[a][m]=dict(mean_pct=float(np.mean(vals)),std_pct=float(np.std(vals,ddof=1)),per_seed_pct=vals)
    assert summary[F]['parameters']==summary[REF[1]]['parameters']
    assert summary[N]['parameters']==summary[REF[2]]['parameters']
    paired={a+'_minus_'+b:d1.paired_multiseed_ci(labels,logits(b),logits(a),10000)
            for a in (F,N) for b in (REF[:2] if a==F else REF)}
    save(RESULT,dict(status='complete',seeds=SEEDS,batch=32,steps=300,encoder_start_step=61,
        protocol_sha256=cn.PROTOCOL_SHA,device_uuid=U,previous_d1_sha256=sha(OLD_D1),
        frozen_sha256=F_SHA,conversion=read(B2),per_seed=rows,test_labels=labels.tolist(),
        summary_3seed=summary,paired_contrasts_3seed=paired,arms=[*REF,F,N],
        bootstrap=dict(draws=10000,seed=17,unit='test image, paired across arms and fixed seeds'),
        scope='F freezes core during conversion only. N omits Memory during conversion and B2.',
        dataset_sha256=refs['dataset_sha256'],zero_overlap_checks=25))

def main(phase):
    if phase=='cpu':
        pts,refs=inputs(True)
        ac.cpu_test()
        torch.manual_seed(17)
        base,_=d1.build_primus_official(WEIGHTS)
        net=build(base,INIT,True)
        check_recompute()
        freeze=build(base,X/(F+'.pt'),False)
        assert sum(p.numel() for p in freeze.parameters())-sum(p.numel() for p in net.parameters())==83808
        for seed in SEEDS:
            assert d1.b2_plan(1158,seed)[-1]==cn.STREAMS[str(seed)]
        save(X/'cpu_checks.json',dict(status='passed',b1_sha256=B1,views=2000,shards=9,
            memory_params_removed=83808,checkpoint_shared_toy_gradients_equal=True,holdout=len(pts['holdout']),streams=cn.STREAMS,
            files={p.name:sha(p) for p in HERE.glob('*.py')}))
        return
    if phase=='merge':
        summarize(read(OLD_D1))
        return
    assert read(X/'cpu_checks.json')['status']=='passed'
    devices()
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    base,head=d1.build_primus_official(WEIGHTS)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if phase=='convert':
            conversion(base,head,read(X/'clean_patients.json'))
        else:
            assert phase in (F,N)
            nodule(base,phase,read(OLD_D1))

if __name__=='__main__':
    main(sys.argv[1])
