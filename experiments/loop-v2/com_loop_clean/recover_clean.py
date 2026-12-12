"""Restart interrupted controls from the registered fork and preserve H6 and all original receipts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'conversion'))
import folddata
from guard import *
from fold import load_fold, model_path, testset, measure
import aligncom, viewcache, clean_ct, gc
aligncom.ARMS=("H_6x2","F_6x2","H_4x3")
viewcache.ROOT=OUT


import guard

def check():
    try:
        guard.check()
    except AssertionError as exc:
        if "external compute on physical GPU 1" not in str(exc):
            raise
        # Issue no further forward or backward work while another PID is present.
        begin=time.monotonic()
        pauses=OUT/'stage_b_external_pauses.json'
        data=folddata.read(pauses) if pauses.exists() else dict(events=[])
        item=dict(started=time.time(),reason=str(exc),samples=[])
        data['events'].append(item)
        while True:
            others=[int(row[0]) for row in guard.query('compute-apps','pid') if int(row[0])!=os.getpid()]
            item['samples'].append([time.time(),others])
            write(pauses.name,data)
            if time.monotonic()-begin>60 or remaining()<10:
                raise
            if not others:
                guard.last=0.
                guard.check()
                item['released']=time.time()
                write(pauses.name,data)
                return
            time.sleep(2)

def run():
    by,held,cal=split()
    receipt=json.loads((OUT/'stage_a_folding_audit.json').read_text())
    assert receipt['status']=='complete' and receipt['holdout']==held and receipt['calibration']==cal
    assert receipt['teacher_sha']==sha(e1_models.foundation.WEIGHTS)
    winner=receipt['selected_6x2']
    for kind in (winner,'4x3'):
        assert sha(model_path(kind))==receipt['candidates'][kind]['checkpoint_sha256']
    locked=viewcache._receipt(OUT)
    assert locked['inputs']['holdout']==sorted(held) and locked['cache_sha256']==folddata.read(OUT/'split_disjointness_audit.json')['cache_sha256']
    base=official()
    head=Head().cuda()
    teacher=copy.deepcopy(base).cuda()
    cts,targets=testset(by,held,192,teacher,head,check)
    del teacher
    recipe=dict(phase='Clean',arm_to_kind={'H_6x2':winner,'F_6x2':winner,'H_4x3':'4x3'},
                target_sha=locked['cache_sha256'],stage_a_sha=sha(OUT/'stage_a_folding_audit.json'),
                holdout=held,health='fixed 192 pool mean, double guard, every 25',primary='endpoint step500',
                arms={},order=['H_6x2','F_6x2','H_4x3','B3'])
    def factory(arm):
        kind=recipe['arm_to_kind'][arm]
        net=load_fold(base,kind)
        if arm=='G16':net=g16_init(base,net)
        audit=net.audit()
        audit.pop('shapes')
        recipe['arms'][arm]=audit
        write('stage_b_protocol.json',recipe)
        return net.cuda()
    def health(net):
        with torch.no_grad():
            scores=(measure(net,head,cts,check)*targets).sum(1)
        return float(scores.mean())
    def student(arm):
        net=Loop(base,recipe['arm_to_kind'][arm],g16=arm=='G16')
        net.load_state_dict(torch.load(OUT/(arm+'.pt'),map_location='cpu',weights_only=True),strict=True)
        return net.eval().cuda()
    def official_cuda():
        return copy.deepcopy(base).eval().cuda()
    def bench(arms):
        # The FP32 text tower uses masked SDPA. Image extraction forces flash separately.
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH,SDPBackend.CUDNN_ATTENTION]):
            return clean_ct.benchmark(arms,student,official_cuda,head,OUT,check)
    if not (OUT/'stage_b_protocol.json').exists():
        write('stage_b_protocol.json',recipe)
    path=OUT/'stage_b_train_telemetry.json'
    doc=folddata.read(path)
    arms=doc['completed']
    assert arms==list(aligncom.ARMS[:len(arms)]) and arms[0]=='H_6x2'
    assert sha(OUT/'H_6x2.pt')==doc['arms']['H_6x2']['endpoint_sha256']==folddata.read(OUT/'stage_b_hepatic_release.json')['arms']['H_6x2_clean']['sha256']
    if doc['status']=='stopped':
        key=doc['current_arm']
        assert 'external compute on physical GPU 1' in doc['error']
        assert key in ['F_6x2','H_4x3'] and key not in arms
        archived='stage_b_interrupted_'+str(time.time_ns())+'.json'
        write(archived,doc)
        doc.setdefault('interruptions',[]).append(dict(error=doc.pop('error'),archived=archived,arm=key,
                    interrupted_before_or_during=doc['current_step'],replay_from_step=101 if key=='F_6x2' else 1))
        doc['arms'].pop(key,None)
        prior=folddata.read(OUT/'stage_b_protocol.json')
        assert prior['stage_a_sha']==recipe['stage_a_sha'] and prior['target_sha']==recipe['target_sha']
        recipe['arms']=prior['arms']
        registered=aligncom.ARMS
        stream=viewcache.ViewStream(OUT)
        assert stream.bank.shape==(682,768) and stream.bank.dtype==torch.float32 and stream.bank.is_cuda
        assert torch.isfinite(stream.bank).all() and (stream.bank.norm(dim=-1)-1.).abs().max().item()<=1.e-4
        stream.bank=F.normalize(stream.bank.detach(),dim=-1)
        head.eval().requires_grad_(False)
        def emit():
            doc['elapsed_since_initial_launch_s']=time.time()-int((OUT/'start_epoch').read_text())
            write(path.name,doc)
        try:
            # H101 adapter snapshots lived only in memory. Do not invent a replay comparison.
            # The original H101/F101 measurement is preserved in the interruption record.
            aligncom.ARMS=()
            for arm in registered[len(arms):]:
                doc.update(status='running',current_arm=arm,current_step=100 if arm=='F_6x2' else 0)
                emit()
                check()
                aligncom._run_arm(arm,OUT,factory,head,health,check,stream,doc,emit,{})
                arms.append(arm)
                gc.collect()
                torch.cuda.empty_cache()
            doc.update(status='complete',active_arms_seconds=sum(v['duration_s'] for v in doc['arms'].values()))
            doc['elapsed_s']=doc['active_arms_seconds']
            emit()
        except BaseException as exc:
            doc.update(status='stopped',error=f'{type(exc).__name__}: {exc}')
            emit()
            raise
        finally:
            aligncom.ARMS=registered
            del stream
    assert doc['status']=='complete'
    assert len(arms) in (3,4)
    doc=json.loads(path.read_text())
    for arm in arms:
        artifact=doc['arms'][arm]
        assert artifact['endpoint_step']==500 and artifact['endpoint_sha256']==sha(OUT/(arm+'.pt'))
        assert artifact['best_sha256']==sha(OUT/(arm+'_best.pt'))
    assert arms==list(aligncom.ARMS)
    manifest=dict(status='complete',arms={},patients_sha256=sha(OUT/'clean_patients.json'),
                  audit_sha256=sha(OUT/'split_disjointness_audit.json'),b1_sha256=locked['cache_sha256'],
                  code=folddata.clean_code(),recovery_sha256=sha(__file__))
    for arm in arms:
        path=OUT/(arm+'.pt')
        published=OUT/(arm+'_clean.pt')
        if not published.exists():
            os.link(path,published)
        assert path.samefile(published)
        manifest['arms'][published.stem]=dict(kind=recipe['arm_to_kind'][arm],sha256=doc['arms'][arm]['endpoint_sha256'],
                                              path=published.name,step=500)
    assert manifest['arms']['H_6x2_clean']==folddata.read(OUT/'stage_b_hepatic_release.json')['arms']['H_6x2_clean']
    write('stage_b_clean_telemetry.json',doc)
    write('clean_weights.json',manifest)
    print('B2 COMPLETE',arms,remaining(),flush=True)
    report=bench(arms)
    assert report['status']=='complete' and len(report['model_rows'])==4
    print('B3 COMPLETE',arms,remaining(),flush=True)

if __name__=='__main__':
    assert folddata.read(OUT/'unit_tests.json')['clean_code']==folddata.clean_code()
    launch('Clean_recovery',run)
