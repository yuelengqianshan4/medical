"""R2. Run the three registered student arms, reserve full B3 time, add G16 when affordable."""
from guard import *
from fold import load_fold, model_path, testset, measure
import aligncom, viewcache, benchmark, gc

from guard import check as exclusive_check

last_cool=0.
def check():
    global last_cool
    exclusive_check()
    now=time.monotonic()
    if now-last_cool>=10:
        last_cool=now
        temp=json.loads((OUT/'heartbeat.json').read_text())['temperature']
        if temp>=82: time.sleep(4 if temp>=85 else 2)

def run():
    by,held,cal=split()
    receipt=json.loads((OUT/'stage_a_folding_audit.json').read_text())
    assert receipt['status']=='complete' and receipt['holdout']==held and receipt['calibration']==cal
    assert receipt['teacher_sha']==sha(e1_models.foundation.WEIGHTS)
    winner=receipt['selected_6x2']
    for kind in (winner,'4x3'):
        assert sha(model_path(kind))==receipt['candidates'][kind]['checkpoint_sha256']
    locked=viewcache._receipt(OUT)
    assert locked['inputs']['holdout']==sorted(held) and locked['cache_sha256']=='a723a558814e2fb7e176c5a9dccda79d6b0e80e7767b67afe944645b66d84a34'
    base=official()
    head=Head().cuda()
    teacher=copy.deepcopy(base).cuda()
    cts,targets=testset(by,held,192,teacher,head,check)
    del teacher
    recipe=dict(phase='R2',arm_to_kind={'H_6x2':winner,'F_6x2':winner,'H_4x3':'4x3','G16':winner},
                target_sha=locked['cache_sha256'],stage_a_sha=sha(OUT/'stage_a_folding_audit.json'),
                holdout=held,health='fixed 192 pool mean, double guard, every 25',primary='endpoint step500',
                arms={},order=['H_6x2','F_6x2','H_4x3','budget conditional G16 B2b','B3'])
    prior=json.loads((OUT/'stage_b_protocol.json').read_text())
    assert prior['stage_a_sha']==recipe['stage_a_sha'] and prior['target_sha']==recipe['target_sha']
    recipe['arms']=prior['arms']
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
            return benchmark.benchmark(arms,student,official_cuda,head,OUT,check)
    path=OUT/'stage_b_train_telemetry.json'
    doc=json.loads(path.read_text())
    arms=doc['completed']
    assert arms[:3]==['H_6x2','F_6x2','H_4x3']
    def emit():write(path.name,doc)
    if doc['status']=='stopped':
        assert doc['current_arm']=='G16' and "external compute on physical GPU 1" in doc['error']
        assert len(arms)==3
        doc['interruption']=dict(step=doc['current_step'],error=doc.pop('error'),archive='stage_b_train_telemetry_r2_interrupted.json',time_left_s=remaining())
        doc['arms'].pop('G16')
        doc.update(current_arm=None,current_step=0)
        if remaining()>=2600:
            print('G16 full 500-step replay',remaining(),flush=True)
            doc.update(current_arm='G16',status='running')
            emit()
            try:
                stream=viewcache.ViewStream(OUT)
                stream.bank=F.normalize(stream.bank.detach(),dim=-1)
                aligncom._run_arm('G16',OUT,factory,head,health,check,stream,doc,emit,{})
                arms.append('G16')
                del stream
                gc.collect()
                torch.cuda.empty_cache()
            except BaseException as exc:
                doc.update(status='stopped',error=f'{type(exc).__name__}: {exc}')
                if 'G16' in doc['arms']:doc['arms']['G16']['status']='stopped'
                emit()
                raise
        else:
            print('G16 deferred, reserving B3',remaining(),flush=True)
            doc['deferred']=['G16']
        doc.update(status='complete',recovered_after_external=True,active_arms_seconds=sum(a['duration_s'] for a in doc['arms'].values()))
        emit()
    assert doc['status']=='complete'
    assert len(arms) in (3,4)
    doc=json.loads(path.read_text())
    for arm in arms:
        artifact=doc['arms'][arm]
        assert artifact['endpoint_step']==500 and artifact['endpoint_sha256']==sha(OUT/(arm+'.pt'))
        assert artifact['best_sha256']==sha(OUT/(arm+'_best.pt'))
    print('B2 COMPLETE',arms,remaining(),flush=True)
    report,nodule=bench(arms)
    assert report['status']==nodule['status']=='complete'
    print('B3 COMPLETE',arms,remaining(),flush=True)
if __name__=='__main__':launch('B2_B3',run)
