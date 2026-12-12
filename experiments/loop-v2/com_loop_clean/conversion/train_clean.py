import folddata
from guard import *
from fold import load_fold, model_path, testset, measure
import aligncom, viewcache, clean_ct, gc
aligncom.ARMS=("H_6x2","F_6x2","H_4x3")
viewcache.ROOT=OUT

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
    if not path.exists():
        arms=aligncom.train(OUT,factory,head,health,check,remaining)
    else:
        doc=json.loads(path.read_text())
        assert doc['status']=='complete'
        arms=doc['completed']
    assert len(arms) in (3,4)
    doc=json.loads(path.read_text())
    for arm in arms:
        artifact=doc['arms'][arm]
        assert artifact['endpoint_step']==500 and artifact['endpoint_sha256']==sha(OUT/(arm+'.pt'))
        assert artifact['best_sha256']==sha(OUT/(arm+'_best.pt'))
    assert arms==list(aligncom.ARMS)
    manifest=dict(status='complete',arms={},patients_sha256=sha(OUT/'clean_patients.json'),
                  audit_sha256=sha(OUT/'split_disjointness_audit.json'),b1_sha256=locked['cache_sha256'],
                  code=folddata.clean_code())
    for arm in arms:
        path=OUT/(arm+'.pt')
        published=OUT/(arm+'_clean.pt')
        if not published.exists():
            os.link(path,published)
        assert path.samefile(published)
        manifest['arms'][published.stem]=dict(kind=recipe['arm_to_kind'][arm],sha256=doc['arms'][arm]['endpoint_sha256'],
                                              path=published.name,step=500)
    write('stage_b_clean_telemetry.json',doc)
    write('clean_weights.json',manifest)
    print('B2 COMPLETE',arms,remaining(),flush=True)
    report=bench(arms)
    assert report['status']=='complete' and len(report['model_rows'])==4
    print('B3 COMPLETE',arms,remaining(),flush=True)

if __name__=='__main__':
    assert folddata.read(OUT/'unit_tests.json')['clean_code']==folddata.clean_code()
    launch('Clean_B2_B3',run)
