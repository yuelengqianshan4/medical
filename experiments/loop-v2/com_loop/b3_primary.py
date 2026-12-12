from guard import *
import benchmark

def run():
    d=json.loads((OUT/'stage_b_train_telemetry_r2_interrupted.json').read_text())
    assert d['phase']=='R2' and d['status']=='stopped' and d['current_arm']=='G16' and 'external compute' in d['error']
    assert d['completed']==['H_6x2','F_6x2','H_4x3']
    d['interruption']=dict(arm='G16',step=d['current_step'],error=d.pop('error'),archive='stage_b_train_telemetry_r2_interrupted.json')
    d['arms'].pop('G16')
    d.update(status='primary_complete',current_arm=None,current_step=0,deferred=['G16'],primary_benchmark='step500',stage_order=['B3','optional G16 B2b'])
    write('stage_b_train_telemetry.json',d)
    prot=json.loads((OUT/'stage_b_protocol.json').read_text())
    assert prot['stage_a_sha']==sha(OUT/'stage_a_folding_audit.json')
    base=official()
    head=Head().cuda()
    def student(arm):
        artifact=d['arms'][arm]
        assert artifact['endpoint_step']==500 and artifact['endpoint_sha256']==sha(OUT/(arm+'.pt'))
        net=Loop(base,prot['arm_to_kind'][arm])
        net.load_state_dict(torch.load(OUT/(arm+'.pt'),map_location='cpu',weights_only=True),strict=True)
        return net.eval().cuda()
    def official_cuda():return copy.deepcopy(base).eval().cuda()
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH,SDPBackend.CUDNN_ATTENTION]):
        ct,nod=benchmark.benchmark(d['completed'],student,official_cuda,head,OUT,check)
    assert ct['status']==nod['status']=='complete'
    for file,report in [('CTRATE_COM_LOOP_BENCHMARK.json',ct),('NODULE_COM_LOOP_BENCHMARK.json',nod)]:
        report.update(other_compute_pids=sorted({p for s in samples for p in s['other_compute_pids']}),memory_fraction=.72,exclusive_timing=False)
        write(file,report)
    d.update(status='complete',primary_b3_complete=True)
    write('stage_b_train_telemetry.json',d)
    print('B3 COMPLETE',remaining(),flush=True)
if __name__=='__main__':launch('B3',run)
