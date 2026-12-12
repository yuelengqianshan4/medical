from guard import *
from fold import fold
import viewcache
def run():
    by,hold,cal=split()
    info=viewcache._receipt(OUT)
    reuse=json.loads((OUT/'stage_b1_r2_reuse.json').read_text())
    assert info['cache_sha256']==reuse['cache_sha256']=='a723a558814e2fb7e176c5a9dccda79d6b0e80e7767b67afe944645b66d84a34'
    assert info['inputs']['holdout']==sorted(hold) and reuse['verified_steps']==500
    prior_a=json.loads((OUT/'r1_stopped/stage_a_folding_audit.json').read_text())
    assert prior_a['holdout']==hold and prior_a['calibration']==cal
    assert prior_a['teacher_sha']==sha(e1_models.foundation.WEIGHTS)
    base=official()
    teacher=copy.deepcopy(base).cuda()
    head=Head().cuda()
    output=OUT/'stage_a_folding_audit.json'
    if not output.exists():
        fold(base,teacher,head,by,hold,cal,check)
    else:
        prior=json.loads(output.read_text())
        assert prior['phase']=='R2' and prior['status']=='complete' and prior['holdout']==hold and prior['calibration']==cal
        assert prior['teacher_sha']==sha(e1_models.foundation.WEIGHTS)
    gc.collect()
    torch.cuda.empty_cache()
    print('B1 REUSE ONLY',info['cache_sha256'],remaining(),flush=True)
if __name__=='__main__':
    import gc
    launch('A_B1',run)
