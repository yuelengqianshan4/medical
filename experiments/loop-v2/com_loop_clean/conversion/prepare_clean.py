import folddata
from guard import *
from fold import fold
import viewcache
def run():
    by,hold,cal=split()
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

    info=folddata.read(output)
    info.update(patients_sha256=sha(OUT/'clean_patients.json'),conversion='native_fold0')
    write('stage_a_clean_folding_audit.json',info)
    viewcache.ROOT=OUT
    receipt=viewcache.prepare(OUT,list(by.values()),hold,teacher,head,check)
    folddata.audit(receipt)
    print('B1 verified',receipt['cache_sha256'],flush=True)

if __name__=='__main__':
    import gc
    assert folddata.read(OUT/'unit_tests.json')['clean_code']==folddata.clean_code()
    launch('Clean_A_B1',run)
