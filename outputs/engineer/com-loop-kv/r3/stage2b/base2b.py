"""Isolated Stage-2B binding. Only the child may initialize CUDA."""
from pathlib import Path
import os,sys,time
HERE=Path(__file__).resolve().parent
DEST=HERE.parent
sys.path.insert(0,str(DEST))
from exclusive2 import clearance as prior_clearance, snap, available, UUID, CARDS, load, sha, write, shared, sealed, X, D
C=shared.C
TASK='com-loop-kv-stage2b-d6r20-engineer'
TAG='D6_r20_stageb_clean'
ENDPOINT=DEST/(TAG+'.pt')
BENCH=DEST/'STAGE2B_D6R20_BENCHMARK.json'
HISTORY=DEST/'stage2b_exclusive.json'
TRAIN=DEST/'stage2b_training.json'
LOCK=D/'locks/global_gpu1.lock'
KIND='6x2-IndepOddEven'
INITIAL=C/'checkpoints'/(KIND+'.pt')
INIT_SHA='89ef9091669c51f3de5db4932bd44e4868ba4d9b3457984a448aba68c5be23f2'
B1_SHA='c6f5aebc9845db4fe5a13eef7fe3636d62e94d4bf00bcf78fbecf50a17f8f456'
PILOT2=DEST/'pilot2_gate2a.json'
def clear():
    r=prior_clearance()
    r.update(authorized_gap=TASK)
    return r
def signature():
    return {k:sha(HERE/k) for k in ['base2b.py','d6.py','train_d6.py','exclusive_d6.py']}
def pinned():
    assert Path.cwd()==X and HERE==X/'r3/stage2b' and __debug__
    sealed()
    assert sha(PILOT2)=='13284e243d1a5bff141edefc03f5c10658de73bf8c0f0aa55839329f4dc8176d'
    p=load(PILOT2)
    assert p['chosen']=='D6_r20' and all(sha(DEST/f)==v for f,v in p['code'].items())
    slots=load(C/'stage_a_clean_folding_audit.json')
    locked=load(C/'stage_b_protocol.json')
    audit=load(C/'split_disjointness_audit.json')
    assert sha(C/'stage_a_folding_audit.json')==locked['stage_a_sha']
    assert slots['selected_6x2']==KIND and slots['candidates'][KIND]['checkpoint_sha256']==INIT_SHA==sha(INITIAL)
    assert locked['arm_to_kind']['H_6x2']==KIND and locked['target_sha']==B1_SHA==audit['cache_sha256']
    assert slots['holdout']==locked['holdout']==p['cohort']['cases']==audit['held']
    assert all(v==0 for d in audit['checks']['selection']['intersections'].values() for v in d.values())
    return p
def check_child():
    assert os.environ['CUDA_VISIBLE_DEVICES']==UUID and os.getppid()==int(os.environ['KV_SUPERVISOR'])
    assert clear()['allowed'] and available(snap(1))
    shared.GPU,shared.BDF=CARDS[1]
    shared.now=lambda owned=():snap(1,owned)

# Main authorized a single physical card shared for accuracy work, never for timing claims.
def available(g):
    return g['index']==1 and g['device_uuid']==UUID and g['free_mib']>=40000 and g['temp_c']<87
shared.available=available
def occupants():
    row=load(HISTORY)
    return sorted({p for g in row['admission']+row['samples'] for p in g['other_compute_pids']})

