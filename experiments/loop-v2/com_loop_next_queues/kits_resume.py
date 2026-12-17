"""KiTS23-only Queue 2 recovery. Run from the dedicated A6000s /data2 checkout."""
import fcntl
import json
import os
from pathlib import Path
import struct
import sys
import time
import traceback

import kits as k

X, D, GPU = k.X, k.D, k.A6
assert __debug__ and X == Path('/data2/primus-baseline/loop-v2/com_loop_next')
TASK = 'com-loop-queue2-kits-nomem-resume'
Q = X / 'queue2.json'
TRAIN = X / f'KiTS23_{k.OFF}_150ep.json'
STAGES = ('step1', 'step20', 'epoch15')
ARCHIVE = X / 'recovery' / 'kits_nomem_3951307'
LOCK = D / 'locks/global_gpu1.lock'
FRACTION = .36  # clean A6000s reference. This branch previously peaked at 12 GiB reserved.


def eligible(g):
    return g['index'] == 1 and g['uuid'] == GPU and g['free_mib'] >= 40000 and g['temp'] < 87


def previous():
    old, row = k.load(Q), k.load(TRAIN)
    assert old['pid'] == 3951307 and old['child'] == 3994662 and old['status'] == 'stopped'
    assert all(not Path('/proc', str(old[t])).exists() for t in ('pid', 'child'))
    assert old['original'] == k.cs.sources()
    assert all(k.sha(k.HERE / name) == h for name, h in old['code'].items())
    assert row['arm'] == k.OFF and row['steps'] == 5000 and row['epoch'] == 20
    assert row['source_sha256'] == k.H6_SHA == k.sha(k.SPECS[k.OFF]['path'])
    assert row['gpu_uuid'] == GPU and row['memory_disabled'] and row['seed'] == 17
    oldpath = Path(row['output_folder'])
    assert oldpath.resolve() == X/'nnUNet_results/Dataset220_KiTS2023/StageC_H_6x2_clean_NoMem__COLIPRIPlans__3d_fullres/fold_0'
    last = oldpath / 'checkpoint_latest.safetensors'
    with last.open('rb') as f:
        size, = struct.unpack('<Q', f.read(8))
        assert 0 < size < 16 * 2**20
        header = json.loads(f.read(size))
    assert int(header['__metadata__']['current_epoch']) == row['epoch']
    assert not k.RESULT.exists() and not (X / f'validation_KiTS23_{k.OFF}.json').exists()
    assert k.load(k.CT)['status'] == 'complete' and k.load(k.CT)['endpoint_sha256'] == k.SHA
    assert k.load(k.CLEAN/'campaign_clean.json')['status'] == 'complete'
    ref = k.load(k.PREVIOUS)
    assert ref['status'] == 'complete' and ref['n_cases'] == 98 and ref['seed'] == 17
    assert k.H6 in ref['views'][ref['primary']]['arms']
    for stage in STAGES:
        k.pairs(stage, k.load(X / f'KiTS23_{stage}.json')['arms'][k.OFF])
    assert not ARCHIVE.exists()
    return oldpath


def archive(oldpath):
    items = [Q, TRAIN, oldpath, X/'logs/seg.log', X/'logs/queue.log']
    items += [X / f'KiTS23_{s}.{ext}' for s in STAGES for ext in ('release','json')]
    assert all(p.exists() and not p.is_symlink() for p in items)
    ARCHIVE.mkdir(parents=True, exist_ok=False)
    moved = []
    try:
        for p in items:
            target = ARCHIVE / p.relative_to(X)
            target.parent.mkdir(parents=True, exist_ok=True)
            p.rename(target)
            moved.append((target, p))
    except BaseException:
        for a,b in reversed(moved):
            a.rename(b)
        raise


def worker():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == GPU
    assert int(os.environ['KITS_COORDINATOR']) == os.getppid()
    assert eligible(k.device(GPU, [os.getpid()]))
    original = k.ns.trainer_type
    def stamped(nt, name, kind):
        cls = original(nt, name, kind)
        publish = cls.publish
        def mark(self, status, **fields):
            fields.update(timing_not_claimed=True, queue_task=TASK)
            return publish(self, status, **fields)
        cls.publish = mark
        return cls
    k.ns.trainer_type = stamped
    k.observe_worker(k.options(X,GPU,17,FRACTION),k.K,k.OFF)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    own = k.locked()
    args = k.options(X,GPU,17,FRACTION)
    env = k.prepare(args,k.K)
    env.update(KITS_COORDINATOR=str(os.getpid()), PRIMUS_DEFER_VALIDATION='0')
    os.environ.update(env)
    folder = previous()
    doc = dict(k.provenance(),task=TASK,uuid=GPU,phase='seg',timing_not_claimed=True,
        memory_fraction=FRACTION,admission_rule='GPU 1, free_mib >= 40000, temp < 87 C',
        restart='clean H_6x2_clean, seed 17, epoch 0. Native epoch resume reseeds ordered DA and loses cumulative stream digests.',
        previous_epoch=20,archive=str(ARCHIVE),ct_sha256=k.SHA,ct_json_sha256=k.sha(k.CT),readout_sha256=k.H6_SHA,
        global_lock=str(LOCK),lock_released=False,other_compute_pids=[],barriers=[])
    def record(status,**kw):
        doc.update(status=status,updated=time.time(),**kw)
        k.save(Q,doc)
    jobs = {}
    def observe(g):
        doc.update(gpu=g,other_compute_pids=sorted(set(doc['other_compute_pids']) | set(g['other_compute_pids'])))
        with (X/'logs/kits_shared_gpu1.jsonl').open('a') as f:
            print(json.dumps(dict(g,timing_not_claimed=True),separators=(',',':')),file=f)
    lock = LOCK.open('r')
    while True:
        fcntl.flock(lock,fcntl.LOCK_EX)
        g = k.device(GPU)
        if eligible(g):
            break
        fcntl.flock(lock,fcntl.LOCK_UN)
        k.save(X/'kits_admission.json',dict(status='waiting',pid=os.getpid(),gpu=g,timing_not_claimed=True))
        time.sleep(6)
    archive(folder)
    try:
        observe(g)
        record('launching',admission=g)
        p = k.child(Path(__file__).resolve(),['worker'],env,GPU,X/'logs/seg.log')
        jobs['seg'] = p
        record('running',child=p.pid)
        print('START',p.pid,g,flush=True)
        stages = list(STAGES)
        next_query = 0
        while p.poll() is None:
            r = k.load(TRAIN)
            barrier = bool(stages and r.get('status') == 'waiting_'+stages[0])
            if barrier or time.monotonic() >= next_query:
                g = k.device(GPU,[p.pid])
                observe(g)
                if not eligible(g):
                    raise RuntimeError(('GPU 1 capacity/temperature stop',g))
                record('running',worker_status=r.get('status'),epoch=r.get('epoch'),steps=r.get('steps'))
                next_query = time.monotonic()+5
            if barrier:
                stage = stages.pop(0)
                ref = k.pairs(stage,r)
                assert g['ours']==[p.pid] and r['timing_not_claimed']
                old = k.load(ARCHIVE/f'KiTS23_{stage}.json')['arms'][k.OFF]
                k.cs.portable.check_pair([old,r],stage)
                k.save(X/f'KiTS23_{stage}.json',dict(dataset=k.K,stage=stage,arms={k.OFF:r},reference=ref,
                    gpu=g,timing_not_claimed=True,old_attempt_stream_verified=True))
                doc['barriers'].append(stage)
                (X/f'KiTS23_{stage}.release').touch(exist_ok=False)
                print('PASS',stage,r['steps'],r['stream_sha256'],r['decoder_sha256'],flush=True)
            time.sleep(.4 if stages else 2)
        if p.returncode:
            raise RuntimeError(f'KiTS23 worker exited {p.returncode}')
        r=k.load(TRAIN)
        assert not stages and r['status']=='done' and r['epoch']==150 and r['timing_not_claimed']
        paired=k.pairs('done',r)
        assert k.sha(k.CT)==doc['ct_json_sha256']
        record('scoring',phase='score',paired=paired,epoch=150,steps=37500)
        save = k.save
        def publish(path,report):
            assert path == k.RESULT and report['status']=='complete'
            assert report['primary']=='official_8view' and len(set(report['case_ids']))==98
            for view in ('official_8view','fast_1view'):
                assert set(report['views'][view]['arms'][k.OFF]['cases'])==set(report['case_ids'])
            report.update(timing_not_claimed=True,queue_task=TASK,other_compute_pids=doc['other_compute_pids'],
                          gpu_uuid=GPU,stream_match=paired,training_sha256=k.sha(TRAIN),source_git=doc['git'])
            save(path,report)
        k.save = publish
        try:
            k.score()
        finally:
            k.save = save
        record('complete',phase='done',result_sha256=k.sha(k.RESULT))
    except BaseException:
        record('stopped',error=traceback.format_exc())
        raise
    finally:
        k.cs.portable.stop_jobs(jobs)
        lock.close()
        record(doc['status'],lock_released=True)
        print('RELEASE',doc['status'],flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['worker']:
        worker()
    elif sys.argv[1:]==['--preflight']:
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        print(previous(),k.device(GPU))
        assert eligible(dict(index=1,uuid=GPU,free_mib=40000,temp=86,other_compute_pids=[1]))
        for free,temp in [(39999,86),(40000,87)]:
            assert not eligible(dict(index=1,uuid=GPU,free_mib=free,temp=temp))
    else:
        assert not sys.argv[1:]
        main()
