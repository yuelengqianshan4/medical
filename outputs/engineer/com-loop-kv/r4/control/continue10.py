"""KiTS23-only Queue 2 recovery. Run from the dedicated A6000s /data2 checkout."""
import fcntl
import json
import os
from pathlib import Path
import struct
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
R4=HERE.parent
BASE=Path('/data2/primus-baseline/loop-v2/com_loop_next/repo/experiments/loop-v2/com_loop_next_queues')
sys.path.insert(0,str(BASE))
import kits as k
PREFLIGHT=R4/'queue2_preflight.json'
HANDOFF=R4/'handoff.json'

X, D, GPU = k.X, k.D, k.A6
assert __debug__ and X == Path('/data2/primus-baseline/loop-v2/com_loop_next')
TASK = 'com-loop-queue2-kits-nomem-resume'
Q = X / 'queue2.json'
TRAIN = X / f'KiTS23_{k.OFF}_150ep.json'
STAGES = ('step1', 'step20', 'epoch15')
ARCHIVE = X / 'recovery' / 'kits_nomem_551526'
LOCK = D / 'locks/global_gpu1.lock'
FRACTION = .36  # clean A6000s reference. This branch previously peaked at 12 GiB reserved.


def eligible(g):
    return g['index'] == 1 and g['uuid'] == GPU and g['free_mib'] >= 40000 and g['temp'] < 92


def previous():
    old, row = k.load(Q), k.load(TRAIN)
    assert old['pid'] == 551526 and old['child'] == 551578 and old['lock_released'] and old['status'] == 'stopped'
    assert all(not Path('/proc', str(old[t])).exists() for t in ('pid', 'child'))
    assert old['original'] == k.cs.sources()
    assert all(k.sha(k.HERE / name) == h for name, h in old['code'].items())
    assert row['arm'] == k.OFF and row['steps'] == 2500 and row['epoch'] == 10 and row['updates']==2500 and not row['amp_skipped']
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
    for stage in STAGES[:2]:
        k.pairs(stage, k.load(X / f'KiTS23_{stage}.json')['arms'][k.OFF])
    assert not (X/'KiTS23_epoch15.release').exists() and not (X/'KiTS23_epoch15.json').exists()
    assert not ARCHIVE.exists()
    return oldpath


def archive(oldpath):
    import shutil
    items = [Q, TRAIN, oldpath, X/'logs/seg.log', X/'logs/kits_resume.log', X/'logs/kits_shared_gpu1.jsonl']
    retained = [X / f'KiTS23_{s}.{ext}' for s in STAGES[:2] for ext in ('release','json')]
    assert all(p.exists() and not p.is_symlink() for p in items)
    ARCHIVE.mkdir(parents=True, exist_ok=False)
    moved = []
    try:
        for p in retained:
            shutil.copy2(p, ARCHIVE/p.name)
        for p in items:
            target = ARCHIVE / p.relative_to(X)
            target.parent.mkdir(parents=True, exist_ok=True)
            p.rename(target)
            moved.append((target, p))
    except BaseException:
        for a,b in reversed(moved):
            a.rename(b)
        raise


def restore(self,nt):
    """Only called after native on_train_start. The original proximal reference now exists.
    Reconstruct both SHA objects and ordered loader cursors from their epoch-zero streams."""
    import torch
    from nnunetv2.utilities.checkpoints import load_checkpoint_file
    from concurrent.futures import ThreadPoolExecutor
    prev=k.load(ARCHIVE/TRAIN.name)
    assert self.current_epoch==0 and self.steps==0 and self.training_stage=='warmup_all'
    for f in ('arm','seed','memory_disabled','decoder_sha256','train_worker_seeds','val_worker_seeds','patch_size','batch_size','source_sha256','parameters','proximal_parameters'):
        assert prev[f]==self.report[f],f
    assert self.tracker.optimizer is self.optimizer and self.tracker.initial
    path=ARCHIVE/Path(prev['output_folder']).relative_to(X)/'checkpoint_latest.safetensors'
    receipt=k.load(PREFLIGHT)
    assert receipt['checkpoint_sha256']==k.sha(path) and receipt['source']==k.sha(__file__)
    ck=load_checkpoint_file(str(path),map_location='cpu')
    assert ck['current_epoch']==10 and ck['trainer_name']=='StageC_H_6x2_clean_NoMem'
    # Restore in place, preserving all Parameter objects held by the two existing groups.
    self.model.load_state_dict(ck['network_weights'],strict=True)
    self._load_optimizer_state(ck['optimizer_state'])
    self.grad_scaler.load_state_dict(ck['grad_scaler_state'])
    self.logger.load_checkpoint(ck['logging'])
    self._best_ema=ck['_best_ema']
    self.inference_allowed_mirroring_axes=ck['inference_allowed_mirroring_axes']
    self.my_init_kwargs=ck['init_args']
    self.current_epoch=ck['current_epoch']
    self.tracker.updates=prev['updates']
    self.steps=prev['steps']
    assert [len(g['params']) for g in self.optimizer.param_groups]==[340,168]
    assert [g['weight_decay'] for g in self.optimizer.param_groups]==[.05,0.]
    assert all(g['fused'] and g['lr']==prev['lr'] for g in self.optimizer.param_groups)
    assert len(self.optimizer.state)==508 and all(int(s['step'].item())==2500 for s in self.optimizer.state.values())
    assert self.grad_scaler.get_scale()==ck['grad_scaler_state']['scale'] and self.steps==self.tracker.updates==2500
    assert abs(self.tracker.relative_drift()-prev['proximal_delta_rel_l2'])<1.e-5
    del ck
    self.report.update(prev)
    self.publish('replaying_streams',checkpoint_restored=10,restored_sha256=receipt['checkpoint_sha256'],
        restarted_at=time.time(),data_cursor=0,optimizer_steps_restored=2500,amp_scale_restored=self.grad_scaler.get_scale())
    # MultiThreadedAugmenter has already consumed one warmup batch on each stream.
    # No train_step/validation_step or random GPU operation during replay.
    anchors={r['steps']:r for r in prev['history']}
    for name in ('step1','step20'):
        old=k.load(ARCHIVE/f'KiTS23_{name}.json')['arms'][k.OFF]
        anchors[old['steps']]=old
    assert sorted(anchors)==[1,21,250,1250,2500]
    def advance_val():
        for n in range(1,501):
            nt.hash_batch(self.val_stream,next(self.dataloader_val))
            if n in (50,250,500):
                assert self.val_stream.hexdigest()==anchors[n*5]['val_stream_sha256'],n
    with ThreadPoolExecutor(max_workers=1) as pool:
        val=pool.submit(advance_val)
        for n in range(1,2501):
            nt.hash_batch(self.train_stream,next(self.dataloader_train))
            if n in anchors:
                assert self.train_stream.hexdigest()==anchors[n]['stream_sha256'],n
            if n%250==0:self.publish('replaying_streams',data_cursor=n)
        val.result()
    assert self.train_stream.hexdigest()==prev['stream_sha256']
    assert self.val_stream.hexdigest()==prev['val_stream_sha256']
    self.publish('training',replayed_train=2500,replayed_val=500,stream_resume_verified=True)
    print('RESUME VERIFIED',self.current_epoch,self.steps,self.tracker.updates,self.grad_scaler.get_scale(),flush=True)


def worker():
    assert os.environ['CUDA_VISIBLE_DEVICES']==GPU
    assert int(os.environ['KITS_COORDINATOR'])==os.getppid()
    assert eligible(k.device(GPU,[os.getpid()]))
    original=k.ns.trainer_type
    def stamped(nt,name,kind):
        cls=original(nt,name,kind)
        class Continued(cls):
            def publish(self,status,**fields):
                fields.update(timing_not_claimed=True,queue_task=TASK)
                return super().publish(status,**fields)
            def on_train_start(self):
                super().on_train_start()
                restore(self,nt)
            def train_step(self,batch):
                result=super().train_step(batch)
                if self.steps in (2501,2521):
                    self.publish('training',resume_step=self.steps,resume_loss=float(result['loss']),
                        resume_lr=self.optimizer.param_groups[0]['lr'],**self.summary())
                return result
        Continued.__name__=cls.__name__
        return Continued
    k.ns.trainer_type=stamped
    k.observe_worker(k.options(X,GPU,17,FRACTION),k.K,k.OFF)


def preflight():
    from nnunetv2.utilities.checkpoints import load_checkpoint_file
    path=previous()/'checkpoint_latest.safetensors'
    ck=load_checkpoint_file(str(path),map_location='cpu')
    assert ck['current_epoch']==10 and ck['trainer_name']=='StageC_H_6x2_clean_NoMem'
    groups=ck['optimizer_state']['param_groups']
    states=ck['optimizer_state']['state']
    assert [len(g['params']) for g in groups]==[340,168]
    assert [g['weight_decay'] for g in groups]==[.05,0.]
    assert all(g['fused'] and g['lr']==k.load(TRAIN)['lr'] for g in groups)
    assert len(states)==508 and all(int(s['step'].item())==2500 for s in states.values())
    assert ck['grad_scaler_state']['scale']==131072
    assert all(len(ck['logging'][v])==10 for v in ('train_losses','val_losses','mean_fg_dice'))
    assert eligible(dict(index=1,uuid=GPU,free_mib=40000,temp=91))
    assert not eligible(dict(index=1,uuid=GPU,free_mib=40000,temp=92))
    assert not eligible(dict(index=1,uuid=GPU,free_mib=39999,temp=77))
    k.save(PREFLIGHT,dict(status='passed',source=k.sha(__file__),checkpoint_sha256=k.sha(path),
        train_sha=k.sha(TRAIN),queue_sha=k.sha(Q),epoch=10,steps=2500,groups=[340,168],
        amp=ck['grad_scaler_state'],device=GPU,trigger='after R4 completes and releases lock',timing_not_claimed=True))
    print('Q2 CPU CHECKPOINT PREFLIGHT PASSED',k.load(PREFLIGHT),flush=True)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    status=k.load(R4/'r4_status.json')
    assert status['released'] and status['status']=='complete' and len(status['phases'])==3
    assert all(p['status']=='complete' for p in status['phases'])
    pre=k.load(PREFLIGHT)
    assert pre['status']=='passed' and k.sha(__file__)==pre['source'] and k.sha(Q)==pre['queue_sha'] and k.sha(TRAIN)==pre['train_sha']
    own = k.locked()
    args = k.options(X,GPU,17,FRACTION)
    env = k.prepare(args,k.K)
    env.update(KITS_COORDINATOR=str(os.getpid()), PRIMUS_DEFER_VALIDATION='0')
    os.environ.update(env)
    folder = previous()
    doc = dict(k.provenance(),task=TASK,uuid=GPU,phase='seg',timing_not_claimed=True,
        memory_fraction=FRACTION,admission_rule='GPU 1, free_mib >= 40000, temp < 92 C',
        restart='epoch 10 checkpoint_latest + native AdamW, AMP and epoch-zero ordered train/val loader replay',
        resume_sha=pre['checkpoint_sha256'],resume_controller_sha=pre['source'],
        previous_epoch=10,archive=str(ARCHIVE),ct_sha256=k.SHA,ct_json_sha256=k.sha(k.CT),readout_sha256=k.H6_SHA,
        global_lock=str(LOCK),lock_released=False,other_compute_pids=[],barriers=list(STAGES[:2]))
    def record(status,**kw):
        doc.update(status=status,updated=time.time(),**kw)
        k.save(Q,doc)
        k.save(HANDOFF,dict(status=status,coordinator=doc['pid'],child=doc.get('child'),resumed_from_epoch=10,
             uuid=GPU,worker_status=doc.get('worker_status'),epoch=doc.get('epoch'),steps=doc.get('steps'),
             checkpoint=doc['resume_sha'],controller=doc['resume_controller_sha'],updated=doc['updated'],gpu=doc.get('gpu'),
             timing_not_claimed=True,other_compute_pids=doc['other_compute_pids'],task=TASK))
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
    assert k.sha(Q)==pre['queue_sha'] and k.sha(TRAIN)==pre['train_sha']
    archive(folder)
    try:
        observe(g)
        record('launching',admission=g)
        p = k.child(Path(__file__).resolve(),['worker'],env,GPU,X/'logs/seg.log')
        jobs['seg'] = p
        record('running',child=p.pid)
        print('START',p.pid,g,flush=True)
        stages = ['epoch15']
        next_query = 0
        while p.poll() is None:
            r = k.load(TRAIN)
            barrier = bool(stages and r.get('status') == 'waiting_'+stages[0])
            if barrier or time.monotonic() >= next_query:
                g = k.device(GPU,[p.pid])
                observe(g)
                if not eligible(g):
                    raise RuntimeError(('GPU 1 capacity/temperature stop',g))
                record('running',worker_status=r.get('status'),epoch=r.get('epoch'),steps=r.get('steps'),replay_cursor=r.get('data_cursor'),verified=r.get('stream_resume_verified',False))
                next_query = time.monotonic()+5
            if barrier:
                stage = stages.pop(0)
                ref = k.pairs(stage,r)
                assert g['ours']==[p.pid] and r['timing_not_claimed']
                old = k.load(X/'recovery/kits_nomem_3951307'/f'KiTS23_{stage}.json')['arms'][k.OFF]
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
        preflight()
    else:
        assert not sys.argv[1:]
        main()

