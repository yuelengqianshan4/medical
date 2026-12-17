"""Fold 0 native KiTS23. The Fold 1 artifact only releases the queue."""
import fcntl
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

X = Path(__file__).resolve().parent
D = X.parent
assert __debug__ and X == Path('/data2/primus-baseline/loop-v2/com_loop_p01b')
sys.path.insert(0, str(D / 'com_loop_next/repo/experiments/loop-v2/com_loop_next_queues'))
import isolate as q

K = 'KiTS23'
A = D / 'com_loop_p01'
GATE = D / 'com_loop_p02/H_6x2_fold1_clean.pt'
REFERENCE = q.CLEAN / 'KITS23_150EP_CLEAN_COM_LOOP_BENCHMARK.json'
FINAL = X / 'KITS23_P01_PHASEB_BENCHMARK.json'
ORDER = {'SharedLarge_6x2_clean': '6x2-SharedLarge', 'RRT_SVD_6x2_clean': '6x2-IndepOddEven'}
ARGS = q.options(X, q.A6, seed=17, fraction=.41)
SPECS = {}
telemetry = q.load(A / 'stage_b_p01_telemetry.json')
for arm, kind in ORDER.items():
    source = telemetry['arms'][arm]
    assert source['status'] == 'complete' and source['endpoint_step'] == 500
    SPECS[arm] = dict(path=str(A / 'work' / (arm + '_500.pt')),
                      kind=kind, sha256=source['endpoint_sha256'])
q.SPECS.update(SPECS)


def training_log(arm):
    return X / f'{K}_{arm}_150ep.json'


def pair(arm, stage, row):
    q.cs.check_stage(ARGS, K, stage, {arm: row}, SPECS)
    if stage == 'done':
        ref = q.load(q.CLEAN / f'{K}_{q.H6}_150ep.json')
    else:
        ref = q.load(q.CLEAN / f'{K}_{stage}.json')['arms'][q.H6]
    q.cs.portable.check_pair([ref, row], stage)
    assert ref['train_worker_seeds'] == row['train_worker_seeds']
    assert ref['val_worker_seeds'] == row['val_worker_seeds']
    return {k: ref[k] for k in ('steps', 'decoder_sha256', 'stream_sha256', 'val_stream_sha256')}


def preflight():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    ne = q.ns.configure_paths(ARGS)
    import torch
    import native_train as nt
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    torch.set_num_threads(1)
    _, cases = ne._fold(X, K)
    ref = q.load(REFERENCE)
    assert ref['status'] == 'complete' and ref['case_ids'] == cases and len(cases) == 98
    assert ref['seed'] == 17 and ref['fold'] == 0 and ref['primary'] == ne.PRIMARY
    for view in (ne.PRIMARY, ne.SECONDARY):
        for arm in (q.S, q.H6):
            assert sorted(ref['views'][view]['arms'][arm]['cases']) == cases
    assert q.load(A / 'P0_1_EQUAL_BUDGET_BENCHMARK.json')['status'] == 'complete'
    assert q.ns.configure_paths(ARGS)._pilot(X).LOOP == D
    tests = {}
    for arm, spec in SPECS.items():
        plans, data, digest = q.ns.get_plan(ARGS, K, arm, spec)
        trainer = q.ns.trainer_type(nt, arm, spec['kind'])
        cfg = PlansManager(plans)
        n = cfg.get_label_manager(data).num_segmentation_heads
        torch.random.default_generator.manual_seed(17)
        net = trainer.build_network_architecture(cfg, cfg.get_configuration('3d_fullres'), 1, n)
        net, mismatch = trainer.load_pretrained_weights(net, spec['path'])
        assert not mismatch and nt.decoder_sha(net) == q.cs.DECODER_3
        assert net.encoder.kind == spec['kind'] and all(p.requires_grad for p in net.parameters())
        with torch.inference_mode():
            pred = net.eval()(torch.zeros(1, 1, 32, 32, 32))
        assert pred.shape == (1, 3, 32, 32, 32) and torch.isfinite(pred).all()
        tests[arm] = dict(kind=net.encoder.kind, source_sha256=digest,
                          parameters=sum(p.numel() for p in net.parameters()), output=list(pred.shape))
        print(arm, tests[arm], flush=True)
        del net
    assert not torch.cuda.is_initialized()
    q.save(X / 'cpu_checks.json', dict(status='passed', fold=0, dataset=K, cases=len(cases),
           seed=17, arms=tests, specs=SPECS, cuda_initialized=False, decoder_sha256=q.cs.DECODER_3))


def score(arm):
    ne = q.ns.configure_paths(ARGS)
    prep, cases = ne._fold(X, K)
    meta = q.load(X / f'validation_{K}_{arm}.json')
    assert meta['arm'] == arm and meta['dataset'] == K
    ref = q.load(REFERENCE)
    primary = ne._score_official(K, Path(meta['folder']), prep, cases, ne._pilot(X))
    out = {}
    for view, rows in ((ne.PRIMARY, primary), (ne.SECONDARY, meta[ne.SECONDARY]['cases'])):
        assert sorted(rows) == ref['case_ids'] == cases and len(cases) == 98
        old = ref['views'][view]['arms']
        out[view] = dict(metrics=dict(**ne._summarize(rows), cases=rows),
                         vs_S0=ne._paired(old[q.S]['cases'], rows),
                         vs_H6=ne._paired(old[q.H6]['cases'], rows))
    q.save(X / f'{arm}_scores.json', dict(status='complete', arm=arm, views=out))


def summarize(doc):
    ref = q.load(REFERENCE)
    grp = ref['views']
    ref.pop('scoring_seconds', None)
    ref['sources'] = {k: ref['sources'][k] for k in (q.S, q.H6)}
    ref['clean_weights'] = {q.H6: ref['clean_weights'][q.H6]}
    for v in grp.values():
        v['arms'] = {k: v['arms'][k] for k in (q.S, q.H6)}
        v['paired_vs_S0'] = {q.H6: v['paired_vs_S0'][q.H6]}
        v['paired_vs_H_6x2_clean'] = {}
    for arm in ORDER:
        scores = q.load(X / f'{arm}_scores.json')
        assert scores['status'] == 'complete' and scores['arm'] == arm
        for view, block in scores['views'].items():
            grp[view]['arms'][arm] = block['metrics']
            grp[view]['paired_vs_S0'][arm] = block['vs_S0']
            grp[view]['paired_vs_H_6x2_clean'][arm] = block['vs_H6']
        src = X / f'validation_{K}_{arm}.json'
        ref['sources'][arm] = {ref['primary']: str(Path(q.load(src)['folder']) / 'summary.json'),
                               ref['secondary']['view']: str(src)}
        ref['clean_weights'][arm] = SPECS[arm]['sha256']
    ref.update(phase='P0-1 B', order=list(ORDER), previous=str(REFERENCE), timing_not_claimed=True,
               steps=37500, batch_size=2, phase_a_step=500, other_compute_pids=doc['other_compute_pids'],
               stream_reference=q.H6, stream_checks=doc['checks'])
    q.save(FINAL, ref)


def launch():
    assert not FINAL.exists()
    local = (X / 'phaseb.lock').open('a')
    fcntl.flock(local, fcntl.LOCK_EX | fcntl.LOCK_NB)
    checks = q.load(X / 'cpu_checks.json')
    assert checks['status'] == 'passed' and checks['specs'] == SPECS
    env = q.prepare(ARGS, K)
    env['P01B_PARENT'] = str(os.getpid())
    worker = lock = None
    scorers = {}
    doc = dict(pid=os.getpid(), gpu_index=1, uuid=q.A6, lock_released=True, order=list(ORDER),
               gate=str(GATE), admission='free_mib >= 48000 and temp < 92', timing_not_claimed=True,
               other_compute_pids=[], checks={}, completed=[], launches=[], seed=17, fold=0)
    def record(status, **kw):
        if 'gpu' in kw:
            doc['other_compute_pids'] = sorted(set(doc['other_compute_pids']) | set(kw['gpu']['other_compute_pids']))
        doc.update(kw, status=status, updated=time.time())
        q.save(X / 'queue.json', doc)

    def stop(*_):
        raise InterruptedError('Phase B stop requested')
    signal.signal(signal.SIGTERM, stop)
    try:
        record('waiting_fold1', arm=next(iter(ORDER)), worker=None)
        while not GATE.is_file():
            for _ in range(6):
                time.sleep(3)
                if GATE.is_file():
                    break
            record('waiting_fold1')
        assert GATE.stat().st_size > 0
        for arm in ORDER:
            report = training_log(arm)
            assert not report.exists()
            stages = ['step1', 'step20', 'epoch15']
            assert not any((X / f'{K}_{name}.release').exists() for name in stages)
            doc['checks'][arm] = {}
            while True:
                record('waiting_lock', arm=arm, worker=None, lock_released=True)
                lock = (D / 'locks/global_gpu1.lock').open('r')
                fcntl.flock(lock, fcntl.LOCK_EX)
                g = q.device(q.A6)
                if g['free_mib'] >= 48000 and g['temp'] < 92:
                    break
                lock.close()
                record('waiting_capacity', gpu=g)
                time.sleep(8)
            worker = q.child(Path(__file__).resolve(), ['worker', arm], env, q.A6, X / 'logs' / (arm + '.log'))
            doc['launches'].append(dict(arm=arm, worker=worker.pid, admission=g))
            record('running', worker=worker.pid, gpu=g, lock_released=False, steps=0, epoch=0)
            print('start', arm, worker.pid, flush=True)
            sample = 0
            while worker.poll() is None:
                row = q.load(report)
                if time.monotonic() >= sample:
                    g = q.device(q.A6, [worker.pid])
                    record('running', gpu=g, phase=row.get('status'), steps=row.get('steps', 0), epoch=row.get('epoch', 0))
                    if g['temp'] >= 92 or g['free_mib'] < 4096:
                        raise RuntimeError(f'Capacity or thermal limit {g}')
                    sample = time.monotonic() + 8
                if stages and row.get('status') == 'waiting_' + stages[0]:
                    name = stages.pop(0)
                    reference = pair(arm, name, row)
                    gpu = q.device(q.A6, [worker.pid])
                    assert gpu['ours'] == [worker.pid]
                    doc['checks'][arm][name] = reference
                    q.save(X / f'{K}_{arm}_{name}.json', dict(dataset=K, stage=name, arms={arm: row},
                           gpu=gpu, reference=reference, paired_with=q.H6, timing_not_claimed=True))
                    (X / f'{K}_{name}.release').touch(exist_ok=False)
                    record('running', phase=name, gpu=gpu, steps=row['steps'], epoch=row['epoch'])
                    print(arm, name, row['steps'], row['updates'], row['train_loss'], flush=True)
                time.sleep(.5 if len(stages) > 1 else 3)
            lock.close()
            if worker.returncode:
                raise RuntimeError(f'{arm} exited {worker.returncode}')
            row = q.load(report)
            assert not stages and row['status'] == 'done'
            doc['checks'][arm]['done'] = pair(arm, 'done', row)
            for name in ('step1', 'step20', 'epoch15'):
                (X / f'{K}_{name}.release').rename(X / f'{K}_{arm}_{name}.release')
            doc['completed'].append(arm)
            record('validated', worker=None, lock_released=True, steps=row['steps'], epoch=row['epoch'])
            with (X / 'logs' / (arm + '_score.log')).open('ab') as log:
                scorers[arm] = subprocess.Popen(['nice', '-n', '12', 'ionice', '-c', '2', '-n', '7', sys.executable,
                        '-B', '-u', str(Path(__file__).resolve()), 'score', arm], cwd=X, env=env,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        record('scoring', scorers={k: p.pid for k, p in scorers.items()})
        for arm, p in scorers.items():
            if p.wait():
                raise RuntimeError(f'Failed to score {arm}')
        summarize(doc)
        record('complete', benchmark=str(FINAL))
    except BaseException:
        if worker is not None and worker.poll() is None:
            q.cs.portable.stop_jobs({'ours': worker})
        if lock is not None:
            lock.close()
        record('stopped', worker=None, lock_released=True, error=traceback.format_exc())
        raise

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'worker':
        assert GATE.is_file() and int(os.environ['P01B_PARENT']) == os.getppid()
        q.observe_worker(ARGS, K, sys.argv[2])
    else:
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        if cmd == 'cpu':
            os.environ.update(q.prepare(ARGS, K))
            preflight()
        elif cmd == 'score':
            score(sys.argv[2])
        elif cmd == 'run':
            launch()
        else:
            raise ValueError(cmd)
