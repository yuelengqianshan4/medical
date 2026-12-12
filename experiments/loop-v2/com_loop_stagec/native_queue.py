"""Two native workers on physical GPU 1. No device discovery on other cards."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

OUT = Path(os.environ['OUT'])
CODE = Path(__file__).resolve().parent
PCI = '00000000:B8:00.0'
UUID = 'GPU-6ef3e516-41be-9607-5a42-2f987784592a'
MIN_FREE_MIB = 50000
FRACTION = 0.40
BUDGET = 36000
WAVES = {'Lung': ('S0', 'H_6x2'), 'Hepatic': ('S0', 'H_6x2'), 'KiTS23': ('H_6x2', 'H_4x3')}
FILES = {'Lung': 'LUNG_150EP_NATIVE_BENCHMARK.json', 'Hepatic': 'HEPATIC_150EP_NATIVE_BENCHMARK.json',
         'KiTS23': 'KITS23_150EP_COM_LOOP_BENCHMARK.json'}


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def save(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sources():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(CODE.iterdir()) if p.suffix in ('.py', '.sh')}


def gpu(own=()):
    def query(kind, fields):
        return subprocess.check_output(['nvidia-smi', '-i', PCI, '--query-' + kind + '=' + fields,
                                        '--format=csv,noheader,nounits'], text=True, timeout=5).strip()
    line = query('gpu', 'index,pci.bus_id,uuid,memory.total,memory.free,utilization.gpu,temperature.gpu')
    idx, bus, uuid, total, free, util, temp = map(str.strip, line.split(','))
    assert (idx, bus, uuid) == ('1', PCI, UUID), line
    pids = set(map(int, query('compute-apps', 'pid').split()))
    return dict(physical_index=1, bus=PCI, uuid=UUID, total_mib=int(total), free_mib=int(free),
                util=int(util), temp_c=int(temp), other_compute_pids=sorted(pids.difference(own)),
                our_compute_pids=sorted(pids.intersection(own)))


def check_source():
    tests = read(OUT / 'unit_tests_stagec.json')
    assert tests['status'] == 'passed' and tests['code'] == sources(), 'untested source files'


def configure_compiler():
    import torch._inductor.config as cfg
    flags = {}
    for k in ('mix_order_reduction', 'mix_order_reductions'):
        if hasattr(cfg.triton, k):
            setattr(cfg.triton, k, False)
            flags[k] = getattr(cfg.triton, k)
    assert flags and not any(flags.values())
    return flags


def worker(dataset, arm):
    check_source()
    assert arm in WAVES[dataset]
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUID and os.environ['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
    info = gpu()
    assert info['free_mib'] >= MIN_FREE_MIB, info
    import torch
    flags = configure_compiler()
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(FRACTION, 0)
    print(dataset, arm, os.getpid(), flags, info, 'memory fraction', FRACTION, flush=True)
    from native_train import run
    run(dataset, arm)


def check_pair(rows, stage):
    left, right = rows
    for field in ('steps', 'stream_sha256', 'val_stream_sha256', 'decoder_sha256'):
        assert left[field] and left[field] == right[field], (stage, field, left[field], right[field])
    for r in rows:
        assert math.isfinite(r['train_loss']), (stage, 'nonfinite loss')
        if stage == 'step20':
            assert r['steps'] == 21 and r['updates'] > 0 and 0 < r['concurrent_steps_per_second'] < math.inf
            assert 0 < r['peak_allocated_mib'] <= r['peak_reserved_mib']
        if stage in ('epoch15', 'done'):
            assert math.isfinite(r['val_pseudo_dice']), (stage, 'nonfinite pseudo Dice')
            assert r['epoch'] == (15 if stage == 'epoch15' else 150) and r['steps'] == r['epoch'] * 250
    if stage == 'epoch15' and all(r['val_pseudo_dice'] == 0 for r in rows):
        raise RuntimeError('both arms have zero validation pseudo Dice at epoch 15')


def stop_own_jobs(jobs):
    # Every child below owns a new session. Do not signal unrelated GPU processes.
    for proc in jobs.values():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for proc in jobs.values():
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def start(name, command, env):
    with (OUT / 'logs' / (name + '.log')).open('ab') as log:
        return subprocess.Popen([sys.executable, '-B', '-u', *command], env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)


def main():
    import fcntl
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    lock = (OUT.parent / 'locks/global_gpu1.lock').open('r')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check_source()
    receipt = OUT / 'campaign.json'
    assert not receipt.exists(), 'do not overwrite a previous campaign'
    started = time.time()
    deadline = started + BUDGET
    campaign = dict(started=started, deadline=deadline, budget_s=BUDGET, pid=os.getpid(),
                    admission_free_mib=MIN_FREE_MIB, memory_fraction=FRACTION, waves=WAVES,
                    code=sources(), completed=[], other_compute_pids=[])
    jobs = {}
    observed = set()
    def record(status, **kw):
        campaign.update(kw, status=status, updated=time.time(), remaining_s=round(deadline-time.time(), 2),
                        other_compute_pids=sorted(observed), workers={k:v.pid for k,v in jobs.items()})
        save(receipt, campaign)

    def abort(sig, frame):
        raise TimeoutError(f'campaign interrupted by {sig}')

    def sample():
        info = gpu([p.pid for p in jobs.values()])
        observed.update(info['other_compute_pids'])
        campaign['gpu'] = info
        if info['temp_c'] >= 89 or info['free_mib'] < 2048:
            raise RuntimeError(f'GPU thermal or capacity stop {info}')
        if shutil.disk_usage(OUT).free < 60 * 2**30:
            raise OSError('data2 space below 60 GiB')
        return info

    signal.signal(signal.SIGALRM, abort)
    signal.signal(signal.SIGTERM, abort)
    signal.alarm(BUDGET - 4)
    try:
        for dataset, arms in WAVES.items():
            campaign.update(dataset=dataset, phase='admission')
            check_source()
            while True:
                prepared = read(OUT / f'prepare_{dataset}.json')
                if prepared.get('status') == 'failed':
                    raise RuntimeError(prepared['error'])
                if prepared.get('status') == 'complete' and gpu()['free_mib'] >= MIN_FREE_MIB:
                    break
                record('waiting', preparation=prepared.get('status'))
                time.sleep(10)
            info = sample()
            assert info['free_mib'] >= MIN_FREE_MIB
            paths = [OUT / f'{dataset}_{arm}_150ep.json' for arm in arms]
            barriers = ['step1', 'step20', 'epoch15']
            assert not any(p.exists() for p in paths)
            assert not any((OUT / f'{dataset}_{s}.release').exists() for s in barriers)
            wave_start = time.time()
            record('running', phase='spawn', preparation='complete', wave_start=wave_start, admission=info)
            for arm in arms:
                jobs[arm] = start(f'{dataset}_{arm}', ['native_queue.py', 'worker', dataset, arm],
                                  dict(os.environ, CUDA_VISIBLE_DEVICES=UUID, NVIDIA_VISIBLE_DEVICES=UUID))
            record('running', phase='compile')
            next_sample = 0
            while True:
                if time.time() >= next_sample:
                    sample()
                    next_sample = time.time() + 10
                    record('running')
                rows = [read(p) for p in paths]
                for arm, row in zip(arms, rows):
                    rc = jobs[arm].poll()
                    if rc not in (None, 0) or row.get('status') == 'failed':
                        raise RuntimeError(f'{dataset} {arm} rc={rc}, see logs/{dataset}_{arm}.log')
                    if rc == 0 and row.get('status') != 'done':
                        raise RuntimeError(f'{dataset} {arm} incomplete')
                if barriers and all(r.get('status') == 'waiting_' + barriers[0] for r in rows):
                    stage = barriers.pop(0)
                    check_pair(rows, stage)
                    obs = sample()
                    event = dict(dataset=dataset, stage=stage, timestamp=time.time(), gpu=obs,
                                 arms={arm:{k:v for k,v in row.items() if k != 'history'}
                                       for arm,row in zip(arms,rows)})
                    if stage == 'step20':
                        assert len(obs['our_compute_pids']) == 2
                        event['aggregate_patches_per_s'] = 2 * sum(r['concurrent_steps_per_second'] for r in rows)
                    save(OUT / f'{dataset}_{stage}.json', event)
                    (OUT / f'{dataset}_{stage}.release').touch(exist_ok=False)
                    record('running', phase='preflight' if stage == 'step1' else 'train')
                    print(dataset, stage, 'released', time.time(), flush=True)
                if all(p.poll() == 0 for p in jobs.values()):
                    assert not barriers
                    check_pair([read(p) for p in paths], 'done')
                    break
                time.sleep(0.25 if 'step20' in barriers else 2)
            jobs.clear()
            jobs['benchmark'] = start(f'{dataset}_benchmark',
                ['-c', 'import native_eval,sys; native_eval.benchmark(sys.argv[1])', dataset], os.environ.copy())
            record('running', phase='benchmark')
            while jobs['benchmark'].poll() is None:
                time.sleep(5)
                record('running')
            assert jobs['benchmark'].returncode == 0 and read(OUT / FILES[dataset]), 'benchmark missing'
            jobs.clear()
            campaign['completed'].append(dict(dataset=dataset, seconds=time.time()-wave_start, path=FILES[dataset]))
            record('running', phase='wave_complete')
        record('complete', phase='complete')
    except BaseException as err:
        signal.alarm(0)
        stop_own_jobs(jobs)
        record('timed_out' if time.time() >= deadline-6 else 'paused', error=str(err), trace=traceback.format_exc())
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        main()
    else:
        assert sys.argv[1] == 'worker'
        worker(*sys.argv[2:])
