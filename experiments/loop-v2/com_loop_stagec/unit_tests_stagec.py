"""Gate native launch on CPU tests of the exact worker source."""
import os
import subprocess
import sys
import time
import traceback

import native_queue as q


def checks():
    r = dict(steps=21, updates=20, val_stream_sha256='v', stream_sha256='x', decoder_sha256='y',
             train_loss=1., concurrent_steps_per_second=1., peak_allocated_mib=14, peak_reserved_mib=15)
    q.check_pair([r, r], 'step20')
    z = dict(r, epoch=15, steps=3750, val_pseudo_dice=0.)
    q.check_pair([z, dict(z, val_pseudo_dice=.1)], 'epoch15')
    for stage, pair in [('step20', [r, dict(r, train_loss=float('inf'))]),
                        ('step20', [r, dict(r, stream_sha256='z')]),
                        ('step20', [r, dict(r, val_stream_sha256='z')]),
                        ('step20', [r, dict(r, decoder_sha256='z')]),
                        ('epoch15', [z, z])]:
        try:
            q.check_pair(pair, stage)
        except (RuntimeError, AssertionError):
            continue
        raise AssertionError(f'failed to reject {pair}')
    import native_prepare as p
    for dataset, (number, title, nt, nv) in p.MSD.items():
        raw = p.OUT.parent / 'datasets' / f'Task{number:02d}_{title}'
        ids = p.ids(raw / 'labelsTr')
        assert ids == p.ids(raw / 'imagesTr')
        folds = p.split(ids, nt, nv)
        if dataset == 'Lung':
            folder = p.PREP / 'Dataset006_Lung'
            assert p.read(folder / 'splits_final.json') == folds
            assert p.ids(p.OUT / 'fit' / folder.name / 'labelsTr') == folds[0]['train']
            assert p.read(folder / p.PLAN)['configurations']['3d_fullres']['patch_size'] == [160]*3
    p.verify(p.PREP / p.KIT, 391, 98)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    row = dict(code=q.sources(), started=time.time(), tests={}, device='cpu', CUDA_VISIBLE_DEVICES='')
    try:
        checks()
        row['tests']['barriers_stops_and_folds'] = 'passed'
        for script in ('test_eval.py', 'test_train.py'):
            proc = subprocess.run([sys.executable, '-B', '-u', script, '-v'], text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            print(proc.stdout, flush=True)
            row['tests'][script] = dict(exit=proc.returncode, log=proc.stdout[-3000:])
            proc.check_returncode()
        row['triton'] = q.configure_compiler()
        assert q.sources() == row['code']
        row['status'] = 'passed'
    except BaseException:
        row.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        row['elapsed_s'] = time.time()-row['started']
        q.save(q.OUT / 'unit_tests_stagec.json', row)
        print(row['status'], row['elapsed_s'], flush=True)


if __name__ == '__main__':
    main()
