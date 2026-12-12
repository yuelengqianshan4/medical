"""Prepare two MSD tasks with a training-only fingerprint. Reuse the seed-17 KiTS fold."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from nnunetv2.utilities.crossval_split import generate_crossval_split

OUT = Path(os.environ['OUT'])
ROOT = Path(os.environ['ROOT'])
RAW = OUT / 'nnUNet_raw'
PREP = OUT / 'nnUNet_preprocessed'
KIT = 'Dataset220_KiTS2023'
FOLD = ROOT / 'experiments/fold0-data' / KIT
CONFIG = 'COLIPRIPlans_3d_fullres'
PLAN = 'COLIPRIPlans.json'
MSD = {'Lung': (6, 'Lung', 50, 13), 'Hepatic': (8, 'HepaticVessel', 242, 61)}


def read(path):
    return json.loads(path.read_bytes())


def dump(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def link(path, src):
    assert src.exists(), src
    if not path.is_symlink():
        path.symlink_to(src)
    assert path.resolve() == src.resolve()


def ids(folder):
    return sorted(p.name[:-7] for p in folder.glob('*.nii.gz') if not p.name.startswith('.'))


def split(cases, nt, nv):
    splits = generate_crossval_split(cases, seed=12345, n_splits=5)
    tr, va = splits[0]['train'], splits[0]['val']
    assert (len(tr), len(va), len(set(tr + va))) == (nt, nv, nt + nv)
    assert sorted(c for fold in splits for c in fold['val']) == list(cases)
    return splits


def converted(src, folder, names, meta):
    for sub in ('imagesTr', 'labelsTr'):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    for case in names:
        link(folder / 'imagesTr' / (case + '_0000.nii.gz'), src / 'imagesTr' / (case + '.nii.gz'))
        link(folder / 'labelsTr' / (case + '.nii.gz'), src / 'labelsTr' / (case + '.nii.gz'))
    assert ids(folder / 'labelsTr') == names
    assert ids(folder / 'imagesTr') == [k + '_0000' for k in names]
    dump(folder / 'dataset.json', dict(channel_names={'0': 'CT'}, file_ending='.nii.gz',
         labels={v: int(k) for k, v in meta['labels'].items()}, numTraining=len(names)))


def prepare_msd(dataset, status):
    number, title, nt, nv = MSD[dataset]
    name = f'Dataset{number:03d}_{title}'
    source = OUT.parent / 'datasets' / f'Task{number:02d}_{title}'
    cases = ids(source / 'labelsTr')
    meta = read(source / 'dataset.json')
    assert cases == ids(source / 'imagesTr') and len(cases) == meta['numTraining']
    folds = split(cases, nt, nv)
    train = folds[0]['train']
    converted(source, RAW / name, cases, meta)
    # The extractor and planner can only enumerate training IDs, even for geometry.
    converted(source, OUT / 'fit' / name, train, meta)
    prep = PREP / name
    prep.mkdir(exist_ok=True)
    dump(prep / 'splits_final.json', folds)
    env = dict(os.environ, nnUNet_raw=str(OUT / 'fit'), nnUNet_def_n_proc='8')
    status('fingerprint', train=train, val=folds[0]['val'], fit_ids=ids(OUT / 'fit' / name / 'labelsTr'))
    subprocess.run(['nnUNetv2_extract_fingerprint', '-d', str(number), '-np', '12'], env=env, check=True)
    assert len(read(prep / 'dataset_fingerprint.json')['spacings']) == nt
    subprocess.run(['nnUNetv2_plan_experiment', '-d', str(number), '-overwrite_target_spacing',
                    '1', '1', '1', '-overwrite_plans_name', 'COLIPRIPlans'], env=env, check=True)
    plan = read(prep / PLAN)
    template = read(FOLD / PLAN)
    cfg = plan['configurations']['3d_fullres']
    assert cfg['normalization_schemes'] == ['CTNormalization'] and cfg['spacing'] == [1, 1, 1]
    cfg.update(patch_size=[160]*3, batch_size=2, architecture=template['configurations']['3d_fullres']['architecture'])
    plan['pretrain_info'] = template['pretrain_info']
    dump(prep / PLAN, plan)
    shutil.copyfile(RAW / name / 'dataset.json', prep / 'dataset.json')
    status('preprocessing', ct_stats=plan['foreground_intensity_properties_per_channel']['0'])
    subprocess.run(['nnUNetv2_preprocess', '-d', str(number), '-plans_name', 'COLIPRIPlans',
                    '-c', '3d_fullres', '-np', '12'], env=dict(os.environ, nnUNet_def_n_proc='8'), check=True)
    return prep


def prepare_kits():
    prep = PREP / KIT
    prep.mkdir(exist_ok=True)
    link(RAW / KIT, OUT.parents[1] / 'nnUNet_raw' / KIT)
    for item in ('dataset.json', PLAN, 'dataset_fingerprint.json', 'splits_final.json'):
        shutil.copyfile(FOLD / item, prep / item)
    for item in (CONFIG, 'gt_segmentations'):
        link(prep / item, FOLD / item)
    audit = read(ROOT / 'experiments/score-audit/normalization.json')['train_only']
    stats = read(prep / PLAN)['foreground_intensity_properties_per_channel']['0']
    assert all(stats[k] == v for k,v in audit.items())
    return prep


def verify(prep, nt, nv):
    cases = ids(prep / 'gt_segmentations')
    assert read(prep / 'splits_final.json') == split(cases, nt, nv)
    assert read(prep / 'dataset.json')['numTraining'] == nt + nv
    cfg = read(prep / PLAN)['configurations']['3d_fullres']
    assert (cfg['data_identifier'], cfg['spacing'], cfg['patch_size'], cfg['batch_size']) == (CONFIG, [1]*3, [160]*3, 2)
    assert cfg['normalization_schemes'] == ['CTNormalization']
    assert sorted(read(prep / CONFIG / 'fg_sampling/meta.json')['identifiers']) == cases
    for case in cases:
        for ext in ('.b2nd', '_seg.b2nd', '.pkl'):
            assert (prep / CONFIG / (case + ext)).stat().st_size > 0, case


def main(dataset):
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    report = OUT / f'prepare_{dataset}.json'
    if report.exists() and read(report)['status'] == 'complete':
        return
    row = dict(dataset=dataset, started=time.time(), seed=12345, fold=0)
    def status(state, **fields):
        row.update(fields, status=state, elapsed_s=time.time() - row['started'])
        dump(report, row)
        print(dataset, state, row['elapsed_s'], flush=True)
    try:
        status('convert')
        if dataset == 'KiTS23':
            prep = prepare_kits()
            nt, nv = 391, 98
        else:
            prep = prepare_msd(dataset, status)
            nt, nv = MSD[dataset][2:]
        verify(prep, nt, nv)
        plan = read(prep / PLAN)
        status('complete', n_train=nt, n_val=nv, path=str(prep), **read(prep / 'splits_final.json')[0],
               ct_stats=plan['foreground_intensity_properties_per_channel']['0'], config=plan['configurations']['3d_fullres'])
    except BaseException:
        status('failed', error=traceback.format_exc())
        raise


if __name__ == '__main__':
    for dataset in sys.argv[1:]:
        main(dataset)
