"""Recompute the clinical effects of the two frozen S0 replays on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import blosc2
import nibabel as nib
import numpy as np


ROOT = Path('/data2/primus-baseline/loop-v2/stage3-reaudit')
GT = Path('/data2/primus-baseline/kits23/dataset')
ARMS = ('S0_Fixed_L16', 'S0_L6_Gate_Skip')
REGIONS = {'kidney_and_masses': [1, 2, 3], 'masses': [2, 3], 'tumor': [2]}
METRICS = ('mean_fg_dice', 'tumor_dice')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def confusion(gt, pred):
    matrix = np.zeros((4, 4), dtype=np.int64)
    for i in range(0, gt.shape[0], 12):
        g, p = gt[i:i + 12], pred[i:i + 12]
        active = (g != 0) | (p != 0)
        g, p = g[active], p[active]
        if g.size and (g.max() > 3 or p.max() > 3):
            raise ValueError('unexpected native KiTS label')
        matrix += np.bincount(4 * g + p, minlength=16).reshape(4, 4)
        matrix[0, 0] += active.size - g.size
    return matrix


def clinical(gt, path, digest):
    binary = blosc2.decompress2(path.read_bytes(), nthreads=1)
    if sha(binary) != digest:
        raise ValueError(f'native digest mismatch at {path}')
    cm = confusion(gt, np.frombuffer(binary, dtype=np.uint8).reshape(gt.shape))
    regions = {}
    for name, ids in REGIONS.items():
        tp = int(cm[np.ix_(ids, ids)].sum())
        ref, pred = int(cm[ids, :].sum()), int(cm[:, ids].sum())
        regions[name] = dict(tp=tp, gt=ref, pred=pred,
                             dice=(2 * tp / (ref + pred)) if ref + pred else 1.)
    return dict(regions=regions, mean_fg_dice=sum(v['dice'] for v in regions.values()) / 3,
                tumor_dice=regions['tumor']['dice'], tumor_to_cyst_voxels=int(cm[2, 3]),
                gt_by_pred=cm.tolist())


def patient(task):
    root, truth, case, replay = task
    prior_dir = root / 'step2_cases' / case
    prior = json.loads((prior_dir / 'case.json').read_text())['policies']
    image = nib.as_closest_canonical(nib.load(str(truth / case / 'segmentation.nii.gz')))
    native = np.asanyarray(image.dataobj).transpose(2, 1, 0)
    if native.min() < 0 or native.max() > 3:
        raise ValueError(f'bad native GT in {case}')
    native = np.ascontiguousarray(native, dtype=np.uint8)
    result = {}
    for arm in ARMS:
        a, b = prior[arm], replay[arm]
        if tuple(native.shape) != tuple(a['native_prediction_shape']) or list(native.shape) != b['replay_native_shape']:
            raise ValueError(f'native geometry differs for {case} {arm}')
        new_path = Path(b['native_comparison']['preserved_replay_file'])
        if not new_path.is_absolute():
            new_path = root / new_path
        old = clinical(native, prior_dir / a['native_prediction_file'], a['native_prediction_sha256'])
        new = clinical(native, new_path, b['native_prediction_sha256'])
        recorded = a['metrics']
        for region in REGIONS:
            for key in ('tp', 'gt', 'pred', 'dice'):
                if recorded['regions'][region][key] != old['regions'][region][key]:
                    raise ValueError(f'archive clinical mismatch: {case}, {arm}, {region}, {key}')
        if abs(recorded['mean_fg_dice'] - old['mean_fg_dice']) > 1e-14 or recorded['tumor_to_cyst_voxels'] != old['tumor_to_cyst_voxels']:
            raise ValueError(f'archive summary mismatch for {case} {arm}')
        result[arm] = dict(original=old, replay=new,
                           delta_pp={m: 100 * (new[m] - old[m]) for m in METRICS})
    return case, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--gt-root', type=Path, default=GT)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    root = args.root
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or (root.parent / 'locks/PAUSE_IO').exists():
        raise RuntimeError('requires CPU-only environment and released PAUSE_IO')
    src = root / 'exclusive_timing.json'
    timing = json.loads(src.read_text())
    if len(timing['cases']) != 98 or timing['cases_complete'] != 98:
        raise ValueError('incomplete frozen cohort')
    tasks = ((root, args.gt_root, c, {arm: row['policies'][arm] for arm in ARMS})
             for c, row in timing['cases'].items())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        cases = dict(pool.map(patient, tasks, chunksize=1))
    arms = {}
    for arm in ARMS:
        rows = {c: row[arm] for c, row in cases.items()}
        summary = {side: {m: float(np.mean([r[side][m] for r in rows.values()])) for m in METRICS}
                   for side in ('original', 'replay')}
        summary['delta_pp'] = {m: 100 * (summary['replay'][m] - summary['original'][m]) for m in METRICS}
        summary['max_patient_abs_delta_pp'] = {}
        for m in METRICS:
            c = max(rows, key=lambda k: abs(rows[k]['delta_pp'][m]))
            summary['max_patient_abs_delta_pp'][m] = dict(case=c, absolute_pp=abs(rows[c]['delta_pp'][m]),
                                                           signed_pp=rows[c]['delta_pp'][m])
        sentinel = rows['case_00417']
        s = {side: sentinel[side]['tumor_to_cyst_voxels'] for side in ('original', 'replay')}
        s['delta_voxels'] = s['replay'] - s['original']
        s['gt_tumor_voxels'] = sentinel['original']['regions']['tumor']['gt']
        summary['case_00417_gt_tumor_pred_cyst_voxels'] = s
        arms[arm] = summary
    result = dict(status='complete', cases_complete=len(cases), policy_case_pairs=2 * len(cases),
                  archived_region_tp_gt_pred_dice_verified=2 * len(cases) * 3,
                  native_prediction_sha256_verified=4 * len(cases), run_id=timing['run_id'],
                  timing_sha256=sha(src.read_bytes()), audit_script_sha256=sha(Path(__file__).read_bytes()),
                  unit='patient-macro Dice as fractions; all differences in percentage points; replay minus original',
                  truth='Original KiTS NIfTI, nib.as_closest_canonical then transpose(2,1,0); confusion rows=GT, columns=prediction',
                  arms=arms, cases=cases)
    output = root / 'timing_replay_clinical_audit.json'
    tmp = output.with_suffix('.'+str(os.getpid())+'.partial')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    tmp.replace(output)
    print(json.dumps(arms), flush=True)


if __name__ == '__main__':
    main()
