"""Send only matrix progress and the five lightweight requested artifacts."""
import json
import sys
import time
from pathlib import Path

OUT = Path('/data2/primus-baseline/loop-v2/stage1')
FILES = ('stage1_arm0.json','stage1_arm2_shallow8.json','stage1_arm1_align.json',
         'stage1_arm1_phaseode.json','stage1_arm3_amr.json')


def read(p):
    return json.loads(p.read_text())


def emit(kind, **payload):
    print(json.dumps({'kind':kind, **payload},ensure_ascii=False,allow_nan=False,separators=(',',':')), flush=True)


def run():
    last = {}
    sent = set()
    epoch_seen = set()
    mid_seen = set()
    aug_seen = set()
    alignment_complete = False
    while True:
        state = read(OUT/'matrix_status.json')
        phase = state.get('phase')
        for arm in (0,2,1,3):
            root = OUT/f'arm{arm}'
            tr = root/'train.json'
            if not tr.exists():
                continue
            st = tr.stat().st_mtime_ns
            if last.get(str(tr)) != st:
                last[str(tr)] = st
                record = read(tr)
                if arm not in aug_seen and record.get('augmentation_timing_by_rank'):
                    aug_seen.add(arm)
                    emit('augmentation',arm=arm,measurements=record['augmentation_timing_by_rank'])
                for row in record.get('online_validation',[]):
                    e = row['epoch']
                    if (arm,e) in epoch_seen:
                        continue
                    epoch_seen.add((arm,e))
                    train = next(r for r in record['epochs'] if r['pseudo_epoch']==e)
                    emit('online',arm=arm,epoch=e,train=train,validation=row)
        align = OUT/'stage1_arm1_align.json'
        if align.exists() and last.get('align') != align.stat().st_mtime_ns:
            last['align'] = align.stat().st_mtime_ns
            r = read(align)
            alignment_complete = r.get('status') == 'complete'
            for step,item in r.get('milestones',{}).items():
                if step not in mid_seen:
                    mid_seen.add(step)
                    emit('align_milestone',step=int(step),means={d:x['mean'] for d,x in item.items()})
        for name in FILES:
            p = OUT/name
            if name in sent or not p.exists():
                continue
            if name=='stage1_arm1_align.json' and name not in state.get('delivered',[]) and not alignment_complete:
                continue
            obj = read(p)
            if obj.get('status')=='complete':
                emit('artifact',name=name,value=obj)
                sent.add(name)
        progress = {}
        if phase and 'arm' in phase and phase[3:4].isdigit():
            a = int(phase[3])
            if phase.endswith('_train') and (p:=OUT/f'arm{a}/progress.json').exists():
                progress = read(p)
            if phase.endswith('_eval') and (p:=OUT/f'arm{a}/eval.json').exists():
                pval = read(p)
                progress = {k:pval[k] for k in ('completed_cases','expected_cases','status') if k in pval}
            if phase=='arm1_alignment' and align.exists():
                progress = {'optimizer_step':read(align).get('optimizer_step',0)}
        thumb = (phase,progress.get('step'),progress.get('completed_cases'),progress.get('optimizer_step'),state['status'])
        if last.get('heartbeat') != thumb:
            last['heartbeat'] = thumb
            emit('status',phase=phase,status=state['status'],devices=state.get('devices'),progress=progress,
                 error=state.get('error'))
        if state['status'] in ('complete','interrupted'):
            return
        time.sleep(3)


if __name__=='__main__':
    run()
