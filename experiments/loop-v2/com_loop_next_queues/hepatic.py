"""One native seed-17 worker per 3090, same streams as the completed S0 and H6."""
from isolate import *
import math
import traceback

ARMS={H4:G0,OFF:G1}
REF=CLEAN/'HEPATIC_150EP_CLEAN_NATIVE_BENCHMARK.json'
FILES={H4:'HEPATIC_H4X3_150EP_CLEAN_NATIVE_BENCHMARK.json',
       OFF:'HEPATIC_NOMEM_150EP_CLEAN_NATIVE_BENCHMARK.json'}

def validate(stage,rows):
    ref=cs.reference_row(BASE,'Hepatic',stage)
    clean=load(CLEAN/f'Hepatic_{H6}_150ep.json') if stage=='done' else load(CLEAN/f'Hepatic_{stage}.json')['arms'][H6]
    for name,r in rows.items():
        cs.check_stage(options(X,ARMS[name]),'Hepatic',stage,{name:r},SPECS)
        cs.portable.check_pair([clean,r],stage)
        for field in ('train_worker_seeds','val_worker_seeds','decoder_sha256'):
            assert r[field]==clean[field]==ref[field]
        if name==OFF:
            assert r['memory_gate_delta_p10_p50_p90']==[0.,0.,0.]
    if len(rows)==2:
        cs.portable.check_pair(list(rows.values()),stage)
    return {k:ref[k] for k in ('stream_sha256','val_stream_sha256','decoder_sha256','steps')}

def score(arm):
    ne=ns.configure_paths(options(X,ARMS[arm]))
    prep,cases=ne._fold(X,'Hepatic')
    base=load(REF)
    assert base['status']=='complete' and base['case_ids']==cases and len(cases)==61
    old=base['views'][ne.PRIMARY]['arms']
    meta=load(X/f'validation_Hepatic_{arm}.json')
    assert meta['arm']==arm and meta['dataset']=='Hepatic'
    rows=ne._score_official('Hepatic',Path(meta['folder']),prep,cases,ne._pilot(X))
    view=dict(arms={S:old[S],H6:old[H6],arm:dict(**ne._summarize(rows),cases=rows)},
              paired_vs_S0={arm:ne._paired(old[S]['cases'],rows)})
    if arm==OFF:
        view['paired_vs_NoMem']={H6:ne._paired(rows,old[H6]['cases'])}
    else:
        view['paired_vs_H6']={H4:ne._paired(old[H6]['cases'],rows)}
    result={k:base[k] for k in ('status','dataset','epochs','seed','fold','primary','grid','case_ids','n_cases',
                                'nsd_tolerance_mm','bootstrap','mirror_axes_primary','patch_size','gaussian','tile_step_size')}
    result.update(views={ne.PRIMARY:view},reference_sha256=sha(REF),weights=SPECS[arm],gpu=ARMS[arm])
    save(X/FILES[arm],result)

def main():
    lock=locked()
    jobs={}
    doc=provenance()
    def emit(status,**kwargs):
        doc.update(status=status,updated=time.time(),workers={a:p.pid for a,p in jobs.items()},**kwargs)
        save(X/'queue1.json',doc)
    try:
        assert not os.environ.get('CUDA_VISIBLE_DEVICES')
        env=prepare(options(X,G0),'Hepatic')
        os.environ.update(env)
        baseline=load(REF)
        assert baseline['status']=='complete' and baseline['n_cases']==61 and baseline['seed']==17
        assert baseline['bootstrap']['draws']==10000
        paths={k:X/f'Hepatic_{k}_150ep.json' for k in ARMS}
        assert not any(p.exists() for p in paths.values())
        phases=['step1','step20','epoch15']
        for phase in phases+['done']:
            cs.reference_row(BASE,'Hepatic',phase)
            assert not (X/f'Hepatic_{phase}.release').exists()
        for k in ARMS:
            assert sha(SPECS[k]['path'])==SPECS[k]['sha256']
        old=load(CLEAN/'campaign_clean.json')
        for f in ('native_train.py','native_eval.py','colipri_trainer.py','com_model.py','clean_seg_native.py'):
            assert doc['original'][f]==old['code'][f],f
        emit('checked',devices=ARMS,seed=17,DA=12,malloc_arena_max=2,weights={k:SPECS[k] for k in ARMS})
        if '--test' in sys.argv:
            return
        while True:
            admission={k:device(u) for k,u in ARMS.items()}
            if all(idle(g) for g in admission.values()):
                break
            emit('waiting',gpu=admission)
            time.sleep(6)
        for arm,u in ARMS.items():
            jobs[arm]=child(__file__,['worker',arm],env,u,X/'logs'/f'{arm}.log')
        emit('running',phase='compile',admission=admission)
        next_check=0
        done=set()
        while len(done)<2:
            rows={k:load(path) for k,path in paths.items()}
            for k,p in jobs.items():
                if p.poll() not in (None,0) or rows[k].get('status')=='failed':
                    raise RuntimeError(f'{k} failed, see logs/{k}.log')
            if time.time()>=next_check:
                gpu={k:device(u,[jobs[k].pid]) for k,u in ARMS.items()}
                for g in gpu.values():
                    exclusive(g)
                available=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))
                emit('running',gpu=gpu,available_ram_mib=available//1024,steps={k:r.get('steps') for k,r in rows.items()})
                next_check=time.time()+8
            if phases and all(r.get('status')=='waiting_'+phases[0] for r in rows.values()):
                stage=phases.pop(0)
                reference=validate(stage,rows)
                gpu={k:device(u,[jobs[k].pid]) for k,u in ARMS.items()}
                for k,g in gpu.items():
                    exclusive(g)
                    assert g['ours']==[jobs[k].pid]
                save(X/f'Hepatic_{stage}.json',dict(dataset='Hepatic',stage=stage,arms=rows,gpu=gpu,
                    timestamp=time.time(),reference=reference))
                (X/f'Hepatic_{stage}.release').touch(exist_ok=False)
                emit('running',phase=stage+'_released',gpu=gpu)
                print(stage,reference,flush=True)
            if not (X/'after_step20.json').exists() and all(r.get('past_step20')==22 for r in rows.values()):
                assert all(math.isfinite(r['loss22']) for r in rows.values())
                save(X/'after_step20.json',dict(status='training',step=22,arms={k:r['loss22'] for k,r in rows.items()},
                    gpu={k:device(u,[jobs[k].pid]) for k,u in ARMS.items()},time=time.time()))
                emit('running',phase='training')
            for arm,p in jobs.items():
                if arm not in done and p.poll()==0:
                    row=load(paths[arm])
                    assert not phases and row['status']=='done'
                    validate('done',{arm:row})
                    score(arm)
                    done.add(arm)
            time.sleep(.3 if 'step20' in phases else 2)
        emit('complete',benchmarks=FILES)
    except BaseException:
        emit('stopped',error=traceback.format_exc())
        raise
    finally:
        cs.portable.stop_jobs(jobs)

if __name__=='__main__':
    if sys.argv[1:2]==['worker']:
        arm=sys.argv[2]
        observe_worker(options(X,ARMS[arm]),'Hepatic',arm)
    else:
        main()
