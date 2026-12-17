"""Local, idempotent watcher. Never launches a trainer. Only reports verified final results."""
from pathlib import Path
import sys,os,time,subprocess,json,hashlib,math,statistics,fcntl,traceback
HERE=Path(__file__).resolve().parent
M=HERE.parents[2]/'com-loop-clean/A6000s-ext'
R=M.parent/'A6000s'
ROOT=Path.cwd()
TASK='com-loop-queue2-kits-nomem-resume'
RUN=None
UUID='GPU-6ef3e516-41be-9607-5a42-2f987784592a'
ARM='H_6x2_clean_NoMem'
H6='H_6x2_clean'
WEIGHT='3abdda50419cfd3e3ed06748ae05c793b59c710ec44d60cdf3858cf88e6f233e'
TRAIN=M/f'KiTS23_{ARM}_150ep.json'
FINAL=M/'KITS23_NOMEM_150EP_CLEAN_BENCHMARK.json'
PREV=R/'KITS23_150EP_CLEAN_COM_LOOP_BENCHMARK.json'
VALID=M/f'validation_KiTS23_{ARM}.json'
REPORTS=ROOT/'.aris/workbench/reports'/TASK
REMOTE='/data2/primus-baseline/loop-v2/com_loop_next'
SSH='ssh -a -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10'
assert __debug__ and M==ROOT/'outputs/engineer/com-loop-clean/A6000s-ext' and (ROOT/'.aris/workbench/launch.json').exists()

def read(p):
    return json.loads(p.read_bytes()) if p.is_file() else {}
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def state(status,**kw):
    val=dict(status=status,monitor=os.getpid(),epoch_time=time.time(),task=TASK,**kw)
    t=HERE/'monitor.tmp'
    t.write_text(json.dumps(val,indent=2,allow_nan=False)+'\n')
    t.replace(HERE/'monitor.json')
    print(time.strftime('%Y-%m-%dT%H:%M:%S%z'),status,kw,flush=True)

def sync():
    subprocess.run(['rsync','-acz','--timeout=50','-e',SSH,'--include=/*.json','--exclude=*',
                    'A6000s:'+REMOTE+'/',str(M)+'/'],timeout=80,check=True)

def controls(q):
    assert (q['pid'],q['task'],q['uuid'])==(RUN,TASK,UUID) and q['child']>1 and q['child']!=551578
    assert q['previous_epoch']==10 and q['resume_controller_sha']==digest(HERE/'continue10.py')
    assert q['resume_sha']==read(HERE.parent/'queue2_preflight.json')['checkpoint_sha256']
    assert q['timing_not_claimed'] and q['readout_sha256']==WEIGHT
    g=q['admission']
    assert g['index']==1 and g['uuid']==UUID and g['free_mib']>=40000 and g['temp']<92
    assert q['ct_json_sha256']==digest(M/'CTRATE_NOMEM_STAGEB_BENCHMARK.json')
    assert q['code']['kits_resume.py']==digest(ROOT/'experiments/loop-v2/com_loop_next_queues/kits_resume.py')
    assert digest(PREV)=='8493c8ff1b97df34328ff04e16a0bdbd41f79b9fafe152c078f1efd1c37f429a'
def compare(a,b):
    for key in ('steps','decoder_sha256','stream_sha256','val_stream_sha256','train_worker_seeds','val_worker_seeds'):
        assert a[key]==b[key],key
    assert a['memory_gate_delta_p10_p50_p90']==[0.,0.,0.] and a['memory_disabled']
    assert a['arm']==ARM and a['seed']==17 and a['source_sha256']==WEIGHT and a['timing_not_claimed']
def barriers(stages):
    for stage in stages:
        f=f'KiTS23_{stage}.json'
        b=read(M/f)
        assert b['timing_not_claimed'] and b['old_attempt_stream_verified']
        a=b['arms'][ARM]
        assert a['steps']==dict(step1=1,step20=21,epoch15=3750)[stage]
        compare(a,read(R/f)['arms'][H6])
        compare(a,read(M/'recovery/kits_nomem_3951307'/f)['arms'][ARM])
def close(x,y):
    assert abs(x-y)<1.e-8,(x,y)
def validate(q,t):
    assert q['status']=='complete' and q['phase']=='done' and q['lock_released']
    assert q['barriers']==['step1','step20','epoch15']
    controls(q)
    barriers(q['barriers'])
    assert t['checkpoint_restored']==10 and t['optimizer_steps_restored']==2500 and t['stream_resume_verified']
    assert t['replayed_train']==2500 and t['replayed_val']==500 and t['restored_sha256']==q['resume_sha']
    assert t['status']=='done' and t['epoch']==150 and t['steps']==37500
    assert t['amp_skipped']+t['updates']==37500 and t['updates']>0
    assert t['patch_size']==[160]*3 and t['batch_size']==2 and t['gpu_uuid']==UUID
    compare(t,read(R/'KiTS23_H_6x2_clean_150ep.json'))
    f=read(FINAL)
    assert f['status']=='complete' and f['timing_not_claimed'] and f['queue_task']==TASK and f['gpu_uuid']==UUID
    assert q['result_sha256']==digest(FINAL) and f['training_sha256']==digest(TRAIN)
    assert f['prior_sha256']==digest(PREV) and f['clean_weights'][ARM]==WEIGHT
    assert f['dataset']=='KiTS23' and f['seed']==17 and f['fold']==0 and f['epochs']==150
    assert f['mirror_axes_primary']==[0,1,2] and f['primary']=='official_8view' and f['tile_step_size']==.5 and f['gaussian']
    assert f['grid']=='native' and f['n_cases']==len(set(f['case_ids']))==len(f['case_ids'])==98 and 'case_00417' in f['case_ids']
    assert f['case_ids']==read(PREV)['case_ids'] and f['bootstrap']['draws']==10000
    assert read(VALID)['arm']==ARM
    out={}
    for view in ['official_8view','fast_1view']:
        v=f['views'][view]
        group=v['arms']
        z=group[ARM]
        assert z['n']==98 and all(set(group[k]['cases'])==set(f['case_ids']) for k in (ARM,H6,'S0'))
        for case,row in z['cases'].items():
            assert row['case_id']==case
            for label,m in row['regions'].items():
                assert all(group[k]['cases'][case]['regions'][label]['gt']==m['gt'] for k in (H6,'S0'))
        for metric in ('dice','nsd'):
            key='mean_fg_'+metric
            for name,u in z['regions'].items():
                entries=[r['regions'][name] for r in z['cases'].values()]
                close(u[metric],statistics.mean(a[metric] for a in entries if a['gt'] or a['pred']))
            close(z[key],statistics.mean(i[metric] for i in z['regions'].values()))
            close(v['paired_vs_NoMem'][H6][key]['delta_pp'],100*(group[H6][key]-z[key]))
            close(v['paired_vs_S0'][ARM][key]['delta_pp'],100*(z[key]-group['S0'][key]))
        out[view]=dict(FG=100*z['mean_fg_dice'],tumor=100*z['regions']['tumor']['dice'],NSD=100*z['mean_fg_nsd'],
            minus_H6=100*(z['mean_fg_dice']-group[H6]['mean_fg_dice']),minus_S0=100*(z['mean_fg_dice']-group['S0']['mean_fg_dice']))
    return out
def reported():
    return any(read(f).get('outcome')=='completed' for f in REPORTS.glob('*.json'))
def main():
    global RUN
    lock=(HERE/'monitor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not reported():
        h=read(HERE.parent/'handoff.json')
        if h.get('status')=='launching' or (h and not h.get('child')):
            try:
                subprocess.run(['rsync','-rtz','--timeout=40','-e',SSH,'A6000s:/data2/primus-baseline/loop-v2/com_loop_kv/r4/handoff.json',str(HERE.parent)+'/'],timeout=50,check=True)
            except (OSError,subprocess.SubprocessError):
                pass
        if h.get('status') in ('running','scoring','complete') and h.get('child'):
            RUN=h['coordinator']
            assert h['task']==TASK and h['uuid']==UUID
            break
        if h.get('status')=='stopped':
            state('stopped',reason='handoff stopped')
            return
        time.sleep(11)
    last=0.
    while not reported():
        try:
            q=read(M/'queue2.json')
            # Existing campaign mirror runs every 45 seconds. Fetch independently on staleness or finalization.
            if time.time()-q.get('updated',0)>90 or time.time()-last>300 or q.get('status')=='complete':
                sync()
                last=time.time()
                q=read(M/'queue2.json')
            if q.get('pid')==551526:
                time.sleep(5)
                last=0.
                continue
            if q.get('pid')!=RUN or q.get('task')!=TASK:
                state('superseded',coordinator=q.get('pid'))
                return
            if q['status']=='stopped':
                state('stopped',error=q.get('error'))
                return
            t=read(TRAIN)
            controls(q)
            if q['status']=='complete' and q['lock_released']:
                out=validate(q,t)
                x,y=out['official_8view'],out['fast_1view']
                state('verified',metrics=out,result_sha256=digest(FINAL))
                if reported():return
                msg=('KiTS23 H6 clean NoMem verified, seed 17, 150 epochs / 37500 steps. '
                     f"98 native cases, official 8-view FG {x['FG']:.4f}%, tumor {x['tumor']:.4f}%, NSD {x['NSD']:.4f}%, "
                     f"FG vs H6 {x['minus_H6']:+.4f} pp, vs S0 {x['minus_S0']:+.4f} pp. Fast 1-view FG {y['FG']:.4f}%. "
                     'Paired streams verified. Shared GPU 1 lock released. timing_not_claimed=true. '
                     'outputs/engineer/com-loop-clean/A6000s-ext/'+FINAL.name)
                res=subprocess.run([sys.executable,'-B','-m','superaris','report','.', '--id',TASK,
                     '--outcome','completed','--message',msg],text=True,stdout=subprocess.PIPE,check=True,timeout=60)
                print(res.stdout,flush=True)
                assert reported()
                state('reported',metrics=out,result_sha256=digest(FINAL))
                return
            if all((M/f'KiTS23_{s}.json').is_file() for s in q.get('barriers',[])):
                barriers(q.get('barriers',[]))
            state('monitoring',phase=q['phase'],worker=t.get('status'),committed_epochs=t.get('epoch'),
                steps=t.get('steps'),barriers=q.get('barriers'),heartbeat_age_s=round(time.time()-q['updated'],1),
                timing_not_claimed=True,gpu=q.get('gpu',{}))
        except (subprocess.SubprocessError, OSError, ValueError, KeyError) as e:
            state('retrying_sync',error=repr(e))
        time.sleep(25)
if __name__=='__main__':
    if sys.argv[1:]==['--self-check']:
        q=read(M/'queue2.json')
        controls(q)
        barriers(['step1','step20'])
        t=read(TRAIN)
        assert t['steps']>=22 and t['past_step20']==22 and t['timing_not_claimed']
        print('confirmed',q['child'],t['epoch'],t['steps'],t['loss22'])
    else:
        assert sys.argv[1:]==[]
        try:main()
        except Exception:
            state('verification_error',error=traceback.format_exc())
            raise


