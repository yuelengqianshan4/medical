"""Run on the workstation. Mirror JSON only and report once after verified step 22."""
from common import *
import fcntl
import math
import traceback

BASE=ROOT/'outputs/engineer/com-loop-clean/4090s-ext'
REPORT=ROOT/'.aris/workbench/outputs/engineer/COM_LOOP_4090_SINGLE_GPU_EXT.md'
HANDLE='com-loop-4090-gpu3-ext-engineer'
ACK=BASE/'watch_ack.json'
SUPER='/Users/moon/.local/share/uv/tools/superaris/bin/python'
STREAMS=['f6e08da11bb4e67827f592fa61cf89844928d602a034d35273354a4ffaf70000',
         'b8ea83da74853016ad5fa6dbbeba53fd2c98d167236ca61ac3d600cb62ee0325']

def sync():
    subprocess.run(['rsync','-acz','--timeout=35','-e',
        'ssh -a -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=12',
        '--include=solo_f/','--include=solo_f/*.json','--exclude=clean_patients.json',
        '--exclude=stage_b1_teacher_cache.json','--include=/*.json','--exclude=*',
        '4090s:'+str(X)+'/',str(BASE)+'/'],check=True,timeout=70)

def check(q):
    e=read(BASE/RESULT.name)
    assert sha(BASE/RESULT.name)==q['e1_sha256'] and e['status']=='complete'
    assert e['device_uuid']==U and e['frozen_sha256']==F_SHA and e['zero_overlap_checks']==25
    assert e['seeds']==[17,29,43] and e['bootstrap']['draws']==10000
    assert read(BASE/'cpu_checks.json')['status']==read(BASE/'lung_checks.json')['status']=='passed'
    assert len(e['paired_contrasts_3seed'])==5 and len(e['test_labels'])==310
    b=e['conversion']
    assert b['status']=='complete' and b['memory_parameters']==0
    assert [r['step'] for r in b['evaluations']]==list(range(0,501,25))
    assert b['arms']['H_6x2']['updates_executed']==500 and b['b1_sha256'].startswith('c6f5aebc9845')
    assert q['e1_seconds']<=2100 and all(not s['admission']['other_compute_pids'] for s in q['history'])
    for seed,row in e['per_seed'].items():
        assert row['stream_sha256']==read(BASE/'cpu_checks.json')['streams'][seed]
        for arm in (F,N):
            r=row['models'][arm]
            assert len(r['test_logits'])==310 and r['train_trace'][-1]['step']==300
            assert all(math.isfinite(v) for v in r['test_logits'])
    for idx,step in enumerate((1,20)):
        t=read(BASE/f'Lung_step{step}.json')
        assert t['gpu']['uuid']==U and t['gpu']['physical_index']==3 and not t['gpu']['other_compute_pids']
        assert set(t['arms'])=={'S0',F}
        for arm,r in t['arms'].items():
            assert r['stream_sha256']==t['reference']['stream_sha256']==STREAMS[idx]
            assert r['decoder_sha256']==t['reference']['decoder_sha256'] and r['decoder_sha256'].startswith('d6b8e504')
            assert r['steps']==(1 if step==1 else 21) and r['mem_fraction']==.44
            assert r['gpu_uuid']==U and r['seed']==17 and math.isfinite(r['train_loss'])
            if step==20:
                assert r['updates']>0 and r['concurrent_steps_per_second']>0
    after=read(BASE/'after_step20.json')
    assert after['step']==22 and after['route']==t['decision']
    assert not after['gpu']['other_compute_pids'] and after['gpu']['uuid']==U
    rates={a:r['concurrent_steps_per_second'] for a,r in t['arms'].items()}
    dual=sum(rates.values())>=2.6 and min(rates.values())>=1.3
    assert t['decision']==('dual' if dual else 'S0_then_F') and after['active']==(['S0',F] if dual else ['S0'])
    assert all(math.isfinite(v) for v in after['losses'].values())
    return e,b,t,after,rates

def timing(q):
    path=BASE/'queue_e1_timed_out.json'
    current=q['e1_seconds']
    if not path.exists():
        return f"E1 took {current/60:.2f} min from dispatch, excluding the queue wait of {(q['e1_start']-q['created'])/60:.2f} min."
    old=read(path)
    assert old['status']=='stopped' and 'TimeoutError' in old['error']
    assert old['uuid']==q['uuid']==U and old['updated']<=q['created']
    assert all(not h['admission']['other_compute_pids'] for h in old['history'])
    return (f"E1 exceeded the original 2,100 s budget. Attempt 1 stopped at {old['elapsed']:.1f} s. "
            f"The authorized restart reused the completed conversion and five shards, then finished seed 43 and aggregation in {current:.1f} s. "
            f"Combined execution was {old['elapsed']+current:.1f} s, excluding admission waits and downtime. "
            f"First dispatch to E1 completion spanned {(q['e1_start']+current-old['e1_start'])/60:.2f} min.")

def submit(q):
    e,b,t,after,rates=check(q)
    lines=['# 4090s GPU 3 · CoM-Loop E1 & E2','',
        f"Commit `{q['git']}`. Only physical GPU 3 `{U}` was admitted. No external compute PIDs at admission or the paired checkpoints.",
        timing(q),
        f"Frozen checkpoint `{F_SHA}`. NoMem endpoint `{b['endpoint_sha256']}`.",
        f"Clean replay `{b['b1_sha256']}` passed 500 batch checks. The 24 held-out training cases had mean cosine {b['evaluations'][0]['mean']:.6f} at step 0 and {b['evaluations'][-1]['mean']:.6f} at step 500. Memory was absent throughout conversion and downstream training. Blocks 8–13 recomputed activations during backpropagation to fit GPU 3 while preserving B4.",'',
        '## NoduleMNIST3D B2','',
        'Each new arm used 300 × B32 per seed, with the same plans as the three prior reference arms. The CIs resample 310 test images 10,000 times with seeds 17/29/43 fixed. They do not cover training-seed uncertainty.','',
        '| Model | AUROC % | AUPRC % | Acc % | Balanced acc % |','|---|---:|---:|---:|---:|']
    for name,stats in e['summary_3seed'].items():
        lines.append('| '+name+' | '+' | '.join(f"{stats[k]['mean_pct']:.4f}" for k in ('auroc','auprc','acc','balanced_acc'))+' |')
    lines+=['','| Contrast | AUROC Δ pp | 95% CI pp |','|---|---:|---:|']
    for name,row in e['paired_contrasts_3seed'].items():
        r=row['auroc']
        lo,hi=r['ci95_pp']
        lines.append(f"| {name} | {r['mean_delta_pp']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines+=['','## Native Lung','',
        f"Paired steps 2–21 ran at S0 {rates['S0']:.4f} and F {rates[F]:.4f} steps/s, aggregate {sum(rates.values()):.4f}. Each probe used memory fraction 0.44. Decision `{t['decision']}`.",
        ('Both arms continued.' if t['decision']=='dual' else 'S0 continued first. F exited after its probe and is scheduled from seed 17 after S0 validation.'),
        f"Step 22 verified for {', '.join(after['active'])}. Step-21 train digest `{STREAMS[1]}`, decoder `{t['reference']['decoder_sha256']}` match the archived references. Epoch-15 train and validation digests will be checked when available.",
        'Stage E2 remains detached for the 150-epoch results. The launch check makes no final segmentation claim.',
        f"Evidence in `outputs/engineer/com-loop-clean/4090s-ext/{RESULT.name}`, `Lung_step20.json`, `after_step20.json` and `queue.json`.",'']
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    tmp=REPORT.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines))
    tmp.replace(REPORT)
    if not any(read(p).get('outcome')=='completed' for p in (ROOT/'.aris/workbench/reports'/HANDLE).glob('*.json')):
        subprocess.run([SUPER,'-m','superaris','report',str(ROOT),'--id',HANDLE,'--outcome','completed',
            '--message','GPU 3 E1 attribution results synced and native Lung E2 verified beyond step 20. See .aris/workbench/outputs/engineer/COM_LOOP_4090_SINGLE_GPU_EXT.md'],check=True)
    save(ACK,dict(status='completed',time=time.time(),report_sha256=sha(REPORT)))

def main():
    BASE.mkdir(exist_ok=True,parents=True)
    lock=(BASE/'watch.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print(os.getpid(),file=lock,flush=True)
    prev=None
    while True:
        try:
            sync()
            q=read(BASE/'queue.json') if (BASE/'queue.json').exists() else {}
            state=(q.get('phase'),q.get('status'))
            if state!=prev:
                print(time.strftime('%FT%T%z'),state,flush=True)
                prev=state
            if q.get('status')=='stopped':
                print(q.get('error'),flush=True)
                break
            if not ACK.exists() and q.get('phase')=='E2' and (BASE/'after_step20.json').is_file():
                submit(q)
            if q.get('status')=='complete' and ACK.exists():
                return
        except Exception:
            traceback.print_exc()
        time.sleep(15 if not ACK.exists() else 60)

if __name__=='__main__':
    main()
