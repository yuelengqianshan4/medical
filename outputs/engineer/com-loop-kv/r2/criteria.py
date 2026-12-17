"""Precommitted ranking gates. No downstream test data or labels."""
from binding import *
import numpy as np

def head_stats(r1):
    all_slots={}
    for sz in ('160','192'):
        geom=r1['runs'][shared.H6][sz]['observation']['result']['geometry']
        y=geom['metrics'].index('Y_cos')
        js=geom['metrics'].index('JS')
        for j in range(6):
            z=np.array(geom['pairs'][f'{j+2}-{j+8}']['cases'])[:,:12,:]
            assert z.shape[:2]==(24,12)
            t=z[:,:,y]
            leave=(t.sum(0)-t)/23
            def rank(x):
                a=x[:,:,None]-x[:,None,:]
                return (a>0).sum(-1)+.5*(a==0).sum(-1)-6.
            l,r=rank(t),rank(leave)
            rho=(l*r).sum(1)/np.maximum(np.linalg.norm(l,axis=1)*np.linalg.norm(r,axis=1),1e-12)
            mu=t.mean(0)
            tail=np.quantile(t,.10,axis=0)
            jsmean=z[:,:,js].mean(0)
            ok=(mu>=.88)&(tail>=.75)&(jsmean<=.10)
            all_slots.setdefault(j,{})[sz]=dict(loo_spearman_median=float(np.median(rho)),
                       mean_Y=mu.tolist(),p10_Y=tail.tolist(),mean_js=jsmean.tolist(),qualified=ok.tolist())
    for j,s in all_slots.items():
        stable=min(s[t]['loo_spearman_median'] for t in ('160','192'))>=.60
        joint=np.logical_and(s['160']['qualified'],s['192']['qualified'])
        s.update(rank_stable=bool(stable),common=int(joint.sum()) if stable else 0)
    count=min(s['common'] for s in all_slots.values())
    return dict(by_slot=all_slots,fold=6 if count>=6 else 4 if count>=4 else 0,
                rule='six slots must each pass both sizes on >=4 common heads: Y mean >= .88, p10 >= .75, JS <= .10, median leave-one-patient-out head Spearman >= .60. Identities for execution come only from active train.')

def ratio(gen,baseline,cand):
    a=np.asarray([r[baseline]['wall_ms'] for r in gen])
    b=np.asarray([r[cand]['wall_ms'] for r in gen])
    idx=np.random.default_rng(17).integers(len(a),size=(2000,len(a)))
    return dict(ratio=float(a.mean()/b.mean()),interval95=np.quantile(a[idx].mean(1)/b[idx].mean(1),[.025,.975]).tolist())
def summarize(doc):
    result={}
    for name,seq in doc['batches'].items():
        assert all(sorted(z)==sorted(seq[0]) for z in seq)
        result[name]={}
        for arm in seq[0]:
            rows=[r[arm] for r in seq]
            fields=['wall_ms','peak_mib','increment_mib','reserved_mib']
            item={k:float(np.mean([r[k] for r in rows])) if k=='wall_ms' else max(r[k] for r in rows) for k in fields}
            item['vs']={s:ratio(seq,s,arm) for s in ('CRM','H6','P0')}
            if 'scores' in rows[0]:
                metrics={k:np.array([v for r in rows for v in r['scores'][k]]) for k in rows[0]['scores']}
                assert all(len(v)==24 and np.isfinite(v).all() for v in metrics.values())
                item['quality']={k:dict(mean=float(v.mean()),minimum=float(v.min()),
                    medians={o:float(np.median(v[i:i+8])) for o,i in [('kits',0),('hepatic',8),('lung',16)]}) for k,v in metrics.items()}
            result[name][arm]=item
    target=['192_b1','192_b4','160_b1','160_b2_train']
    assert set(target)==set(result)
    parity=all(result[n]['P0']['quality'][k]['mean']>=.9999 for n in target[:3] for k in ('pool_cos','dense'))
    status={}
    for arm in doc['candidates']:
        reasons=[]
        if not parity:reasons.append('P0_not_equivalent')
        for name in target:
            a=result[name][arm]
            minimum=1.14 if name.startswith('192') else 1.09
            for base in ('CRM','P0'):
                if a['vs'][base]['ratio']<minimum:reasons.append(f'{name}_vs_{base}')
            if 'quality' in a:
                for k,floor in [('pool_cos',.992),('dense',.965),('p01',.90)]:
                    if a['quality'][k]['mean']<floor:reasons.append(name+'_'+k)
            elif a['increment_mib']>result[name]['P0']['increment_mib']:reasons.append('train_memory')
        status[arm]=dict(pass_individual=not reasons,failed=reasons)
    gains={k:result['192_b1']['P1b']['quality'][k]['medians']['lung']-result['192_b1']['P1a']['quality'][k]['medians']['lung'] for k in ('pool_teacher','p01')}
    overhead=max(result[n]['P1b']['wall_ms']/result[n]['P1a']['wall_ms'] for n in target)-1.
    pref='P1b' if max(gains.values())>=.003 and overhead<=.03 else 'P1a'
    choice=[]
    for arm,s in status.items():
        if not s['pass_individual']:continue
        if arm=='P1b' and pref!='P1b':continue
        if arm=='P1a' and pref=='P1b' and status['P1b']['pass_individual']:continue
        choice.append(arm)
    return dict(rows=result,P0_pass=parity,decisions=status,P1_comparison=dict(gain=gains,max_time_penalty=overhead,preference=pref),
                eligible_for_review=choice,escalation='never automatic')
