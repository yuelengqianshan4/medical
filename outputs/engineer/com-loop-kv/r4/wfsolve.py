"""Pure Python exact budget solver and two-cut identification audit. No Torch needed."""
import math, itertools, hashlib, json
from pathlib import Path
BASE=(16,16,32,32,32,32,48)
COST=(3456,)*4+(6336,)*3
BUDGET=6248448
def solve(gains,costs,mins,cap):
    """g[i][j] is the gain buying unit j + 1. Each cell must take a prefix."""
    assert len(gains)==len(costs)==len(mins)
    left=cap-sum(c*r for c,r in zip(costs,mins))
    assert left>=0
    groups={c:[] for c in sorted(set(costs))}
    assert 1<=len(groups)<=2
    for i,(g,c,m) in enumerate(zip(gains,costs,mins)):
        assert 0<=m<=len(g) and all(math.isfinite(v) and v>=0 for v in g)
        assert all(a>=b-1e-12 for a,b in zip(g,g[1:]))
        groups[c].extend((v,i,j) for j,v in enumerate(g) if j>=m)
    if len(groups)==1: groups[cap+1]=[]
    a,b=groups
    for rows in groups.values(): rows.sort(key=lambda t:(-t[0],t[1],t[2]))
    p,q=([0.]+list(itertools.accumulate(t[0] for t in rows)) for rows in groups.values())
    choices=[]
    for v in range(min(left//b,len(q)-1)+1):
        u=min((left-b*v)//a,len(p)-1)
        choices.append((p[u]+q[v],-a*u-b*v,u,v))
    value,_,u,v=max(choices)
    r=list(mins)
    for _,i,j in groups[a][:u]+groups[b][:v]:
        assert r[i]==j
        r[i]+=1
    assert sum(c*n for c,n in zip(costs,r))<=cap
    return r

def allocate(spectra,floor=4):
    assert len(spectra)==42 and all(len(s)==864 for s in spectra)
    gains=[[a+b for a,b in zip(s[::2],s[1::2])] for s in spectra]
    return solve(gains,COST*6,[floor]*42,BUDGET)

def check():
    import random
    rng=random.Random(17)
    for j in range(150):
        seq=[sorted([rng.random() for _ in range(4)],reverse=True) for k in range(4)]
        cost=[6,11,11,6]
        floor=[j%2]*4
        cap=rng.randint(34,136)
        def val(v):return sum(sum(g[:r]) for g,r in zip(seq,v))
        best=max(val(v) for v in itertools.product(*[range(m,5) for m in floor]) if sum(a*b for a,b in zip(v,cost))<=cap)
        assert abs(best-val(solve(seq,cost,floor,cap)))<1e-11
    assert solve([[6.,6.],[11.5]],[6,11],[0,0],12)==[2,0]

def audit(path):
    check()
    src=json.loads(path.read_text())
    a=src['candidates']
    before=a['6x2-SharedLarge']['solver']
    ref=a['6x2-IndepOddEven']['solver']
    assert len(before)==len(ref)==42
    rows=[]
    for i,(lo,hi) in enumerate(zip(before,ref)):
        assert lo['slot']==hi['slot']==i//7 and lo['projection']==hi['projection']
        l=lo['effective_rank']//2
        r=hi['effective_rank']//2
        assert r==BASE[i%7] and lo['effective_rank']==2*l and l<r
        s,t=lo['spectral_tail'],hi['spectral_tail']
        step=(s-t)/(r-l)
        tail=t/(432-r)
        assert 0<=tail<=step and abs(t-hi['weighted_residual'])<1e-9
        rows.append(dict(slot=i//7,projection=hi['projection'],l=l,r=r,early_tail=s,tail=t,
             secant=step,remaining_avg=tail,cost=COST[i%7],secant_per_M=1e6*step/COST[i%7]))
    base=sum(z['tail'] for z in rows)
    def evaluate(mode):
        starts=[]
        seq=[]
        for z in rows:
            l,r,t,u,w=[z[key] for key in ('l','r','tail','secant','remaining_avg')]
            future=[max(0.,min(u,t-i*u)) for i in range(432-r)]
            if mode=='optimistic_relaxation':
                # Upper bound on achievable gain for every r. Removal cost >= tail mean
                # between l and r, >= secant for older pairs. Future gain <= min(d*u,t).
                m=4
                g=[u]*l+[w]*(r-l)+future
                # The next-pair gain may exceed w. Relax the last segment via a
                # multiple-choice DP below, without assuming this sequence is sorted.
            elif mode=='feasible_certificate':
                m=l
                g=[u]*r+[w]*(432-r)
            else:
                # Two *hypothetical* monotone spectra consistent with both measured knots.
                m=4
                g=[u]*r+([w]*(432-r) if mode=='flat' else future)
                assert abs(sum(g[l:])-z['early_tail'])<1e-8 and abs(sum(g[r:])-t)<1e-8
            starts.append(m)
            seq.append(g)
        if mode=='optimistic_relaxation':
            # 6 and 11 units of 576. Solve each family separately at all totals.
            arrays=[]
            for unit in (6,11):
                subset=[(g,z) for g,z in zip(seq,rows) if z['cost']==unit*576]
                limit=(BUDGET//576-sum(c//576*m for c,m in zip(COST*6,starts)))//unit
                dp=[0.]
                for g,z in subset:
                    ref=sum(g[4:z['r']])
                    scores=[v-ref for v in itertools.accumulate(g[4:],initial=0.)]
                    new=[-math.inf]*min(limit+1,len(dp)+len(scores)-1)
                    for i,v in enumerate(dp):
                        for j,s in enumerate(scores[:len(new)-i]):
                            if v+s>new[i+j]:new[i+j]=v+s
                    dp=new
                arrays.append(dp)
            a,b=arrays
            lim=(BUDGET-4*sum(COST*6))//576
            return base-max(b[j]+a[min(len(a)-1,(lim-j*11)//6)] for j in range(len(b)))
        rank=solve(seq,COST*6,starts,BUDGET)
        net=base+sum(sum(g[:z['r']])-sum(g[:r]) for g,z,r in zip(seq,rows,rank))
        return dict(residual=net,params=sum(x*y for x,y in zip(rank,COST*6)),ranks=[rank[i:i+7] for i in range(0,42,7)])
    return dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),measured_fixed=base,
        stageA_seconds=src['duration_s'],cases=[len(src['calibration']),len(src['holdout'])],
        actual_wf_optimum=None,reason='No spectra or H matrices in Stage A receipt. Bounds apply to the quadratic optimum only.',
        lower_bound=evaluate('optimistic_relaxation'),upper_bound=evaluate('feasible_certificate'),
        compatible_hypothetical_optima={m:evaluate(m) for m in ('flat','cliff')},cells=rows,brute_force_tests=150)
if __name__=='__main__':
    d=Path(__file__).resolve().parent
    obj=audit(d.parents[1]/'com-loop-clean/stage_a_clean_folding_audit.json')
    (d/'wf_two_cut_cpu.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    rows=obj.pop('cells')
    print(obj)
    for i in range(0,42,7): print([round(z['secant_per_M'],2) for z in rows[i:i+7]])

