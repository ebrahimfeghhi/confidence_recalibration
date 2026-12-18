"""Match disjoint complex options on their sampled exact DockQ gaps."""
from collections import defaultdict
import random

import numpy as np

TARGET=50


def match(options,excluded,seed):
    choices={g:{s:pair[g] for s,pair in options.items() if g in pair and (s,g) not in excluded}
             for g in ('A','B')}
    count=min(TARGET,len(choices['A']),len(choices['B']),len(set(choices['A'])|set(choices['B']))//2)
    if not count:return [],{'objective_milli':0,'method':'no feasible pairs','target':0}
    rng=random.Random(f'{seed}:matching')
    # A zero-cost feasible assignment proves global optimality because costs are nonnegative.
    # Randomize deterministic candidate priorities instead of favoring large gaps.
    a_order=sorted(choices['A']);rng.shuffle(a_order)
    b_order=sorted(choices['B']);rng.shuffle(b_order)
    b_by_gap=defaultdict(list)
    for s in b_order:b_by_gap[choices['B'][s]['gap_milli']].append(s)
    matched=[];used=set()
    for s in a_order:
        if s in used:continue
        a=choices['A'][s]
        b_id=next((t for t in b_by_gap[a['gap_milli']] if t!=s and t not in used),None)
        if b_id is None:continue
        matched.append((a,choices['B'][b_id]));used.update((s,b_id))
        if len(matched)==count:break
    if len(matched)==count:
        mode='seeded exact-gap matching (global optimum zero)'
    else:
        matched=optimal_nonzero(choices,count,rng)
        mode='global minimum absolute-gap MILP, seeded secondary priority'
    rng.shuffle(matched)
    assert len(matched)==count
    assert len({p['complex_signature'] for pair in matched for p in pair})==2*count
    objective=sum(abs(a['gap_milli']-b['gap_milli']) for a,b in matched)
    return matched,{'objective_milli':objective,'method':mode,'target':count}


def optimal_nonzero(choices,target,rng):
    """Choose disjoint group memberships; sorted 1-D matching gives minimum L1 cost."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    options=[(g,s,p) for g in ('A','B') for s,p in sorted(choices[g].items())]
    signatures=sorted(set(s for _,s,_ in options));sig_idx={s:i for i,s in enumerate(signatures)}
    gaps=sorted(set(p['gap_milli'] for _,_,p in options));gap_idx={d:i for i,d in enumerate(gaps)}
    n=len(options);m=len(gaps);size=n+2*m
    # d_i is signed cumulative A-B imbalance; z_i >= |d_i|. The weighted
    # area of this imbalance is exactly the optimal sorted-pair L1 cost.
    rows=len(signatures)+2+3*m
    mat=lil_matrix((rows,size),dtype=float);lo=np.full(rows,-np.inf);hi=np.full(rows,np.inf)
    hi[:len(signatures)]=1
    arow=len(signatures);brow=arow+1;lo[arow:brow+1]=target;hi[arow:brow+1]=target
    base=brow+1
    for j,(group,s,p) in enumerate(options):
        mat[sig_idx[s],j]=1;mat[arow if group=='A' else brow,j]=1
        mat[base+3*gap_idx[p['gap_milli']],j]=-1 if group=='A' else 1
    cost=np.zeros(size)
    for i in range(m):
        row=base+3*i;d=n+i;z=n+m+i
        mat[row,d]=1
        if i:mat[row,d-1]=-1
        lo[row]=hi[row]=0
        mat[row+1,d]=1;mat[row+1,z]=-1;hi[row+1]=0
        mat[row+2,d]=-1;mat[row+2,z]=-1;hi[row+2]=0
        if i+1<m:cost[z]=gaps[i+1]-gaps[i]
    lower=np.r_[np.zeros(n),np.full(m,-target),np.zeros(m)]
    upper=np.r_[np.ones(n),np.full(m,target),np.full(m,target)]
    integrality=np.r_[np.ones(n),np.zeros(2*m)]
    # Total secondary perturbation is < 0.1 milli-unit, so it cannot
    # displace any strictly better integer-primary objective.
    objective=cost.copy();objective[:n]=[rng.random()/(20*target) for _ in range(n)]
    solution=milp(objective,integrality=integrality,bounds=Bounds(lower,upper),constraints=LinearConstraint(mat.tocsr(),lo,hi),options={'mip_rel_gap':0.0,'time_limit':180})
    if not solution.success:raise RuntimeError(f'Exact matching solver did not certify optimality: {solution.message}')
    picked={g:[] for g in ('A','B')}
    for x,(g,s,p) in zip(solution.x[:n],options):
        if x>0.5:picked[g].append(p)
    for group in picked.values():group.sort(key=lambda p:(p['gap_milli'],p['complex_signature']))
    return list(zip(picked['A'],picked['B']))
