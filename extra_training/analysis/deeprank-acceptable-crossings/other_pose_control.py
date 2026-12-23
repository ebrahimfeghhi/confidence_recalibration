"""Keep 15 candidate poses fixed; rank their seeds by independent scores on other poses."""
from crossings import OUT, MASTER, KEY, DRAWS, CUT, POSE_IDS, sampled_interfaces
import numpy as np
import pandas as pd


def pick(ids, scores):
    return np.where(scores==scores.max(axis=1,keepdims=True),ids,np.iinfo(np.int32).max).min(axis=1)


def main():
    data=pd.read_csv(MASTER,usecols=['dataset',*KEY,'dockq','deeprank_dockq'])
    data=data[data.dataset.eq('sabdab')&data.pose.isin(POSE_IDS)].dropna(subset=['deeprank_dockq','dockq']).sort_values(KEY)
    data=data[data.groupby(KEY[:3]).pose.transform('size').eq(15)]
    data=data[data.groupby(KEY[:2]).seed.transform('nunique').ge(15)]
    result=[]
    singleton=[]
    recovered=[]
    sampled=sampled_interfaces(MASTER,'deeprank_dockq',n_draws=DRAWS)
    for ((pdb,iface),g),(name,ids,q,priority,ordered) in zip(data.groupby(KEY[:2]),sampled,strict=True):
        assert name==pdb
        np.testing.assert_array_equal(q,g.dockq)
        orig=ids[:,:,0]
        events=(q[orig[:,0]]<CUT)&(q[orig].max(axis=1)>=CUT)
        cand=orig[events]
        seeds=cand//15
        assert (cand%15<5).all()
        s=g.deeprank_dockq.to_numpy()
        regen=s.reshape(-1,15)[:,5:]
        winner=ordered[priority[cand].min(axis=1)]
        actual=q[winner]>=CUT
        # List the actual new seeds that supplied a qualifying pose in the across-seed pools.
        assert (q[cand[:,0]]<CUT).all()
        present=np.bincount(cand[q[cand]>=CUT]//15,minlength=len(q)//15)
        successful=np.bincount(winner[actual]//15,minlength=len(q)//15)
        for si in np.flatnonzero(present):
            originals=q.reshape(-1,15)[si,:5]
            recovered.append(dict(structure=pdb,interface=iface,seed=int(g.seed.to_numpy()[15*si]),
                                  acceptable_original_samples=' '.join(map(str,np.flatnonzero(originals>=CUT))),
                                  crossing_draws_supplying_acceptable=present[si],
                                  times_selected_acceptable=successful[si]))
        chance=(q[cand]>=CUT).mean(axis=1)
        # Ten alternatives: use the SAME held-out sample index for every seed, then average success.
        peers=np.stack([q[pick(cand,regen[seeds,j])]>=CUT for j in range(10)],axis=1).mean(axis=1)
        median=q[pick(cand,np.median(regen,axis=1)[seeds])]>=CUT
        result.append(dict(structure=pdb,interface=iface,crossings=len(cand),random_hits=chance.sum(),
                           own_hits=actual.sum(),unseen_single_hits=peers.sum(),unseen_median_hits=median.sum(),
                           median_hit_on_own_miss=(median & ~actual).sum(),median_miss_on_own_hit=(~median & actual).sum()))
        lone=(q[cand]>=CUT).sum(axis=1)==1
        good_column=(q[cand[lone]]>=CUT).argmax(axis=1)
        good_ids=cand[lone][np.arange(lone.sum()),good_column]
        support=(q.reshape(-1,15)[:,5:]>=CUT).sum(axis=1)[good_ids//15]
        for n in np.unique(support):
            mask=support==n
            singleton.append(dict(structure=pdb,interface=iface,good_siblings=n,draws=mask.sum(),
                                  hits=actual[lone][mask].sum(),good_quality_sum=q[good_ids[mask]].sum()))
    frame=pd.DataFrame(result)
    controls=pd.read_csv(OUT/'per-interface.csv').query("route=='seeds'").set_index('interface')
    for col,col2 in [('own_hits','hits'),('crossings','crossings')]:
        np.testing.assert_array_equal(frame[col],controls.loc[frame.interface,col2])
    frame.to_csv(OUT/'other-pose-control.csv',index=False)
    pd.DataFrame(singleton).to_csv(OUT/'single-acceptable-seed-support.csv',index=False)
    suppliers=pd.DataFrame(recovered)
    assert suppliers.times_selected_acceptable.sum()==frame.own_hits.sum()
    suppliers.to_csv(OUT/'seed-expansion-suppliers.csv',index=False)
    print(frame.select_dtypes('number').sum()/frame.crossings.sum())


if __name__=='__main__':
    main()
