"""SAbDab2: paired 15-candidate DeepRank-Ab selections after an unacceptable start."""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
INPUTS = OUT / "inputs"
from sampling import KEY, POSE_IDS, sampled_interfaces

MASTER = INPUTS / "poses.csv.gz"  # per-pose antigen mapping corrections
DRAWS = 3000
CUT = .23


def summarize_draws(ids, site, priority, route):
    q = site.dockq.to_numpy()
    score = site.deeprank_dockq.to_numpy()
    record = np.flatnonzero((q[ids[:, 0]] < CUT) & (q[ids].max(axis=1) >= CUT))
    ids = ids[record]
    levels = q[ids]
    good = levels >= CUT
    n = good.sum(axis=1)
    ranks = priority[ids]
    def best(mask):
        return ids[np.arange(len(ids)), np.where(mask, ranks, len(q)).argmin(axis=1)]
    pos, neg = best(good), best(~good)
    picked_good = priority[pos] < priority[neg]
    start = ids[:, 0]
    oracle = ids[np.arange(len(ids)), levels.argmax(axis=1)]
    # Number of correctly ordered good/bad pairs, using the benchmark tie rule.
    order = np.argsort(ranks, axis=1)
    sorted_good = np.take_along_axis(good, order, axis=1)
    concordance = ((np.cumsum(sorted_good, axis=1) * ~sorted_good).sum(axis=1) / (n * (15-n)))
    d = pd.DataFrame(dict(draw=record, route=route, n_good=n, hit=picked_good,
                          oracle_q=q[oracle], q_start=q[start], pair_accuracy=concordance,
                          mean_good_q=(levels*good).sum(axis=1)/n,
                          mean_bad_q=(levels*~good).sum(axis=1)/(15-n),
                          best_good_rank=1+(ranks<priority[pos,None]).sum(axis=1),
                          good_beats_start=priority[pos]<priority[start], score_tie=score[pos]==score[neg],
                          oracle_beats_start=priority[oracle]<priority[start]))
    for tag, idx in [('start',start),('good',pos),('bad',neg)]:
        d[tag+'_seed']=site.seed.to_numpy()[idx]
        d[tag+'_pose']=site.pose.to_numpy()[idx]
        if tag!='start':
            d[tag+'_q']=q[idx]
            d[tag+'_score']=score[idx]
    # Best untouched candidate of each class to regrade the full 15-pose pool after a swap.
    for tag, mask, top in [('good',good,pos),('bad',~good,neg)]:
        other=mask & (ids!=top[:,None])
        nxt=best(other)
        have=other.any(axis=1)
        d[tag+'_backup_score']=np.where(have,score[nxt],np.nan)
        d[tag+'_backup_seed']=np.where(have,site.seed.to_numpy()[nxt],-1)
        d[tag+'_backup_pose']=np.where(have,site.pose.to_numpy()[nxt],-1)
    return d


def main():
    data = pd.read_csv(MASTER, low_memory=False)
    data = data[data.dataset.eq('sabdab') & data.pose.isin(POSE_IDS)].sort_values(KEY)
    assert not data.duplicated(KEY).any()
    data = data[np.isfinite(data.deeprank_dockq) & np.isfinite(data.dockq)]
    data = data[data.groupby(KEY[:3]).pose.transform('size').eq(15)]
    mapping = pd.read_csv(INPUTS / 'graph-map.csv')
    multi = set(pd.read_csv(INPUTS / 'multiple-antigen-interfaces.csv').interface)
    by_site = data.groupby(KEY[:2])
    # Inventory every full single seed, including sites ineligible for the paired comparison.
    seeds = []
    for (pdb, iface), site in by_site:
        q=site.dockq.to_numpy().reshape(-1,15)
        np.testing.assert_array_equal(site.pose.to_numpy().reshape(-1,15),np.tile(POSE_IDS,(len(q),1)))
        score=site.deeprank_dockq.to_numpy().reshape(q.shape)
        selected=score.argmax(axis=1)
        best_q=q.max(axis=1)
        failing=(q[:,:5]<CUT).sum(axis=1)
        s = pd.DataFrame(dict(structure=pdb, interface=iface, split=site.split.iloc[0],
                              seed=site.seed.unique(), paired_cohort=len(q)>=15,
                              n_failing_orig=failing, n_acceptable=(q>=CUT).sum(axis=1), oracle_q=best_q,
                              pick=POSE_IDS[selected], selected_q=q[np.arange(len(q)),selected],
                              best_acceptable_score=np.where(q>=CUT,score,-np.inf).max(axis=1),
                              best_unacceptable_score=np.where(q<CUT,score,-np.inf).max(axis=1)))
        s['crosses']=(failing>0)&(best_q>=CUT)
        s['acceptable_pose_ids']=[' '.join(map(str, POSE_IDS[row>=CUT])) for row in q]
        s['below_threshold_start_ids']=[' '.join(map(str, POSE_IDS[:5][row[:5]<CUT])) for row in q]
        seeds.append(s)
    seeds=pd.concat(seeds,ignore_index=True)
    seeds.loc[~np.isfinite(seeds.best_acceptable_score),'best_acceptable_score']=np.nan
    seeds.loc[~np.isfinite(seeds.best_unacceptable_score),'best_unacceptable_score']=np.nan
    seeds[seeds.crosses].to_csv(OUT/'diffusion-crossing-seeds.csv',index=False)
    data=data[data.groupby(KEY[:2]).seed.transform('nunique').ge(15)]
    assert set(data.interface).issubset(set(mapping.interface))
    panel=[]
    rng=np.random.default_rng(501)
    tally=[]
    generator=sampled_interfaces(MASTER,'deeprank_dockq',n_draws=DRAWS)
    with gzip.open(OUT/'crossing-draws.csv.gz','wt',compresslevel=2) as f:
        first=True
        for ((pdb,iface),site),(name,ids,q,priority,ordered) in zip(data.groupby(KEY[:2]),generator,strict=True):
            assert pdb==name
            np.testing.assert_array_equal(site.dockq,q)
            np.testing.assert_array_equal(ordered,np.argsort(-site.deeprank_dockq.to_numpy(),kind='stable'))
            site_map=mapping[mapping.interface.eq(iface)].iloc[0]
            for route,pool in [('diffusion',ids[:,0,:]),('seeds',ids[:,:,0])]:
                events=summarize_draws(pool,site,priority,route)
                events.insert(0,'interface',iface)
                events.insert(0,'structure',pdb)
                events.to_csv(f,index=False,header=first)
                first=False
                strict=(q[pool[:,0]]<CUT)&(q[pool].max(axis=1)>CUT)
                picked=ordered[priority[pool].min(axis=1)]
                tally.append(dict(structure=pdb,interface=iface,split=site.split.iloc[0],route=route,
                                  draws=len(pool),starts_below=int((q[pool[:,0]]<CUT).sum()),
                                  acceptable_start_lost=int(((q[pool[:,0]]>=CUT)&(q[picked]<CUT)).sum()),
                                  all_acceptable_picks=int((q[picked]>=CUT).sum()),
                                  strict_crossings=strict.sum(),strict_hits=(strict&(q[picked]>CUT)).sum(),
                                  crossings=len(events),hits=int(events.hit.sum())))
                # One uniformly sampled event per qualifying interface, by route and hit/miss.
                # Choose one such interface per structure below, independently of graph features.
                for hit, group in events.groupby('hit'):
                    pick=group.iloc[rng.integers(len(group))].to_dict()
                    panel.append(dict(**pick, folder=site_map.folder,graph=site_map.graph,
                                      alternate_antigen=iface in multi))
    stats=pd.DataFrame(tally)
    stats.to_csv(OUT/'per-interface.csv',index=False)
    candidates=pd.DataFrame(panel)
    panel=candidates.groupby(['structure','route','hit'],group_keys=False).sample(n=1,random_state=554)
    panel.sort_values(['structure','interface','route','hit']).to_csv(OUT/'panel.csv',index=False)
    print(stats.groupby('route')[['starts_below','crossings','hits']].sum())
    print('panel',panel.groupby(['route','hit']).size().to_dict())
    print('exact seed inventory',seeds.groupby('paired_cohort').crosses.agg(['size','sum']))
    print('groups',data.interface.nunique(),data.structure.nunique())


if __name__=='__main__':
    main()
