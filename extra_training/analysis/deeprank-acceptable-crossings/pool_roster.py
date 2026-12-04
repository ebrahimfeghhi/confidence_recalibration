"""Recover the exact 15 candidates for each scored intervention, including the other competitors."""
from crossings import OUT, MASTER, KEY, DRAWS, CUT, POSE_IDS, sampled_interfaces
import numpy as np
import pandas as pd

d=pd.read_csv(MASTER,usecols=['dataset',*KEY,'dockq','deeprank_dockq'])
d=d[d.dataset.eq('sabdab')&d.pose.isin(POSE_IDS)].dropna(subset=['deeprank_dockq','dockq']).sort_values(KEY)
d=d[d.groupby(KEY[:3]).pose.transform('size').eq(15)]
d=d[d.groupby(KEY[:2]).seed.transform('nunique').ge(15)]
p=pd.read_csv(OUT/'panel.csv').query('not alternate_antigen').reset_index(drop=True)
p['trial']=p.index
p.to_csv(OUT/'pool-trials.csv',index=False)
rows=[]
for ((pdb,iface),site),(name,ids,q,priority,ordered) in zip(d.groupby(KEY[:2]),sampled_interfaces(MASTER,'deeprank_dockq',n_draws=DRAWS),strict=True):
    assert pdb==name
    np.testing.assert_array_equal(q,site.dockq)
    for e in p[p.interface.eq(iface)].itertuples(index=False):
        idx=ids[e.draw,0,:] if e.route=='diffusion' else ids[e.draw,:,0]
        assert ((q[idx]>=CUT).sum()==e.n_good and q[idx[0]]==e.q_start
                and q[idx].max()==e.oracle_q and bool(q[ordered[priority[idx].min()]]>=CUT)==e.hit)
        for pos,row in enumerate(site.iloc[idx].itertuples(index=False)):
            rows.append((e.trial,pos,e.folder,e.graph,row.seed,row.pose,row.dockq,row.deeprank_dockq))
z=pd.DataFrame(rows,columns=['trial','position','folder','graph','seed','pose','q','archived_score'])
assert len(z)==len(p)*15
z.to_csv(OUT/'pool-poses.csv.gz',index=False)
cols=['folder','graph','seed','pose','archived_score']
jobs=z[cols].drop_duplicates()
assert not jobs.duplicated(cols[:-1]).any()
jobs.to_csv(OUT/'pool-graphs.csv',index=False)
print('pools, candidates, unique graphs:',len(p),len(z),len(jobs))
