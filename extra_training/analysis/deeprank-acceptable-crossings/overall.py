"""Score and evaluate all drawn pools, including those whose start already passed."""
from crossings import OUT,MASTER,DRAWS,CUT,sampled_interfaces
import numpy as np
import pandas as pd

rows=[]
for pdb,ids,q,priority,ordered in sampled_interfaces(MASTER,'deeprank_dockq',n_draws=DRAWS):
    for name,cand in [('start',ids[:,:1,0]),('diffusion',ids[:,0,:]),('seeds',ids[:,:,0])]:
        values={'DeepRank':q[ordered[priority[cand].min(axis=1)]],'Oracle':q[cand].max(axis=1),
                'Random':q[cand]}
        for selector,selected in values.items():
            rows.append(dict(route=name,selector=selector,structure=pdb,mean_q=selected.mean(),
                             acceptable=(selected>=CUT).mean(),medium=(selected>=.49).mean()))
t=pd.DataFrame(rows).groupby(['route','selector'])[['mean_q','acceptable','medium']].mean()
t.to_csv(OUT/'overall.csv')
print(t)
ref=pd.read_csv(OUT/'per-interface.csv').groupby('route').sum(numeric_only=True)
for r,x in ref.iterrows():
    assert np.isclose(t.loc[(r,'DeepRank'),'acceptable'],x.all_acceptable_picks/x.draws)
