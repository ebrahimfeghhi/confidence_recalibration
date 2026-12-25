"""Match fixed-10 model time with measured trunk/diagnostic durations. No pose scores enter calibration."""
import json,numpy as np
from pathlib import Path
def solve(traces,decode):
 keys=sorted(traces)
 assert len(keys)==1110 and len(set(k.split('-s')[0] for k in keys))==222
 def matrix(c):return np.array([[r[c] for r in traces[k]] for k in keys],float)
 t=matrix('trunk_s'); h=matrix('diagnostic_s'); p=matrix('p8_strength'); m=matrix('movement')
 assert t.shape==(1110,15) and np.all(t>0) and np.all(h>=0) and np.isfinite(m[:,5:]).all() and np.isfinite(p).all()
 cost=(t+h).cumsum(axis=1); den=t[:,:10].sum()+decode
 def replay(arm,move,contact):
  on=np.ones((len(keys),10),bool)
  if arm!='commitment':on &= m[:,5:]<move
  if arm!='movement':on &= p[:,5:]>=contact
  on[:,-1]=True
  depth=on.argmax(1)+6
  return dict(movement=move,contact=contact,ratio=float((decode+cost[np.arange(len(keys)),depth-1].sum())/den),mean_passes=float(depth.mean()),counts=np.bincount(depth,minlength=16)[6:].tolist())
 def fit(fun):
  lo,hi=0,100000
  while hi-lo>1:
   mid=(lo+hi)//2
   if fun(mid/1e5)['ratio']<1:lo=mid
   else:hi=mid
  return min([fun(v/1e5) for v in (lo,hi)],key=lambda z:abs(1-z['ratio']))
 movement=replay('movement',.060,0.)
 fine_contact=fit(lambda x:replay('commitment',.060,x))
 fine_joint=fit(lambda x:replay('combined',round(.060/max(x,1e-5),8),round(fine_contact['contact']*x,8)))
 # Search the same monotone family on a rounded grid, using only timing.
 contact=fit(lambda x:replay('commitment',.060,max(.001,round(x,3))))
 # Tighten both criteria along one predetermined path, without a search over performance.
 combined=fit(lambda x:replay('combined',round(.060/max(x,1e-5),3),max(.001,round(contact['contact']*x,3))))
 assert contact['contact']>0 and 0<combined['contact']<=contact['contact'] and combined['movement']>=.060
 rules=dict(movement=movement,commitment=contact,combined=combined)
 return dict(rules=rules,precision=3,unrounded=dict(commitment=fine_contact,combined=fine_joint),train_seeds=len(keys),fixed10_seconds=float(den),decode_seconds=decode,procedure='Min 6, max 15. Contact >= cutoff. Movement requires both latest changes < cutoff. Combined uses movement cutoff 0.060 / f and contact cutoff f times standalone for f in (0,1]. Both fitted by matching model time alone, with cutoffs rounded to three decimals inside the search. Baseline omits diagnostic overhead. Identical decode cost in each arm.')
