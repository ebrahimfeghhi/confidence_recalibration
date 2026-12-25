from pathlib import Path
import csv,json,collections,math,time
import numpy as np
D=Path(__file__).resolve().parent
OLD=D.parent/'issue47-top10-paired'
def read(p):return json.loads(p.read_text())
def rows(p):
 with p.open()as f:yield from csv.DictReader(f)
def write(p,z):
 tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(z,allow_nan=False,indent=1)+'\n');tmp.replace(p)
def table(p,z):
 tmp=p.with_suffix('.partial')
 with tmp.open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(z[0]));w.writeheader();w.writerows(z)
 tmp.replace(p)
def key(i,s):return i+'-s'+str(s)
def best(ps,col='global_iptm'):
 return min(ps,key=lambda x:(-float(x[col]),int(x['seed']),int(x['sample_id'])))
def index():
 fixed=collections.defaultdict(list);scored=collections.defaultdict(set)
 for r in rows(D/'base_poses.csv'):fixed[r['input_id']].append(r)
 for r in rows(D/'base_rows.csv'):
  if r['status']=='scored':scored[r['input_id'],int(r['seed']),int(r['sample_id'])].add((r['instance'],r['ref_chain1'],r['ref_chain2']))
 assert len(scored)==53375
 return fixed,scored
def poses(folder,refs,k):
 f=folder.parent.parent/'scores'/folder.name
 state=read(f/'complete.json')
 assert key(state['input_id'],state['seed'])==k
 by=collections.defaultdict(dict);iptm={}
 for r in rows(f/'interface_scores.csv'):
  i=r['input_id'];s=int(r['seed']);p=int(r['sample_id'])
  assert key(i,s)==k and r['split']=='train'
  v=float(r['global_iptm_2dp']),float(r['global_iptm_raw'])
  assert iptm.setdefault(p,v)==v
  if r['status']=='scored':
   triple=r['instance'],r['ref_chain1'],r['ref_chain2']
   assert triple not in by[p]
   by[p][triple]=float(r['dockq'])
  else:assert r['status']=='no_native_contact'
 out=[]
 for p in range(5):
  assert set(by[p])==refs[i,s,p] and by[p]
  data=collections.defaultdict(list)
  for (instance,_,_),q in by[p].items():data[instance].append(q)
  q=np.mean([np.mean(t)for t in data.values()]).item()
  assert 0<=q<=1 and 0<=iptm[p][1]<=1
  out.append(dict(input_id=i,seed=s,sample_id=p,dockq_input=q,global_iptm=iptm[p][0],global_iptm_raw=iptm[p][1]))
 return out
ARMS=('movement','commitment','combined')
def summary(records):
 group=np.unique([r['cluster']for r in records],return_inverse=True)[1].reshape(-1)
 wt=1/np.bincount(group)[group]
 out=dict(n=len(records),clusters=int(group.max()+1),paired={},metrics=['top1','acceptable_023','medium_049','oracle'])
 for col in ('fixed10',)+ARMS:
  q=np.array([r[col]for r in records],float)
  vec=np.stack([q,q>=.23,q>=.49,[r[col+'_oracle'] for r in records]],axis=1)
  out[col]=dict(per_structure=vec.mean(0).tolist(),equal_cluster=np.average(vec,axis=0,weights=wt).tolist())
  if col!='fixed10':
   out[col].update(mean_passes=float(np.mean([r[col+'_depth']for r in records])),gpu_seconds=sum(r[col+'_seconds']for r in records),raw_iptm_top1=float(np.mean([r[col+'_raw'] for r in records])))
 for left,right in [('commitment','movement'),('combined','movement'),('combined','commitment')]+[(a,'fixed10') for a in ARMS]:
  d=np.array([r[left]-r[right]for r in records])
  result=dict(mean=float(d.mean()),equal_cluster=float(np.average(d,weights=wt)),wins=int(sum(d>1e-9)),losses=int(sum(d< -1e-9)),ties=int(sum(abs(d)<=1e-9)))
  if len(records)==222 and out['clusters']==222:
   result['bootstrap95']=np.quantile(np.random.default_rng(47).choice(d,(10000,222)).mean(1),[.025,.975]).tolist()
  out['paired'][left+'_minus_'+right]=result
 return out
def do_round(rd,jobs,paths,idx,base_dir=D):
 fixed,refs=idx
 folder=base_dir/'rounds'/f'{rd:04d}';folder.mkdir(exist_ok=True,parents=True)
 records=[];info=[];pools=[]
 for g in jobs:
  i=g['input_id'];assert len(fixed[i])==25
  v=dict(input_id=i,cluster=g['cluster'],round=rd,fixed10=float(best(fixed[i])['dockq_input']),fixed10_oracle=max(float(z['dockq_input']) for z in fixed[i]))
  for arm in ARMS:
   pocket=[];depths=[];times=[]
   for s in range(500000,500005):
    k=key(i,s);folder0=paths[k][arm];rec=read(folder0/'complete.json')
    assert rec['seed']==s and rec['input_id']==i and rec['round']==rd and rec['cluster']==g['cluster']
    ps=poses(folder0,refs,k)
    pocket+=ps; depths.append(rec['depth']);times.append(sum(rec[a]for a in ['trunk_s','diagnostic_s','final_diffusion_s','confidence_s']))
    info.append(dict(key=k,arm=arm,source=str(folder0),depth=depths[-1],gpu_seconds=times[-1]))
   assert len(pocket)==25
   for q in pocket:pools.append(dict(arm=arm,**q))
   pick=best(pocket);v[arm]=pick['dockq_input'];v[arm+'_raw']=best(pocket,'global_iptm_raw')['dockq_input'];v[arm+'_seed']=pick['seed'];v[arm+'_sample']=pick['sample_id']
   v[arm+'_depth']=sum(depths)/5;v[arm+'_seconds']=sum(times);v[arm+'_oracle']=max(z['dockq_input'] for z in pocket)
  records.append(v)
 table(folder/'seeds.csv',info);table(folder/'poses.csv',pools);table(folder/'selected.csv',records)
 write(folder/'records.json',records);write(folder/'summary.json',summary(records))
 return records
