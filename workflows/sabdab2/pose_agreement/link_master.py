"""Atomically publish the single enriched analysis master, with resolvable matrix links."""
import argparse,csv,json,os
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import atomic_json

COLUMNS=['pose_agreement_status','pose_dockq_matrix','pose_dockq_interface_index','pose_dockq_pose_index','pose_dockq_pool_size','pose_dockq_mean_symmetric','pose_dockq_mean_as_reference','pose_dockq_mean_as_model','pose_dockq_no_contact_reference','pose_dockq_atom_policy']


def link(fold,output,destination):
    index=json.loads((output/'plan_index.json').read_text());entries={e['input_id']:e for e in index['inputs']}
    source=output/'scores_snapshot.csv.gz';dtype={k:str for k in ('ref_chain1','ref_chain2','model_chain1','model_chain2','dockq','iptm','mapping_method')}
    df=pd.read_csv(source,keep_default_na=False,dtype=dtype);counts=Counter();temp=destination.with_suffix('.part')
    with temp.open('w',newline='') as file:
        writer=csv.writer(file,lineterminator='\n');writer.writerow([*df.columns,*COLUMNS])
        for ident,group in df.groupby('input_id',sort=True):
            entry=entries[ident];path=output/entry['split']/f'{ident}.npz';ready=False
            if path.exists():
                with np.load(path,allow_pickle=False) as z:
                    if str(z['source_hash'])==entry['source_hash']:
                        matrices=z['dockq'];pairs=z['model_chain_pairs'];flags=z['no_contact_reference'];native=z['native_dockq'];iptm=z['shipped_iptm'];policies=z['atom_policy'];n=matrices.shape[1];assert n==entry['poses'] and matrices.shape==(entry['interfaces'],n,n)
                        iface={tuple(k):i for i,k in enumerate(z['interfaces'].tolist())};poses={(int(s),int(p)):i for i,(s,p) in enumerate(zip(z['seed_ids'],z['sample_ids'],strict=True))};assert len(poses)==n
                        diagonal=np.diagonal(matrices,axis1=1,axis2=2);row=(matrices.sum(axis=2,dtype=np.float64)-diagonal)/(n-1);col=(matrices.sum(axis=1,dtype=np.float64)-diagonal)/(n-1);symmetric=(row+col)/2;ready=True
            for r in group.itertuples(index=False):
                if r.status!='scored':state='no_native_contact';extra=[state]+['']*(len(COLUMNS)-1)
                elif not ready:state='pending_matrix';extra=[state]+['']*(len(COLUMNS)-1)
                else:
                    i=iface[(r.instance,r.ref_chain1,r.ref_chain2)];j=poses[(int(r.seed),int(r.sample_id))]
                    if list(pairs[i,j])!=[r.model_chain1,r.model_chain2] or abs(float(native[i,j])-float(r.dockq))>1e-6 or float(iptm[i,j])!=float(r.iptm):raise ValueError(f'Exact source row/matrix link mismatch: {ident} {r.instance} {r.seed}/{r.sample_id}')
                    state='linked';extra=[state,str(path.relative_to(fold)),i,j,n,float(symmetric[i,j]),float(row[i,j]),float(col[i,j]),int(flags[i,j]),str(policies[i])]
                counts[(r.split,state)]+=1;writer.writerow([*r,*extra])
        file.flush();os.fsync(file.fileno())
    temp.replace(destination)
    summary={'snapshot_sha256':index['snapshot']['source_sha256'],'row_counts':{f'{s}_{k}':v for (s,k),v in sorted(counts.items())},'rows':sum(counts.values()),'master_relative_path':str(destination.relative_to(fold)),
             'link_semantics':'zero-based interface and pose indices into directional dockq[interface,reference_pose,model_pose]; mean symmetric excludes self and uses established zero reference rows for no-contact poses; flag retained'}
    atomic_json(output/'master_link_summary.json',summary);print(summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fold',type=Path);p.add_argument('output',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();link(a.fold,a.output,a.destination)
