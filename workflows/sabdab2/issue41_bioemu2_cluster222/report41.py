"""Build reproducible per-interface feature and endpoint index tables from committed rows."""
import csv
import gzip
import json
import sqlite3
from pathlib import Path
import sys

import numpy as np
from select41 import D,sha,atomic


def read_geometry(path):
    if not path.exists():return {}
    with gzip.open(path,'rt') as f:return {(x['pose_index'],x['replica']):x for x in json.load(f)}


def records(path):
    if not path.exists():return {}
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        return {(p,r):dict(seed=s,digest=d,irmsd=json.loads(i),native_seconds=n,wall_seconds=w,cache=c) for p,r,s,d,i,n,w,c in db.execute('SELECT pose_index,replica,seed,coordinate_sha256,irmsd_json,native_seconds,wall_seconds,cache FROM endpoints')}


def main(dest):
    dest.mkdir(parents=True,exist_ok=True);selection=json.loads((D/'selection.json').read_text());m=json.loads((D/'manifest.json').read_text());assert sha(D/'selection.json')==m['selection_sha256']
    summary=dict(expected_endpoints=299700,saved_endpoints=0,geometry_checked=0,geometry_flagged=0,scored_interface_poses=0,undefined_interface_poses=0,complete_interface_poses=0,mean_defined=0,groups=[])
    ecols=['input_id','merged_group','pose_index','original_seed','original_sample','replica','replica_seed','coordinate_sha256','coordinate_shard','native_seconds','wall_seconds','cache','geometry_valid','geometry_reason','geometry_counts']
    fcols=['input_id','merged_group','instance','reference_chain1','reference_chain2','model_chain1','model_chain2','original_seed','original_sample','pose_index','dockq','shipped_iptm','mask_count','mask_status','irmsd_r0','irmsd_r1','irmsd_r2','mean_irmsd','geometry_valid_r0','geometry_valid_r1','geometry_valid_r2','replicas_saved']
    tmp_e=dest/'endpoints.csv.gz.tmp';tmp_f=dest/'features.csv.gz.tmp'
    with gzip.open(tmp_e,'wt',newline='') as ef,gzip.open(tmp_f,'wt',newline='') as ff:
        ew=csv.writer(ef);fw=csv.writer(ff);ew.writerow(ecols);fw.writerow(fcols)
        for g in selection['groups']:
            ident=g['input_id'];path=D/'results'/ident;data=records(path/'endpoints.sqlite');geo=read_geometry(path/'geometry.json.gz');counts=np.load(D/'inputs'/ident/'mask_counts.npy',allow_pickle=False)
            assert set(geo)<=set(data);assert len(counts)==450
            complete=(path/'complete.json').exists();assert not complete or len(data)==1350
            summary['saved_endpoints']+=len(data);summary['geometry_checked']+=len(geo);summary['geometry_flagged']+=sum(not value['geometry_valid'] for value in geo.values())
            summary['groups'].append(dict(input_id=ident,merged_group=g['merged_group'],saved=len(data),expected=1350,geometry_checked=len(geo),complete=complete))
            for p,pose in enumerate(g['poses']):
                reps=[data.get((p,r)) for r in range(3)];flags=[geo.get((p,r),{}).get('geometry_valid') for r in range(3)]
                for r,row in enumerate(reps):
                    if row is None:continue
                    assert row['seed']==pose['replica_seeds'][r] and len(row['irmsd'])==len(g['interfaces']);v=geo.get((p,r),{})
                    ew.writerow([ident,g['merged_group'],p,pose['seed'],pose['sample'],r,row['seed'],row['digest'],f'results/{ident}/displaced.npy',row['native_seconds'],row['wall_seconds'],row['cache'],flags[r],v.get('geometry_reason'),json.dumps(v.get('geometry_counts'),separators=(',',':'))])
                for i,interface in enumerate(g['interfaces']):
                    n=int(counts[p,i]);vals=[None if row is None else row['irmsd'][i] for row in reps];saved=sum(row is not None for row in reps)
                    assert n>=3 or all(v is None for v in vals)
                    mean=float(np.mean(vals)) if all(v is not None for v in vals) else None
                    summary['scored_interface_poses']+=1;summary['undefined_interface_poses']+=n<3;summary['complete_interface_poses']+=saved==3;summary['mean_defined']+=mean is not None
                    fw.writerow([ident,g['merged_group'],interface['instance'],*interface['reference_pair'],*interface['model_pairs'][p],pose['seed'],pose['sample'],p,interface['dockq'][p],interface['iptm'][p],n,'defined' if n>=3 else ('zero_contacts' if n==0 else 'fewer_than_three_ca'),*vals,mean,*flags,saved])
    tmp_e.replace(dest/'endpoints.csv.gz');tmp_f.replace(dest/'features.csv.gz');atomic(dest/'coverage.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='groups'}),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
