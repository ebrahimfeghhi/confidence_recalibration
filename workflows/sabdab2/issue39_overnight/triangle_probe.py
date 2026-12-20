"""Estimate connectivity reconstruction requirements from original frozen Train poses."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import tarfile

import numpy as np
import pandas as pd
from prepare39 import OUT,F,PREV,TRAIN,KEY,GeometryBank,atomic_json,quota_headroom
from stage import BANK,load_plan,parse_pose

def edges(a,b):
    _,ra,_,ta=a;_,rb,_,tb=b
    co=ta.sparse_distance_matrix(tb,10.,output_type='ndarray')
    valid=co['v']<10.
    return set(zip(ra[co['i'][valid]].tolist(),rb[co['j'][valid]].tolist()))

def count_triangles(cross,left,right):
    left_cross=defaultdict(set);right_cross=defaultdict(set)
    left_same=defaultdict(set);right_same=defaultdict(set)
    for a,b in cross:
        left_cross[a].add(b);right_cross[b].add(a)
    for a,k in left:
        if a!=k and a in left_cross and k in left_cross:left_same[a].add(k)
    for b,k in right:
        if b!=k and b in right_cross and k in right_cross:right_same[b].add(k)
    terms=sum(len(left_same[a]&right_cross[b])+len(right_same[b]&left_cross[a]) for a,b in cross)
    return terms,sum(map(len,left_same.values()))+sum(map(len,right_same.values()))

def main():
    tab=pd.read_csv(OUT/'interface_index.csv',keep_default_na=False,dtype={k:str for k in KEY})
    tab=tab.sort_values('pairs').drop_duplicates('input_id')
    ids=np.linspace(0,len(tab)-1,12,dtype=int)
    lookup={x['input_id']:x for x in json.loads((BANK/'plan_index.json').read_text())['inputs'] if x['split']=='train'}
    records=[]
    for j in ids:
        row=tab.iloc[j];entry=lookup[row.input_id];plan=load_plan(entry)
        iface=plan['interfaces'][int(row.interface_index)]
        with np.load(TRAIN/'shards'/row.input_id/'metadata.npz',allow_pickle=False) as m:
            counts=m['counts'][int(row.interface_index)]
        nonzero=np.flatnonzero(counts>0);pose=int(nonzero[len(nonzero)//2])
        pp=plan['poses'][pose];chains=iface['model_pairs'][pose]
        proc=subprocess.Popen(['zstd','-qdc','--',str(F/pp['archive'])],stdout=subprocess.PIPE)
        raw=None
        try:
            with tarfile.open(fileobj=proc.stdout,mode='r|') as stream:
                for member in stream:
                    if member.name==pp['member']:raw=stream.extractfile(member).read()
            assert proc.wait(timeout=30)==0 and raw
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdout.close()
        coords,_=parse_pose(raw,set(chains));a,b=(coords[c] for c in chains)
        cross=edges(a,b);left=edges(a,a);right=edges(b,b)
        assert len(cross)==int(counts[pose])
        terms,intra=count_triangles(cross,left,right)
        # Reversing chain-local labels must leave the actual shared-residue count invariant.
        la=len(a[2]);lb=len(b[2])
        relabel=lambda e,n,m:{(n-1-i,m-1-k) for i,k in e}
        assert (terms,intra)==count_triangles(relabel(cross,la,lb),relabel(left,la,la),relabel(right,lb,lb))
        rec=dict(input_id=row.input_id,pose=pose,tokens=entry['tokens'],cross_pairs=len(cross),
                 same_chain_edges=intra,shared_triangle_terms=terms)
        records.append(rec);print(rec,flush=True)
    ratio=sum(x['shared_triangle_terms'] for x in records)/sum(x['cross_pairs'] for x in records)
    headroom=quota_headroom()
    # Three int32 edge indices per explicit multiplication term. Even the smaller,
    # deduplicated Train cache is used as the basis of this estimate.
    estimate=462000226*ratio*12
    atomic_json(OUT/'triangle_status.json',dict(status='skipped',runs=[97,98,99,100],sample=records,
             triangle_terms_per_cross_pair=ratio,estimated_explicit_train_index_bytes=estimate,
             quota_headroom_bytes=headroom,spendable_above_100gb_reserve=max(0,headroom-100e9),
             reason='Existing cache has no residue indices or same-chain geometry. Explicit reconstruction is beyond available quota; a compact, chunked triangle implementation and GPU gradient/permutation validation would require additional engineering. The fixed grid takes precedence within the overnight budget.'))
    print(f'{ratio:.2f} shared terms per contact; estimated explicit indices {estimate/1e9:.1f} GB; spendable {max(0,headroom-100e9)/1e9:.1f} GB',flush=True)

if __name__=='__main__':main()
