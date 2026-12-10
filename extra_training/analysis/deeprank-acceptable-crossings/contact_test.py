"""Run paired counterfactuals on the frozen DeepRank-Ab model using only archived graphs."""
import argparse
import csv
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch
from torch_geometric.data import Batch
from scripts import inference as inf

ROOT=Path.home()/'confidence_recalibration/extra_training'
NET=None
torch.set_num_threads(1)


def source(row, tag):
    sample=int(row[tag+'_pose'])
    batch='105-109' if sample>=105 else '0-4_100-104'
    return (ROOT/row['folder']/'fold/deeprank_features'/(row['graph']+'__'+batch+'_graph.hdf5'),
            'pose'+str(row[tag+'_seed'])+'s'+str(sample))


def inputs(path, keys):
    global NET
    if NET is None:
        w=inf.NeuralNet(database=str(path),Net=inf.egnn,node_feature=inf.NODE_FEATURES,
                        edge_feature=inf.EDGE_FEATURES,target=None,task='reg',batch_size=2,
                        num_workers=0,device_name='cpu',shuffle=False,pretrained_model=str(inf.MODEL_PATH),
                        cluster_nodes='mcl')
        NET=(w._net_for_eval().eval(),w.node_feature,w.edge_feature)
    net,nodes,edges=NET
    ds=inf.HDF5DataSet(name='Predict',root=str(path.parent),database=str(path),node_feature=nodes,
                       edge_feature=edges,target=None,clustering_method='mcl')
    positions={k:i for i,(_,k) in enumerate(ds.index_complexes)}
    return net,[ds.get(positions[k]) for k in keys]


def contact_map(g,item):
    atoms=[tuple(row[[0,1,2,4]]) for row in g['nodes'][:].astype(str)]
    if len(set(atoms))!=len(atoms):
        raise ValueError('ambiguous atom identifiers')
    edge=g['edge_index'][:]
    np.testing.assert_array_equal(item.edge_index.T.numpy(),edge)
    area=g['edge_data/voro_area'][:].reshape(-1)
    energy=g['edge_data/vdw'][:].reshape(-1)
    np.testing.assert_allclose(item.edge_attr[0][:,0].numpy(),area,rtol=2e-6,atol=1e-6)
    np.testing.assert_allclose(item.edge_attr[0][:,2].numpy(),energy,rtol=2e-6,atol=1e-6)
    pair={(atoms[i],atoms[j]):n for n,(i,j) in enumerate(edge)}
    assert len(pair)==len(edge) and all((b,a) in pair for a,b in pair)
    # The released inference pipeline writes the antibody as A and the scored antigen as B.
    canonical=[(a,b) for a,b in pair if a[0]=='B' and b[0]=='A']
    assert len(canonical)*2==len(edge)
    idx=[pair[k] for k in canonical]
    graph={'contacts':len(idx),'area':float(area[idx].sum()),'mean_area':float(area[idx].mean()),
           'clashes':int((energy[idx]>10).sum()),'max_vdw':float(energy[idx].max()),
           'mean_vdw':float(energy[idx].mean())}
    epi={a[:3] for a,b in canonical}
    para={b[:3] for a,b in canonical}
    return pair,graph,epi,para


def jaccard(a,b):
    return len(a & b)/len(a | b)


def full_winner(r,new_scores):
    candidates=[]
    for i,tag in enumerate(['good','bad']):
        candidates.append((float(new_scores[i]),-int(r[tag+'_seed']),-int(r[tag+'_pose']),int(i==0)))
        backup=r[tag+'_backup_score']
        if backup!='':
            candidates.append((float(backup),-int(r[tag+'_backup_seed']),-int(r[tag+'_backup_pose']),int(i==0)))
    return max(candidates)[-1]


def audit(r):
    result={k:r[k] for k in ['structure','interface','route','hit','good_seed','good_pose','bad_seed','bad_pose']}
    # The selected panel excludes antigen-copy ambiguities, so matching by model atom ID is meaningful.
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'pair.hdf5'
            keys=[]
            with h5py.File(path,'w') as dst:
                for tag in ['good','bad']:
                    p,k=source(r,tag)
                    with h5py.File(p) as src:
                        src.copy(k,dst)
                    keys.append(k)
            net,graphs=inputs(path,keys)
            def score(gs):
                with torch.inference_mode():
                    return np.array(net(Batch.from_data_list([g.clone() for g in gs])).flatten().tolist())
            original=score(graphs)
            published=np.array([float(r[t+'_score']) for t in ['good','bad']])
            if not np.allclose(original,published,atol=.00012,rtol=.00015):
                raise ValueError('baseline mismatch: '+str((original,published)))
            assert full_winner(r,published)==int(r['hit']=='True')
            with h5py.File(path) as h:
                g,b=[contact_map(h[key],item) for key,item in zip(keys,graphs)]
            maps=[g[0],b[0]]
            common=sorted(maps[0].keys() & maps[1].keys())
            idx=[torch.tensor([m[k] for k in common],dtype=torch.long) for m in maps]
            result.update(shared_contacts=len(common)//2,contact_jaccard=jaccard(set(maps[0]),set(maps[1])),
                          epitope_jaccard=jaccard(g[2],b[2]),paratope_jaccard=jaccard(g[3],b[3]),
                          replay_error=float(abs(original-published).max()))
            for tag,t in [('good',g),('bad',b)]:
                result.update({tag+'_'+k:v for k,v in t[1].items()})
            for tag,cols in [('area',[0]),('vdw',[2]),('joint',[0,2])]:
                edited=[x.clone() for x in graphs]
                for target,donor in [(0,1),(1,0)]:
                    for col in cols:
                        edited[target].edge_attr[0][idx[target],col]=graphs[donor].edge_attr[0][idx[donor],col]
                new=score(edited)
                assert np.isfinite(new).all()
                # Apply the measured change to the archived score for comparison with the 13 untouched poses.
                new=published+(new-original)
                result[tag+'_hit']=full_winner(r,new)
                result[tag+'_pair_good_wins']=int((new[0],-int(r['good_seed']),-int(r['good_pose'])) >=
                                                   (new[1],-int(r['bad_seed']),-int(r['bad_pose'])))
                result[tag+'_good']=new[0]
                result[tag+'_bad']=new[1]
            result['status']='ok'
    except Exception as e:
        result['status']=f'{type(e).__name__}: {e}'
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('panel')
    p.add_argument('output')
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    with open(args.panel) as f:
        rows=[r for r in csv.DictReader(f) if r['alternate_antigen']=='False']
    results=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,r in enumerate(pool.map(audit,rows,chunksize=2)):
            results.append(r)
            if (i+1)%150==0: print('scored',i+1,'of',len(rows),flush=True)
    keys=list(dict.fromkeys(k for r in results for k in r))
    with open(args.output,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader();w.writerows(results)
    from collections import Counter
    print('status',Counter(r['status'].split(':')[0] for r in results),flush=True)


if __name__=='__main__':
    main()
