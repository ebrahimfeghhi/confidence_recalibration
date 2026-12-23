"""Cap every inter-partner vdW energy above 10, then score the full 15-pose competitions."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile

import h5py
import numpy as np
import torch
from torch_geometric.data import Batch
from contact_test import ROOT, inputs

torch.set_num_threads(1)


def run_file(job):
    raw,rows=job
    answers=[]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'subset.hdf5'
        keys=[f"pose{r['seed']}s{r['pose']}" for r in rows]
        with h5py.File(raw) as src,h5py.File(path,'w') as dest:
            for key in keys: src.copy(key,dest)
        net,items=inputs(path,keys)
        with torch.inference_mode():
            for off in range(0,len(items),4):
                gs=items[off:off+4]
                altered=[g.clone() for g in gs]
                for graph in altered:
                    graph.edge_attr[0][:,2].clamp_(max=10.)
                original=net(Batch.from_data_list([g.clone() for g in gs])).flatten().numpy()
                capped=net(Batch.from_data_list(altered)).flatten().numpy()
                for k,g,b,c in zip(range(off,off+len(gs)),gs,original,capped):
                    archive=float(rows[k]['archived_score'])
                    # Check raw scores; malformed or non-reproducing graphs are visible in output.
                    error=abs(float(b)-archive)
                    assert np.isfinite([b,c]).all() and np.isclose(b,archive,rtol=.0003,atol=.00015),(rows[k],b,c)
                    v=g.edge_attr[0][g.edge_index[0]<g.edge_index[1]].numpy()
                    assert len(v)*2==g.edge_index.shape[1] and v.shape[1]>=3
                    if v[:,2].max()<=10:
                        assert np.isclose(c,b,rtol=.00001,atol=.000002)
                    answers.append(dict(**rows[k],replay_error=error,capped_score=archive+float(c)-float(b),
                                        contacts=len(v),area=v[:,0].astype(float).sum(),clashes=int((v[:,2]>10).sum()),
                                        max_vdw=float(v[:,2].max())))
    return answers


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    jobs=defaultdict(list)
    with open(a.input) as f:
        for row in csv.DictReader(f):
            group='105-109' if int(row['pose'])>=105 else '0-4_100-104'
            filename=row['graph']+'__'+group+'_graph.hdf5'
            jobs[ROOT/row['folder']/'fold/deeprank_features'/filename].append(row)
    with ProcessPoolExecutor(a.workers) as pool,open(a.output,'w',newline='') as f:
        w=None;total=0
        for reply in pool.map(run_file,jobs.items(),chunksize=1):
            if w is None:
                w=csv.DictWriter(f,fieldnames=reply[0].keys());w.writeheader()
            w.writerows(reply);f.flush();total+=len(reply)
    print('verified graphs',total,flush=True)
