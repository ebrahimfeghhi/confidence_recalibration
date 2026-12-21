"""Reload and verify a single original or displaced structure, then export it as PDB."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from select41 import D,sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input_id');p.add_argument('pose_index',type=int);p.add_argument('replica');p.add_argument('output',type=Path);a=p.parse_args();src=D/'inputs'/a.input_id;dest=D/'results'/a.input_id;meta=json.loads((dest/'metadata.json').read_text());template=src/'base_features/confidence.template.json';assert sha(template)==meta['template_sha256'];atoms=json.loads(template.read_text())['atoms']
    if a.replica=='original':
        path=src/'starts.npy';assert sha(path)==meta['starts_sha256'];xyz=np.load(path,mmap_mode='r',allow_pickle=False)[a.pose_index]
    else:
        replica=int(a.replica);xyz=np.load(dest/'displaced.npy',mmap_mode='r',allow_pickle=False)[a.pose_index,replica]
        with sqlite3.connect(f'file:{dest}/endpoints.sqlite?mode=ro',uri=True) as db:
            row=db.execute('SELECT coordinate_sha256 FROM endpoints WHERE pose_index=? AND replica=?',(a.pose_index,replica)).fetchone()
        assert row and hashlib.sha256(np.ascontiguousarray(xyz,dtype='<f4').tobytes()).hexdigest()==row[0]
    assert len(xyz)==len(atoms) and np.isfinite(xyz).all()
    with a.output.open('w') as f:
        for j,(_,chain,resnum,resname,atomname,element,*_) in enumerate(atoms,1):
            x,y,z=xyz[j-1];f.write(f'ATOM  {j:5d} {atomname:>4s} {resname:>3s} {chain}{int(resnum):4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}          {element:>2s}\n')
        f.write('END\n')


if __name__=='__main__':main()
