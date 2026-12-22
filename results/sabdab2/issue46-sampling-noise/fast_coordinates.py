"""Array-backed adapter for the existing DockQ matrix loader.

Use the same Gemmi residue/atom layout and coordinate rounding as the CIF path;
only avoid repeatedly serializing/parsing 30 coordinate files.
"""
import gemmi
import numpy as np
from pathlib import Path
import torch

BACKBONE=('CA','C','N','O')


class CoordinateLoader:
    def __init__(self,coordinates,template):
        block=gemmi.cif.read_string(template.decode()).sole_block()
        tags=['label_asym_id','label_seq_id','label_comp_id','label_atom_id']
        identities=[tuple(gemmi.cif.as_string(v) for v in row) for row in block.find('_atom_site.',tags)]
        lookup={key:i for i,key in enumerate(identities)}
        assert len(lookup)==len(identities)==coordinates.shape[1]
        structure=gemmi.make_structure_from_block(block);structure.setup_entities();self.records={}
        for part in structure[0]:
            for res in part:
                chain=res.subchain;row=[]
                for atom in res:
                    key=(chain,str(res.label_seq),res.name,atom.name)
                    row.append((atom.name,atom.element.name,lookup[key]))
                self.records.setdefault(chain,[]).append((res.name,row))
        assert sum(len(atoms) for records in self.records.values() for _,atoms in records)==len(identities)
        self.coords=np.round(coordinates.astype(np.float64),3).astype(np.float32)
        self.cached={}

    def chain(self,name,skip):
        key=(name,tuple(skip))
        if key in self.cached:return self.cached[key]
        indices=[];segments=[];bb=[];layout=[]
        for ri,(residue,atoms) in enumerate(self.records[name]):
            current={};identities=[]
            for atom,element,index in atoms:
                if atom in skip:continue
                identities.append((atom,element));indices.append(index);segments.append(ri)
                if atom in BACKBONE:current[atom]=index
            layout.append((residue,tuple(identities)))
            bb.append([current.get(atom,current.get('CA',-1)) for atom in BACKBONE])
        bb=np.asarray(bb,dtype=np.int64);backbone=self.coords[:,np.maximum(bb,0),:].copy();backbone[:,bb<0,:]=0
        result=(torch.from_numpy(self.coords[:,indices,:].copy()),torch.from_numpy(backbone),torch.tensor(segments,dtype=torch.int64),layout)
        self.cached[key]=result;return result

    def __call__(self,items,device,skip=(),check_layout=False):
        assert check_layout
        output=[[],[],[],[]];expected=None;segments=None
        for pose,a,b in items:
            all1,bb1,seg1,layout1=self.chain(a,skip);all2,bb2,seg2,layout2=self.chain(b,skip)
            if expected is None:expected=(layout1,layout2);segments=(seg1,seg2)
            elif (layout1,layout2)!=expected:raise ValueError(f'pose {pose}: residue and atom layout differs for model chains {a}/{b}')
            for target,value in zip(output,(all1[pose],all2[pose],bb1[pose],bb2[pose]),strict=True):target.append(value)
        return (*[torch.stack(v).to(device) for v in output],*[t.to(device) for t in segments])


def score_array(coordinates,template,ab_groups,ag_groups):
    import dockq_torch
    from reference_free_agreement import score_poses
    loader=CoordinateLoader(coordinates,template);saved=dockq_torch.load_poses
    dockq_torch.load_poses=loader
    try:return score_poses(list(range(len(coordinates))),ab_groups,ag_groups)
    finally:dockq_torch.load_poses=saved
