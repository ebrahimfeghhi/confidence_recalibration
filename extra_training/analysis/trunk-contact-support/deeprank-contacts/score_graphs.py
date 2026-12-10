"""Read frozen-trunk support on the residue pairs connected in the saved DeepRank graph."""
import argparse
import json
from pathlib import Path
import sys

import gemmi
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from score import N_BINS, SAMPLES, float_block, original_index, read_head

KEY = ["structure", "interface", "seed", "pose"]


def contact_indices(row, model, tokens):
    # DeepRank renumbers graph chain A as H then L, and graph chain B as antigen.
    def residue_order(chain):
        residues = list(model[chain])
        assert all(gemmi.find_tabulated_residue(r.name).is_amino_acid() for r in residues)
        assert list(sorted((r.seqid.num, r.seqid.icode) for r in residues)) == [(r.seqid.num, r.seqid.icode) for r in residues]
        assert len(residues) == len(tokens[chain])
        return [(r.name, int(t)) for r, t in zip(residues, tokens[chain])]

    ab = residue_order(row.heavy)
    if row.light:
        ab += residue_order(row.light)
    ag = residue_order(row.antigen)
    allowed = set(tokens[row.antibody])
    pairs = {}
    for ia, name_a, ib, name_b, atom_contacts in row.merged_chain_contacts:
        a, token_a = ab[ia-1]
        b, token_b = ag[ib-1]
        assert ia >= 1 and ib >= 1 and (a,b) == (name_a,name_b)
        if token_a in allowed:
            pairs[token_a,token_b] = atom_contacts
    return pairs


def near_pairs(xyz, atom_to_token, aa, bb, radius):
    a = np.flatnonzero(np.isin(atom_to_token,aa))
    b = np.flatnonzero(np.isin(atom_to_token,bb))
    d = cKDTree(xyz[a]).sparse_distance_matrix(cKDTree(xyz[b]),radius,output_type="coo_matrix")
    return set(zip(atom_to_token[a[d.row]],atom_to_token[b[d.col]]))


def unit(rows, fold, weight, bias):
    from phase_j_build_cache import sample_cifs, seed_dir
    from phase_j_rescore_cache import npy_memmap
    first=rows.iloc[0]
    pdb,seed=first.structure,int(first.seed)
    cache=fold/'trunks'/pdb/f'free_{seed}.npz'
    z=npy_memmap(str(cache),'z_trunk')
    with np.load(cache) as f:
        if z is None: z=f['z_trunk']
        asym=f['ci_feat_asym_id']
        atom_to_token=f['ci_feat_atom_to_token_idx']
        rep=f['ci_feat_distogram_rep_atom_mask'].astype(bool)
        original=f['ci_coordinate']
    np.testing.assert_array_equal(atom_to_token[rep],np.arange(len(asym)))
    tokens={chr(65+i):np.flatnonzero(asym==v) for i,v in enumerate(np.unique(asym))}
    cifs=sample_cifs(seed_dir(str(fold),pdb,seed),pdb)
    model=gemmi.read_structure(cifs[0])[0]
    coords={}
    for offset, batch in [(100,'poses_extra'),(105,'poses_extra2')]:
        with np.load(fold/batch/pdb/f'free_{seed}.npz') as f:
            np.testing.assert_array_equal(f['atom_to_token_idx'],atom_to_token)
            np.testing.assert_array_equal(f['asym_id'],asym)
            coords.update({offset+i:v for i,v in enumerate(f['coords'])})

    out,details=[],[]
    for row in rows.itertuples():
        p=int(row.pose)
        contacts=contact_indices(row,model,tokens)
        if p<5:
            structure=gemmi.read_structure(cifs[p])[0]
            i=original_index(original[:,rep],structure,row.model_pair.split('+'),tokens)
            coords[p]=original[i]
        # Validate recovered identities independently against the deposited pose coordinates.
        # The archived graph can filter atoms. Only verify that each stored pair touches.
        geometry=(coords[p],atom_to_token,tokens[row.antibody],tokens[row.antigen])
        assert contacts.keys() <= near_pairs(*geometry,5.02), (pdb,seed,p)
        k=dict(structure=pdb,interface=row.interface,seed=seed,pose=p)
        score=np.nan
        if contacts:
            left,right=np.asarray(sorted(contacts)).T
            forward=float_block(z[left,right]) @ weight.T+bias
            reverse=float_block(z[right,left]) @ weight.T+bias
            prob=softmax(forward+reverse,axis=1)[:,:N_BINS].sum(axis=1,dtype=np.float64)
            assert np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1.000001).all()
            score=prob.mean()
            for a,b,value in zip(left,right,prob):
                details.append(dict(**k,antibody_chain=row.antibody,antigen_chain=row.antigen,
                                    antibody_token_index=int(a),antigen_token_index=int(b),
                                    atom_edges=contacts[a,b],trunk_probability=value))
        out.append(dict(**k,contacts=len(contacts),whole_antibody_contacts=len(row.merged_chain_contacts),
                        atom_contacts=sum(contacts.values()),trunk_contact_support=score))
    return out,details


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--graphs',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE)
    args=p.parse_args()
    sys.path.insert(0,str(HERE.parents[2]/'phases'))
    weight,bias=read_head(args.checkpoint)
    with args.graphs.open() as f: graphs=pd.DataFrame(json.loads(line) for line in f)
    graphs=graphs.astype({'seed':int,'pose':int})
    roster=pd.read_csv(HERE.parent/'poses.csv')
    assert len(graphs)==len(roster) and not graphs.duplicated(KEY).any()
    graphs=roster.merge(graphs[KEY+['antibody','antigen','heavy','light','merged_chain_contacts']],on=KEY,validate='one_to_one')
    assert len(graphs)==len(roster)
    results=[];details=[]
    for (split,_,_,_),rows in graphs.groupby(['split',*KEY[:3]],sort=False):
        assert set(rows.pose)==SAMPLES
        folder={'train':'training','val83':'validation'}[split]
        scores,pairs=unit(rows,args.data_root/folder/'fold',weight,bias)
        results.extend(scores);details.extend(pairs)
    args.out.mkdir(parents=True,exist_ok=True)
    roster.merge(pd.DataFrame(results),on=KEY,validate='one_to_one').to_csv(args.out/'scores.csv',index=False)
    pd.DataFrame(details).to_csv(args.out/'residue-pairs.csv.gz',index=False,
                                 compression={'method':'gzip','mtime':0})

if __name__=='__main__':
    main()
