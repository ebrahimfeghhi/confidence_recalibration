"""Synthetic interface geometry and buried-site contracts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

import numpy as np

from cache import digest, raw, status_dict
from physics import (Atoms, CONFIG, RESIDUE, UNSAT, indexed_atoms, neighbors,
                     overlap_features, pair_features)
from sasa import evaluate, sphere


def surface_checks():
    points = sphere(960)
    xyz = np.array([[0.,0.,0.],[3.5,0.,0.],[0.,3.0,0.]])
    radii = np.full(3,3.1)
    full, increment = evaluate(xyz,radii,[0,1,2],3,points)
    expected, _ = evaluate(xyz[[0,2]],radii[[0,2]],[0,1],2,points)
    np.testing.assert_allclose(full[[0,2]]+increment[1,[0,2]],expected,atol=1e-10)
    far, empty = evaluate(xyz*10,radii,[0,1,2],3,points)
    np.testing.assert_allclose(far,4*np.pi*radii**2)
    assert not np.any(empty) and np.any(increment>0)
    # Translating the entire assembly preserves every sampled point.
    translated, _=evaluate(xyz+9.12345,radii,[0,1,2],3,points)
    np.testing.assert_allclose(full,translated,atol=1e-10)
    c,s=np.cos(.72),np.sin(.72)
    rotated,_=evaluate(xyz@np.array([[c,-s,0],[s,c,0],[0,0,1]]),radii,[0,1,2],3,points)
    np.testing.assert_allclose(full,rotated,atol=1.2,rtol=0)


def toy():
    return Atoms(np.array([[0,0,0],[0,5,0],[2,0,0],[2,5,0]],float),
                 np.array([0,0,1,1]), np.arange(4),
                 np.array(["N","CB","CA","O"]), np.array(["N","C","C","O"]),
                 np.array(["ALA"]*4),np.array([0,0,1,1]),np.array([1,2,1,2]),
                 np.array(["ALA"]*4),("A","G"))


def geometry_checks():
    atoms=toy()
    ab,ag=indexed_atoms(atoms)
    ai,gi,d,m=neighbors(atoms,ab,ag)
    assert m==2
    clash=overlap_features(atoms,ai,gi,d,None)
    assert clash[0,1]==1 and clash[2,1]==1
    assert clash[1,3]==1 and clash[3,3]==1
    assert not np.any(clash[:,5])
    scores={"chain_pair_iptm_chain_ids":["G","A"],"chain_pair_iptm":[[.7,.3],[.3,.6]]}
    np.testing.assert_equal(raw(scores,["A","G"],[0],[1]),np.array([[.3]]))


def axis_and_receipt_checks():
    names=["ag1","light","ag2","heavy"]
    values=np.arange(16,dtype=float).reshape(4,4)/16
    scores=dict(chain_pair_iptm_chain_ids=names,chain_pair_iptm=values)
    fixed=["heavy","light","ag1","ag2"]
    expected=values[np.ix_([3,1],[0,2])]
    np.testing.assert_equal(raw(scores,fixed,[0,1],[2,3]),expected)
    order=[2,0,3,1]
    rename={"ag1":"copy_beta","ag2":"copy_alpha","heavy":"heavy","light":"light"}
    shuffled=dict(chain_pair_iptm_chain_ids=[rename[names[i]] for i in order],
                  chain_pair_iptm=values[np.ix_(order,order)])
    np.testing.assert_equal(raw(shuffled,[rename[n] for n in fixed],[0,1],[2,3]),expected)
    with TemporaryDirectory() as location:
        artifact,receipt=Path(location)/"cache.npz",Path(location)/"cache.json"
        artifact.write_bytes(b"data")
        source={"seed":500000}
        receipt.write_text("{")
        assert status_dict(artifact,receipt,source) is None
        saved={"source":source,"sha256":digest(artifact)}
        receipt.write_text(json.dumps(saved))
        assert status_dict(artifact,receipt,source)==saved
        artifact.write_bytes(b"corrupt")
        assert status_dict(artifact,receipt,source) is None


def burial_satisfaction():
    atoms=toy()
    idx=indexed_atoms(atoms)
    hits=neighbors(atoms,*idx)
    full=np.array([.5,3.,3.,.5])
    after={0:np.array([np.nan,np.nan,3.,2.]),1:np.array([3.,3.,np.nan,np.nan])}
    chem=dict(donor=np.array([True,False,True,False]),acceptor=np.array([False,False,False,True]),
              nonpolar=np.array([False,True,False,False]),charge=np.array([1,0,0,-1]),valid=True,
              bonds=[(0,3,-1.,2.2,165.,True,True),(2,3,-.7,3.,155.,True,True),
                     (0,3,-1.2,2.0,166.,False,False)],
              atom_to_pose={})
    with patch("physics.sc_value", return_value=(.6,0)):
        out=pair_features(atoms,0,1,idx,hits,chem,(full,after),[])
        for ri in (0,3):
            assert out[4][UNSAT[0]][ri]==1 and out[4][UNSAT[1]][ri]==1
        chem["bonds"].pop(0)
        out=pair_features(atoms,0,1,idx,hits,chem,(full,after),[])
        assert out[4][UNSAT[3]][0]==1 and out[4][UNSAT[4]][0]==1
        assert out[4][UNSAT[2]][3]==1 and out[4][UNSAT[3]][3]==0
        assert out[8][0]==(-1.2,2.0,166.,False,False)


if __name__=="__main__":
    surface_checks()
    geometry_checks()
    axis_and_receipt_checks()
    burial_satisfaction()
    print("Synthetic surface, pair axes, clash classes and polar satisfaction passed.")
