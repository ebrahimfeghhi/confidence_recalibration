"""Small reproducible correctness checks for the feature and ranking definitions."""
import numpy as np
from scipy.spatial import cKDTree
from extract import geometry, agreement, AGR, SEEDS, SUPPORT_THRESHOLDS
from analyze import ranks, picks_for

def chain(coords, residue):
    x=np.asarray(coords,float)
    return x,np.asarray(residue),cKDTree(x)

def test_geometry():
    a=chain([[0,0,0],[0,1,0],[10,0,0]], [0,0,1])
    b=chain([[1,0,0],[0,2,0],[5,0,0],[20,0,0]], [0,1,2,3])
    result=geometry(a,b)
    x,ra,_=a;y,rb,_=b
    d=np.linalg.norm(x[:,None]-y[None,:],axis=-1)
    def direct(c):
        ia,ib=np.where(d<c)
        return len(set(zip(ra[ia],rb[ib]))),len(set(ra[ia]))+len(set(rb[ib]))
    assert result==(*direct(5.),*direct(10.),int((d<2.).sum()),float(d.min()))
    far=geometry(a,chain([[100,0,0]],[0]))
    assert far==(0,0,0,0,0,90.)

def test_agreement():
    rng=np.random.default_rng(3)
    matrix=rng.uniform(0,1,(450,450)).astype(np.float32)
    undefined=np.zeros(450,dtype=bool)
    undefined[[0,32,100]]=True
    matrix[undefined]=0
    got=agreement(matrix,undefined)
    for i in (0,1,30,31,32,400,449):
        eligible=~undefined.copy()
        eligible[i]=False
        if undefined[i]:eligible[:]=False
        sym=(matrix[i].astype(float)+matrix[:,i].astype(float))/2
        v=sym[eligible]
        w=sym[eligible&(SEEDS==SEEDS[i])]
        expected={'all_agreement':v.mean() if len(v) else np.nan,'all_valid_neighbors':len(v),
                  'within_seed_agreement':w.mean() if len(w) else np.nan,'within_seed_valid_neighbors':len(w),
                  'max_agreement':v.max() if len(v) else np.nan,
                  'top10_mean_agreement':np.sort(v)[-10:].mean() if len(v) else np.nan,
                  'top10_valid_neighbors':min(len(v),10),'agreement_std':v.std() if len(v) else np.nan,
                  'valid_neighbor_seeds':len(set(SEEDS[eligible])),
                  'valid_other_neighbor_seeds':len(set(SEEDS[eligible])-{SEEDS[i]})}
        for cutoff in SUPPORT_THRESHOLDS:
            ids=set(SEEDS[eligible&(sym>=cutoff)])
            suffix=f'{int(cutoff*100+0.1):02d}'
            expected['support_seeds_'+suffix]=len(ids)
            expected['support_other_seeds_'+suffix]=len(ids-{SEEDS[i]})
        assert np.allclose(got[i],[expected[k] for k in AGR],equal_nan=True,rtol=1e-12,atol=1e-12)

def test_rank():
    values=np.array([[1.,1.,3.,np.nan],[1.,1.,1.,2.]])
    mask=np.array([[True,True,True,True],[True,False,False,False]])
    assert np.allclose(ranks(values,mask),[[.25,.25,1,.5],[.5,.5,.5,.5]])
    score=np.zeros((2,450)); iptm=score.copy(); iptm[:,2]=1.
    dockq=score.copy();dockq[0,2]=.5
    eligible=np.ones_like(score,bool);eligible[1]=False
    got=picks_for(score,dockq,iptm,eligible)
    assert got.winner_pose.tolist()==[2,-1] and got.best_1.tolist()==[.5,0.]

if __name__=='__main__':
    test_geometry();test_agreement();test_rank()
    print('Geometry, agreement, support, rank, tie-break, and empty pool checks passed.')
