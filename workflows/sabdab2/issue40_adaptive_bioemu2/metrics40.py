"""Fixed-start, pose-specific structural stability scores."""
import numpy as np
from scipy.spatial import cKDTree

def fit(mobile,reference):
    a,b=mobile.mean(0),reference.mean(0)
    u,_,vt=np.linalg.svd((mobile-a).T@(reference-b))
    s=np.eye(3);s[2,2]=np.linalg.det(u@vt);r=u@s@vt
    return r,b-a@r

def rmsd(a,b):
    return float(np.sqrt(np.mean(np.sum((a-b)**2,axis=-1))))

def fitted(mobile,reference):
    r,t=fit(mobile,reference);return rmsd(mobile@r+t,reference)

def chain_layout(atoms,chain):
    aa=[a for a in atoms if a[1]==chain]
    lookup={(int(a[2]),a[4]):int(a[0]) for a in aa}
    residues=sorted({int(a[2]) for a in aa});assert residues==list(range(1,len(residues)+1))
    assert len(lookup)==len(aa) and all(a[5] not in ('H','D') for a in aa)
    return dict(atom=np.array([a[0] for a in aa]),res=np.array([int(a[2])-1 for a in aa]),bb=np.array([[lookup[i,n] for n in ('N','CA','C','O')] for i in residues]),nres=len(residues))

def contacts(x,y,r):
    a=cKDTree(x).sparse_distance_matrix(cKDTree(y),r,output_type='ndarray')
    return a[a['v']<r]

class Stability:
    def __init__(self,start,mask,atoms,pair,antigen):
        self.x=start.astype(np.float64);self.mask=np.asarray(mask)
        self.c=[chain_layout(atoms,c) for c in pair];self.antigen=pair.index(antigen)
        self.backbone=[c['bb'].ravel() for c in self.c]
        self.standard_receptor=0 if self.c[0]['nres']>self.c[1]['nres'] else 1
        a,b=self.c;near=contacts(self.x[a['atom']],self.x[b['atom']],10.)
        self.original=self.respairs(near[near['v']<5.])
        interface=[np.unique(a['res'][near['i']]),np.unique(b['res'][near['j']])]
        self.ibb=np.concatenate([c['bb'][ix].ravel() for c,ix in zip(self.c,interface)])
    def respairs(self,near):
        a,b=self.c
        return np.unique(a['res'][near['i']]*b['nres']+b['res'][near['j']])
    def frame(self,y):
        y=y.astype(np.float64);x=self.x;a,b=self.c
        i=fitted(y[self.mask],x[self.mask])
        def lr(r):
            ref=self.backbone[r];lig=self.backbone[1-r];rt,t=fit(y[ref],x[ref]);return rmsd(y[lig]@rt+t,x[lig])
        l=lr(self.antigen)
        if len(self.original):
            kept=np.intersect1d(self.original,self.respairs(contacts(y[a['atom']],y[b['atom']],5.)),assume_unique=True)
            fnat=len(kept)/len(self.original);ir=fitted(y[self.ibb],x[self.ibb])
            sl=l if self.antigen==self.standard_receptor else lr(self.standard_receptor)
            dockq=(fnat+1/(1+(ir/1.5)**2)+1/(1+(sl/8.5)**2))/3
        else:fnat=dockq=None
        return dict(irmsd=i,lrmsd=l,fnat=fnat,dockq_similarity=dockq)
