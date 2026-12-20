"""Independent direct tests of paired neighbor identities, ranks and missing-slot rules."""
import json
import numpy as np
from scipy.stats import rankdata
from neighbors import make_features,SEEDS,SAMPLES,N,OUT,BANK,NAMES,entries

def reference_row(matrix,flags,iptm,i):
    sym=(matrix.astype(float)+matrix.T.astype(float))/2.
    d=1.-sym
    valid=~(flags[:,None]|flags[None,:])
    np.fill_diagonal(valid,False)
    # Direct list sorting by numeric distance, then explicit seed and sample IDs.
    candidates=sorted([j for j in range(N) if valid[i,j]],key=lambda j:(d[i,j],SEEDS[j],SAMPLES[j]))
    near=candidates[:10]
    siblings=[j for j in candidates if SEEDS[j]==SEEDS[i]]
    upper=d[np.triu(valid,1)]
    ir=(rankdata(iptm,method='average')-1)/(N-1)
    sorted_pairs=np.sort(upper)
    def empirical(x):
        if len(sorted_pairs)==1:return .5
        lo=np.searchsorted(sorted_pairs,x,side='left')
        hi=np.searchsorted(sorted_pairs,x,side='right')
        return (lo+(hi-lo-1)/2)/(len(sorted_pairs)-1)
    def pad(x,n):
        return [*x,*([np.nan]*(n-len(x)))]
    raw=[iptm[i],*pad([iptm[j] for j in near],10),*pad([d[i,j] for j in near],10),
         *pad([d[i,j] for j in siblings],29),iptm.mean()]
    rel=[ir[i],*pad([ir[j] for j in near],10),*pad([empirical(d[i,j]) for j in near],10),
         *pad([empirical(d[i,j]) for j in siblings],29),iptm.mean()]
    return raw,rel,near+[-1]*(10-len(near)),siblings+[-1]*(29-len(siblings))


def synthetic():
    rng=np.random.default_rng(20261219)
    # Discrete similarities produce many exact distance ties and directional asymmetries.
    matrix=rng.integers(0,5,(N,N)).astype(np.float32)/4
    flags=np.zeros(N,bool);flags[[0,2,10,33,78,448]]=True
    matrix[flags]=0.;iptm=rng.integers(0,101,N)/100
    raw,rel,nearest,sibling,ng,ns=make_features(matrix,flags,iptm)
    for i in [0,1,2,10,16,29,30,33,90,200,449]:
        a,b,c,d=reference_row(matrix,flags,iptm,i)
        assert np.allclose(raw[i],a,equal_nan=True,rtol=0,atol=1e-12)
        assert np.allclose(rel[i],b,equal_nan=True,rtol=0,atol=1e-12)
        assert nearest[i].tolist()==c and sibling[i].tolist()==d
        assert ng[i]>=sum(j>=0 for j in c) and ns[i]==sum(j>=0 for j in d)
    # Undefined whole bank, and 1 valid unordered pair with a singleton empirical percentile.
    flags[:]=True;matrix[:]=0
    x,y,nn,ss,_,_=make_features(matrix,flags,iptm)
    assert np.isnan(x[:,1:50]).all() and np.isnan(y[:,1:50]).all()
    assert (nn==-1).all() and (ss==-1).all() and np.array_equal(x[:,-1],y[:,-1])
    flags[[0,1]]=False;matrix[0,1]=matrix[1,0]=.8
    x,y,nn,ss,_,_=make_features(matrix,flags,iptm)
    assert nn[0,0]==1 and nn[1,0]==0 and y[0,11]==.5 and y[0,21]==.5


def real():
    all_entries=entries()
    idx=np.linspace(0,len(all_entries)-1,15,dtype=int)
    checked=0
    for j in idx:
        e=all_entries[j];ident=e['input_id']
        with np.load(OUT/'shards'/f'{ident}.npz',allow_pickle=False) as s, np.load(BANK/'train'/f'{ident}.npz',allow_pickle=False) as z:
            assert s['feature_names'].tolist()==NAMES
            r=s['raw'];q=s['relative'];nn=s['nearest_pose_index'];ss=s['sibling_pose_index']
            m=z['dockq'];flags=z['no_contact_reference'];iptm=z['shipped_iptm']
            for k in range(len(m)):
                for i in (0,29,30,211,449):
                    x,y,a,b=reference_row(m[k],flags[k],iptm[k],i)
                    assert np.allclose(r[k,i],x,equal_nan=True,rtol=0,atol=1e-12)
                    assert np.allclose(q[k,i],y,equal_nan=True,rtol=0,atol=1e-12)
                    assert nn[k,i].tolist()==a and ss[k,i].tolist()==b
                    checked+=1
    return checked


if __name__=='__main__':
    synthetic();n=real()
    print(f'Passed synthetic tests and {n} direct independent pose-row checks across 15 original inputs.')
