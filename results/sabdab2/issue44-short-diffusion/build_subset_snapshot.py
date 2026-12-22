"""Compare short-diffusion pose subsets with full 200-step within-seed agreement."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

root=Path(sys.argv[1]); output=Path(sys.argv[2]); records=[]
for marker in sorted((root/'cpu_scores').glob('*/complete.json')):
    path=marker.parent
    summary=json.loads((path/'summary.json').read_text())
    if not summary: continue
    with np.load(path/'agreement.npz',allow_pickle=False) as z:
        interfaces=z['interfaces'];dq=z['dockq'];seeds5=z['subsets5'];seeds10=z['subsets10']
    assert interfaces.tolist()==[[r['instance'],r['ref_chain1'],r['ref_chain2']] for r in summary]
    assert len(dq)==len(summary) and dq.shape[1:]==(30,30)
    sym=(dq+dq.transpose(0,2,1))/2
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'44:{path.name}:15'.encode()).digest()[:8],'little'))
    draws15=np.array([rng.choice(30,15,replace=False) for _ in range(100)])
    estimates={}
    for n,draws in ((5,seeds5),(10,seeds10),(15,draws15)):
        tri=np.triu_indices(n,1)
        estimates[n]=sym[:,draws[:,tri[0]],draws[:,tri[1]]].mean(axis=-1)
        if n in (5,10): np.testing.assert_allclose(estimates[n],np.array([r[f'agreement_{n}_draws'] for r in summary]),rtol=0,atol=1e-6)
    refs=interfaces[:,0]
    def aggregate(values):return np.mean([values[refs==ref].mean(axis=0) for ref in np.unique(refs)],axis=0)
    old=aggregate(np.array([r['old_agreement'] for r in summary]));new=aggregate(np.array([r['new_agreement'] for r in summary]))
    first=summary[0];records.append((first['input_id'],first['split'],int(first['seed']),old,new,*[aggregate(estimates[n]) for n in (5,10,15)]))
np.savez_compressed(output,input_id=np.asarray([r[0] for r in records]),split=np.asarray([r[1] for r in records]),seed=np.asarray([r[2] for r in records]),old=np.asarray([r[3] for r in records]),full=np.asarray([r[4] for r in records]),n5=np.asarray([r[5] for r in records]),n10=np.asarray([r[6] for r in records]),n15=np.asarray([r[7] for r in records]))
print('Completed',len(records),'matched input-seeds',flush=True)
