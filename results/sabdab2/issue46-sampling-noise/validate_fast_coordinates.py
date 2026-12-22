"""Compare every symmetric pair score against the conventional 30-CIF pilot."""
import json,time,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sampling_noise import D,OUT,SHORT,N,model_groups,initialize,atomic
from fast_coordinates import score_array


def test(job):
    ident=job['input_id'];start=time.monotonic()
    with np.load(OUT/f'{ident}.npz',allow_pickle=False) as z:expected=z['pair_scores'];seeds=z['seed_ids']
    errors=[]
    for i,row in enumerate(job['rows']):
        assert row['seed']==seeds[i];key=f'{ident}-s{row["seed"]}'
        with np.load(SHORT/'coordinates'/key/'coordinates.npz',allow_pickle=False) as z:
            coords=z['coordinates'];template=z['template_cif'].tobytes()
        result=score_array(coords,template,job['ab_groups'],job['ag_groups']);actual=np.asarray([r['score'] for r in result['pairs']]);error=float(np.max(np.abs(actual-expected[i])));assert error<1e-5,(ident,row['seed'],error);errors.append(error)
    return dict(input_id=ident,tokens=job['tokens'],max_abs_pair_error=max(errors),pair_scores_checked=len(seeds)*N*(N-1)//2,seconds=time.monotonic()-start,original_seconds=json.loads((OUT/f'{ident}.json').read_text())['seconds'])

if __name__=='__main__':
    all_jobs=model_groups();jobs=[min(all_jobs,key=lambda j:abs(j['tokens']-n)) for n in (250,750,1500)]
    jobs.append(min((j for j in all_jobs if any(len(g)==3 for g in j['ab_groups']+j['ag_groups'])),key=lambda j:abs(j['tokens']-650)))
    jobs=sorted({j['input_id']:j for j in jobs}.values(),key=lambda j:j['input_id']);assert len(jobs)==4
    with ProcessPoolExecutor(max_workers=4,initializer=initialize) as pool:results=list(pool.map(test,jobs))
    atomic(D/'fast_coordinates_verified.json',dict(results=results));print(json.dumps(results,indent=2))
