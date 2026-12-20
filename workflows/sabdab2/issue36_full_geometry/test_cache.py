"""Compare all prior pilot groups to the complete shared-geometry cache."""
import json
import numpy as np
from full_cache import OUT,PILOT,load_group
from stage import SEEDS,SAMPLES

def test_pilot():
    info=json.loads((PILOT/'manifest.json').read_text())
    poses=0;pairs=0
    for e in info['groups']:
        d,c,s,y=load_group(e['input_id'],e['index'])
        with np.load(PILOT/'groups'/f'{e["slot"]:03d}.npz',allow_pickle=False) as z:
            assert np.array_equal(c,z['counts']) and np.array_equal(s,z['iptm']) and np.array_equal(y,z['dockq'])
            expected=z['delta'];p=z['model_pairs']
            assert np.array_equal(z['seed_ids'],SEEDS) and np.array_equal(z['sample_ids'],SAMPLES)
            offsets=np.concatenate([[0],np.cumsum(c)])
            # Reversed pair orientation changes only the sign, never the distance.
            for j in range(450):
                if p[j,0]>p[j,1]:expected[offsets[j]:offsets[j+1]]*=-1
            assert np.array_equal(d,expected),(e['input_id'],e['index'])
            poses+=len(c);pairs+=len(d)
    assert poses==135000
    print(f'Exact pilot-cache recovery: 300 interfaces, {poses:,} pose-interface examples, {pairs:,} sparse FP32 deltas, with canonical orientation.')

if __name__=='__main__':test_pilot()
