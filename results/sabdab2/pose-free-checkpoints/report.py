"""Summarize only complete matched cohorts, using the #46 input-level weighting."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from collections import Counter, defaultdict
from protocol import validate_schedule, trajectory

def poses(rows, ident, seed):
    refs = defaultdict(lambda: defaultdict(list))
    scores = {}
    for r in rows:
        sample = int(r['sample_id'])
        if r['input_id'] != ident or int(r['seed']) != seed:
            raise ValueError('Wrong input or seed')
        v = float(r['global_iptm_raw'])
        if not 0 <= v <= 1 or scores.setdefault(sample,v) != v:
            raise ValueError('Invalid per-pose global iPTM')
        if r['status'] == 'no_native_contact':
            continue
        q = float(r['dockq'])
        if r['status'] != 'scored' or not 0 <= q <= 1:
            raise ValueError('Invalid native score')
        refs[sample][r['instance']].append(q)
    if set(refs) != set(range(5)) or set(scores) != set(refs):
        raise ValueError('Incomplete seed')
    return [(scores[i], seed, i, mean(mean(v) for v in refs[i].values())) for i in range(5)]

def select(pool):
    if len(pool)!=25 or len({(s,i) for _,s,i,_ in pool}) != 25:
        raise ValueError('Incomplete pool')
    return min(pool,key=lambda x:(-x[0],x[1],x[2]))

def read_arm(d, name, key, ident, seed):
    root=d/name/key
    receipt=json.loads((root/'complete.json').read_text())
    with (root/'interface_scores.csv').open() as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=receipt['rows']:
        raise ValueError('Incomplete scores')
    return poses(rows,ident,seed)

def report(d, full):
    with (d/'round_schedule.csv').open() as f:
        rows=list(csv.DictReader(f))
    validate_schedule(rows)
    passes=Counter()
    times=Counter()
    records=[]
    builds=set()
    for r in rows:
        if not full and int(r['round'])!=1:continue
        ident=r['input_id']
        pools={'fixed10':[], 'peak':[]}
        for seed in range(500000,500005):
            key=f'{ident}-s{seed}'
            root=d/'final'/key
            info=json.loads((root/'complete.json').read_text())
            builds.add(info['build_sha256'])
            win,t=trajectory(root/'trajectory.csv')
            if win!=info['best_pass'] or info['input_id']!=ident or info['seed']!=seed:
                raise ValueError('Mismatched generation receipt')
            passes[win]+=1
            times.update(t)
            final=read_arm(d,'scores',key,ident,seed)
            peak=final if win==10 else read_arm(d,'scores_best',key,ident,seed)
            pools['fixed10'].extend(final)
            pools['peak'].extend(peak)
        record=dict(input_id=ident,split=r['split'],cluster=r['merged_group'],round=r['round'])
        for arm,pool in pools.items():
            v,s,i,q=select(pool)
            record.update({arm+'_seed':s,arm+'_sample':i,arm+'_iptm':v,arm+'_dockq':q})
        record['delta']=record['peak_dockq']-record['fixed10_dockq']
        records.append(record)
    if len(builds)!=1:raise ValueError('Mixed CUDA builds')
    summary=dict(passes=dict(sorted(passes.items())),seconds=dict(times),build=builds.pop())
    for split in ('train','val','pooled'):
        group=[r for r in records if split=='pooled' or r['split']==split]
        stats=dict(inputs=len(group),delta=mean(r['delta'] for r in group))
        for arm in pools:
            q=[r[arm+'_dockq'] for r in group]
            stats[arm]={'mean_top1':mean(q),**{f'ge_{t:.2f}':mean(x>=t for x in q) for t in (.23,.49,.80)}}
        summary[split]=stats
    with (d/('paired_all.csv' if full else 'paired_round1.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    a=parser.parse_args()
    report(a.root,a.full)
