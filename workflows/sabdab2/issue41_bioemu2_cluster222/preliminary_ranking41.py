"""Evaluate completed #41 inputs using deterministic percentile combinations.

For every interface, compare iPTM and BioEmu2 on exactly the same poses with
three defined iRMSD values. Give every input equal weight after averaging its
references/interfaces. Freeze the completion snapshot for reproducibility.
"""
import argparse
import csv
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from scipy.stats import rankdata, spearmanr
from select41 import D, atomic, sha

WEIGHTS = np.array([0, .025, .05, .075, .1, .15, .2, .25, .3, .4, .5, .75, 1.])
METRICS = ['mean_selected_dockq', 'frac_gt023', 'frac_gt049', 'spearman', 'first_acceptable_rank']


def mean_finite(a, axis=0):
    a = np.asarray(a, dtype=float)
    count = np.isfinite(a).sum(axis=axis)
    return np.divide(np.nansum(a, axis=axis), count, out=np.full(np.shape(count), np.nan), where=count > 0)


def write_csv(path, fields, rows):
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)


def percentile(x):
    return (rankdata(x, method='average') - 1) / (len(x) - 1)


def analyze(out, earlier, frozen):
    out.mkdir(parents=True, exist_ok=True)
    selection = json.loads((D/'selection.json').read_text())
    queue = json.loads((D/'priority_order.json').read_text())
    manifest = json.loads((D/'manifest.json').read_text())
    digest = sha(D/'selection.json')
    assert digest == queue['selection_sha256'] == manifest['selection_sha256']
    categories = {r['input_id']: r['category'] for r in queue['ordered']}
    if frozen:
        old = json.loads(frozen.read_text())
        assert old['selection_sha256'] == digest
        frozen_hashes = {r['input_id']: r['endpoint_index_sha256'] for r in old['inputs']}
        ids = set(frozen_hashes)
    else:
        ids = {p.parent.name for p in (D/'results').glob('*/complete.json') if earlier is None or json.loads(p.read_text())['time'] <= earlier}
    assert ids
    rows_i, rows_g, coverage, full, all_values, cats, input_ids = [], [], [], [], [], [], []
    undefined = pose_interface_rows = skipped = top_undefined = 0
    for g in selection['groups']:
        ident = g['input_id']
        if ident not in ids:
            continue
        path = D/'results'/ident
        mark = json.loads((path/'complete.json').read_text())
        assert mark['endpoint_count'] == 1350 and sha(path/'endpoints.sqlite') == mark['index_sha256']
        if frozen:
            assert mark['index_sha256'] == frozen_hashes[ident]
        with sqlite3.connect(f'file:{path}/endpoints.sqlite?mode=ro', uri=True) as db:
            saved = db.execute('SELECT pose_index,replica,irmsd_json FROM endpoints ORDER BY pose_index,replica').fetchall()
        assert [(p,r) for p,r,_ in saved] == [(p,r) for p in range(450) for r in range(3)]
        ir = np.array([json.loads(v) for _,_,v in saved], dtype=float).reshape(450,3,len(g['interfaces']))
        scores = ir.mean(axis=1)
        valid = np.isfinite(ir).all(axis=1)
        interface_values, original = [], []
        for j, i in enumerate(g['interfaces']):
            d, q = np.array(i['dockq']), np.array(i['iptm'])
            v = valid[:,j]
            pose_interface_rows += len(d)
            undefined += int((~v).sum())
            raw_top = int(np.argmax(q))
            top_undefined += int(not v[raw_top])
            original.append([d[raw_top], float(d[raw_top]>.23), float(d[raw_top]>.49)])
            if v.sum() < 2:
                skipped += 1
                continue
            pidx = np.flatnonzero(v)
            x, a, b = d[v], q[v], -scores[v,j]
            pa, pb = percentile(a), percentile(b)
            vals = []
            for w in WEIGHTS:
                combined = (1-w)*pa + w*pb
                pick = int(np.argmax(combined))
                order = np.argsort(-combined, kind='stable')
                ranks = np.flatnonzero(x[order]>.23)
                rho = float(spearmanr(combined,x).statistic) if np.ptp(combined)>0 and np.ptp(x)>0 else np.nan
                m = [x[pick], float(x[pick]>.23), float(x[pick]>.49), rho, float(ranks[0]+1) if len(ranks) else np.nan]
                vals.append(m)
                pose = g['poses'][int(pidx[pick])]
                rows_i.append([ident, categories[ident], i['instance'], *i['reference_pair'], len(x), d[raw_top], x.max(), w, pose['seed'], pose['sample'], a[pick], -b[pick], *m])
            interface_values.append(vals)
        if not interface_values:
            continue
        avg = mean_finite(interface_values)
        all_values.append(avg)
        full.append(np.mean(original, axis=0))
        input_ids.append(ident)
        cats.append(categories[ident])
        coverage.append(dict(input_id=ident, category=categories[ident], interfaces=len(interface_values), endpoint_index_sha256=mark['index_sha256'], completed_at=mark['time']))
        for w, m in zip(WEIGHTS, avg):
            rows_g.append([ident,categories[ident],w,*m])
    a = np.array(all_values)
    assert len(a) == len(ids)
    rng = np.random.default_rng(512)
    boot = rng.integers(0,len(a),size=(10000,len(a)))
    rows_sweep, rows_ci = [], []
    for label in ['all', 'miss', 'success', 'no_acceptable']:
        mask = np.ones(len(a),bool) if label=='all' else np.array(cats)==label
        if not mask.any():
            continue
        for w, m in zip(WEIGHTS, mean_finite(a[mask])):
            rows_sweep.append([label,int(mask.sum()),w,*m])
    for k,w in enumerate(WEIGHTS):
        delta = a[:,k]-a[:,0]
        sample = mean_finite(delta[boot],axis=1)
        for j,name in enumerate(METRICS):
            good = sample[:,j][np.isfinite(sample[:,j])]
            limits = np.quantile(good,[.025,.975]) if len(good) else [np.nan,np.nan]
            rows_ci.append([w,name,mean_finite(delta)[j],*limits])
    # Cross-check weight selection on other inputs, using only their selected DockQ.
    loo, loo_weights = [], []
    for j in range(len(a)):
        k = int(np.argmax(mean_finite(np.delete(a,j,axis=0))[:,0]))
        loo.append(a[j,k]);loo_weights.append(WEIGHTS[k])
    loo = np.asarray(loo)
    loo_delta = loo-a[:,0]
    loo_samples = mean_finite(loo_delta[boot],axis=1)
    loo_ci = np.nanquantile(loo_samples,[.025,.975],axis=0)
    write_csv(out/'sweep.csv',['subset','inputs','bioemu_weight',*METRICS],rows_sweep)
    write_csv(out/'paired_intervals.csv',['bioemu_weight','metric','change_from_iptm','ci_low','ci_high'],rows_ci)
    write_csv(out/'per_interface.csv',['input_id','category','instance','reference_chain1','reference_chain2','eligible_poses','full_iptm_selected_dockq','eligible_oracle_dockq','bioemu_weight','selected_original_seed','selected_original_sample','selected_iptm','selected_mean_irmsd',*METRICS],rows_i)
    write_csv(out/'per_input.csv',['input_id','category','bioemu_weight',*METRICS],rows_g)
    write_csv(out/'leave_one_input_out.csv',['input_id','category','selected_weight',*METRICS],[(i,c,w,*m) for i,c,w,m in zip(input_ids,cats,loo_weights,loo)])
    write_csv(out/'leave_one_input_out_summary.csv',['metric','baseline','loo','change','bootstrap_low','bootstrap_high'],[(name,m0,m1,delta,lo,hi) for name,m0,m1,delta,lo,hi in zip(METRICS,mean_finite(a[:,0]),mean_finite(loo),mean_finite(loo_delta),*loo_ci)])
    atomic(out/'cohort.json',dict(selection_sha256=digest,analyzed_at=time.time(),inputs=coverage,input_count=len(a),interface_count=sum(x['interfaces'] for x in coverage),pose_interface_rows=pose_interface_rows,undefined_pose_interface_rows=undefined,skipped_interfaces=skipped,iptm_winner_undefined=top_undefined,full_iptm_baseline=np.mean(full,axis=0).tolist(),bootstrap_draws=10000,bootstrap_seed=512))
    overall = mean_finite(a)
    best = int(np.argmax(overall[:,0]))
    lines = ['# Preliminary pooled ranking results','',f'Completed inputs: **{len(a)}/222** ({sum(c=="miss" for c in cats)} iPTM-miss, {sum(c=="success" for c in cats)} iPTM-success, {sum(c=="no_acceptable" for c in cats)} with no acceptable pose). {sum(x["interfaces"] for x in coverage)} scored interfaces.','',f'For each interface, rank the original 450 poses using shipped iPTM and the negative mean iRMSD of three BioEmu2 replicas. Use average ranks scaled to [0,1], and combine them with score (1−w) × iPTM percentile + w × stability percentile. Both methods share the same {pose_interface_rows-undefined:,} defined pose-interface rows ({undefined:,} undefined of {pose_interface_rows:,}). Exact score ties select the earliest original seed/pose order. First acceptable rank is the one-based rank of the first pose with DockQ > 0.23 and is averaged only over interfaces with such a pose. Average the interface metrics per model input, then weight inputs equally.','', '| BioEmu2 weight | Mean selected DockQ | Fraction >0.23 | Fraction >0.49 | Pooled Spearman | First acceptable rank |','|---:|---:|---:|---:|---:|---:|']
    for w,m in zip(WEIGHTS,overall):lines.append(f'| {w:.1%} | {m[0]:.4f} | {m[1]:.2%} | {m[2]:.2%} | {m[3]:.4f} | {m[4]:.2f} |')
    lines.extend(['',f'The highest observed mean selected DockQ occurs at {WEIGHTS[best]:.1%} BioEmu2 weight. This is an exploratory sweep on completed Train inputs; weight selection and evaluation on this subset can overstate improvement.',f'Leave-one-input-out weight selection by mean top-1 DockQ gives mean selected DockQ {mean_finite(loo)[0]:.4f}, paired change {mean_finite(loo_delta)[0]:+.4f} (paired input bootstrap 95% interval {loo_ci[0,0]:+.4f} to {loo_ci[1,0]:+.4f}). The bootstrap resamples fixed out-of-fold results; it does not refit the weight selection inside each resample.','', 'The currently completed inputs are deliberately enriched for shipped iPTM failures and ordered by size. These estimates are preliminary and do not represent the final cohort or held-out performance. All geometry flags are retained. Undefined iRMSD is excluded from both methods rather than treated as a large or small movement. The full-pool shipped baseline is recorded separately in `cohort.json`.','', 'Reproduce using `python preliminary_ranking41.py OUTPUT --cohort COHORT_JSON` with the frozen selection and committed endpoint databases on Alderaan. The cohort records the endpoint database SHA256 for every included input.'])
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:len(WEIGHTS)+8]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--completed-before',type=float);p.add_argument('--cohort',type=Path);a=p.parse_args();analyze(a.output,a.completed_before,a.cohort)
