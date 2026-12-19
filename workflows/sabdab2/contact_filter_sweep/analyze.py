"""Evaluate deterministic contact-filtered shipped iPTM shortlists on Train."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from count_contacts import TRAIN_HASH, load_plan, output_valid

KS=(1,5,10,15)
THRESHOLDS=(.23,.49,.80)
METHODS=[f'm{k}' for k in range(6)]+['contacts']
NAMES={**{f'm{k}':f'Contacts ≥ {k}' for k in range(6)},'contacts':'Contact count only'}
KEY=['input_id','instance','ref_chain1','ref_chain2']
METRICS=[f'success_{t:.2f}_{k}' for t in THRESHOLDS for k in KS]+[f'best_{k}' for k in KS]
TOP1_CHANGES=[f'{kind}_{t:.2f}' for t in THRESHOLDS for kind in ('rescued','lost')]


def metrics(dockq,ranking):
    """The empty-shortlist quality is zero; short prefixes use all survivors."""
    values=dockq[ranking]
    prefix={f'best_{k}':float(values[:k].max()) if len(values) else 0. for k in KS}
    for t in THRESHOLDS:
        for k in KS:prefix[f'success_{t:.2f}_{k}']=int(prefix[f'best_{k}']>=t)
    return prefix


def interface_rows(dockq,iptm,contacts,seeds,samples):
    order=np.lexsort((samples,seeds,-iptm));base=metrics(dockq,order);winner=int(order[0]);rows=[]
    for method in METHODS:
        ranking=np.lexsort((samples,seeds,-contacts)) if method=='contacts' else order[contacts[order]>=int(method[1:])]
        values=metrics(dockq,ranking);n=len(ranking)
        row={'method':method,'survivors':n,'filtered':len(order)-n,'winner_removed':int(method!='contacts' and contacts[winner]<int(method[1:])),
             'winner_changed':int(not n or ranking[0]!=winner),**values}
        for t in THRESHOLDS:
            key=f'success_{t:.2f}_1';row[f'rescued_{t:.2f}']=int(values[key]>base[key]);row[f'lost_{t:.2f}']=int(values[key]<base[key])
        if method=='m0':assert values==base and n==450
        rows.append(row)
    return rows,contacts[winner]


def weighted(df,columns):
    references=df.groupby(['method','input_id','instance'],sort=True)[columns].mean()
    inputs=references.groupby(level=['method','input_id']).mean()
    return inputs,inputs.groupby(level='method').mean()


def paired_bootstrap(inputs,replicates=4000,seed=20261227):
    """Resample model input IDs with replacement, preserving paired arm values."""
    base=inputs.loc['m0',METRICS];n=len(base)
    diffs=[]
    for method in METHODS:
        arm=inputs.loc[method,METRICS].reindex(base.index);assert arm.notna().all().all()
        diffs.append(arm.to_numpy()-base.to_numpy())
    x=np.concatenate(diffs,axis=1);rng=np.random.default_rng(seed);sim=[]
    for i in range(0,replicates,128):
        weights=rng.multinomial(n,np.full(n,1/n),size=min(128,replicates-i))
        sim.append(weights@x/n)
    q=np.quantile(np.concatenate(sim),[.025,.975],axis=0);mean=x.mean(axis=0);rows=[]
    for j,method in enumerate(METHODS):
        for i,metric in enumerate(METRICS):
            idx=j*len(METRICS)+i;scale=100 if metric.startswith('success_') else 1
            rows.append({'method':method,'metric':metric,'change':mean[idx]*scale,'lower95':q[0,idx]*scale,'upper95':q[1,idx]*scale,'replicates':replicates,'seed':seed})
    return pd.DataFrame(rows)


def summarize(plan_root,cached,baseline_dir,out):
    out.mkdir(parents=True,exist_ok=True)
    index=json.loads((plan_root/'plan_index.json').read_text());entries=[e for e in index['inputs'] if e['split']=='train']
    summary=json.loads((cached/'count_summary.json').read_text());assert summary['source_sha256']==TRAIN_HASH and summary['completed']==2135 and not summary['failures']
    records=[];all_dist=np.zeros(6,dtype=np.int64);winner_dist=all_dist.copy()
    for entry in entries:
        plan=load_plan(plan_root,entry);p=cached/'counts'/f'{entry["input_id"]}.npz';assert output_valid(p,entry)
        with np.load(p,allow_pickle=False) as data:
            seeds=data['seed_ids'];samples=data['sample_ids'];counts=data['counts'];keys=data['interfaces'].tolist()
            assert np.array_equal(seeds,[p['seed'] for p in plan['poses']]) and np.array_equal(samples,[p['sample'] for p in plan['poses']]) and keys==[r['key'] for r in plan['interfaces']]
            for i,iface in enumerate(plan['interfaces']):
                dockq=np.asarray(iface['native_dockq'],float);iptm=np.asarray(iface['shipped_iptm'],float);c=counts[i]
                assert dockq.shape==iptm.shape==c.shape==(450,) and np.isfinite(dockq).all() and np.isfinite(iptm).all()
                rows,winner=interface_rows(dockq,iptm,c,seeds,samples)
                all_dist+=np.bincount(np.minimum(c,5),minlength=6);winner_dist[min(winner,5)]+=1
                records.extend({**dict(zip(KEY,[entry['input_id'],*iface['key']],strict=True)),**r} for r in rows)
    df=pd.DataFrame(records);assert len(df)==6784*7 and all_dist.sum()==3052800 and winner_dist.sum()==6784
    old=pd.read_csv(baseline_dir/'interface_metrics.csv.gz',keep_default_na=False,dtype={k:str for k in KEY}).set_index(KEY).sort_index()
    base=df[df.method=='m0'].set_index(KEY).sort_index();assert base.index.equals(old.index)
    difference=np.max(np.abs(base[METRICS].to_numpy(float)-old[METRICS].to_numpy(float)));assert difference<1e-12
    inputs,primary=weighted(df,METRICS+TOP1_CHANGES);assert len(inputs)==2135*7
    rows=[];under=[];changes=[]
    for method in METHODS:
        group=df[df.method==method];values=primary.loc[method];baseline=primary.loc['m0'];row={'method':method,'label':NAMES[method],'poses_filtered':int(group.filtered.sum()),'fraction_filtered':group.filtered.sum()/all_dist.sum(),
             'top1_removed':int(group.winner_removed.sum()),'fraction_top1_removed':group.winner_removed.mean(),'top1_changed':int(group.winner_changed.sum()),'fraction_top1_changed':group.winner_changed.mean()}
        for metric in METRICS:
            scale=100 if metric.startswith('success_') else 1;row[metric]=float(values[metric]*scale);row[metric+'_change']=float((values[metric]-baseline[metric])*scale)
        rows.append(row)
        under.append({'method':method,'interfaces':len(group),'empty':int((group.survivors==0).sum()),**{f'fewer_than_{k}':int((group.survivors<k).sum()) for k in KS}})
        for t in THRESHOLDS:
            res=f'rescued_{t:.2f}';loss=f'lost_{t:.2f}';net=100*(values[res]-values[loss]);assert abs(net-row[f'success_{t:.2f}_1_change'])<1e-10
            changes.append({'method':method,'threshold':t,'rescued_interfaces':int(group[res].sum()),'newly_failed_interfaces':int(group[loss].sum()),'rescues_weighted_pp':float(100*values[res]),'losses_weighted_pp':float(100*values[loss]),'net_pp':float(net)})
    result=pd.DataFrame(rows);underfilled=pd.DataFrame(under);top1=pd.DataFrame(changes)
    dist=pd.DataFrame({'contacts':['0','1','2','3','4','≥5'],'scored_pose_interface_rows':all_dist,'fraction_all_rows':all_dist/all_dist.sum(),'original_iptm_winners':winner_dist,'fraction_winners':winner_dist/winner_dist.sum()})
    boot=paired_bootstrap(inputs)
    result.to_csv(out/'summary.csv',index=False);underfilled.to_csv(out/'underfilled.csv',index=False);top1.to_csv(out/'top1_changes.csv',index=False);dist.to_csv(out/'contact_distribution.csv',index=False);boot.to_csv(out/'paired_bootstrap.csv',index=False)
    inputs.reset_index().to_csv(out/'per_input_metrics.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    df.to_csv(out/'per_interface_metrics.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    audit={'snapshot_sha256':TRAIN_HASH,'train_inputs':2135,'distinct_poses':960750,'scored_interfaces':6784,'scored_pose_interface_rows':3052800,'missing_or_corrupt_contact_counts':0,'max_baseline_per_interface_difference':float(difference),
           'contact_definition':'unique cross-chain heavy-atom residue pairs at strict Euclidean distance < 8 angstroms; original predicted pose and verified pose-specific model chain pair',
           'weighting':'equal interfaces within reference, equal references within model input, equal model inputs','bootstrap':'4000 paired model-input resamples, percentile 95% interval, seed 20261227','counting_time_seconds':summary['seconds']}
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    report(result,underfilled,top1,dist,boot,audit,out)


def report(result,underfilled,top1,dist,boot,audit,out):
    lines=['# Train-only contact-filter sweep', '', 'All 2,135 Train model inputs, 15 × 30 poses each, 6,784 scored interfaces, and 3,052,800 scored pose–interface rows were analyzed. The exact #26 Train snapshot SHA-256 and every per-interface baseline metric were reproduced. No missing or ambiguous contacts were substituted with zero. Val and Test were excluded.', '', 'A predicted residue pair is counted once if any heavy-atom distance across the verified predicted chain pair is strictly <8 Å, matching #25. Filter before sorting/truncation. Ties are ordered by increasing seed then sample ID. Contact-count-only ranking uses no iPTM. Shortlists with fewer than K survivors use every survivor; an empty shortlist has DockQ 0 and fails all three thresholds. Metrics use equal model-input weighting after averaging interfaces within references and references within inputs. Filtered fractions count scored pose–interface rows; original-winner fractions count the 6,784 scored reference interfaces.', '']
    for t in THRESHOLDS:
        lines.extend([f'## Success@K, DockQ ≥ {t:.2f}', '', 'Each cell is success percent (change from m=0 in percentage points).', '', '| Method | K=1 | K=5 | K=10 | K=15 | Filtered pose–interface rows | Original iPTM winners removed |','|---|---:|---:|---:|---:|---:|---:|'])
        for row in result.to_dict('records'):
            cells=[f'{row[f"success_{t:.2f}_{k}"]:.2f}% ({row[f"success_{t:.2f}_{k}_change"]:+.2f})' for k in KS]
            lines.append('| '+' | '.join([row['label'],*cells,f'{100*row["fraction_filtered"]:.3f}%',f'{100*row["fraction_top1_removed"]:.3f}%'])+' |')
        lines.append('')
    lines.extend(['## Mean best DockQ','', '| Method | K=1 | K=5 | K=10 | K=15 |','|---|---:|---:|---:|---:|'])
    for row in result.to_dict('records'):lines.append('| '+' | '.join([row['label'],*[f'{row[f"best_{k}"]:.4f} ({row[f"best_{k}_change"]:+.4f})' for k in KS]])+' |')
    lines.extend(['','## Top-1 rescues and new failures (DockQ ≥ 0.23)','','The paired raw interface counts and weighted input-level percentage-point contributions below reconcile to the net change. Other thresholds are in `top1_changes.csv`.','','| Method | Rescued interfaces | Newly failed interfaces | Weighted rescue pp | Weighted loss pp | Net pp | 95% paired CI (pp) |','|---|---:|---:|---:|---:|---:|---:|'])
    for r in top1[top1.threshold==.23].to_dict('records'):
        b=boot[(boot.method==r['method'])&(boot.metric=='success_0.23_1')].iloc[0]
        lines.append(f'| {NAMES[r["method"]]} | {r["rescued_interfaces"]:,} | {r["newly_failed_interfaces"]:,} | {r["rescues_weighted_pp"]:.3f} | {r["losses_weighted_pp"]:.3f} | {r["net_pp"]:+.3f} | [{b.lower95:+.3f}, {b.upper95:+.3f}] |')
    lines.extend(['','## Contact distribution','','| Predicted residue-pair contacts | All scored pose–interface rows | Original iPTM winners |','|---|---:|---:|'])
    for r in dist.to_dict('records'):lines.append(f'| {r["contacts"]} | {r["scored_pose_interface_rows"]:,} ({100*r["fraction_all_rows"]:.3f}%) | {r["original_iptm_winners"]:,} ({100*r["fraction_winners"]:.3f}%) |')
    lines.extend(['','## Shortlists with fewer than K survivors','','Counts are raw reference-interface counts; all 6,784 remain in each metric denominator.','','| Method | Empty / <1 | <5 | <10 | <15 |','|---|---:|---:|---:|---:|'])
    for r in underfilled.to_dict('records'):lines.append('| '+' | '.join([NAMES[r['method']],*[f'{r[key]:,} ({100*r[key]/r["interfaces"]:.3f}%)' for key in ('empty','fewer_than_5','fewer_than_10','fewer_than_15')]])+' |')
    lines.extend(['','## Highest observed Train results','','| Metric | K | Best method(s) | Value | Gain vs m=0 | 95% paired CI for gain |','|---|---:|---|---:|---:|---:|'])
    for t in THRESHOLDS:
        for k in KS:
            metric=f'success_{t:.2f}_{k}';maximum=result[metric].max();winners=result[np.isclose(result[metric],maximum,rtol=0,atol=1e-10)]
            w=winners.iloc[0];b=boot[(boot.method==w.method)&(boot.metric==metric)].iloc[0]
            lines.append(f'| ≥{t:.2f} | {k} | {", ".join(winners.label)} | {maximum:.3f}% | {w[metric+"_change"]:+.3f} pp | [{b.lower95:+.3f}, {b.upper95:+.3f}] |')
    lines.extend(['','Intervals are paired percentile 95% intervals from 4,000 resamples of the 2,135 model-input IDs. Full intervals for every arm, threshold, prefix and mean-best DockQ are in `paired_bootstrap.csv`. This Train-only sweep is exploratory; small differences and overlapping intervals provide little basis for choosing a generalizable threshold.', '', 'The source pose archives are streamed with a resumable per-input count cache. See `audit.json` for the raw-count checks and the exact baseline verification.'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('plan_root',type=Path);p.add_argument('cache',type=Path);p.add_argument('baseline',type=Path);p.add_argument('out',type=Path);a=p.parse_args();summarize(a.plan_root,a.cache,a.baseline,a.out)
