"""Collect compact, provenance-linked SAbDab2 confidence-head outcomes from saved reports."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd

HOME=Path.home()
READY=HOME/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready'
N=READY/'native-train'
ROOT=Path(sys.argv[1])
KEY=['input_id','instance','ref_chain1','ref_chain2']
RUNS=[
 dict(id='01-pytorch-crop256-pose-readout',name='PyTorch, 256-token crop, pose injection + PAE LayerNorm/readout',base='crop256-run',check='checkpoints',logs=['run.log'],status='Superseded after epoch 8 training; Val through epoch 7, Train epoch 5 and matched PAE checks.'),
 dict(id='02-native-crop256-full-head',name='Native full confidence head, 256-token crops, standard PAE',base='native-train',check='benchmarks/native',logs=['run.log'],status='18 epochs, Train/Val checks and full Train epochs 12 and 15.'),
 dict(id='03-native-crop768-full-head',name='Native full confidence head, 768-token crops, PAE, LR 1e-3',base='native-train/crop768-epochs3',check='checkpoints',logs=['run.log'],status='Four epochs; fixed headroom Train early, random 500 later, full Val checks including half epochs.'),
 dict(id='04-native-crop768-pose-readout',name='Native 768-token crop, two pose injection modules + PAE LayerNorm/readout',base='native-train/crop768-pose-readout',check='checkpoints',logs=['run.log','queue.log'],status='Three evaluated epochs; fourth epoch partial.'),
 dict(id='05-heldout-one-seed',name='Native full head, standard PAE, train four seeds and hold out one seed per input',base='native-train/heldout-seed-epoch1',check='checkpoints',extra=['random500-seed-comparison','heldout_seed_comparison.json'],logs=['run.log'],status='One epoch; held-out seed and training seed subset plus Val.'),
 dict(id='06-first-pair-transition',name='Pose injection, first pair transition, PAE LayerNorm/readout, 768-token crops',base='native-train/crop768-first-pair-transition',check='checkpoints',extra=['epoch01_train_within_seed_comparison.json','transition-weight-change.json'],logs=['queue.log'],status='One epoch, random 500 Train and Val.'),
 dict(id='07-dockq-percentile',name='Full-head DockQ percentile MSE with attention pooling, head LR 1e-4 / new readout 1e-3',base='native-train/crop768-dockq-percentile-epoch1',check='checkpoints',extra=['crop-coverage-preflight.json','crop-contact-retention/affected-interface-anchor-summary.json','crop-contact-retention/contact-retention-summary.json'],logs=['queue.log'],status='One epoch, random 500 Train and Val; crop audit is part of this result.'),
 dict(id='08-triangle-lora',name='Triangle LoRA plus pose injection and PAE readout, issue 18',base='native-train/crop768-triangle-lora-epochs2',check='checkpoints',logs=['queue.log'],status='Two training epochs with Val at both, random 500 Train at epoch 1; epoch 2 Train CSV incomplete.'),
 dict(id='09-full-head-lr1e-4-adam',name='Full confidence head, standard PAE, 768-token crops, LR 1e-4, plain Adam',base='native-train/crop768-full-head-lr1e-4-epoch1',check='checkpoints-epochs2-adam',logs=['queue.log'],status='Two completed epochs, random 500 Train and Val; later extension queued but no completed checkpoint result found.'),
 dict(id='10-all-confidence-losses',name='All four native confidence losses, full head, LR 1e-4',base='native-train/all-confidence-lr1e-4-epochs2',check='checkpoints',extra=['half-epoch-only-complete.json','half-epoch-boundary-complete.json'],logs=['train.log','queue.log'],status='Stopped at half epoch for folding, 160,200 poses; no full epoch Train/Val result.'),
]

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def flatten(x,prefix=''):
    out={}
    for k,v in x.items():
        key=prefix+k
        if isinstance(v,dict):out.update(flatten(v,key+'_'))
        elif isinstance(v,(int,float,bool)) or v is None:out[key]=v
    return out

def within(scored,col):
    keys=KEY+['seed'];assert not scored.duplicated(keys+['sample_id']).any()
    sizes=scored.groupby(keys,sort=False).size()
    if not sizes.eq(30).all():raise ValueError('Incomplete 30-pose seed groups')
    order=scored.sort_values(keys+[col,'sample_id'],ascending=[True]*len(keys)+[False,True],kind='stable')
    ranks=order.groupby(keys,sort=False).cumcount()+1
    winners=order.loc[ranks.eq(1),keys+['dockq']].set_index(keys).rename(columns={'dockq':'selected_mean_dockq'})
    for threshold in (.23,.49):winners[f'fraction_above_dockq_{threshold}']=winners.selected_mean_dockq>threshold
    first=order.loc[order.dockq.gt(.23),keys].copy();first['rank']=ranks.loc[first.index]
    winners['first_acceptable_rank']=first.drop_duplicates(keys).set_index(keys)['rank']
    ranked=scored.groupby(keys,sort=False)[['dockq',col]].rank(method='average')
    grouping=[scored[k] for k in keys];d=ranked-ranked.groupby(grouping,sort=False).transform('mean')
    moments=d.assign(product=d.dockq*d[col],q=d.dockq**2,s=d[col]**2).groupby(grouping,sort=False)[['product','q','s']].sum()
    winners['within_seed_spearman']=moments['product']/np.sqrt(moments.q*moments.s)
    ref=winners.groupby(level=KEY).mean().groupby(level=['input_id','instance']).mean()
    means=ref.groupby(level='input_id').mean()
    return {**{k:float(v) if np.isfinite(v) else None for k,v in means.mean().items()},'scored_inputs':len(means),'scored_interface_seed_groups':len(winners),'groups_with_acceptable_pose':int(winners.first_acceptable_rank.notna().sum()),'groups_with_defined_spearman':int(winners.within_seed_spearman.notna().sum())}

def enrich(p,r):
    if 'within_seed' in r or 'within_seed' in r.get('fine_tuned',{}) or not p.with_suffix('.csv').is_file():return {}
    f=p.with_suffix('.csv')
    cols=KEY+['seed','sample_id','status','dockq','iptm','cached_shipped_iptm']
    try:
        x=pd.read_csv(f,usecols=cols,keep_default_na=False,dtype={k:str for k in KEY})
        x=x[x.status=='scored'].copy()
        for k in ('dockq','iptm','cached_shipped_iptm'):x[k]=pd.to_numeric(x[k],errors='raise')
        assert np.isfinite(x[['dockq','iptm','cached_shipped_iptm']]).all().all()
        return dict(within_seed={k:within(x,v) for k,v in [('shipped','cached_shipped_iptm'),('fine_tuned','iptm')]},prediction_csv=str(f.relative_to(READY)),prediction_sha256=sha(f))
    except (ValueError,AssertionError) as e:return dict(within_seed_unavailable_reason=str(e))

def read_records(run):
    base=READY/run['base'];paths=list((base/run['check']).glob('*.json'))
    for extra in run.get('extra',[]):
        p=base/extra
        if p.is_dir():paths+=list(p.glob('*.json'))
        elif p.exists():paths.append(p)
    if run['id']=='01-pytorch-crop256-pose-readout':paths+=list((READY/'uncropped-train-pae').glob('train_epoch00.json'))
    if run['id']=='02-native-crop256-full-head':paths+=list((READY/'uncropped-train-pae-native').glob('train_epoch00.json'))
    out=[];metrics=[];loss=[]
    for p in sorted(set(paths)):
        r=json.loads(p.read_text())
        if not isinstance(r,dict):continue
        rec=dict(source=str(p.relative_to(READY)),sha256=sha(p),report=r)
        if 'fine_tuned' in r and 'shipped' in r:
            x=re.fullmatch(r'(.*)_epoch(\d+)(-half)?',p.stem)
            epoch=float(x[2])-(.5 if x[3] else 0) if x else None
            split=x[1] if x else p.stem
            extra=enrich(p,r);rec['derived']=extra
            row=dict(run=run['id'],split=split,epoch=epoch,source=rec['source'],distinct_inputs=r.get('distinct_inputs'),scored_inputs=r.get('scored_inputs'),examples=r.get('examples',r.get('references')),pose_rows=r.get('pose_rows',r.get('scored_interface_poses')),mean_pae_loss=r.get('mean_pae_loss'),percentile_mse=r.get('uncropped_percentile_mse'))
            for label in ('shipped','fine_tuned'):row.update(flatten(r[label],label+'_'))
            w=r.get('within_seed',extra.get('within_seed',{}))
            row.update(flatten(w,'within_seed_'))
            metrics.append(row)
        if re.fullmatch(r'training_epoch\d+',p.stem) and r.get('poses') and 'loss'in r:
            loss.append(dict(epoch=int(re.search(r'\d+',p.stem)[0]),complete=True,poses=r['poses'],mean_pae=r['loss']/r['poses'],source=rec['source'],seconds=r.get('seconds')))
        out.append(rec)
    for log in run['logs']:
        p=base/log
        if not p.is_file():continue
        for line in p.read_text(errors='replace').splitlines():
            m=re.search(r'epoch (\d+) complete, (\d+) poses, mean PAE ([\d.]+), ([\d.]+)s',line,re.I)
            if m:
                epoch,n,l,s=m.groups(); # epoch summaries are saved without any partial running means
                loss.append(dict(epoch=int(epoch),complete=True,poses=int(n),mean_pae=float(l),seconds=float(s),source=str(p.relative_to(READY))))
            m=re.search(r'epoch (\d+) update (\d+)/(\d+) raw (\{.*?\}) weighted ([\d.eE+-]+)',line)
            if m:
                epoch,step,total,raw,weighted=m.groups()
                loss.append(dict(epoch=int(epoch),update=int(step),updates=int(total),complete=False,weighted=float(weighted),**ast.literal_eval(raw),source=str(p.relative_to(READY))))
    return out,metrics,loss

def main():
    ROOT.mkdir(parents=True,exist_ok=True);all_rows=[];all_loss=[]
    for run in RUNS:
        target=ROOT/run['id'];target.mkdir(exist_ok=True)
        records,rows,loss=read_records(run)
        (target/'records.json').write_text(json.dumps(dict(run=run,reports=records),indent=2,allow_nan=False)+'\n')
        if rows:pd.DataFrame(rows).to_csv(target/'checkpoint_metrics.csv',index=False)
        if loss:pd.DataFrame(loss).drop_duplicates().to_csv(target/'training_loss.csv',index=False)
        (target/'README.md').write_text(f'# {run["name"]}\n\n{run["status"]}\n\n[Original and derived report records](records.json) preserve exact server source paths and hashes. [Checkpoint metrics](checkpoint_metrics.csv) when evaluated; [training loss](training_loss.csv) when recorded. Distinct input counts and Train subset are explicit in each metric row.\n')
        all_rows+=rows;all_loss += [dict(run=run['id'],**x) for x in loss]
        print(run['id'],len(records),'reports',len(rows),'checkpoint metric rows',flush=True)
    pd.DataFrame(all_rows).to_csv(ROOT/'all_checkpoint_metrics.csv',index=False)
    pd.DataFrame(all_loss).drop_duplicates().to_csv(ROOT/'all_training_loss.csv',index=False)
    (ROOT/'run_manifest.json').write_text(json.dumps(RUNS,indent=2)+'\n')
    lines=['# SAbDab2 confidence-head fine-tuning','','Original five seeds × 30 poses per input. Uncropped ranking uses the saved chain-matched DockQ and iPTM and equal input weights. Train evaluations distinguish the original headroom-selected 500, random 500, held-out seed and full Train; Val is the existing 364-input validation split (363 scoreable). Do not compare different cohorts as if they were paired. No official Test metrics are included.',
           '',f'Collected {len(all_rows)} checkpoint metric records across {len(RUNS)} run configurations. The original report JSON is preserved and additional within-seed scores are recomputed from saved complete 30-pose groups where available.',
           '', '[All checkpoint metrics](all_checkpoint_metrics.csv) · [All training loss](all_training_loss.csv) · [Run manifest](run_manifest.json)','', '| Run | Status |','|---|---|']
    for r in RUNS:lines.append(f'| [{r["name"]}]({r["id"]}/README.md) | {r["status"]} |')
    lines+=['','Source files for the earlier native confidence-head runs are available on Alderaan; the later experiment branches contain the exact tracked implementations. Outputs shown are the measurements actually completed, including negative and partial runs.']
    (ROOT/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
