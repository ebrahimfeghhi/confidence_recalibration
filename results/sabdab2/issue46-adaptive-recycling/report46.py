"""Round-by-round comparison with the frozen two-decimal cached baseline."""
import csv
import gzip
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from baseline46 import F,D,MASTER,KEY,IDS,METRICS
REPORT=D/'report';INPUTS=REPORT/'inputs';INPUTS.mkdir(parents=True,exist_ok=True)
THRESHOLDS=(.23,.49,.80)
SEEDS=range(500000,500005)

def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def baseline():
    winners=pd.read_csv(D/'cached_baseline_selected_poses.csv',keep_default_na=False)
    selected=[]
    for frame in pd.read_csv(MASTER,keep_default_na=False,chunksize=100000):
        frame=frame[frame.status=='scored'].merge(winners[IDS],on=IDS,validate='many_to_one')
        selected.append(frame)
    rows=pd.concat(selected,ignore_index=True)
    assert len(rows)==7813
    rows['dockq']=pd.to_numeric(rows.dockq)
    return rows.groupby('input_id',sort=False)

def compute_input(entry,old):
    ident=entry['input_id'];markers=[D/'scores'/f'{ident}-s{s}'/'complete.json' for s in SEEDS]
    if not all(p.exists() for p in markers):return False
    data=pd.concat([pd.read_csv(p.parent/'interface_scores.csv',keep_default_na=False) for p in markers],ignore_index=True)
    cand=data[['input_id','seed','sample_id','global_iptm','global_iptm_raw']].drop_duplicates()
    assert len(cand)==25 and not cand.duplicated(IDS).any()
    assert set(zip(cand.seed,cand.sample_id))=={(s,i) for s in SEEDS for i in range(5)}
    winner=cand.sort_values(['global_iptm','seed','sample_id'],ascending=[False,True,True],kind='stable').iloc[0]
    new=data[(data.seed==winner.seed)&(data.sample_id==winner.sample_id)&(data.status=='scored')].copy()
    new['dockq']=pd.to_numeric(new.dockq)
    assert not new.duplicated(KEY).any() and set(map(tuple,new[KEY].to_numpy()))==set(map(tuple,old[KEY].to_numpy()))
    values={}
    for arm,rows in [('fixed10',old.copy()),('adaptive',new)]:
        rows[METRICS[0]]=rows.dockq
        for t,metric in zip(THRESHOLDS,METRICS[1:]):rows[metric]=(rows.dockq>=t).astype(float)
        values[arm+'_interface']=rows[METRICS].mean().to_dict()
        values[arm+'_input']=rows.groupby('instance')[METRICS].mean().mean().to_dict()
    depths=[];probes=[];timings=[]
    for seed in SEEDS:
        folder=D/'final'/f'{ident}-s{seed}'
        result=json.loads((folder/'complete.json').read_text());depths.append(dict(seed=seed,depth=result['depth'],reason=result['stop_reason']))
        history=json.loads((folder/'probes.json').read_text())
        probes.extend(dict(seed=seed,pass_no=h['pass_no'],agreement=h['agreement']) for h in history)
        timings.append(result)
    atomic(INPUTS/f'{ident}.json',dict(**entry,interfaces=len(new),selected_seed=int(winner.seed),selected_sample=int(winner.sample_id),**values,depths=depths,probes=probes,timings=timings))
    return True

def aggregate(entries,round_no,details=True):
    rows=[]
    for item in entries:
        r={k:item[k] for k in ('input_id','split','merged_group','round','interfaces')}
        for arm in ('fixed10','adaptive'):
            for mode in ('interface','input'):
                for metric,value in item[arm+'_'+mode].items():r[f'{arm}_{mode}_{metric}']=value
        rows.append(r)
    data=pd.DataFrame(rows)
    data.to_csv(REPORT/'paired_inputs.csv',index=False)
    out=[];rng=np.random.default_rng(46)
    for split in ('train','val','pooled'):
        df=data if split=='pooled' else data[data.split==split]
        if df.empty:continue
        for mode in ('interface','input','cluster'):
            pair='interface' if mode=='interface' else 'input'
            weights=df.interfaces.to_numpy(dtype=float) if mode=='interface' else np.ones(len(df))
            keys=[f'{a}_{pair}_{m}' for a in ('fixed10','adaptive') for m in METRICS]
            vals=df[keys].to_numpy(dtype=float)
            weighted=vals*weights[:,None]
            group_index=pd.MultiIndex.from_frame(df[['split','merged_group']])
            groups=pd.factorize(group_index)[0];n=groups.max()+1
            ws=np.bincount(groups,weights=weights);sums=np.stack([np.bincount(groups,weights=weighted[:,j]) for j in range(len(keys))],axis=1)
            if mode=='cluster':sums=sums/ws[:,None];ws=np.ones(n)
            mean=sums.sum(0)/ws.sum()
            draws=rng.integers(0,n,size=(1000,n));boot=sums[draws].sum(1)/ws[draws].sum(1)[:,None]
            diff=mean[4:]-mean[:4];ci=np.quantile(boot[:,4:]-boot[:,:4],[.025,.975],axis=0)
            for j,m in enumerate(METRICS):
                out.append(dict(round=round_no,split=split,weighting=mode,inputs=len(df),clusters=n,interfaces=int(df.interfaces.sum()),metric=m,
                                fixed10=mean[j],adaptive=mean[j+4],difference=diff[j],ci_low=ci[0,j],ci_high=ci[1,j],
                                precision_fixed10=2,precision_adaptive=4))
    output=REPORT/f'round_{round_no:04d}.csv';pd.DataFrame(out).to_csv(output,index=False,lineterminator='\n')
    pd.DataFrame(out).to_csv(REPORT/'latest_metrics.csv',index=False,lineterminator='\n')
    if not details:return
    # Compare both score precisions explicitly until the baseline precision replay.
    fig,axes=plt.subplots(1,4,figsize=(11,3.6),layout='constrained',sharey=True)
    frame=pd.DataFrame(out);frame=frame[frame.weighting=='input']
    for ax,metric,title in zip(axes,METRICS,['Mean top-1 DockQ','DockQ ≥ 0.23','DockQ ≥ 0.49','DockQ ≥ 0.80']):
        values=frame[frame.metric==metric].set_index('split').reindex(['train','val','pooled'])
        at=np.arange(3)
        ax.bar(at-.19,values.fixed10,.38,label='Fixed 10 (2 decimals)',color='#858A90')
        ax.bar(at+.19,values.adaptive,.38,label='Adaptive (4 decimals)',color='#457BA5')
        ax.set(xticks=at,xticklabels=['Train','Val','Pooled'],ylim=(0,1),title=title)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=7)
    fig.suptitle(f'Adaptive versus fixed-10 recycling · {len(entries):,} matched inputs · round {round_no}')
    fig.savefig(REPORT/'adaptive_vs_fixed10.png',dpi=170);plt.close(fig)
    depths=pd.DataFrame([dict(input_id=e['input_id'],split=e['split'],**x) for e in entries for x in e['depths']])
    probes=pd.DataFrame([dict(input_id=e['input_id'],split=e['split'],**x) for e in entries for x in e['probes']])
    timings=pd.DataFrame([x for e in entries for x in e['timings']]);depths.to_csv(REPORT/'depths.csv',index=False);probes.to_csv(REPORT/'probe_agreement.csv',index=False);timings.to_csv(REPORT/'timings.csv',index=False)
    # Estimate the fixed 10-pass inference time from actual observed first-pass
    # and recycle timings, plus the matched final 5-pose diffusion/confidence.
    fixed=[]
    for e in entries:
        for d in e['depths']:
            p=D/'final'/f'{e["input_id"]}-s{d["seed"]}'/'diagnostics.csv'
            x=pd.read_csv(p,header=None,names=['pass','trunk_s','diag_s','entropy','change','pairs'])
            fixed.append(float(x.trunk_s.iloc[0]+9*x.trunk_s.iloc[1:].mean()))
    fixed_gpu=np.array(fixed)+timings.final_diffusion_s.to_numpy()+timings.confidence_s.to_numpy()
    timing=dict(inputs=len(entries),seeds=len(timings),round=round_no,mean_depth=float(depths.depth.mean()),estimated_fixed10_mean_gpu_s=float(fixed_gpu.mean()),
                adaptive_mean_observed_job_s=float(timings.job_s.mean()),adaptive_mean_trunk_s=float(timings.trunk_s.mean()),
                adaptive_mean_diagnostic_s=float(timings.diagnostic_s.mean()),adaptive_mean_probe_s=float(timings.probe_s.mean()),
                adaptive_mean_cpu_wait_s=float(timings.cpu_wait_s.mean()),adaptive_mean_final_diffusion_s=float(timings.final_diffusion_s.mean()),
                adaptive_mean_confidence_s=float(timings.confidence_s.mean()),adaptive_mean_feature_s=float(timings.feature_s.mean()))
    atomic(REPORT/'time_summary.json',timing)
    # Figures: stop reasons/depth, agreement by check (observed seeds only), and paired changes.
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    counts=depths.groupby(['depth','reason']).size().unstack(fill_value=0).reindex(range(2,21,2),fill_value=0)
    counts.plot.bar(stacked=True,ax=axes[0],color=['#457BA5','#80858A','#D99552']);axes[0].set(xlabel='Total trunk passes',ylabel='Seeds',title='Stop depth');axes[0].legend(title='Stop reason',fontsize=8)
    group=probes.groupby('pass_no').agreement.agg(['mean','count']);axes[1].plot(group.index,group['mean'],'o-',color='#457BA5')
    for p,r in group.iterrows():axes[1].annotate(str(int(r['count'])),(p,r['mean']),xytext=(0,5),textcoords='offset points',fontsize=7,ha='center')
    axes[1].set(xlabel='Total trunk passes',ylabel='Mean agreement',title='Observed probe agreement',ylim=(0,1))
    wide=probes.pivot(index=['input_id','seed'],columns='pass_no',values='agreement')
    changes=[]
    for p in range(4,19,2):
        if p not in wide or p-2 not in wide:continue
        delta=(wide[p]-wide[p-2]).dropna()
        if len(delta):changes.append((p,delta.mean(),len(delta)))
    if changes:
        a,b,c=zip(*changes);axes[2].plot(a,b,'o-',color='#D99552')
        for i,j,k in changes:axes[2].annotate(str(k),(i,j),xytext=(0,5),textcoords='offset points',fontsize=7,ha='center')
    axes[2].axhline(0,color='gray',lw=1);axes[2].set(xlabel='Later trunk pass',ylabel='Mean paired agreement change',title='Adjacent reached checks')
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'Adaptive recycling · {len(entries):,} inputs · through round {round_no}');fig.savefig(REPORT/'adaptive_diagnostics.png',dpi=170);plt.close(fig)
    print('ROUND_REPORT',round_no,len(entries),json.dumps(timing),flush=True)

def master():
    files=sorted((D/'scores').glob('*/interface_scores.csv'));assert len(files)==12490
    tmp=REPORT/'adaptive_master.tmp'
    with gzip.open(tmp,'wt',newline='') as stream:
        writer=None
        for path in files:
            with path.open() as f:
                for row in csv.DictReader(f):
                    if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row),lineterminator='\n');writer.writeheader()
                    writer.writerow(row)
    tmp.replace(REPORT/'adaptive_master.csv.gz')

def main():
    old=baseline();schedule=pd.read_csv(D/'round_schedule.csv',keep_default_na=False).to_dict('records')
    groups={r['input_id']:r for r in schedule}
    finished={p.stem for p in INPUTS.glob('*.json')};last=0
    while True:
        for ident,entry in groups.items():
            if ident not in finished and compute_input(entry,old.get_group(ident)):finished.add(ident)
        complete_round=0
        for entry in schedule:
            if entry['input_id'] not in finished:break
            complete_round=int(entry['round'])
        # The last partially populated round must not be reported as complete.
        while complete_round and not all(r['input_id'] in finished for r in schedule if int(r['round'])<=complete_round):complete_round-=1
        if complete_round>last:
            entries=[json.loads((INPUTS/f'{e["input_id"]}.json').read_text()) for e in schedule if int(e['round'])<=complete_round]
            for round_no in range(last+1,complete_round+1):
                aggregate([e for e in entries if int(e['round'])<=round_no],round_no,details=round_no==complete_round)
            last=complete_round
        if (D/'score_finished.json').exists():
            assert len(finished)==2498;master();break
        time.sleep(30)

if __name__=='__main__':main()
