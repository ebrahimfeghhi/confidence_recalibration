"""CPU-only live plots and five-round GitHub progress reports for the running cohort."""
import argparse
from collections import defaultdict
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess as sp
import time
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator

from round_results import collect,atomic,OUTPUT,HERE,wilson

REPO='ebrahimfeghhi/confidence_recalibration'
MANIFEST=HERE/'cohort_manifest.json'
PROFILES=HERE/'resource_estimates.json'


def snapshot(n):
    m=json.loads(MANIFEST.read_text());m['rounds']=m['rounds'][:n]
    out=collect(m)
    if out['completed_rounds']!=n:raise RuntimeError('Requested round snapshot is incomplete')
    return out


def include_first(metric):
    # Display the combined rescue count while retaining matched-cohort statistics.
    m=dict(metric)
    m['attempted']+=1;m['success']+=1
    m['success_rate_all']=m['success']/m['attempted']
    m['wilson95_all']=wilson(m['success'],m['attempted'])
    valid=m['success']+m['reversal']
    m['success_rate_valid_nontied']=m['success']/valid;m['wilson95_valid_nontied']=wilson(m['success'],valid)
    m['strict_physical_nontied']+=1;m['strict_physical_successes']+=1
    m['strict_physical_success_rate']=m['strict_physical_successes']/m['strict_physical_nontied']
    m['wilson95_strict']=wilson(m['strict_physical_successes'],m['strict_physical_nontied'])
    return m


def eta(result):
    n=result['completed_rounds'];state=json.loads((OUTPUT/'handoff.json').read_text())
    if n==50:return {'central_hours_remaining':0.0,'lower_hours_remaining':0.0,'upper_hours_remaining':0.0,'estimated_finish_est':None}
    observations=defaultdict(list);observations[353].append(4.95)
    for p in result['poses']:
        if p['status']=='complete':observations[p['tokens']].append(p['propagation_seconds']/70)
    x=np.array(sorted(observations));y=np.array([np.median(observations[t]) for t in x])
    if len(x)>1:
        slope,intercept=np.polyfit(np.log(x),np.log(y),1);slope=float(np.clip(slope,0,2.2));intercept=float(np.mean(np.log(y)-slope*np.log(x)))
    else:slope=1.2;intercept=math.log(4.95)-slope*math.log(353)
    profiles=json.loads(PROFILES.read_text());lookup={(p['round_id'],p['group']):p for p in profiles['complex_profiles']}
    # The barrier immediately following the last completed round is the time origin.
    if n:
        anchor=state.get('sampling_started',state['started'])+json.loads((OUTPUT/'rounds'/f'round-{n:02d}.json').read_text())['elapsed_seconds']
    else:anchor=state.get('sampling_started',state['started'])
    elapsed=max(0,time.time()-anchor)
    def hours(multiplier):
        seconds=0
        for r in profiles['round_profiles'][n:]:
            def cost(g):
                p=lookup[(r['round_id'],g)];duration=70*math.exp(intercept)*p['tokens']**slope*multiplier+10
                return duration,p['runtime']['central']['embedding_seconds']
            (a,ea),(b,eb)=cost('A'),cost('B')
            t=max(a+ea,2*b+eb) if r['split_pair_across_two_gpus']=='A' else max(2*a+ea,b+eb)
            seconds+=t+15
        return max(0,seconds-elapsed)/3600
    central=hours(1);low=hours(.85);high=hours(1.2)
    finish=datetime.now(ZoneInfo('America/New_York'))+timedelta(hours=central)
    return {'central_hours_remaining':central,'lower_hours_remaining':low,'upper_hours_remaining':high,
            'estimated_finish_est':finish.strftime('%b %d, %I:%M %p %Z').replace(' 0',' '),'observed_size_rates':{str(t):float(np.median(observations[t])) for t in x},
            'size_power_exponent':slope,'notes':'Provisional log-size fit to completed trajectories plus measured 353-token anchor; actual round barriers modeled; range is a scenario, not a confidence interval.'}


def plot_scores(result,dest):
    rows=[r for r in result['round_comparisons'] if r['comparison']!='invalid'];n=result['completed_rounds']
    pilot=json.loads((HERE/'pilot_shared_union_reference.json').read_text())
    pilot_x=pilot['poses']['good']['summary']['replica_averaged_mean']
    pilot_y=pilot['poses']['bad']['summary']['replica_averaged_mean']
    lim=max([max(r['acceptable_mean_irmsd'],r['incorrect_mean_irmsd']) for r in rows]+[1,pilot_x,pilot_y])*1.12
    fig,axes=plt.subplots(1,2,figsize=(10.1,5.0),sharex=True,sharey=True)
    fig.patch.set_facecolor('white')
    palette={'success':'#176D68','reversal':'#B85A42','tie':'#808080'}
    for ax,g,title in zip(axes,('A','B'),('A · Rescue iPTM mistakes','B · Retain correct iPTM selections')):
        ax.fill_between([0,lim],[0,lim],[lim,lim],color='#EAF5F0',zorder=0)
        ax.fill_between([0,lim],[0,0],[0,lim],color='#FBF0EC',zorder=0)
        ax.plot([0,lim],[0,lim],color='#777777',lw=1,ls='--')
        subset=[r for r in rows if r['group']==g]
        for row in subset:
            c=palette[row['comparison']];hollow=row['geometry_flagged']
            ax.scatter(row['acceptable_mean_irmsd'],row['incorrect_mean_irmsd'],s=47,facecolor='none' if hollow else c,
                       edgecolor=c,linewidth=1.7 if hollow else .65,zorder=3,alpha=.9)
        if g=='A':
            ax.scatter(pilot_x,pilot_y,s=155,marker='*',color='#6D5191',edgecolor='white',linewidth=1.0,zorder=5)
            ax.annotate('First comparison',(pilot_x,pilot_y),xytext=(8,-2),textcoords='offset points',fontsize=9,color='#6D5191',va='center',zorder=6)
        metric=include_first(result['A_rescue']) if g=='A' else result['B_retention']
        ax.set_title(title,loc='left',fontsize=12,fontweight='bold',pad=12)
        ax.text(.045,.95,f'{metric["success"]}/{metric["attempted"]} correct',transform=ax.transAxes,fontsize=11,va='top',color='#175B55',fontweight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=2))
        ax.set_xlabel('Acceptable pose mean iRMSD (Å)',fontsize=10);ax.set_xlim(0,lim);ax.set_ylim(0,lim);ax.set_aspect('equal',adjustable='box');ax.grid(lw=.5,alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Incorrect pose mean iRMSD (Å)',fontsize=10)
    fig.suptitle(f'BioEmu2 pose stability  |  {n}/50 matched rounds',fontsize=17,fontweight='bold',x=.51,y=.99)
    fig.text(.5,.019,'Above diagonal = acceptable pose is more stable  ·  Hollow markers = geometry flagged\nPurple star = first comparison (three-replica mean); included in rescue count',ha='center',fontsize=9,color='#465254')
    fig.tight_layout(rect=[0,.10,1,.93]);fig.savefig(dest/'bioemu2_scores.png',dpi=180,bbox_inches='tight');plt.close(fig)


def plot_rates(result,dest):
    cumul=result['cumulative'];n=result['completed_rounds'];fig,ax=plt.subplots(figsize=(8.7,4.5))
    for name,label,c in [('A_rescue','Rescue iPTM mistakes','#247883'),('B_retention','Retain correct selections','#B85A42')]:
        x=np.array([r['completed_rounds'] for r in cumul]);metrics=[include_first(r[name]) if name=='A_rescue' else r[name] for r in cumul]
        y=np.array([m['success_rate_all'] for m in metrics]);bounds=np.array([m['wilson95_all'] for m in metrics])
        if name=='A_rescue':
            x=np.r_[0,x];y=np.r_[1,y];bounds=np.vstack([wilson(1,1),bounds])
        ax.plot(x,y,color=c,lw=2.2,marker='o',ms=3,label=label);ax.fill_between(x,bounds[:,0],bounds[:,1],color=c,alpha=.12,lw=0)
    ax.set(xlabel='Completed matched rounds',ylabel='Success rate',xlim=(0,50),ylim=(0,1.03));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=10))
    ax.grid(axis='y',alpha=.25);ax.spines[['top','right']].set_visible(False);ax.legend(loc='center right',frameon=False);ax.set_title(f'Running BioEmu2 accuracy  |  {n}/50 rounds',loc='left',fontsize=15,fontweight='bold')
    fig.text(.12,.01,'Rescue includes the first comparison. Shaded bands: 95% Wilson intervals; ties/invalid remain in denominator.',fontsize=9,color='#4a4a4a')
    fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(dest/'bioemu2_rates.png',dpi=180,bbox_inches='tight');plt.close(fig)


def make(n,dest):
    dest.mkdir(parents=True,exist_ok=True);result=snapshot(n);est=eta(result)
    plot_scores(result,dest);plot_rates(result,dest)
    return {**{k:result[k] for k in ('completed_rounds','A_rescue','B_retention')},'A_rescue_including_first':include_first(result['A_rescue'])},est


def telemetry():
    data=[]
    for line in (OUTPUT/'telemetry.jsonl').read_text().splitlines():
        try:data.append(json.loads(line))
        except json.JSONDecodeError:continue
    return {'current_account_ram_gb':data[-1]['account_ram_bytes']/1e9,'peak_account_ram_gb':max(x['account_ram_bytes'] for x in data)/1e9,
            'peak_account_cpu_cores':max(x['account_cpu_cores'] for x in data),'peak_workspace_gb':max(x['workspace_bytes'] for x in data)/1e9}


def format_rate(m):return f'{m["success"]}/{m["attempted"]} ({100*m["success_rate_all"]:.1f}%)' if m['attempted'] else 'n/a'


def publish(n):
    lock_path=OUTPUT/'progress-publish.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        marker=OUTPUT/'published-progress-rounds.json';posted=json.loads(marker.read_text()) if marker.exists() else []
        if n in posted:return
        dest=HERE/'live_progress';summary,est=make(n,dest);resources=telemetry()
        a,b=summary['A_rescue_including_first'],summary['B_retention']
        status={**summary,'eta':est,'resources':resources};atomic(dest/'status.json',status)
        eta_text=f'**{est["central_hours_remaining"]:.1f} h remaining**, approximately {est["estimated_finish_est"]} (scenario {est["lower_hours_remaining"]:.1f}–{est["upper_hours_remaining"]:.1f} h).' if n<50 else 'All rounds complete.'
        body=f'''## Progress — {n}/50 rounds\n\n| Metric | Group A rescue | Group B retention |\n|---|---:|---:|\n| Success | {format_rate(a)} | {format_rate(b)} |\n| Ties / invalid | {a['tie']} / {a['invalid']} | {b['tie']} / {b['invalid']} |\n| Geometry flagged | {a['geometry_flagged']} | {b['geometry_flagged']} |\n\nETA: {eta_text}\n\nAccount RAM {resources['current_account_ram_gb']:.1f} GB, observed peak {resources['peak_account_ram_gb']:.1f} GB. Folding restoration is armed.\n\nThe score plot compares mean interface RMSD for each pair; points above the diagonal favor the acceptable pose. The purple star is the first comparison remeasured on the same type of shared union mask (three-replica mean), and is included in the displayed rescue rate. Matched-cohort-only rescue is retained in the progress data. Cumulative rates include ties and invalid outcomes in the denominator.\n'''
        (dest/'README.md').write_text(body+'\n[Pose stability plot](bioemu2_scores.png) · [Cumulative rate plot](bioemu2_rates.png)\n')
        repo=HERE.parents[2];sp.run(['git','-C',str(repo),'add',str(dest)],check=True,timeout=60)
        if sp.run(['git','-C',str(repo),'diff','--cached','--quiet'],timeout=10).returncode==1:
            sp.run(['git','-C',str(repo),'commit','-m',f'BioEmu2 cohort progress: {n}/50 matched rounds'],check=True,timeout=60)
        sp.run(['git','-C',str(repo),'push'],check=True,timeout=120)
        rev=sp.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        base=f'https://github.com/{REPO}/blob/{rev}/workflows/sabdab2/bioemu2_cohort/live_progress'
        body+=f'\n[Pose stability plot]({base}/bioemu2_scores.png) · [Cumulative rate plot]({base}/bioemu2_rates.png) · [Progress data]({base}/status.json)\n'
        msg=OUTPUT/'progress-message.md';msg.write_text(body)
        # Check the issue for this exact milestone heading before posting after a retry.
        previous=sp.check_output(['gh','api',f'repos/{REPO}/issues/25/comments','--paginate','--jq','.[].body'],text=True,timeout=45)
        if f'## Progress — {n}/50 rounds' not in previous:
            sp.run(['gh','issue','comment','25','--repo',REPO,'--body-file',str(msg)],check=True,timeout=60)
        atomic(marker,sorted([*posted,n]))
        print(body,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--rounds',type=int);p.add_argument('--preview-dir',type=Path);p.add_argument('--publish',action='store_true');a=p.parse_args()
    current=json.loads((OUTPUT/'progress.json').read_text())['completed_rounds'];n=a.rounds if a.rounds is not None else current
    if not 0<n<=current:raise RuntimeError('No requested completed rounds')
    if a.preview_dir:
        s,e=make(n,a.preview_dir);print(json.dumps({**s,'eta':e},indent=2));return
    if a.publish:
        posted_path=OUTPUT/'published-progress-rounds.json';posted=json.loads(posted_path.read_text()) if posted_path.exists() else []
        for milestone in range(5,n+1,5):
            if milestone not in posted:publish(milestone)


if __name__=='__main__':main()
