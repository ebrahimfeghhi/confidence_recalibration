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
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter,MaxNLocator

from round_results import collect,atomic,OUTPUT,HERE,wilson,csv_for,METRIC,MASK_DEFINITION,group_metrics
from correct_live import barrier_count

REPO='ebrahimfeghhi/confidence_recalibration'
MANIFEST=HERE/'cohort_manifest.json'
PROFILES=HERE/'resource_estimates.json'


def snapshot(n,statistic="mean"):
    m=json.loads(MANIFEST.read_text());m['rounds']=m['rounds'][:n]
    out=collect(m,statistic)
    if out['completed_rounds']!=n:raise RuntimeError('Requested round snapshot is incomplete')
    return out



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
    excluded={(r['round_id'],g) for r in json.loads(MANIFEST.read_text())['rounds'] for g in ('A','B') if not r[g]['incorrect']['contact_ca_mask']}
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
                if (r['round_id'],g) in excluded:return 0.,0.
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


def plot_scores(result,dest,filename="bioemu2_scores.png"):
    stat=result["score_statistic"];label="Final-frame" if stat=="final" else "Mean"
    rows=[r for r in result['round_comparisons'] if r['comparison'] in ('success','reversal','tie')]
    n=result['completed_rounds'];pilot=result['first_comparison'];included=result['first_comparison_included']
    pilot_x=pilot.get(f'acceptable_{stat}_irmsd');pilot_y=pilot.get(f'incorrect_{stat}_irmsd')
    lim=max([max(r[f'acceptable_{stat}_irmsd'],r[f'incorrect_{stat}_irmsd']) for r in rows]+[1]+([pilot_x,pilot_y] if included else []))*1.08
    fig,axes=plt.subplots(1,2,figsize=(10.2,5.6),sharex=True,sharey=True)
    palette={'success':'#176D68','reversal':'#B85A42','tie':'#808080'}
    for ax,g,title in zip(axes,('A','B'),('A. Rescue iPTM mistakes','B. Retain correct iPTM selections')):
        ax.fill_between([0,lim],[0,lim],[lim,lim],color='#EAF5F0',zorder=0)
        ax.fill_between([0,lim],[0,0],[0,lim],color='#FBF0EC',zorder=0)
        ax.plot([0,lim],[0,lim],color='#777777',lw=1,ls='--')
        for row in (r for r in rows if r['group']==g):
            c=palette[row['comparison']];hollow=row['geometry_flagged']
            ax.scatter(row[f'acceptable_{stat}_irmsd'],row[f'incorrect_{stat}_irmsd'],s=44,facecolor='none' if hollow else c,edgecolor=c,linewidth=1.6 if hollow else .65,zorder=3,alpha=.9)
        if g=='A' and included:ax.scatter(pilot_x,pilot_y,s=145,marker='*',color='#6D5191',edgecolor='white',linewidth=1.0,zorder=5)
        m=result['A_rescue_including_first'] if g=='A' else result['B_retention']
        rate=f'{m["success"]}/{m["evaluable"]} correct ({100*m["success_rate_evaluable"]:.1f}%)' if m['evaluable'] else 'No evaluable comparisons'
        if m['invalid']:rate+=f' · {m["invalid"]} undefined'
        ax.set_title(title+'\n'+rate,loc='left',fontsize=11.5,fontweight='bold',pad=10,linespacing=1.5)
        ax.set_xlabel(f'Acceptable pose {label.lower()} iRMSD (Å)',fontsize=10);ax.set_xlim(0,lim);ax.set_ylim(0,lim);ax.set_aspect('equal',adjustable='box');ax.grid(lw=.5,alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel(f'Incorrect pose {label.lower()} iRMSD (Å)',fontsize=10)
    fig.suptitle(f'BioEmu2 {label.lower()} iRMSD  |  {n}/50 rounds',fontsize=16,fontweight='bold',y=.97)
    handles=[Line2D([],[],marker='o',linestyle='none',markerfacecolor=palette['success'],color=palette['success'],label='Correct'),Line2D([],[],marker='o',linestyle='none',markerfacecolor=palette['reversal'],color=palette['reversal'],label='Reversed'),Line2D([],[],marker='o',linestyle='none',markerfacecolor='none',color='#666666',label='Geometry flagged')]
    if included:handles.append(Line2D([],[],marker='*',markersize=10,linestyle='none',color='#6D5191',label='Pilot (first replica)'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.065),ncol=len(handles),frameon=False,fontsize=9.5)
    fig.text(.5,.035,'Above the diagonal = acceptable pose is more stable. Zero-contact incorrect poses excluded.',ha='center',fontsize=9,color='#465254')
    fig.subplots_adjust(left=.105,right=.97,top=.81,bottom=.21,wspace=.15)
    fig.savefig(dest/filename,dpi=180,bbox_inches='tight');plt.close(fig)


def plot_rates(result,dest,filename="bioemu2_rates.png"):
    stat=result["score_statistic"];measure="Final-frame" if stat=="final" else "Mean"
    cumul=result['cumulative'];n=result['completed_rounds'];fig,ax=plt.subplots(figsize=(8.7,5.1))
    for name,label,c in [('A_rescue','Rescue','#247883'),('B_retention','Retention','#B85A42')]:
        x=np.array([r['completed_rounds'] for r in cumul]);metrics=[r['A_rescue_including_first'] if name=='A_rescue' else r[name] for r in cumul]
        y=np.array([m['success_rate_evaluable'] if m['evaluable'] else np.nan for m in metrics]);bounds=np.array([m['wilson95_evaluable'] or [np.nan,np.nan] for m in metrics])
        if name=='A_rescue' and result['first_comparison_included']:
            first=group_metrics([result['first_comparison']],'A');x=np.r_[0,x];y=np.r_[first['success_rate_evaluable'],y];bounds=np.vstack([first['wilson95_evaluable'],bounds])
        m=metrics[-1];label=f'{label}: {m["success"]}/{m["evaluable"]} ({100*m["success_rate_evaluable"]:.1f}%)' if m['evaluable'] else label
        ax.plot(x,y,color=c,lw=2.2,marker='o',ms=3,label=label);ax.fill_between(x,bounds[:,0],bounds[:,1],color=c,alpha=.12,lw=0)
    ax.set(xlabel='Completed matched rounds',ylabel='Success rate',xlim=(0,50),ylim=(0,1.03));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=10))
    ax.grid(axis='y',alpha=.25);ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'BioEmu2 {measure.lower()} iRMSD ranking  |  {n}/50 rounds',fontsize=15,fontweight='bold',y=.97)
    fig.legend(loc='upper center',bbox_to_anchor=(.5,.90),ncol=2,frameon=False,fontsize=10)
    fig.text(.5,.035,'Shading: 95% Wilson intervals. Zero-contact incorrect poses excluded.',ha='center',fontsize=9,color='#465254')
    fig.subplots_adjust(left=.12,right=.97,top=.79,bottom=.17)
    fig.savefig(dest/filename,dpi=180,bbox_inches='tight');plt.close(fig)


def make(n,dest):
    dest.mkdir(parents=True,exist_ok=True);result=snapshot(n);est=eta(result)
    plot_scores(result,dest);plot_rates(result,dest)
    csv_for(dest/'comparisons.csv',result['round_comparisons'])
    atomic(dest/'cumulative.json',result['cumulative'])
    keys=('metric','score_statistic','mask_definition','completed_rounds','A_rescue','A_rescue_including_first','B_retention','first_comparison','first_comparison_included')
    final=snapshot(n,'final');plot_scores(final,dest,'bioemu2_final_scores.png');plot_rates(final,dest,'bioemu2_final_rates.png')
    csv_for(dest/'final_comparisons.csv',final['round_comparisons']);atomic(dest/'final_cumulative.json',final['cumulative'])
    summary={k:result[k] for k in keys};summary['final_frame']={k:final[k] for k in keys}
    return summary,est


def telemetry():
    data=[]
    for line in (OUTPUT/'telemetry.jsonl').read_text().splitlines():
        try:data.append(json.loads(line))
        except json.JSONDecodeError:continue
    return {'current_account_ram_gb':data[-1]['account_ram_bytes']/1e9,'peak_account_ram_gb':max(x['account_ram_bytes'] for x in data)/1e9,
            'peak_account_cpu_cores':max(x['account_cpu_cores'] for x in data),'peak_workspace_gb':max(x['workspace_bytes'] for x in data)/1e9}


def format_rate(m):return f'{m["success"]}/{m["evaluable"]} ({100*m["success_rate_evaluable"]:.1f}%; {m["attempted"]} attempted)' if m['evaluable'] else f'n/a ({m["attempted"]} attempted)'


def publish(n,force=False):
    lock_path=OUTPUT/'progress-publish.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        marker=OUTPUT/'published-progress-rounds.json';posted=json.loads(marker.read_text()) if marker.exists() else []
        if n in posted and not force:return
        dest=HERE/'live_progress';summary,est=make(n,dest);resources=telemetry()
        a,b=summary['A_rescue_including_first'],summary['B_retention']
        status={**summary,'eta':est,'resources':resources};atomic(dest/'status.json',status)
        eta_text=f'**{est["central_hours_remaining"]:.1f} h remaining**, approximately {est["estimated_finish_est"]} (scenario {est["lower_hours_remaining"]:.1f}–{est["upper_hours_remaining"]:.1f} h).' if n<50 else 'All rounds complete.'
        body=f'''## Pose-specific progress — {n}/50 rounds\n\n| Metric | Group A rescue | Group B retention |\n|---|---:|---:|\n| Success | {format_rate(a)} | {format_rate(b)} |\n| Ties / invalid | {a['tie']} / {a['invalid']} | {b['tie']} / {b['invalid']} |\n| Completed planned comparisons | {a['planned']} | {b['planned']} |\n| Excluded: incorrect pose has zero contacts | {a['excluded_no_contact']} | {b['excluded_no_contact']} |\n| Missing/insufficient masks (comparisons) | {a['missing_mask_comparisons']} | {b['missing_mask_comparisons']} |\n| Geometry flagged | {a['geometry_flagged']} | {b['geometry_flagged']} |\n\nETA: {eta_text}\n\nAccount RAM {resources['current_account_ram_gb']:.1f} GB, observed peak {resources['peak_account_ram_gb']:.1f} GB. Folding restoration is armed.\n\nEach score uses its pose's own initial 8 Å interface Cα mask, held fixed across frames and fitted to its own starting structure. Points above the diagonal favor the acceptable pose. The purple star uses the pilot's first replica only. Matched-cohort-only counts and both attempted and evaluable confidence intervals are in the progress data. Comparisons whose incorrect pose has zero initial antibody–antigen contacts within 8 Å are excluded from figures and rates; both trajectories are skipped for remaining such comparisons. Other undefined outcomes are reported separately. Earlier plots and rates are superseded.\n'''
        fa,fb=summary['final_frame']['A_rescue_including_first'],summary['final_frame']['B_retention']
        body+=f'\nFinal 70 ns frame alone (secondary): rescue {format_rate(fa)}, retention {format_rate(fb)}.\n'
        (dest/'README.md').write_text(body+'\n[Pose stability plot](bioemu2_scores.png) · [Cumulative rate plot](bioemu2_rates.png) · [Final-frame score plot](bioemu2_final_scores.png) · [Final-frame rates](bioemu2_final_rates.png)\n')
        repo=HERE.parents[2];sp.run(['git','-C',str(repo),'add',str(dest)],check=True,timeout=60)
        if sp.run(['git','-C',str(repo),'diff','--cached','--quiet'],timeout=10).returncode==1:
            sp.run(['git','-C',str(repo),'commit','-m',f'BioEmu2 cohort progress: {n}/50 matched rounds'],check=True,timeout=60)
        sp.run(['git','-C',str(repo),'push'],check=True,timeout=120)
        rev=sp.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        base=f'https://github.com/{REPO}/blob/{rev}/workflows/sabdab2/bioemu2_cohort/live_progress'
        body+=f'\n[Pose stability plot]({base}/bioemu2_scores.png) · [Cumulative rate plot]({base}/bioemu2_rates.png) · [Progress data]({base}/status.json) · [Per-round comparisons]({base}/comparisons.csv) · [Cumulative counts]({base}/cumulative.json) · [Final-frame score plot]({base}/bioemu2_final_scores.png) · [Final-frame rates]({base}/bioemu2_final_rates.png)\n'
        msg=OUTPUT/'progress-message.md';msg.write_text(body)
        # Check the issue for this exact milestone heading before posting after a retry.
        previous=sp.check_output(['gh','api',f'repos/{REPO}/issues/25/comments','--paginate','--jq','.[].body'],text=True,timeout=45)
        if f'## Pose-specific progress — {n}/50 rounds' not in previous:
            sp.run(['gh','issue','comment','25','--repo',REPO,'--body-file',str(msg)],check=True,timeout=60)
        atomic(marker,sorted(set([*posted,n])))
        print(body,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--rounds',type=int);p.add_argument('--preview-dir',type=Path);p.add_argument('--publish',action='store_true');p.add_argument('--publish-now',action='store_true');a=p.parse_args()
    current=barrier_count();n=a.rounds if a.rounds is not None else current
    if not 0<n<=current:raise RuntimeError('No requested completed rounds')
    if a.preview_dir:
        s,e=make(n,a.preview_dir);print(json.dumps({**s,'eta':e},indent=2));return
    if a.publish_now:
        publish(n,force=True);return
    if a.publish:
        posted_path=OUTPUT/'published-progress-rounds.json';posted=json.loads(posted_path.read_text()) if posted_path.exists() else []
        for milestone in range(5,n+1,5):
            if milestone not in posted:publish(milestone)


if __name__=='__main__':main()
