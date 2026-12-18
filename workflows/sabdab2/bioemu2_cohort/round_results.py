"""Aggregate completed matched rounds, retaining failures, ties and geometry flags."""
import csv
import json
import math
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
ROOT=Path.home()/'bioemu2-issue24'
OUTPUT=ROOT/'cohort25-run'


def atomic(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def wilson(success,n):
    if not n:return None
    z=1.959963984540054;p=success/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return [max(0,center-half),min(1,center+half)]


def comparison(round_,group,records):
    option=round_[group]; a,b=records['acceptable'],records['incorrect']
    row={'round_id':round_['round_id'],'group':group,'input_id':option['input_id'],'reference_instance':option['reference_instance'],
         'tokens':option['tokens'],'dockq_gap':option['gap_milli']/1000,
         'acceptable_dockq':option['acceptable']['dockq'],'incorrect_dockq':option['incorrect']['dockq'],
         'acceptable_iptm':option['acceptable']['iptm'],'incorrect_iptm':option['incorrect']['iptm'],
         'acceptable_status':a['status'],'incorrect_status':b['status'],
         'acceptable_mean_irmsd':None,'incorrect_mean_irmsd':None,'signed_delta':None,'geometry_flagged':None,'comparison':'invalid'}
    if a['status']!='complete' or b['status']!='complete':return row
    for label,r in [('acceptable',a),('incorrect',b)]:
        for metric,value in r['irmsd']['shared_union'].items():row[f'{label}_{metric}_irmsd']=value
        row[f'{label}_valid_frames']=sum(r['physicality_passed']);row[f'{label}_kernel_variant']=r.get('kernel_variant','default')
    delta=row['acceptable_mean_irmsd']-row['incorrect_mean_irmsd'];row['signed_delta']=delta
    row['geometry_flagged']=not (all(a['physicality_passed']) and all(b['physicality_passed']))
    row['comparison']='tie' if abs(delta)<=1e-6 else 'success' if delta<0 else 'reversal'
    return row


def group_metrics(rows,g):
    vals=[r for r in rows if r['group']==g];n=len(vals);counts={k:sum(r['comparison']==k for r in vals) for k in ('success','reversal','tie','invalid')}
    successes=counts['success'];valid_n=successes+counts['reversal'];strict=[r for r in vals if r['geometry_flagged'] is False and r['comparison'] in ('success','reversal')]
    strict_s=sum(r['comparison']=='success' for r in strict)
    return {'attempted':n,**counts,'geometry_flagged':sum(r['geometry_flagged'] is True for r in vals),
            'success_rate_all':successes/n if n else None,'wilson95_all':wilson(successes,n),
            'success_rate_valid_nontied':successes/valid_n if valid_n else None,'wilson95_valid_nontied':wilson(successes,valid_n),
            'strict_physical_nontied':len(strict),'strict_physical_successes':strict_s,
            'strict_physical_success_rate':strict_s/len(strict) if strict else None,'wilson95_strict':wilson(strict_s,len(strict))}


def collect(manifest):
    rows=[];cumulative=[];poses=[]
    for r in manifest['rounds']:
        rid=r['round_id'];paths={(g,l):OUTPUT/'poses'/f'r{rid:02d}-{g}-{l}.json' for g in ('A','B') for l in ('acceptable','incorrect')}
        if not all(p.exists() for p in paths.values()):break
        records={k:json.loads(p.read_text()) for k,p in paths.items()}
        poses.extend(records.values())
        for g in ('A','B'):rows.append(comparison(r,g,{l:records[(g,l)] for l in ('acceptable','incorrect')}))
        cumulative.append({'completed_rounds':rid,'A_rescue':group_metrics(rows,'A'),'B_retention':group_metrics(rows,'B')})
    return {'completed_rounds':len(cumulative),'total_rounds':len(manifest['rounds']),'round_comparisons':rows,'cumulative':cumulative,'poses':poses,
            'A_rescue':group_metrics(rows,'A'),'B_retention':group_metrics(rows,'B')}


def progress(manifest,started):
    result=collect(manifest);summary={k:v for k,v in result.items() if k not in ('poses','round_comparisons','cumulative')}
    elapsed=time.time()-started;done=result['completed_rounds'];summary.update(elapsed_seconds=elapsed,eta_seconds=elapsed/done*(50-done) if done else None)
    atomic(OUTPUT/'progress.json',summary)
    atomic(OUTPUT/'cumulative.json',result['cumulative'])
    return summary


def csv_for(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
