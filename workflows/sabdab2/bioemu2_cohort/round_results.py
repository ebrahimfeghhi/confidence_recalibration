"""Aggregate matched rounds using each pose's own fixed initial contact mask."""
import csv
import json
import math
import os
from pathlib import Path
import statistics
import time

HERE=Path(__file__).resolve().parent
ROOT=Path.home()/'bioemu2-issue24'
OUTPUT=ROOT/'cohort25-run'
METRIC='pose_specific'
MASK_DEFINITION="Each pose's own initial 8 Å interface Cα mask, fixed across frames and fitted to its own initial coordinates; mean over frames at 1–70 ns."


def atomic(path,data):
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def wilson(success,n):
    if not n:return None
    z=1.959963984540054;p=success/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return [max(0,center-half),min(1,center+half)]


def pose_score(record):
    """A score depends only on this pose's recorded mask and trajectory."""
    if record['status']=='excluded_no_contact':return None,'excluded_no_contact'
    if record.get('trajectory_status',record['status'])!='complete':return None,'trajectory_failed'
    if record.get('mask_counts',{}).get(METRIC,0)<3:return None,'missing_or_insufficient_mask'
    trace=record.get('irmsd_angstrom',{}).get(METRIC)
    if not isinstance(trace,list) or len(trace)!=71 or not all(math.isfinite(x) for x in trace):return None,'missing_or_invalid_trace'
    if record.get('time_ns')!=list(range(71)):return None,'invalid_time_grid'
    if abs(trace[0])>1e-3:return None,'invalid_initial_fit'
    post=trace[1:];summary={'mean':statistics.fmean(post),'sd':statistics.pstdev(post),'max':max(post),'final':post[-1]}
    saved=record.get('irmsd',{}).get(METRIC)
    if saved is not None and any(not math.isclose(summary[k],saved[k],rel_tol=1e-10,abs_tol=1e-10) for k in ('mean','sd','max')):raise ValueError('Saved pose-specific summary differs from trace')
    return summary,None


def clean_pose(record):
    """Retain raw files on disk and export only the authorized per-pose metric."""
    row={k:v for k,v in record.items() if k not in ('irmsd','irmsd_angstrom','mask_counts')}
    for k in ('irmsd','irmsd_angstrom','mask_counts'):
        row[k]={METRIC:record[k][METRIC]} if METRIC in record.get(k,{}) else {}
    if 'trajectory_status' in row:row['status']=row.pop('trajectory_status')
    row.pop('legacy_barrier_compatibility',None)
    _,reason=pose_score(record);row['pose_specific_invalid_reason']=reason
    return row


def barrier_record(record):
    """Temporary serialization adapter for the already-running supervisor.

    The old in-memory reader expects a fixed metric key. Its value is strictly
    the authorized individual-pose measurement. New reports never read this key.
    An undefined mask is a terminal unscorable record, with trajectory status
    preserved. This adapter is disabled for future fresh supervisors.
    """
    out=clean_pose(record)
    if not (OUTPUT/'legacy-supervisor-compat.json').exists() or out['status']!='complete':return out
    summary,reason=pose_score(out)
    out['legacy_barrier_compatibility']=True
    if summary is None:
        out['trajectory_status']='complete';out['status']='unscorable'
    else:
        out['irmsd']['shared_union']=dict(summary)
    return out


def comparison(round_,group,records,statistic="mean"):
    option=round_[group]
    row={'round_id':round_['round_id'],'group':group,'input_id':option['input_id'],'reference_instance':option['reference_instance'],
         'tokens':option['tokens'],'dockq_gap':option['gap_milli']/1000,
         'acceptable_dockq':option['acceptable']['dockq'],'incorrect_dockq':option['incorrect']['dockq'],
         'acceptable_iptm':option['acceptable']['iptm'],'incorrect_iptm':option['incorrect']['iptm'],
         'score_statistic':statistic,'acceptable_mean_irmsd':None,'incorrect_mean_irmsd':None,'signed_delta':None,'geometry_flagged':None,'comparison':'invalid'}
    if option['incorrect'].get('contact_ca_mask')==[]:
        row['comparison']='excluded_no_contact';row['exclusion_reason']='incorrect_pose_zero_initial_8A_contacts'
        for label,record in records.items():
            row[f'{label}_status']=record.get('trajectory_status',record['status']);row[f'{label}_mask_count']=len(option[label]['contact_ca_mask'])
        return row
    flags=[]
    for label,record in records.items():
        row[f'{label}_status']=record.get('trajectory_status',record['status']);summary,reason=pose_score(record)
        row[f'{label}_invalid_reason']=reason;row[f'{label}_mask_count']=record.get('mask_counts',{}).get(METRIC,0)
        if record.get('physicality_passed') is not None:
            physical=record['physicality_passed'];row[f'{label}_valid_frames']=sum(physical);flags.append(not all(physical))
        row[f'{label}_kernel_variant']=record.get('kernel_variant','default')
        if summary:
            for metric,value in summary.items():row[f'{label}_{metric}_irmsd']=value
    row['geometry_flagged']=any(flags) if flags else None
    if any(row[f'{label}_invalid_reason'] is not None for label in records):return row
    delta=row[f'acceptable_{statistic}_irmsd']-row[f'incorrect_{statistic}_irmsd'];row['signed_delta']=delta
    row['comparison']='tie' if abs(delta)<=1e-6 else 'success' if delta<0 else 'reversal'
    return row


def group_metrics(rows,g):
    planned=[r for r in rows if r['group']==g];excluded=sum(r['comparison']=='excluded_no_contact' for r in planned);vals=[r for r in planned if r['comparison']!='excluded_no_contact'];n=len(vals);counts={k:sum(r['comparison']==k for r in vals) for k in ('success','reversal','tie','invalid')}
    successes=counts['success'];valid_n=successes+counts['reversal'];evaluable=valid_n+counts['tie'];strict=[r for r in vals if r['geometry_flagged'] is False and r['comparison'] in ('success','reversal')]
    strict_s=sum(r['comparison']=='success' for r in strict)
    missing='missing_or_insufficient_mask'
    return {'planned':len(planned),'excluded_no_contact':excluded,'attempted':n,**counts,'evaluable':evaluable,'missing_mask_comparisons':sum(any(r.get(f'{l}_invalid_reason')==missing for l in ('acceptable','incorrect')) for r in vals),
            'missing_mask_poses':sum(r.get(f'{l}_invalid_reason')==missing for r in vals for l in ('acceptable','incorrect')),
            'geometry_flagged':sum(r['geometry_flagged'] is True for r in vals),'geometry_flagged_evaluable':sum(r['geometry_flagged'] is True and r['comparison']!='invalid' for r in vals),
            'success_rate_all':successes/n if n else None,'wilson95_all':wilson(successes,n),
            'success_rate_evaluable':successes/evaluable if evaluable else None,'wilson95_evaluable':wilson(successes,evaluable),
            'success_rate_valid_nontied':successes/valid_n if valid_n else None,'wilson95_valid_nontied':wilson(successes,valid_n),
            'strict_physical_nontied':len(strict),'strict_physical_successes':strict_s,
            'strict_physical_success_rate':strict_s/len(strict) if strict else None,'wilson95_strict':wilson(strict_s,len(strict))}


def first_comparison(statistic="mean"):
    """The original experiment's first replica and own light–antigen mask."""
    source=ROOT/'pilot-results';audit=json.loads((HERE.parent/'bioemu2_pilot/autohmd_audit.json').read_text())
    manifest=json.loads((HERE.parent/'bioemu2_pilot/input_verification.json').read_text());records={}
    try:
        for label,old in [('acceptable','good'),('incorrect','bad')]:
            raw=json.loads((source/f'full-r0-{old}.json').read_text())
            expected=len(audit['poses'][old]['original_interface_contacts']['8.0']['light_antigen_contact_residues'])
            if raw['replica']!=0 or raw['mask_counts']['original_light_antigen']!=expected:raise ValueError('First-replica mask mismatch')
            records[label]={'status':'complete','mask_counts':{METRIC:expected},'irmsd_angstrom':{METRIC:raw['irmsd_angstrom']['original_light_antigen']},'time_ns':raw['time_ns'],'physicality_passed':raw['physicality_passed']}
        scores={label:{'dockq':float(manifest['poses'][old]['scores']['light']['dockq']),'iptm':float(manifest['poses'][old]['scores']['light']['iptm'])} for label,old in [('acceptable','good'),('incorrect','bad')]}
        option={'input_id':manifest['input_id'],'reference_instance':manifest['instance'],'tokens':353,'gap_milli':round((scores['acceptable']['dockq']-scores['incorrect']['dockq'])*1000),**scores}
        result=comparison({'round_id':0,'A':option},'A',records,statistic);result['replica']=0
        return result
    except (OSError,KeyError,ValueError,TypeError) as exc:
        return {'comparison':'invalid','error':str(exc),'round_id':0,'group':'A'}


def collect(manifest,statistic="mean"):
    rows=[];cumulative=[];poses=[];first=first_comparison(statistic);included=first['comparison']!='invalid';initial=[first] if included else []
    for r in manifest['rounds']:
        rid=r['round_id'];paths={(g,l):OUTPUT/'poses'/f'r{rid:02d}-{g}-{l}.json' for g in ('A','B') for l in ('acceptable','incorrect')}
        if not all(p.exists() for p in paths.values()):break
        records={k:json.loads(p.read_text()) for k,p in paths.items()}
        poses.extend(clean_pose(record) for record in records.values())
        for g in ('A','B'):rows.append(comparison(r,g,{l:records[(g,l)] for l in ('acceptable','incorrect')},statistic))
        cumulative.append({'completed_rounds':rid,'A_rescue':group_metrics(rows,'A'),'A_rescue_including_first':group_metrics(initial+rows,'A'),'B_retention':group_metrics(rows,'B')})
    return {'metric':METRIC,'score_statistic':statistic,'mask_definition':MASK_DEFINITION,'completed_rounds':len(cumulative),'total_rounds':len(manifest['rounds']),'round_comparisons':rows,'cumulative':cumulative,'poses':poses,
            'first_comparison':first,'first_comparison_included':included,'A_rescue':group_metrics(rows,'A'),'A_rescue_including_first':group_metrics(initial+rows,'A'),'B_retention':group_metrics(rows,'B')}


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
