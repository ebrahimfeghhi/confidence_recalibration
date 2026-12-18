"""Prospective resource scenarios, anchored to issue #24; no inference or GPU queries."""
import argparse
import json
from pathlib import Path

import numpy as np

ANCHOR_TOKENS=353
ANCHOR_STEP=4.95
ANCHOR_EMBED=3.1
ANCHOR_MSA_MIN=1149
# Approximate values read from the pinned official B200 performance chart.
B200_TOKENS=np.array([128,256,512,1024,2048,4096],float)
B200_SECONDS=np.array([2.4,2.45,2.55,4.35,11.4,43.0],float)


def b200_ratio(n):
    interp=lambda x: float(np.exp(np.interp(np.log(x),np.log(B200_TOKENS),np.log(B200_SECONDS))))
    return interp(n)/interp(ANCHOR_TOKENS)


def profile(p):
    n=p['tokens'];s=n/ANCHOR_TOKENS
    # Local unpaired tokenizer limits rows by the minimum chain depth and max_seqs=4092.
    depth=min(4092,min(x['rows_including_query'] for x in p['msa_unpaired'].values()))
    dr=depth/ANCHOR_MSA_MIN
    central=ANCHOR_STEP*b200_ratio(n)
    low=max(4.4,central*.85)
    high=max(central*1.25,ANCHOR_STEP*(.65+.35*s*s))
    embed=ANCHOR_EMBED*(.25+.45*s**3+.30*s*s*dr)
    # Illustrative total device memory includes ~2.02 GB runtime/holder overhead.
    # Only the anchor is measured; quadratic and MSA terms are scenario assumptions.
    vram_c=2.02+6.16*(.55+.35*s*s+.10*s*dr)
    vram_h=2.02+6.16*(.25+.60*s*s+.15*s*dr)
    host_worker=5.5*(.55+.20*s*s+.25*s*dr)
    values={}
    for k,t,e,io in [('lower',low,.7*embed,5),('central',central,embed,10),('conservative',high,2*embed,20)]:
        values[k]={'step_seconds':t,'trajectory_seconds':70*t+io,'embedding_seconds':e}
    return {'input_id':p['input_id'],'tokens':n,'atoms':p['bioemu_atoms'],'effective_msa_depth_upper':depth,
            'vram_central_gb':vram_c,'vram_conservative_gb':vram_h,'incremental_host_ram_conservative_gb':host_worker,
            'runtime':values}


def estimate(manifest,workspace_bytes,baseline_ram_gb):
    profiles=[];rounds=[]
    for r in manifest['rounds']:
        a,b=(profile(r[g]) for g in ('A','B'))
        for g,p in [('A',a),('B',b)]:p.update(group=g,round_id=r['round_id']);profiles.append(p)
        def costs(s,split):
            pa,pb=a['runtime'][s],b['runtime'][s]
            ra,rb=pa['trajectory_seconds'],pb['trajectory_seconds'];ea,eb=pa['embedding_seconds'],pb['embedding_seconds']
            serial=2*ra+ea+2*rb+eb
            if split=='A':return serial, max(ra+ea,2*rb+eb),serial+ea
            return serial,max(2*ra+ea,rb+eb),serial+eb
        # Split the pair that minimizes central predicted round makespan. The other
        # two trajectories share a GPU and one embedding. Hold the schedule fixed for ranges.
        split=min(('A','B'),key=lambda g:costs('central',g)[1])
        timing={s:dict(zip(('one_gpu_active_seconds','three_gpu_round_seconds','three_gpu_active_seconds'),costs(s,split))) for s in ('lower','central','conservative')}
        host=baseline_ram_gb+(2*a['incremental_host_ram_conservative_gb']+b['incremental_host_ram_conservative_gb'] if split=='A' else a['incremental_host_ram_conservative_gb']+2*b['incremental_host_ram_conservative_gb'])
        rounds.append({'round_id':r['round_id'],'split_pair_across_two_gpus':split,'host_ram_conservative_gb':host,'timing':timing,'A_tokens':a['tokens'],'B_tokens':b['tokens']})
    estimates={}
    for scenario,barrier,model_start in [('lower',5,5),('central',10,8),('conservative',30,15)]:
        one=sum(r['timing'][scenario]['one_gpu_active_seconds'] for r in rounds)
        three=sum(r['timing'][scenario]['three_gpu_round_seconds'] for r in rounds)
        active=sum(r['timing'][scenario]['three_gpu_active_seconds'] for r in rounds)
        onewall=one+len(rounds)*barrier+model_start;threewall=three+len(rounds)*barrier+model_start
        estimates[scenario]={'one_gpu_active_hours':one/3600,'one_gpu_wall_hours':onewall/3600,
                             'three_gpu_active_hours':active/3600,'three_gpu_wall_hours':threewall/3600,
                             'three_gpu_reserved_hours':3*threewall/3600,
                             'three_gpu_folding_downtime_hours':threewall/3600+2/60,
                             'one_gpu_diverted_folding_card_hours':onewall/3600+2/60}
    sizes=np.array([p['tokens'] for p in profiles]);raw=2*71*3*4*sum(p['atoms'] for p in profiles)
    stats={'size_distribution_tokens':dict(zip(('min','q1','median','q3','max'),map(float,np.quantile(sizes,[0,.25,.5,.75,1]))),mean=float(sizes.mean())),
           'count_over_768':int((sizes>768).sum()),'count_over_1024':int((sizes>1024).sum()),
           'count_over_1400':int((sizes>1400).sum()),'trajectories':2*len(profiles),
           'propagated_endpoints':140*len(profiles),'runtime_scenarios':estimates,
           'max_vram_central_gb':max(p['vram_central_gb'] for p in profiles),
           'max_vram_conservative_gb':max(p['vram_conservative_gb'] for p in profiles),
           'vram_risk_over_80_gb':[p for p in profiles if p['vram_conservative_gb']>=80],
           'baseline_account_ram_gb':baseline_ram_gb,
           'max_conservative_host_ram_gb':max(r['host_ram_conservative_gb'] for r in rounds),
           'host_risk_rounds':[r for r in rounds if r['host_ram_conservative_gb']>=190],
           'raw_coordinate_bytes':raw,'proposed_extra_output_cache_log_budget_bytes':raw+1_500_000_000,
           'current_workspace_bytes':workspace_bytes,'projected_workspace_bytes':workspace_bytes+raw+1_500_000_000,
           'one_gpu_folding_other_two_continue':True,'round_profiles':rounds,'complex_profiles':profiles}
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('--workspace-bytes',type=int,required=True);p.add_argument('--baseline-ram-gb',type=float,required=True);a=p.parse_args();print(json.dumps(estimate(json.loads(a.manifest.read_text()),a.workspace_bytes,a.baseline_ram_gb),indent=2))
