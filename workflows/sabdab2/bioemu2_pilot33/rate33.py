"""Status/ETA from durable completions and measured size regimes, with no GPU work."""
import json
from pathlib import Path
import statistics
import time
from datetime import datetime, timezone

D=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/bioemu2-native-pilot33'


def report():
    m=json.loads((D/'manifest.json').read_text());h=json.loads((D/'run/handoff.json').read_text());claims_path=D/'run/resume_claims.json' if (D/'run/handoff.phase1.json').exists() else D/'run/claims.json';claims=json.loads(claims_path.read_text()) if claims_path.exists() else {};actual={};complete={};counts={};warm=[];rates={};details={};validation_path=D/'run/optimization_validation/validation.json';validation=json.loads(validation_path.read_text()) if validation_path.exists() else {};optimized=bool(validation.get('accepted'))
    for g in m['inputs']:
        ident=g['input_id'];out=D/'endpoints'/ident;files=sorted(out.glob('s*-p*.json')) if out.exists() else [];counts[ident]=len(files);marker=out/'complete.json'
        if marker.exists():complete[ident]=json.loads(marker.read_text());actual[ident]=complete[ident]['wall_seconds']/450
        if files:
            samples=[json.loads(f.read_text()) for f in files[-min(30,len(files)):]];warm_rates=[v['native_wall_seconds']+.07 for v in samples if v['cache']=='hit' and (not optimized or v.get('backend')=='large_token_bias_cache' or g['tokens']<=1024)]
            if warm_rates:
                rates[ident]=statistics.median(warm_rates);warm.append((g['tokens'],rates[ident]))
    # The exact native port takes a slower per-layer bias path above 1024 tokens.
    large=[r/(t/1364)**2 for t,r in warm if t>1024];large_constant=statistics.median(large) if large else (validation['optimized_sampler_seconds']+.65 if optimized else 20.0)
    def small_baseline(t):
        if t<=308:return .9
        if t<=590:return .9+(t-308)/(590-308)*.6
        if t<=1024:return 1.5+(t-590)/(1008-590)*1.05
    small=[r/small_baseline(t) for t,r in warm if t<=1024];small_ratio=statistics.median(small) if small else 1.05
    def estimate(g):
        t=g['tokens'];return rates.get(g['input_id'],large_constant*(t/1364)**2 if t>1024 else small_baseline(t)*small_ratio)
    loads={3:0.,4:0.,7:0.};pending=[]
    for g in m['inputs']:
        ident=g['input_id'];n=counts[ident]
        if n==450:continue
        left=(450-n)*estimate(g)+(15 if not n else 0)
        if ident in claims:
            c=claims[ident]['card'];loads[c]+=left;details[str(c)]={'input_id':ident,'tokens':g['tokens'],'completed_in_group':n,'median_seconds_per_pose':rates.get(ident)}
        else:pending.append((g['estimated_seconds'],left,ident))
    for _,left,ident in sorted(pending,reverse=True):loads[min(loads,key=lambda c:(loads[c],c))]+=left
    now=time.time();finished=sum(counts.values());phase1=D/'run/handoff.phase1.json';started=json.loads(phase1.read_text()).get('benchmark_started_at',now) if phase1.exists() else h.get('benchmark_started_at',now);elapsed=now-started;eta=max(loads.values())
    result={'time_utc':datetime.fromtimestamp(now,timezone.utc).isoformat(),'completed':finished,'total':22500,'complexes_completed':len(complete),'elapsed_seconds':elapsed,'eta_seconds':eta,'estimated_finish_utc':datetime.fromtimestamp(now+eta,timezone.utc).isoformat(),'cards':details,'large_rate_1364_tokens_seconds':large_constant,'small_rate_multiplier':small_ratio,'optimized_backend_accepted':optimized,'state':h['status'],'restored':h['restored']}
    path=D/'run/measured_eta.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(path);return result

if __name__=='__main__':print(json.dumps(report(),indent=2))
