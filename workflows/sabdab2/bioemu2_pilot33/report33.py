"""Issue-33-only progress and final reports, with durable idempotent GitHub markers."""
import json
from pathlib import Path
import subprocess as sp
import time
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
from rate33 import report,D

REPO='ebrahimfeghhi/confidence_recalibration'
ISSUE='33'
EAST=ZoneInfo('America/New_York')


def est(timestamp):return datetime.fromtimestamp(timestamp,timezone.utc).astimezone(EAST).strftime('%b %d %I:%M %p %Z')


def read(path):return json.loads(path.read_text())


def post(marker,body):
    tag=f'<!-- issue33-{marker} -->';body=tag+'\n\n'+body
    # Check for the marker before sending, so a process restart or ambiguous response cannot duplicate a report.
    old=sp.check_output(['gh','api',f'repos/{REPO}/issues/{ISSUE}/comments','--paginate','--jq','.[].body'],text=True,timeout=60)
    if tag in old:return
    source=D/'report-body.md';source.write_text(body+'\n');sp.run(['gh','issue','comment',ISSUE,'--repo',REPO,'--body-file',str(source)],check=True,timeout=60)


def progress_body(status):
    remaining=status['eta_seconds'];lat=[]
    for card,v in sorted(status['cards'].items()):
        rate=v['median_seconds_per_pose'];lat.append(f'GPU {card}: {v["tokens"]} tokens, {v["completed_in_group"]}/450, '+(f'{rate:.2f} s/pose' if rate else 'initializing'))
    variant='The validated large-token attention-bias cache is active.' if status.get('optimized_backend_accepted') else 'The original native sampler uses a slower path above 1,024 tokens.'
    return f'### Progress — {est(time.time())}\n\n{status["completed"]:,}/22,500 verified endpoints ({status["completed"]/22500:.1%}), {status["complexes_completed"]}/50 complete complexes.\n\n'+ '\n'.join('- '+x for x in lat)+f'\n\nMeasured size-regime ETA: approximately {remaining/3600:.2f} hours remaining ({est(time.time()+remaining)}). {variant} Both the folding restoration guard and postprocessing queue remain armed.'


def fmt(v,places=4):return 'undefined' if v is None else f'{v:.{places}f}'


def final_body(pub):
    execution=read(D/'execution_summary.json');summary_path=D/'analysis/summary.json';summary=read(summary_path) if summary_path.exists() else None;commit=pub['commit'];url=f'https://github.com/{REPO}/tree/{commit}/workflows/sabdab2/bioemu2_pilot33';state=execution['handoff'];body=f'## Pilot {execution["status"]} — {execution["completed"]:,}/22,500 verified endpoints\n\n[Reproducible code, full frozen manifest, per-input execution counts, compact scores and plots]({url}).\n\n- Weight loads: {execution["worker_weight_loads"]}; trunk misses: {execution["cache_misses"]:,}; hits: {execution["cache_hits"]:,}.\n- Wall time: {execution["elapsed_seconds"]/3600:.2f} h; aggregate throughput: {execution["aggregate_poses_per_hour"]:,.0f} poses/h.\n- Peak aggregate RAM: {execution["peak_account_ram_bytes"]/1e9:.1f} GB; observed CPU cores: {execution["peak_account_cpu_cores"]:.1f}; staged + endpoint + log storage: {execution["disk_bytes"]/1e9:.2f} GB.\n- Per-GPU observed memory (MiB): {execution["peak_card_memory_mib"]}.\n- Noncompleted: {execution["not_completed"]:,}; worker failures: {len(execution["worker_failures"])}.\n- Source/input/pose-specific metadata and full coordinate arrays are stored on Alderaan at `{D}`. Raw coordinates and weights remain off GitHub.\n- Folding restoration verified: {state["restored"]}, new bundle counts {state["restore_progress"]}. The 20-seed stop guard remains in place.\n'
    if execution.get('optimization_validation'):
        v=execution['optimization_validation'];body+=f'\nAuthorized backend switch validation: accepted={v.get("accepted")}; same saved source pose and RNG, RMSD={v.get("anchor_rmsd_angstrom")} Å; previous sampler {v.get("original_sampler_seconds")}s, optimized {v.get("optimized_sampler_seconds")}s. One separate parity endpoint was not counted among the 22,500 cohort endpoints. The controlled worker restart accounts for additional weight loads and cache misses.\n'
    if execution.get('failure'):body+=f'\nFailure: {execution["failure"]}\n'
    if summary:
        geom=summary['geometry'];body+=f'\n### Pose-specific final interface displacement\n\n{geom["undef_masks"]:,} completed endpoints have undefined initial Cα masks; {geom["physicality_flagged"]:,} have HIGH_QUALITY physicality flags (retained in the diagnostic).\n\n| Stratum | Inputs | Mean within-complex iPTM Spearman | Mean negative-displacement Spearman |\n|---|---:|---:|---:|\n'
        for s,v in summary['spearman_distributions'].items():body+=f'| {s} | {v["inputs"]} | {fmt(v["iptm_spearman"]["mean"])} | {fmt(v["negative_displacement_spearman"]["mean"])} |\n'
        body+='\n### Held-out-complex paired change, combined vs shipped iPTM\n\n| Stratum | Δ Spearman | Δ top-1 DockQ | Δ fraction acceptable |\n|---|---:|---:|---:|\n'
        for s,v in summary['paired_comparison'].items():body+=f'| {s} | {fmt(v["spearman"]["paired_delta"]["mean"])} | {fmt(v["top1_dockq"]["paired_delta"]["mean"])} | {fmt(v["top1_acceptable"]["paired_delta"]["mean"])} |\n'
        body+=f'\nEqual complex weights; five deterministic stratified held-out complex folds; both rankings use the same defined-mask candidates. Full paired bootstrap intervals are in `summary.json`. [All 50 scatterplots (PDF)]({url}/all_complex_scatterplots.pdf) and [summary figure]({url}/cohort_summary.png). This is one direct 70 ns endpoint per pose on an enriched Train cohort.\n'
    return body


def main():
    # The initial selection and launch comments were posted interactively. Start with the next 30-minute report.
    last=-1
    while True:
        try:
            if (D/'published.json').exists():
                pub=read(D/'published.json');post('final-'+pub['commit'][:10],final_body(pub));return
            state=read(D/'run/handoff.json')
            if state.get('restored') and state.get('status') in ('completed','failed'):
                marker='folding-restored';post(marker,f'### Folding restored — {est(time.time())}\n\nGPU benchmark status: **{state["status"]}**. Folding restoration verified with new bundle counts {state["restore_progress"]}. CPU-only report generation is running.');
                active=sp.run(['systemctl','--user','is-active','--quiet','bioemu2-native33-postprocess.service'],timeout=10).returncode==0
                if not active and not (D/'published.json').exists():
                    post('postprocess-needs-attention','CPU report service has exited without a publication marker. Folding has already resumed. See the Alderaan postprocess log for the specific error.');return
            else:
                phase1=D/'run/handoff.phase1.json';start=read(phase1).get('benchmark_started_at') if phase1.exists() else state.get('benchmark_started_at')
                if start:
                    interval=int((time.time()-start)//1800)
                    if interval>0 and interval>last:
                        status=report();post(f'progress-{interval:02d}',progress_body(status));last=interval
        except Exception as exc:print(type(exc).__name__,str(exc),flush=True)
        time.sleep(60)

if __name__=='__main__':main()
