"""The maintained SAbDab2 experiment/result catalog."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess as sp
import sys

REPO=Path(sys.argv[1]);ROOT=REPO/'results/sabdab2';REPORTS=ROOT/'issue_reports'
REPORTS.mkdir(parents=True,exist_ok=True)
BASE='https://github.com/ebrahimfeghhi/confidence_recalibration'
def code(branch,path):return f'{BASE}/tree/{branch}/{path}'
def issue(n):return f'{BASE}/issues/{n}'
def report(n,id,title):
    r=json.loads(sp.check_output(['gh','api',f'repos/ebrahimfeghhi/confidence_recalibration/issues/comments/{id}'],text=True))
    path=REPORTS/f'issue{n:02d}-{id}.md'
    body=r['body']
    path.write_text(f'# {title}\n\n[Original result and discussion]({r["html_url"]}) · {r["created_at"]}\n\n'+body+'\n')
    return str(path.relative_to(ROOT))
REPORT_LIST=[
(20,7750006986,'Antigen similarity and transfer'),
(21,7753569395,'Geometry reranker result'),
(22,7780702358,'Physical feature cache and integrity audit'),
(23,7840883304,'AutoHMD matched-pose comparison'),
(24,7845789707,'BioEmu2 matched-pose pilot'),
(25,7865116683,'BioEmu2 balanced cohort final results'),
(26,7855617491,'Train shortlist analysis'),
(27,7859754069,'Contact filter sweep'),
(28,7860083178,'Greedy diversity shortlists'),
(28,7860222337,'Diversity similarity threshold sweep'),
(31,7873633150,'Native BioEmu2 direct endpoint timing'),
(32,7873866711,'Resident native trunk cache benchmark'),
(33,7878696264,'Fifty-cluster BioEmu2 endpoint results'),
(33,7879078014,'Structural displacement metrics controlling iPTM'),
(34,7880254429,'Full Train geometry feature and CV results'),
(34,7880717036,'51-value neighborhood boosted trees'),
(36,7881208424,'100-step residual reranker benchmark'),
(36,7881324355,'Full Train sparse geometry cache'),
(38,7881860998,'Uniform family residual model final result'),
(38,7881991633,'First acceptable rank backfill'),
(39,7883503243,'Partial overnight sweep final result')]
with ThreadPoolExecutor(max_workers=4) as pool:
    report_paths=list(pool.map(lambda x:report(*x),REPORT_LIST))
reports={id:path for (_,id,_),path in zip(REPORT_LIST,report_paths)}
def linkresult(id,label='Report'):return f'[{label}]({reports[id]})'
def branch(b,p,label='Code and result files'):return f'[{label}]({code(b,p)})'
w='workflows/sabdab2/'
rows=[
('Ground-truth iTM, mean/max/median','Completed',17,'[Main report](../../workflows/sabdab2/ground_truth_itm/RESULTS.md)'),
('Antigen similarity versus fine-tuning transfer','Completed',20,linkresult(7750006986)+' · [Figure](antigen_similarity/paired_gains.png)'),
('Geometric seed-aware percentile reranking','Completed',21,linkresult(7753569395)+' · '+branch('results/issue21-geometry-rank','results/issue21-geometry-rank','Scorecard and figures')+' · '+branch('experiment/geometry-pose-ranker',w+'pose_rank','Implementation')),
('Physics features and fallback audit','Cache completed; fit paused',22,linkresult(7780702358)+' · '+branch('experiment/physics-iptm-v1',w+'physics_rank','Code/schema')),
('Pose-to-pose DockQ agreement, Train/Val','Completed',None,branch('analysis/train-val-pose-agreement',w+'pose_agreement','Report and data tables')),
('Train 15 × 30 shortlist scaling','Completed',26,linkresult(7855617491)+' · '+branch('analysis/sabdab2-train-shortlists',w+'train_shortlists')),
('Contact filter / contact-count baseline','Completed',27,linkresult(7859754069)+' · '+branch('analysis/train-contact-filter-sweep',w+'contact_filter_sweep')),
('Greedy diversity and threshold sweep','Completed',28,linkresult(7860083178)+' · '+linkresult(7860222337,'Threshold results')+' · '+branch('analysis/train-diversity-shortlists',w+'diversity_shortlists')),
('Train-only static/structural agreement features','Completed',34,linkresult(7880254429)+' · '+branch('analysis/issue34-full-train',w+'issue34_full_train')),
('50-complex pilot agreement features','Completed',34,branch('analysis/issue34-pilot-agreement',w+'issue34_pilot_agreement')),
('51-value neighborhood HGB ranking','Completed',34,linkresult(7880717036)+' · '+branch('analysis/issue34-neighborhood-51',w+'issue34_neighborhood')),
('Native pose-distance residual 100-step fit','Completed',36,linkresult(7881208424)+' · '+branch('analysis/issue36-pose-distance-pilot',w+'issue36_pose_distance_pilot')),
('Full Train sparse geometry cache','Completed',36,linkresult(7881324355)+' · '+branch('analysis/issue36-full-geometry',w+'issue36_full_geometry')),
('Uniform-family residual model, 50 epochs','Completed',38,linkresult(7881860998)+' · '+linkresult(7881991633,'Rank backfill')+' · '+branch('experiment/issue38-uniform-family',w+'issue38_uniform_family')),
('Residual reranker sweep (96 feasible configurations)','Stopped after 24 complete screens; partial results',39,linkresult(7883503243)+' · '+branch('experiment/issue39-overnight',w+'issue39_overnight','Leaderboard and all completed metrics')),
]
bio=[
('AutoHMD matched acceptable/incorrect comparison','Completed',23,linkresult(7840883304)+' · [Raw metric summary](autohmd/comparison_metrics.json)'),
('BioEmu2 matched-pose pilot','Completed',24,linkresult(7845789707)+' · '+branch('experiment/bioemu2-matched-pose',w+'bioemu2_pilot')),
('Balanced 50-round paired trajectory discrimination','Completed',25,linkresult(7865116683)+' · '+branch('experiment/bioemu2-balanced-cohort',w+'bioemu2_cohort/results','Final results and figures')),
('Native direct BioEmu2 throughput, three inputs','Completed',31,linkresult(7873633150)+' · '+branch('experiment/bioemu2-native-trunk-cache32',w+'bioemu2_native_benchmark')),
('Warm native trunk cache, 90 endpoints','Completed',32,linkresult(7873866711)+' · '+branch('experiment/bioemu2-native-trunk-cache32',w+'bioemu2_native_benchmark')),
('50 clusters × 450 direct endpoints','Completed',33,linkresult(7878696264)+' · '+linkresult(7879078014,'Displacement metrics')+' · '+branch('experiment/bioemu2-native-pilot33',w+'bioemu2_pilot33')),
('Adaptive horizons, sequential trajectories, replica sensitivity','Running; update automatically',40,branch('experiment/issue40-adaptive-bioemu2',w+'issue40_adaptive_bioemu2','Live report, code and final results')),
]
def table(items):
    l=['| Experiment | Status | Issue | Results and implementation |','|---|---|---|---|']
    for title,state,n,refs in items:l.append(f'| {title} | {state} | '+(f'[# {n}]({issue(n)})' if n else '—')+f' | {refs} |')
    return l
lines=['# SAbDab2 Train and Val experiments','',
       'This is the starting point for all experiments on the SAbDab2 v0.3.0 Train and Val split. Original frozen inputs: 2,135 Train and 364 Val (363 scoreable), after identical model inputs were consolidated. Confidence fine-tuning used five seeds × 30 poses, and later pose-ranking analyses used the expanded 15 × 30 bank. Each report retains its exact denominator and aggregation. Official Test was not used for these experiments.',
       '', '## Confidence-head fine-tuning','',
       '[All confidence training runs, checkpoint metrics, losses and figures](confidence_finetuning/README.md) — baseline and full-head PAE, cropping, restricted readouts and transitions, held-out seed, DockQ percentile, LoRA, lower LR, and the half-epoch all-objectives experiment.',
       '', '[Parameter movement audit](confidence_finetuning/weight_movement/README.md) · [Matched crop-context analysis](confidence_finetuning/crop_context/README.md) · [Initial matched uncropped PAE checkpoints](confidence_finetuning/01-pytorch-crop256-pose-readout/matched_pae_check/README.md).',
       '', 'Code snapshots and run specs: '+branch('main',w,'main workflows')+' · '+branch('main',w+'dockq_percentile','DockQ percentile training')+' · '+branch('experiment/triangle-lora',w+'triangle_lora','Triangle LoRA')+' · '+branch('experiment/full-head-adam-lr1e4',w+'triangle_lora','Matched full-head lower-LR recipe')+' · '+branch('experiment/full-head-adam-epochs4',w+'triangle_lora','Queued extension')+' · '+branch('experiment/all-confidence-lr1e4',w+'all_confidence','All confidence losses'),
       '', '## Data, scoring and pose-ranking experiments','',*table(rows),'','## Molecular dynamics and BioEmu2','',*table(bio),'',
       '## Dataset generation and evaluation protocol','',
       '[Dataset preparation and split definitions](../../workflows/sabdab2/README.md) · '+branch('experiment/pose30-train-val',w+'generation/pose_waves','Pose expansion with inline chain-matched DockQ/iPTM')+' · [Corrected pose-mapped crop audit](../../workflows/sabdab2/dockq_percentile/analysis/crop_contact_loss/README.md). Large coordinate and trunk caches stay on Alderaan; the master CSV remains there. This catalog preserves experiment-level quantitative outcomes and reproducible code locations.',
       '', '## Queued or withdrawn work','','The following issue specifications are recorded for completeness. No completed result was located for the proposed runs in this list.',
       '', '| Issue | Status |','|---|---|',
       f'| [#19 Pre/post-cutoff study]({issue(19)}) | Proposed analysis; no completed result located |',
       f'| [#29 Full-bank BioEmu2]({issue(29)}) | On hold; manifest preparation only |',
       f'| [#30 Train redundancy selection]({issue(30)}) | Revised CPU-only selection plan; no complete result located |',
       f'| [#35 Residual experiment]({issue(35)}) | Withdrawn |',
       f'| [#37 Residual training]({issue(37)}) | Withdrawn; superseded by authorized #38 |',
       '', '## Reading the archive','',
       'Completed reports, compact data tables and final figures remain in their dedicated Git branches linked above. Selected final issue reports are additionally mirrored in [issue_reports](issue_reports/) so the results are discoverable directly from main. The confidence fine-tuning directory consolidates previously server-only checkpoint JSONs and training curves. Negative and partial runs are included. No raw megabyte-scale pose predictions or trainable checkpoints are committed here.']
(ROOT/'README.md').write_text('\n'.join(lines)+'\n')
for path,line in [(REPO/'README.md','[SAbDab2 experiment and results catalog](results/sabdab2/README.md)'),(REPO/'results/README.md','[SAbDab2 Train/Val experiments and results](sabdab2/README.md)'),(REPO/'workflows/sabdab2/README.md','[All SAbDab2 Train/Val experiments and results](../../results/sabdab2/README.md)')]:
    txt=path.read_text()
    if line not in txt:
        first=txt.find('\n')
        path.write_text(txt[:first+1]+'\n'+line+'\n'+txt[first+1:])
print('Wrote the central index and',len(REPORT_LIST),'mirrored issue reports.')
