"""Render the findings and the linked case inventories as a local, self-contained HTML report."""
import base64
import html
from pathlib import Path
import pandas as pd
import numpy as np

P=Path(__file__).resolve().parent
def read(file): return pd.read_csv(P/file)
def table(head,rows):
    hdr=''.join('<th>'+html.escape(str(h))+'</th>' for h in head)
    content=''.join('<tr>'+''.join('<td>'+html.escape(str(cell))+'</td>' for cell in row)+'</tr>' for row in rows)
    return '<div class="table"><table><thead><tr>'+hdr+'</tr></thead><tbody>'+content+'</tbody></table></div>'
def rate(x): return f'{100*x:.1f}%'
def num(x): return f'{x:,}'
def p(s): return '<p>'+s+'</p>'
def h(s): return '<h2>'+s+'</h2>'

stats=read('per-interface.csv').groupby('route').sum(numeric_only=True)
char=read('pool-characteristics.csv').set_index('route')
match=read('paired-comparisons.csv').set_index('comparison')
counts=read('by-acceptable-count.csv')
tests=read('feature-summary.csv')
cap=read('clash-test-trials.csv'); proxy=read('other-pose-control.csv').sum(numeric_only=True)
support=read('single-acceptable-seed-support.csv')
seed=read('diffusion-crossing-seeds.csv')
ledger=read('seed-expansion-by-starting-seed.csv')
other=read('other-interface-check.csv').set_index(['route','hit'])
out=[]
out.append('<header><p class="eyebrow">SAbDab2 · DeepRank-Ab · 879 interfaces in 487 structures</p><h1>When a better pose appears, does DeepRank pick it?</h1></header>')
out.append(p('Starting from the same unacceptable pose, DeepRank selected an acceptable pose in <b>30.9%</b> of recoverable one-seed pools and <b>50.0%</b> of recoverable 15-seed pools. Across seeds, nearly the same performance was possible using another pose’s score from each seed.'))
out.append(table(['Outcome','15 poses from one seed','One pose from each of 15 seeds'],[
    ['Previously failed starts that now contain an acceptable pose',*[rate(stats.loc[r,'crossings']/stats.loc[r,'starts_below']) for r in ['diffusion','seeds']]],
    ['DeepRank succeeds, given that crossing',*[rate(stats.loc[r,'hits']/stats.loc[r,'crossings']) for r in ['diffusion','seeds']]],
    ['A random pick succeeds, given that crossing',*[rate(char.loc[r,'chance']) for r in ['diffusion','seeds']]],
    ['Mean acceptable poses per 15',*[f'{char.loc[r,"n_good"]:.2f}' for r in ['diffusion','seeds']]],
    ['Mean DockQ of the acceptable poses¹',*[f'{char.loc[r,"mean_good_q"]:.3f}' for r in ['diffusion','seeds']]],
    ['Mean DockQ of the best available pose',*[f'{char.loc[r,"oracle_q"]:.3f}' for r in ['diffusion','seeds']]]
]))
out.append('<p class="small">¹ Mean within each crossing pool, then averaged across those pools.</p>')
overall=read('overall.csv').set_index(['route','selector'])
out.append(p('Across <b>all</b> draws, including already-acceptable starts, the selected mean DockQ was 0.472 with diffusion scaling and 0.537 with seed scaling. Acceptable top picks occurred in 63.1% and 69.9%, respectively. The corresponding oracle rates were 76.6% and 87.5%. Mean DockQ of a randomly selected candidate was '+f'{overall.loc[("diffusion","Random"),"mean_q"]:.3f} and {overall.loc[("seeds","Random"),"mean_q"]:.3f}'+', respectively.'))
out.append(h('An isolated good pose is hard to recognize on either route'))
out.append(p('When just one of 15 poses was acceptable, DeepRank selected it in <b>10.5%</b> of diffusion pools and <b>10.2%</b> of seed pools. Random selection gives 6.7%. Both routes had a median of two acceptable candidates on misses and six on hits. In 56.5% of diffusion misses, an acceptable pose actually outscored the starting pose, but another unacceptable pose scored higher still.'))
out.append(p('The mistakes could be consequential. Across diffusion misses, the median DockQ advantage of the strongest-scoring acceptable pose over the actual pick was <b>0.295</b>. The strongest acceptable pose typically ranked fifth.'))
png=base64.b64encode((P/'crossings.png').read_bytes()).decode()
out.append('<figure><img alt="Hit rates by matched pools and number of acceptable candidates" src="data:image/png;base64,'+png+'"></figure>')
out.append(p('I compared routes on draws with the <b>same interface and starting pose</b>, requiring both routes to cross, the same number of acceptable candidates, and mean DockQ among those candidates within 0.05. The hit rates were 31.5% and 31.9%. The seed-minus-diffusion gap was +0.4 percentage points, with a structure-bootstrap 95% interval of −3.5 to +4.2 points. This comparison covers 27,382 paired draws on 299 interfaces from 191 structures. These are repeatedly sampled pools. Matching selects a subset and cannot establish the cause of every miss.'))
out.append(table(['Paired comparison','Draw pairs','Diffusion hit','Seed hit'],[
    [s,num(int(match.loc[s,'seed_draws'])),rate(match.loc[s,'diffusion_rate']),rate(match.loc[s,'seed_rate'])] for s in
    ['Both routes cross','Same acceptable count','Same count and similar good DockQ','Also similar bad DockQ','Matched with 2+ acceptable']]))
out.append('<p class="small">The additional negative-pose match requires mean DockQ among unacceptable poses within 0.03. Doubling the positive-pose tolerance to 0.10 gives a +0.8-point route difference.</p>')
out.append(p('For example, two pools qualify if they share their failed starting pose, each contains three acceptable candidates, and those three average 0.45 and 0.47 DockQ. The other 12 poses can differ. Panel B matches only the count, so differences in interface and quality still contribute there. As a weighting check, giving each qualifying interface equal weight led to 44.3% vs 47.9% in the matched subset.'))
out.append(h('Two actual starting poses'))
out.append(table(['Starting interface, seed and sample','15 diffusion poses','15 different seeds'],[
    ['5lwf_AC · 500006 / 3 · start 0.053','1 acceptable (DockQ 0.529), ranked 13th. Pick 0.052.','4 acceptable. DeepRank picked the best, DockQ 0.946.'],
    ['29tj_BG · 400069 / 2 · start 0.169','3 acceptable, mean 0.378. Pick 0.372.','3 acceptable, mean 0.344. Pick 0.163; best-ranked acceptable was sixth.']]))
out.append('<p class="small">These examples illustrate outcomes in both directions. The aggregate comparisons above use every eligible draw.</p>')
out.append(h('DeepRank can recognize a productive seed from a different pose'))
out.append(p('I kept the same 15 candidate poses from 15 seeds and changed only the scores used to choose among them. In the sibling control, the candidate inherited the DeepRank score of a separate regenerated pose from its own seed. The chosen original candidate was still the one graded. I repeated that test for each of the ten regenerated sample indices and averaged the results.'))
out.append(table(['Score used to choose among the same 15 candidates','Acceptable pick'],[
    ['Random choice',rate(proxy.random_hits/proxy.crossings)],['Candidate’s own DeepRank score',rate(proxy.own_hits/proxy.crossings)],
    ['One different pose’s score from its seed',rate(proxy.unseen_single_hits/proxy.crossings)],['Median score of ten other poses from its seed',rate(proxy.unseen_median_hits/proxy.crossings)]]))
out.append(p('A single sibling preserved about 93% of the lift over random. The own-score advantage over one sibling was 1.2 points (structure-bootstrap 95% interval −0.8 to +3.1). That supports a seed-level signal shared by multiple structures generated from that seed. It leaves open which aspects of geometry DeepRank uses to recognize it. The sibling control consumes extra poses and serves as a diagnostic.'))
out.append(p('One check directly addresses exceptional poses. Among cross-seed pools with just one acceptable candidate, when <b>none</b> of the ten regenerated siblings from its seed were acceptable, its selection rate was 6.8% (75 structures). When <b>all ten</b> were acceptable, it was 29.2% (19 structures). The acceptable candidates themselves also differed in quality (mean DockQ 0.405 vs 0.749), so that contrast alone cannot isolate a sibling effect.'))
out.append(h('Do clashes or contact area explain individual decisions?'))
out.append(p('I sampled one qualifying draw per structure, route and hit/miss outcome, choosing an eligible interface uniformly first. I used 992 pools from 331 structures after excluding ambiguous antigen-copy assignments. In each pool I took the highest-scoring acceptable pose and the highest-scoring unacceptable competitor. I swapped features on their shared antibody–antigen atom pairs, then compared the new scores with all 13 untouched candidates. Each feature test started from the original graphs.'))
sw=[]
for v in tests.itertuples(index=False):
    direction='Miss → hit' if not v.initial_hit else 'Hit → miss'
    sw.append([('Diffusion' if v.route=='diffusion' else 'Seeds')+' · '+direction,v.cases,
               f'{v.area_whole_pool_flips} ({rate(v.area_whole_pool_flips/v.cases)})',
               f'{v.vdw_whole_pool_flips} ({rate(v.vdw_whole_pool_flips/v.cases)})',
               f'{v.joint_whole_pool_flips} ({rate(v.joint_whole_pool_flips/v.cases)})'])
out.append(table(['Original outcome','Pools','Swap area','Swap vdW','Swap both'],sw))
out.append(p('In diffusion misses, the acceptable competitor had more severe clashes (count of atom pairs with vdW energy above 10) in 55% of cases and more total contact area in 48%. In diffusion hits, it had more clashes in 32% and more area in 59%. Packing sometimes favored the correct pose. However, median atom-contact overlap between the competitors was just 1.0% in diffusion misses. Many of the contacts implicated in a decision could not be exchanged by identity.'))
out.append(h('A clash test that includes every contact and every candidate'))
out.append(p('I capped repulsive inter-partner van der Waals energies at 10 on every contact in every pose in those 992 pools and rescored the full pool. This tests whether the <em>magnitude</em> of severe clashes drives the choice. Counts and locations of contacts, and each partner’s internal energies, still reach the model. All 13,692 distinct original graph scores were checked against the archive.'))
cc=[]
for (route,hit),g in cap.groupby(['route','hit']):
    f=int((g.capped_hit!=hit).sum())
    cc.append([('Diffusion' if route=='diffusion' else 'Seeds')+' · '+('hit' if hit else 'miss'),len(g),
               f'{f} ({rate(f/len(g))})',rate(g.changed_pose.mean())])
out.append(table(['Original outcome','Pools','Acceptability flipped','Winner identity changed'],cc))
out.append(p('Capping severe clashes rescued 46 of 249 diffusion misses (18.5%) and turned 48 of 233 diffusion hits into misses (20.6%). The winner’s identity changed in roughly half these pools. DeepRank clearly responds to clash energy, but reducing its influence can help or hurt the choice. The original 4w6x result is an example of a sensitive decision, rather than an explanation for most misses.'))
out.append(p('Compare flips within each outcome row. The intervention panel deliberately samples both hits and misses, so its raw mixture does not estimate an overall change in benchmark performance. These graph interventions establish how the frozen network responds to the edit. They do not establish whether a clash is physically incorrect.'))
out.append(h('What this means for top-1 selection'))
out.append(p('Across all starts, extra same-seed poses rescued 4.63 acceptable selections per 100 starts while displacing 3.20 already acceptable selections, for a net gain of 1.43 percentage points. Extra seeds rescued 12.95 and displaced 4.67 per 100, for a net gain of 8.27 points. Seed scaling creates more opportunities and more of those opportunities contain several strong choices. The sibling-score control shows that DeepRank can capitalize on quality shared by a seed even with little information about the particular candidate.'))
out.append(h('Cohort and counting rules'))
out.append(p('I pooled SAbDab2 training and validation, using the existing benchmark with per-pose antigen-copy score corrections. The paired cohort required at least 15 seeds per named interface with all 15 DockQs and DeepRank scores available. Each of 3,000 draws per interface used a random original sample (0–4) from a random seed as its start. The diffusion pool contained samples 0–4 and 100–109 of this seed. The seed pool retained the starting pose and added one original pose from each of 14 distinct other seeds. Both pools have 15 candidates. The seed route uses 15 trunks and includes diffusion variability. Physical draws are shared across interfaces of the same structure where available. Ties select lower seed then lower sample.'))
out.append(p('A crossing starts below 0.23 and ends with at least one DockQ ≥ 0.23. A hit means any qualifying candidate wins. Using strictly greater than 0.23 for the new pose gives 30.8% vs 50.0%. Main rates give every interface the same number of draws before conditioning on a crossing. Uncertainty resamples structures with all their interfaces and draws held together.'))
out.append(p('There were 3,254 distinct qualifying interface–seed groups in the paired cohort (549 interfaces, 329 structures). Exactly 1,355 had an acceptable DeepRank winner (41.6%) when counted once each. The draw-weighted 30.9% answers a different question: a seed with four failing original starts creates more crossing opportunities than a seed with only one. The inventory also lists 404 qualifying interface–seed groups without enough seeds at their interface for the paired comparison. Across-seed crossings occurred on 588 interfaces in 352 structures; the actual 15-seed pool varies with the draw.'))
out.append(p('DeepRank scores a whole antibody against one antigen chain. On misses with a second verified interface graded for the same physical competitors, the rejected acceptable pose also failed that other interface while the selected decoy passed it in 1.3% of cases on either route. The unadjusted route contrast persisted in the 101 eligible interfaces with an unambiguous antigen and a single graded site in the cohort mapping (25.9% vs 48.7%).'))
out.append(h('Case lists and measurements'))
files=[('diffusion-crossing-seeds.csv','Every qualifying diffusion seed, accepted sample IDs and DeepRank winner'),
       ('seed-expansion-suppliers.csv','New seeds supplying acceptable candidates in the 15-seed pools'),
       ('seed-expansion-by-starting-seed.csv','Cross-seed crossings and hits by starting seed'),('per-interface.csv','Per-interface denominators and outcomes'),
       ('paired-comparisons.csv','Matched comparisons and confidence intervals'),('other-pose-control.csv','Different-pose controls by interface'),
       ('feature-summary.csv','Shared-contact tests and geometric summaries'),('clash-test-trials.csv','Full-pool clash intervention and underlying pose IDs'),
       ('crossing-draws.csv.gz','All threshold-crossing draws, strongest acceptable pose and strongest decoy (compressed)')]
out.append('<ul>'+''.join('<li><a href="'+f+'">'+l+'</a></li>' for f,l in files)+'</ul>')
css='''body{margin:0 auto;max-width:820px;padding:36px 26px 65px;color:#162b37;font:16px/1.55 Inter,Arial,sans-serif}header{border-bottom:2px solid #245d78;padding-bottom:8px}h1{font-size:36px;line-height:1.1;margin:8px 0 18px}h2{font-size:22px;line-height:1.25;margin:32px 0 8px}p{margin:10px 0 14px}.eyebrow,.small{font-size:13px;color:#53636c}.table{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:right;border-bottom:1px solid #d4dee1;padding:8px}th{background:#ecf2f5}th:first-child,td:first-child{text-align:left}figure{margin:18px 0}img{width:100%;height:auto}a{color:#165c83}li{margin:4px 0}@media print{body{font-size:11pt;padding:0}h2,table,figure{break-inside:avoid}}'''
page='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>DeepRank and newly acceptable poses</title><style>'+css+'</style><main>'+''.join(out)+'</main></html>'
(P/'report.html').write_text(page)
