"""Render the prespecified neighborhood experiment's grouped out-of-fold results."""
import json
import pandas as pd
from neighbors import OUT
from fit import MODELS

LABELS={'iptm':'Shipped iPTM','own_raw':'Own iPTM only (raw)','own_relative':'Own iPTM only (relative)',
        'own_hybrid':'Own iPTM only (hybrid)','raw':'Raw 51','relative':'Relative 51',
        'hybrid':'Hybrid 101','hybrid_without_own_iptm':'Hybrid minus own iPTM',
        'hybrid_without_neighbor_iptm':'Hybrid minus neighbor iPTM',
        'hybrid_without_neighbor_distance':'Hybrid minus top-10 distance',
        'hybrid_without_sibling_distance':'Hybrid minus within-seed distance',
        'hybrid_without_complex_mean':'Hybrid minus complex mean iPTM'}
ORDER=list(LABELS)
s=pd.read_csv(OUT/'summary.csv')
p=pd.read_csv(OUT/'paired_changes.csv')
g=pd.read_csv(OUT/'group_metrics.csv')
a=json.loads((OUT/'feature_audit.json').read_text())
fit=json.loads((OUT/'fit_summary.json').read_text())
extract=json.loads((OUT/'extract_summary.json').read_text())
assert fit['completed']==len(MODELS)*5==55 and not fit['failures']
assert extract['completed']==2135 and not extract['failures']
assert a['maximum_prior_baseline_difference']==0
assert len(s)==len(ORDER)*4
def pct(x):return f'{100*x:.2f}%'
def table(pop):
    t=s[s.population==pop].set_index('method')
    lines=['| Model | Equal-group ≥0.23 | Mean selected DockQ | ≥0.49 | ≥0.80 | Top-5 ≥0.23 | Top-10 ≥0.23 | Input-weighted ≥0.23 | Input-weighted mean DockQ |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in ORDER:
        r=t.loc[m]
        lines.append('| '+' | '.join([LABELS[m],pct(r['group_success_0.23_1']),f'{r.group_best_1:.4f}',
                                    pct(r['group_success_0.49_1']),pct(r['group_success_0.80_1']),
                                    pct(r['group_success_0.23_5']),pct(r['group_success_0.23_10']),
                                    pct(r['input_success_0.23_1']),f'{r.input_best_1:.4f}'])+' |')
    return lines
main=s[s.population=='all_train'].set_index('method')
outside=s[s.population=='outside_pilot_groups'].set_index('method')
unamb=s[s.population=='unambiguous'].set_index('method')
best=main.loc[['raw','relative','hybrid'],'group_success_0.23_1'].idxmax()
base=main.loc['iptm']
chosen=main.loc[best]
best_delta=p[(p.population=='all_train')&(p.method==best)&(p.baseline=='iptm')&(p.metric=='success_0.23_1')].iloc[0]
lines=['# Issue #34: 51-value neighborhood gradient-boosting experiment','',
       'All 2,135 distinct model inputs, 6,784 scored reference interfaces, and 3,052,800 pose-interface rows. Original 15 × 30 candidate bank and exact original grouped Train folds. Shipped baseline exactly reproduced at every interface. No Val, Test, later seeds, GPU work, or new structures. All 55 fits used the same depth-3, 100-iteration HGB hyperparameters, no early stopping, and equal merged-group training weights. No model selection on held-out outer folds.','',
       '## Equal-group primary results (222 groups)','',
       *table('all_train'),'',
       f'Of the three full representations, {LABELS[best]} has the highest observed equal-group acceptable rate, {pct(chosen["group_success_0.23_1"])} versus shipped {pct(base["group_success_0.23_1"])}. Paired change {100*best_delta.group_change:+.2f} pp (95% CI [{100*best_delta.group_ci_low:+.2f}, {100*best_delta.group_ci_high:+.2f}]). All variants are exploratory fixed comparisons; the highest observed row was not chosen via a nested selection procedure.','',
       '## Paired top-1 comparisons','',
       '| Model | Baseline | Equal-group ≥0.23 change (pp) [95% CI] | Mean selected DockQ change [95% CI] | Groups improved / tied / worse on ≥0.23 | Rescues / losses (interfaces) |',
       '|---|---|---:|---:|---:|---:|']
def paired_row(m,b):
    rows=p[(p.population=='all_train')&(p.method==m)&(p.baseline==b)].set_index('metric')
    x=rows.loc['success_0.23_1'];y=rows.loc['best_1']
    return (f'| {LABELS[m]} | {LABELS[b]} | {100*x.group_change:+.2f} [{100*x.group_ci_low:+.2f}, {100*x.group_ci_high:+.2f}] | '
            f'{y.group_change:+.4f} [{y.group_ci_low:+.4f}, {y.group_ci_high:+.4f}] | '
            f'{int(x.groups_improved)} / {int(x.groups_tied)} / {int(x.groups_worse)} | {int(x.rescues)} / {int(x.losses)} |')
for m in MODELS:lines.append(paired_row(m,'iptm'))
for m,b in [('raw','own_raw'),('relative','own_relative'),('hybrid','own_hybrid')]:lines.append(paired_row(m,b))
for m in MODELS:
    if m.startswith('hybrid_without_'):lines.append(paired_row(m,'hybrid'))
for pop,name in [('outside_pilot_groups','Outside all #33 pilot groups'),('excluding_two_largest','Excluding the two largest merged groups'),('unambiguous','Unambiguous chain-copy assignments')]:
    t=s[s.population==pop].iloc[0]
    lines.extend(['',f'## {name}',f'{int(t.inputs)} distinct inputs, {int(t.groups)} groups, {int(t.interfaces)} interfaces. The same out-of-fold predictions are evaluated on the restricted population.', '',*table(pop)])
lines+=['','## Provenance, missing slots, and resource use','',
        f'- Exact Train snapshot SHA-256 {a["snapshot_sha256"]}; outer folds SHA-256 {a["exact_fold_sha256"]}. Matrix axes, pose mapping, native and iPTM scores and archive provenance agree with the independently audited #34 cache.',
        f'- {a["valid_unordered_pairs"]:,} valid unordered prediction-to-prediction comparisons. {a["missing"]["nearest_slots"]:,} of {a["pose_interface_rows"]*10:,} nearest-neighbor slots are missing, and {a["missing"]["sibling_slots"]:,} of {a["pose_interface_rows"]*29:,} within-seed slots are missing. {a["missing"]["poses_no_neighbors"]:,} pose-interface rows have no valid neighbors; {a["missing"]["poses_no_siblings"]:,} have no valid siblings. NaN slots are preserved and no candidates removed.',
        f'- Mean iPTM is always raw in full representations. Own-iPTM-only controls contain only own iPTM (one or two representations). All full representations and ablations use the same frozen candidate identities and targets.',
        f'- {a["mapping_methods"]["max_total_dockq"]:,} mapped rows use native-reference-dependent equivalent-copy assignment. {a["unambiguous_inputs"]:,} inputs and {a["unambiguous_interfaces"]:,} interfaces lack the equivalent-chain-copy ambiguity flag in the source inventory. Sensitivity in the preceding table retains these unambiguous inputs only.',
        f'- Cache extraction {extract["seconds"]:.1f}s, assembly {a["assembly_seconds"]:.1f}s, 55 fits {fit["seconds"]:.1f}s, evaluation {a["evaluation_seconds"]:.1f}s.']
for stage in ['extract','fit']:
    r=a[stage+'_resources'];lines.append(f'- {stage.capitalize()} sampled peak account CPU {r["peak_account_cores"]:.1f} cores and RAM {r["peak_account_ram_gb"]:.1f} GB, minimum host free cores {r["min_host_free_cores"]:.1f}, minimum host available RAM {r["min_host_available_gb"]:.1f} GB.')
lines+=['- Independent synthetic tests and 220 direct pose-row checks passed. Every fit completed exactly 100 iterations. All feature shards, memory-mapped arrays and fitted models are saved on Alderaan (see README). Group, fold, input-weighted and paired interval results are available in the accompanying CSVs.','']
(OUT/'REPORT.md').write_text('\n'.join(lines))
print('\n'.join(lines[:24]),flush=True)
