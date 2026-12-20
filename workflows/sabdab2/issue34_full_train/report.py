"""Publish the compact feature-extraction and full Train CV report."""
import json
from pathlib import Path
import pandas as pd
from extract import OUT,F,atomic_json
from analyze import MODELS

LABELS={
'iptm':'Shipped iPTM','ridge3':'iPTM + C + R','ridge4':'Four-feature baseline',
'ridge4_all':'+ all-pose mean agreement','ridge4_within':'+ within-seed mean agreement',
'ridge4_both':'+ both agreement means','ridge4_max':'+ maximum agreement',
'ridge4_top10':'+ top-10 mean agreement','ridge4_agreement_sd':'+ agreement SD',
'ridge4_seed_support':'+ other-seed support ≥0.70','ridge4_top10_support':'+ top-10 and seed support',
'ridge4_residues5':'+ interface residues 5 Å','ridge4_contacts10':'+ contact pairs 10 Å',
'ridge4_clashes':'+ atom clashes <2 Å','ridge4_min_distance':'+ minimum interchain distance',
'ridge4_geometry':'+ four extra geometry features','ridge4_seed_mean':'+ seed mean iPTM',
'ridge4_seed_sd':'+ seed iPTM SD','ridge4_seed_confidence':'+ both seed confidence features',
'ridge4_all_agreement_features':'+ all six agreement features','ridge4_all_features':'+ all extra features'}
s=pd.read_csv(OUT/'summary.csv')
c=pd.read_csv(OUT/'paired_changes.csv')
g=pd.read_csv(OUT/'group_metrics.csv')
audit=json.loads((OUT/'coverage_audit.json').read_text())
resources=pd.read_json(OUT/'resources.jsonl',lines=True)
stats=dict(peak_account_cores=float(resources.account_cores.max()),
           min_host_free_cores=float(resources.host_free_cores.min()),
           peak_account_ram_gb=float(resources.account_ram_gb.max()),
           min_host_available_gb=float(resources.host_available_gb.min()))
# Retain checked mapping provenance for upstream rows whose legacy method label is absent.
if 'missing_mapping_method_inputs' not in audit:
    score=pd.read_csv(Path.home()/'bioemu2-issue24/cohort25-private/train15_scores.csv.gz',
                      usecols=['input_id','status','mapping_method'],keep_default_na=False)
    blank=score[(score.status=='scored')&(score.mapping_method=='')]
    inv=json.loads((F/'train_pose15/inventory_train_val.json').read_text())
    audit['missing_mapping_method_inputs']=int(blank.input_id.nunique())
    audit['missing_mapping_method_equivalent_rows']=int(blank.input_id.map(lambda i:bool(inv['inputs'][i]['equivalent_chains'])).sum())
audit['resource_audit']=stats
atomic_json(OUT/'coverage_audit.json',audit)
full=s[(s.scope=='all_450')&(s.population=='all_train')].set_index('method')
outside=s[(s.scope=='all_450')&(s.population=='outside_pilot_groups')].set_index('method')
contact=s[(s.scope=='contacts_gt_zero')&(s.population=='all_train')].set_index('method')
folds=pd.read_csv(OUT/'fold_assignments.csv')
picks=pd.read_csv(OUT/'per_interface_picks.csv.gz',keep_default_na=False,low_memory=False)
assert len(full)==len(MODELS) and len(picks)==6784*len(MODELS)*2
assert not picks.duplicated(['scope','method','input_id','instance','ref_chain1','ref_chain2']).any()
def fmt(x):return f'{float(x)*100:.2f}%'
def table(df,models):
    rows=['| Model | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Top-5 ≥0.23 | Top-10 ≥0.23 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for m in models:
        r=df.loc[m]
        rows.append('| '+ ' | '.join([LABELS[m],f'{r.best_1:.4f}',fmt(r['success_0.23_1']),fmt(r['success_0.49_1']),fmt(r['success_0.80_1']),fmt(r['success_0.23_5']),fmt(r['success_0.23_10'])])+' |')
    return rows
key=['iptm','ridge3','ridge4','ridge4_all','ridge4_within','ridge4_both','ridge4_top10','ridge4_seed_support',
     'ridge4_top10_support','ridge4_seed_confidence','ridge4_all_features']
lines=['# Issue #34: full Train five-fold feature comparison','',
       'All original 2,135 Train inputs, 960,750 poses, 6,784 scored reference interfaces, 3,052,800 pose–interface rows. All 2,135 raw feature cache shards completed. Shipped iPTM reproduced #26 exactly on every interface and all reported top-K metrics. Prior 50-complex C and R reproduced exactly on all 22,500 poses. No Val, Test, later seeds, GPU work or altered folding. See README for feature definitions and cache paths.','',
       '## All Train inputs, all 450 candidates','',*table(full,MODELS),'',
       '**Interpretation.** All-feature Ridge raises acceptable top-1 from 62.58% to 65.56%, with only +0.00263 mean DockQ and a decline at ≥0.49. Within-seed agreement and top-10 agreement achieve similar acceptable gains with somewhat higher mean DockQ. The original four-feature model itself underperforms shipped on top-1. The new seed-support feature does not improve shipped. All results are out-of-fold and no feature model or threshold was tuned.','',
       '## Paired top-1 vs shipped and four-feature baseline','',
       'Raw rescues/losses count reference interfaces. Changes and 95% intervals reflect input/reference/interface weights and merged-group resampling.','',
       '| Model | Baseline | Acceptable change (pp) [95% CI] | Rescues / losses | Mean DockQ change [95% CI] |',
       '|---|---|---:|---:|---:|']
for m in ['ridge4','ridge4_all','ridge4_within','ridge4_both','ridge4_top10','ridge4_seed_support','ridge4_top10_support','ridge4_all_features']:
    for b in (['iptm'] if m=='ridge4' else ['iptm','ridge4']):
        x=c[(c.scope=='all_450')&(c.population=='all_train')&(c.method==m)&(c.baseline==b)].set_index('metric')
        a=x.loc['success_0.23_1'];d=x.loc['best_1']
        lines.append(f'| {LABELS[m]} | {LABELS[b]} | {100*a.change:+.2f} [{100*a.ci_low:+.2f}, {100*a.ci_high:+.2f}] | {int(a.rescues)} / {int(a.losses)} | {d.change:+.4f} [{d.ci_low:+.4f}, {d.ci_high:+.4f}] |')
lines+=['','## Outside all 50 original pilot groups','',
        f'{int(outside.iloc[0].inputs)} inputs, {int(outside.iloc[0].groups)} merged groups. This subset excludes the entire groups containing the pilot inputs, including two unusually large merged groups.','',
        *table(outside,key),'',
        'The all-feature model loses 2.88 percentage points vs shipped on this population, with a merged-group 95% CI of [−4.69, −1.33] pp. Within-seed and top-10 agreement also lose at the acceptable threshold. Equal-group weighting across all Train gives shipped 70.52% and all-feature Ridge 67.51%. The apparent full-Train improvement is not robust across groups.','',
        '## Dominant groups and fold counts','',
        '| Fold | Inputs | Merged groups | Inputs in pilot groups |','|---:|---:|---:|---:|']
for f,part in folds.groupby('fold'):
    lines.append(f'| {f} | {len(part)} | {part.merged_group.nunique()} | {int(part.pilot_group.sum())} |')
lines += ['',
          'Group merged:165,1072 contains 380 inputs. Shipped acceptable top-1 is 24.14%, all-feature Ridge is 57.33%; its contribution to the overall difference is +5.91 pp. Group merged:2,1061 has 837 inputs. Shipped is 69.03%, all-feature Ridge 63.94%, contributing −1.99 pp. Both entire groups are covered by the original pilot-group exclusion. The other 918 inputs combined contribute −0.93 pp.','',
          '## Sensitivity: only C > 0 candidates','',
          'One reference interface has no eligible candidates; it remains in the denominator with zero selected quality.','',
          *table(contact,key),
          '',
          '## Verification and resources','',
          f'- Raw cache: 2,135 verified and complete shards; 3,052,800 rows. Exact source archive and matrix plan checks; zero missing static geometry or iPTM values. {audit["missing_feature_rows"]["all_agreement"]:,} rows have no valid agreement neighbors; {audit["missing_feature_rows"]["within_seed_agreement"]:,} have no valid within-seed neighbors. Missing features receive neutral percentile in fitting.',
          f'- Original pose reference-chain assignment used max-total-native-DockQ equivalent-copy mapping in {audit["mapping_methods"]["max_total_dockq"]:,} rows. The source method label is absent in {audit["mapping_methods"][""]:,} rows spanning {audit["missing_mapping_method_inputs"]} inputs; none come from an input flagged with equivalent chains. Every pose mapping and both scores were checked against the frozen master.',
          f'- Both geometry versions retained: #33-style C/R matched all 22,500 pilot rows, while all-heavy CIF C/R differs on {audit["all_heavy_C_R_differences"]:,} rows from the 50-input pilot due to atom/precision convention. The #33 convention is used in all fits.',
          f'- Peak sampled account usage {stats["peak_account_cores"]:.1f} CPU cores and {stats["peak_account_ram_gb"]:.1f} GB aggregate RAM; minimum host CPU headroom {stats["min_host_free_cores"]:.1f} logical cores and available RAM {stats["min_host_available_gb"]:.1f} GB. Extraction resumed after a process-task cap was increased; all completed shards preserved. Cross-validation took {audit["analysis_seconds"]:.1f}s including load/audit, 42 model/scope evaluations (40 Ridge configurations across both scopes, each fit on five folds) and summaries.',
          '- Synthetic distance, agreement, seed support, missing-value, and tie-breaking checks passed. See CSVs for all metrics, paired comparisons, equal-group sensitivities, per-fold and per-group results.',
          '']
(OUT/'REPORT.md').write_text('\n'.join(lines))
print('\n'.join(lines[:36]))
