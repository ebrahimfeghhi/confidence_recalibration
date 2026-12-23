"""Round-1 follow-up: where did the top-1 loss come from?

CPU only. Reads the frozen round-1 tables, the cached fixed-10 master scores,
the adaptive per-pose scores and the saved per-check probe logs. Writes tables,
a four-panel figure and a receipts JSON. Touches nothing production uses.
"""
import argparse, itertools, json, math, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

F = Path.home() / 'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
D = F / 'training_ready/issue46-adaptive'
MASTER = F / 'train_pose15/sabdab2_train_val_master_global_iptm.csv'
FROZEN = D / 'round1/complete'
OUT = Path.home() / 'confidence_recalibration/results/sabdab2/issue46-adaptive-recycling/round1_followup'

SEEDS = tuple(range(500000, 500005))
SAMPLES = tuple(range(5))
KEY = ['input_id', 'instance', 'ref_chain1', 'ref_chain2']
IDS = ['input_id', 'seed', 'sample_id']
BINS = ('<=0.40', '(0.40,0.80]', '>0.80')
BOOT_SEED = 46
NDRAW = 10000


def read_json(p):
    return json.loads(Path(p).read_text())


# ---------------------------------------------------------------- cohort ----
def cohort():
    sched = pd.read_csv(D / 'round_schedule.csv', keep_default_na=False)
    sched = sched[sched['round'] == 1].copy()
    assert len(sched) == 304 and sched.input_id.nunique() == 304
    assert sched.groupby('split').size().to_dict() == {'train': 222, 'val': 82}
    return sched.reset_index(drop=True)


# ------------------------------------------------- per-pose score tables ----
def pose_table(rows, iptm_col, extra_iptm=None):
    """rows: one row per (input, seed, sample, interface). Returns one row per pose.

    input-level DockQ of a pose = mean over interfaces within a reference
    (`instance`), then mean over references -- the official convention.
    Interfaces whose native reference has no contact carry no DockQ; they are
    absent from the benchmark index and are dropped.  The scored key set is
    verified identical across the two arms by `check_matched_keys`.
    """
    assert not rows.duplicated(IDS + ['instance', 'ref_chain1', 'ref_chain2']).any()
    assert set(rows.status) <= {'scored', 'no_native_contact'}, sorted(set(rows.status))
    cols = [iptm_col] + ([extra_iptm] if extra_iptm else [])
    iptm = rows[IDS + cols].drop_duplicates()
    assert not iptm.duplicated(IDS).any(), 'global iPTM varies within a pose'
    scored = rows[rows.status == 'scored']
    assert scored.groupby(IDS, sort=False).ngroups == len(iptm), 'a pose has no scored interface'
    per_ref = scored.groupby(IDS + ['instance'], sort=False).dockq.mean()
    per_pose = per_ref.groupby(level=IDS, sort=False).mean().rename('dockq_input').reset_index()
    out = per_pose.merge(iptm, on=IDS, validate='one_to_one')
    assert len(out) == rows.input_id.nunique() * 25, (len(out), rows.input_id.nunique())
    assert out.dockq_input.notna().all()
    return out.rename(columns={iptm_col: 'global_iptm'})


def scored_keys(rows):
    """frozenset of scored (instance, chain, chain) per pose, for arm matching."""
    scored = rows[rows.status == 'scored']
    return (scored.groupby(IDS, sort=True)
            .apply(lambda x: frozenset(map(tuple, x[['instance', 'ref_chain1', 'ref_chain2']].to_numpy())),
                   include_groups=False))


def check_matched_keys(fixed_rows, adaptive_rows):
    a, b = scored_keys(fixed_rows), scored_keys(adaptive_rows)
    assert a.index.equals(b.index), 'pose sets differ between arms'
    assert (a == b).all(), 'scored interface sets differ between arms'
    return int(len(a))


def load_fixed10(idents):
    want = set(idents)
    cols = ['split', *KEY, 'seed', 'sample_id', 'dockq', 'global_iptm', 'status']
    parts = []
    for chunk in pd.read_csv(MASTER, usecols=cols, keep_default_na=False, chunksize=200000, low_memory=False):
        chunk = chunk[(chunk.sample_id < 5) & chunk.input_id.isin(want)]
        if len(chunk):
            parts.append(chunk)
    rows = pd.concat(parts, ignore_index=True)
    rows['dockq'] = pd.to_numeric(rows.dockq, errors='raise')
    rows['global_iptm'] = pd.to_numeric(rows.global_iptm, errors='raise')
    assert rows.input_id.nunique() == len(want)
    assert set(rows.seed) == set(SEEDS) and set(rows.sample_id) == set(SAMPLES)
    return pose_table(rows, 'global_iptm'), rows


def load_adaptive(idents):
    parts = []
    for ident in idents:
        for seed in SEEDS:
            folder = D / 'scores' / f'{ident}-s{seed}'
            assert (folder / 'complete.json').exists(), f'missing adaptive score {folder}'
            frame = pd.read_csv(folder / 'interface_scores.csv', keep_default_na=False)
            assert (frame['round'] == 1).all() and (frame.seed == seed).all()
            parts.append(frame)
    rows = pd.concat(parts, ignore_index=True)
    rows['dockq'] = pd.to_numeric(rows.dockq, errors='raise')
    rows['global_iptm'] = pd.to_numeric(rows.global_iptm, errors='raise')
    rows['global_iptm_raw'] = pd.to_numeric(rows.global_iptm_raw, errors='raise')
    # the stored four-decimal score is exactly the rounded raw score
    assert np.allclose(rows.global_iptm, rows.global_iptm_raw.round(4), rtol=0, atol=0)
    return pose_table(rows, 'global_iptm', 'global_iptm_raw'), rows


def pick(frame, keys):
    """Official rule: highest global iPTM, ties broken by seed then sample_id."""
    order = frame.sort_values(['global_iptm', 'seed', 'sample_id'],
                              ascending=[False, True, True], kind='stable')
    return order.groupby(keys, sort=False).head(1)


# ------------------------------------------------------------- bootstrap ----
SPARSE_INPUTS = 20


def cluster_bootstrap(values, inputs, universe, draws):
    """Mean of `values` under resampling whole inputs (with all their seeds)."""
    values = np.asarray(values, dtype=float)
    assert len(values) == len(inputs) and np.isfinite(values).all()
    pos = {ident: i for i, ident in enumerate(universe)}
    idx = np.fromiter((pos[i] for i in inputs), dtype=np.int64, count=len(inputs))
    sums = np.bincount(idx, weights=values, minlength=len(universe))
    counts = np.bincount(idx, minlength=len(universe)).astype(float)
    num = sums[draws].sum(axis=1)
    den = counts[draws].sum(axis=1)
    keep = den > 0
    assert keep.any()
    means = num[keep] / den[keep]
    return float(np.quantile(means, .025)), float(np.quantile(means, .975)), int(keep.sum())


def summarize(frame, universe, draws, cols):
    n_inputs = frame.input_id.nunique()
    row = {'seeds': len(frame), 'inputs': n_inputs, 'sparse': n_inputs < SPARSE_INPUTS}
    for col in cols:
        if not len(frame):
            row[f'{col}_mean'] = row[f'{col}_lo'] = row[f'{col}_hi'] = float('nan')
            row['bootstrap_draws_used'] = 0
            continue
        row[f'{col}_mean'] = float(frame[col].mean())
        lo, hi, used = cluster_bootstrap(frame[col], frame.input_id, universe, draws)
        row[f'{col}_lo'], row[f'{col}_hi'] = lo, hi
        row['bootstrap_draws_used'] = used
    return row


# ----------------------------------------------------------------- probes ----
def load_probes(idents):
    """Saved per-check probe receipts: pass_no, 20-step probe agreement, and the
    patience bookkeeping the policy actually used."""
    rows = []
    missing = []
    for ident in idents:
        for seed in SEEDS:
            path = D / 'final' / f'{ident}-s{seed}' / 'probes.json'
            if not path.exists():
                missing.append(f'{ident}-s{seed}')
                continue
            for h in read_json(path):
                rows.append(dict(input_id=ident, seed=seed, pass_no=int(h['pass_no']),
                                 probe_agreement=float(h['agreement']),
                                 qualifying_best=float(h['qualifying_best']),
                                 misses=int(h['misses']),
                                 probe_stop_reason=h['stop_reason']))
    frame = pd.DataFrame(rows)
    assert not frame.duplicated(['input_id', 'seed', 'pass_no']).any()
    return frame, missing


# ------------------------------------------------------------ assembly ----
def build(sched):
    idents = sched.input_id.tolist()
    depths = pd.read_csv(FROZEN / 'round1_depths.csv', keep_default_na=False)
    agree = pd.read_csv(FROZEN / 'round1_agreement_per_seed.csv', keep_default_na=False)
    official = pd.read_csv(FROZEN / 'round1_per_input.csv', keep_default_na=False)
    summary = pd.read_csv(FROZEN / 'round1_summary.csv', keep_default_na=False)
    assert len(depths) == 1520 and len(agree) == 1520 and len(official) == 304

    fixed, fixed_rows = load_fixed10(idents)
    adapt, adapt_rows = load_adaptive(idents)
    matched_poses = check_matched_keys(fixed_rows, adapt_rows)
    probes, missing_probes = load_probes(idents)

    # --- per-seed quantities: within-seed selection among that seed's 5 poses
    seed_rows = []
    for arm, table in (('fixed10', fixed), ('adaptive', adapt)):
        sel = pick(table, ['input_id', 'seed'])[IDS + ['dockq_input', 'global_iptm']]
        sel = sel.rename(columns={'dockq_input': f'{arm}_sel_dockq',
                                  'sample_id': f'{arm}_sel_sample',
                                  'global_iptm': f'{arm}_sel_iptm'})
        orc = (table.groupby(['input_id', 'seed'], sort=False).dockq_input.max()
               .rename(f'{arm}_oracle_dockq').reset_index())
        seed_rows.append(sel.merge(orc, on=['input_id', 'seed'], validate='one_to_one'))
    seeds = seed_rows[0].merge(seed_rows[1], on=['input_id', 'seed'], validate='one_to_one')
    assert len(seeds) == 1520

    seeds = (seeds
             .merge(depths[['input_id', 'split', 'cluster', 'seed', 'passes', 'stop_reason']],
                    on=['input_id', 'seed'], validate='one_to_one')
             .merge(agree[['input_id', 'seed', 'fixed10_agreement', 'adaptive_agreement']],
                    on=['input_id', 'seed'], validate='one_to_one'))
    assert len(seeds) == 1520

    # probe-derived columns, all observation-only
    wide = probes.pivot(index=['input_id', 'seed'], columns='pass_no', values='probe_agreement')
    last = probes.sort_values('pass_no').groupby(['input_id', 'seed']).tail(1)
    seeds = (seeds
             .merge(wide[2].rename('probe_pass2').reset_index(), on=['input_id', 'seed'], how='left')
             .merge(wide[10].rename('probe_pass10').reset_index() if 10 in wide.columns
                    else pd.DataFrame(columns=['input_id', 'seed', 'probe_pass10']),
                    on=['input_id', 'seed'], how='left')
             .merge(last[['input_id', 'seed', 'pass_no', 'probe_agreement', 'misses']]
                    .rename(columns={'pass_no': 'last_probe_pass',
                                     'probe_agreement': 'probe_last',
                                     'misses': 'final_misses'}),
                    on=['input_id', 'seed'], how='left'))
    assert len(seeds) == 1520

    seeds['last_probe_at_stop'] = seeds.last_probe_pass == seeds.passes
    seeds['d_agreement'] = seeds.adaptive_agreement - seeds.fixed10_agreement
    seeds['d_sel_dockq'] = seeds.adaptive_sel_dockq - seeds.fixed10_sel_dockq
    seeds['d_oracle_dockq'] = seeds.adaptive_oracle_dockq - seeds.fixed10_oracle_dockq
    seeds['start_bin'] = pd.cut(seeds.probe_pass2, [-0.001, .40, .80, 1.001], labels=list(BINS))
    seeds['exact10'] = seeds.passes == 10

    # --- per-input 25-pose winners and oracle
    inputs = []
    for arm, table in (('fixed10', fixed), ('adaptive', adapt)):
        win = pick(table, ['input_id'])[IDS + ['dockq_input', 'global_iptm']]
        win = win.rename(columns={'seed': f'{arm}_win_seed', 'sample_id': f'{arm}_win_sample',
                                  'dockq_input': f'{arm}_top1_dockq', 'global_iptm': f'{arm}_win_iptm'})
        orc = (table.groupby('input_id', sort=False).dockq_input.max()
               .rename(f'{arm}_oracle25').reset_index())
        inputs.append(win.merge(orc, on='input_id', validate='one_to_one'))
    inputs = inputs[0].merge(inputs[1], on='input_id', validate='one_to_one')
    inputs = inputs.merge(sched[['input_id', 'split', 'merged_group']], on='input_id', validate='one_to_one')
    inputs['d_top1'] = inputs.adaptive_top1_dockq - inputs.fixed10_top1_dockq
    inputs['d_oracle25'] = inputs.adaptive_oracle25 - inputs.fixed10_oracle25
    inputs['winner_changed'] = ((inputs.fixed10_win_seed != inputs.adaptive_win_seed) |
                                (inputs.fixed10_win_sample != inputs.adaptive_win_sample))
    assert len(inputs) == 304
    return seeds, inputs, official, summary, probes, missing_probes, matched_poses


# ----------------------------------------------------------- questions ----
DELTAS = ['d_agreement', 'd_sel_dockq', 'd_oracle_dockq']


def q1_committed(seeds, universe, draws):
    """Agreement-triggered stops before pass 10, by the depth they stopped at."""
    sub = seeds[(seeds.stop_reason == 'agreement') & (seeds.passes < 10)]
    rows = []
    for depth in (2, 4, 6, 8):
        g = sub[sub.passes == depth]
        row = dict(group=f'stopped at {depth}', **summarize(g, universe, draws, DELTAS))
        if len(g):
            row.update(mean_probe_last=float(g.probe_last.mean()),
                       mean_adaptive_final_agreement=float(g.adaptive_agreement.mean()),
                       probe_minus_final=float((g.probe_last - g.adaptive_agreement).mean()),
                       frac_final_above_080=float((g.adaptive_agreement > .80).mean()),
                       frac_agreement_worse=float((g.d_agreement < 0).mean()),
                       frac_dockq_worse=float((g.d_sel_dockq < 0).mean()))
        rows.append(row)
    rows.append(dict(group='all agreement stops < 10', **summarize(sub, universe, draws, DELTAS),
                     mean_probe_last=float(sub.probe_last.mean()),
                     mean_adaptive_final_agreement=float(sub.adaptive_agreement.mean()),
                     probe_minus_final=float((sub.probe_last - sub.adaptive_agreement).mean()),
                     frac_final_above_080=float((sub.adaptive_agreement > .80).mean()),
                     frac_agreement_worse=float((sub.d_agreement < 0).mean()),
                     frac_dockq_worse=float((sub.d_sel_dockq < 0).mean())))
    return pd.DataFrame(rows), sub


def q2_diffuse(seeds, universe, draws):
    """Seeds that ran past pass 10, plus where the initially diffuse seeds went."""
    beyond = seeds[seeds.passes > 10]
    low = seeds[seeds.start_bin == BINS[0]]
    rows = []
    for depth in sorted(beyond.passes.unique()):
        g = beyond[beyond.passes == depth]
        rows.append(dict(group=f'stopped at {depth}', subset='all',
                         **summarize(g, universe, draws, DELTAS),
                         mean_probe_pass10=float(g.probe_pass10.mean()) if g.probe_pass10.notna().any() else float('nan'),
                         probe_pass10_observed=int(g.probe_pass10.notna().sum())))
        gl = g[g.start_bin == BINS[0]]
        rows.append(dict(group=f'stopped at {depth}', subset='initially <=0.40',
                         **summarize(gl, universe, draws, DELTAS),
                         mean_probe_pass10=float(gl.probe_pass10.mean()) if gl.probe_pass10.notna().any() else float('nan'),
                         probe_pass10_observed=int(gl.probe_pass10.notna().sum())))
    for label, g in (('all > 10', beyond), ('all > 10, initially <=0.40', beyond[beyond.start_bin == BINS[0]]),
                     ('exact 10 (consistency check)', seeds[seeds.passes == 10])):
        rows.append(dict(group=label, subset='-', **summarize(g, universe, draws, DELTAS),
                         mean_probe_pass10=float(g.probe_pass10.mean()) if g.probe_pass10.notna().any() else float('nan'),
                         probe_pass10_observed=int(g.probe_pass10.notna().sum())))
    where = dict(initially_low_seeds=int(len(low)),
                 stopped_before_10=int((low.passes < 10).sum()),
                 stopped_at_10=int((low.passes == 10).sum()),
                 stopped_after_10=int((low.passes > 10).sum()))
    return pd.DataFrame(rows), where, beyond


def q3_patience(seeds, universe, draws):
    """Patience stops at 6 and 8 against the same seed's cached fixed-10 poses."""
    rows = []
    for depth in (6, 8):
        g = seeds[(seeds.stop_reason == 'patience') & (seeds.passes == depth)]
        rows.append(dict(group=f'patience stop at {depth}', **summarize(g, universe, draws, DELTAS),
                         fixed10_agreement_higher=float((g.d_agreement < 0).mean()),
                         fixed10_sel_dockq_higher=float((g.d_sel_dockq < 0).mean()),
                         fixed10_higher_both=float(((g.d_agreement < 0) & (g.d_sel_dockq < 0)).mean()),
                         fixed10_oracle_higher=float((g.d_oracle_dockq < 0).mean()),
                         mean_probe_last=float(g.probe_last.mean()),
                         probe_minus_final=float((g.probe_last - g.adaptive_agreement).mean())))
    g = seeds[(seeds.stop_reason == 'patience') & seeds.passes.isin((6, 8))]
    rows.append(dict(group='patience stops at 6 or 8', **summarize(g, universe, draws, DELTAS),
                     fixed10_agreement_higher=float((g.d_agreement < 0).mean()),
                     fixed10_sel_dockq_higher=float((g.d_sel_dockq < 0).mean()),
                     fixed10_higher_both=float(((g.d_agreement < 0) & (g.d_sel_dockq < 0)).mean()),
                     fixed10_oracle_higher=float((g.d_oracle_dockq < 0).mean()),
                     mean_probe_last=float(g.probe_last.mean()),
                     probe_minus_final=float((g.probe_last - g.adaptive_agreement).mean())))
    return pd.DataFrame(rows), g


def q4_translation(seeds, universe, draws):
    from scipy.stats import spearmanr
    rows = []
    for label, g in (('all seeds', seeds),
                     ('excluding exact-10 stops', seeds[~seeds.exact10]),
                     ('exact-10 stops only', seeds[seeds.exact10])):
        gain = g[g.d_agreement > 0]
        for target, oracle in (('d_sel_dockq', False), ('d_oracle_dockq', True)):
            rho, pval = spearmanr(g.d_agreement, g[target])
            rows.append(dict(group=label, target=target, seeds=len(g), inputs=g.input_id.nunique(),
                             spearman_rho=float(rho), spearman_p=float(pval),
                             seeds_gaining_agreement=int(len(gain)),
                             frac_dockq_higher_among_gainers=float((gain[target] > 0).mean()) if len(gain) else float('nan'),
                             frac_dockq_lower_among_gainers=float((gain[target] < 0).mean()) if len(gain) else float('nan'),
                             frac_dockq_equal_among_gainers=float((gain[target] == 0).mean()) if len(gain) else float('nan'),
                             mean_dockq_change_among_gainers=float(gain[target].mean()) if len(gain) else float('nan')))
    return pd.DataFrame(rows)


# --------------------------------------------- back to the top-1 outcome ----
def contribution(inputs, seeds, draws):
    """Group the 304 inputs by the adaptive stop reason and depth of the seed that
    won under fixed 10.  Descriptive only: other seeds can also move the winner."""
    key = seeds.set_index(['input_id', 'seed'])[['passes', 'stop_reason']]
    joined = inputs.join(key, on=['input_id', 'fixed10_win_seed'])
    assert joined.passes.notna().all()
    joined = joined.rename(columns={'passes': 'win_seed_passes', 'stop_reason': 'win_seed_stop_reason'})
    joined['win_seed_bucket'] = np.where(joined.win_seed_passes < 10, 'below 10',
                                 np.where(joined.win_seed_passes == 10, 'at 10', 'above 10'))
    universe = inputs.input_id.tolist()
    total = len(inputs)
    rows = []

    def add(label, g):
        row = dict(group=label, inputs=len(g),
                   mean_d_top1=float(g.d_top1.mean()) if len(g) else float('nan'),
                   contribution_to_pooled=float(g.d_top1.sum() / total),
                   frac_winner_changed=float(g.winner_changed.mean()) if len(g) else float('nan'),
                   mean_d_oracle25=float(g.d_oracle25.mean()) if len(g) else float('nan'),
                   sparse=len(g) < SPARSE_INPUTS)
        if len(g):
            lo, hi, used = cluster_bootstrap(g.d_top1, g.input_id, universe, draws)
            row['d_top1_lo'], row['d_top1_hi'] = lo, hi
            row['bootstrap_draws_used'] = used
        else:
            row['d_top1_lo'] = row['d_top1_hi'] = float('nan')
        rows.append(row)

    for reason in ('agreement', 'patience', 'cap'):
        for bucket in ('below 10', 'at 10', 'above 10'):
            g = joined[(joined.win_seed_stop_reason == reason) & (joined.win_seed_bucket == bucket)]
            if len(g):
                add(f'{reason} / {bucket}', g)
    for depth in sorted(joined.win_seed_passes.unique()):
        add(f'winning seed depth {int(depth)}', joined[joined.win_seed_passes == depth])
    add('all 304 inputs', joined)
    frame = pd.DataFrame(rows)
    checked = frame[frame.group.str.startswith('winning seed depth')].contribution_to_pooled.sum()
    assert math.isclose(checked, float(joined.d_top1.mean()), rel_tol=0, abs_tol=1e-12)
    return frame, joined


def sensitivity(fixed, adapt, inputs, draws):
    """Repeat 25-pose selection with both arms' iPTM rounded to two decimals.

    The adaptive arm is rounded from `global_iptm_raw`, not from the stored
    four-decimal score: rounding twice (raw -> 4dp -> 2dp) disagrees with a
    genuine two-decimal pipeline on 38 of 7,600 poses.
    """
    out = {}
    tables = {}
    for arm, table, source in (('fixed10', fixed, 'global_iptm'),
                               ('adaptive', adapt, 'global_iptm_raw')):
        t = table.copy()
        t['global_iptm'] = t[source].round(2)
        tables[arm] = (pick(t, ['input_id'])[IDS + ['dockq_input']]
                       .rename(columns={'dockq_input': f'{arm}_top1_dockq',
                                        'seed': f'{arm}_win_seed', 'sample_id': f'{arm}_win_sample'}))
    merged = tables['fixed10'].merge(tables['adaptive'], on='input_id', validate='one_to_one')
    assert len(merged) == 304
    merged['d_top1'] = merged.adaptive_top1_dockq - merged.fixed10_top1_dockq
    ref = inputs[['input_id', 'adaptive_win_seed', 'adaptive_win_sample', 'fixed10_win_seed', 'fixed10_win_sample']]
    merged = merged.merge(ref, on='input_id', suffixes=('', '_official'), validate='one_to_one')
    lo, hi, _ = cluster_bootstrap(merged.d_top1, merged.input_id, inputs.input_id.tolist(), draws)
    moved = ((merged.adaptive_win_seed != merged.adaptive_win_seed_official) |
             (merged.adaptive_win_sample != merged.adaptive_win_sample_official))
    kept = ((merged.fixed10_win_seed == merged.fixed10_win_seed_official) &
            (merged.fixed10_win_sample == merged.fixed10_win_sample_official))
    out.update(two_decimal_fixed10=float(merged.fixed10_top1_dockq.mean()),
               two_decimal_adaptive=float(merged.adaptive_top1_dockq.mean()),
               two_decimal_paired_change=float(merged.d_top1.mean()),
               two_decimal_ci_low=lo, two_decimal_ci_high=hi,
               official_paired_change=float(inputs.d_top1.mean()),
               adaptive_winner_moved_by_rounding=float(moved.mean()),
               fixed10_winner_unchanged_by_rounding=float(kept.mean()))
    return out, merged


# ------------------------------------------------------------- figure ----
DARK = '#3B2E5A'
LIGHT = '#8FC2E3'
GREY = '#8A8F98'
REASON_COLOR = {'agreement': DARK, 'patience': LIGHT, 'cap': GREY}


def paired_bars(ax, frame, labels, title, ylabel):
    x = np.arange(len(frame))
    for off, col, color, name in ((-.19, 'd_agreement', DARK, 'Δ final agreement'),
                                  (+.19, 'd_sel_dockq', LIGHT, 'Δ selected DockQ')):
        vals = frame[f'{col}_mean'].to_numpy(dtype=float)
        lo = np.maximum(vals - frame[f'{col}_lo'].to_numpy(dtype=float), 0)
        hi = np.maximum(frame[f'{col}_hi'].to_numpy(dtype=float) - vals, 0)
        ax.bar(x + off, vals, .38, color=color, label=name,
               yerr=np.vstack([lo, hi]), error_kw=dict(ecolor='#444444', lw=.9, capsize=2.5))
    ax.axhline(0, color='#333333', lw=.9)
    ax.set(xticks=x, xticklabels=labels, title=title, ylabel=ylabel)
    ax.legend(frameon=False, fontsize=8, loc='lower left')


def render(q1, q2, seeds, probes, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), layout='constrained')
    a, b, c, d = axes.ravel()

    # a -- committed seeds that stopped early on the agreement gate
    f1 = q1[q1.group.str.startswith('stopped at')]
    paired_bars(a, f1, [f"{g.split()[-1]}\nn={n}" for g, n in zip(f1.group, f1.seeds)],
                'a  Agreement-gate stops before pass 10', 'Adaptive − fixed 10')
    a.set_xlabel('Stop depth (trunk passes)')

    # b -- seeds that ran past pass 10
    f2 = q2[(q2.subset == 'all') & q2.group.str.startswith('stopped at')]
    paired_bars(b, f2, [f"{g.split()[-1]}\nn={n}" for g, n in zip(f2.group, f2.seeds)],
                'b  Seeds that ran past pass 10', 'Adaptive − fixed 10')
    b.set_xlabel('Stop depth (trunk passes)')
    low = q2[(q2.subset == 'initially <=0.40') & q2.group.str.startswith('stopped at')]
    b.plot(np.arange(len(low)) + .19, low.d_sel_dockq_mean.to_numpy(dtype=float), 'D',
           ms=5, color=DARK, mfc='none', mew=1.4, label='initially ≤0.40 subset')
    b.legend(frameon=False, fontsize=8, loc='lower left')

    # c -- observed probe histories for the patience stops at 6 and 8
    hist = seeds.loc[(seeds.stop_reason == 'patience') & seeds.passes.isin((6, 8)),
                     ['input_id', 'seed', 'passes']]
    merged = probes.merge(hist, on=['input_id', 'seed'], validate='many_to_one')
    for depth, style, color, dy in ((6, '-o', DARK, 9), (8, '-s', LIGHT, -15)):
        g = merged[merged.passes == depth]
        stat = g.groupby('pass_no').probe_agreement.agg(['mean', 'size'])
        assert stat.index.tolist() == list(range(2, depth + 1, 2)), stat.index.tolist()
        c.plot(stat.index, stat['mean'], style, color=color, lw=1.8, ms=6,
               label=f'patience stop at {depth} (n={int(stat["size"].iloc[0])} seeds)')
        for pno, row in stat.iterrows():
            c.annotate(f'{row["mean"]:.2f}', (pno, row['mean']), textcoords='offset points',
                       xytext=(0, dy), ha='center', fontsize=7.5, color=color)
    c.axhline(.80, color=GREY, ls='--', lw=1.2)
    c.annotate('agreement gate 0.80', (2.1, .805), fontsize=8, color=GREY, va='bottom')
    c.set(xticks=[2, 4, 6, 8], xlabel='Probe pass', ylabel='Mean 20-step probe agreement',
          title='c  Observed probe histories, patience stops', ylim=(0, 1))
    c.legend(frameon=False, fontsize=8, loc='lower right')

    # d -- does gaining agreement buy DockQ?
    for reason in ('patience', 'agreement', 'cap'):
        g = seeds[seeds.stop_reason == reason]
        d.scatter(g.d_agreement, g.d_sel_dockq, s=15, alpha=.5, edgecolors='none',
                  c=REASON_COLOR[reason], label=f'{reason} (n={len(g)})', rasterized=True)
    d.axhline(0, color='#333333', lw=.9)
    d.axvline(0, color='#333333', lw=.9)
    d.set(xlabel='Δ final 200-step agreement', ylabel='Δ within-seed selected DockQ',
          title='d  Agreement change vs DockQ change')
    d.legend(frameon=False, fontsize=8, loc='lower right')

    for ax in axes.ravel():
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#ebebeb', lw=.65)
        ax.set_axisbelow(True)
    fig.suptitle('Issue 46 round-1 follow-up · 304 clusters · 1,520 seeds · paired, adaptive − fixed 10',
                 fontweight='bold', fontsize=14)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


# --------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    sched = cohort()
    seeds, inputs, official, summary, probes, missing_probes, matched = build(sched)

    pooled = summary[summary.split == 'pooled'].iloc[0]
    checks = dict(
        inputs=int(len(inputs)), seeds=int(len(seeds)), matched_poses_per_arm=int(matched),
        missing_probe_logs=missing_probes,
        probe_checks=int(len(probes)),
        official_fixed10_top1=float(pooled.fixed10_mean_top1_dockq),
        official_adaptive_top1=float(pooled.adaptive_mean_top1_dockq),
        reproduced_fixed10_top1=float(inputs.fixed10_top1_dockq.mean()),
        reproduced_adaptive_top1=float(inputs.adaptive_top1_dockq.mean()),
        official_fixed10_agreement=float(pooled.fixed10_agreement),
        official_adaptive_agreement=float(pooled.adaptive_agreement),
        reproduced_fixed10_agreement=float(seeds.groupby('input_id').fixed10_agreement.mean().mean()),
        reproduced_adaptive_agreement=float(seeds.groupby('input_id').adaptive_agreement.mean().mean()),
        adaptive_winner_matches_official=float((inputs.merge(
            official[['input_id', 'adaptive_selected_seed', 'adaptive_selected_sample']], on='input_id')
            .pipe(lambda m: (m.adaptive_win_seed == m.adaptive_selected_seed) &
                            (m.adaptive_win_sample == m.adaptive_selected_sample))).mean()),
        per_input_top1_max_abs_error=float(inputs.merge(
            official[['input_id', 'fixed10_mean_top1_dockq', 'adaptive_mean_top1_dockq']], on='input_id')
            .pipe(lambda m: pd.concat([(m.fixed10_top1_dockq - m.fixed10_mean_top1_dockq).abs(),
                                       (m.adaptive_top1_dockq - m.adaptive_mean_top1_dockq).abs()])).max()),
        baseline_iptm_decimals=2, adaptive_iptm_decimals=4,
    )
    for name in ('fixed10_top1', 'adaptive_top1', 'fixed10_agreement', 'adaptive_agreement'):
        assert math.isclose(checks[f'official_{name}'], checks[f'reproduced_{name}'],
                            rel_tol=0, abs_tol=1e-9), name
    assert checks['adaptive_winner_matches_official'] == 1.0
    assert not missing_probes, missing_probes

    universe = sched.input_id.tolist()
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(universe), (NDRAW, len(universe)))

    q1, q1_sub = q1_committed(seeds, universe, draws)
    q2, where_low, q2_sub = q2_diffuse(seeds, universe, draws)
    q3, q3_sub = q3_patience(seeds, universe, draws)
    q4 = q4_translation(seeds, universe, draws)
    contrib, joined = contribution(inputs, seeds, draws)
    # the fixed-10 arm's pose table is rebuilt inside build(); redo for sensitivity
    fixed, _ = load_fixed10(universe)
    adapt, _ = load_adaptive(universe)
    sens, sens_frame = sensitivity(fixed, adapt, inputs, draws)

    checks['initially_low_seed_destinations'] = where_low
    checks['sensitivity_two_decimal'] = sens
    checks['exact10_mean_abs_agreement_gap'] = float(seeds[seeds.exact10].d_agreement.abs().mean())
    checks['exact10_seeds'] = int(seeds.exact10.sum())
    checks['seconds'] = time.time() - t0

    seeds.to_csv(out / 'followup_seeds.csv', index=False, lineterminator='\n')
    joined.to_csv(out / 'followup_inputs.csv', index=False, lineterminator='\n')
    probes.to_csv(out / 'followup_probe_checks.csv', index=False, lineterminator='\n')
    q1.to_csv(out / 'followup_q1_committed.csv', index=False, lineterminator='\n')
    q2.to_csv(out / 'followup_q2_diffuse.csv', index=False, lineterminator='\n')
    q3.to_csv(out / 'followup_q3_patience.csv', index=False, lineterminator='\n')
    q4.to_csv(out / 'followup_q4_translation.csv', index=False, lineterminator='\n')
    contrib.to_csv(out / 'followup_contribution.csv', index=False, lineterminator='\n')
    sens_frame.to_csv(out / 'followup_two_decimal_selection.csv', index=False, lineterminator='\n')
    (out / 'followup_checks.json').write_text(json.dumps(checks, indent=2, allow_nan=False) + '\n')
    render(q1, q2, seeds, probes, out / 'round1_followup.png')
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
