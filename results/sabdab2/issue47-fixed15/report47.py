"""Issue #47 section 6: does 15 trunk passes beat 10, and who benefits?

CPU only. Reads the cached fixed-10 master scores, the #47 per-pose scores and the
per-seed agreement records. Reuses the verified helpers from the #46 round-1 follow-up
(pose_table, pick, cluster_bootstrap, summarize) rather than reimplementing them, so the
selection rule and the official input-level DockQ aggregation are identical by
construction. Writes tables, a three-panel figure and a receipts JSON.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

F = Path.home() / 'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
A = F / 'training_ready/issue46-adaptive'
D = F / 'training_ready/issue47-fixed15'
sys.path.insert(0, str(A))
from followup46 import (SEEDS, SAMPLES, KEY, IDS, BOOT_SEED, NDRAW, MASTER,
                        pose_table, pick, cluster_bootstrap, summarize,
                        check_matched_keys, load_fixed10)

DARK, LIGHT, GREY = '#3B2E5A', '#8FC2E3', '#8A8F98'
THRESHOLDS = (0.23, 0.49, 0.80)
BINS = ('<=0.40', '(0.40,0.80]', '>0.80')


def bin_initial(x):
    return BINS[0] if x <= 0.40 else (BINS[1] if x <= 0.80 else BINS[2])


def cohort(rounds):
    sched = pd.read_csv(D / 'round_schedule.csv', keep_default_na=False)
    if rounds:
        sched = sched[sched['round'].isin(rounds)]
    return sched.reset_index(drop=True)


def load_depth15(idents):
    """#47 per-pose scores. Primary ranking uses the two-decimal iPTM that matches
    the cached arm's stored precision; the four-decimal score is kept for sensitivity."""
    parts = []
    for ident in idents:
        for seed in SEEDS:
            folder = D / 'scores' / f'{ident}-s{seed}'
            assert (folder / 'complete.json').exists(), f'missing #47 score {folder}'
            parts.append(pd.read_csv(folder / 'interface_scores.csv', keep_default_na=False))
    rows = pd.concat(parts, ignore_index=True)
    for col in ('dockq', 'global_iptm_2dp', 'global_iptm', 'global_iptm_raw'):
        rows[col] = pd.to_numeric(rows[col], errors='coerce')
    assert set(rows.seed) == set(SEEDS) and set(rows.sample_id) == set(SAMPLES)
    # the stored precisions are exactly the rounded raw score, never invented
    kept = rows.global_iptm_raw.notna()
    assert np.allclose(rows.global_iptm[kept], rows.global_iptm_raw[kept].round(4), rtol=0, atol=0)
    assert np.allclose(rows.global_iptm_2dp[kept], rows.global_iptm_raw[kept].round(2), rtol=0, atol=0)
    primary = pose_table(rows, 'global_iptm_2dp', 'global_iptm_raw')
    return primary, rows


def load_agreement(idents):
    out = []
    for ident in idents:
        for seed in SEEDS:
            p = D / 'agreement' / f'{ident}-s{seed}.json'
            assert p.exists(), f'missing agreement {p}'
            r = json.loads(p.read_text())
            out.append({k: r[k] for k in ('input_id', 'split', 'cluster', 'seed',
                                          'depth15_five', 'depth10_five',
                                          'initial30', 'initial25', 'change_five')})
    frame = pd.DataFrame(out)
    assert len(frame) == len(idents) * len(SEEDS)
    return frame


def top1_table(poses, label):
    """Section 6.1: select independently within each depth, then aggregate."""
    best = pick(poses, ['input_id'])[['input_id', 'seed', 'sample_id', 'global_iptm', 'dockq_input']]
    oracle = poses.groupby('input_id', sort=False).dockq_input.max().rename('oracle').reset_index()
    out = best.merge(oracle, on='input_id', validate='one_to_one')
    return out.rename(columns={'dockq_input': f'dockq_{label}', 'oracle': f'oracle_{label}',
                               'global_iptm': f'iptm_{label}',
                               'seed': f'seed_{label}', 'sample_id': f'sample_{label}'})


def cluster_slope(y, x, inputs, universe, draws):
    """OLS slope of y on x under the same whole-input resampling as the means."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    pos = {ident: i for i, ident in enumerate(universe)}
    idx = np.fromiter((pos[i] for i in inputs), dtype=np.int64, count=len(inputs))
    point = float(np.polyfit(x, y, 1)[0])
    slopes = []
    for row in draws:
        take = np.concatenate([np.flatnonzero(idx == j) for j in row if (idx == j).any()])
        if len(take) < 3:
            continue
        xs, ys = x[take], y[take]
        if xs.std() == 0:
            continue
        slopes.append(np.polyfit(xs, ys, 1)[0])
    slopes = np.asarray(slopes)
    return point, float(np.quantile(slopes, .025)), float(np.quantile(slopes, .975)), len(slopes)


def boot(row, part, col, universe, draws):
    """Mean and 95% interval of `col`, or NaN when this cohort slice is empty."""
    if not len(part):
        row[f'{col}_mean'] = row[f'{col}_lo'] = row[f'{col}_hi'] = float('nan')
        return row
    lo, hi, _ = cluster_bootstrap(part[col], part.input_id, universe, draws)
    row[f'{col}_mean'], row[f'{col}_lo'], row[f'{col}_hi'] = float(part[col].mean()), lo, hi
    return row


def success(frame, col):
    return {f'success_{t:.2f}': float((frame[col] >= t).mean()) for t in THRESHOLDS}


def question1(fixed, depth15, sched, universe, draws):
    a = top1_table(fixed, '10')
    b = top1_table(depth15, '15')
    merged = a.merge(b, on='input_id', validate='one_to_one').merge(
        sched[['input_id', 'split', 'merged_group']], on='input_id', validate='one_to_one')
    merged['delta_dockq'] = merged.dockq_15 - merged.dockq_10
    merged['delta_oracle'] = merged.oracle_15 - merged.oracle_10
    merged['same_pose'] = (merged.seed_10 == merged.seed_15) & (merged.sample_10 == merged.sample_15)
    rows = []
    for name, part in (('pooled', merged), ('train', merged[merged.split == 'train']),
                       ('val', merged[merged.split == 'val'])):
        mean = (lambda c: float(part[c].mean()) if len(part) else float('nan'))
        row = dict(cohort=name, inputs=len(part),
                   dockq_10=mean('dockq_10'), dockq_15=mean('dockq_15'),
                   oracle_10=mean('oracle_10'), oracle_15=mean('oracle_15'),
                   same_pose_fraction=mean('same_pose'))
        row.update({f'{k}_10': v for k, v in success(part, 'dockq_10').items()})
        row.update({f'{k}_15': v for k, v in success(part, 'dockq_15').items()})
        for col in ('delta_dockq', 'delta_oracle'):
            row = boot(row, part, col, universe, draws)
        rows.append(row)
    return merged, pd.DataFrame(rows)


def question2(agree, universe, draws):
    rows = []
    for name, part in (('pooled', agree), ('train', agree[agree.split == 'train']),
                       ('val', agree[agree.split == 'val'])):
        row = dict(cohort=name, seeds=len(part),
                   agreement_10=float(part.depth10_five.mean()) if len(part) else float('nan'),
                   agreement_15=float(part.depth15_five.mean()) if len(part) else float('nan'),
                   fraction_improved=float((part.change_five > 0).mean()) if len(part) else float('nan'))
        row = boot(row, part, 'change_five', universe, draws)
        rows.append(row)
    return pd.DataFrame(rows)


def question3(agree, fixed, depth15, universe, draws):
    """Within-seed effects against the 30-pose pass-10 agreement predictor."""
    def within(poses, label):
        sel = pick(poses, ['input_id', 'seed'])[['input_id', 'seed', 'dockq_input']]
        best = poses.groupby(['input_id', 'seed'], sort=False).dockq_input.max().rename('best').reset_index()
        return sel.rename(columns={'dockq_input': f'selected_{label}'}).merge(
            best.rename(columns={'best': f'best_{label}'}), on=['input_id', 'seed'], validate='one_to_one')
    seeds = (agree.merge(within(fixed, '10'), on=['input_id', 'seed'], validate='one_to_one')
                  .merge(within(depth15, '15'), on=['input_id', 'seed'], validate='one_to_one'))
    seeds['delta_selected'] = seeds.selected_15 - seeds.selected_10
    seeds['delta_best'] = seeds.best_15 - seeds.best_10
    seeds['bin'] = seeds.initial30.map(bin_initial)
    cols = ['change_five', 'delta_selected', 'delta_best']
    table = pd.DataFrame([dict(bin=b, **summarize(seeds[seeds.bin == b], universe, draws, cols))
                          for b in BINS])
    slopes = []
    for predictor in ('initial30', 'initial25'):
        for outcome in cols:
            point, lo, hi, used = cluster_slope(seeds[outcome], seeds[predictor],
                                                seeds.input_id, universe, draws)
            slopes.append(dict(predictor=predictor, outcome=outcome, slope=point,
                               slope_lo=lo, slope_hi=hi, draws_used=used,
                               predictor_mean=float(seeds[predictor].mean()),
                               predictor_sd=float(seeds[predictor].std())))
    return seeds, table, pd.DataFrame(slopes)


def sensitivity(depth15, fixed, universe, draws):
    """Four-decimal pass-15 ranking against the matched two-decimal rule."""
    four = depth15.copy()
    four['global_iptm'] = four.global_iptm_raw.round(4)
    a = top1_table(depth15, '2dp')[['input_id', 'dockq_2dp']]
    b = top1_table(four, '4dp')[['input_id', 'dockq_4dp']]
    base = top1_table(fixed, '10')[['input_id', 'dockq_10']]
    m = a.merge(b, on='input_id').merge(base, on='input_id')
    out = []
    for col, lab in (('dockq_2dp', 'two_decimal'), ('dockq_4dp', 'four_decimal')):
        delta = m[col] - m.dockq_10
        lo, hi, _ = cluster_bootstrap(delta, m.input_id, universe, draws)
        out.append(dict(ranking=lab, dockq_15=float(m[col].mean()),
                        delta_mean=float(delta.mean()), delta_lo=lo, delta_hi=hi))
    return pd.DataFrame(out), int((m.dockq_2dp != m.dockq_4dp).sum())


def timing(idents):
    """Section 6.4: the marginal cost of passes 11-15, measured from #47's own
    per-pass diagnostics rather than inferred from the #46 arm."""
    rows = []
    for ident in idents:
        for seed in SEEDS:
            key = f'{ident}-s{seed}'
            r = json.loads((D / 'final' / key / 'complete.json').read_text())
            d = pd.read_csv(D / 'final' / key / 'diagnostics.csv', header=None,
                            names=['pass_no', 'trunk_s', 'diagnostic_s', 'entropy',
                                   'distogram_change', 'interface_pairs'])
            assert len(d) == 15 and list(d.pass_no) == list(range(1, 16)), key
            rows.append(dict(input_id=ident, seed=seed, tokens=r['tokens'],
                             trunk_1_10_s=float(d.trunk_s[:10].sum()),
                             trunk_11_15_s=float(d.trunk_s[10:].sum()),
                             trunk_total_s=float(d.trunk_s.sum()),
                             diagnostic_s=float(d.diagnostic_s.sum()),
                             diffusion_s=r['final_diffusion_s'],
                             confidence_s=r['confidence_s'],
                             job_s=r['job_s']))
    frame = pd.DataFrame(rows)
    # a 10-pass job would cost the first ten passes plus the same decode
    frame['implied_10_pass_s'] = (frame.trunk_1_10_s + frame.diffusion_s + frame.confidence_s)
    frame['implied_15_pass_s'] = (frame.trunk_total_s + frame.diffusion_s + frame.confidence_s)
    frame['marginal_s'] = frame.trunk_11_15_s
    frame['marginal_fraction'] = frame.marginal_s / frame.implied_15_pass_s
    summary = dict(seeds=len(frame),
                   mean_trunk_1_10_s=float(frame.trunk_1_10_s.mean()),
                   mean_trunk_11_15_s=float(frame.trunk_11_15_s.mean()),
                   mean_implied_10_pass_s=float(frame.implied_10_pass_s.mean()),
                   mean_implied_15_pass_s=float(frame.implied_15_pass_s.mean()),
                   mean_marginal_fraction=float(frame.marginal_fraction.mean()),
                   mean_measured_job_s=float(frame.job_s.mean()),
                   mean_diagnostic_overhead_s=float(frame.diagnostic_s.mean()))
    return frame, summary


def render(q1, q2, q3table, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    labels = list(q1.cohort)
    x = np.arange(len(labels))
    ax.bar(x - 0.19, q1.dockq_10, 0.38, color=DARK, label='10 passes')
    ax.bar(x + 0.19, q1.dockq_15, 0.38, color=LIGHT, label='15 passes')
    for i, r in q1.iterrows():
        ax.text(i, max(r.dockq_10, r.dockq_15) + 0.012, f'{r.delta_dockq_mean:+.4f}',
                ha='center', fontsize=9, color=GREY)
    ax.set_xticks(x); ax.set_xticklabels([f'{l}\nn={n}' for l, n in zip(labels, q1.inputs)])
    ax.set_ylabel('top-1 input-level DockQ'); ax.set_title('1. Does top-1 improve?')
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    ax.scatter(q2['x'], q2['y'], s=9, alpha=0.35, color=DARK, edgecolors='none')
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls='--')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel('five-pose agreement, 10 passes')
    ax.set_ylabel('five-pose agreement, 15 passes')
    ax.set_title('2. Does agreement improve?')

    ax = axes[2]
    x = np.arange(len(q3table))
    ax.bar(x, q3table.delta_selected_mean, 0.52, color=DARK)
    ax.errorbar(x, q3table.delta_selected_mean,
                yerr=[q3table.delta_selected_mean - q3table.delta_selected_lo,
                      q3table.delta_selected_hi - q3table.delta_selected_mean],
                fmt='none', ecolor=GREY, capsize=4, lw=1)
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{b}\nn={n}' for b, n in zip(q3table.bin, q3table.seeds)])
    ax.set_xlabel('30-pose agreement at pass 10')
    ax.set_ylabel('change in within-seed selected DockQ')
    ax.set_title('3. Do diffuse seeds benefit more?')

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rounds', type=int, nargs='*', default=[1])
    p.add_argument('--out', default=str(Path.home() / 'confidence_recalibration/results/sabdab2/issue47-fixed15/round1'))
    p.add_argument('--label', default='round1')
    p.add_argument('--only-complete', action='store_true',
                   help='restrict to inputs whose five seeds are fully generated, scored and '
                        'agreement-scored; for interim cumulative summaries, never the frozen snapshot')
    args = p.parse_args()
    started = time.time()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    sched = cohort(set(args.rounds) if args.rounds else None)
    if args.only_complete:
        ready = [i for i in sched.input_id
                 if all((D / 'scores' / f'{i}-s{s}' / 'complete.json').exists()
                        and (D / 'agreement' / f'{i}-s{s}.json').exists() for s in SEEDS)]
        sched = sched[sched.input_id.isin(ready)].reset_index(drop=True)
        assert len(sched), 'no input is fully complete yet'
    idents = list(sched.input_id)
    universe = np.array(idents)
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(universe), size=(NDRAW, len(universe)))

    fixed, fixed_rows = load_fixed10(idents)
    depth15, depth15_rows = load_depth15(idents)
    matched = check_matched_keys(fixed_rows, depth15_rows)
    agree = load_agreement(idents)

    per_input, q1 = question1(fixed, depth15, sched, universe, draws)
    q2 = question2(agree, universe, draws)
    seeds, q3table, slopes = question3(agree, fixed, depth15, universe, draws)
    sens, flips = sensitivity(depth15, fixed, universe, draws)
    timings, timing_summary = timing(idents)

    per_input.to_csv(out / f'{args.label}_per_input.csv', index=False)
    seeds.to_csv(out / f'{args.label}_per_seed.csv', index=False)
    q1.to_csv(out / f'{args.label}_top1.csv', index=False)
    q2.to_csv(out / f'{args.label}_agreement.csv', index=False)
    q3table.to_csv(out / f'{args.label}_by_initial_agreement.csv', index=False)
    slopes.to_csv(out / f'{args.label}_slopes.csv', index=False)
    sens.to_csv(out / f'{args.label}_precision_sensitivity.csv', index=False)
    timings.to_csv(out / f'{args.label}_timing.csv', index=False)
    render(q1, dict(x=agree.depth10_five, y=agree.depth15_five), q3table,
           out / f'{args.label}_figure.png')

    receipts = dict(generated=time.time(), seconds=time.time() - started,
                    rounds=sorted(args.rounds), inputs=len(idents), seeds=len(agree),
                    candidates_per_arm=len(depth15), matched_scored_poses=matched,
                    bootstrap_draws=NDRAW, bootstrap_seed=BOOT_SEED,
                    master_csv=str(MASTER), two_decimal_vs_four_decimal_flips=flips,
                    primary_ranking='global_iptm_2dp', timing=timing_summary)
    (out / f'{args.label}_receipts.json').write_text(json.dumps(receipts, indent=2) + '\n')
    print(q1.to_string(index=False))
    print(); print(q2.to_string(index=False))
    print(); print(q3table.to_string(index=False))
    print(); print(sens.to_string(index=False))
    print(); print(json.dumps(receipts, indent=2))


if __name__ == '__main__':
    main()
