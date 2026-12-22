"""Create timing summaries and figures from the saved CUDA benchmark measurements."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import pandas as pd


INITIAL = '#8191a3'
RECYCLE = '#245c99'
SHORT_DIFFUSION = '#13897c'
LONG_DIFFUSION = '#d28729'
FOOTNOTE = 'Mean ± sample SD across three distinct complexes per token size.'


def summarize(data):
    if len(data) != 36 or set(data.steps) != {20, 200} or data.input_id.nunique() != 18:
        raise ValueError('Expected 36 conditions from 18 distinct inputs.')
    if not (data.groupby(['target_tokens', 'steps']).size() == 3).all():
        raise ValueError('Each token size and condition must contain three inputs.')
    if not (data.groupby('input_id').steps.nunique() == 2).all():
        raise ValueError('Each input must have both denoising conditions.')

    # Average the technical trunk repeats before aggregating independent inputs.
    per_input = data.groupby(['target_tokens', 'input_id'])[
        ['initial_trunk_ms', 'recycle_update_ms']
    ].mean() / 1000
    rows = []
    for target, group in data.groupby('target_tokens'):
        trunk = per_input.loc[target]
        row = {
            'target_tokens': target,
            'actual_token_min': int(group.actual_tokens.min()),
            'actual_token_max': int(group.actual_tokens.max()),
            'initial_trunk_s': trunk.initial_trunk_ms.mean(),
            'initial_trunk_sd_s': trunk.initial_trunk_ms.std(),
            'recycle_s': trunk.recycle_update_ms.mean(),
            'recycle_sd_s': trunk.recycle_update_ms.std(),
        }
        for steps in (20, 200):
            condition = group[group.steps == steps]
            for label, metric in (
                ('diffusion', 'diffusion_ms'),
                ('confidence', 'confidence_ms'),
                ('post_trunk', 'diffusion_plus_confidence_ms'),
            ):
                row[f'{label}_{steps}_s'] = condition[metric].mean() / 1000
                row[f'{label}_{steps}_sd_s'] = condition[metric].std() / 1000
            row[f'peak_memory_{steps}_gib'] = condition.peak_process_memory_mib_sampled.mean() / 1024
        row['diffusion_speedup_200_vs_20'] = row['diffusion_200_s'] / row['diffusion_20_s']
        row['post_trunk_speedup_200_vs_20'] = row['post_trunk_200_s'] / row['post_trunk_20_s']
        rows.append(row)
    return pd.DataFrame(rows)


def draw_series(ax, table, metric, label, color, linestyle='-'):
    ax.errorbar(
        table.target_tokens,
        table[f'{metric}_s'],
        yerr=table[f'{metric}_sd_s'],
        label=label,
        color=color,
        linestyle=linestyle,
        linewidth=2,
        marker='o',
        markersize=4.5,
        capsize=3,
    )


def style_axis(ax, tokens):
    ax.set_xticks(tokens)
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.set_ylim(bottom=0)
    ax.set_ylabel('Time (s)')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e2e8f0', linewidth=.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#a3afbd')
    ax.tick_params(colors='#334155', length=3)
    ax.legend(loc='upper left', frameon=False, fontsize=9.3)


def plot_overview(table, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.3), sharex=True)
    trunk, diffusion, confidence, combined = axes.ravel()
    draw_series(trunk, table, 'initial_trunk', 'Initial trunk pass', INITIAL)
    draw_series(trunk, table, 'recycle', 'One recycling update', RECYCLE)
    for ax, metric in ((diffusion, 'diffusion'), (confidence, 'confidence'), (combined, 'post_trunk')):
        draw_series(ax, table, f'{metric}_20', '20 denoising steps', SHORT_DIFFUSION)
        draw_series(ax, table, f'{metric}_200', '200 denoising steps', LONG_DIFFUSION, '--')
    for ax, title in zip(axes.ravel(), (
        'a   Trunk computation', 'b   Denoising 30 poses',
        'c   Confidence scoring of 30 poses', 'd   Denoising and confidence scoring',
    )):
        style_axis(ax, table.target_tokens)
        ax.set_title(title, loc='left', fontweight='semibold', fontsize=11, pad=10)
    for ax in axes[1]:
        ax.set_xlabel('Target token count')
    fig.suptitle('Protenix CUDA inference timing', x=.085, ha='left', fontsize=18, fontweight='semibold')
    fig.text(.085, .913, 'NVIDIA RTX PRO 6000 Blackwell · one GPU per input', color='#475569', fontsize=11)
    fig.text(.5, .025, FOOTNOTE, ha='center', color='#475569', fontsize=10)
    fig.subplots_adjust(left=.085, right=.975, top=.86, bottom=.11, hspace=.32, wspace=.26)
    fig.savefig(output/'cuda_timing.png', dpi=220, bbox_inches='tight', pad_inches=.22)
    plt.close(fig)


def plot_recycle_comparison(table, output):
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    draw_series(ax, table, 'recycle', 'One recycling update', RECYCLE)
    draw_series(ax, table, 'diffusion_20', '30 poses · 20 denoising steps', SHORT_DIFFUSION)
    style_axis(ax, table.target_tokens)
    ax.set_xlabel('Target token count')
    ax.set_title('Recycling versus diffusion', loc='left', fontsize=17, fontweight='semibold', pad=14)
    fig.text(.5, .022, FOOTNOTE + ' Confidence scoring excluded.', ha='center', color='#475569', fontsize=9.3)
    fig.subplots_adjust(left=.11, right=.97, top=.88, bottom=.17)
    fig.savefig(output/'cuda_recycle_vs_diffusion.png', dpi=220, bbox_inches='tight', pad_inches=.22)
    plt.close(fig)


def main(output):
    table = summarize(pd.read_csv(output/'timings.csv'))
    table.to_csv(output/'timing_seconds_summary.csv', index=False, float_format='%.8g')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': '#152333'})
    plot_overview(table, output)
    plot_recycle_comparison(table, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Directory containing timings.csv')
    args = parser.parse_args()
    main(args.output)
