# Round-1 follow-up — where did the top-1 loss come from?

Descriptive re-analysis of the [frozen round 1](../round1) at `3727a49a4`. CPU only, no GPU
replay, no policy change, no threshold tuning, no additional folding. Production was not touched.

Reproduced before interpreting anything: pooled top-1 DockQ **0.528783 fixed / 0.512080 adaptive**
and final agreement **0.539608 / 0.514639**, matching the official frozen summary to 1e-16; the
adaptive 25-pose winner matches `round1_per_input.csv` for 304/304 inputs. See `followup_checks.json`.

## Matching

304 inputs x 5 seeds x 5 final 200-step poses per arm = 7,600 poses per arm, all matched.
Zero missing probe logs (5,111 saved probe checks). 825 of 23,950 interface rows per arm carry
`no_native_contact` and have no DockQ; the scored interface set is **identical pose-for-pose
across the two arms** (verified), so dropping them keeps the comparison paired. Only native
scores are used.

Everything is **adaptive minus fixed 10**. Within a seed, agreement is over that seed's five
200-step poses, selected DockQ is the highest-global-iPTM pose among those five, and oracle is
the best of the five. These are kept separate from the primary input-level winner among all 25.
Pass-2 short-probe agreement is the common starting measurement; stop reason and actual stop
depth are kept separate from it, and nothing is ever grouped by final agreement.

Uncertainty: whole inputs resampled with all their seeds, 10,000 draws, one shared draw matrix,
rng seed 46 (the official bootstrap seed).

## Files

| file | contents |
|---|---|
| `followup46.py` | the whole analysis, runs in ~7 s |
| `round1_followup.png` | the four-panel figure |
| `followup_checks.json` | reproduction checks, coverage, sensitivity |
| `followup_seeds.csv` | 1,520 seeds: depth, stop reason, probe history summary, both arms' agreement / selected DockQ / oracle. `last_probe_at_stop` is False for the 2 cap stops, whose last saved probe is at pass 18 rather than at the stop |
| `followup_inputs.csv` | 304 inputs: both 25-pose winners, top-1 and oracle, winning-seed depth and stop reason |
| `followup_probe_checks.csv` | every saved probe check: pass, 20-step agreement, qualifying best, misses |
| `followup_q1_committed.csv` … `followup_q4_translation.csv` | one table per question |
| `followup_contribution.csv` | contribution of each group to the pooled change |
| `followup_two_decimal_selection.csv` | selection with both arms rounded to two decimals |

## Caveats

Baseline iPTM is stored at two decimals, adaptive at four. Rounding both to two decimals moves
the adaptive 25-pose winner on 64% of inputs and leaves the pooled change at **-0.0150
[-0.0302, -0.0006]** against the official **-0.0167**; the fixed-10 winner is unchanged by
rounding on all 304. The adaptive arm is rounded from `global_iptm_raw`, not from the stored
four-decimal score -- rounding twice disagrees with a genuine two-decimal pipeline on 38 of
7,600 poses. `np.round` is half-to-even and the baseline's two decimals came from the original
pipeline's own convention, so exact `.005` boundaries are still not rounded identically in the
two arms. The contribution breakdown is descriptive: a group is defined by the
fixed-10 winning seed, but any of the five seeds can move the winner. Groups with fewer than 20
inputs are flagged `sparse` in every table, alongside `bootstrap_draws_used` (draws in which the
group had at least one resampled input): the depth-18 and depth-20 rows in `followup_q2_diffuse.csv`
lose 5% and 14% of draws respectively and should not be read on their own. No claim is made about what would have happened beyond a pass that
was never run.
