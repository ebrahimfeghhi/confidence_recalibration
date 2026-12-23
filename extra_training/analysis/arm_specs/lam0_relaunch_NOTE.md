# lambda=0 control arm, relaunched 2026-12-06

The first attempt (run jbq6y3, 2:26 AM EST 2026-12-06) died 1 minute in with
`STOP: the PAE label capture fired 0 time(s) for a group of 8`.

CAUSE: the capture hook installs only at lambda != 0 (phase_k_train.py:2987), because the control
arm deliberately does not compute the centred term. The guard requiring the capture sat inside
`if nb > 1:` (7668), gated on GROUP SIZE so that standard PAE gets identical per-pose masking and
normalisation in all three arms. The two gates disagreed and the control arm could never start.

FIX: the guard is now `if _lam_c0 != 0.0 and len(...) != nb`.

SECOND FIX, same incident: launch_centred_pae.sh ended with `say "launch exit $?"`, so its exit
status was say's (0) even on a crash. The three-arm driver's `|| exit 1` never fired and the chain
advanced from the dead control arm to lambda=1 as if it had passed. It now ends `exit $_rc`.

SPEC: 40 flags diffed against run 4atrhq (lambda=1) args.json; exactly one differs,
centred_pae_lambda 1.0 -> 0. Verified by analysis/arm_specs/lam0_relaunch_argv.txt.

KNOWN, NOT CHANGED: no --pae-balance / --pae-split in ANY of the three arms. Turning it on for the
control alone would break comparability with the two finished arms, so it stays off here.
