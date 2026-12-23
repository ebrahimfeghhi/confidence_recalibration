# Fixed 15 trunk passes on Alderaan — review branch for #47

**Status: unbuilt on Alderaan. No production change.** This directory supersedes the two draft files at 6ca0fd17a. Do not run two handoffs. The existing #46 job should continue during review and CPU preparation. This is the GPU switch, fixed-depth generation and native scoring portion only. The #47 agreement analysis and round reporting remain separate work.

## Safe preparation

1. Review in a detached worktree away from the live run. From this directory run `python3 -m unittest -v` with NumPy and Python 3.10+. The test fixtures use the adjacent committed #46 scripts. These tests do not exercise the real service manager, CUDA compiler or host resources.
2. Inspect the live #46 service including ExecStopPost and restart policy. The controller expects the unmodified #46 transient unit, the original three reservation holders, and the original #44 → #41 → folding restoration chain. If the service is persistent or hooks have changed, do not switch. Check systemd user lingering and verify the inherited thread, memory and GPU limits fit the current account. The controller requires the original holders plus workers belonging to the expected service cgroup. A busy or changed machine should be inspected, never forcibly cleared.
3. In the existing server directory `fold_preflight/training_ready/issue47-fixed15`, preserve the unpushed drafts separately before staging the reviewed files. Install all production Python modules and fixed47.cuh together. Do not overwrite #46. Ensure there are no stale pilot receipts from a different binary. Use the original Protenix venv, unoptimized Python, and a shell with the same environment as #46. Never use python -O. From the new directory:

```sh
PY="$HOME/Protenix/.venv/bin/python"
"$PY" switch47.py
"$PY" patch47.py ../../train_pose15/backend backend
```

The first command is read-only. The second requires a fresh destination, replays #46 literal patch anchors in memory and compares both outputs against the deployed #46 sources. Inspect symlinks before compiling. Use the site's original #46 build recipe in the new directory only. Check that cf-af3 and cf-af3.arch are freshly built from the patched source, with no writes through links to other projects. Do not reuse the copied executable. The local mock test validates patch logic only.

4. Run `"$PY" prepare47.py`. It streams the three original shuffled Zstd archives through the existing train_generation/trunk_archive_shuffle decoder and hashes NumPy pair then single bytes without extracting tensor files. Backward seeks replay the stream. Verify archive fields, paths and dtypes locally. The new pilot streams CUDA bytes through a private named pipe with a 1 MiB buffer. No trunk dumps, no storage of intermediate distograms. Stop on any mismatch. If the decoder does not support streaming, resolve this before handoff.
5. Check the frozen baseline, free RAM, user quota, per-input disk forecast and reserve including scratch. Generation saves CIFs, score summaries and diagnostic rows. Budget for **uncompressed** CIF files and CPU results. With insufficient quota keep #46 running. Review preflight.json and copy to ready47.json only after independently confirming the four checks there. Set each confirmed flag to true and preserve the file digests. Do not generate a blanket approval. The switch rechecks digests and runs CPU and feature preflights before touching #46.

## Execution only after server-side review

The only entry point for the switch is `switch47.py --execute`. Do not separately launch handoff47.py. Run in an independent persistent user unit with its own log, not in the #46 service cgroup. Example after the operator verifies the prerequisites:

```sh
systemd-run --user --unit=issue47-switch --collect --property=Restart=no \
  --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
  "$PY" "$PWD/switch47.py" --execute
```

- Monitor switch47.json, the user journal, handoff/run.log, handoff/score.log, pilot_verified.json, progress.json, score_progress.json, GPU UUIDs, RAM and quota. Server service units have separate names. The #46 stop flag can interrupt an in-flight seed, which is retried from the last atomic completion marker. #46 may report a nonzero exit on cooperative stop. The controller waits for cleanup and checks the restored services before requesting #47.
- A fixed-10 pilot on three inputs must reproduce original tensors by digest, original coordinates within the CIF tolerance and original two-decimal iPTM. After passing, the new service advances to fixed 15. The official cached baseline is unchanged. Preserve the two-decimal global iPTM column calculated directly from raw values. No adaptive probes. The runner continues into subsequent rounds without pausing.
- The #47 wrapper reuses the project's #46 reservation and restore logic. After the managed job exits, the controller checks restoration, archives the resolved #46 handoff state, recreates the transient #46 job and checks for a new committed receipt. This involves the existing intermediate services. It is not an uninterrupted reservation. Monitor the transition. The old wrapper also starts its old scorer, so verify whether CPU-only reporting units require restarting.
- If the controller fails, times out or is terminated, inspect active units, owners, switch47.json and both handoff states. An interrupted controller does not guarantee automatic #46 resumption. Never retry by deleting the journal or launching duplicates. On ambiguity leave the current workload alone, report the last phase and verify the running services before any manual recovery.
