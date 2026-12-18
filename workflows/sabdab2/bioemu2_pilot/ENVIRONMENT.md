# CPU setup and reproduction

The isolated server workspace is `/home/ebrahim/bioemu2-issue24`. Python 3.12.3 (Linux x86-64), pip 24.0, BioEmu2 0.1.0rc0 and PyTorch 2.13.0+cpu. Source is pinned to Microsoft BioEmu2 `c87387a640c2a63d4a187f24c55e93552429903e`. The CPU-only Torch wheel was explicitly selected. CUDA extras and NVIDIA runtime wheels are absent. Upstream Linux dependencies include Triton 3.7.1; CPU verification hides its optional kernel discovery from BioEmu2 and forbids Torch CUDA device queries. OpenMM plugin discovery is directed to an empty private directory. `pip check` passed. CPU checks disable network connections/DNS, avoid all GPU calls, use one thread and never load the model weights.

The official checkpoint `microsoft/bioemu2` revision `dd4b0c1b69984b68edcb6200a544213be4d75242` was publicly accessible and ungated (MIT); source is also MIT. Anonymous retrieval needed no login or acceptance. Files were downloaded from the pinned Hugging Face revision and verified without deserializing the checkpoint. The pinned config has `use_dynamics_conditioning: true`, `trimul_variant: cueq` and official `EDMSchedule`. The production GPU environment still needs the appropriate official CUDA13 extra and runtime compatibility check. The CPU environment is deliberately unsuitable for GPU use. The model card states the smallest tested GPU was an 80 GB A100; no compatibility claim for Alderaan has been measured.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `checkpoint.ckpt` | 2,047,661,181 | `3b4ba9236b7b458f47b40b694847b6bb4110c744becd6d2c53de7b1d04c07a81` |
| `config.yaml` | 1,672 | `90326e3b77e524420f5aad68a777355ecbbbe07bc006ddf88f7ee921b0f772e3` |
| ANTLR4 4.9.3 source | 117,034 | `f224469b4168294902bb1efa80a8bf7855f24c99aef99cbefc1bcd3cce77881b` |
| Locally built ANTLR wheel | 144,590 | `eaafa4f4a83e74d64c10d23495895ca581d5917043153af4a90811d484d3e6b5` |
| Locally built BioEmu2 wheel | 516,419 | `0756865d96081dd94d391f907f4abab24fe699aaf47e9522ca4c26a28bf76447` |

`requirements-cpu.in` names the dependency set; `constraints-upstream-cpu.txt` freezes versions from the upstream `uv.lock` with the CPU Torch substitution. `requirements-cpu.lock` contains the exact selected runtime/build wheel hashes and versions; `wheel-artifacts.json` records original artifact URLs, filenames, sizes and hashes. The ANTLR dependency is source-only on PyPI, so its official 4.9.3 sdist was verified and built as a pure Python wheel locally. The BioEmu2 wheel was built from the pinned source without build isolation, using the pinned setuptools/wheel. Local wheel hashes record the actual installation, and rebuilding may change zip timestamps; verify pinned source/sdist if rebuilding and record new wheel hashes. Exact wheels are retained in the isolated workspace, not in Git.

On Alderaan, reproduce the checks with the already installed exact environment and inputs:

```bash
source /home/ebrahim/bioemu2-issue24/activate_cpu.sh
cd /home/ebrahim/bioemu2-issue24/review/workflows/sabdab2/bioemu2_pilot
python -m pip check
python -m unittest -v test_metrics
python verify_cpu.py > "$BIOEMU2_SETUP_ROOT/logs/reverified-inputs.json"
python audit_autohmd.py > "$BIOEMU2_SETUP_ROOT/logs/reverified-autohmd.json"
```

To rebuild the isolated environment, create a separate Python 3.12 venv inside the same budgeted workspace, stage the hash-verified wheels using the artifact manifest, then use `pip install --no-index --find-links <wheel-directory> --require-hashes -r requirements-cpu.lock` and `pip install --no-deps <verified-bioemu2-wheel>`. Build the local wheels from the pinned public source/sdist if exact archived wheels are unavailable. Use the root-specific `activate_cpu.sh` with the corresponding venv path and keep GPU devices hidden. Check quota and estimated extraction space first; run installs through `guard_install.py <isolated-root> <log-label> <command...>`. The guard stops at 18 GB allocated, account RAM 190 GB or host available RAM below 120 GB. It requires the account cgroup files on Alderaan. Do not rebuild on top of the existing environment unnecessarily. Public checkpoint URL format is `https://huggingface.co/microsoft/bioemu2/resolve/dd4b0c1b69984b68edcb6200a544213be4d75242/checkpoints/bioemu2-preview/{checkpoint.ckpt,config.yaml}`. No sequences or private files are sent to external services.

The saved `autohmd-mask-*.txt` can be regenerated read-only using the existing CPU cpptraj binary at `/home/ebrahim/autohmd-issue23/envs/autohmd/bin/cpptraj` with `-p <comparison-{good,bad}/run/rep0/analysis/rep0_noWat_hMD.prmtop> -c <comparison-{good,bad}/run/replica0/nowat_system.rst7> --mask '<exact mask from README>'`. The source AutoHMD files must stay unchanged. All analysis requires only the original saved files and the CPU environment.

Disk quota was checked before installation (about 166.7 GB decimal free). Installation was guarded, one thread each, and the final isolated workspace including checkout, wheels, checkpoint files, temporary directory, CPU environment and logs was approximately 5.49 GB allocated. Installation sampled peak was 5.49 GB; the conservative wheel-extraction peak estimate was 8.25 GB including existing files, twice the expanded wheel sizes and 0.3 GB allowance. No old files were deleted, no system-wide configuration changed, and use stayed well inside the 20 GB budget. No exact continuously measured transient peak is available. The folding service remained active. Checkpoint CPU inference, CUDA initialization, GPU probes, benchmarks, scheduling and model inference were not performed.
