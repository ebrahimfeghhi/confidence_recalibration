# Shared runtime

The top-level [workflow commands](../README.md) call these modules. Alderaan holds the cached structures, poses, inputs, and checkpoints.

| Folder | Purpose |
| --- | --- |
| [phases/](phases) | Confidence-head training, standard and centred PAE, pose cache loading, and label validation |
| [run_logging/](run_logging) | Launch records, GPU occupancy checks, pose ID lookup, and evaluation loss capture |
| [eval/](eval) | OpenStructure invocation and model-chain mapping |
| [shell_scripts/](shell_scripts) | Optional CPU and memory binding for each GPU worker |
| [training/prep/](training/prep) | The empty RNA index required by Protenix's dataset loader |

The [Protenix patch](protenix_local.patch) is part of the cache fingerprint. The [file guide](../../FILES.md) describes individual modules.
