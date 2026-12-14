"""Resolve the frozen experiment's external data and run workspace."""

import os
from pathlib import Path

READY = Path(os.environ["SABDAB2_TRAIN_READY"]).expanduser().resolve()
RUN = Path(os.environ["DOCKQ_RUN_DIR"]).expanduser().resolve()
WORKFLOW = RUN / "runtime-pose-crop-v1/workflows/sabdab2"
MANIFEST = READY / "first-run/manifest.json"
TARGETS = RUN / "targets"
COHORT = READY / "native-train/train-eval-random500.json"
LIBRARY = RUN / "libcuda_dockq_percentile.so"
SHIPPED = Path(os.environ.get("PROTENIX_CHECKPOINT", Path.home() / "checkpoint/protenix-v2.pt")).expanduser()
BUNDLE = READY.parent / "cuda_weights/af3am-protenix2"
