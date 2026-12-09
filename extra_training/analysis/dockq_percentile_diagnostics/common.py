"""Shared loader for the DockQ-percentile diagnostics. CPU only; reads saved scores.csv files."""
import os, re, glob
import numpy as np
import pandas as pd

ROOT = "/home/ebrahim/confidence_recalibration/extra_training"
BASE = f"{ROOT}/analysis/lambda1_epoch5.9Zf45U/dockq-percentile/restart/baseline"
MASTER = f"{ROOT}/analysis/results459_chain_pair_iptm.csv"
KEY = ["structure", "seed", "interface", "pose"]
PURPLE, BLUE = "#3B2E5A", "#8FC2E3"
GREY = "#9A9A9A"

# The percentile TARGET is defined over each interface's full 450-pose pool, so it is read
# from the master table rather than recomputed inside the evaluated subset (which is thinner).
_master = None


def master():
    global _master
    if _master is None:
        _master = pd.read_csv(MASTER, usecols=KEY + ["dockq", "dockq_percentile", "iptm"])
    return _master


def epochs(split):
    """Full-epoch number -> scores.csv path, for every epoch that has one on this split."""
    out = {}
    for d in glob.glob(f"{BASE}/ep*"):
        tag = int(re.search(r"ep(\d+)$", d).group(1))
        p = f"{d}/{split}/scores.csv"
        if os.path.exists(p) and os.path.getsize(p) > 0:
            out[tag // 10] = p
    return dict(sorted(out.items()))


def load(split, epoch):
    """Per-pose predictions joined to the full-pool percentile target. Verifies the join."""
    s = pd.read_csv(epochs(split)[epoch])
    if s.duplicated(KEY).any():
        raise ValueError(f"duplicate pose keys in {split} ep{epoch}")
    j = s.merge(master(), on=KEY, how="left", suffixes=("", "_m"))
    if j.dockq_percentile.isna().any():
        raise ValueError(f"{int(j.dockq_percentile.isna().sum())} rows unmatched to master")
    if (j.dockq - j.dockq_m).abs().max() > 1e-6:
        raise ValueError("dockq disagrees with the master table")
    j = j.drop(columns=["dockq_m"])
    j["split"], j["epoch"] = split, epoch
    return j


def by_complex(frame, value):
    """Existing convention: average interfaces within a complex, then complexes."""
    per_iface = frame.groupby(["structure", "interface"])[value].mean()
    return per_iface.groupby("structure").mean()


def pooled(frame, value):
    return float(by_complex(frame, value).mean())
