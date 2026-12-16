"""Deterministic heavy-atom Shrake–Rupley with contextual chain removal."""
import ctypes
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def sphere(n):
    step = np.arange(n, dtype=float)
    z = 1 - 2*(step+.5)/n
    phi = step*np.pi*(3-np.sqrt(5.0))
    radius = np.sqrt(1-z*z)
    return np.column_stack((radius*np.cos(phi), radius*np.sin(phi), z))


def evaluate(xyz, radii, ids, n_chains, points):
    path = Path(os.environ["PHYSICS_SASA_SO"])
    library = ctypes.CDLL(str(path))
    run = library.sample_exposure
    run.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*8
    run.restype = None
    xyz, radii, points = map(lambda a: np.ascontiguousarray(a, dtype=np.float64), (xyz, radii, points))
    ids = np.ascontiguousarray(ids, dtype=np.int32)
    n = len(xyz)
    pairs = cKDTree(xyz).query_pairs(2*radii.max(), output_type="ndarray")
    left, right = np.concatenate((pairs,pairs[:,::-1])).T
    order = np.argsort(left, kind="stable")
    offsets = np.r_[0,np.bincount(left,minlength=n).cumsum()].astype(np.int32)
    adjacent = np.ascontiguousarray(right[order], dtype=np.int32)
    full, inc = np.zeros(n), np.zeros((n_chains,n))
    run(n, n_chains, len(points), *(a.ctypes.data for a in
                                  (xyz,radii,ids,offsets,adjacent,points,full,inc)))
    return full, inc
