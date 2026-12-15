"""PyTorch reference for a pooled interface reranker. No native data enters prepare() or forward().

Input adapter contract in README.md. The module operates on sparse residue pairs.
Each pool represents one model input with S seeds and P poses per seed.
"""

import numpy as np
import torch
from torch import nn


def prepare(iptm, poses, left, right, aa, dist, direction, *, equivalence=None):
    """Precompute ONE input on CPU. All arrays are prediction-only.

    iptm [S,P] is the fixed pose-level baseline. poses [E] = seed_index*P+sample_index.
    left,right [E] are integer residue IDs consistent across poses. Namespaces may overlap.
    aa [E,2] has type IDs in 0..20. dist [E,2] has CA and min heavy atom distances in A.
    direction [E,6] holds unit directions in each residue's local frame.
    equivalence [E,2] optionally merges sequence-identical copies for recurrence only.
    """
    iptm = np.asarray(iptm, np.float32)
    if iptm.ndim != 2 or min(iptm.shape) < 2 or not np.isfinite(iptm).all():
        raise ValueError("Expected a finite, complete S x P score grid, S and P >= 2")
    s, p = iptm.shape
    poses, left, right, aa = map(np.asarray, (poses, left, right, aa))
    e = len(poses)
    if any(x.shape != (e,) for x in (poses, left, right)) or aa.shape != (e, 2):
        raise ValueError("Check pair dimensions")
    if any(x.dtype.kind not in "iu" or np.any(x < 0) for x in (poses, left, right, aa)):
        raise ValueError("Use nonnegative integer indices")
    if np.any(poses >= s * p) or np.any(aa > 20):
        raise ValueError("Index outside pool or amino acid vocabulary")
    dist = np.asarray(dist, np.float32)
    direction = np.asarray(direction, np.float32)
    if dist.shape != (e, 2) or direction.shape != (e, 6):
        raise ValueError("Expected two distances and six direction components per edge")
    if (
        not np.isfinite(dist).all()
        or not np.isfinite(direction).all()
        or (dist < 0).any()
    ):
        raise ValueError("Invalid geometry")
    idx = np.column_stack((poses, left, right)).astype(np.int64)
    if len(np.unique(idx, axis=0)) != e:
        raise ValueError("Include each residue pair only once per pose")
    eq = idx[:, 1:] if equivalence is None else np.asarray(equivalence)
    if eq.shape != (e, 2) or eq.dtype.kind not in "iu" or np.any(eq < 0):
        raise ValueError("Expected two nonnegative equivalence IDs per edge")
    # One vote per pose for each equivalent pair. Absent edges count as non-contacts.
    # No evidence is counted from the pose being scored, even with identical copies.
    support = np.zeros((e, 2), np.float32)
    if e:
        _, pair = np.unique(eq, axis=0, return_inverse=True)
        pair = pair.reshape(-1)
        pose = idx[:, 0]
        key = pair * (s * p) + pose
        hit = np.unique(key[dist[:, 1] <= 5.0])
        mine = np.isin(key, hit).astype(np.int64)
        counts = np.bincount(hit // p, minlength=(int(pair.max()) + 1) * s).reshape(
            -1, s
        )
        same = counts[pair, pose // p]
        support[:, 0] = (same - mine) / (p - 1)
        support[:, 1] = (counts.sum(1)[pair] - same) / ((s - 1) * p)
    return {
        "iptm": iptm,
        "index": idx,
        "aa": aa.astype(np.uint8),
        "geom": np.column_stack((dist, direction, support)).astype(np.float32),
    }


def collate(pools, device="cpu"):
    """All pools in a batch must share S and P. No padding of poses or contacts."""
    iptm = np.stack([pool["iptm"] for pool in pools])
    b, s, p = iptm.shape
    ix = np.concatenate([pool["index"] for pool in pools]).copy()
    ix[:, 0] += np.repeat(np.arange(b) * s * p, [len(pool["index"]) for pool in pools])
    groups = []
    for side in (1, 2):
        _, group = np.unique(ix[:, [0, side]], axis=0, return_inverse=True)
        groups.append(group.reshape(-1))
    ids = np.column_stack([ix[:, 0], *groups])
    aa = np.concatenate([pool["aa"] for pool in pools]).astype(np.int64)
    geom = np.concatenate([pool["geom"] for pool in pools]).astype(np.float32)
    n = tuple(int(g.max()) + 1 if g.size else 0 for g in groups)
    return {
        "iptm": torch.as_tensor(iptm, device=device),
        "ids": torch.as_tensor(ids, device=device),
        "aa": torch.as_tensor(aa, device=device),
        "geom": torch.as_tensor(geom, device=device),
        "n": n,
    }


def mlp(d, h):
    return nn.Sequential(
        nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h), nn.SiLU()
    )


def sum_by(x, i, n):
    return x.new_zeros((n, x.shape[1])).index_add_(0, i, x)


def neighborhood(x, i, n):
    den = sum_by(torch.ones_like(x[:, :1]), i, n).clamp_min(1)
    # Endpoint context shared by contacts incident on the same residue in this pose.
    return torch.cat((sum_by(x, i, n) / den, den.log()), dim=1)[i]


class Reranker(nn.Module):
    """One scalar per candidate. Predicts a correction in DockQ units."""

    def __init__(self, slope, width=64, use_support=True):
        super().__init__()
        if not np.isfinite(slope) or slope <= 0:
            raise ValueError("The Train-only anchor slope must be positive")
        h = width
        self.use_support = use_support
        self.register_buffer("slope", torch.tensor(float(slope), dtype=torch.float32))
        self.register_buffer("ca", torch.linspace(0, 20, 21))
        self.register_buffer("heavy", torch.linspace(0, 8, 17))
        self.types = nn.Embedding(21, 8)
        self.encode = mlp(21 + 17 + 6 + 16 + (2 if use_support else 0), h)
        self.update = mlp(3 * h + 2, h)
        self.attention = nn.Linear(h, 1)
        self.decoder = nn.Sequential(
            mlp(2 * (2 * h + 1), h), nn.Dropout(0.1), nn.Linear(h, 1)
        )
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def correction(self, iptm, ids, aa, geom, n):
        b, s, p = iptm.shape
        num = b * s * p
        i, u, v = ids.unbind(1)
        # The correction sees geometry, residue types and optional recurrence.
        # iptm is used here only for tensor shape.
        parts = [
            torch.exp(-0.5 * (geom[:, :1] - self.ca) ** 2),
            torch.exp(-0.5 * ((geom[:, 1:2] - self.heavy) / 0.5) ** 2),
            geom[:, 2:8],
            self.types(aa).flatten(1),
        ]
        if self.use_support:
            parts.append(geom[:, 8:10])
        x = self.encode(torch.cat(parts, dim=1))
        x = x + self.update(
            torch.cat([x, neighborhood(x, u, n[0]), neighborhood(x, v, n[1])], 1)
        )
        x = x.float()
        count = sum_by(torch.ones_like(x[:, :1]), i, num)
        mean = sum_by(x, i, num) / count.clamp_min(1)
        logits = self.attention(x).float()
        mx = logits.new_full((num, 1), -torch.inf)
        mx.scatter_reduce_(0, i[:, None], logits.detach(), reduce="amax")
        w = (logits - mx[i]).exp()
        att = sum_by(w * x, i, num) / sum_by(w, i, num).clamp_min(1e-8)
        z = torch.cat((mean, att, count.log1p()), 1).reshape(b, s * p, -1)
        rel = z - z.mean(1, keepdim=True)
        d = self.decoder(torch.cat([z, rel], -1)).reshape(b, s, p).float()
        return d - d.mean((1, 2), keepdim=True)

    def forward(self, iptm, ids, aa, geom, n, strength=1.0):
        # The scale is positive. At zero correction the order is the shipped order.
        return self.slope * iptm + strength * self.correction(iptm, ids, aa, geom, n)


def center(x):
    return x - x.mean((-2, -1), keepdim=True)


def fit_slope(iptm, dockq, weights=None):
    """Call once on the fitting split. Arrays [B,S,P] with one label per pose."""
    x, y = (np.asarray(a, dtype=np.float64) for a in (iptm, dockq))
    if x.shape != y.shape or x.ndim != 3:
        raise ValueError("Expected matching [B,S,P] arrays")
    x = x - x.mean((1, 2), keepdims=True)
    y = y - y.mean((1, 2), keepdims=True)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (len(x),) or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Invalid fitting weights")
    denom = np.dot(w, (x * x).mean((1, 2)))
    if not denom > 0:
        raise ValueError("No within-pool ipTM variation")
    slope = np.dot(w, (x * y).mean((1, 2))) / denom
    if not np.isfinite(slope) or slope <= 0:
        raise ValueError("Check score direction, alignment and target coverage")
    return float(slope)


def gap_loss(scores, dockq, reduce=True):
    """Equal weight per sampled input. No explicit pair matrix is required."""
    if scores.shape != dockq.shape or scores.ndim != 3:
        raise ValueError("Expected matching [B,S,P] tensors")
    values = center(scores.float() - dockq.float()).square().mean((1, 2))
    return values.mean() if reduce else values
