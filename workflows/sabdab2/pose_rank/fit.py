"""Train on lists of prepared input pools. No data access, split logic or native mapping here."""

from collections import Counter

import numpy as np
import torch

from pose_rank import Reranker, collate, fit_slope, gap_loss


def fit(
    pools,
    labels,
    cluster_ids,
    *,
    epochs=12,
    batch_size=8,
    seed=42,
    device="cpu",
    use_support=True,
    online=None,
):
    """Yield (epoch, live model, training loss). Clone state_dict if keeping a checkpoint.

    pools: indexable collection of dicts from contacts.make_pool(), fitting split only.
    labels: [input,seed,sample] target mean DockQ. Match order to each pool.
    cluster_ids: one merged group per input. Pass identical IDs for equal weights.
    online: optional [B,S,P] tensor for detached training predictions in input order.
    """
    y = np.asarray(labels, dtype=np.float32)
    size = len(pools)
    if size < 1 or len(cluster_ids) != size or batch_size < 1 or epochs < 1:
        raise ValueError("Invalid pool count or schedule")
    raw = np.stack([a["iptm"] for a in pools])
    if raw.shape != y.shape or not np.isfinite(y).all() or y.min() < 0 or y.max() > 1:
        raise ValueError("Invalid per-pose supervision")
    sizes = Counter(cluster_ids)
    weights = np.array([1 / np.sqrt(sizes[k]) for k in cluster_ids])
    weights /= weights.mean()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Reranker(fit_slope(raw, y, weights), use_support=use_support).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=3e-5)
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(size)
        total = torch.zeros((), device=device)
        for first in range(0, size, batch_size):
            idx = order[first : first + batch_size]
            target = torch.as_tensor(y[idx], device=device)
            weight = torch.as_tensor(weights[idx], device=device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            pred = model(**collate([pools[i] for i in idx], device))
            if online is not None:
                online.index_copy_(
                    0, torch.as_tensor(idx, device=device), pred.detach()
                )
            per_input = gap_loss(pred, target, reduce=False)
            loss = (weight * per_input).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += loss.detach() * len(idx)
        schedule.step()
        yield epoch, model.eval(), float(total / size)


@torch.no_grad()
def score(model, pool, strength=1.0):
    model.eval()
    return (
        model(**collate([pool], model.slope.device), strength=strength)[0].cpu().numpy()
    )
