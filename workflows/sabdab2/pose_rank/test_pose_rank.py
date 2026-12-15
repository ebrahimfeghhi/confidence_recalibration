"""CPU-only synthetic contract tests. Run with python test_pose_rank.py."""

import numpy as np
import torch

from pose_rank import Reranker, center, collate, fit_slope, gap_loss, prepare

torch.set_num_threads(1)
torch.manual_seed(9)
rng = np.random.default_rng(1)


def example(scores, dist, active=None):
    s, p = scores.shape
    if active is None:
        active = np.arange(s * p)
    k = len(active)
    return prepare(
        scores,
        active,
        np.zeros(k, int),
        np.ones(k, int),
        np.tile([3, 8], (k, 1)),
        np.c_[np.full(k, 7.0), dist.flat[active]],
        np.zeros((k, 6)),
    )


def tests():
    scores = rng.random((5, 30)).astype("f")
    dist = rng.uniform(2.0, 8.0, size=scores.shape)
    pool = example(scores, dist)
    # Split: 2 contacts in seed one, 1 in seed two, equivalent copies in one pose.
    eq = prepare(
        np.ones((2, 3)),
        [0, 0, 1, 2, 3],
        [0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        np.zeros((5, 2), int),
        np.c_[np.full(5, 8.0), [3.0, 4.0, 3.0, 6.0, 4.0]],
        np.zeros((5, 6)),
        equivalence=np.zeros((5, 2), int),
    )
    np.testing.assert_allclose(
        eq["geom"][:, -2:],
        [[0.5, 1 / 3], [0.5, 1 / 3], [0.5, 1 / 3], [1, 1 / 3], [0, 2 / 3]],
    )
    slope = fit_slope(scores[None], (0.4 * scores + 0.2)[None])
    assert abs(slope - 0.4) < 1e-6
    model = Reranker(slope).eval()
    batch = collate([pool])
    baseline = model(**batch)
    torch.testing.assert_close(baseline, model.slope * batch["iptm"])
    y = torch.tensor(dist[None] / 10, dtype=torch.float32)
    loss = gap_loss(baseline, y)
    err = (baseline - y).flatten()
    torch.testing.assert_close(
        loss, 0.5 * (err[:, None] - err[None, :]).square().mean()
    )
    torch.testing.assert_close(loss, gap_loss(baseline, y + 1.0))
    torch.testing.assert_close(
        loss,
        center(err.reshape(5, 30).mean(1).view(1, 5, 1)).square().mean()
        + (err.view(5, 30) - err.view(5, 30).mean(1, keepdim=True)).square().mean(),
    )
    optim = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(30):
        optim.zero_grad()
        gap_loss(model(**batch), y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
    out = model(**batch)
    assert gap_loss(out, y) < loss
    torch.testing.assert_close(model(**batch, strength=0), baseline)
    # Other inputs, zero-edge candidates, and missing contacts must not affect this input.
    null = example(scores, dist, np.empty(0, int))
    some = example(scores, dist, np.arange(12))
    packed = model(**collate([pool, null, some]))
    torch.testing.assert_close(out[0], packed[0], rtol=1e-4, atol=2e-6)
    assert torch.isfinite(packed).all()
    torch.testing.assert_close(model(**collate([null]))[0], packed[1])
    order = rng.permutation(5)
    ix = np.stack([rng.permutation(30) for _ in range(5)])

    def perm(x):
        return np.take_along_axis(x[order], ix, axis=1)

    changed = model(**collate([example(perm(scores), perm(dist))]))
    np.testing.assert_allclose(
        changed.detach().numpy()[0], perm(out.detach().numpy()[0]), rtol=1e-4, atol=2e-6
    )
    assert torch.isfinite(Reranker(slope, use_support=False)(**batch)).all()
    print("Passed. Trainable parameters:", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    tests()


def test_features():
    from contacts import contacts, make_pool

    ca = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [25.0, 0.0, 0.0]])
    n = ca + [0.0, 1.0, 0.0]
    c = ca + [1.0, 0.0, 0.0]
    owners = np.tile(np.arange(3), 3)

    def record(rot, shift):
        return contacts(
            *[a @ rot + shift for a in (n, ca, c, np.vstack((ca, n, c)))],
            owners,
            [True, False, False],
            [0, 1, 2],
        )

    a = record(np.eye(3), 0)
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    b = record(rot, [3.0, 4.0, 5.0])
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=1e-6)
    np.testing.assert_allclose(a["dist"], [[5.0, 4.0]])
    np.testing.assert_allclose(a["direction"], [[1.0, 0.0, 0.0, -1.0, 0.0, 0.0]])
    pool = make_pool(np.ones((5, 30)), [a] * 150)
    np.testing.assert_allclose(pool["geom"][:, 8:], 1.0)
    print("Rigid transformation and contact extraction passed.")


if __name__ == "__main__":
    test_features()


def test_fit():
    from fit import fit, score

    pools = [
        example(rng.random((5, 30)), rng.uniform(1, 8, size=(5, 30))) for _ in range(5)
    ]
    y = np.stack([0.2 + pool["iptm"] * 0.3 for pool in pools])
    for epoch, model, loss in fit(pools, y, [1, 1, 1, 2, 3], epochs=2, batch_size=2):
        assert np.isfinite(loss)
        assert np.isfinite(score(model, pools[0])).all()
        np.testing.assert_allclose(
            score(model, pools[0], 0), pools[0]["iptm"] * 0.3, rtol=1e-5
        )
    print("Training and scoring passed.")


if __name__ == "__main__":
    test_fit()
