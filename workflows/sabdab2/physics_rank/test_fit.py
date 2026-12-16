"""CPU smoke test for a complete cached input, with no optimizer checkpoint writes."""
import argparse
from pathlib import Path

import numpy as np
import torch

from correction import Correction, Pools, fit_scaler, loss, pack, read


def test(work):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    active = read(work/"active.json")
    cache, labels = Path(active["features"]), Path(active["labels"])
    inputs = read(Path(active["inventory"]))["inputs"]
    usable, fallback = (read(work/"audits/preflight/pilot-inputs.json")["first"][i] for i in (0,2))
    pools = Pools(cache, labels, inputs)
    scales = fit_scaler(pools, [usable])
    rows = [pools.load(key) for key in (usable, fallback)]
    data = pack(rows, scales, "cpu")
    model = Correction()
    expected = np.stack([row[0].max(axis=1).reshape(5,30).astype(np.float32) for row in rows])
    np.testing.assert_equal(model(**data).detach().numpy(), expected)
    target = torch.as_tensor(np.stack([row[-1] for row in rows]), dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss(model(**data), target).mean().backward()
        assert model.pair[-1].weight.grad.abs().max() > 0
        optimizer.step()
    with torch.inference_mode():
        fitted = model(**data).numpy()
    np.testing.assert_equal(fitted[1], expected[1])
    assert np.max(np.abs(fitted-expected)) < .05
    print("CPU smoke passed on two complete real cached inputs, with zero-correction parity and fallback.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    test(parser.parse_args().work)
