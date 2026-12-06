"""CPU regression for one seed's centred DockQ and standard PAE gradients."""

import csv
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

EXTRA = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXTRA / "phases"), str(EXTRA / "run_logging"), "/home/ebrahim/Protenix"]
from label_index import sample_index_array
from rank_loss import blueprint_quality_coeffs, iptm_pooled, load_pose_quality


def main():
    with tempfile.TemporaryDirectory() as tmp:
        table = Path(tmp) / "results.csv"
        asym = Path(tmp) / "asym.csv"
        asym.write_text("structure,model_chain,asym_index\nxxxx,A,0\nxxxx,B,1\nxxxx,C,2\n")
        items = [
            ("xxxx_AB", 0, "A+B", 0.16),
            ("xxxx_AB", 100, "A+C", 0.88),
            ("xxxx_AB", 204, "A+B", 0.46),
            ("xxxx_AC", 0, "A+C", 0.69),
            ("xxxx_AC", 100, "A+B", 0.12),
            ("xxxx_AC", 204, "A+C", 0.31),
        ]
        with table.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["structure", "seed", "interface", "pose", "dockq",
                             "dockq_chains", "dockq_chains_known"])
            for seed in (500000, 500001):
                for iface, sample, chains, score in items:
                    writer.writerow(["xxxx", seed, iface, sample,
                                     score if seed == 500000 else 1.0 - score, chains, 1])
            writer.writerow(["xxxx", 500000, "xxxx_AB", 999, ".2", "A+B", 0])
        ifaces = {"xxxx": {"xxxx_AB", "xxxx_AC"}}
        labels, pairs, bad = load_pose_quality(table, asym, ifaces)
        assert bad == 1
        assert pairs["xxxx", 500000, 0] == [("xxxx_AB", 0, 1), ("xxxx_AC", 0, 2)]
        assert pairs["xxxx", 500000, 100] == [("xxxx_AB", 0, 2), ("xxxx_AC", 0, 1)]

    for pool in ("max", "mean"):
        check_objective(labels, pairs, ifaces["xxxx"], pool)
    print("PASS: per-pose OST pairs and sample IDs, separate seeds, exact ranking + PAE gradient")


def check_objective(labels, pairs, ifaces, pool):
    sample_order = sample_index_array({"sample_index": [100, 204, 0]})
    asym_id = torch.arange(3).repeat_interleave(6)
    features = {"asym_id": asym_id, "has_frame": torch.ones_like(asym_id),
                "is_ligand": torch.zeros_like(asym_id), "atom_to_token_idx": torch.arange(18)}
    config = SimpleNamespace(loss=SimpleNamespace(pae=SimpleNamespace(
        min_bin=0.0, max_bin=32.0, no_bins=64)))
    generator = torch.Generator().manual_seed(31)
    logits = torch.randn(3, 18, 18, 64, generator=generator, requires_grad=True)
    # Pose rows are intentionally permuted, with an OST pair swap on sample 100.
    expected_pair = {
        "xxxx_AB": [(0, 2), (0, 1), (0, 1)],
        "xxxx_AC": [(0, 1), (0, 2), (0, 2)],
    }
    expected_target = {"xxxx_AB": [0.88, 0.46, 0.16], "xxxx_AC": [0.12, 0.31, 0.69]}
    rows = []
    with torch.no_grad():
        for pose, sample in enumerate(sample_order):
            scores = {iface: float(iptm_pooled(logits[pose:pose + 1], features, config, (a, b), pool=pool))
                      for iface, a, b in pairs["xxxx", 500000, sample]}
            rows.append({"pose": pose, "sample": sample, "iptm": scores})

    targets = {iface: labels["xxxx", 500000, iface] for iface in ifaces}
    coeffs, measured = blueprint_quality_coeffs(rows, targets)
    other = {iface: labels["xxxx", 500001, iface] for iface in ifaces}
    assert blueprint_quality_coeffs(rows, other)[0] != coeffs

    alpha = 0.7
    expected = 0.0
    replay = 0.0
    for iface, dockq in expected_target.items():
        scores = torch.stack([
            iptm_pooled(logits[pose:pose + 1], features, config, pair, pool=pool)
            for pose, pair in enumerate(expected_pair[iface])])
        target = torch.tensor(dockq)
        residual = (scores - scores.mean()) - (target - target.mean())
        expected += residual.square().mean() / len(expected_target)
    for pose, sample in enumerate(sample_order):
        for iface, a, b in pairs["xxxx", 500000, sample]:
            replay += coeffs[pose, iface] * iptm_pooled(
                logits[pose:pose + 1], features, config, (a, b), pool=pool)
    assert abs(measured - float(expected.detach())) < 1e-7
    standard_pae = torch.nn.functional.cross_entropy(logits.reshape(-1, 64),
                                                     torch.zeros(3 * 18 * 18, dtype=torch.long))
    grad_reference, = torch.autograd.grad(standard_pae + alpha * expected, logits,
                                           retain_graph=True)
    grad_replay, = torch.autograd.grad(standard_pae + alpha * replay, logits,
                                        retain_graph=True)
    grad_standard, = torch.autograd.grad(standard_pae, logits)
    torch.testing.assert_close(grad_replay, grad_reference)
    assert not torch.allclose(grad_replay, grad_standard)
    try:
        blueprint_quality_coeffs([{**rows[0], "iptm": {}}, *rows[1:]], targets)
    except ValueError:
        pass
    else:
        raise AssertionError("The loss accepted an unscored sample")


if __name__ == "__main__":
    main()
