"""Self-test for --trunk-pair-drop: the rate, the per-unit hold, and that the gate IS LIVE.

RUN: /home/ebrahim/Protenix/.venv/bin/python -I phases/trunk_pair_drop_selftest.py

(That interpreter specifically: `python`/`python3` on PATH have no torch.)

THE READOUTS ARE ZERO-INIT, so a freshly built ConfidenceHead emits all-zero PAE whatever its
input, and a naive "does the output change" test passes vacuously -- it reports NO-OP for a gate
that works, or OK for one that does not. Algorithm 10 line 9 says the output linear is zero-init
and Protenix does the same. This test fills the zero parameters first, the way a trained head
would have them, and only then compares.
"""
import os, sys

# NOT openfold: that is the fused CUDA LayerNorm and this test runs on CPU, where it
# raises "input must be a CUDA tensor". The sibling CPU tests set torch; see
# run_logging/test_lean_readouts.py. The earlier openfold line here passed only because the
# variable never reached the kernel, and it would have misled the next person to copy it.
os.environ.setdefault("LAYERNORM_TYPE", "torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import torch
import trunk_pair_drop as TPD

fail = []


def check(name, ok, detail=""):
    print(f"  {'OK  ' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        fail.append(name)


def main():
    TPD.configure(0.2, 1234)
    n = 200_000
    d = sum(0 if TPD.new_unit(True) else 1 for _ in range(n))
    check("drop rate ~= 0.2", abs(d / n - 0.2) < 0.005, f"got {d / n:.4f}")

    TPD.configure(0.5, 7)
    bad = 0
    for _ in range(5000):
        b = TPD.new_unit(True)
        if any(TPD.use_embedding() != b for _ in range(8)):
            bad += 1
    check("beta held across a unit's 8 poses", bad == 0, f"{bad} unit(s) drifted")

    TPD.configure(0.9, 3)
    check("eval mode never drops", all(TPD.new_unit(False) for _ in range(1000)))
    TPD.configure(0.0, 3)
    check("p=0 is a no-op", all(TPD.new_unit(True) for _ in range(1000)))
    try:
        TPD.configure(20, 1)
        check("percentage guard", False, "accepted p=20")
    except SystemExit:
        check("percentage guard rejects p=20", True)

    TPD.configure(0.2, 42); a = [TPD.new_unit(True) for _ in range(500)]
    TPD.configure(0.2, 42); b = [TPD.new_unit(True) for _ in range(500)]
    TPD.configure(0.2, 43); c = [TPD.new_unit(True) for _ in range(500)]
    check("same seed reproducible", a == b)
    check("different seed differs", a != c)

    from protenix.model.modules.confidence import ConfidenceHead
    torch.manual_seed(0)
    C_S, C_Z, C_SI, N = 32, 16, 24, 12
    h = ConfidenceHead(n_blocks=1, c_s=C_S, c_z=C_Z, c_s_inputs=C_SI).eval()
    check("ConfidenceHead.forward takes use_embedding",
          "use_embedding" in __import__("inspect").signature(ConfidenceHead.forward).parameters)
    for _, p in h.named_parameters():
        if p.detach().abs().max() == 0:
            torch.nn.init.normal_(p, std=0.05)
    feat = {"distogram_rep_atom_mask": torch.ones(N, dtype=torch.bool),
            "atom_to_token_idx": torch.arange(N),
            "atom_to_tokatom_idx": torch.zeros(N, dtype=torch.long)}
    s_in, s_tr = torch.randn(N, C_SI), torch.randn(N, C_S)
    z, x = torch.randn(N, N, C_Z), torch.randn(1, N, 3)

    def run(ue, zz):
        with torch.no_grad():
            return h(input_feature_dict=feat, s_inputs=s_in, s_trunk=s_tr, z_trunk=zz.clone(),
                     pair_mask=None, x_pred_coords=x, use_embedding=ue)[1]

    dlive = float((run(True, z) - run(False, z)).abs().max())
    check("gate IS LIVE (changes the PAE logits)", dlive > 0, f"max|diff| {dlive:.4e}")
    dzero = float((run(True, torch.zeros_like(z)) - run(False, torch.zeros_like(z))).abs().max())
    # THE DISCRIMINATING CHECK. If the gate also hit z_init or the pose-distance terms, zeroing
    # z_trunk beforehand would NOT make the two paths identical -- the gate would still be
    # removing something. Bit-identical here is what proves it touches the blueprint pair alone,
    # which is the difference between Algorithm 10 and the wrong implementation that scales
    # z_pair at memory_efficient_forward, after z_init has already been folded in.
    check("touches ONLY the blueprint pair", dzero == 0.0, f"max|diff| {dzero:.3e}")

    # THE WIRING, ASSERTED AGAINST THE LIVE FILE'S SOURCE. Every check above passes with the
    # feature wired into a file no forward pass runs from, which is exactly what happened: the
    # module was perfect and the arm dropped nothing. These three read phase_k_train.py itself.
    live = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase_k_train.py")
    src = open(live).read()
    check("LIVE trainer passes use_embedding to the head",
          "use_embedding=_use_emb," in src,
          "phase_k_train.py never passes it -- the arm would be the control")
    check("LIVE trainer draws beta per unit", "_TPD.new_unit(" in src)
    check("training flag read is confidence_head, not model",
          'getattr(getattr(model, "confidence_head", None), "training", False)' in src
          and 'TPD.new_unit(bool(getattr(model, "training"' not in src,
          "model.training is False all run -- only the subtree is set to train mode")
    check("beta is NOT drawn on score_only pass A", "and not score_only)" in src)

    print(f"\n  {len(fail)} failure(s)" + (": " + ", ".join(fail) if fail else ""))
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
