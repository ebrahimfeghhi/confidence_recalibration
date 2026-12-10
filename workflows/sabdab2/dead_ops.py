"""Freeze and bypass the shipped confidence head's ten zero residual operations."""

from contextlib import nullcontext
from functools import partial

import torch
from lean_readouts import PINNED_BLOCK_SHA, _pin

FLOOR = 1e-30
CANDIDATES = ("tri_mul_out", "tri_mul_in", "tri_att_start", "tri_att_end", "pair_transition")
SHIPPED_OPS = frozenset(
    f"pairformer_stack.blocks.{block}.{name}"
    for block, names in enumerate((
        ("tri_mul_out", "tri_mul_in", "tri_att_start", "tri_att_end"),
        ("tri_att_start", "tri_att_end", "pair_transition"),
        ("tri_att_start", "tri_att_end"),
        ("tri_att_end",),
    )) for name in names
)


RESUME_OPS = SHIPPED_OPS - {
    "pairformer_stack.blocks.0.tri_mul_in",
    "pairformer_stack.blocks.0.tri_mul_out",
}


def _below_floor(module):
    weights = tuple(module.parameters())
    return bool(weights) and all(float(p.detach().abs().max()) < FLOOR for p in weights)


def _residual(module, name, x, multiplication, attention):
    if name.startswith("tri_mul_"):
        return module(x, mask=None, inplace_safe=False, _add_with_inplace=False,
                      triangle_multiplicative=multiplication)
    if name.startswith("tri_att_"):
        return module(x, mask=None, triangle_attention=attention,
                      inplace_safe=False, chunk_size=None)
    return module(x)


def _verify_zero(module, name, inputs, multiplication, attention):
    was_training = module.training
    try:
        with torch.no_grad():
            for training in (False, True):
                module.train(training)
                for scale in (1., 1000.):
                    for dtype in (inputs.dtype, torch.bfloat16):
                        x = (inputs * scale).to(dtype)
                        autocast = (torch.autocast(device_type=x.device.type, dtype=dtype)
                                    if dtype == torch.bfloat16 else nullcontext())
                        with autocast:
                            update = _residual(module, name, x, multiplication, attention)
                        if (update.shape != x.shape or update.dtype != x.dtype
                                or torch.count_nonzero(update).item() != 0):
                            return False
        return True
    finally:
        module.train(was_training)


def verified_modules(head, multiplication, attention, *, candidates=SHIPPED_OPS,
                     required=frozenset()):
    """Probe the actual kernels using the same residual calls as PairformerBlock."""
    blocks = head.pairformer_stack.blocks
    _pin(type(blocks[0]).forward, PINNED_BLOCK_SHA, "PairformerBlock.forward")
    weight = blocks[0].pair_transition.layernorm1.weight
    rng = torch.Generator().manual_seed(20261107)
    # Above 16 tokens, so the configured fused attention path is exercised on GPU.
    inputs = torch.randn(24, 24, head.c_z, generator=rng).to(weight.device, weight.dtype)
    verified = {}
    for i, block in enumerate(blocks):
        for name in CANDIDATES:
            qualified_name = f"pairformer_stack.blocks.{i}.{name}"
            if qualified_name not in candidates:
                continue
            module = getattr(block, name)
            if _below_floor(module) and _verify_zero(module, name, inputs, multiplication, attention):
                verified[qualified_name] = module
    missing = required - verified.keys()
    if missing:
        raise RuntimeError(f"Required dead operations did not verify: {', '.join(sorted(missing))}")
    return verified


def _zero_update(calls, name, x=None, *args, **kwargs):
    if kwargs.get("inplace_safe") or kwargs.get("_add_with_inplace"):
        raise RuntimeError(f"{name}: zero residual cannot replace an in-place update")
    if x is None:
        x = kwargs.get("z", kwargs.get("x"))
    if not torch.is_tensor(x):
        raise RuntimeError(f"{name}: expected a pair representation")
    calls[name] += 1
    return x.new_zeros(()).expand_as(x)


def skip_verified(modules):
    """Replace the residual computations while retaining parameter names and values."""
    calls = dict.fromkeys(modules, 0)
    for name, module in modules.items():
        if any(p.requires_grad for p in module.parameters()):
            raise RuntimeError(f"{name} must be frozen before installing a zero residual")
        for child in module.modules():
            if any((child._forward_hooks, child._forward_pre_hooks,
                    child._backward_hooks, child._backward_pre_hooks)):
                raise RuntimeError(f"{name} has hooks that would be bypassed")
            if isinstance(child, torch.nn.Dropout) and child.p:
                raise RuntimeError(f"{name} has active dropout")
        module.forward = partial(_zero_update, calls, name)
    return calls


def check_training(modules, calls):
    """Confirm the skip reached the training path and the weights are still frozen."""
    for name, module in modules.items():
        if not calls[name]:
            raise RuntimeError(f"{name} was never bypassed during training")
        if any(p.requires_grad for p in module.parameters()) or not _below_floor(module):
            raise RuntimeError(f"{name} changed while its operation was skipped")




def skip_dead_ops_for_eval(model, configs):
    """Probe a fully loaded evaluation checkpoint before replacing its zero residuals."""
    head = model.confidence_head
    if head.training or any(p.requires_grad for p in head.parameters()):
        raise RuntimeError("Dead-operation eval requires a frozen evaluation head")
    modules = verified_modules(head, configs.triangle_multiplicative, configs.triangle_attention)
    skip_verified(modules)
    print(f"Evaluation skips {len(modules)} verified dead operations: "
          f"{', '.join(sorted(modules))}", flush=True)
