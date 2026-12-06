"""Drop the blueprint's pair features on a fraction of training units, as ESMFold2 does.

ESMFold2's ConfidenceHead, Algorithm 10 lines 3-4:

    beta ~ Bernoulli(0.8)                      # Drop trunk pair 20% during training
    z_c <- z_c + beta * Linear(z)

and the paper's own reason: "The pair state z_ij is dropped 20% of the time during training to
encourage the model to rely more on x_pred rather than learned features in z_ij which are agnostic
to the final predicted coordinates."

NOTHING IS PATCHED. Protenix already has this exact gate: ConfidenceHead.forward takes
`use_embedding` (confidence.py:142) and, when it is False, does `z_trunk = 0 * z_trunk`
(confidence.py:186-190) -- BEFORE `z_trunk = z_init + z_trunk` at :202. So the blueprint's pair
features go to zero while z_init, Protenix's OuterSum(f_inputs) analogue built from s_inputs at
:198-201, survives, and the pose-distance terms added at :286-305 are untouched. That is
Algorithm 10 line 4 term for term, so this module only decides beta and lets the stock path do it.

WHY NOT GATE z_pair AT memory_efficient_forward. That was the first plan and it is wrong: by then
:202 has already folded z_init into z_trunk, so scaling the argument would zero the f_inputs term
too, which Algorithm 10 explicitly KEEPS. The split only exists upstream of :202.

ONE DRAW PER UNIT, NOT PER POSE. run_unit calls the head once per pose (unit.py:211) with the same
z_trunk every time, because a unit's poses share one blueprint. Drawing per call would hide the
blueprint for some poses of a structure and show it for others, which is not a held-out blueprint
at all -- it would leak through the unit's other poses and make the 20% meaningless. The draw is
therefore made once in run_unit and held for that unit's whole pose loop.

TRAINING ONLY. The draw happens only when the model is in training mode; eval always sees the
blueprint, matching "during training" in both the paper and the algorithm.
"""

import random

_state = {"p": 0.0, "beta": True, "rng": None, "units": 0, "dropped": 0}


def configure(p: float, seed: int) -> None:
    """Arm the drop at rate `p`. p <= 0 disables it and the module becomes a no-op."""
    if p > 1.0:
        raise SystemExit(
            f"STOP: --trunk-pair-drop {p} is a PROBABILITY, not a percentage. ESMFold2's value is "
            f"0.2 (Algorithm 10: beta ~ Bernoulli(0.8), 'Drop trunk pair 20% during training').")
    _state["p"] = max(0.0, float(p))
    _state["beta"] = True
    # Its own stream, so arming this does not shift the unit ORDER that runtime.py draws from
    # random.Random(a.seed). Two arms that differ only by this flag must see the same units in the
    # same order, or the comparison is confounded by the shuffle rather than by the drop.
    _state["rng"] = random.Random((seed * 1_000_003) ^ 0x7D4B9C1)
    _state["units"] = _state["dropped"] = 0


def new_unit(training: bool) -> bool:
    """Draw beta for one unit. Returns use_embedding: True keeps the blueprint, False drops it."""
    if _state["p"] <= 0.0 or not training or _state["rng"] is None:
        _state["beta"] = True
        return True
    _state["units"] += 1
    keep = _state["rng"].random() >= _state["p"]
    _state["beta"] = keep
    if not keep:
        _state["dropped"] += 1
    return keep


def use_embedding() -> bool:
    """The beta drawn for the unit now being scored."""
    return bool(_state["beta"])


def stats() -> tuple[int, int, float]:
    u, d = _state["units"], _state["dropped"]
    return u, d, (d / u if u else 0.0)


def enabled() -> bool:
    return _state["p"] > 0.0
