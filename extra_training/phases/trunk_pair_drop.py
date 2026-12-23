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


def configure(p: float, seed: int, rank: int = 0) -> None:
    """Arm the drop at rate `p`. p == 0 disables it and the module becomes a no-op."""
    p = float(p)
    # SYMMETRIC GUARD. p=20 was refused from the start, but a negative or NaN p used to be clamped
    # to 0 in silence -- the arm would run as a copy of the control with the banner still printed.
    # Anything that is not a probability is a typo, and a typo here is an unfalsifiable arm.
    if not (p == p):
        raise SystemExit("STOP: --trunk-pair-drop is NaN.")
    if p < 0.0 or p > 1.0:
        raise SystemExit(
            f"STOP: --trunk-pair-drop {p} is not a probability in [0, 1]. ESMFold2's value is 0.2 "
            f"(Algorithm 10: beta ~ Bernoulli(0.8), 'Drop trunk pair 20% during training').")
    _state["p"] = p
    _state["beta"] = True
    # ITS OWN STREAM, so arming this cannot shift the unit ORDER drawn from random.Random(a.seed)
    # in runtime.py: two arms differing only in this flag must see the same units in the same
    # order, or the comparison is confounded by the shuffle rather than by the drop.
    #
    # RANK IS IN THE SEED. Every rank gets the same unit count per step, so a rank-independent
    # stream would make rank r's k-th unit draw the same beta as rank 0's k-th: whole optimiser
    # steps would go blueprint-free together instead of 20% of units inside each step.
    _state["rng"] = random.Random(((seed * 1_000_003) ^ 0x7D4B9C1) + 7919 * int(rank))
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


def report(where: str) -> str:
    """The REALISED rate, and a refusal if the flag is armed but nothing was ever dropped.

    THE BANNER IS NOT EVIDENCE. The first version of this feature printed
    'blueprint pair features hidden for 0.2 of units' and dropped exactly zero, twice over: the
    wiring went into phases/trainer/unit.py, which is the dead copy no forward pass runs from, and
    it keyed on model.training, which is False for the whole run because only the confidence_head
    subtree is ever put back into train mode. Both were invisible in run.log, args.json and the run
    spec, all of which record what was REQUESTED. Nothing but the realised count can tell the two
    apart, so it is printed every epoch and a zero is a hard stop rather than a line in a log.
    """
    if _state["p"] <= 0.0:
        return ""
    u, d, r = stats()
    if u > 0 and d == 0:
        raise SystemExit(
            f"STOP: --trunk-pair-drop {_state['p']:g} was armed but {where} dropped the blueprint "
            f"on 0 of {u} unit(s). The flag is not reaching the head, so this arm is the control "
            f"under another name. Check that the LIVE trainer (phases/phase_k_train.py, not "
            f"phases/trainer/) passes use_embedding, and that the training flag read is "
            f"confidence_head.training and not model.training.")
    return (f"TRUNK PAIR DROP {where}: blueprint hidden on {d:,}/{u:,} unit(s) = {r:.4f} "
            f"(requested {_state['p']:g})")


def enabled() -> bool:
    return _state["p"] > 0.0
