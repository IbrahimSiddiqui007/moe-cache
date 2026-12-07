"""Helper for tests that build their own options object: plan values given as plain attributes move to the object's plan state (bin/moe_cache_planstate.py),
where the launcher reads them."""
from moe_cache_planstate import PlanState


def with_state(a):
    st = a.__dict__.get("_plan_state") or a.__dict__.setdefault("_plan_state", PlanState())
    for name in [n for n in vars(a) if n in vars(PlanState)]:
        setattr(st, name, a.__dict__.pop(name))
    return a
