#!/usr/bin/env python3
"""LAUNCHER-1770: `--preset exact|fast|max` for moe-cache-server. exact = `--exact` (stock-identical output). fast = today's default (no change). max = per class, the strongest mode that has a passing gate record for this model; any mode without one is left out and said. Pure: no I/O except through the records passed in."""
import moe_cache_approx as ax

PRESETS = ("exact", "fast", "max")

# the order left_out entries are reported in (strongest expert first)
_ORDER = ("fast2", "fast1", "kv8", "spec-exact")


def _left_out_reason(mode, st, kv_ok, expert_used):
    """Why a mode of the max preset is not used. st(mode) -> ax.mode_status; expert_used is the expert mode the result runs (None when nothing approximate is on)."""
    s = st(mode)
    if s == "failed":
        return "its gate record FAILED for this model"
    if s == "unverified":
        return "no gate record for this model"
    if mode in ("fast1", "fast2") and not kv_ok:
        return "needs kv8 (8-bit KV cache), which has no passing gate record for this model"
    if mode == "fast1" and expert_used == "fast2":
        return "a stronger expert mode is used"
    # reachable only when a gate record failed for spec-exact (the one mode verified for every model):
    # the whole preset then collapses to the default plan, so even a verified mode is not used
    return "no passing plan for this model uses it"


def preset_settings(name, model_name, records=None, dense=False):
    """-> dict(preset=name, exact=bool, approx=None|tier name, approx_off=list of mode ids, lines=list of str, left_out=list of (mode_id, reason)).
    Raises ax.ApproxError for an unknown name."""
    if name not in PRESETS:
        raise ax.ApproxError(f"--preset {name}: unknown preset (exact, fast, max)")
    if name == "exact":
        return dict(preset="exact", exact=True, approx=None, approx_off=[], left_out=[],
                    lines=["moe-cache: --preset exact: every speed feature off; the output is the same as plain llama.cpp (= --exact)"])
    if name == "fast":
        return dict(preset="fast", exact=False, approx=None, approx_off=[], left_out=[],
                    lines=["moe-cache: --preset fast: the default plan (every built speed feature that passed its check)"])

    recs = ax.gate_records() if records is None else records
    st = lambda m: ax.mode_status(m, model_name, recs, dense=dense)
    kv_ok = st("kv8") == "verified"
    if st("fast2") == "verified" and kv_ok:
        expert, tier = "fast2", "aggressive"
    elif st("fast1") == "verified" and kv_ok:
        expert, tier = "fast1", "careful"
    else:
        expert, tier = None, "safe"

    tier_modes = ax.TIERS[tier]["modes"]
    off = []
    for m in dict.fromkeys(list(tier_modes) + ([] if kv_ok else ["kv8"])):
        if st(m) != "verified" and m not in off:
            off.append(m)
    remaining = [m for m in tier_modes if m not in off]

    if not remaining:
        approx, off = None, []
        used = set()
        lines = ["moe-cache: --preset max: no accelerator has a passing gate record for this model; the plan is the default (fast)"]
    else:
        approx = tier
        used = set(remaining)
        if expert:
            used.add("kv8")          # --fast already stores the KV cache in 8 bit, so the expert mode covers kv8's class
        lines = ["moe-cache: --preset max: " + tier + " tier (" + ", ".join(remaining) + ")"]

    left_out = [(m, _left_out_reason(m, st, kv_ok, expert if approx else None)) for m in _ORDER if m not in used]
    lines += [f"moe-cache: --preset max: {m} left out: {why}" for m, why in left_out]
    return dict(preset="max", exact=False, approx=approx, approx_off=off, lines=lines, left_out=left_out)
