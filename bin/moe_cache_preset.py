#!/usr/bin/env python3
"""LAUNCHER-1770: `--preset exact|fast|max` for moe-cache-server. exact = `--exact` (stock-identical output). fast = today's default (no change). max = per class, the strongest mode that has a passing gate record for this model; any mode without one is left out and said. Pure: no I/O except through the records passed in."""
import moe_cache_approx as ax

PRESETS = ("exact", "fast", "max")

# the order left_out entries are reported in (strongest expert first)
_ORDER = ("fast2", "fast1", "kv8", "spec-exact")


def _left_out_reason(mode, st, kv_ok, expert_used):
    """Why a mode of the max preset is not used. st(mode) -> ax.mode_status; expert_used is the expert mode the result runs (None when nothing approximate is on)."""
    s = st(mode)
    if s == "off":
        return "your --no-mtp turns it off"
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


def preset_settings(name, model_name, records=None, dense=False, no_mtp=False):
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
    st = lambda m: "off" if (no_mtp and m == "spec-exact") else ax.mode_status(m, model_name, recs, dense=dense)      # --no-mtp: the drafting mode is the user's off (critic N6)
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


# --- P3: `--dry-run --preset ...` prints the llama-server flags that differ from the stock plan, with the source of each pick ---
# llama-server flag -> the launch plan's settings row that decided it (LaunchPlan.to_dict()["settings"]["settings"]: setting, value, source, why)
FLAG_SETTING = {"--n-cpu-moe": "n_cpu_moe", "-ncmoe": "n_cpu_moe", "-ub": "ub", "--ubatch-size": "ub", "-b": "b", "--batch-size": "b", "-c": "context",
                "--ctx-size": "context", "--cache-ram": "cache_ram_mib", "-t": "threads", "--threads": "threads", "-ctk": "kv_type", "-ctv": "kv_type",
                "--cache-type-k": "kv_type", "--cache-type-v": "kv_type", "--load-mode": "load_mode", "-np": "slots", "--parallel": "slots",
                "--spec-type": "mtp", "--spec-draft-n-max": "mtp", "--ctx-checkpoints": "ckpt_reserve_mib"}
SAME_IN_BOTH = ("-m", "--model", "--port", "--host", "--alias")       # the model, the address: never a knob
SAMPLING = ("--temp", "--temperature", "--top-p", "--top-k", "--min-p", "--presence-penalty", "--repeat-penalty")   # set by the launcher's sampling start line (bin/mcinc_rules.py SAMPLING_FLAGS)


def _is_flag(tok):
    return tok.startswith("-") and len(tok) > 1 and not tok[1].isdigit() and tok != "-"


def flag_map(argv):
    """llama-server argv (binary first) -> {flag: value or None}, in order; a repeated flag keeps every value, joined with ' '."""
    out, i = {}, 1
    while i < len(argv):
        f = str(argv[i])
        if _is_flag(f):
            v = None
            if i + 1 < len(argv) and not _is_flag(str(argv[i + 1])):
                v = str(argv[i + 1]); i += 1
            out[f] = v if f not in out else " ".join(x for x in (out[f], v) if x)
        i += 1
    return out


def diff_lines(preset, ours_argv, stock_argv, rows, ours_engine=None, stock_engine=None, notes=()):
    """The `--dry-run --preset` lines: each llama-server flag whose value differs from the stock plan's, with where the pick came from."""
    by = {r.get("setting"): r for r in (rows or [])}
    o, s = flag_map(ours_argv), flag_map(stock_argv)
    lines = [f"moe-cache: --preset {preset} vs stock (plain llama.cpp with your own flags): the llama-server flags that differ"]
    if ours_engine and stock_engine and ours_engine != stock_engine:
        r = by.get("engine")
        lines.append(f"  engine: {ours_engine} (stock: {stock_engine})" + (f"  [{r.get('source')}: {r.get('why')}]" if r else ""))
    n = 0
    for f in list(o) + [f for f in s if f not in o]:
        if f in SAME_IN_BOTH or o.get(f, "<none>") == s.get(f, "<none>"):
            continue
        n += 1
        ov = "(not set)" if f not in o else (o[f] if o[f] is not None else "on")
        sv = "(not set)" if f not in s else (s[f] if s[f] is not None else "on")
        r = by.get(FLAG_SETTING.get(f, ""))
        samp = next((t for t in notes if t.startswith("moe-cache: sampling")), None) if f in SAMPLING else None
        if r:
            src = f"  [{r.get('source')}: {r.get('why')}]"
        elif samp:        # critic a184d6ea N1: the sampling values come from the launcher's sampling line, not a settings row
            src = "  [the launcher's sampling defaults: " + samp[len("moe-cache: "):].split(" (")[0] + "]"
        else:
            src = "  [source not recorded for this flag]"
        lines.append(f"  {f} {ov} (stock: {sv}){src}")
    if not n:
        lines.append("  none: the same llama-server flags as stock")
    return lines


def split_at_separator(argv):
    """(the launcher's own words, the forwarded tail from the first "--" on, the "--" kept) (Codex cfc5c2fa #10)."""
    argv = [str(t) for t in argv]
    i = argv.index("--") if "--" in argv else len(argv)
    return argv[:i], argv[i:]


def without_preset(argv):
    """The launcher's argv with its --preset taken out; words after "--" go to llama-server and are kept as they are (Codex cfc5c2fa #10)."""
    head, tail = split_at_separator(argv)
    out, i = [], 0
    while i < len(head):
        t = head[i]
        if t == "--preset":
            i += 2; continue
        if t.startswith("--preset="):
            i += 1; continue
        out.append(t); i += 1
    return out + tail


def with_launcher_args(argv, more):
    """argv with launcher words added before the "--" separator, so they are not forwarded to llama-server (Codex cfc5c2fa #10)."""
    head, tail = split_at_separator(argv)
    return head + list(more) + tail


def stock_diff(preset, plan, full_argv, parse_server, launch_plan):
    """The diff lines against the --stock plan of the same arguments (same machine facts; nothing printed while it plans)."""
    try:
        a2, e2, v2 = parse_server(with_launcher_args(without_preset(full_argv), ["--stock"]))
        sp = launch_plan(a2, e2, v2, machine=plan.machine, quiet=True)
    except SystemExit as e:
        return [f"moe-cache: --preset {preset} vs stock: the stock plan could not be made for these arguments ({e})"]
    return diff_lines(preset, plan.cmd, sp.cmd, (plan.settings_safe() or {}).get("settings"), plan.engine, sp.engine, [t for t, _ in plan.notes])


def canary_argv(full_argv, final_tier, approx_off, tiers):
    """--preset max stepped down by the start canary (bin/moe_cache.py approx_canary step-down): the same launch with --approx FINAL and the preset's --approx-off for the modes of that tier."""
    off = [m for m in approx_off if m in tiers.get(final_tier, {}).get("modes", [])]      # "exact": every tier failed its canary (critic a184d6ea F1)
    return with_launcher_args(without_preset(full_argv), [x for m in off for x in ("--approx-off", m)] + [f"--approx={final_tier}"])      # before any "--" (Codex cfc5c2fa #10)


def approx_index(argv):
    """The index of the launcher's own --approx word (before any "--"), or None."""
    head, _ = split_at_separator(argv)
    return next((k for k, t in enumerate(head) if t == "--approx" or t.startswith("--approx=")), None)
