"""Placement for more than one GPU (PROTOTYPE, avenue 2 of the private multi-model GPU notes; not wired into the launcher yet).

Why: llama.cpp assigns layers to devices by index, in the order of its device list, in proportion to -ts (default: each device's free memory), and
`--n-cpu-moe N` keeps the experts of layers 0..N-1 on the CPU. The launcher plans with ONE card's free memory and passes neither -ts nor --device, so
with two cards the planner counts one card, and the early layers (light: their experts are on the CPU) go to card 0 while the heavy ones pile up on
card 1 (docs of the report, section "what a 2-GPU user gets now").

What this does: fill the cards in order, first the N light layers (experts on the CPU), then the heavy ones, each card up to its own free memory
(minus its compute buffer and reserve; the first card also keeps the long-prompt block, because the plugin runs that block on the first GPU). The
number of layers each card gets is the -ts to pass (llama.cpp splits slot i of L+1 slots (L layers + the output layer) to the card whose cumulative
share is above i/(L+1), so counts that add up to L+1 reproduce the fill exactly). N is the smallest value for which everything fits.

Same arithmetic as gguf_plan.tune() for one card (tests/multigpu_test.py checks that), so a single-GPU machine gets the same answer as today.
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_plan  # noqa: E402

MIB = 1048576


def fill(n_layers, n_cpu_moe, light, heavy, caps):
    """Counts of slots (layers 0..n_layers-1 and the output slot n_layers) per card, filled in card order; None when they do not fit.
    light = bytes of a slot whose experts are on the CPU (also the output slot), heavy = bytes of a slot with its experts on the card (one number, or a list with one
    number per layer: the real expert sizes differ between layers, and gguf_plan.gpu_expert_bytes counts them)."""
    counts = [0] * len(caps)
    dev, used = 0, 0.0
    for i in range(n_layers + 1):
        w = (heavy[i] if isinstance(heavy, (list, tuple)) else heavy) if (i < n_layers and i >= n_cpu_moe) else light
        while dev < len(caps) and used + w > caps[dev]:
            dev, used = dev + 1, 0.0
        if dev >= len(caps):
            return None
        counts[dev] += 1
        used += w
    return counts


def fill_with_draft(n_layers, n_cpu_moe, light, heavy, caps, draft):
    """fill() with `draft` bytes (MTP's draft context, LAUNCHER-813) kept on the card that ends up holding the last slot (the MTP layer and the output layer
    are last, so the draft's KV and compute sit there): tried from the last card down; None when no card can take it."""
    if not draft:
        return fill(n_layers, n_cpu_moe, light, heavy, caps)
    for k in range(len(caps) - 1, -1, -1):
        c2 = list(caps)
        c2[k] -= draft
        counts = fill(n_layers, n_cpu_moe, light, heavy, c2)
        if counts is not None and max(i for i, c in enumerate(counts) if c) == k:
            return counts
    return None


def plan(path, ctx, frees, kv_q8=False, ub=None, reserve_gb=0.5, layout=None, kv=None, compute_mib=None, cut_block=True, mtp=False, mtp_head_loaded=False, mtp_draft_ub=None, mtp_draft_shared=False,
         draft_model=None, draft_mib=None):
    """frees: free bytes per card in the order llama.cpp will list them (pass --device in this order). Returns a dict like gguf_plan.tune() with
    n_cpu_moe, ub, plus tensor_split ("a,b", counts of slots), per_card_gib (planned use per card), ub; or None when no card has memory information.
    layout/kv/compute_mib: for tests (a layout dict as gguf_plan.model_layout returns, KV bytes, the compute buffer in MiB).
    cut_block: tune()'s switch (LAUNCHER-1303/1236): False (--exact, MOE_CACHE_GPU_CHUNKS=0) keeps the first card's full long-prompt block room at every context, as before.
    mtp / mtp_draft_ub / draft_model: MTP drafting and a draft model you gave (LAUNCHER-813): their memory is kept on the card with the last slot (fill_with_draft).
    draft_mib: that memory in MiB (tests)."""
    if not frees:
        return None
    lay = layout or gguf_plan.model_layout(path)
    fit = gguf_plan.loaded_layout(lay, mtp, mtp_head_loaded)
    L, e = fit["n_layers"], fit["expert_bytes_per_layer"]
    if not L or not e:
        return None                                   # dense model: nothing to split by experts (llama.cpp's --fit / llama-fit-params does layers)
    kv = kv if kv is not None else gguf_plan._kv_or_flat(path, ctx, kv_q8)
    # 1) the answer for one pool of memory: what tune() gives for the sum, with each extra card paying its own compute buffer + reserve
    probe = gguf_plan.tune(path, ctx, free=max(frees), kv_q8=kv_q8, want_cache=False, reserve_gb=reserve_gb, ub=ub, cut_block=cut_block, mtp=mtp, mtp_head_loaded=mtp_head_loaded, mtp_draft_ub=mtp_draft_ub, mtp_draft_shared=mtp_draft_shared,
                           draft_model=draft_model) if layout is None else {"ub": ub or 1024, "compute_mib": compute_mib or 400}
    buf = (compute_mib if compute_mib is not None else probe["compute_mib"]) * MIB      # bytes
    u = probe["ub"]
    # the plugin's long-prompt block: tune()'s own function; on the first card only. cut_block False: the full room (ctx None), as tune() keeps it
    block = gguf_plan.long_prompt_block_bytes(lay, u, ctx if cut_block else None, gguf_plan.loop_bias_bytes(ctx, u, gguf_plan.loop_heads(path)) if layout is None else 0)
    caps = [gguf_plan.room_bytes(f, buf / MIB, reserve_gb, block if k == 0 else 0) for k, f in enumerate(frees)]       # tune()'s own subtraction, per card
    light = (gguf_plan.gpu_fixed_weights_bytes(lay, skip_mtp=gguf_plan.skip_mtp_head(lay, mtp, mtp_head_loaded)) + kv) / (L + 1)      # the same fixed part tune() counts (token_embd stays on the CPU), spread over the slots
    by = fit.get("expert_bytes_by_layer") or {}
    expert = [by.get(i, 0) if by else e for i in range(L)]                              # the real size of each layer's experts, as tune() counts them (gpu_expert_bytes)
    heavy = [light + x for x in expert]
    if draft_mib is None:
        draft_mib = ((gguf_plan.mtp_draft_estimate_mib(path, ctx, int(mtp_draft_ub or u), shared=mtp_draft_shared)[0] if mtp else 0)
                     + (gguf_plan.user_draft_mib(draft_model, ctx, u)[0] if draft_model else 0))
    draft = draft_mib * MIB
    for n in range(0, L + 1):
        counts = fill_with_draft(L, n, light, heavy, caps, draft)
        if counts is not None:
            break
    else:
        counts, n = None, L
    why = []
    if counts is None:
        why.append("even without any experts the cards' memory is too small for the rest of the model: all experts stay on the CPU, layers as llama.cpp splits them")
        return {"n_cpu_moe": L, "ub": u, "tensor_split": "", "per_card_gib": [], "gpu_cache_mib": 0, "why": why}
    per = []
    s = 0
    for c in counts:
        per.append(round((c * light + sum(expert[i] for i in range(s, s + c) if n <= i < L)) / 2**30, 2))
        s += c
    used = [k for k, c in enumerate(counts) if c]
    if draft:
        last = max(k for k, c in enumerate(counts) if c)
        per[last] = round(per[last] + draft / 2**30, 2)
    why.append(f"{L - n} of {L} layers of experts on the GPUs; layers per card (of {L + 1} slots incl. the output layer): {counts}; planned use per card GiB: {per}"
               + (f" (incl. {draft_mib:.0f} MiB of draft memory on the last card)" if draft else ""))
    return {"n_cpu_moe": n, "ub": u, "tensor_split": ",".join(str(c) for c in counts), "per_card_gib": per, "cards_used": used, "gpu_cache_mib": 0, "why": why,
            "model_inputs": {"L": L, "light": light, "expert": expert, "counts": counts},      # MULTIGPU-1699 P1: what decode_seconds() needs
            **({"ub_over": probe["ub_over"]} if probe.get("ub_over") else {})}      # LAUNCHER-1480: an asked -ub over-full even on the largest card (launcher warns)


# ---- launcher side (PROTOTYPE, behind `--multi-gpu`; pure functions so a test can fake the devices) ---------------------------------------------------

import re

DEVICE_RE = re.compile(r"^\s+((?:CUDA|Vulkan|ROCm|HIP|SYCL|Metal)\d*): (.+?) \((\d+) MiB, (\d+) MiB free\)", re.M)
MIN_OWN_MIB = 2048                 # a GPU with less memory of its own is an iGPU / display adapter (the rule the Windows branch of the launcher uses)
USER_SPLIT_FLAGS = ("--device", "-dev", "-ts", "--tensor-split", "-sm", "--split-mode", "-mg", "--main-gpu")


def list_cards(listing, own_mib=None):
    """Discrete cards from `llama-server --list-devices` text: [{dev, name, total_mib, free_mib}], largest free memory first (ties keep the listed order).
    One backend only (the one with the most usable cards, then the most free memory): a card that two backends both list (CUDA0 and Vulkan0) is not two
    cards. own_mib: {name: dedicated MiB} (Windows registry), used instead of the listed total, because an iGPU reports shared RAM there."""
    own_mib = own_mib or {}
    cards = []
    for dev, name, total, free in DEVICE_RE.findall(listing or ""):
        name = name.strip()
        own = own_mib.get(name, int(total))
        own = own // 2**20 if own > 2**24 else own            # bytes (registry) or MiB
        if own >= MIN_OWN_MIB:
            cards.append({"dev": dev, "name": name, "total_mib": int(total), "free_mib": int(free), "backend": re.sub(r"\d+$", "", dev)})
    by = {}
    for c in cards:
        by.setdefault(c["backend"], []).append(c)
    if not by:
        return []
    best = max(by.values(), key=lambda cs: (len(cs), sum(c["free_mib"] for c in cs)))
    return sorted(best, key=lambda c: -c["free_mib"])


def skipped_igpus(listing, cards):
    """Listed devices that list_cards left out (names), for the one-line report."""
    used = {c["dev"] for c in cards}
    return [f"{d} ({n.strip()})" for d, n, _, _ in DEVICE_RE.findall(listing or "") if d not in used]


def user_split_flags(extra):
    """The multi-GPU flags the user passed to llama-server after `--` (then their choice stands and nothing is added)."""
    return [x for x in extra if x in USER_SPLIT_FLAGS or any(x.startswith(f + "=") for f in USER_SPLIT_FLAGS if f.startswith("--"))]


CPU_BW_SWEEP = (40.0, 80.0)  # a drop must hold at both of these CPU-path figures (critic 45e23a56 F1)
CPU_BW_GBPS = 80.0          # the CPU's expert path, GB/s: an ASSUMED constant (dual-channel DDR5 class), labelled in the plan line; not measured on the user's machine
DROP_MARGIN = 0.03          # a card is left out only when the model says the rest is at least 3 % faster (the park bar of rule 10) (equal / near-equal / unknown stays today's plan)
BW_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_bandwidth.json")


def spec_bandwidth(name, table=None):
    """Spec-sheet memory bandwidth (GB/s) of a card by its device name, or None (unknown, or a laptop / mobile / Max-Q card, whose figure differs from the desktop card's).
    The longest listed pattern contained in the lower-case name wins. SPEC TABLE, not measured (planner/gpu_bandwidth.json)."""
    n = (name or "").lower()
    if any(w in n for w in ("laptop", "mobile", "max-q", "notebook")):
        return None
    if table is None:
        import json
        try:
            table = json.load(open(BW_FILE, encoding="utf-8")).get("cards", {})
        except (OSError, ValueError):
            return None
    hits = [k for k in table if k in n]
    return float(table[max(hits, key=len)]) if hits else None


def decode_seconds(p, bws, cpu_bw=CPU_BW_GBPS, active=None):
    """MODEL (forecast, decode only; prefill, PCIe hops and the plugin's block are NOT in it): per-token read time of a plan p from plan(): every slot's fixed + KV bytes and
    (for the layers whose experts are on a card) active x expert bytes at that card's bandwidth, plus active x the CPU-side experts at cpu_bw. bws: GB/s per card of p's order.
    active: the share of experts one token reads (expert_used / expert_count); None -> None (unknown model shape: no judgement)."""
    mi = p.get("model_inputs")
    if not mi or not active or any(not b for b in bws):
        return None
    n, L = p["n_cpu_moe"], mi["L"]
    t, i = 0.0, 0
    for k, c in enumerate(mi["counts"]):
        for s in range(i, i + c):
            b = mi["light"] + (active * mi["expert"][s] if n <= s < L else 0.0)
            t += b / (bws[k] * 1e9)
        i += c
    t += sum(active * mi["expert"][s] for s in range(min(n, L))) / (cpu_bw * 1e9)
    return t


def active_share(path):
    """expert_used_count / expert_count from the header; None when unreadable."""
    sh = gguf_plan.model_shape(path)
    try:
        return sh[4] / sh[3] if sh and sh[3] and sh[4] else None
    except (TypeError, ZeroDivisionError):
        return None


def pick_cards(cards, path, ctx, plan_kw, drop=True, table=None, active=None):
    """Which cards to use (MULTIGPU-1699 P1). cards as list_cards gives them (largest free first). Every subset that keeps that order is planned and modelled with
    decode_seconds; the full set (today's plan) stays unless a subset is faster by DROP_MARGIN or more. Unknown bandwidth for any card, an unreadable expert share, drop=False
    or a failing plan: all cards, today's answer exactly. -> (kept cards, plan of kept, note): the note says the source of the numbers and what was left out."""
    full = plan(path, ctx, [c["free_mib"] * MIB for c in cards], **plan_kw)
    if not drop or full is None or not full.get("tensor_split") or len(cards) < 2:
        return cards, full, None
    bws = [spec_bandwidth(c["name"], table) for c in cards]
    a = active if active is not None else active_share(path)
    if a is None or any(b is None for b in bws):
        unk = [c["name"] for c, b in zip(cards, bws) if b is None]
        return cards, full, ("no bandwidth for " + ", ".join(unk) + ": all cards, ordered by free memory" if unk else "unreadable expert share: all cards, ordered by free memory")
    # the CPU path's bandwidth is an assumption (CPU_BW_GBPS) and the sign of a drop depends on it (critic 45e23a56 F1: 4070 Super + 4060 is -3.9 % at 50 GB/s, +7.1 % at 80):
    # a card is left out only when the gain is at least DROP_MARGIN at EVERY CPU figure of CPU_BW_SWEEP
    def gains(p, sub_bws):
        out = []
        for cb in CPU_BW_SWEEP:
            tf, ts = decode_seconds(full, bws, cpu_bw=cb, active=a), decode_seconds(p, sub_bws, cpu_bw=cb, active=a)
            out.append(None if tf is None or ts is None else 1 - ts / tf)
        return out
    best = (0.0, cards, full)
    for r in range(len(cards) - 1, 0, -1):
        for idx in itertools.combinations(range(len(cards)), r):
            sub = [cards[i] for i in idx]
            p = plan(path, ctx, [c["free_mib"] * MIB for c in sub], **plan_kw)
            if p is None or not p.get("tensor_split"):
                continue
            g = gains(p, [bws[i] for i in idx])
            if all(x is not None for x in g) and min(g) > best[0]:
                best = (min(g), sub, p)
    spec = "/".join(f"{b:.0f}" for b in bws)
    if best[1] is not cards and best[0] >= DROP_MARGIN:
        left = [c["name"] for c in cards if c not in best[1]]
        moved = best[2]["n_cpu_moe"] - full["n_cpu_moe"]
        return best[1], best[2], (f"left out {', '.join(left)}: modelled decode at least {100 * best[0]:.1f} % faster without it at every CPU figure of {'/'.join(f'{c:.0f}' for c in CPU_BW_SWEEP)} GB/s "
                                  f"(spec-sheet bandwidth {spec} GB/s; decode only, prefill not modelled; {moved} more expert layers stay on the CPU; a model, not measured)")
    return cards, full, f"all cards kept (spec-sheet bandwidth {spec} GB/s: no card is modelled to slow decode by {100 * DROP_MARGIN:.0f} % or more at every CPU figure of {'/'.join(f'{c:.0f}' for c in CPU_BW_SWEEP)} GB/s)"


def launch_args(cards, path, ctx, kv_q8=False, ub=None, reserve_gb=0.5, cut_block=True, mtp=False, mtp_draft_ub=None, draft_model=None, mtp_head_loaded=False, mtp_draft_shared=False, drop_slow=False):
    """What the launcher adds for 2+ cards: {"n_cpu_moe": N, "args": ["--device", "A,B", "-ts", "a,b"], "line": str}, or {"skip": reason}.
    drop_slow (MULTIGPU-1699 P1): leave out a card the bandwidth model says slows decode (pick_cards); when one card stays, only --device is added."""
    if len(cards) < 2:
        return {"skip": "fewer than two usable cards"}
    kw = dict(kv_q8=kv_q8, ub=ub, reserve_gb=reserve_gb, cut_block=cut_block, mtp=mtp, mtp_draft_ub=mtp_draft_ub, draft_model=draft_model, mtp_head_loaded=mtp_head_loaded, mtp_draft_shared=mtp_draft_shared)
    kept, p, note = pick_cards(cards, path, ctx, kw, drop=True) if drop_slow else (cards, plan(path, ctx, [c["free_mib"] * MIB for c in cards], **kw), None)
    if p is None:
        return {"skip": "no expert layers to place (dense model or unreadable header): llama.cpp splits the layers itself"}
    if not p["tensor_split"]:
        return {"skip": p["why"][0]}
    devs = ",".join(c["dev"] for c in kept)
    split = f" -ts {p['tensor_split']}" if len(kept) > 1 else ""
    return {"n_cpu_moe": p["n_cpu_moe"], "args": ["--device", devs] + (["-ts", p["tensor_split"]] if len(kept) > 1 else []), "plan": p, "kept": kept, "note": note,
            "line": f"--device {devs}{split} --n-cpu-moe {p['n_cpu_moe']}: " + p["why"][0] + (f"; {note}" if note else "")}


# ---- MG2: ask llama.cpp's own llama-fit-params whether the plan fits (PROTOTYPE, behind `--multi-gpu`, only when the tool is found) ----------------------

def parse_fit_print(text):
    """`llama-fit-params --fit-print on` lines 'DEVICE model context compute' (MiB) -> {device: (model, context, compute)}; the Host line and noise are skipped."""
    out = {}
    for line in (text or "").splitlines():
        f = line.split()
        if len(f) == 4 and f[0].lower() != "host" and all(x.isdigit() for x in f[1:]):
            out[f[0]] = (int(f[1]), int(f[2]), int(f[3]))
    return out


def kv_flags(kv):
    """The -ctk / -ctv flags for a KV type as the planner holds it (one rule: gguf_plan.kv_flags)."""
    return gguf_plan.kv_flags(kv)


def fit_check(fit_params, path, ctx, ub, args, n_cpu_moe, cards, kv_q8=False, margin_mib=256, timeout=90, runner=None):
    """Run llama-fit-params with the plan's own flags (--device, -ts, --n-cpu-moe, and the KV types: kv_q8 is the planner's KV type, kv_flags) and compare what llama.cpp itself projects per card (model + context + compute)
    with the card's free memory. -> {"rows": [(dev, projected_mib, free_mib)], "over": [dev, ...]} or None when the tool failed or printed no card.
    runner: for tests, a function (cmd) -> stdout text."""
    cmd = [fit_params, "-m", path, "-c", str(ctx), "-ub", str(ub), "-b", str(max(ub, 2048)), "-ngl", "99", "--n-cpu-moe", str(n_cpu_moe)] + list(args) + ["--fit-print", "on"]
    cmd += kv_flags(kv_q8)
    try:
        if runner is not None:
            text = runner(cmd)
        else:
            import subprocess
            text = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=gguf_plan.fit_env()).stdout       # the planned KV flags only (Codex aa551d2b note 4)
    except Exception:
        return None
    got = parse_fit_print(text)
    rows = [(c["dev"], sum(got[c["dev"]]), c["free_mib"]) for c in cards if c["dev"] in got]
    if not rows:
        return None
    return {"rows": rows, "over": [d for d, need, free in rows if need + margin_mib > free]}
