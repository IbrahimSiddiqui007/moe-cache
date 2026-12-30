"""moe_cache_planfile: the launch plan as a data file (planner map fix 3, owner decision 7, rule R19).

For every setting the launcher decides: the value, where it came from, and one plain line of why.
Source is one of: probe (read from this machine at start), measured (a real load or the auto-tune
on this machine), constant (a rule or number of ours, not read from the machine), user (your flag),
llama (llama.cpp's own default; the launcher passes nothing).

Read-only on the plan: it describes what the launcher decided, it changes no decision and no command.
File: <cache dir>/plans/port-<PORT>.json (next to the auto-tune picks in <cache dir>/autotune/), or --plan-file PATH.
"""
import json
import os
import re
import sys
import time

SCHEMA = 1
SOURCES = ("probe", "measured", "constant", "user", "llama")


def _after(args, *names):
    v = None
    for i, x in enumerate(args):
        if x in names and i + 1 < len(args):
            v = args[i + 1]
    return v


def _has(args, *names):
    return any(x in names or any(x.startswith(n + "=") for n in names if n.startswith("--")) for x in args)


_OT_CPU_RE = re.compile(r"blk\\\.\(([0-9|]+)\)\\\.ffn_[^=]*_exps\\\.weight=CPU")


def cpu_expert_layers(cmd, model=None):
    """LAUNCHER-1312: the expert layers the command puts on the CPU with the launcher's own -ot rule (expert placement by use count), [] when it has none.
    The same on Linux and Windows (it only reads the command)."""
    if model:      # ENGINE-1639 / rule 8: with the model file, the layers come from the shared per-tensor helper (planner/gguf_plan.py cpu_override_bytes, the same one the launcher's placement line and the RAM figure use), not from a second matcher
        try:
            here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "planner")
            from moe_cache_syspath import path_first
            path_first(here)      # LAUNCHER-1903, LAUNCHER-1906
            from gguf_plan import cpu_override_bytes
            r = cpu_override_bytes(model, cmd, only_experts=True)
            if r is not None:
                return sorted(r["by_layer"])
        except Exception:
            pass
    out = []
    for i, x in enumerate(cmd):
        v = x.split("=", 1)[1] if x.startswith("--override-tensor=") else (cmd[i + 1] if x in ("-ot", "--override-tensor") and i + 1 < len(cmd) else None)
        m = _OT_CPU_RE.search(v or "")
        if m:
            out += [int(t) for t in m.group(1).split("|") if t.isdigit()]
    return sorted(set(out))


def _row(name, value, source, why):
    if source not in SOURCES:
        raise ValueError(source)
    return {"setting": name, "value": value, "source": source, "why": why, "class": _class(name)}


def _class(name):
    """LAUNCHER-1225 step 2: the setting's answer class (exact / placement / quality / input), planner/never_list.json; "unknown" when the table cannot be read."""
    try:
        here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "planner")
        from moe_cache_syspath import path_first
        path_first(here)      # LAUNCHER-1903, LAUNCHER-1906
        import never_list
        return never_list.answer_class(name)[0]
    except Exception:
        return "unknown"


def planned_free_gib(plan):
    """LAUNCHER-1152: the GPU memory the placement really planned with (a.plan_free_mib, set by the tuner stage: the Windows AMD / Intel room figure, or the driver's figure
    less the vision projector's share), when it differs from the figure the planner's first answer carries; None when they agree or no placement was tuned."""
    mib = getattr(getattr(plan, "a", None), "plan_free_mib", None)
    driver = (plan.planner_info or {}).get("free_vram_GiB")
    # only with a real cause (the room figure, or a projector / MTP head file taken off): else a difference is just a second driver reading a moment later
    cause = getattr(getattr(plan, "a", None), "plan_free_source", None) == "room" or getattr(plan, "mm_bytes", 0)
    if not getattr(plan, "tuned", None) or not mib or not cause or driver is None or abs(mib / 1024 - driver) < 0.05:
        return None
    return round(mib / 1024, 2)


def build(plan):
    """The plan file's content for a finished LaunchPlan (a plain dict, JSON-ready). Describes the plan at start: a load retry may change it later."""
    a, cmd = plan.a, list(plan.cmd)
    uflags = getattr(plan, "user_flags", None) or {}
    uextra = list(getattr(plan, "user_extra", None) or [])
    own = list(getattr(plan, "argv_in", None) or [])          # the launcher's own flags as the user typed them (a.fast / a.stock are also set by defaults)
    cc = getattr(plan, "commit_changed", None) or {}           # what the Windows commit check changed after the plan was made
    tune = plan.autotune or {}
    tuned = plan.tuned or {}
    pl = plan.planner_info or {}
    pick = str(tune.get("picked") or "")
    picked = bool(tune.get("changed")) and tune.get("state") in ("cached", "tuned")
    free = pl.get("free_vram_GiB")
    driver_free, planned = free, planned_free_gib(plan)          # LAUNCHER-1152: the table showed the driver's figure while the plan used the room
    if planned is not None:
        free = planned
    env = dict(plan.env)
    rows = []

    def commit_row(name, value):
        b, f = cc[name]
        return _row(name, value, "probe", f"changed by the Windows memory (commit) check after the plan was made: {b} -> {f} (the commit figure was read at start)")

    # engine
    if _has(own, "--stock"):
        rows.append(_row("engine", plan.engine, "user", "--stock"))
    elif _has(own, "--always-plugin", "--fast", "--hybrid", "--approx"):
        rows.append(_row("engine", plan.engine, "user", "the plugin was asked for (--always-plugin, --fast, --hybrid or --approx)"))
    elif plan.engine == "stock":
        rows.append(_row("engine", "stock", "probe", "the model file plus 1.5 GB fits the RAM this server may use, so plain llama-server (rule of ours, RAM read at start)"))
    elif getattr(a, "partial_offload", False):
        # INKLING-1250 (12-11, review F11): the model fits the RAM; the plugin runs because expert layers stay on the CPU (plugin_for_partial_offload), not "does not fit"
        lw = getattr(a, "loop_check_why", None)
        rows.append(_row("engine", "plugin", "probe", "the model file fits the RAM this server may use, but some expert layers stay on the CPU (n_cpu_moe below): the plugin's "
                         "expert executor runs them (rule of ours; --stock runs plain llama-server)" + (f"; the looped-model switch to plain llama-server was not used: {lw}" if lw else "")))
    else:
        rows.append(_row("engine", "plugin", "probe", "the model file does not fit the RAM this server may use (or a GPU plan needs it): the expert-cache plugin runs (rule of ours, RAM read at start)"))

    # memory figures the plan used
    if free is not None:
        uv = getattr(a, "vram_user", getattr(a, "vram", None))
        why = "your --vram" if uv else "free GPU memory read from the driver at start (before the reserves of the plan)"
        if planned is not None:
            room = getattr(a, "plan_free_source", None) == "room"
            why = ("the GPU memory the placement planned with: " + ("the room figure (what the card really gives beside the other programs, less a growth reserve)" if room else
                   "after the vision projector or MTP head file is taken off") + f"; the figure before that was {driver_free:.2f} GiB" + ("" if uv else ", read from the driver at start"))
        rows.append(_row("free_gpu_gib", free, "user" if uv and (planned is None or getattr(a, "plan_free_source", None) != "room") else "probe", why))
    if plan.avail:
        rows.append(_row("ram_for_server_gib", round(plan.avail / 2**30, 1), "user" if getattr(a, "ram", None) else "probe",
                         "your --ram" if getattr(a, "ram", None) else "RAM available at start, capped by our rule (total minus max(4 GiB, 12.5 %))"))

    # n-cpu-moe
    n = _after(cmd, "--n-cpu-moe", "-ncmoe")
    ot_cpu = cpu_expert_layers(cmd, getattr(plan, "model", None)) if plan.ncmoe_user is None and n in (None, "0") and not _has(uextra, "-ot", "--override-tensor") and not _has(own, "-ot", "--override-tensor") else []
    if ot_cpu:                          # LAUNCHER-1312: --n-cpu-moe says 0 because the planner's layers go in by -ot; the table shows what the command really puts on the CPU
        srcs_ot = {r["source"] for r in tuned.get("inputs", []) if r["setting"] in ("gpu_weights_mib", "gpu_kv_mib", "gpu_compute_mib", "gpu_overhead_mib")}
        rows.append(_row("n_cpu_moe", len(ot_cpu), "measured" if (picked and pick.startswith("ncmoe")) or srcs_ot == {"measured"} else "probe",   # R19: counted from the free GPU memory read at run time, never a constant
                         "expert layers on the CPU, placed by use count with -ot (layers %s; the command's --n-cpu-moe is %s): the planner's count for the free GPU memory (the rows gpu_* below)"
                         % (",".join(map(str, ot_cpu)), n if n is not None else "absent")))
    elif n is None:
        rows.append(_row("n_cpu_moe", None, "llama", "no --n-cpu-moe passed (dense model, or llama.cpp places the layers)"))
    elif getattr(plan, "ncmoe_floor", None) is not None and not ("ncmoe" in uflags or _has(uextra, "--n-cpu-moe", "-ncmoe")):
        rows.append(_row("n_cpu_moe", n, "constant", "the never-slower floor's layer offset for this model shape: llama.cpp's own placement plus the layers "
                         "a win at this -ub backs, measured on our test PC (alternated runs, 2 each), not on your machine (the floor line says the record); --no-floor turns it off"))
    elif plan.ncmoe_user is not None or "ncmoe" in uflags or _has(uextra, "--n-cpu-moe", "-ncmoe"):
        rows.append(_row("n_cpu_moe", n, "user", "your --n-cpu-moe"))
    elif "n_cpu_moe" in cc:
        rows.append(commit_row("n_cpu_moe", n))
    elif picked and pick.startswith("ncmoe"):
        rows.append(_row("n_cpu_moe", n, "measured", f"the auto-tune pick '{pick}' for this model, machine and context (a real load was timed)"))
    elif n == "999":
        rows.append(_row("n_cpu_moe", n, "constant", "all experts on the CPU side: the GPU expert cache or --hybrid holds the hot ones"))
    elif tuned and not any("no GPU memory information" in w for w in tuned.get("why", [])):
        srcs = {r["source"] for r in tuned.get("inputs", []) if r["setting"] in ("gpu_weights_mib", "gpu_kv_mib", "gpu_compute_mib", "gpu_overhead_mib")}
        sizes = ("measured at the last load on this machine" if srcs == {"measured"} else "partly measured at the last load, partly from the header and our tables" if "measured" in srcs
                 # LAUNCHER-1480 (Codex d061ace4 M): the plan's own reason (none recorded yet, a stored load skipped and why, the record off, your --vram), never a guess
                 else f"from the model header and our tables: {tuned['record_miss']}" if tuned.get("record_miss")
                 else "from the model header and our tables: no recorded load was used (no reason was given by the plan)")
        rows.append(_row("n_cpu_moe", n, "measured" if srcs == {"measured"} else "constant" if "constant" in srcs else "probe", "expert layers that fit the free GPU memory" + (f" ({free} GiB)" if free is not None else "")
                         + f" after the other weights, KV cache, compute buffer, overhead and a reserve; sizes {sizes} (the rows gpu_* below)"))
    else:
        rows.append(_row("n_cpu_moe", n, "constant", "all experts on the CPU: no GPU memory figure was read, or the GPU plan could not be made"))
    # what the placement counted (planner map fix 1): each size with where it came from
    if tuned and n is not None and (plan.ncmoe_user is None or getattr(plan, "ncmoe_floor", None) is not None):
        for r in tuned.get("inputs", []):
            rows.append(_row(r["setting"], r["value"], r["source"], r["why"]))
    if n is not None:
        rec_on = os.environ.get("MOE_CACHE_LOAD_RECORD", "1") != "0"
        uv = getattr(a, "vram_user", getattr(a, "vram", None))
        rows.append(_row("load_record", rec_on and not uv, "user" if not rec_on or uv else "constant",
                         "NJAE_LOAD_RECORD=0" if not rec_on else "your --vram: the plan does not learn against a figure you set" if uv else
                         "every load (a real start or an auto-tune probe, with MTP too) stores llama-server's buffer sizes (its log at verbosity 4, extra lines hidden) and a failed GPU allocation for the next plan on this machine, driver and llama.cpp build"))

    # micro-batch
    ub, b = _after(cmd, "-ub", "--ubatch-size"), _after(cmd, "-b", "--batch-size")
    user_b = _has(uextra, "-b", "--batch-size")
    if ub is None:
        rows.append(_row("ub", None, "llama", "no -ub passed: llama.cpp's own micro-batch"))
    else:
        if str(getattr(a, "ub", "auto")).isdigit() or _has(uextra, "-ub", "--ubatch-size"):
            rows.append(_row("ub", ub, "user", "your --ub / -ub"))
        elif "ub" in cc:
            rows.append(commit_row("ub", ub))
        elif picked and pick.startswith("ub"):
            rows.append(_row("ub", ub, "measured", f"the auto-tune pick '{pick}'"))
        elif getattr(a, "loop_ub_step", None) and str(ub) == str(a.loop_ub_step):
            rows.append(_row("ub", ub, "probe", "the looped-model -ub step: -ub 512 left no room for op-offload's copies in the layout measured at 128k (this -ub measured at 128k only: two runs on our test PC, not paired, a forecast; NJAE_LOOP_UB_STEP=0 turns it off)"))
        elif getattr(a, "loop_rule_compact", False) and str(ub) == "128":
            rows.append(_row("ub", ub, "constant", "the looped-model rule's -ub 128 on the plugin engine (v0.3.9 rule), planned with the compact-bias compute buffer (built, not measured on our test PC)"))
        elif tuned:
            rows.append(_row("ub", ub, "probe", "the largest micro-batch from the ladder 4096 / 2048 / 1024 / 512 that fits the free GPU memory (buffer sizes are tables of ours)"))
        else:
            rows.append(_row("ub", ub, "constant", "the default micro-batch of ours"))
    if b is None:
        rows.append(_row("b", None, "llama", "no -b passed: llama.cpp's own batch"))
    elif user_b:
        rows.append(_row("b", b, "user", "your -b"))
    else:
        rows.append(_row("b", b, "constant", "the larger of -ub and 2048 (rule of ours)"))
    # LAUNCHER-1480 (Codex d061ace4 m): the micro-batch llama.cpp really runs with the final command (it caps -ub at -b, default 2048, and -b at the context size),
    # so a comparison can pin it on both arms
    def _n(v):
        return int(v) if str(v or "").isdigit() and int(v) > 0 else None
    eb = _n(b) or _n(os.environ.get("LLAMA_ARG_BATCH"))
    nb = min(_n(_after(cmd, "-c", "--ctx-size")) or 10**9, eb or 2048)
    rows.append(_row("ub_runs", min(nb, _n(ub) or 512), "llama", "the micro-batch llama.cpp runs with this command: the smallest of -ub (default 512), the batch size -b"
                     + (" (LLAMA_ARG_BATCH)" if eb and not _n(b) else "" if _n(b) else " (default 2048)") + " and the context size; pin -ub and -b to compare runs"))

    # KV cache type
    ctk, ctv = _after(cmd, "-ctk", "--cache-type-k"), _after(cmd, "-ctv", "--cache-type-v")
    ek, ev = (os.environ.get(n) or None for n in ("LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V"))
    if (ctk is None and ek) or (ctv is None and ev):          # DeepSeek c203654e sweep: llama-server takes a type the command does not give from its environment
        rows.append(_row("kv_type", f"{ctk or ek or 'f16'}/{ctv or ev or 'f16'}", "user", "your LLAMA_ARG_CACHE_TYPE_K / _V (environment)"))
    elif ctk is None and ctv is None:
        rows.append(_row("kv_type", "f16", "llama", "no KV type passed: llama.cpp's f16 = full precision, the default at every context (owner 2026-12-03); the launcher picks q8_0 itself only when f16 cannot fit the GPU at all (kv-fit row of TOKEN_MODES), or on your --fast=kv / --approx safe"))
    elif _has(uextra, "-ctk", "--cache-type-k", "-ctv", "--cache-type-v"):
        rows.append(_row("kv_type", f"{ctk or 'f16'}/{ctv or 'f16'}", "user", "your -ctk / -ctv"))
    elif "kv_type" in cc:
        rows.append(commit_row("kv_type", f"{ctk}/{ctv}"))
    elif getattr(a, "dense_kv", False):
        rows.append(_row("kv_type", f"{ctk}/{ctv}", "probe", "f16 KV did not fit the free GPU memory next to the model: the next smaller KV type that fits (kv-fit row, owner 2026-12-03)"))
    elif getattr(a, "kv_nofit", None):
        n = a.kv_nofit
        rows.append(_row("kv_type", f"{ctk}/{ctv}", "probe", f"the f16 KV cache does not fit the GPU at all ({n['f16_short_mib']} MiB short with every expert on the CPU: weights besides the experts + KV + compute buffer + reserve, "
                                                          "same inputs as the plan); q8_0 is the smallest step that helps (kv-fit row, owner 2026-12-03; approximate)"))
    elif _has(own, "--fast", "--approx"):
        rows.append(_row("kv_type", f"{ctk}/{ctv}", "user", "8-bit KV cache from your --fast / --approx"))
    else:
        rows.append(_row("kv_type", f"{ctk}/{ctv}", "user", "8-bit KV cache from your --fast=kv / --approx safe"))

    # threads and pinning
    cpumask, thr = _after(cmd, "-C", "--cpu-mask"), _after(cmd, "-t", "--threads")
    if _has(uextra, "-C", "--cpu-mask", "-Cr", "--cpu-range", "-t", "--threads"):
        rows.append(_row("threads", {"cpu_mask": cpumask, "threads": thr}, "user", "your -C / -t after --"))
    elif getattr(a, "leave_room", False) and thr is not None and cpumask is None:
        rows.append(_row("threads", {"cpu_mask": None, "threads": thr}, "constant", "--leave-room: all physical cores but two (read at start) for your own programs"))
    elif cpumask is not None:
        rows.append(_row("threads", {"cpu_mask": cpumask, "threads": thr, "strict": _after(cmd, "--cpu-strict")}, "probe",
                         "hybrid CPU: threads pinned to the performance cores found at start (core layout read from this machine; thread rule of ours)"))
    elif thr is not None:
        rows.append(_row("threads", {"cpu_mask": None, "threads": thr}, "constant", "thread count set by the launcher"))
    else:
        rows.append(_row("threads", None, "llama", "no pinning or thread count passed: llama.cpp's default"))

    # context
    c = _after(cmd, "-c", "--ctx-size")
    if _has(own, "--ctx") or "ctx" in uflags:
        rows.append(_row("context", c, "user", "your --ctx / -c"))
    elif getattr(a, "ctx", None):
        rows.append(_row("context", c, "constant", "the context stored with the model picked by `njae pick`"))
    else:
        rows.append(_row("context", c, "constant", "default context: 65536 with --agent, 8192 otherwise (rule of ours)"))

    # load mode
    lm = _after(cmd, "--load-mode")
    if lm is None:
        rows.append(_row("load_mode", None, "llama", "no --load-mode passed"))
    elif _has(uextra, "--load-mode"):
        rows.append(_row("load_mode", lm, "user", "your --load-mode"))
    elif "load_mode" in cc:
        rows.append(commit_row("load_mode", lm))
    else:
        # LAUNCHER-1691: the stock-path default
        rows.append(_row("load_mode", lm, "constant", "Windows: none on the stock path for a mixture-of-experts model with CPU-side experts whose file fits the RAM; Linux and the plugin path: mmap; dense models switch to none when the weights fit the GPU or RAM is short (rules of ours)"))

    # MTP drafting
    mtp = "draft-mtp" in cmd
    if getattr(a, "mtp", None) is not None:
        asked = "--mtp" if a.mtp else "--no-mtp"
        rows.append(_row("mtp", mtp, "user", asked if mtp == bool(a.mtp) else f"{asked} was asked but not applied (the model has no MTP head, llama-server lacks it, or --exact): see the notes"))
    elif _has(uextra, "--spec-type"):
        rows.append(_row("mtp", mtp, "user", "your --spec-type after --"))
    elif mtp and getattr(a, "approx_spec", False):
        rows.append(_row("mtp", True, "user", "from your --approx tier"))
    elif mtp:
        rows.append(_row("mtp", True, "constant", "on by default: the model has an MTP head and llama-server has draft-mtp (on when its mode-table row is on; off by default since 2026-12-28, a wrong-output guard); --no-mtp turns it off"))
    elif getattr(a, "mtp_fit_off", None):
        rows.append(_row("mtp", False, "probe", f"off: {a.mtp_fit_off}; --mtp keeps it on"))
    else:
        rows.append(_row("mtp", False, "constant", "off: off by default since 2026-12-28 (a wrong-output guard: answers with MTP on differed in a check); also off for no MTP head in the model file, a separate head file, --stock, your own speculation, or a llama-server without draft-mtp (the start line says which); --mtp turns it on"))

    # prompt cache
    cr = _after(cmd, "--cache-ram")
    if cr is None:
        rows.append(_row("cache_ram_mib", None, "llama", "no --cache-ram passed: llama.cpp's default"))
    elif _has(uextra, "--cache-ram", "-cram"):
        rows.append(_row("cache_ram_mib", cr, "user", "your --cache-ram"))
    elif "cache_ram_mib" in cc:
        rows.append(commit_row("cache_ram_mib", cr))
    else:
        rows.append(_row("cache_ram_mib", cr, "constant", "a cap of ours (2048 MiB; 0 on machines with under 16 GB RAM or when the commit check or a NJAE_ setting says so)"))

    # slots
    np_ = _after(cmd, "-np", "--parallel")
    if np_ is None:
        rows.append(_row("slots", None, "llama", "no -np passed: llama.cpp's default"))
    elif _has(uextra, "-np", "--parallel"):
        rows.append(_row("slots", np_, "user", "your -np"))
    elif getattr(a, "spill_locked", False):
        rows.append(_row("slots", np_, "probe", "set by the dense spill rule (-np 1 with -ub 256 / 1024 when a dense model still spills at 128k and up; NJAE_DENSE_SPILL_RULE=0 turns it off)"))
    elif getattr(a, "margin_locked", False) and not getattr(a, "margin_slots_kept", False):      # critic-2 N1 on ebe29f1d: in agent / project mode the margin keeps the slots
        rows.append(_row("slots", np_, "probe", "set with the fit target below by the dense spill margin option (NJAE_DENSE_SPILL_MARGIN=1: the plan is a little over the GPU room; built, not measured on the launch path)"))
    elif picked and pick == "np1":
        rows.append(_row("slots", np_, "measured", "the auto-tune pick 'np1'"))
    else:
        _mode = "project mode" if getattr(a, "project", None) else "agent mode" if getattr(a, "agent", False) else None      # floor-1 12-30: project mode was labelled agent mode
        rows.append(_row("slots", np_, "constant", f"set by the launcher ({_mode})" if _mode else "set by the launcher"))

    # llama.cpp's --fit target (LAUNCHER-1395, critic-fable-2 L3, R19): how much GPU memory --fit keeps free, and where the number came from
    ft = _after(cmd, "-fitt", "--fit-target")
    if ft is None:
        ft = next((x.split("=", 1)[1] for x in cmd if x.startswith(("--fit-target=", "-fitt="))), None)          # critic-opus-21 L4: the = spellings
    if ft is not None:
        if _has(uextra, "-fitt", "--fit-target") or any(x.startswith("-fitt=") for x in uextra):
            rows.append(_row("fit_target_mib", ft, "user", "your -fitt / --fit-target"))
        elif getattr(a, "margin_locked", False):
            rows.append(_row("fit_target_mib", ft, "probe", getattr(a, "dense_margin_source", None) or "the dense spill margin option: llama-server's free figure minus the GPU room of this start"))
        elif getattr(a, "gpu_margin", None) is not None:
            rows.append(_row("fit_target_mib", ft, "user", "your --gpu-margin"))
        else:
            rows.append(_row("fit_target_mib", ft, "constant", "the launcher's own default fit target (at start: a load retry after an out-of-memory adds 512 MiB, the plan file is not rewritten)"))

    # context-checkpoint reserve (LAUNCHER-1650, critic 2eac1dfd C4): the host RAM kept free for llama-server's checkpoints before the expert cache is sized
    if getattr(a, "ckpt_reserve_row", None):
        v, src, why = a.ckpt_reserve_row
        rows.append(_row("ckpt_reserve_mib", int(v), src, why))
    # deep context checkpoints (SERVER-1743): how many, and where the number came from; a row only when the model has checkpoints
    if getattr(a, "deep_ckpt_row", None):
        v, src, why = a.deep_ckpt_row
        rows.append(_row("deep_ckpt", v, src, why))
    # hand-over (CACHE-1421, R21 F13): always a row, with the reason when it is off
    if getattr(a, "handover_on", False):
        rows.append(_row("handover", "on", "probe", "the launcher's hand-over default (on wherever its own check passes: one discrete Vulkan card, experts on the CPU, kit with patches 0099 / 0101 / 0107); measured only on our test PC (Windows, RX 9070 XT, 8k / 64k / 128k, one client, MTP off), this launcher path built, not measured; NJAE_HANDOVER=0 turns it off"))
        rows.append(_row("handover_cap", getattr(a, "handover_cap", None), "user" if getattr(a, "handover_cap_user", False) else "constant", "GGML_SCHED_HANDOVER_MAX_NODES: " + ("your own cap" if getattr(a, "handover_cap_user", False) else "a constant of ours (one Inkling run and one Qwen3.6 arm on our PC, no sweep)")))
    elif env.get("GGML_SCHED_HANDOVER"):
        rows.append(_row("handover", env.get("GGML_SCHED_HANDOVER"), "user", "your own GGML_SCHED_HANDOVER"))
    else:
        rows.append(_row("handover", "off", "constant", getattr(a, "handover_why", None) or "not decided (the hand-over default did not run for this plan)"))

    # n-gram drafting (DECODE-1612): always a row, with the reason when it is off; a speed test reads it (TOOLS-1614: an arm that is not declared drafting must show off)
    if getattr(a, "ngram_on", False):
        rows.append(_row("ngram_spec", "on", "constant", (getattr(a, "ngram_why", "") or "")[:300] + (f"; counted in the expert placement: {getattr(a, 'ngram_moe_bytes', 0) / 2**20:.0f} MiB for all slots (upper bound)" if getattr(a, "ngram_moe_bytes", 0)
           else f"; counted in the GPU plan: {getattr(a, 'ngram_gib_per_slot', 0.0) * 1024:.0f} MiB per slot (upper bound)")))
    elif _has(uextra, "--spec-type") or any(str(x).startswith("--spec-type=") for x in uextra):
        rows.append(_row("ngram_spec", "user", "user", "your own --spec-type"))
    else:
        rows.append(_row("ngram_spec", "off", "constant", getattr(a, "ngram_why", None) or "not decided (the n-gram stage did not run for this plan)"))

    # environment settings that decide speed
    if "GGML_OP_OFFLOAD_MIN_BATCH" in env:
        rows.append(_row("offload_min_batch", env["GGML_OP_OFFLOAD_MIN_BATCH"], "constant", "stock run with CPU expert layers: batches below this stay on the CPU (value of ours, from one small PC)"))
    if "MOE_CACHE_RAM_LOCK" in env:
        rows.append(_row("ram_lock", env["MOE_CACHE_RAM_LOCK"], "measured" if picked and pick == "ramlock" else "user", "keep the model in RAM (the auto-tune pick 'ramlock')" if picked and pick == "ramlock" else "your NJAE_RAM_LOCK setting"))

    return {"schema": SCHEMA, "model": os.path.basename(plan.model), "port": plan.port, "engine": plan.engine, "context": plan.ctx,
            "note": "the plan at start; a load retry (out of memory, bad pick) may change it later",
            "autotune": {"state": tune.get("state"), "picked": tune.get("picked")} if tune else None,
            "settings": rows}


def summary(rec):
    """A short block of lines for the terminal: one line per decided setting."""
    out = ["njae: launch plan (value, where it came from: probe / measured / constant / user / llama):"]
    for r in rec["settings"]:
        if r["value"] is None and r["source"] == "llama":
            continue
        v = json.dumps(r["value"]) if isinstance(r["value"], (dict, bool)) else str(r["value"])
        out.append(f"  {r['setting']:<19} {v:<28} {r['source']:<9} {r['why']}")
    return out


def default_path(cache_dir, port):
    return os.path.join(cache_dir, "plans", f"port-{port}.json")


def write(path, rec):
    """Write the file (private, atomic). Returns True when written; a failure never stops a launch."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
            f.write("\n")
        os.replace(tmp, path)
        return True
    except (OSError, TypeError, ValueError):
        return False


def pid_alive(pid):
    """True when process `pid` runs (or cannot be asked: kept, the safe side)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return True
    if pid <= 0:
        return True
    if os.name == "nt":
        try:
            import ctypes
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.OpenProcess.restype = ctypes.c_void_p
            h = k.OpenProcess(0x1000, False, pid)                 # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return ctypes.get_last_error() == 5               # ERROR_ACCESS_DENIED: it exists
            code = ctypes.c_ulong(0)
            ok = k.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code))
            k.CloseHandle(ctypes.c_void_p(h))
            return not ok or code.value == 259                    # STILL_ACTIVE
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:                                               # EPERM: another user's process
        return True


def sweep_dead(plans_dir, skip=None):
    """LAUNCHER-1765: remove plans/port-*.json files whose launcher (launcher_pid) no longer runs: a launcher ended by SIGKILL or TerminateProcess
    never ran its atexit removal, and its file still said a server runs. Files without launcher_pid (older launchers) are left alone. Returns the removed paths."""
    out = []
    try:
        names = os.listdir(plans_dir)
    except OSError:
        return out
    for n in names:
        if not (n.startswith("port-") and n.endswith(".json")):
            continue
        path = os.path.join(plans_dir, n)
        if skip and os.path.abspath(path) == os.path.abspath(skip):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                pid = json.load(f).get("launcher_pid")
        except (OSError, ValueError, AttributeError):
            continue
        if pid is not None and not pid_alive(pid):
            try:
                os.unlink(path)
                out.append(path)
            except OSError:
                pass
    return out


def _diff_paths(a, b, at=""):
    """Where two JSON values differ (paths like settings[3].value); a NaN is named as such (it never equals itself)."""
    if isinstance(a, float) and a != a:
        return [at + " (NaN)"]
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append("%s.%s (%s)" % (at, k, "added after the write" if k not in a else "removed after the write"))
            else:
                out += _diff_paths(a[k], b[k], "%s.%s" % (at, k))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for n, (x, y) in enumerate(zip(a, b)):
            out += _diff_paths(x, y, "%s[%d]" % (at, n))
        return out
    return [] if a == b else [at or "(whole file)"]


def remove(path, rec):
    """Delete the file when it is still the one this launcher wrote (a newer server on the same port keeps its own). LAUNCHER-1765: a file with
    launcher_pid is this launcher's when the pid is ours; a file without it (older launcher, --plan-file) is compared by content as before. A line says
    where the plan record no longer matched the file (and, with NJAE_DEBUG=1, that it was removed) (main 12-26, rule 8). A delete that fails
    (Windows: likely a scanner or indexer still holding the file) is tried again, 9 tries over about 2 s, and then said in one line, never swallowed.
    Windows CI 51860053148 once left the file with no word; the same code with diagnosis lines removed it in 3 of 3 runs (51874680363), so that
    failure was not reproduced and its cause is not proven: a delete error the old code swallowed is the likely one. Ownership is checked again
    before every try: a launcher restarted on the same port during the retries keeps its new file (critic 63983b8f F1)."""
    def _say(line):
        try:
            sys.stderr.write(line + "\n")
        except Exception:                                # no stderr at exit (pythonw, a closed pipe): nothing to tell (critic f083a44f N1)
            pass
    want = None
    def _owned():
        """(mine, diff) for the file as it is now; (False, None) when it is gone or unreadable."""
        try:
            with open(path, encoding="utf-8") as f:
                cur = json.load(f)
        except (OSError, ValueError):
            return False, None
        diff = _diff_paths(cur, want)
        return (cur.get("launcher_pid") == os.getpid() if isinstance(cur, dict) and "launcher_pid" in cur else not diff), diff
    try:
        want = json.loads(json.dumps(rec))
    except (TypeError, ValueError):
        return
    mine, diff = _owned()
    if not mine:
        return
    err = None
    for n in range(9):                                   # 9 tries, 0.25 s apart: about 2 s
        if n:
            time.sleep(0.25)
            if not _owned()[0]:                          # gone, or another launcher's file now: not ours to delete
                return
        try:
            os.unlink(path)
            err = None
            break
        except FileNotFoundError:
            err = None
            break
        except OSError as e:
            err = e
    name = os.path.basename(path)
    if err is not None:
        _say("njae: plan file NOT removed (%s: %s): delete %s by hand; the next start on this port replaces it" % (name, type(err).__name__, path))
    elif diff or os.environ.get("MOE_CACHE_DEBUG"):      # main 12-26: no extra line on a normal exit; the mismatch always shows, MOE_CACHE_DEBUG=1 shows the removal too
        _say("njae: plan file removed (%s)%s" % (name, "; it no longer matched the plan record at: " + ", ".join(diff[:6]) if diff else ""))
