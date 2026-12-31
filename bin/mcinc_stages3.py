# mcinc_stages3: part of bin/moe_cache.py (block cap, scale and exec guards, GPU cache and prompt-cache fit; CLEANUP-1697 P6), run into its globals
def inkling_loop_stage(a, extra, model, ub, ncmoe, ncmoe_user, stock, ctx=None, tuned=None, ls=None, dense=False):
    """INKLING-SUPPORT-1 (2026-11-21), LOOP-SPEED-1 (2026-11-23): looped models (any arch with <arch>.loop.count > 1 in the GGUF; Inkling 2 Mini today) run their middle
    layers loop.start..loop.end-1 loop.count times with the SAME weights. Three launch choices differ from a normal model:
      1. placement (MoE with experts on the CPU): --n-cpu-moe fills from layer 0, but a loop layer's experts are read loop.count times per token. The CPU side takes the
         once-used layers first (0..start-1, end..n-1), then loop layers from the front: same GPU bytes, bench decode 27.9 vs 20.0 tok/s (laptop RTX 4060, Q2_K_XL, 1.40x,
         5 valid runs vs 7, forecast). A dense looped model gets the same order for its FFN weights in dense_ffn_override (built, not measured: no such model yet).
      2. op-offload (prompt batches of CPU-held weights computed on the GPU): the old rule stands by default (--no-op-offload when anything is on the CPU). With
         NJAE_LOOP_FIT=1 (opt-in until the PC run): ON when llama-server contains PR 32807 (build >= 12642; the bundled b12969 does), OFF for an older or unknown build, where it gives NaN. Without it the CPU computes the prompt for every CPU-held expert layer: laptop 64k
         prefill 77.7 tok/s off (-ub 128) vs 328 on (-ub 256, 1 loop layer on the CPU; Q2_K_XL, n=1, forecast, a build with the compact bias). NOT YET MEASURED ON THE PC
         (item P1, loop-speed-1). NJAE_INKLING_OP_OFFLOAD=1 / =0 forces it on / off. Not decided when nothing is on the CPU (--n-cpu-moe 0).
      3. micro-batch, at ANY placement (all on the GPU too): the relative-position bias is dense on Vulkan (PC buffer lines); on CUDA it was not seen dense in one laptop run
         (n=1, 4k, -ub 2048, -fa on, pinprep b12642), not checked on the bundled build. Dense it is an n_kv x n_tokens x n_head F32 tensor (loop_compute_mib; 2 x 65536 x 2048 x
         24 x 4 B = 24 GiB at 64k -ub 2048). The largest of -ub 512 / 256 / 128 whose estimate, with what op-offload stages, fits in the compute buffer the planner reserved
         for its own micro-batch (tuned["compute_mib"]); 128 when nothing fits or there is no plan. If even -ub 128 does not fit with op-offload's staging, op-offload stays off.
    Not touched: --exact, --cpu-only, the 999 cache placeholder (except a forced NJAE_INKLING_OP_OFFLOAD=0), a placement or batch you chose yourself (--n-cpu-moe, -ot, --ub, -ub,
    --no-op-offload after --); your own -ot at --n-cpu-moe 0 still gets --no-op-offload and the -ub rule. Returns (ub, ncmoe)."""
    if a.exact or a.cpu_only:
        return ub, ncmoe
    # OPT-IN until the PC run P1 (loop-speed-1 critic, R19): MOE_CACHE_LOOP_FIT=1 turns on op-offload by build and the -ub fit; without it the old rule holds
    # (--no-op-offload, -ub 128, loop-aware -ot when experts are on the CPU). Nothing on the CPU (ncmoe 0), a dense looped model and the 999 cache placeholder are NOT decided
    # without MOE_CACHE_LOOP_FIT=1: with no env set the plan is exactly 9114606's (owner 2026-11-23, main24).
    fit_on = loop_fit_on()
    mt = getattr(a, "model_type", None)
    lm = mt.get("loop") if isinstance(mt, dict) else loop_meta(model)
    if not lm:
        return ub, ncmoe
    a.loop_min_batch = None                       # reset: this stage may run again for the same `a`
    a.loop_ot = None                              # LAUNCHER-1866: the -ot rule this stage adds (read by the --hybrid stage to name the looped-model placement)
    if (ncmoe or "") == "999":
        if os.environ.get("MOE_CACHE_INKLING_OP_OFFLOAD", "").strip().lower() in ("0", "false", "no", "off") and not any(x in ("--no-op-offload", "-nopo") for x in extra):
            extra.append("--no-op-offload")       # a forced off is honoured here too (documented: 0 = always add it)
        return ub, ncmoe                          # loop-speed-2 critic: 999 is the placeholder the GPU-cache stage (gpu_cache_stage) still resolves (after this stage unless MOE_CACHE_LOOP_FIT=1); deciding here changed unmeasured picks (CUDA cache path: -ub 2048 + op-offload on -> 128 + off). Old behaviour kept until measured.
    dflt = not dense and loop_default_on(a, extra, model, ls, stock)      # INKLING-1250: compact bias, -ub LOOP_DEFAULT_UB, op-offload on
    if dflt:
        a.loop_locked = True                      # -ub and placement come from the plan's buffer sizes; the tuner's short probe changed nothing here and cost 139 s (PC 12-05)
    if not fit_on and (dense or not (ncmoe or "").isdigit() or ncmoe == "0"):
        return ub, ncmoe                          # owner 2026-11-23 (main24): with no env set the plan is exactly 9114606's; nothing on the CPU / dense is decided only with MOE_CACHE_LOOP_FIT=1 (the PC window decides it)
    arch, n_l, ls_, le_, cnt, n_head = lm
    a.loop_locked = fit_on or dflt                # autotune lock: MOE_CACHE_LOOP_FIT=1 or the compact-bias default
    assumed = "" if arch in LOOP_KNOWN_ARCHS else f" (assumed from Inkling 2: {arch} was never run here)"
    say("njae: note: this model needs a llama.cpp that contains PR 32704 (commit 690b87d; the bundled build b12969 has it); a llama-server from before it answers '!!!!', then use one built with it (LLAMA_SERVER=...)" + assumed)
    own_ot = any(x in ("-ot", "--override-tensor", "--cpu-moe", "-cmoe") or x.startswith("--override-tensor=") for x in extra)
    own_nc = ncmoe_user is not None or a.n_cpu_moe is not None or any(x in ("--n-cpu-moe", "-ncmoe") for x in extra)
    nc = ncmoe if (ncmoe or "").isdigit() else ""
    n = int(nc) if nc else -1
    say(f"njae: arch {arch}: layers {ls_}-{le_ - 1} of {n_l} run {cnt} times with the same weights (read from the GGUF: {arch}.loop.start/end/count)")
    cpu = None                                    # the CPU-held expert layers, when we know them ([] = none)
    try:
        from gguf_plan import model_layout
        by = model_layout(model_parts(model)[0]).get("expert_bytes_by_layer") or {}
    except Exception:
        by = {}
    user_nopo = any(x in ("--no-op-offload", "-nopo") for x in extra)
    force = os.environ.get("MOE_CACHE_INKLING_OP_OFFLOAD", "").strip()
    # INKLING-1250 (128k): may the measured layout be used? Above 64k, our own placement, -ub LOOP_DEFAULT_UB, a plan that kept no staging room, op-offload not decided by you
    ubs = [str(extra[i + 1]) for i, x in enumerate(extra[:-1]) if x in ("-ub", "--ubatch-size")]
    asked = str(getattr(a, "ub", "auto"))
    eff = asked if asked.isdigit() else str(min(int(ub), LOOP_DEFAULT_UB)) if str(ub or "").isdigit() else ""
    a.loop_wide_ok, wide_sums = False, None
    a.loop_wide_sums = a.loop_wide_n_fail = None
    a.loop_wide_room_fail = False
    allowed = int(getattr(a, "loop_ub_step", None) or LOOP_DEFAULT_UB)     # INKLING-1250: the -ub 256 step, set only by _loop_switch_plan
    wide = bool(dflt and loop_wide_ctx(ctx) and arch in LOOP_WIDE_ARCHS and not (own_ot or own_nc or user_nopo or force)
                and eff == str(allowed) and all(u.isdigit() and int(u) >= allowed for u in ubs)
                and isinstance(tuned, dict) and tuned.get("loop_stage_dropped"))
    if dense:
        cpu = []                                  # dense: the FFN placement is dense_ffn_override's (loop-aware); op-offload of RAM-held FFN weights: build rule below
    elif n == 0:
        cpu = [] if not own_ot else None
    elif n >= 999 or (n > n_l and n > 0):
        cpu = list(range(n_l))                    # a GPU-cache plan (999): every expert on the CPU side
    elif not (own_ot or own_nc) and 0 < n <= n_l:
        order = [i for i in range(n_l) if not ls_ <= i < le_] + list(range(ls_, le_))
        cpu = sorted(order[:n])
        src = f"the planner's {n} CPU layers, re-ordered"
        if wide:
            measured = loop_wide_layout(n_l, ls_, le_)
            # the planner puts every once-used layer on the CPU (and none, one or both of the first loop layers): the measured layout keeps up to two more on the CPU than
            # needed. Before 12-11 only "one or two loop layers" counted; with the compute buffer sized by the PC fit (critic m-4) a room 0.15 GiB above the PC's own
            # (13.62 GiB) put 12 there and the launch fell to the plugin, which the same PC measured far slower (prompt about 3.6x, decode +38 % for this layout).
            # the lower bound below len(measured) - 1 was seen only with the PC fit of the compute buffer: without that fit the old range (one or two loop layers) holds (R19)
            _lo = min(len(measured) - 1, n_l - (le_ - ls_)) if getattr(a, "loop_compact_fit", False) else len(measured) - 1
            if _lo <= n <= len(measured):
                a.loop_wide_ok, wide_sums = loop_stage_headroom(tuned, getattr(a, "plan_free_mib", None), getattr(a, "plan_free_source", None), by, measured, (ls_, le_),
                                                                fit=bool(getattr(a, "loop_compact_fit", False)))
                a.loop_wide_sums = wide_sums
                a.loop_wide_room_fail = not a.loop_wide_ok and isinstance(getattr(a, "plan_free_mib", None), (int, float))
                if a.loop_wide_ok:
                    cpu = measured
                    src += "; the layout measured on our test PC" + (f": {len(measured) - n} layer{'s' if len(measured) - n > 1 else ''} more on the CPU than needed here" if n < len(measured) else "")
            else:
                a.loop_wide_n_fail = (f"the planner put {n} expert layers on the CPU at -ub {eff}, the measured layout has {len(measured)} (two loop layers): "
                                      + ("too little GPU room" if n > len(measured) else "more GPU room than the measured case (not measured)"))
                a.loop_wide_room_fail = n > len(measured)
        rx = "blk\\.(" + "|".join(str(i) for i in cpu) + ")\\.ffn_(gate_up|gate|up|down)_exps\\.weight=CPU"
        extra += ["-ot", rx]; a.loop_ot = rx
        say(f"njae: expert placement by use count (source: {src}): experts of layers {','.join(str(i) for i in cpu)} on the CPU, "
            f"the loop layers' experts stay on the GPU as long as they fit (a loop layer is read {cnt}x per token; --n-cpu-moe N or -ot after -- overrides)")
        ncmoe = "0"
    elif not own_ot and 0 < n <= n_l:
        cpu = list(range(n))                      # llama.cpp's own --n-cpu-moe N: layers 0..N-1
    # what op-offload keeps on the GPU while it runs: every expert of the CPU-held LOOP layers (PR 32807 copies all experts of a host weight shared by several nodes); with
    # none, one once-used layer's experts (the largest). Unknown placement (your own -ot): all loop layers counted, which errs high. A guess: the laptop's compute-buffer
    # lines (inkling-speed-1 run_c/run_e) showed far less than this, so it can only make the micro-batch smaller than needed, never bigger.
    loop_cpu = [i for i in (cpu if cpu is not None else range(ls_, le_)) if ls_ <= i < le_]
    staged = sum(by.get(i, 0) for i in loop_cpu) or max([by.get(i, 0) for i in (cpu or []) if not ls_ <= i < le_] or [0])
    budget = tuned.get("compute_mib") if isinstance(tuned, dict) else None
    # LAUNCHER-1303: the planner's compute budget already holds the bias at its own -ub (counted by default since 2026-11-25) and loop_compute_mib uses the same
    # base (loop_base_mib), so a candidate -ub is checked against the whole budget (before: the bias was taken off it, which with a planner -ub of 128 left no room for any)
    ctx_n = int(ctx) if str(ctx or "").isdigit() else 0
    # n_head unknown (0) = nothing to size the bias from = no fit (loop-speed-2 critic); cap=False checks the budget only (the per-tensor cap says nothing about op-offload's staging)
    fits = (lambda u, st, cap=True: n_head > 0 and bool(budget and ctx_n) and (dense or bool(by)) and loop_compute_mib(ctx_n, u, n_head, st) <= budget and (not cap or loop_tensor_ok(ctx_n, u, n_head)))
    on_cpu = fit_on if dense else (cpu is None or bool(cpu))    # anything op-offload could act on; a dense looped model (never run) keeps llama.cpp's default unless MOE_CACHE_LOOP_FIT=1
    opo = False
    if user_nopo:
        why = "your --no-op-offload"
    elif force:
        opo, why = force.lower() not in ("0", "false", "no", "off"), f"NJAE_INKLING_OP_OFFLOAD={force}"
    elif not on_cpu:
        why = None                                # nothing on the CPU: op-offload has nothing to do, llama.cpp's default stands
    elif a.loop_wide_ok:
        opo, why = True, (f"compact-bias default above {LOOP_SWITCH_MAX_CTX} context in the measured layout: op-offload copies CPU-held experts to the GPU and the plan "
                          f"keeps no room for the copies; {wide_sums}; the measured run on our test PC (RX 9070 XT 16 GB, {LOOP_SWITCH_WIDE_CTX} context) fitted; "
                          "128k context quality not measured")
    elif wide_sums:
        why = f"no room for op-offload's copies in the layout measured above {LOOP_SWITCH_MAX_CTX} context: {wide_sums}"
    elif dflt:
        # critic-opus-8 M2: the plan keeps the largest expert TENSOR of the CPU-held layers x margin (gguf_plan.loop_stage_mib_for), not the largest once-used layer (668 MiB)
        _sm = None
        try:
            from gguf_plan import loop_stage_mib_for
            _sm = loop_stage_mib_for(model_parts(model)[0], 0, layers=[i for i in (cpu or []) if not ls_ <= i < le_])
        except Exception:
            _sm = None
        room = int(_sm * 1048576) if _sm else loop_stage_bytes(model)
        if isinstance(tuned, dict) and tuned.get("loop_stage_used_mib") is not None and tuned["loop_stage_used_mib"] > 0:
            room = int(tuned["loop_stage_used_mib"] * 1048576)          # critic-opus-10 L5: what the plan kept free, not a figure recomputed from a CPU set a later stage may have changed
        if _sm and not loop_cpu:
            staged = int(_sm * 1048576)      # nothing but once-used layers on the CPU: the copy is the largest tensor of the FINAL CPU set; room (above) stays the plan's figure, so a later stage that moved layers is caught below (critic-opus-13 low)
        if not by or not room:
            why = "the model's expert sizes could not be read, so op-offload's copies cannot be sized"
        elif isinstance(tuned, dict) and tuned.get("loop_stage_dropped"):
            why = "the plan kept no room for op-offload's copies (a loop layer would be on the CPU)"
        elif staged > room:
            why = (f"loop layers are on the CPU: op-offload would copy {staged / 2**20:.0f} MiB of experts, more than the {room / 2**20:.0f} MiB the plan kept free" if loop_cpu
                   else f"the final CPU set's largest expert tensor ({staged / 2**20:.0f} MiB with its margin) is more than the {room / 2**20:.0f} MiB the plan kept free for op-offload's copies (a later stage changed the CPU layers)")
        else:
            opo, why = True, (f"compact-bias default: llama.cpp b{ls_build_cached(ls)} copies the prompt batches of the CPU-held layers to the GPU; {room / 2**20:.0f} MiB kept free "
                              "for the copy; answers differ from the CPU's: quality checks on our test PC and one laptop are not exact, see NJAE_LOOP_UB in docs/reference/configuration.md")
    elif not fit_on:
        why = "looped-model rule: the staging copy of the shared loop-layer experts can take 4-8 GB and op-offload gave NaN before PR 32807; NJAE_LOOP_FIT=1 tries it on llama.cpp b12642+ (PC test pending)"
    else:
        build = ls_build_cached(ls) if ls else None
        if not build or build < LOOP_OP_OFFLOAD_BUILD:
            why = (f"llama-server build {build}" if build else "llama-server build unknown") + f" is older than b{LOOP_OP_OFFLOAD_BUILD} (PR 32807): op-offload gives NaN there"
        elif dense:
            opo, why = True, f"llama-server b{build} contains PR 32807 (dense looped model: staging not estimated, built, not measured)"
        elif not budget:
            why = "no planner budget to check op-offload's staging against"
        elif not fits(128, staged, cap=False):
            why = f"op-offload would stage {staged / 2**20:.0f} MiB of experts and the compute buffer the planner kept ({budget or '?'} MiB) has no room for it at -ub 128"
        else:
            opo, why = True, f"llama-server b{build} contains PR 32807{assumed}"
    a.loop_opo = bool(opo) and not user_nopo
    a.loop_opo_why = why
    a.loop_cpu_loop = len(loop_cpu) if cpu is not None else None      # INKLING-1250: read by _loop_switch_plan
    if why and not opo and not user_nopo:
        extra.append("--no-op-offload")
    if why and not user_nopo:
        say(f"njae: op-offload {'on' if opo else 'off (--no-op-offload)'} for the looped model (source: {why}; "
            f"{'llama.cpp moves prompt batches of the CPU-held weights to the GPU' if opo else 'llama.cpp computes the prompt of CPU-held layers on the CPU, except where the plugin long-prompt block takes them'}; "
            "NJAE_INKLING_OP_OFFLOAD=1/0 forces it)")
    compact, compact_why = loop_compact_ub(a, ls, extra, loop_meta(model))
    if compact_why and not compact:
        say(f"njae: NJAE_LOOP_UB=compact not used ({compact_why})")
    if dflt and a.ub == "auto" and ub and str(ub).isdigit():
        pick = min(int(ub), LOOP_DEFAULT_UB)
        for i, x in enumerate(extra):
            if x == "-ub" and i + 1 < len(extra):
                extra[i + 1] = str(pick)
        step_txt = (f"; the -ub {pick} step: -ub {LOOP_DEFAULT_UB} left no room for op-offload's copies in the layout measured at 128k (see the looped-model line), measured at 128k only (two runs on our test PC, not paired, a forecast; here context {ctx}); "
                    "NJAE_LOOP_UB_STEP=0 turns the step off") if getattr(a, "loop_ub_step", None) and pick < LOOP_DEFAULT_UB else ""
        say(f"njae: micro-batch -ub {pick} for the looped model (source: compact-bias default, llama.cpp b{ls_build_cached(ls)} on Vulkan builds no dense relative-position "
            f"bias; at most {LOOP_DEFAULT_UB}{step_txt}; --ub N to change, NJAE_LOOP_UB=dense for the old -ub {LOOP_RULE_UB} rule)")
        ub = str(pick)
    elif compact and a.ub == "auto" and ub and str(ub).isdigit():
        pick = min(int(ub), LOOP_COMPACT_MAX_UB)
        for i, x in enumerate(extra):
            if x == "-ub" and i + 1 < len(extra):
                extra[i + 1] = str(pick)
        say(f"njae: micro-batch -ub {pick} for the looped model (source: {compact_why}; --ub N to change)")
        ub = str(pick)
    elif getattr(a, "loop_rule_compact", False) and not fit_on and a.ub == "auto" and ub and str(ub).isdigit():
        # ENGINE-1639: the plugin-engine -ub option that was here is removed: `elif compact` above already takes -ub 1024 on a compact-bias build (DEFAULTS-1613), so it could not be reached
        pick = LOOP_RULE_UB
        for i, x in enumerate(extra):
            if x == "-ub" and i + 1 < len(extra):
                extra[i + 1] = str(pick)
        say(f"njae: micro-batch -ub {pick} for the looped model (source: "
            + (f"looped-model rule of v0.3.9 on this engine, kept (-ub 256 / 512 on this engine not measured at context {ctx}); "
               f"llama.cpp b{ls_build_cached(ls)} on Vulkan with flash attention builds the compact relative-position bias, so the plan sizes its compute buffer at -ub {pick} "
               "without a dense bias buffer (built, not measured on our test PC); --ub N to change, NJAE_LOOP_COMPACT_SIZING=0 for the old sizing") + ")")
        ub = str(pick)
    elif a.ub == "auto" and ub and str(ub).isdigit() and int(ub) > 128:
        st = staged if (opo and not dense) else 0
        if fit_on:
            pick = next((u for u in LOOP_UBS if u <= int(ub) and fits(u, st)), 128)
        else:
            pick = LOOP_RULE_UB
        for i, x in enumerate(extra):
            if x == "-ub" and i + 1 < len(extra):
                extra[i + 1] = str(pick)
        if not fit_on:
            src = "looped-model rule: the relative-position bias is n_kv x n_tokens x n_head F32; NJAE_LOOP_FIT=1 sizes it to the planner's budget (PC test pending)"
            if not loop_compact_sizing_on():
                src += "; NJAE_LOOP_COMPACT_SIZING=0: the plan counts the dense bias (the old sizing), not the compact one"
        elif fits(pick, st):
            src = (f"our estimate {loop_compute_mib(ctx_n, pick, n_head, st):.0f} MiB (dense relative-position bias n_kv x n_tokens x {n_head} heads F32 x2"
                   f"{f' + {st / 2**20:.0f} MiB op-offload staging' if st else ''}) fits the {budget} MiB compute buffer the planner kept for -ub {ub}"
                   + _cap_skip(ctx_n, pick, n_head, st, ub, fits))
        elif not budget or not ctx_n or n_head <= 0:
            src = "the floor: no planner budget or head count to size it from"
        elif not loop_tensor_ok(ctx_n, pick, n_head) and fits(pick, st, cap=False):
            src = f"the floor: one bias tensor would pass the {LOOP_MAX_TENSOR_GIB:g} GiB per-tensor cap ({LOOP_MAX_TENSOR_SRC})"
        else:
            src = f"the floor: even -ub 128 is estimated over the {budget} MiB the planner kept"
        say(f"njae: micro-batch -ub {pick} for the looped model (source: {src}; --ub N to change)")
        ub = str(pick)
    # op-offload only fires for batches >= GGML_OP_OFFLOAD_MIN_BATCH; stock_env_stage sets 512 on the stock engine, which would never be reached at -ub 128/256 (critic)
    if opo and str(ub).isdigit():
        a.loop_min_batch = int(ub)
    return ub, ncmoe


def gpu_chunks_off(env=()):
    """NJAE_GPU_CHUNKS=0 (yours, in the environment or the launch env): the plugin never splits its long-prompt block, so a block room cut below one layer never fits."""
    v = os.environ.get("MOE_CACHE_GPU_CHUNKS")
    for k, x in env or ():
        if k == "MOE_CACHE_GPU_CHUNKS":
            v = x
    return v is not None and c_atoi(v) == 0                  # the plugin reads it with atoi (src/mc_env.h gpu_chunks_value): any text without a number is 0 = never split


def block_cut_on(a, env=()):
    """LAUNCHER-1303/1236: whether the planner may cut the long-prompt block's room below 32k (gguf_plan.tune cut_block). Off with --exact (R19: no new default)
    and with NJAE_GPU_CHUNKS=0 (no split, so a cut block never fits), and (LAUNCHER-1303 c) when the plugin library the plan will load does not read the cap
    (a.plan_lib_nocap, set by block_cap_lib_stage): an older build would keep the full block in room the plan gave to layers."""
    return not getattr(a, "exact", False) and not gpu_chunks_off(env) and not getattr(a, "plan_lib_nocap", False)


def block_cap_lib_stage(a, lib, stock, machine, ctx=None, extra=()):
    """LAUNCHER-1303 (c): after plugin_lib_stage. A plugin library that has no block cap (older build, NJAE_LIB at an old file, unreadable or missing) cannot be told
    the smaller room, so the plan keeps the full room (no cut) and says so once, but only where a cut would have applied (ctx below 32k, no --n-cpu-moe of yours, no --hybrid;
    LAUNCHER-1303 critic pick-3: the line was printed at 64k too). Sets a.plan_lib_nocap."""
    a.plan_lib_nocap = False
    if stock or getattr(a, "exact", False) or gpu_chunks_off() or not lib:
        return
    try:
        ok = machine.lib_has_block_cap(lib)
    except AttributeError:
        ok = True                 # a machine object without the check (older test doubles): nothing is assumed
    if not ok:
        a.plan_lib_nocap = True
        if ctx is not None and ctx >= 32768 or getattr(a, "hybrid", False) or getattr(a, "n_cpu_moe", None) is not None or arg_after(list(extra), "--n-cpu-moe", "-ncmoe") is not None:
            return                # no cut would happen here anyway: nothing to announce
        why = "has no block cap (an older build)" if os.path.isfile(lib) else "was not found or cannot be read"
        say(f"njae: block-room cut off: plugin {lib} {why}; the plan keeps the full long-prompt block room")


def block_cap_stage(env, tuned, stock, ncmoe_user, ncmoe=None, exact=False, extra=(), user_extra=()):
    """LAUNCHER-1303/1236: at a context under 32k the planner keeps less than one expert layer of room for the plugin's long-prompt GPU block (planner/gguf_plan.py
    block_weight_share) and gives the rest to static expert layers. The plugin is told that room (NJAE_GPU_BLOCK_CAP_MIB) so a block never grows into it: it splits instead
    (the driver's free figure can overstate the real room, Windows AMD / Intel). Only for the planner's own placement (not stock, no --n-cpu-moe of yours, no GPU cache) and
    never over a value you set. Same on Linux and Windows. Not with --exact or NJAE_GPU_CHUNKS=0 (the planner keeps the full room then), and only when the --n-cpu-moe
    that runs (ncmoe, after the GPU-cache, hybrid and looped-model stages) is the plan's own: the planner sets block_cap_mib only when the cut frees a layer. Returns env."""
    cap = int((tuned or {}).get("block_cap_mib") or 0)
    if stock or exact or not cap or ncmoe_user is not None or (tuned or {}).get("gpu_cache_mib") or os.environ.get("MOE_CACHE_GPU_BLOCK_CAP_MIB") or env_has(env, "MOE_CACHE_GPU_BLOCK_CAP_MIB"):
        return env
    if gpu_chunks_off(env) or not planner_layers_run(ncmoe, tuned, extra, user_extra):
        return env
    return env + [("MOE_CACHE_GPU_BLOCK_CAP_MIB", str(cap))]


def gpu_others_stage(env, stock):
    """PLUGIN-1928 F3a/F3c (LAUNCHER-1685, PC 12-31; re-added after d5f84227 dropped it for golden churn): the plugin keeps its long-prompt block buffer VRAM-only (patch 0131)
    only where the card keeps a margin free after the block and after other programs' GPU memory; on Windows with no figure it fails safe to the default buffer, which on
    our test PC sat in system memory (n1230night8h item 020: +505 MiB shared, the card 2.1 GiB free). The launcher measures the others for the room (REAL_ROOM["others_mib"],
    Windows counters, this card only) and passes the part llama-server's free figure does not already leave out: the start figure is a fixed budget there (15419 MiB of
    16304 at others 2665 and at 1191, PC 12-31), so card minus that figure is already held back and only the others above it count: max(0, others - (card - free figure)).
    Not for stock, not over a value you set; without a reading (Linux, no counters) nothing is passed and the plugin keeps its own rule. Returns env."""
    oth = REAL_ROOM.get("others_mib")
    if stock or oth is None or os.environ.get("MOE_CACHE_GPU_OTHERS_MIB") or os.environ.get("NJAE_GPU_OTHERS_MIB") or env_has(env, "MOE_CACHE_GPU_OTHERS_MIB"):
        return env
    tot, drv = REAL_ROOM.get("total_mib"), REAL_ROOM.get("driver_mib")
    baked = max(0.0, float(tot) - float(drv)) if tot is not None and drv is not None else 0.0      # no start figure: the full others (the careful side)
    return env + [("MOE_CACHE_GPU_OTHERS_MIB", str(max(0, int(float(oth) - baked))))]


def planner_layers_run(ncmoe, tuned, extra=(), user_extra=()):
    """critic b29399c1 R1, b55c0972 S1: True when the CPU expert layers that really run are the planner's count (tuned n_cpu_moe). Only the launcher's own placement counts:
    with no launcher-made -ot, --n-cpu-moe alone (as before R1); a looped model's stage places the layers by its own -ot with --n-cpu-moe 0, so then its -ot layers plus
    --n-cpu-moe. An -ot of yours (any shape, expert ones too) is left out: the planner's cap stays, the safe side. ncmoe None = no stage changed it."""
    if ncmoe is None:
        return True
    n = running_cpu_layers(ncmoe, extra, user_extra)
    return n is not None and str(n) == str((tuned or {}).get("n_cpu_moe"))


def running_cpu_layers(ncmoe, extra=(), user_extra=()):
    """The count of CPU expert layers the launcher's own placement runs: --n-cpu-moe ncmoe plus the expert layers of a launcher-made -ot (planner_layers_run).
    None when it cannot be read (an -ot of yours is left out, as there)."""
    ots = lambda xs: [str(xs[i + 1]) for i, x in enumerate(list(xs)[:-1]) if str(x) in ("-ot", "--override-tensor")]
    mine = ots(extra)
    for o in ots(user_extra or ()):
        if o in mine:
            mine.remove(o)
    cmd = ["--n-cpu-moe", str(ncmoe)]
    for o in mine:
        cmd += ["-ot", o]
    return floor_facts(type("P", (), {"cmd": cmd})())[0]


def floor_block_off_stage(a, env, tuned, stock, ncmoe=None, extra=(), user_extra=()):
    """LAUNCHER-1646 (critic d76e9601 B1): the floor kept llama.cpp's GPU layers and the room left for the long-prompt block is under the plugin's block headroom
    (planner/gguf_plan.py BLOCK_HEADROOM_MIN_MIB, src/mc_headroom.h mchead::MIN): such a block never runs on the GPU, so it is switched off (NJAE_GPU_MIN_TOKENS=0)
    and the floor line says so (a.floor_block_off). Never over a NJAE_GPU_MIN_TOKENS of yours, and only for the --n-cpu-moe the planner chose. Returns env."""
    a.floor_block_off = False
    if not stock and (tuned or {}).get("floor_block_forecast") and planner_layers_run(ncmoe, tuned, extra, user_extra):
        # LAUNCHER-1920 (rules 6 and 8): with no compute buffer measured on this machine the floor keeps the block on, capped, where a measured figure would switch it off
        say(f"njae: long-prompt GPU block capped at {tuned.get('block_cap_mib')} MiB (compute buffer from our table, not yet measured here; "
            "the plugin checks free GPU memory per block)")
    if stock or not (tuned or {}).get("floor_block_off") or not planner_layers_run(ncmoe, tuned, extra, user_extra):
        return env
    if any(k == "MOE_CACHE_GPU_MIN_TOKENS" and v == "0" for k, v in env) or os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "").strip() == "0":
        a.floor_block_off = True                      # already off (your --no-op-offload or your 0): the floor line says so
        return env
    if os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "").strip():       # a blank one is unset for the plugin too (src/mc_env.h)
        # critic b29399c1 R2 (main 12-23): your MOE_CACHE_GPU_MIN_TOKENS keeps the block on; it is capped to the room left (unless your own cap stands), and the start says the risk
        return user_min_tokens_warn(env, int((tuned or {}).get("floor_block_mib") or 0), "after llama.cpp's GPU layers", "the floor")
    a.floor_block_off = True
    return [(k, v) for k, v in env if k != "MOE_CACHE_GPU_MIN_TOKENS"] + [("MOE_CACHE_GPU_MIN_TOKENS", "0")]


BLOCK_HEADROOM_MIN_MIB_LAUNCHER = 128    # = planner/gguf_plan.py BLOCK_HEADROOM_MIN_MIB = src/mc_headroom.h mchead::MIN (tests/floor_test.py checks all three)
PLUGIN_GPU_MIN_TOKENS = 32      # the plugin's own default for MOE_CACHE_GPU_MIN_TOKENS (src/mc_state_gpu.h, gpu_min_tokens); tests/inkling_loop_test.py checks they agree


def plugin_no_op_offload_stage(a, env, user_extra, stock, extra=()):
    """Plugin long-prompt block ignored llama.cpp's --no-op-offload (docs/reference/techniques.md, LOOP-SPEED-2): the plugin runs the expert block of every batch of NJAE_GPU_MIN_TOKENS+ tokens
    on the GPU itself. A --no-op-offload (or -nopo) YOU gave after `--` now also switches that block off (NJAE_GPU_MIN_TOKENS=0 = never, src/mc_state_gpu.h), so the flag means
    the same with and without the plugin. Our own --no-op-offload (the looped-model rule) does not: that launch keeps its measured speed. Not with --hybrid (the block is its mechanism),
    not for stock runs, and a NJAE_GPU_MIN_TOKENS you set wins.
    LAUNCHER-1464 (critic, finding 1): the plugin now reads --no-op-offload and GGML_OP_OFFLOAD_MIN_BATCH from the server's own command line and environment (src/mc_env.h,
    gpu_min_tokens_rule), so it cannot tell a flag the launcher added for its own reasons from yours. The launcher's own --no-op-offload (the looped-model rule, in `extra`
    but not in user_extra) and its own GGML_OP_OFFLOAD_MIN_BATCH (the prompt-offload prototype) therefore come with NJAE_GPU_MIN_TOKENS at the plugin's default, which
    wins in the plugin: those launches keep the block where it was measured. Returns env."""
    if stock or os.environ.get("MOE_CACHE_GPU_MIN_TOKENS"):
        return env
    user_nopo = any(x in ("--no-op-offload", "-nopo") for x in user_extra)
    if not user_nopo or a.hybrid:
        ours_nopo = not user_nopo and any(x in ("--no-op-offload", "-nopo") for x in extra)
        ours_min_batch = env_has(env, "GGML_OP_OFFLOAD_MIN_BATCH") and not os.environ.get("GGML_OP_OFFLOAD_MIN_BATCH")
        if (ours_nopo or ours_min_batch) and not env_has(env, "MOE_CACHE_GPU_MIN_TOKENS"):
            return env + [("MOE_CACHE_GPU_MIN_TOKENS", str(PLUGIN_GPU_MIN_TOKENS))]
        return env
    if not getattr(a, "scale_guard", False):          # ENGINE-1652 S8: the guard's own line says the block is off; no second line inviting to switch it back on
        say("njae: your --no-op-offload also turns off the plugin's long-prompt GPU block (NJAE_GPU_MIN_TOKENS=0; before, the plugin ignored the flag); "
            "set NJAE_GPU_MIN_TOKENS yourself to keep the block")
    return [(k, v) for k, v in env if k != "MOE_CACHE_GPU_MIN_TOKENS"] + [("MOE_CACHE_GPU_MIN_TOKENS", "0")]


def expert_scale_tensors(model):
    """ENGINE-1652: how many expert tensors of this GGUF carry a per-expert (or per-channel) scale: a `*_exps.scale` (scale_as, src[3]) or `*_exps.input_scale`
    (scale_b, src[4]) tensor with more than one value (NVFP4 experts: [n_expert] F32, Inkling 2 Mini layers 0-19). Read from the tensor table's shapes (D2: the
    byte gap to the next tensor is padded to the file's alignment, so a one-value scale would look bigger), not keyed on a model or type name. A one-value scale
    is the same for every expert and does not count. 0 for any other model; None when the header cannot be read (the caller says so)."""
    try:
        planner_path()
        from gguf_plan import read_tensor_shapes
        n = 0
        for part in model_parts(model):
            for name, dims in read_tensor_shapes(part):
                if "_exps." in name and name.endswith((".scale", ".input_scale")):
                    prod = 1
                    for d in dims:
                        prod *= int(d)
                    n += prod > 1
        return n
    except Exception:
        return None


def min_tokens_env():
    """ENGINE-1652 N2: NJAE_GPU_MIN_TOKENS as the plugin reads it: trimmed (blank or spaces = unset, src/mc_env.h is_set), a leading + or - and digits
    (strtol). -> (set, value): (False, None) unset; (True, int) a number; (True, None) set to text the plugin does not read as a number."""
    v = (os.environ.get("MOE_CACHE_GPU_MIN_TOKENS") or "").strip()
    if not v:
        return False, None
    m = re.match(r"^[+-]?[0-9]+", v)
    return True, (int(m.group(0)) if m else None)


def guard_models(model, extra=(), a=None):
    """ENGINE-1652 (critic D5a): the files whose experts the plugin may run: the model's own parts, your draft model (-md / --model-draft / --spec-draft-model,
    config and environment as llama-server resolves them) and the MTP head file the launcher adds (mtp_sidecar). Missing files are left out."""
    out = [model] if model else []
    try:
        md, _ = resolve_draft_model(list(extra or ()), os.environ)
        if md and os.path.isfile(md):
            out.append(md)
    except Exception:
        pass
    try:
        side = mtp_sidecar(model) if model and getattr(a, "mtp", None) else None
        if side and os.path.isfile(side[0]):
            out.append(side[0])
    except Exception:
        pass
    return out


def scale_state(model, extra=(), a=None):
    """-> "scaled", "unknown" (a tensor table that could not be read: the guard takes the safe side) or "none", over guard_models."""
    st = "none"
    for f in guard_models(model, extra, a):
        n = expert_scale_tensors(f)
        if n is None:
            st = "unknown"
        elif n > 0:
            return "scaled"
    return st


def scale_guard_needed(model, lib, stock, extra=(), a=None):
    """ENGINE-1652: True when the launcher must turn the plugin's long-prompt GPU block off for this model: not stock, the model's experts carry per-expert
    scales (expert_scale_tensors), the plugin library is not one that packs them (lib_has_scale_pack, S7), and no NJAE_GPU_MIN_TOKENS of yours. An
    unreadable tensor table counts as scaled (safe side: right answers, slower prompts)."""
    if stock or min_tokens_env()[0]:
        return False
    return scale_state(model, extra, a) != "none" and not lib_has_scale_pack(lib)


def exec_env():
    """Your NJAE_EXEC, trimmed ("" = unset)."""
    return (os.environ.get("MOE_CACHE_EXEC") or "").strip()


def exec_user_on():
    """ENGINE-1652 W3: False when your NJAE_EXEC turns the plugin's CPU executor off (read as the plugin reads it, exec_value_on); True when unset or on."""
    v = exec_env()
    return True if not v else exec_value_on(v)


def exec_guard_needed(model, lib, stock, extra=(), a=None):
    """ENGINE-1652 (critic 0c7b64ee E1): the plugin's CPU executor off (NJAE_EXEC=0), decided apart from the block: not stock, the experts carry
    per-expert scales (or the table is unreadable), the library is not a fixed one (lib_has_scale_pack), and no NJAE_EXEC of yours. Your
    NJAE_GPU_MIN_TOKENS does not change it: the executor runs decode, not the long-prompt block."""
    if stock or exec_env():
        return False
    return scale_state(model, extra, a) != "none" and not lib_has_scale_pack(lib)


def exec_value_on(v):
    """critic 27b39530 F2: NJAE_EXEC as the plugin's flag_value reads it (src/mc_env.h): off / false / no, or a whole number of 0 or less ("-1", "00")
    are off; on / true / yes, a number over 0 and any other text are on."""
    t = (v or "").strip().lower()
    if t in ("off", "false", "no"):
        return False
    if t in ("on", "true", "yes"):
        return True
    if re.fullmatch(r"[+-]?[0-9]+", t):
        return int(t) > 0
    return True


def exec_user_warning(model, lib, stock, extra=(), a=None):
    """E2: the WARNING when YOUR NJAE_EXEC keeps the executor on for a model whose experts carry per-expert scales. None otherwise (also for your 0 / off)."""
    v = exec_env()
    if stock or not v or not exec_value_on(v):
        return None
    if scale_state(model, extra, a) == "none" or lib_has_scale_pack(lib):
        return None
    return (f"njae: WARNING: your NJAE_EXEC={v} keeps the plugin's CPU executor on for this model, whose experts carry per-expert scales: "
            "the executor never applies them, so the expert layers it computes give wrong answers with this plugin build; unset it")


def exec_guard_line(unknown=False):
    """The executor's own line, when the block is not part of it (your NJAE_GPU_MIN_TOKENS, or --cpu-only: E1, E3)."""
    why = ("this model's tensor table could not be read, so whether its experts carry per-expert scales is unknown: off to be safe"
           if unknown else "its experts carry per-expert scales, which the executor never applies")
    return (f"njae: the plugin's CPU executor is off for this model (NJAE_EXEC=0): {why}; llama.cpp's own CPU kernels compute "
            "the experts (decode speed with them not measured); a NJAE_EXEC you set wins")


def cpu_side_experts(ncmoe, extra):
    """ENGINE-1652 N1: whether any expert stays on the CPU side in the final placement: --n-cpu-moe over 0 (999 = all), --cpu-moe, or an -ot /
    --override-tensor that puts expert tensors (_exps / _chexps) on the CPU (the looped-model rule's placement is such an -ot with --n-cpu-moe 0)."""
    if ncmoe is not None and str(ncmoe).strip() not in ("", "0"):
        return True
    ex = list(extra or ())
    for i, x in enumerate(ex):
        if x in ("--cpu-moe", "-cmoe"):
            return True
        val = ex[i + 1] if x in ("-ot", "--override-tensor") and i + 1 < len(ex) else (x.split("=", 1)[1] if x.startswith("--override-tensor=") else None)
        if val is not None and any("exps" in part and part.rstrip().endswith("=CPU") for part in str(val).split(",")):
            return True
    return False


def scale_guard_line(a=None, n_cpu_side=True, unknown=False, exec_off=True):
    """The one start line of the guard (S3, S5): what is off, why, what it costs, how to override. a: the launch args (for --hybrid), n_cpu_side: whether any
    expert stays on the CPU side (only then are prompts slower)."""
    cost = "prompt batches of the experts on the CPU side run on the CPU and are slower" if n_cpu_side else "no expert is on the CPU side, so nothing is slower"
    hyb = "; --hybrid's GPU bank is off too (it has the same flaw)" if getattr(a, "hybrid", False) else ""
    why = ("this model's tensor table could not be read, so whether its experts carry per-expert scales, which this plugin build reads wrongly on the GPU "
           "is unknown: off to be safe") if unknown else \
          "its experts carry per-expert scales, which this plugin build reads wrongly on the GPU"
    ex = "; the plugin's CPU executor is off too (NJAE_EXEC=0: it drops the scales; llama.cpp's own CPU kernels run the experts, decode speed with them not measured)" if exec_off else ""
    return f"njae: long-prompt GPU block off for this model (NJAE_GPU_MIN_TOKENS=0): {why}{hyb}{ex}; {cost}; a NJAE_GPU_MIN_TOKENS you set wins"


def scale_guard_warning(model, lib, stock, extra=(), a=None):
    """S2: the WARNING when YOUR NJAE_GPU_MIN_TOKENS (over 0) keeps the block on for a model it gives wrong answers on. None when it does not apply
    (also with NJAE_GPU_PACK=0, which uploads whole tensors and is right, L12)."""
    is_set, n_ = min_tokens_env()
    v = (os.environ.get("MOE_CACHE_GPU_MIN_TOKENS") or "").strip()
    if stock or not is_set or (n_ is not None and n_ <= 0) or (os.environ.get("MOE_CACHE_GPU_PACK") or "").strip() == "0":
        return None
    if scale_state(model) == "none" or lib_has_scale_pack(lib):
        return None
    return (f"njae: WARNING: your NJAE_GPU_MIN_TOKENS={v} keeps the long-prompt GPU block on for this model, whose experts carry per-expert scales "
            "on which this plugin build gives wrong answers; unset it, or set NJAE_GPU_PACK=0 as well")


def scale_guard_note(model, lib, stock, extra=(), a=None):
    """ENGINE-1652: the two guard decisions and their lines. -> (block_off, exec_off, lines): the block's line (with the executor clause when both), or the
    executor's own line (E1), then the WARNINGs for your own values that keep a wrong path on (S2, E2)."""
    block = scale_guard_needed(model, lib, stock, extra, a)
    exe = exec_guard_needed(model, lib, stock, extra, a)
    unknown = (block or exe) and scale_state(model, extra, a) == "unknown"
    lines = []
    if block:
        lines.append(scale_guard_line(a, unknown=unknown, exec_off=exe))
    elif exe:
        lines.append(exec_guard_line(unknown))
    if not block:
        w = scale_guard_warning(model, lib, stock, extra, a)
        if w:
            lines.append(w)
    w = exec_user_warning(model, lib, stock, extra, a)
    if w:
        lines.append(w)
    return block, exe, lines


def guard_pairs(env, block=True, exe=True):
    """ENGINE-1652: the guard's settings on an environment list: the long-prompt GPU block off (NJAE_GPU_MIN_TOKENS=0) and / or the plugin's own CPU
    executor off (NJAE_EXEC=0; critic 8ac795f5 B1: it never applies MUL_MAT_ID's scales, and it runs by default for Q2_0 / IQ experts, for --hybrid
    and --fast), so llama.cpp's own CPU kernels compute the experts. Each is decided apart (E1); a value of yours is never replaced."""
    out = list(env)
    if block:
        out = [(k, v) for k, v in out if k != "MOE_CACHE_GPU_MIN_TOKENS"] + [("MOE_CACHE_GPU_MIN_TOKENS", "0")]
    if exe and not exec_env():
        out = [(k, v) for k, v in out if k != "MOE_CACHE_EXEC"] + [("MOE_CACHE_EXEC", "0")]
    return out


def plugin_load_env(ls, lib, method, model, stock=False, machine=None, say_line=True, notes=None, exact=False):
    """ENGINE-1652 (B1): the one way a plugin start gets its load environment: load_env plus the expert-scale guard (block and executor, each decided apart)
    and its lines. Every plugin start goes through here (server via memory_env_stage, learn, check / doctor, diffusion); tests/scale_guard_plan_test.py fails
    when bin/ calls load_env anywhere else. ENGINE-1863 round 3: libmoe-cache-exit.so on LD_PRELOAD (exit_preload) and its line, in both load modes.
    Returns (load, method)."""
    load, method = (machine.load_env if machine is not None else load_env)(ls, lib, method)
    load, exit_line = exit_preload(load, lib, exact=exact, nvidia=machine.nvidia_driver() if machine is not None else None)      # ENGINE-1863 round 3: the wrapper that leaves right after main returns; the driver fact through the Machine (fixed in tests)
    if exit_line is not None:
        if notes is not None:
            notes.append(exit_line)
        else:
            say(exit_line)          # also with say_line=False (a server start): main's condition, one line when the exit library is missing
    if not model:                  # no model (a device probe): nothing to guard
        return load, method
    block, exe, lines = scale_guard_note(model, lib, stock)
    load = guard_pairs(load, block, exe)
    for line in lines:
        if notes is not None:          # N6: a caller without side effects (diffusion_plan) gets the lines back
            notes.append(line)
        elif say_line:
            say(line)
    return load, method


def scale_block_guard_stage(env, model, stock, scaled=None, a=None, n_cpu_side=True, lib=None, ncmoe=None, extra=()):
    """Interim guard (ENGINE-1652): when the model's experts carry a per-expert scale (NVFP4; expert_scale_tensors), the
    plugin's long-prompt GPU block gives WRONG output: it uploads only the used experts and renumbers their ids but uploads the scale unchanged, so the GPU reads
    another expert's scale. Measured on Inkling 2 Mini (perplexity KL check against stock, laptop RTX 4060 Laptop, b12969): KLD 1.19-1.62, the same top token 51-57 %,
    in the experimental and the track 3 plugin alike; block off KLD 0.003 and 98 %; the task check 118 of 202 right against stock's 153. Models without expert
    scales (Qwen) match stock's own GPU path exactly (prefill-1 fair KL). The launcher turns the block off (NJAE_GPU_MIN_TOKENS=0) for such models and says
    so, once, as the last word on the variable (after the looped-model rule's 32, --fast's 64 and the --no-op-offload stage). It switches itself off for a plugin
    build that packs the scales (lib_has_scale_pack, S7). A NJAE_GPU_MIN_TOKENS you set yourself wins, with a WARNING (S2). Not for stock runs. `scaled`
    overrides the decision (tests); else a.scale_guard (set once in _launch_plan) or scale_guard_needed. Returns env."""
    if stock:
        return env
    if scaled is not None:          # tests: the model is (not) scaled; the two decisions follow your values as at a real start
        exe = bool(scaled) and not exec_env()
    elif a is not None and hasattr(a, "exec_guard"):
        exe = bool(a.exec_guard)
    else:
        exe = exec_guard_needed(model, lib, stock, extra, a)
    if scaled is None and not exe and lib is not None and exec_guard_needed(model, lib, stock, extra, a):
        exe = True                  # D5a: a draft or MTP head file added after the first decision
        if a is not None:
            a.exec_guard = True
    if scaled is None:
        scaled = bool(getattr(a, "scale_guard", False)) if a is not None and hasattr(a, "scale_guard") else scale_guard_needed(model, lib, stock, extra, a)
        if not scaled and lib is not None and scale_guard_needed(model, lib, stock, extra, a):
            scaled = True           # D5a: a draft or MTP head file the launcher added after the first decision carries the scales
            if a is not None:
                a.scale_guard = True
    elif min_tokens_env()[0]:
        scaled = False
    unknown = (scaled or exe) and lib is not None and scale_state(model, extra, a) == "unknown"
    cpu_only = getattr(a, "cpu_only", False)
    if scaled and not cpu_only:
        cpu_side = cpu_side_experts(ncmoe, extra) if ncmoe is not None or extra else n_cpu_side       # N1: the real placement, -ot included
        say(scale_guard_line(a, cpu_side, unknown=unknown, exec_off=exe))
    elif exe:                      # E1: your MOE_CACHE_GPU_MIN_TOKENS keeps the block's say, not the executor's; E3: --cpu-only has no block but still the executor
        say(exec_guard_line(unknown))
    if not scaled:
        w = scale_guard_warning(model, lib, stock, extra, a) if lib is not None and min_tokens_env()[0] else None
        if w:
            say(w)
    w = exec_user_warning(model, lib, stock, extra, a) if lib is not None else None
    if w:
        say(w)
    return guard_pairs(env, scaled, exe)


def vulkan_listing(listing):
    """True when the server's own device list shows Vulkan devices and nothing else (LAUNCHER-1303 critic: where a looped model's relative-position bias is a dense buffer)."""
    kinds = re.findall(r"^\s+([A-Za-z]+)\d+: ", listing or "", re.M)
    return bool(kinds) and set(kinds) == {"Vulkan"}


def vk_devices_listed(listing):
    """PATCH-1674 G4: whether llama-server's own device list (--list-devices) names a Vulkan device: True / False, None when no list was read (the start then
    keeps the old behaviour)."""
    if not listing or not re.search(r"^\s+[A-Za-z]+\d+: ", listing, re.M):
        return None
    return bool(re.search(r"^\s+Vulkan\d+: ", listing, re.M))


def loop_bias_dense(a, gpu=None):
    """LAUNCHER-1303 critic: whether a looped model's dense relative-position bias buffer is counted (and planned at the rule's -ub, gguf_plan.loop_plan): only on a Vulkan
    llama-server (the PC's buffer lines, RX 9070 XT: 96 MiB at 4k -ub 128 = the formula). Not on CUDA (laptop 4060, b12642, -ub 2048, 4k: 547 MiB of compute in all, the dense
    bias alone would be 1536) nor where the backend is not known: there the plan stays as before 2026-11-25 (no bias counted)."""
    return bool(getattr(a, "vulkan_listing", False) or (gpu and str(gpu[0]).startswith("Vulkan")))


HYBRID_CUDA_BAD_BUILD = 12207          # CACHE-1199: the build --hybrid crashed on (CUDA illegal memory access at the first long-prompt block, 2026-11-16)


def hybrid_cuda_refusal(hybrid, listing, build):
    """CACHE-1199 (R22): --hybrid on a CUDA llama-server of build b12207 crashed with an illegal memory access at the first long-prompt block (cache1187-check, laptop
    RTX 4060; the plugin was then built against other ggml headers than that server: a header mismatch is the likely cause, not proven). The start now says so instead of
    crashing mid-prompt. Only the build that was seen failing is refused: no later build was tried with --hybrid, so none is claimed to work or to fail. Returns the
    refusal text, or None."""
    if not hybrid or build != HYBRID_CUDA_BAD_BUILD:
        return None
    if "CUDA" not in re.findall(r"^\s+([A-Za-z]+)\d+: ", listing or "", re.M):
        return None
    return (f"njae: --hybrid is not supported with a CUDA llama-server of build b{HYBRID_CUDA_BAD_BUILD}: it crashed with an illegal memory access (CUDA) at the first "
            "long-prompt block there. Use a newer llama-server build (the kit's), or start without --hybrid (the GPU expert cache default works on this build).")


def cuda_only_listing(listing):
    """True when the server's own device list (`llama-server --list-devices`) shows one CUDA device and nothing else: the only setup the GPU expert cache default was measured on
    (CACHE-1187, one NVIDIA laptop, Linux). Read from the listing, never guessed from the machine."""
    kinds = re.findall(r"^\s+([A-Za-z]+)\d+: ", listing or "", re.M)
    return kinds == ["CUDA"]            # exactly one CUDA device: two cards (cache split across them) were not measured


def default_gpu_cache_stage(a, extra, ls, machine, listing, dense, stock_engine, gcache, ncmoe_user):
    """CACHE-1187 / LAUNCHER-1188 (owner 2026-11-16): `--gpu-cache auto` is the default where it was measured and nowhere else: Linux, a CUDA llama-server (device list: CUDA and nothing
    else), a MoE model that runs the stock engine with experts on the CPU side, a llama-server that has --moe-cache-mib. Off: --gpu-cache off (or any value you pass), --exact, --stock,
    --hybrid, --cpu-only, --multi-gpu, a draft model or MTP, dense models, the plugin engine, Windows / Vulkan / ROCm / SYCL / Metal, your own --n-cpu-moe / -cmoe / --moe-cache-mib / -ot after --.
    Returns the cache setting to use; says why when it turns it on."""
    if a.gpu_cache or gcache != "off" or machine.windows or a.exact or a.stock or a.hybrid or a.cpu_only or a.multi_gpu or dense or not stock_engine:
        return gcache
    if ncmoe_user is not None or a.n_cpu_moe is not None or not cuda_only_listing(listing):
        return gcache
    if any(x in ("--n-cpu-moe", "-ncmoe", "--cpu-moe", "-cmoe", "--moe-cache-mib", "-ot", "--override-tensor") or x.startswith(("--n-cpu-moe=", "--moe-cache-mib=")) for x in extra):
        return gcache
    if any(x in ("-md", "--model-draft", "draft-mtp") or x.startswith("--model-draft=") for x in extra):
        return gcache            # a draft model or MTP drafting with llama.cpp's cache: reported broken upstream (DOCS-090, #31497, fixed in b12207) and not tested here
    try:
        if "--moe-cache-mib" not in ls_help(ls, machine.run):
            return gcache
    except Exception:
        return gcache
    say("njae: GPU expert cache on by default (--gpu-cache auto): Linux, a CUDA llama-server and a MoE model that fits in RAM, the combination it was measured on "
        "(one NVIDIA laptop, 35B model); the experts you use most stay on the GPU. --gpu-cache off or --exact turns it off")
    return "auto"


def gpu_cache_no_size_text(gcache, tuned, static):
    """LAUNCHER-1361: the line printed when --gpu-cache gave no usable cache size, saying what really happened: an odd value of yours, no planner answer, an answer with no GPU
    information, or the tuner's own answer (a cache would be under 1.5 GiB or 4 % of the experts, so the placement's static layers are used). static = n_cpu_moe the plan falls back to."""
    tail = "using the planner's static GPU layers"
    if gcache != "auto":
        return f"njae: --gpu-cache {gcache}: not off, auto or a number of MiB, {tail}"
    if not tuned:
        return f"njae: --gpu-cache: could not work out a size (planner unavailable?), {tail}"
    if tuned.get("static_n_cpu_moe") is None:
        return f"njae: --gpu-cache: no cache: the planner has no GPU memory information for this model, {tail}"
    return (f"njae: --gpu-cache: no cache: the tuner found it would be under 1.5 GiB or under 4 % of the experts; {tail} "
            f"(experts of {static} layers stay on the CPU side)")


def gpu_cache_room_check(gcmib, tuned):
    """LAUNCHER-1844: a numeric --gpu-cache against the GPU room the tuner planned with (tuned["cache_room_mib"]: the card's free memory after the rest of the model, the KV
    cache, the compute buffer, the reserve, the long-prompt block on the plugin path and, with MTP, the draft's own compute buffer that a cache needs; every expert on the CPU
    side; the same room an auto cache is sized from; room_mib for a plan from before that key). A bigger cache is cut to the room; a room under 512 MiB refuses the cache
    (the caller then uses the planner's static GPU layers). No room figure (no tuner ran, or no GPU memory information): the size stands and a line says it was not checked.
    --multi-gpu does not split a --gpu-cache plan (multi_gpu_apply: "the one-card plan stands"), so this is the one card's room. Returns the size to use as text ("" = no cache)."""
    t = tuned or {}
    room = t.get("cache_room_mib", t.get("room_mib"))
    if room is None:
        say(f"njae: --gpu-cache: {gcmib} MiB not checked against the GPU's free memory (the planner gave no room figure for this plan): "
            "a cache bigger than the card can hold fails the load or spills into shared GPU memory")
        return gcmib
    room = int(room)
    if int(gcmib) <= room:
        return gcmib
    left = ("after the rest of the model, the KV cache, the compute buffer and the reserve" + ("" if not t.get("plugin") else ", and the long-prompt GPU block's room") + " (planner estimate)")
    if room < 512:
        say(f"njae: --gpu-cache: {gcmib} MiB refused: only {max(room, 0)} MiB of GPU memory is left {left}, using the planner's static GPU layers")
        return ""
    say(f"njae: --gpu-cache: {gcmib} MiB capped to {room} MiB: the GPU memory left {left}; a bigger cache fails the load or spills into shared GPU memory")
    return str(room)


def gpu_cache_borrow(a, env):
    """CACHE-1835 U2b (patch 0116): llama.cpp's GPU expert cache may keep the experts of its last layers in the compute buffer between prompt ubatches. Upstream does
    not lend a compute buffer that has a size limit, and every Vulkan device has one, so on Vulkan it is off unless LLAMA_MOE_CACHE_BORROW_LIMITED=1; the patch then
    tracks the banks by buffer id (a reallocation makes the cache fill them again, never read a stale bank). On by default where the cache runs on Vulkan; off with
    --exact or --no-gpu-cache-borrow; your own LLAMA_MOE_CACHE_BORROW_LIMITED is kept. Measured: laptop RTX 4060 (CACHE-1835 N1, one run, no timing): the compute
    buffer keeps its size, 15-40 percent more cache slots for small graphs, the same answers; the speed check is the PC test n1229c1835k."""
    own = os.environ.get("LLAMA_MOE_CACHE_BORROW_LIMITED")
    if own is not None:
        say(f"njae: GPU expert cache: your LLAMA_MOE_CACHE_BORROW_LIMITED={own!r} is kept (1 lends the compute buffer to the cache, 0 does not)")
        return
    if getattr(a, "exact", False) or getattr(a, "no_gpu_cache_borrow", False):
        say("njae: GPU expert cache: the compute buffer is not lent to the cache (" + ("--exact" if getattr(a, "exact", False) else "--no-gpu-cache-borrow") + ")")
        return
    env.append(("LLAMA_MOE_CACHE_BORROW_LIMITED", "1"))
    say("njae: GPU expert cache: the compute buffer is lent to the cache between prompt chunks (on by default on Vulkan: more experts stay on the GPU for decode; "
        "llama-server's log says 'the banks are tracked by buffer id'); --no-gpu-cache-borrow turns it off")


def gpu_cache_stage(a, extra, env, ls, model, listing, gcache, ncmoe, tuned, stock, profile, machine, ctx=None):
    """ENGINE-029, stage "GPU expert cache and hybrid bank": the size of llama.cpp's GPU expert cache (--gpu-cache auto/MiB, capped by one Vulkan device buffer), or the hybrid bank (--hybrid); both put every expert on the CPU side (n_cpu_moe 999). env and extra grow in place. Returns n_cpu_moe as text."""
    LAUNCHER_CACHE[0] = False
    placeholder = getattr(a, "n_cpu_moe", None) is None and ncmoe == "999" and bool(tuned) and tuned.get("static_n_cpu_moe") is not None
    static = str(tuned["static_n_cpu_moe"]) if placeholder else ncmoe          # the placement's static layers (planner map fix 1: no more plan.py answer to fall back on)
    if gcache != "off" and placeholder and static == "0":
        ncmoe = "0"                       # every expert fits the GPU: no cache needed (the old plan.py "0" did this)
    if gcache != "off" and ncmoe != "0":
        gcmib = gcache
        lim = None                        # CACHE-1835 U2b: the Vulkan device's buffer size limit when the cache runs on Vulkan (None: not Vulkan, or not read)
        if gcache == "auto":
            gcmib = str(tuned["gpu_cache_mib"]) if tuned and tuned["gpu_cache_mib"] else ""
            for w in (tuned or {}).get("why", []):
                say("njae: tuner: " + w)
        if not gcmib.isdigit():
            say(gpu_cache_no_size_text(gcache, tuned, static))
            gcmib = ""
        else:
            cap, lim = machine.vk_cache_cap(ls, model, listing)
            if cap is not None and int(gcmib) > cap:
                say(f"njae: --gpu-cache: {gcmib} MiB capped to {cap} MiB: on Vulkan each of llama.cpp's cache banks must fit in one device buffer "
                    f"({lim / 2**20:.0f} MiB on this GPU), a bigger cache aborts the load")
                gcmib = str(cap)
            if gcache != "auto":
                gcmib = gpu_cache_room_check(gcmib, tuned)
        if gcmib and int(gcmib) < 512:
            say(f"njae: --gpu-cache: {gcmib} MiB is under the smallest useful cache (512 MiB), using the planner's static GPU layers"); gcmib = ""
        if not gcmib:
            ncmoe = static                # "using the planner's static GPU layers": the placement's own answer
        if gcmib:
            ncmoe = "999"; extra += ["--moe-cache-mib", gcmib]; env.append(("MOE_CACHE_GPU_CACHE", "1")); LAUNCHER_CACHE[0] = True
            if lim is not None:
                gpu_cache_borrow(a, env)
            say(f"njae: GPU expert cache of {gcmib} MiB; " + ("llama.cpp keeps the hottest experts on the GPU" if stock else "all experts are managed by the plugin (RAM) and the hottest ones are computed on the GPU"))
    a.hybrid_applied = None if not a.hybrid else ncmoe != "0"          # LAUNCHER-1790: read by the tests and the plan record
    a.hybrid_not_applied_why = None                                    # LAUNCHER-1866: set below when --hybrid is not applied (reset: a plan pass may run again)
    if a.hybrid and ncmoe != "0":
        ncmoe = "999"; env.append(("MOE_CACHE_HYBRID", os.environ.get("MOE_CACHE_HYBRID", "auto")))
        say("njae: --hybrid (experimental): ON: every expert goes to the CPU side and the most used ones are computed on the GPU from a bank, the rest on the CPU in parallel "
            "(output no longer identical to stock); the server's own 'njae: hybrid:' lines say what the bank holds ('GPU bank of N experts in M layers'), or why there is none")
        if not os.path.isfile(profile):
            say(f"njae: --hybrid: no usage profile yet ({profile}): the bank is chosen from it, so this first session runs without one")
    elif a.hybrid:
        # LAUNCHER-1790 (rule 8, PC 12-26 Inkling-2-Mini UD-IQ4_XS): the placement left no expert layer to --n-cpu-moe, so the bank was never asked for, and nothing said so
        loop_ot = getattr(a, "loop_ot", None)
        why = (hybrid_not_applied_loop if loop_ot and loop_ot in extra else       # LAUNCHER-1866 (rule 8, PC 12-27 Inkling-2-Mini UD-IQ4_XS 050): name the looped-model rule
               hybrid_not_applied_ot if cpu_side_experts(ncmoe, extra) else
               "every expert fits in GPU memory (--n-cpu-moe 0), so a GPU bank has nothing to add")
        a.hybrid_not_applied_why = why                                     # LAUNCHER-1866: the floor line repeats it next to the plan
        say(f"njae: --hybrid not applied: {why}; this start runs without it", err=True)
    return ncmoe


def hybrid_only_skip(a, extra, skip):
    """LAUNCHER-1866 critic a79f1645 F1/F2: True when the floor's skip is the --hybrid one and nothing else would skip it: --no-floor, --multi-gpu, --gpu-cache and
    the rest keep their own skip (the options are judged again with --hybrid left out)."""
    if not getattr(a, "hybrid", False) or not skip[0].startswith("not checked: you asked for --hybrid"):
        return False
    import copy
    b = copy.copy(a)
    b.hybrid = False
    return floor_skip_why(b, extra) is None


hybrid_not_applied_loop = ("this is a looped model, and the launcher's looped-model rule placed the experts with an -ot rule (the loop layers' experts kept on the GPU, "
                           "since each is read several times per token), while the GPU bank is built only for a plan that puts every expert on the CPU side; "
                           "--hybrid --n-cpu-moe 999 asks for that plan (the bank on a looped model is not tested, and every expert on the CPU side ran this model "
                           "at about half the decode speed on our test PC, a forecast, unless the bank makes it up)")


hybrid_not_applied_ot = ("the expert placement here is an -ot rule (experts of some layers on the CPU, the rest kept on the GPU; the launcher's own or yours), and the GPU bank "
                         "is built only for a plan that puts every expert on the CPU side (--n-cpu-moe 999)")


def host_reserve_mib(cram, agent, ckpt_mib=0):
    """The host memory (MiB) the plugin keeps free for llama-server's prompt cache: the cache size (0 for none / unlimited) plus, for the conversation in use,
    the larger of 1 GiB for the agent's slots and its context checkpoints (LAUNCHER-1650, ckpt_reserve_mib)."""
    return max(int(cram), 0) + max(1024 if agent else 0, int(ckpt_mib or 0))


def ckpt_reserve_mib(model, ctx, kv, extra):
    """LAUNCHER-1650 (rule 8): (MiB, checkpoints, MiB each) of host RAM the context checkpoints of ONE conversation reach at this context: --ctx-checkpoints
    (the launcher passes 8 in agent mode; llama-server's default CKPT_DEFAULT otherwise) x one checkpoint at min(ctx, the window) (gguf_plan.ckpt_bytes).
    PC 030 (2026-12-23, Inkling-2-Mini UD-IQ4_XS, 8k, --ram 12): 8 checkpoints of up to 163.7 MiB grew inside the same --ram limit as the expert cache, whose
    budget fell 9.36 -> 7.61 GiB under the CPU-held experts with no word; decode lost about 9 %. None when the size is unknown or 0."""
    try:
        planner_path()
        import gguf_plan
        one = gguf_plan.ckpt_bytes(model, kv_q8=kv, tokens=int(ctx) if ctx else None)
    except Exception:
        return None
    if not one:
        return None
    cp = arg_after(list(extra), "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints")
    n = int(cp) if cp is not None and re.fullmatch(r"[0-9]+", str(cp)) else CKPT_DEFAULT
    if n <= 0:
        return None
    each = one / 2**20
    return int(n * each + 0.999), n, each


DEEP_CKPT_MAX = 32            # SERVER-1743: llama-server's own --ctx-checkpoints default; the PC screens (n1226p1743) kept 32 and needed more than 16
DEEP_CKPT_MIN = 12            # fewer than this fit: keep the old plan (8 in agent mode, the server's own otherwise); cap16 lost depth 24 on both models
DEEP_CKPT_SHARE = 16          # the model does not fit in the server's memory: checkpoints may take at most 1/16 of it from the expert cache (our pick, not measured)


def deep_ckpt_plan(model, ctx, extra, size, avail, help_text, *, agent=False, off=None):
    """SERVER-1743 (rule 6, PC 2026-12-26 n1226p1743, plain llama-server b13565, n=1 screens, forecast): llama-server thins its context checkpoints by
    --checkpoint-min-step (8192), so in a conversation of short requests no checkpoint survives behind the last ~8k tokens and an edit further back reads the
    whole prompt again (server-context.cpp 2983-3018). --checkpoint-min-step 0 with 32 checkpoints kept them: an edit 12 requests back re-read 15,239 instead
    of 53,119 tokens (Qwen3.8-27B, 64k) and 29,519 instead of 102,393 (Qwen3.6-35B-A3B, 128k); the requests in between read the same tokens in every arm.
    -> dict(n, each, mib, source, line, args[, user]) or None when it does not apply (not a model with checkpoints, a server without the flag, BOTH
    your own count (--ctx-checkpoints / NJAE_CKPT) and your own --checkpoint-min-step, or off). LAUNCHER-1848: your count alone keeps ours min
    step 0 (user="count"); your min step alone keeps our fitted count (user="step"). The fit: n = how many checkpoints of `each` MiB fit in the RAM left after the
    model file and STOCK_HEADROOM (half of avail - size - STOCK_HEADROOM), or in 1/DEEP_CKPT_SHARE of avail when that is less; at most DEEP_CKPT_MAX; under DEEP_CKPT_MIN = None."""
    if off:
        return None
    # LAUNCHER-1848 (rule 8, main 12-27): a user who sets only the count asked only for the count, and one who sets only the spacing only for the
    # spacing; the other value stays ours. Before, either flag (or MOE_CACHE_CKPT) dropped the whole pair, so a user's --ctx-checkpoints 8 silently
    # ran llama.cpp's min step 8192 (PC n1228ckpt1848: 'max = 8, min spacing = 8192').
    user_n = arg_after(list(extra), "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints")
    env_n = str(os.environ.get("MOE_CACHE_CKPT", "")).strip()
    n_src = "--ctx-checkpoints" if user_n is not None else ("MOE_CACHE_CKPT" if env_n.isdigit() else None)
    user_n = user_n if user_n is not None else (env_n if env_n.isdigit() else None)
    user_step = arg_after(list(extra), "--checkpoint-min-step")
    if user_n is not None and user_step is not None:
        return None
    if not help_text or "--checkpoint-min-step" not in str(help_text):
        return None
    if user_n is not None:
        if not re.fullmatch(r"[0-9]+", str(user_n)) or int(user_n) <= 0:
            return None
        n = int(user_n)
        try:
            planner_path()
            import gguf_plan
            one = gguf_plan.ckpt_bytes(model, kv_q8=False, tokens=int(ctx) if ctx else None)
        except Exception:
            one = None
        each = one / 2**20 if one else 0.0           # f16 KV: the larger size (the reserve stage sizes it by the plan's KV and says the RAM it keeps)
        mib = int(n * each + 0.999) if each else 0
        # critic 653f5b14 N2: your count is not clamped (it is yours), but a count whose checkpoints could take over half the server's memory says so
        big = (f"; WARNING: {n} checkpoints could take up to {mib / 1024:.1f} GiB when they fill, over half of the {avail / 2**30:.1f} GiB this server may use"
               if each and avail and mib * 2**20 > avail / 2 else "")
        # critic 653f5b14 F2/N1/N3: no RAM claim here (the reserve stage says what it keeps, by the plan's KV type), and the depth benefit is measured at 32, not at your count
        line = (f"njae: context checkpoints: {n} (yours, {njae_env.canonical_name(n_src)}), min step 0 (ours: llama.cpp's own 8192 thins them, so an edit far back may be read "
                f"again from the start; --checkpoint-min-step after -- sets yours){big}; --no-deep-checkpoints turns ours off")
        return {"n": n, "each": each, "mib": mib, "source": f"your {njae_env.canonical_name(n_src)}", "line": line, "user": "count",
                # MOE_CACHE_CKPT is a count no flag carries yet (agent_stage reads it only in agent mode): pass it here so it holds in every mode
                "args": (["--ctx-checkpoints", str(n)] if n_src == "MOE_CACHE_CKPT" else []) + ["--checkpoint-min-step", "0"]}
    try:
        planner_path()
        import gguf_plan
        one = gguf_plan.ckpt_bytes(model, kv_q8=False, tokens=int(ctx) if ctx else None)     # f16 KV: the larger size, so the fit is on the safe side
    except Exception:
        return None
    if not one or not avail:
        return None
    each = one / 2**20
    # critic 1767f5d9 F1: the RAM left beside the model also holds the KV cache on the CPU side, compute buffers and the prompt cache, so the room is
    # half of what is left after decide()'s own STOCK_HEADROOM, not all of it
    spare = max(avail - size - STOCK_HEADROOM, 0.0) / 2**20 / 2 if size and avail > size else 0.0
    share = avail / 2**20 / DEEP_CKPT_SHARE
    room, source = ((spare, "half the RAM left after the model file and a 1.5 GB headroom") if spare >= share
                    else (share, f"1/{DEEP_CKPT_SHARE} of the server's memory (our pick, not measured)"))
    n = min(DEEP_CKPT_MAX, int(room // each))
    if n < DEEP_CKPT_MIN:
        return None
    mib = int(n * each + 0.999)
    if user_step is not None:
        line = (f"njae: context checkpoints: {n} (ours, fitted to {room / 1024:.1f} GiB = {source}), min step {user_step} (yours, --checkpoint-min-step), "
                f"about {each:.0f} MiB each = {mib / 1024:.2f} GiB; --ctx-checkpoints after -- sets yours, --no-deep-checkpoints turns ours off")
        return {"n": n, "each": each, "mib": mib, "source": source, "line": line, "args": ["--ctx-checkpoints", str(n)], "user": "step"}
    line = (f"njae: context checkpoints: {n} kept deep (--ctx-checkpoints {n} --checkpoint-min-step 0, so an edit far back in a conversation is not "
            f"read again from the start), about {each:.0f} MiB each = {mib / 1024:.2f} GiB, fitted to {room / 1024:.1f} GiB = {source} "
            f"(the server's memory {avail / 2**30:.1f} GiB, measured at start); --no-deep-checkpoints turns it off")
    return {"n": n, "each": each, "mib": mib, "source": source, "line": line, "args": ["--ctx-checkpoints", str(n), "--checkpoint-min-step", "0"]}


def deep_ckpt_skip_why(extra, help_text):
    """critic 653f5b14 F1: the plan-file row's reason when deep_ckpt_plan added nothing, one text per cause (checked in deep_ckpt_plan's order)."""
    n = arg_after(list(extra), "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints")
    env_n = str(os.environ.get("MOE_CACHE_CKPT", "")).strip()
    step = arg_after(list(extra), "--checkpoint-min-step")
    if n is not None and step is not None:
        return "not applied: your own checkpoint count and spacing (both yours)"
    if not help_text or "--checkpoint-min-step" not in str(help_text):
        return "not applied: this llama-server has no --checkpoint-min-step"
    if n is not None:
        return (f"not applied: your --ctx-checkpoints {n} is not a whole number (passed to llama-server as given)" if not re.fullmatch(r"[0-9]+", str(n))
                else "not applied: your --ctx-checkpoints (no size for this model's checkpoints)")
    if env_n and not env_n.isdigit():
        return f"not applied: NJAE_CKPT={env_n} is not a whole number"
    return f"not applied: fewer than {DEEP_CKPT_MIN} fit in the RAM left"


def deep_ckpt_stage(a, extra, model, ctx, ls, machine, size, avail):
    """SERVER-1743: add the deep checkpoints (deep_ckpt_plan) to extra in place, before agent_stage (which then keeps them instead of its 8). Off with
    --no-deep-checkpoints, NJAE_DEEP_CKPT=0, --exact or --stock (the comparison arm); each says so in one line when the model has checkpoints."""
    off = ("--no-deep-checkpoints" if getattr(a, "no_deep_ckpt", False) else "NJAE_DEEP_CKPT=0" if str(os.environ.get("MOE_CACHE_DEEP_CKPT", "")).strip().lower() in ("0", "off", "false", "no")
           else "--exact" if a.exact else "--stock" if getattr(a, "stock", False) else None)      # the --stock comparison arm, not the stock engine
    a.deep_ckpt = None
    a.deep_ckpt_row = None
    has = bool(ckpt_reserve_mib(model, ctx, False, extra))
    # critic 054600422438 G1 and critic 3d0b951a: MOE_CACHE_CKPT=0 turns checkpoints off in every mode, --exact, --stock and --no-deep-checkpoints
    # included (your own setting; before, only agent_stage passed it, and the off switches below returned first, so llama-server silently kept its own 32)
    if has and str(os.environ.get("MOE_CACHE_CKPT", "")).strip() == "0" and arg_after(list(extra), "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints") is None:
        extra += ["--ctx-checkpoints", "0"]
        a.deep_ckpt_row = (0, "user", "NJAE_CKPT=0: checkpoints off")
        say("njae: context checkpoints: off (NJAE_CKPT=0): an edit back in a conversation is read again from the start")
        return None
    if off:
        if not getattr(a, "stock", False) and has:
            say(f"njae: context checkpoints: deep checkpoints off ({off}): llama-server's own spacing (one per 8192 tokens at most) is kept")
            a.deep_ckpt_row = (0, "user", f"{off}: llama-server's own spacing")
        return None
    if not has:                     # no window layers or recurrent state: no checkpoints, and no --help probe
        return None
    try:
        help_text = ls_help(ls, machine.run) if machine else ls_help(ls)
    except Exception:
        help_text = None
    plan = deep_ckpt_plan(model, ctx, extra, size, avail, help_text, agent=a.agent)
    if plan:
        extra += plan["args"]
        a.deep_ckpt = plan
        a.deep_ckpt_row = ((plan["n"], "user", f"{plan['n']} (yours), min step 0 (ours)") if plan.get("user") == "count" else
                           (plan["n"], "probe", f"{plan['n']} x about {plan['each']:.0f} MiB, fitted to {plan['source']} (the server's memory, measured at start)"))
        say(plan["line"])
    elif has:
        a.deep_ckpt_row = (0, "probe", deep_ckpt_skip_why(extra, help_text))
    return plan


def prompt_cache_fit_mib(state_parts, ctx, extra, mem_limit_bytes):
    """The --cache-ram of NJAE_PROMPT_CACHE_MIB=fit (prompt_cache_fit_info's "alloc"); None when the state size is unknown."""
    info = prompt_cache_fit_info(state_parts, ctx, extra, mem_limit_bytes)
    return info["alloc"] if info else None


def prompt_cache_fit_info(state_parts, ctx, extra, mem_limit_bytes):
    """PREFILL-093 (opt-in NJAE_PROMPT_CACHE_MIB=fit): the --cache-ram that holds ONE conversation filling the whole context (KV + recurrent state + its
    checkpoints: a long chat of many turns, the larger of the two estimates), capped at a quarter of the memory the server may use (mem_limit_bytes; None =
    no cap). llama-server drops an idle conversation whose state is bigger than --cache-ram without an error (a log line 'exceeds cache size limit ...,
    skipping'; laptop 2026-12-15, Qwen3.5-0.8B, 16k tokens, unified KV: 16,000 tokens read again, tests/live/slot_swap_repro.py), so a 2048 MiB cache loses a long
    conversation that another request displaces. None when the state size is unknown. The fixed 2048 MiB / 0 rule is unchanged unless the variable is set.
    Returns {"need": the full estimate, "alloc": what is set, "limit": None or why alloc is smaller, "ckpt": checkpoints counted (CKPT_PER_PROMPT + one per
    step tokens, at most ckpt_max: the start line says all three, critic 7d636f2a low 1), "step": the interval used, "ckpt_max": the server's checkpoint limit}
    (Codex 65e992aa: the start line says the estimate, the allocation and what limited it; the checkpoint interval is the server's, --checkpoint-min-step included)."""
    if not state_parts or not ctx:
        return None
    cp = arg_after(list(extra), "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints")
    max_ckpt = int(cp) if cp is not None and re.fullmatch(r"[0-9]+", str(cp)) else CKPT_DEFAULT
    step = ckpt_min_step(extra)
    n = min(max_ckpt, CKPT_PER_PROMPT + int(ctx) // step)
    need = max(int(conv_state_mib_ckpt(state_parts, int(ctx), n)) + 1, 0)
    alloc, limit = need, None
    if mem_limit_bytes and int(mem_limit_bytes / 4 / 2**20) < need:
        alloc, limit = max(int(mem_limit_bytes / 4 / 2**20), 0), "a quarter of the memory the server may use"
    return {"need": need, "alloc": alloc, "limit": limit, "ckpt": n, "step": step, "ckpt_max": max_ckpt}
