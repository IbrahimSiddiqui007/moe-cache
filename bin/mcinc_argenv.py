# mcinc_argenv: part of bin/moe_cache.py (prompt cache to multi-GPU stages, env lines, command assembly, autotune probes; CLEANUP-1697 P6), run into its globals
def prompt_cache_stage(a, extra, env, ls, machine, win, dry, state_parts=None, ctx=None, ckpt=None, stock=False):
    """ENGINE-029, stage "prompt cache": llama-server's --cache-ram (8 GiB by default, which competes with the expert cache): 2 GiB, 0 below 16 GB of memory, NJAE_PROMPT_CACHE_MIB, cut to what Windows' free commit can carry; and the host reserve told to the plugin. Yours after -- always wins. extra and env grow in place. Returns the cache size as text or None."""
    cram = arg_after(extra, "--cache-ram", "-cram")
    min_state = conv_state_mib_ckpt(state_parts, MIN_CACHED_TOKENS, CKPT_PER_PROMPT) if state_parts else None      # LAUNCHER-1473: a cache below this keeps nothing
    cram_auto = False             # True when the launcher chose it (yours after -- always wins)
    if cram is None:
        try:
            if "--cache-ram" in ls_help(ls, machine.run):
                # below 16 GB the reserve is a large share of the expert cache (Qwen3.6-35B at 12 GB: 16.9 tok/s with 2048 MiB, 19.2 with 512, 22.6 with 0;
                # RESULTS 44). The prompt cache only helps when one server switches between conversations; a single chat reuses its slot either way
                lim = machine.mem_for_server(a.ram)
                cram = "0" if lim and lim < 16e9 else "2048"
                # idea L05 (MOE_CACHE_PROMPT_CACHE_MIB=N, unset = the rule above): set the prompt cache from evidence instead of the fixed split (0 = off); the number
                # to use is the one where the saved reprocessing stops paying for the expert-cache RAM it takes (tools/agent_bench.py at two settings)
                pcm = os.environ.get("MOE_CACHE_PROMPT_CACHE_MIB", "")
                floored = False
                fit = prompt_cache_fit_info(state_parts, ctx, extra, lim) if pcm == "fit" else None
                if pcm == "fit" and fit is None:
                    say("njae: NJAE_PROMPT_CACHE_MIB=fit: the model's state size is unknown here, so the usual rule stays")
                if fit is not None:
                    pcm = str(fit["alloc"])       # PREFILL-093: the usual size is not touched unless this opt-in is set
                    est = (f"NJAE_PROMPT_CACHE_MIB=fit: one conversation of the full {int(ctx) // 1024}k context with {fit['ckpt']} checkpoints "
                           f"({CKPT_PER_PROMPT} per chat prompt plus one per {fit['step']} tokens, at most {fit['ckpt_max']}) needs about {fit['need']} MiB, an estimate, not measured on the PC")
                    if fit["limit"]:
                        say(f"njae: prompt cache {fit['alloc']} MiB, less than the {fit['need']} MiB it needs ({est}; limited by {fit['limit']}): "
                            "a replaced conversation longer than the cache holds is read again (the line below says about how long)")
                    else:
                        say(f"njae: prompt cache {fit['alloc']} MiB ({est}): a replaced conversation of the full context should come back without being read again, "
                            "unless the cache is cut below (Windows commit)")
                if re.fullmatch(r"[0-9]+", pcm):
                    cram = pcm
                elif cache_floor_mib(cram, min_state) != int(cram):
                    floored = True      # LAUNCHER-1473: the rule's size cannot hold even a small conversation
                    say(f"njae: prompt cache: 0 MiB instead of {cram}: a {MIN_CACHED_TOKENS // 1024}k-token conversation with its {CKPT_PER_PROMPT} checkpoints already needs about {int(min_state)} MiB "
                        "(KV cache + recurrent state), and llama-server silently skips a saved state bigger than its cache; -- --cache-ram MiB sets it")
                    cram = "0"
                extra += ["--cache-ram", cram]
                cram_auto = True
                if not re.fullmatch(r"[0-9]+", pcm) and not floored:
                    say(f"njae: prompt cache: {cram} MiB (our-PC rule, not measured: 0 when the server may use under 16 GB, else 2048 MiB (the 16 GB cut-off was never swept); -- --cache-ram MiB sets it)")
        except Exception:
            pass
    if win:     # XA-3: llama-server's own buffers and Vulkan's GPU memory need Windows commit (RAM + page file), not only free RAM
        if not dry:
            warn_heavy_background()
        ctot, cfree = machine.win_commit()
        if ctot and cfree is not None:
            say(f"njae: Windows memory: RAM {(machine.win_memory()[1] or 0) / 1e9:.1f} GB free; commit {cfree / 1e9:.1f} GB free of {ctot / 1e9:.1f} GB (RAM + page file)")
            if cram_auto and re.fullmatch(r"[0-9]+", str(cram)) and not commit_check_on(a, machine):
                fit, short = commit_plan(cfree, a.vram, int(cram), min_state_mib=min_state)
                if fit < int(cram):
                    extra[len(extra) - 1 - extra[::-1].index("--cache-ram") + 1] = str(fit)
                    room = commit_plan(cfree, a.vram, int(cram))[0]
                    if fit == 0 and room > 0:
                        say(f"njae: prompt cache {cram} -> 0 MiB: Windows' free commit leaves room for {room} MiB, and a {MIN_CACHED_TOKENS // 1024}k-token (with its {CKPT_PER_PROMPT} checkpoints) "
                            f"conversation already needs about {int(min_state)} MiB, so a cache that small would keep nothing (llama-server skips a saved state "
                            "bigger than its cache)", err=True)
                    else:
                        say(f"njae: prompt cache {cram} -> {fit} MiB so llama-server stays inside Windows' free commit (other programs hold the rest)", err=True)
                    cram = str(fit)
                if short:
                    say(f"njae: WARNING: Windows commit is nearly full ({cfree / 1e9:.1f} GB free of {ctot / 1e9:.1f} GB): llama-server may fail to allocate "
                        "memory and stop. Close big programs, or set the page file to system-managed (or larger) in Windows' Advanced system settings", err=True)
    say(prompt_cache_note(cram, extra, a.agent))
    if (reach := cache_reach_line(cram, state_parts, ctx or 0, extra, keep_idle=idle_keep_on(a, ls))):
        say(reach)
    # critic d76e9601 N1 (main 12-23): the checkpoint reserve is for agent mode only (its 8 checkpoints per conversation); outside agent mode it would size the expert
    # cache about 2 GiB smaller from the first turn for llama-server's default 32 checkpoints, a default change that is the owner's (NEEDS_OWNER line by main)
    ck_env = os.environ.get("MOE_CACHE_CKPT_RESERVE", "").strip().lower()
    ck_off = "--no-ckpt-reserve" if getattr(a, "no_ckpt_reserve", False) else "NJAE_CKPT_RESERVE=0" if ck_env in ("0", "false", "no", "off") else None
    deep = getattr(a, "deep_ckpt", None)          # SERVER-1743: deep checkpoints are kept in every mode, so their RAM is kept free in every mode
    ck = ckpt[0] if (ckpt and (a.agent or deep) and not ck_off) else 0
    # critic 2eac1dfd C4: the plan file shows the reserve (setting ckpt_reserve_mib), on or off and why
    a.ckpt_reserve_row = (None if stock else (ck, "constant", f"{ckpt[1]} checkpoints of about {ckpt[2]:.0f} MiB at this context, from the model's header ({'deep checkpoints' if deep else 'agent mode'})") if ck
                          else (0, "user", f"{ck_off}: agent mode keeps its old 1 GiB") if (ckpt and a.agent and ck_off)
                          else (0, "constant", "not agent mode: llama-server's checkpoints are not reserved") if ckpt
                          else (0, "constant", "no checkpoint size for this model (no window layers or recurrent state in its header)"))
    if ckpt and a.agent and ck_off and not stock:          # LAUNCHER-1650 (rule 6): the reserve's own off flag
        say(f"njae: context checkpoints: no host RAM kept free for them ({ck_off}): agent mode keeps its old 1 GiB; up to {ckpt[1]} checkpoints "
            f"of about {ckpt[2]:.0f} MiB each ({ckpt[0] / 1024:.2f} GiB) can then shrink the expert cache as they grow")
    if ck and not stock:
        a.ckpt_reserve = ckpt
        say(f"njae: context checkpoints: up to {ckpt[1]} per conversation, about {ckpt[2]:.0f} MiB each at this context (the model's "
            f"window layers and recurrent state, from its header): {ck / 1024:.2f} GiB of host RAM kept free for them before the expert cache is sized "
            f"(they grow inside the same memory limit). -- --ctx-checkpoints N changes how many")
    if cram is not None and re.fullmatch(r"[0-9-]+", cram):
        env.append(("MOE_CACHE_HOST_RESERVE_MIB", str(host_reserve_mib(cram, a.agent, ck))))
    elif a.agent or ck:
        env.append(("MOE_CACHE_HOST_RESERVE_MIB", str(max(1024 if a.agent else 0, ck))))     # told to the plugin directly instead of it parsing our command line
    return cram


def stock_env_stage(a, env, stock, ncmoe, size, avail, method, dense=False):
    """ENGINE-029, stage "stock llama-server": a model that fits (or --stock) runs without the plugin: one line says so, every plugin setting leaves the environment, and a short-batch GPU offload threshold (T5, RESULTS 68) is added. Returns (environment, method)."""
    if stock:
        if a.stock:
            say("njae: --stock: running stock llama-server without the plugin, as asked (to compare; a model bigger than RAM is read through the file cache)")
        elif getattr(a, "api_stock", None):
            say(a.api_stock, err=True)
        else:
            say(f"njae: the model ({size / 1e9:.1f} GB) fits in the memory it may use ({avail / 1e9:.1f} GB): running stock llama-server without the plugin, "
                "which is usually the better choice when everything fits. --always-plugin to use the plugin anyway.")
        env = [(k, v) for k, v in env if not (k.startswith("MOE_CACHE") or k in ("LD_PRELOAD", "GGML_BACKEND_PATH", "LD_LIBRARY_PATH"))]
        method = "none (stock)"
        if not dense and size and avail and fits_ram_stable(getattr(a, "model", "") or "", size, avail, getattr(a, "ram", None), cap=getattr(a, "mem_cap_now", None)) and not os.environ.get("GGML_OP_OFFLOAD_MIN_BATCH") and (ncmoe != "0" or getattr(a, "loop_min_batch", None)):      # MoE only (DECODE-1168): measured with CPU expert layers; a dense layer split never had it measured
            # llama.cpp copies every CPU-held expert to the GPU for a batch of 32+ tokens (~1 s for Nemotron Bolt on the PC); the server cuts a prompt
            # 4 tokens before its end for a checkpoint, so every prompt of 36+ tokens paid it. Short batches are faster on the CPU (T5, RESULTS 68)
            env.append(("GGML_OP_OFFLOAD_MIN_BATCH", str(min(STOCK_OFFLOAD_MIN_BATCH, getattr(a, "loop_min_batch", None) or STOCK_OFFLOAD_MIN_BATCH))))      # a looped model with op-offload on: no higher than its -ub
    return env, method


def prompt_offload_stage(a, env, stock, gcache="off"):
    """PROMPT-1362 (PROTOTYPE, opt-in, not measured as a default): NJAE_PROMPT_OFFLOAD=1 in your environment, on the path where a model that fits in RAM runs through the
    plugin (partial offload), makes the hybrid: long batches go to llama.cpp's own op offload (as stock llama-server runs them), decode-sized ones stay with the plugin's executor.
    The placement is then planned as for stock (no room for the plugin's long-prompt block, a.plan_plugin False) and stock's short-batch threshold GGML_OP_OFFLOAD_MIN_BATCH is set.
    Not with --exact (R19: everything off), --stock, --hybrid, --fast or a GPU expert cache. Sets a.prompt_offload; appends to env."""
    a.prompt_offload = False
    want = os.environ.get("MOE_CACHE_PROMPT_OFFLOAD", "")
    if not prompt_offload_wanted(want):
        return env
    why = ("--stock or a model that runs stock" if stock else "--exact" if a.exact else ("it needs the launcher's own partial-offload path for a model that fits in RAM, which --always-plugin does not take" if getattr(a, "always_plugin", False) else "it is only for the launcher's partial-offload path (a model that fits in RAM and runs the plugin for its own reasons)")
           if not getattr(a, "partial_offload", False) else "--hybrid" if a.hybrid else "--fast" if a.fast else "a GPU expert cache" if gcache != "off" else None)
    if why:
        env[:] = [(k, v) for k, v in env if k != "MOE_CACHE_PROMPT_OFFLOAD"]
        env.append(("MOE_CACHE_PROMPT_OFFLOAD", "0"))
        say(f"njae: NJAE_PROMPT_OFFLOAD ignored: {why}")
        return env
    a.prompt_offload = True
    env[:] = [(k, v) for k, v in env if k != "MOE_CACHE_PROMPT_OFFLOAD"]
    env.append(("MOE_CACHE_PROMPT_OFFLOAD", want))
    if not os.environ.get("GGML_OP_OFFLOAD_MIN_BATCH"):
        env.append(("GGML_OP_OFFLOAD_MIN_BATCH", str(STOCK_OFFLOAD_MIN_BATCH)))
    say(f"njae: hybrid (NJAE_PROMPT_OFFLOAD={want}, from your environment; PROTOTYPE; read prompts slower than the default in our one Windows test): long prompts run through llama.cpp's own GPU offload, decode through the "
        f"plugin's executor; layers planned as for stock llama-server, GGML_OP_OFFLOAD_MIN_BATCH="
        f"{os.environ.get('GGML_OP_OFFLOAD_MIN_BATCH') or STOCK_OFFLOAD_MIN_BATCH} ({'yours' if os.environ.get('GGML_OP_OFFLOAD_MIN_BATCH') else 'the stock setting'})")
    return env


CACHE_POLICY_CLASSES = "8"      # CACHE-1874 P2 base check (replay): 8 classes >= 4 on every trace (Flash-Next 64k at the PC RAM size 97.14 vs LRU 96.66 %)


def cache_policy_stage(a, env, stock):
    """CACHE-1874 (opt-in, not a default until its paired PC A/B passes, rule 6): --cache-policy classlru makes the plugin's RAM expert cache keep experts
    that are used often as well as recently (NJAE_POLICY=classlru, NJAE_CLASSES=8: a decayed use count, half-life 128 tokens, in 8 classes; the
    victim is the oldest of each class by age / 2^class). Residency only: which expert stays in RAM, never what is computed. --cache-policy lru (the
    default) leaves the plain least-recently-used rule. Your own NJAE_POLICY / NJAE_CLASSES win. Not with --stock (no plugin) or --exact
    (everything off, R19). Prints one line when asked for. Appends to env; returns the policy the plugin runs."""
    want = getattr(a, "cache_policy", None)
    if want in (None, "lru"):
        return "lru"
    if stock or a.exact:
        say(f"njae: --cache-policy {want} ignored: {'--stock or a model that runs stock (no plugin RAM cache)' if stock else '--exact'}")
        return "lru"
    if os.environ.get("MOE_CACHE_POLICY"):
        mine = os.environ["MOE_CACHE_POLICY"]
        say(f"njae: --cache-policy {want}: your NJAE_POLICY={mine} kept" if mine == want else
            f"njae: --cache-policy {want} ignored: your NJAE_POLICY={mine} wins")
        return os.environ["MOE_CACHE_POLICY"]
    classes = os.environ.get("MOE_CACHE_CLASSES") or CACHE_POLICY_CLASSES
    env[:] = [(k, v) for k, v in env if k not in ("MOE_CACHE_POLICY", "MOE_CACHE_CLASSES")]
    env.append(("MOE_CACHE_POLICY", "classlru"))
    env.append(("MOE_CACHE_CLASSES", classes))
    say(f"njae: RAM expert cache: classlru, {classes} classes ({'your NJAE_CLASSES' if os.environ.get('MOE_CACHE_CLASSES') else 'the launcher default for --cache-policy classlru'}; "
        "opt-in, residency only (which expert stays in RAM, not what is computed; the bit-identity check is pending); the hit-rate gain is a replay forecast, "
        "decode not measured; --cache-policy lru is the default)")
    return "classlru"


def leave_room_stage(a, env, extra, pinargs, machine):
    """ENGINE-029, stage "--leave-room": lower priority for llama-server and, unless threads are pinned or given, two physical cores left free. Returns the arguments for llama-server (a new list when -t was added)."""
    if a.leave_room:
        env.append(("MOE_CACHE_LEAVE_ROOM", "1"))      # run_child_once starts llama-server at a lower priority
        if not pinargs and not any(x in ("-t", "--threads") or x.startswith("--threads=") for x in extra):
            extra = extra + ["-t", str(max(1, machine.physical_cores() - LEAVE_ROOM_FREE_CORES))]    # hybrid CPUs keep their performance-core pinning
            say(f"njae: --leave-room: {LEAVE_ROOM_FREE_CORES} CPU cores left free (-t {extra[-1]})")
    return extra


def multi_gpu_stage(a, env, extra, mg, model, ctx, kv_q8, ub, gcache, ncmoe, ncmoe_user, tuned, stock, machine, win):
    """ENGINE-029, stage "--multi-gpu" (PROTOTYPE): the split across the cards and the second card for the long-prompt block. Returns (n_cpu_moe, arguments for llama-server)."""
    a.mg_placed = False
    a.mg_ub_over = False
    if mg:
        extra_before = extra
        ncmoe, extra = multi_gpu_apply(mg, a, extra, model, ctx, kv_q8, ub, gcache, ncmoe, ncmoe_user, tuned, machine, win)
        a.mg_placed = extra is not extra_before          # the model is split across the cards (multi_gpu_apply returns the arguments unchanged when it does not split)
        if extra is not extra_before and not stock and not os.environ.get("MOE_CACHE_GPU_DEV2"):
            # N3/MG5 (PROTOTYPE): the plugin's long-prompt block may also use the second card of the --device list when it does not fit on the first
            env.append(("MOE_CACHE_GPU_DEV2", "auto"))
            say("njae: --multi-gpu: the plugin's long-prompt GPU block may use the second card too (NJAE_GPU_DEV2=auto, PROTOTYPE)")
    return ncmoe, extra


def dense_k_ran(a, ot, extra, real_room=None):
    """LAUNCHER-1839 part 3 r2 (critic a56dc14c F1): on a dense start the room stage marked (REAL_ROOM["dense_learn"]), set REAL_ROOM["dense_k"] to the count of layers whose
    FFN weights this command really puts in RAM: the blocks of our -ot (learned or the FFN split's), 0 for llama.cpp's own placement; unset when your own -ot or
    --no-ffn-ram decides (the record then learns nothing). The learned count's start line is said only here, where it is applied."""
    rr_ = REAL_ROOM if real_room is None else real_room
    rr_.pop("dense_k", None)
    if not rr_.get("dense_learn"):
        return None
    if ot:
        m = re.match(r"blk\\\.\(([0-9|]+)\)", ot)
        if m:
            rr_["dense_k"] = len(m.group(1).split("|"))
            if getattr(a, "dense_ffn_k", None) and getattr(a, "dense_ffn_line", None):
                say(a.dense_ffn_line, err=True)
    elif not getattr(a, "no_ffn_ram", False) and not any(x in ("-ot", "--override-tensor") or x.startswith("--override-tensor=") for x in extra):
        rr_["dense_k"] = 0
    return rr_.get("dense_k")


def dense_ffn_override(a, model, ctx, kv_q8, vram_user, machine, extra, mm_bytes=0):
    """Owner lever (a), LAUNCHER-732: a pure-attention dense model bigger than the GPU keeps attention, KV and most weights on the GPU and sends the FFN weights of the last
    layers to the RAM (-ot), instead of llama.cpp's layer split, whose CPU layers also compute attention over their KV (14B at 32k: 0.9 tok/s split vs 3.4-4.0 this way).
    Returns the -ot text or None (then --fit places the layers). --no-ffn-ram turns it off; your own -ot / -ngl after -- stand."""
    if getattr(a, "no_ffn_ram", False):
        say("njae: dense model: FFN weights stay where llama.cpp's --fit puts them (--no-ffn-ram)")
        return None
    if any(x in ("-ot", "--override-tensor") or x.startswith("--override-tensor=") for x in extra):
        say("njae: dense model: your own -ot after -- stands; no FFN-in-RAM placement of ours")
        return None
    k = getattr(a, "dense_ffn_k", None)
    if k:          # LAUNCHER-1839 part 3 r2: a learned count (an earlier start of this plan shape spilled into shared GPU memory); the start line said it (bin/mcinc_loads.py)
        try:
            planner_path()
            from gguf_plan import ffn_layers
            ffn, blocks, n_next = ffn_layers(model)
            main = sorted(b for b in ffn if b < blocks - n_next)
            off = main[-int(k):]
            if off:
                return "blk\\.(" + "|".join(str(b) for b in off) + ")\\.ffn_(up|down|gate|gate_up)\\.weight=CPU"
        except Exception as e:
            say(f"njae: dense model: the learned FFN-in-RAM count could not be applied ({type(e).__name__}: {e}); the usual placement below", err=True)
        a.dense_ffn_k = None          # not applied: the usual placement below decides, and its own count is what the record learns (critic a56dc14c F1)
    why = []
    try:
        planner_path()
        from gguf_plan import dense_ffn_split
        free = float(a.vram) * 2**30 if a.vram else machine.free_vram_bytes()
        if free and mm_bytes:
            free_before = free
            free = max(free - (mm_bytes + MMPROJ_VRAM_HEADROOM), 0.0)           # a vision projector's weights and compute buffer sit in VRAM too (same as the tuner)
            if free == 0.0:      # LAUNCHER-1514: the projector took it all: say that, not "the GPU reports 0 free" (the card has memory)
                say(f"njae: dense model: no FFN-in-RAM placement, llama.cpp's --fit places the layers: the free GPU memory ({free_before / 2**20:.0f} MiB) is all taken by the vision projector and its headroom ({(mm_bytes + MMPROJ_VRAM_HEADROOM) / 2**20:.0f} MiB)")
                return None
        kv_q8 = kv_plan_type(extra, kv_q8)       # your own cache type after -- counts; q4_0 is sized as q4_0 (LAUNCHER-1063)
        margin = a.gpu_margin if a.gpu_margin is not None else 0.25
        if getattr(a, "cpu_gpu_split", None):
            margin += CPU_GPU_SPLIT_VRAM_GIB            # the split's staging tensors and its own GPU backend context (measured +56 MiB on the laptop)
        hkw = {"head_cpu": True if head_cpu_asked(a) else "auto"} if head_cpu_on(a) else {}          # LAUNCHER-1067 / 1889: passed only when on (older stubs keep their signature)
        r = dense_ffn_split(model, ctx, free, kv_q8=kv_q8, margin_gib=margin, free_source=(None if a.vram else (machine.free_vram_source() if hasattr(machine, "free_vram_source") else None)), why=why, **hkw)
    except Exception as e:
        say(f"njae: dense model: no FFN-in-RAM placement, llama.cpp's --fit places the layers ({type(e).__name__}: {e})")       # R22: never a silent skip
        return None
    placed = bool(r) and r.get("n_off") is not None          # critic a42560d4 F1: an FFN plan that cannot place the model (n_off None) hands over to --fit, which decides the head there,
    head = head_cpu_part(a, r) if placed else None           # at the KV type kv_stage picked and with dense_gpu_fit's own figures (this planner's margins differ)
    if placed:
        a.head_cpu_done, a.head_cpu_rule = True, head        # the --fit path below adds the rule when this plan hands over to llama.cpp's --fit
    head_gib = r["head"]["bytes"] / 2**30 if r and head and r.get("head") else 0.0
    if head and r.get("n_off") == 0:
        dense_ram_side_warn(a, machine, ctx, head_gib)          # LAUNCHER-1889: the head now sits in RAM: the RAM check counts it
        return head            # the head alone closes the gap: no FFN layer goes to RAM
    if not r:
        _why = "; ".join(why) or "the plan did not apply"
        if "reports 0 MiB free" in (getattr(a, "gpu_why", None) or ""):
            _why = _why.replace("the free GPU memory is unknown (no GPU found, or --vram not given)", "the card reports 0 MiB free right now (see the GPU memory line above)")      # LAUNCHER-1514: 0 free is said as 0 free, not as 'no GPU found'
        say("njae: dense model: no FFN-in-RAM placement, llama.cpp's --fit places the layers: " + _why)
        return None
    if r["n_off"] is None:
        say(f"njae: dense model: the KV cache for {ctx} tokens ({r['kv_gib']:.1f} GiB) leaves too little GPU memory even with every FFN weight in RAM; llama.cpp's --fit places the layers"
            + ("" if kv_q8 or kv_user_set(extra) else " (a q8_0 KV cache halves it, approximate: njae-server ... -- -ctk q8_0 -ctv q8_0)"))      # your own KV types: no other suggested (kv_user_set)
        return None
    if not r["n_off"]:
        return None
    lm = (getattr(a, "model_type", None) or {}).get("loop") if isinstance(getattr(a, "model_type", None), dict) else None
    if lm and lm[1] == r["n_layers"] and loop_fit_on():
        # a dense LOOPED model (none exists yet: built, not measured): the once-used layers' FFN goes to RAM first, the loop layers (run loop.count times per token) last
        off = sorted(loop_first_order(lm[1], lm[2], lm[3])[:r["n_off"]])
        layers = "|".join(str(i) for i in off)
        dense_ram_side_warn(a, machine, ctx, r.get("off_gib", r["n_off"] * r["ffn_gib"]) + head_gib)
        say(f"njae: dense looped model: the FFN weights of layers {','.join(str(i) for i in off)} go to RAM, once-used layers first; the loop layers {lm[2]}-{lm[3] - 1} "
            f"(run {lm[4]}x per token) stay on the GPU as long as they fit (source: {lm[0]}.loop.* in the GGUF header)")
        return f"blk\\.({layers})\\.ffn_(up|down|gate|gate_up)\\.weight=CPU" + ("," + head if head else "")
    layers = "|".join(str(i) for i in range(r["first_layer"], r["n_layers"]))
    dense_ram_side_warn(a, machine, ctx, r.get("off_gib", r["n_off"] * r["ffn_gib"]) + head_gib)        # LAUNCHER-1889 (rule 8): the FFN-in-RAM plan had no RAM check
    say(f"njae: dense model: attention, the KV cache and the other weights stay on the GPU; the FFN weights of layers {r['first_layer']}-{r['n_layers'] - 1} ({r['n_off']} of {r['n_layers']}, "
        f"{r.get('off_gib', r['n_off'] * r['ffn_gib']):.1f} GiB) stay in RAM (-ot; the model plus a {ctx}-token KV cache needs {r['need_gib']:.1f} GiB, the GPU has {r['free_gib']:.1f}). "
        "A plain layer split would run the attention of the RAM layers on the CPU: far slower in long chats. --no-ffn-ram turns this off")
    return f"blk\\.({layers})\\.ffn_(up|down|gate|gate_up)\\.weight=CPU" + ("," + head if head else "")


def dense_oom_replan(cmd, model, ctx, kv_q8, free_bytes, margin_gib, user_ot=False, free_source=None):
    """LAUNCHER-850: llama-server of a dense model ran out of GPU memory at load (a game or browser took memory after the plan was made). -> (new command, plain text) or
    (None, reason). One step smaller, from the free memory measured again: the FFN weights of at least one more layer go to RAM (-ot; never fewer than before + 1; without a
    free-memory figure an eighth of the layers more), or, when every layer's FFN is already there or the model is a hybrid recurrent one the FFN plan does not cover, half the
    micro-batch (-ub, its compute buffer is what scales), or a larger llama.cpp --fit margin (-fitt, +512 MiB) when --fit places the layers. Your own -ot / -ngl stand (user_ot)."""
    if user_ot:
        return None, "your own -ot stands"
    i_ot, i_ngl = (cmd.index("-ot") if "-ot" in cmd else -1), (cmd.index("-ngl") if "-ngl" in cmd else -1)
    if i_ot >= 0 and i_ngl >= 0 and cmd[i_ngl + 1] == "999" and re.fullmatch(r"\^[A-Za-z0-9_\\.]+\$=CPU", cmd[i_ot + 1]):
        # critic ffff126a N1 (LAUNCHER-1916): our head plan (-ngl 999, the head rule alone) did not fit at load: back to --fit with the head on the GPU, which places the layers by the
        # memory free now (llama.cpp's own margin), instead of an FFN rule that would replace the head rule and leave -ngl 999 with the head silently back on the GPU
        new = [x for j, x in enumerate(cmd) if j not in (i_ot, i_ot + 1, i_ngl, i_ngl + 1)]
        DENSE_PLACEMENT_WATCH[0] = "llama.cpp's --fit"
        return new, "the output head back on the GPU and no -ngl: llama.cpp's --fit places the layers (the plan with every layer on the GPU did not fit at load)"
    try:
        planner_path()
        from gguf_plan import dense_ffn_split
        r = dense_ffn_split(model, ctx, free_bytes, kv_q8=kv_q8, margin_gib=margin_gib, free_source=free_source) if free_bytes else None
    except Exception:
        r = None
    new = list(cmd)
    old_n = 0
    if "-ot" in new:
        m = re.search(r"blk\\\.\(([0-9|]+)\)\\\.ffn_", new[new.index("-ot") + 1])
        old_n = len(m.group(1).split("|")) if m else 0
    if r is None and free_bytes is None:
        try:
            from gguf_plan import dense_ffn_split as _s
            r = _s(model, ctx, 1e15, kv_q8=kv_q8, margin_gib=margin_gib)          # only for the layer count; the free memory is unknown
        except Exception:
            r = None
        if r:
            r = dict(r, n_off=0)
    if r and r["n_layers"]:
        n_layers = r["n_layers"]
        if r.get("n_off") is None:                  # even every FFN in RAM leaves too little: all of them, and a smaller micro-batch below
            want = n_layers
        else:
            want = old_n + max(1, -(-n_layers // 8)) if not free_bytes else max(r["n_off"], old_n + 1)
        if want <= n_layers:
            layers = "|".join(str(i) for i in range(n_layers - want, n_layers))
            ot = f"blk\\.({layers})\\.ffn_(up|down|gate|gate_up)\\.weight=CPU"
            if "-ot" in new:
                new[new.index("-ot") + 1] = ot
            else:
                new += ["-ot", ot]
            if r.get("n_off") is None and "-ub" in new and int(new[new.index("-ub") + 1]) >= 256:
                ub = int(new[new.index("-ub") + 1]) // 2
                new[new.index("-ub") + 1] = str(ub)
                if "-b" in new:
                    new[new.index("-b") + 1] = str(max(ub, 2048))
                return new, f"the FFN weights of all {n_layers} layers in RAM (was {old_n}) and -ub {ub}"
            return new, f"the FFN weights of {want} of {n_layers} layers in RAM (was {old_n})"
    if "-ub" in new and int(new[new.index("-ub") + 1]) >= 256:
        ub = int(new[new.index("-ub") + 1]) // 2
        new[new.index("-ub") + 1] = str(ub)
        if "-b" in new:
            new[new.index("-b") + 1] = str(max(ub, 2048))
        return new, f"-ub {ub} (was {ub * 2})"
    if "-fitt" in new:
        mib = int(new[new.index("-fitt") + 1]) + 512
        new[new.index("-fitt") + 1] = str(mib)
        return new, f"a --fit margin of {mib} MiB"
    return None, "nothing left to shrink"


CPU_GPU_SPLIT_VRAM_GIB = 0.15


def cpu_gpu_split_stage(a, env, cmd, ls, dense=True):
    """DECODE-917 (patch 0091), opt-in: for the weights of a dense model that stay in RAM (the FFN plan's -ot, or the layers --fit leaves there) the GPU also computes a
    share of their rows, fed by DMA from page-locked RAM (CUDA) or by reading the host rows in place (Vulkan), while the CPU computes the rest. Needs the kit's patched llama.cpp with patch 0091 and CUDA; the server then loads the model without mmap and without repacking (a file-backed
    mapping cannot be page-locked, a repacked tensor is not what the GPU kernels read). Returns the command; adds GGML_CPU_GPU_SPLIT to env."""
    want = getattr(a, "cpu_gpu_split", None)
    if not want:
        return cmd
    if want != "auto":
        try:
            ok = 0.05 <= float(want) <= 0.6
        except ValueError:
            ok = False
        if not ok:
            raise SystemExit("--cpu-gpu-split takes auto or a number from 0.05 to 0.6 (the GPU's share of the rows)")
    cpu_only = arg_after(cmd, "--device", "-dev") == "none" or arg_after(cmd, "-ngl", "--n-gpu-layers") == "0"
    if not dense or cpu_only:
        say("njae: --cpu-gpu-split: only a dense model on a GPU uses it (the FFN-in-RAM plan, or the layers --fit leaves in RAM); not applied here")
        return cmd
    line = llama_patch_line(ls) or ""
    m = re.search(r"patches ([0-9,]+)", line)
    if not m or "0091" not in m.group(1).split(","):
        say("njae: --cpu-gpu-split: this llama-server does not carry patch 0091 (the kit's patched llama.cpp does); not applied")
        return cmd
    cmd = list(cmd)
    if "--load-mode" in cmd:
        cmd[cmd.index("--load-mode") + 1] = "none"
    else:
        cmd += ["--load-mode", "none"]
    if "--no-repack" not in cmd:
        cmd.append("--no-repack")
    env.append(("GGML_CPU_GPU_SPLIT", want))
    say(f"njae: --cpu-gpu-split {want}: the GPU computes part of the rows of the FFN weights that stay in RAM (patch 0091); "
        "the model loads without mmap and without repacking, and about 0.15 GiB of GPU memory is kept for it")
    return cmd


# LAUNCHER-1464 (trap 13): llama-server reads LLAMA_ARG_* environment variables, and a command-line flag wins over them. The launcher plans from its own
# flags, so a setting given only through the environment is missed by the plan, and one the launcher also passes is silently overridden. The names are
# llama.cpp's (common/arg.cpp set_env, b12931). Flags with no environment name: LLAMA_ARG_NO_ENV.
LLAMA_ARG_ENV = {("-m", "--model"): "LLAMA_ARG_MODEL", ("-ngl", "--n-gpu-layers", "--gpu-layers"): "LLAMA_ARG_N_GPU_LAYERS", ("--n-cpu-moe", "-ncmoe"): "LLAMA_ARG_N_CPU_MOE",
                 ("-c", "--ctx-size"): "LLAMA_ARG_CTX_SIZE", ("-fa", "--flash-attn"): "LLAMA_ARG_FLASH_ATTN", ("--load-mode", "-lm"): "LLAMA_ARG_LOAD_MODE",
                 ("--port",): "LLAMA_ARG_PORT", ("-ub", "--ubatch-size"): "LLAMA_ARG_UBATCH", ("-b", "--batch-size"): "LLAMA_ARG_BATCH",
                 ("-ctk", "--cache-type-k"): "LLAMA_ARG_CACHE_TYPE_K", ("-ctv", "--cache-type-v"): "LLAMA_ARG_CACHE_TYPE_V", ("--cache-ram", "-cram"): "LLAMA_ARG_CACHE_RAM",
                 ("-np", "--parallel"): "LLAMA_ARG_N_PARALLEL", ("--ctx-checkpoints", "-ctxcp", "--swa-checkpoints"): "LLAMA_ARG_CTX_CHECKPOINTS", ("--jinja",): "LLAMA_ARG_JINJA",
                 ("--chat-template-file",): "LLAMA_ARG_CHAT_TEMPLATE_FILE", ("--temp", "--temperature"): "LLAMA_ARG_TEMPERATURE", ("--top-p",): "LLAMA_ARG_TOP_P",
                 ("--top-k",): "LLAMA_ARG_TOP_K", ("--min-p",): "LLAMA_ARG_MIN_P", ("--presence-penalty",): "LLAMA_ARG_PRESENCE_PENALTY",
                 ("-ot", "--override-tensor"): "LLAMA_ARG_OVERRIDE_TENSOR", ("--device", "-dev"): "LLAMA_ARG_DEVICE", ("-t", "--threads"): "LLAMA_ARG_THREADS",
                 ("--alias", "-a"): "LLAMA_ARG_ALIAS", ("--slot-save-path",): "LLAMA_ARG_SLOT_SAVE_PATH", ("--spec-type",): "LLAMA_ARG_SPEC_TYPE",
                 ("--spec-draft-n-max",): "LLAMA_ARG_SPEC_DRAFT_N_MAX", ("-md", "--model-draft"): "LLAMA_ARG_SPEC_DRAFT_MODEL", ("--moe-cache-mib",): "LLAMA_ARG_MOE_CACHE_MIB",
                 ("-fitt", "--fit-target"): "LLAMA_ARG_FIT_TARGET", ("--reasoning-budget",): "LLAMA_ARG_THINK_BUDGET", ("-rea", "--reasoning"): "LLAMA_ARG_REASONING",
                 ("--chat-template-kwargs",): "LLAMA_ARG_CHAT_TEMPLATE_KWARGS", ("--host",): "LLAMA_ARG_HOST", ("--api-key",): "LLAMA_ARG_API_KEY"}
LLAMA_ARG_READ = {"LLAMA_ARG_TEMPERATURE", "LLAMA_ARG_TOP_P", "LLAMA_ARG_TOP_K", "LLAMA_ARG_MIN_P", "LLAMA_ARG_PRESENCE_PENALTY", "LLAMA_ARG_REASONING",
                  "LLAMA_ARG_THINK_BUDGET", "LLAMA_ARG_CHAT_TEMPLATE_KWARGS"}   # sampling_args reads these as your settings (no card value over them; the sampling line says so)
LLAMA_ARG_NEG_ENV = {"LLAMA_ARG_JINJA"}      # the variables in LLAMA_ARG_ENV whose flag has a --no- twin (--jinja / --no-jinja), so LLAMA_ARG_NO_<X> is read too
LLAMA_ARG_NO_ENV = {"--no-warmup", "--mlock", "--no-mmap", "--mmap", "-nopo", "--no-op-offload", "-sps", "--slot-prompt-similarity", "--threads-batch", "-tb", "--timeout",
                    "--fit", "--no-jinja", "--no-kv-offload", "-nkvo", "--cpu-moe"}
# set by the launcher itself, or harmless for the plan (logging, CORS, the key: passed through on purpose)
LLAMA_ARG_ENV_OK = {"LLAMA_ARG_HOST", "LLAMA_ARG_CORS_ORIGINS", "LLAMA_ARG_API_KEY", "LLAMA_ARG_API_KEY_FILE", "LLAMA_ARG_LOG_COLORS", "LLAMA_ARG_LOG_FILE", "LLAMA_ARG_LOG_PREFIX",
                    "LLAMA_ARG_LOG_TIMESTAMPS", "LLAMA_ARG_LOG_VERBOSITY", "LLAMA_ARG_LOG_JSONL", "LLAMA_ARG_ENDPOINT_METRICS", "LLAMA_ARG_ENDPOINT_PROPS", "LLAMA_ARG_ENDPOINT_SLOTS"}


def model_train_ctx(model):
    """The model's own training context (<arch>.context_length in the GGUF header), or None when it cannot be read."""
    try:
        planner_path()
        from gguf_plan import read_meta, shards
        m = read_meta(shards(model)[0])              # the planner's own shard rule (fourth critic F3)
        v = m.get(f"{m.get('general.architecture')}.context_length")
        return int(v) if v else None
    except Exception:
        return None


_ENV_OT_FOLDED = False      # LAUNCHER-1692: _launch_plan copied LLAMA_ARG_OVERRIDE_TENSOR into the command as -ot; the servers and probes it starts must not also inherit the variable


def child_environ(pairs):
    """The environment of a llama-server (or probe) this launcher starts: ours plus the plan's pairs, without LLAMA_ARG_OVERRIDE_TENSOR once the plan has put its value on the command line."""
    e = dict(os.environ, **dict(pairs))
    if _ENV_OT_FOLDED:
        e.pop("LLAMA_ARG_OVERRIDE_TENSOR", None)
    return e


def llama_arg_env_lines(cmd, environ=None):
    """LAUNCHER-1464 (trap 13): one WARNING per LLAMA_ARG_* variable that is set: overridden by a flag the launcher passes, or used by llama-server but not
    counted by the launcher's plan. -> list of lines (empty when none is set)."""
    environ = os.environ if environ is None else environ
    flag_env = {f: e for fl, e in LLAMA_ARG_ENV.items() for f in fl}
    passed = {}
    for t in cmd[1:]:
        f = t.split("=", 1)[0]
        if f in flag_env:
            passed.setdefault(flag_env[f], f)
    out = []
    for name in sorted(k for k in environ if k.startswith("LLAMA_ARG_") and k not in LLAMA_ARG_ENV_OK):
        # llama.cpp also reads LLAMA_ARG_NO_<X> for a switch that has a --no- twin (common/arg.cpp, get_value_from_env, only when args_neg is set;
        # critic finding 12 and second critic finding 1: LLAMA_ARG_NO_HOST is --no-host's own variable, and -fa has no negated variable)
        neg = "LLAMA_ARG_" + name[len("LLAMA_ARG_NO_"):] if name.startswith("LLAMA_ARG_NO_") else None
        pos = neg if neg in LLAMA_ARG_NEG_ENV else name
        if pos == "LLAMA_ARG_SPEC_TYPE" and pos in passed:      # critic 86226883 L2: --spec-type and LLAMA_ARG_SPEC_TYPE go through the same append handler: both are used
            out.append(f"njae: {name}={environ[name]} is set and the launcher passes {passed[pos]} {arg_after(cmd, passed[pos]) or ''}".rstrip()
                       + ": llama-server adds the two lists together, so both are used (MTP is on if either has draft-mtp)")
        elif name == "LLAMA_ARG_OVERRIDE_TENSOR" and _ENV_OT_FOLDED:
            pass      # LAUNCHER-1692: said when it was folded into -ot
        elif pos in passed:
            v = arg_after(cmd, passed[pos]) or ""
            v = "" if re.match(r"--?[A-Za-z]", v) else v            # a switch (--jinja): the next token is another flag, not its value
            flag = ("--no-" + passed[pos].lstrip("-")) if pos != name else (f"{passed[pos]} VALUE" if v else passed[pos])     # a switch takes no value (third critic, finding 2)
            out.append(f"njae: WARNING: {name}={environ[name]} is set, but the launcher passes {passed[pos]} {v}".rstrip()
                       + f", and a command-line flag wins in llama-server: your setting is NOT used; pass it after -- instead (njae-server MODEL -- {flag})")
        elif name in KV_ENV_DRAFT and environ[name] and arg_after(cmd, *KV_FLAGS_DRAFT[KV_ENV_DRAFT.index(name)]) is not None:
            out.append(f"njae: WARNING: {name}={environ[name]} is set, but {KV_FLAGS_DRAFT[KV_ENV_DRAFT.index(name)][0]} is on the command line and wins in llama-server: "
                       "your setting is NOT used")
        elif name in KV_ENV_DRAFT and not environ[name]:
            out.append(f"njae: {name} is set but empty: ignored")
        elif name in KV_ENV_DRAFT:            # exact per path (Codex aa551d2b note 6, 3a3f83f4 note 3)
            md = arg_after(cmd, "-md", "--model-draft", "--spec-draft-model") or next((x for x in cmd if x.startswith(("-md=", "--model-draft=", "--spec-draft-model="))), None)
            mtp = mtp_in_args(cmd, environ)
            how = ("the memory plan counts the draft model's weights and the MTP draft estimate, which sizes the draft KV cache as f16, not as this type" if md and mtp
                   else "the memory plan sizes the draft model's KV cache (-md) with it" if md
                   else "the MTP draft estimate sizes the draft KV cache as f16, not as this type" if mtp
                   else "no draft in this command, so it has no effect")
            out.append(f"njae: {name}={environ[name]} is set: the draft's KV type; llama-server uses it; {how}")
        elif name in KV_ENV and not environ[name]:      # DeepSeek c203654e note 5: an empty value is no type (llama-server and the plan both ignore it)
            out.append(f"njae: {name} is set but empty: ignored (llama-server and the launcher's memory plan use f16 or the -ctk / -ctv given)")
        elif name in KV_ENV:                 # DeepSeek 7ad814bb: your KV type from the environment is planned and kept (no -ctk / -ctv of the launcher's)
            out.append(f"njae: {name}={environ[name]} is set: llama-server uses it, and the launcher's memory plan sizes it (your KV type, as -ctk / -ctv after -- would be)")
        elif name not in LLAMA_ARG_READ:     # third critic, finding 1: the sampling and thinking variables ARE read (sampling_args), so no warning for them
            out.append(f"njae: WARNING: {name}={environ[name]} is set: if llama-server reads it, the launcher's memory plan and its start lines do not "
                       "count it; pass the flag after -- instead so the plan sees it")
    return out


EXACT_FLAG_ALIASES = tuple(LLAMA_ARG_ENV) + (("--no-warmup", "--warmup"), ("--jinja", "--no-jinja"), ("--mmproj", "-mm"), ("--no-mmap", "--mmap"),      # critic 3a5c59bb: an opposite flag you typed replaces ours
                                            ("-C", "--cpu-mask"), ("-Cb", "--cpu-mask-batch"), ("-tb", "--threads-batch"), ("--cpu-strict",), ("--cpu-strict-batch",),
                                            ("--mlock",), ("--no-kv-offload", "-nkvo"), ("--cpu-moe", "-cmoe"))      # n5: -nkvo and -cmoe are spellings of flags the launcher may also put on the command
EXACT_FLAG_DEFAULTS = {"-ub": "512", "-b": str(LLAMA_DEFAULT_BATCH)}      # llama-server's own values (common/common.h n_ubatch / n_batch): not the launcher's choice
EXACT_FLAG_TOLD = ("-m", "-c", "--port", "--host")       # the model, the context (its own start line) and where it listens: not a placement or speed choice


def exact_launcher_flags(cmd, user_args=()):
    """The flags the launcher put on the llama-server command (cmd[0] is the program), from its own plan or from a launcher option you gave (--ub, --agent ...): every
    flag on it, by its first spelling, less the llama flags you typed yourself in any spelling (`-- -lm none` counts as --load-mode; `--cache-ram=4096` too), the
    model / context / port / host, and values equal to llama-server's own default. Launcher options are not mapped to flags on purpose (critic cbbe8687: a mapping
    hid flags the plan set by itself); the start line says "flags the launcher added", which holds for both.
    A repeated flag (-ot) is shown once with its count; a long value is cut, except a file or folder that exists (it has a slash), which is shown whole; a URL or inline text is cut. Used by the --exact start line (critics 9bbbccb3, 858ac81a)."""
    group = {}
    for names in EXACT_FLAG_ALIASES:
        for n in names:
            group.setdefault(n, names[0])
    canon = lambda f: group.get(f.split("=", 1)[0], f.split("=", 1)[0])
    upos = flag_positions(list(user_args))
    ua = list(user_args)
    # n5: `--mmproj auto` is the launcher's own option: the file on the command is the launcher's pick, so it is not "yours"; `--mmproj FILE` is yours
    mm_auto = lambda i, x: canon(x) == "--mmproj" and ((x.split("=", 1)[1].lower() == "auto") if "=" in x else (i + 1 < len(ua) and ua[i + 1].lower() == "auto"))      # `--mmproj auto` and `--mmproj=auto`
    users = {canon(x) for i, x in enumerate(ua) if i in upos and x.startswith("-") and not mm_auto(i, x)}
    pos = flag_positions(list(cmd))
    seen, order = {}, []
    for i, f in enumerate(cmd):
        if i == 0 or i not in pos or not f.startswith("-") or f == "--":
            continue
        c = canon(f)
        if c in users or c in EXACT_FLAG_TOLD:
            continue
        v = f.split("=", 1)[1] if "=" in f else (cmd[i + 1] if f in LLAMA_VALUE_FLAGS and i + 1 < len(cmd) else "")
        if EXACT_FLAG_DEFAULTS.get(c) == v:
            continue
        if c not in seen:
            order.append(c)
            seen[c] = []
        seen[c].append(v)
    out = []
    for c in order:
        vs = seen[c]
        if len(vs) > 1:
            out.append(f"{c} x{len(vs)}")
        else:
            v = vs[0] if len(vs[0]) <= 40 or (re.search(r"[\\/]", vs[0]) and os.path.exists(vs[0])) else vs[0][:37] + "..."      # a path (a projector file, a chat template) is shown whole: a cut one hides which file it is (critic fba96906)
            out.append(f"{c} {v}".strip())
    return out


def server_default_lines(a, cmd, ctx_defaulted, user_args=()):
    """LAUNCHER-1464 (trap 14): the settings the launcher passes where llama.cpp would pick another value by itself, said once at start."""
    out = []
    if ctx_defaulted:
        c = arg_after(cmd, "-c", "--ctx-size")
        out.append(f"njae: context {c} tokens (the launcher's default{' for --agent' if a.agent else ''}; plain llama-server would use the model's own "
                   "training context; a longer prompt is refused; --ctx N changes it)")
    if arg_after(cmd, "-fa", "--flash-attn") == "on":
        out.append("njae: flash attention on (-fa on; plain llama-server's default is auto; -- -fa auto or off changes it)")
    if getattr(a, "exact", False):      # AUDIT-PUBLIC 7: --exact keeps the token-changing modes off, but the command is still not plain llama-server's; say which flags are ours
        ours = exact_launcher_flags(cmd, user_args)      # v0.3.10.1 critics 9bbbccb3 / 858ac81a: every launcher flag on the real command, not a fixed list
        if ours:
            fa = ("flash attention (-fa on) is a different compute path from the unfused one, so answers can differ slightly from it; " if "-fa on" in ours else "")
            out.append("njae: --exact: no token-changing mode is on, but the command still carries flags the launcher added (" + ", ".join(ours) + "; environment settings are not in this list): "
                       + fa + "to change one, pass your own value (or the opposite flag, such as --warmup) after --")
    return out


def drafting_warmup(cmd, user_args):
    """DECODE-1520: -> (cmd, start line or None). llama-server b13565 runs a 2-token probe decode at load only when the target cannot roll back recurrent state
    (common_context_can_seq_rm); drafting (MTP, n-gram) asks for that rollback (n_rs_seq > 0), so the probe is skipped, and with the launcher's --no-warmup no graph
    runs at load at all. The plugin's first graph (warm start fill: 4.1 s on our test PC, Qwen4-35B-A3B UD-Q4_K_M 64k, record mtc_1214 mtp_pf_q4_1_MU) then lands
    in the user's first request: turn 1 prompt 10.9 s with MTP vs 4.7 s without (n=1 per arm, forecast). With drafting on, the launcher's own --no-warmup becomes
    --warmup (the same 2-token decode the probe runs without drafting). Your own --warmup / --no-warmup stays as you gave it."""
    # DECODE-1661: drafting = a spec type other than "none" (command line, LLAMA_ARG_SPEC_TYPE, config.ini: they add up), or a draft model with no type at all (the
    # server infers the type from it); "--spec-type none" alone is no drafting
    types = spec_type_values(cmd, os.environ)
    drafting = any(t != "none" for t in types) or (not types and any(resolve_draft_model([str(x) for x in cmd], os.environ)))
    if not drafting or "--no-warmup" not in cmd or any(x in ("--warmup", "--no-warmup") for x in user_args):
        return cmd, None
    i = cmd.index("--no-warmup")
    return cmd[:i] + ["--warmup"] + cmd[i + 1:], ("njae: drafting on: llama-server's 2-token warm-up runs at load (--warmup instead of --no-warmup), so the plugin's "
                                                  "start-up fill is not paid inside the first request (--no-warmup after -- turns it off)")


def command_stage(a, ls, model, ctx, port, ncmoe, extra, pinargs, vram_user, dense, method, profile, machine, kv_q8=False, mm_bytes=0, user_extra=None):
    """ENGINE-029, stage "command": CPU-only mode (--device none, -ngl 0), the llama-server command line with the placement and the pinning, --auto-fit for a dense model, and the line that says what the cache will manage. Returns (the command, the arguments for llama-server)."""
    a.head_cpu_done, a.head_cpu_rule = False, None          # LAUNCHER-1067: per plan (a re-plan builds the command again)
    head_ngl = False          # LAUNCHER-1916: -ngl 999 is ours (the head plan on the --fit path), so the placement read-back still runs
    if head_cpu_asked(a) and head_cpu_on(a) and not dense:          # LAUNCHER-1889: on by default, so said only when you asked for it
        say("njae: --head-cpu: not used on a MoE model (an expert layer of the same size costs far less per token on the CPU, so experts leave the GPU first)")
    cpu_only, cpu_why = cpu_only_decision(a.cpu_only, extra, machine.list_devices(ls) if not a.cpu_only else "", bool(vram_user))
    if cpu_only:
        extra = ["--device", "none"] + extra          # -ngl 0 alone still lets the KV cache land on a loaded GPU backend
        say(f"njae: CPU-only ({cpu_why}): --device none and -ngl 0, nothing is put on a GPU")
    cmd = [ls, "-m", model, "-ngl", "0" if cpu_only else "99", "--n-cpu-moe", ncmoe, "-c", str(ctx), "-fa", "on", "--load-mode", "mmap", "--no-warmup", "--port", str(port)] + pinargs + extra
    user_ngl = any(x in ("-ngl", "--n-gpu-layers", "--gpu-layers") or x.startswith(("--n-gpu-layers=", "--gpu-layers=")) for x in extra)
    if dense and not cpu_only and not user_ngl and (a.auto_fit or not a.no_auto_fit):
        # LAUNCHER-732 (laptop, RTX 4060 8 GB, Qwen3-14B Q4_K_M 8.4 GiB): -ngl 99 aborts at load ("n_gpu_layers already set by user to 99"); llama.cpp's own --fit
        # keeps 1 GiB free by default (6.3 tok/s), --fit-target 256 MiB places more layers (8.2 tok/s, same text). With -ngl set, --fit is off (fit.cpp).
        del cmd[cmd.index("--n-cpu-moe"):cmd.index("--n-cpu-moe") + 2]
        ot = dense_ffn_override(a, model, ctx, kv_q8, vram_user, machine, extra, mm_bytes)
        dense_k_ran(a, ot, extra)
        if ot:
            cmd += ["-ot", ot]
            EXPECT_CPU_WORK[0], LOAD_NONE_BY_RULE[0] = True, False     # LAUNCHER-1234 row 18: module globals, a plan returning here must not read the previous plan's values
            DENSE_PLACEMENT_WATCH[0] = False          # LAUNCHER-1916: -ngl 99 places this plan, not --fit (a re-plan must not keep the last plan's "--fit placed" line)
            return cmd, extra
        del cmd[cmd.index("-ngl"):cmd.index("-ngl") + 2]
        user_ot = any(x in ("-ot", "--override-tensor") or x.startswith("--override-tensor=") for x in extra)
        hrule, hplan = None, None
        if head_cpu_on(a) and not user_ot:
            # LAUNCHER-1067 / 1916: llama.cpp's --fit refuses to run beside ANY tensor override (b13565 common/fit.cpp: "tensor_buft_overrides already set by user, abort") and then
            # loads every layer on the GPU. So the head goes to host RAM on this path only when OUR plan puts every layer on the GPU with the head out (fits, with its margin):
            # then -ngl 999 says so and this plan, not --fit, places the layers. Otherwise no -ot, and --fit places the layers as before.
            if getattr(a, "head_cpu_done", False):
                hrule = getattr(a, "head_cpu_rule", None)
            else:
                pair = dense_gpu_fit_pair(a, model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, extra, machine), swa_full=swa_full_in(extra), n_seq=np_in(extra), head=True)
                hplan = kv_fit_entry(pair, *planned_kv(a, extra, kv_q8), model)      # critic a42560d4 F1: at the KV type kv_stage picked
                hrule = head_fit_rule(a, hplan, ctx, mm_bytes)
            if hrule:
                cmd += ["-ot", hrule, "-ngl", "999"]
                head_ngl = True
                a.head_cpu_rule = hrule          # LAUNCHER-1889: the RAM check below finds the plan by its rule
        if hrule:
            mm_ = f" and the vision projector ({(mm_bytes + MMPROJ_VRAM_HEADROOM) / 2**30:.1f} GiB)" if mm_bytes else ""
            need_ = f"{hplan['need_gib'] + ((mm_bytes + MMPROJ_VRAM_HEADROOM) / 2**30 if mm_bytes else 0.0):.1f} GiB{mm_} of {hplan['free_gib']:.1f} GiB free" if hplan else "the plan it made"
            say(f"njae: dense model, no experts: every layer on the GPU (-ngl 999) with the output head in host RAM: our plan needs {need_} at {ctx} tokens, margin included; "
                "llama.cpp's --fit is off for this start (it refuses to run beside any tensor override, -ot), so this plan, not --fit, places the layers (--no-head-cpu brings --fit back)")
        elif user_ot:          # (no -ngl of yours: this branch runs only without one)
            say("njae: dense model: your -ot after -- turns llama.cpp's --fit off (llama.cpp refuses to fit beside any tensor override): llama.cpp's default then puts every layer "
                "on the GPU, whatever the free GPU memory; add -ngl N after -- to choose how many")       # LAUNCHER-1916: never a silent --fit off
        else:
            margin = ""
            try:
                if any(x in ("-fitt", "--fit-target", "--fit", "-fit") or x.startswith(("--fit-target=", "--fit=")) for x in extra):
                    margin = " (your own --fit / --fit-target after -- stands)"
                elif isinstance((fit_help := ls_help(ls, machine.run)), FailedHelp):
                    margin = " (the llama-server's help could not be read: no --fit-target of ours; its own 1 GiB margin applies)"      # critic fda6e34e L7: not "has no --fit-target"
                elif "--fit-target" not in fit_help:
                    margin = " (this llama-server has no --fit-target: its own 1 GiB margin applies)"
                else:
                    mib = int(a.gpu_margin * 1024) if a.gpu_margin is not None else DENSE_FIT_TARGET_MIB
                    cmd += ["-fitt", str(mib)]; margin = f" and keeps {mib} MiB of GPU memory free (--fit-target; --gpu-margin GiB changes it)"
            except Exception:
                margin = " (the llama-server's help could not be read: no --fit-target of ours)"
            # AUDIT-PUBLIC 8: the margin text above is built from what was really added to cmd (never printed for a flag that is not on the command line)
            say("njae: dense model, no experts: no -ngl 99 (it makes a file bigger than the GPU abort at load); llama.cpp's --fit places the layers by free GPU memory" + margin
                + ("" if a.auto_fit else ". --no-auto-fit brings -ngl 99 back")
                + ". Nothing else to tune for a dense model: no experts, so --n-cpu-moe, the cache and --fast do not apply; --ctx N changes how much context (KV cache) must fit")
    # LAUNCHER-983: tell the log scan whether work on the CPU is part of this plan (experts on the CPU by design, FFN weights in RAM, CPU-only, a dense model the estimate says is over the GPU)
    expect = bool(cpu_only or (not dense and ncmoe not in (None, "0")) or (dense and ("-ot" in cmd or "--override-tensor" in cmd)))
    # --fit decides the layers: read and print what it chose; LAUNCHER-1916: with a tensor override of yours --fit does not run, and the line says whose placement it was
    DENSE_PLACEMENT_WATCH[0] = (("llama.cpp's default placement (your -ot turned --fit off)" if any(x in ("-ot", "--override-tensor") or x.startswith("--override-tensor=") for x in extra)
                                 else "llama.cpp's --fit") if dense and not cpu_only and "-ngl" not in cmd
                                else "this plan (-ngl 999, the output head in host RAM; --fit off)" if head_ngl else False)
    r = None
    _hrule = getattr(a, "head_cpu_rule", None)
    head_only = bool(dense and _hrule and [cmd[i + 1] for i, x in enumerate(cmd[:-1]) if x in ("-ot", "--override-tensor")] == [_hrule])     # LAUNCHER-1889: --fit plus our head rule only
    if dense and (not expect or head_only):
        pair = dense_gpu_fit_pair(a, model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, extra, machine), swa_full=swa_full_in(extra), n_seq=np_in(extra), head=head_only)
        r = kv_fit_entry(pair, *planned_kv(a, extra, kv_q8), model)          # flags or environment (DeepSeek c203654e note 1), else the type kv_stage picked (critic a42560d4 F1)
        if not head_only:
            expect = bool(r and not r["fits"])
        ram_gib = ((r.get("over_gib") or 0.0) if r and not r["fits"] else 0.0) + ((r["head"]["bytes"] / 2**30) if r and r.get("head_cpu") else 0.0)
        if r and not cpu_only and ram_gib > 0:
            dense_ram_side_warn(a, machine, ctx, ram_gib)       # the part --fit leaves in RAM plus the head our rule keeps there (LAUNCHER-1889: a head plan was never checked)
    EXPECT_CPU_WORK[0] = expect
    LOAD_NONE_BY_RULE[0] = False
    if dense and not cpu_only and not expect and "--load-mode" in cmd:
        why = load_mode_fit_none(a, cmd, extra, machine, ctx, dense_gpu_fit_pair(a, model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, extra, machine), swa_full=swa_full_in(extra), n_seq=np_in(extra)), *kv_given(extra))
        if why:
            cmd[cmd.index("--load-mode") + 1] = "none"
            LOAD_NONE_BY_RULE[0] = True
            say("njae: " + why)
    elif dense and not cpu_only and "--load-mode" in cmd:
        why = load_mode_low_ram(a, cmd, extra, machine, model, r["over_gib"] if r and r.get("over_gib") is not None else None)
        if why:
            cmd[cmd.index("--load-mode") + 1] = "none"
            LOAD_NONE_BY_RULE[0] = True
            say("njae: " + why)
    # LAUNCHER-1691 (owner yes E-344, v0.4.0): the stock path loads a MoE model with CPU-side experts with --load-mode none, not only when the launcher turns on the GPU expert cache
    # (CACHE-1187). Same fit test and the same exceptions (--exact, --stock, -ot, a load flag of yours; --load-mode mmap after -- turns it off); the commit check may still step back to mmap.
    if (method == "none (stock)" and not dense and not cpu_only and "--load-mode" in cmd
            and ((LAUNCHER_CACHE[0] and getattr(a, "cuda_listing", False)) or str(ncmoe) not in ("", "0", "None"))):
        _gc = bool(LAUNCHER_CACHE[0] and getattr(a, "cuda_listing", False))
        if _gc or getattr(machine, "windows", False):
            why = load_mode_cache_none(a, cmd, extra, machine, model, arg_after(extra, "--cache-ram", "-cram"), gpu_cache=_gc)
        else:      # LAUNCHER-1691 (main 12-25): Windows only. On Linux the mapped pages are page cache the system can take back; none made them private memory
            why = None
            if load_mode_cache_none(a, cmd, extra, machine, model, arg_after(extra, "--cache-ram", "-cram"), gpu_cache=False):
                say("njae: load: --load-mode mmap kept on Linux: --load-mode none is the default on Windows only. On our test laptop (CUDA, Qwen3.6-35B-A3B UD-IQ3_XXS, 64k, "
                    "two runs per arm, other jobs beside it, drafting off, a forecast) none was ready later (9.8 s instead of 6.4 after the file was dropped from the page cache, 14.3 s instead of 2.9 with it cached) "
                    "and left less RAM free (8.4 GiB instead of 15.1 at the lowest), because mapped pages "
                    "are page cache Linux can take back; --load-mode none after -- uses it anyway")
        if why:
            cmd[cmd.index("--load-mode") + 1] = "none"
            say("njae: " + why)
    lazy_table_stage(cmd, extra, model, machine, ls, by_rule="--load-mode" in cmd and cmd[cmd.index("--load-mode") + 1] == "none")      # LAUNCHER-1010
    if method == "none (stock)":
        pass
    elif ncmoe == "0":
        if any(x in ('-ot', '--override-tensor') or x.startswith('--override-tensor=') for x in list(extra) + list(cmd)):
            # critic F1: `extra` also holds the rule inkling_loop_stage added; only what the user typed after -- makes it "your" rule
            say(f"njae: {ot_cpu_managed_text(cmd, model, own=not any(x in ('-ot', '--override-tensor') or x.startswith('--override-tensor=') for x in (extra if user_extra is None else user_extra)))}; the rest of the experts fit in your GPU memory (profile {profile}; plugin loaded by {method})")
        else:
            say(f"njae: all experts fit in your GPU memory; the cache has nothing to manage for this model/context (profile {profile}; plugin loaded by {method})")
    else:
        say(f"njae: experts of {ncmoe} layers stay on the CPU and are managed by the cache; profile {profile}; plugin loaded by {method}")
    return cmd, extra


def template_stage(a, extra, model, dry=False):
    """AGENTS-992, stage "chat template": a model whose own template raises "System message must be at the beginning." (Qwen3.8: 27B, Flash-Next) answers HTTP 500 to
    Claude Code, which sends system messages mid-conversation. Gives llama-server a copy fixed by one line (a later system message becomes a user turn; made from the
    model's own template, planner/chat_template_fix.py) with --chat-template-file, plus --jinja when the template file needs it. Your own --chat-template[-file] / --no-jinja
    after -- (or LLAMA_ARG_CHAT_TEMPLATE[_FILE] / LLAMA_ARG_JINJA=off / LLAMA_ARG_NO_JINJA in the environment) win. INKLING-THINK: Inkling 2's own template cannot turn
    thinking off (reasoning_effort "none", enable_thinking false and --reasoning off were all ignored, and a turn could think until max_tokens with no answer); its copy
    opens the answer as a text block when thinking is off. A model file with a separate tool-use template keeps its own templates (llama-server would drop the tool-use
    one with --chat-template-file). Returns the flags to add."""
    try:
        planner_path()
        import chat_template_fix as ctf
        own = ctf.model_template(model)
        if ctf.user_chose_template(extra):
            if ctf.needs_inkling_fix(own):
                say("njae: WARNING: you chose your own chat template or turned Jinja off (after -- or in a LLAMA_ARG_* variable); this model's own template cannot "
                    "turn thinking off (reasoning_effort \"none\", enable_thinking false and --reasoning off are ignored by it), so unless your template handles it, "
                    "thinking stays on", err=True)
            return []
        f, kind = ctf.fix_any(own)
        if f and ctf.model_tool_use_template(model):
            say("njae: WARNING: this model's chat template needs the launcher's " + ("thinking-off" if kind == "thinking-off" else "mid-conversation system message")
                + " fix, but the model file also has a separate tool-use template, which llama-server would drop with --chat-template-file; the model's own "
                "templates are kept, so " + ("thinking off is NOT honoured (the model thinks anyway)" if kind == "thinking-off" else
                                             "a later system message still fails (HTTP 500)") + "; pass your own template after -- to change that", err=True)
            return []
        path, text = ctf.fixed_template_file(model, CACHE_DIR, write=not dry)
        if not path and ctf.needs_fix(own):
            say("njae: WARNING: this model's chat template refuses system messages in the middle of a conversation (Claude Code sends them: HTTP 500), and the automatic "
                "fix does not recognise its shape; pass your own template: -- --chat-template-file FIXED.jinja", err=True)
    except Exception as e:      # LAUNCHER-1234 row 14: said, not silent (Claude Code then gets HTTP 500 on a model with a strict template)
        say(f"njae: could not check or fix the chat template ({type(e).__name__}: {e}): the model's own template is used", err=True)
        return []
    if not path:
        return []
    if kind == "thinking-off":
        checked = ctf.inkling_checked(own)
        say("njae: this model's own chat template cannot turn thinking off (it ignores reasoning_effort \"none\", enable_thinking false and --reasoning off: "
            "the model thinks anyway and can spend the whole answer length thinking, with no answer); using a copy that opens the answer as text when a request "
            "turns thinking off (reasoning_effort \"none\", chat_template_kwargs enable_thinking false or reasoning_effort none / 0, or --reasoning off after --; "
            "a numeric top-level reasoning_effort is not read by llama-server; within one request any off setting wins over an on one): " + path + "; "
            + (f"checked on our laptop with {checked} (one run each, forecast)" if checked else
               "this template is not the Inkling 2 Mini one that was checked: the copy is ASSUMED to work (not run)")
            + "; requests that declare tools are NOT changed and keep thinking (with the answer opened as text the model stopped calling tools in that check); "
            "the model may still open a thinking block after its text (it comes back as reasoning, not as the answer); with thinking on the prompt is the "
            "model's own; continuing a prefilled assistant message is unchanged "
            "(--chat-template-file FILE after -- uses your own; --exact or --stock keeps the model's own template)")
    else:
        say("njae: this model's chat template refuses system messages in the middle of a conversation (some clients, Claude Code among them, send them: such a request would fail with HTTP 500 "
            f"\"System message must be at the beginning\"); using a copy fixed by one line, a later system message becomes a user turn: {path}; "
            "for such requests the prompt the model sees, and so the answer, differs from plain llama.cpp's "
            "(--chat-template-file FILE after -- uses your own; --exact or --stock keeps the model's own template)")
    return ["--chat-template-file", path] + ([] if "--jinja" in extra else ["--jinja"])


def template_own_note(a, extra, model):
    """INKLING-THINK (R22): --exact / --stock keep the model's own template; when that template cannot turn thinking off, say so at start. Returns [] (no flags)."""
    try:
        planner_path()
        import chat_template_fix as ctf
        if not ctf.user_chose_template(extra) and ctf.needs_inkling_fix(ctf.model_template(model)):
            say("njae: WARNING: " + ("--exact" if a.exact else "--stock") + " keeps this model's own chat template, which cannot turn thinking off: "
                "reasoning_effort \"none\", enable_thinking false and --reasoning off are ignored, the model thinks on every turn and can use the whole answer "
                "length thinking (no answer); without " + ("--exact" if a.exact else "--stock") + " the launcher uses a copy that honours thinking off", err=True)
    except Exception as e:
        say(f"njae: could not check the chat template ({type(e).__name__}: {e})", err=True)
    return []


# ---- LAUNCHER-994: measured auto-tune (logic and cache file: bin/moe_cache_autotune.py) ------------------------------------------------------------------------
def autotune_machine_sig(machine, ls):
    """What makes a tuned pick valid on this computer and no other: CPU, cores, RAM (rounded to GiB), the GPUs and their total memory (free memory is left out:
    it changes every minute), the OS and the llama-server build (size + content, LAUNCHER-1251)."""
    try:
        devs = re.sub(r"\(\s*(\d+) MiB,\s*\d+ MiB free\s*\)", lambda m: f"({int(m.group(1)) // 1024} GiB)", machine.list_devices(ls) or "")
    except Exception:
        devs = ""
    try:                 # LAUNCHER-1251: the program's content, not its modification time (a kit unpacked again kept nothing of its stored picks)
        planner_path()
        from load_record import content_id
        build = f"{os.path.getsize(ls)}:{content_id(ls)}"
    except Exception:
        build = ""
    try:
        mem = round(machine.mem_total() / 2**30)
    except Exception:
        mem = 0
    return {"cpu": cpu_name(), "cores": machine.physical_cores(), "ram_gib": mem, "gpus": sorted(set(l.strip() for l in devs.splitlines() if "MiB" in l or "GiB" in l)),
            "os": "windows" if machine.windows else sys.platform, "llama_server": build}


def _deep_sample(path, points=32, block=64 << 10):
    """LAUNCHER-1986: sha256 (12 hex) of POINTS spread-out BLOCKs of a file, on top of content_id's 8 samples, for a file too big to hash whole (a finetune that agrees on
    those 8 spots and the size is told apart here; still a sample, not a full hash). "" for a small file (content_id hashed it whole)."""
    import hashlib
    from load_record import FULL_HASH_MAX
    size = os.path.getsize(path)
    if size <= FULL_HASH_MAX:
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for i in range(points):
            f.seek(max(0, (size - block) * i // max(points - 1, 1)))
            h.update(f.read(block))
    return h.hexdigest()[:12]


def autotune_model_id(model):
    """Name, size and a content sample (LAUNCHER-1251: a model copied again, e.g. to another drive or over the network, keeps its stored pick). LAUNCHER-1986: of a split
    model every part counts (the number of parts, the sum of the sizes, a fingerprint of each part), not the first part alone, and a file too big to hash whole gets
    a deeper sample on top of content_id's."""
    try:
        planner_path()
        from load_record import content_id
        parts = model_parts(model) or [model]
        total = sum(os.path.getsize(q) for q in parts)
        cid = content_id(parts[0]) + _deep_sample(parts[0])
        if len(parts) > 1:
            import hashlib
            cid += "+" + hashlib.sha256("|".join(f"{os.path.getsize(q)}:{content_id(q)}{_deep_sample(q)}" for q in parts[1:]).encode()).hexdigest()[:12] + f"x{len(parts)}"
        return f"{os.path.basename(model)}:{total}:{cid}"
    except Exception:
        return os.path.basename(model)


AUTOTUNE_PROMPT = ("The lighthouse keeper had kept a logbook for thirty-one years, and in all that time he had never once written down a lie. "
                   "So when the ship appeared on the horizon on the first calm morning of October, with no flag, no lights and no one on deck, "
                   "he sat at his small wooden table for a long while before he picked up the pen. ")


def _takes_kw(fn, name):
    try:
        import inspect
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def autotune_probe(cmd, env, left_s, decode_n, record=None, load_cap=None):
    """(see _autotune_probe) plus LAUNCHER-1042: a probe the memory guard stopped says so in "guard_stop", which aborts the whole tune. record: a function cmd -> Recorder
    (load_recorder_for): the probe's load is a measurement like a real start's (follow-up 2)."""
    holder = {}
    r = _autotune_probe(cmd, env, left_s, decode_n, holder, record, load_cap)
    g = holder.get("guard")
    if not r.get("ok") and g is not None and getattr(g, "stopped", None):
        r["guard_stop"] = str(g.stopped)
    return r


def probe_failure_text(what, status, left_s):
    """TOOLS-1642 item 14.4: the auto-tune probe's failure in words: status 0 is no answer inside the time left (a timeout), not an HTTP code."""
    if status == 0:
        return f"the {what} probe got no answer in the time left ({max(left_s, 0):.0f} s of the budget): the server is too slow for it"
    return f"the {what} probe failed (HTTP {status})"


def decode_probe_too_slow(quick_tps, decode_n, left_s, margin_s=0.0):
    """TOOLS-1642 item 14.4: the reason (text) when a decode probe of decode_n tokens cannot finish in left_s seconds at the speed an 8-token pre-check measured (quick_tps), else None.
    No pre-check speed: None (the probe runs as before and its own failure text says what happened)."""
    if not quick_tps or quick_tps <= 0:
        return None
    need = float(decode_n) / float(quick_tps)
    if need <= left_s - margin_s:
        return None
    return (f"too slow to measure: decode runs at about {quick_tps:.1f} tok/s, so a {int(decode_n)}-token probe needs about {need:.0f} s and {max(left_s, 0):.0f} s are left "
            "(a dense model that spills into RAM is this slow); the plan as it is runs untuned")


def _autotune_probe(cmd, env, left_s, decode_n, holder, record=None, load_cap=None):
    """The real runner for moe_cache_autotune.tune: start llama-server with `cmd` on a free local port, wait until it is healthy (its load time), send one request that
    reads a ~1.5k-token prompt (prompt tok/s) and one that writes decode_n tokens (decode tok/s), stop the server. Never raises; a failure is {"ok": False, "error": ...}."""
    import moe_cache_autotune as at
    rec = None
    if record is not None:
        try:
            rec = record(cmd)           # reads the free memory once (nvidia-smi): before the probe's clock starts
        except Exception:
            rec = None
        if rec is not None and not user_set_log_verbosity(cmd, env):
            env = dict(env, LLAMA_ARG_LOG_VERBOSITY="4")        # the buffer lines only come at verbosity 4; the probe's log is never shown
    t0 = time.monotonic()
    left = lambda: left_s - (time.monotonic() - t0)
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
    cmd = at.set_flag(at.set_flag(list(cmd), "--port", port), "--host", "127.0.0.1")
    key = dict(env).get("LLAMA_API_KEY")
    errf = tempfile.TemporaryFile()       # stderr is kept (never shown) to recognise llama.cpp's known load abort (kv_abort below) and to record the load; closed in the finally
    kw = {"env": env, "stdout": subprocess.DEVNULL, "stderr": errf}
    if sys.platform.startswith("linux"):
        kw["preexec_fn"] = _own_group_child          # SERVER-1465: a group signal reaches the probe once (the finally below stops it)
    try:
        refuse_cwd_backends(cmd[0])
        p = subprocess.Popen(cmd, **kw)
        OWN_SERVER_PIDS.add(p.pid)
    except OSError as e:
        errf.close()
        return {"ok": False, "error": f"could not start llama-server: {e}"}
    try:
        if WINDOWS:
            try:
                _kill_with_parent_windows(p, None)
            except Exception:
                pass
        try:
            guard = start_commit_guard(p, env)
        except Exception:
            guard = None
        holder["guard"] = guard
        while not healthy(port, key):
            if p.poll() is not None:
                r = {"ok": False, "error": f"llama-server stopped while loading (exit {p.returncode})" + (": " + str(guard.stopped) if guard is not None and guard.stopped else "")}
                try:
                    errf.seek(0, 2); errf.seek(max(0, errf.tell() - 65536))
                    if GGML_ABORT_RE.search(errf.read().decode("utf-8", "replace")):
                        r["kv_abort"] = True          # the known abort (Granite 1B with a q8_0 KV cache): the caller may measure the same plan with f16 KV
                except Exception:
                    pass
                return r
            if left() <= 0:
                return {"ok": False, "error": "the load did not finish in the time left"}
            if load_cap and time.monotonic() - t0 > load_cap:
                return {"ok": False, "slow_load": True, "load_s": round(time.monotonic() - t0, 1), "error": f"the load took over {load_cap:.0f} s (stopped: too slow to tune)"}
            time.sleep(0.5)
        load_s = time.monotonic() - t0
        if left() <= 0:           # healthy, but after the time was up (a slow poll): the budget is the owner's limit, so this plan is not measured
            return {"ok": False, "load_s": load_s, "error": "the load did not finish in the time left"}
        url = f"http://127.0.0.1:{port}/completion"
        if left() > 20:      # one untimed pass of the same prompt first: the first pass pages the experts in and wakes the GPU, which would make the first plan look slow
            http(url, {"prompt": AUTOTUNE_PROMPT * 11, "n_predict": 1, "cache_prompt": False, "temperature": 0}, key, timeout=max(5, left()))
        st, body = http(url, {"prompt": AUTOTUNE_PROMPT * 11, "n_predict": 1, "cache_prompt": False, "temperature": 0}, key, timeout=max(5, left()))
        pp = json.loads(body).get("timings", {}) if st == 200 else {}
        if not pp.get("prompt_per_second"):
            return {"ok": False, "load_s": load_s, "error": probe_failure_text("prompt", st, left())}
        # TOOLS-1642 item 14.4: a slow model (the dense 27B at 2 tok/s) cannot write decode_n tokens in the time left: the request then timed out after the whole budget and
        # was reported as "HTTP 0". A short pre-check (8 tokens) measures the speed; when decode_n tokens do not fit, the plan is stopped here with the real reason.
        st, body = http(url, {"prompt": "Write a long story about a lighthouse.", "n_predict": 8, "ignore_eos": True, "cache_prompt": False, "temperature": 0.7}, key, timeout=max(5, left()))
        quick = json.loads(body).get("timings", {}).get("predicted_per_second") if st == 200 else None
        why_slow = decode_probe_too_slow(quick, decode_n, left())
        if why_slow:
            return {"ok": False, "load_s": load_s, "slow_decode": True, "error": why_slow}
        st, body = http(url, {"prompt": "Write a long story about a lighthouse.", "n_predict": int(decode_n), "ignore_eos": True, "cache_prompt": False, "temperature": 0.7}, key,
                        timeout=max(5, left()))
        dd = json.loads(body).get("timings", {}) if st == 200 else {}
        if not dd.get("predicted_per_second"):
            return {"ok": False, "load_s": load_s, "error": probe_failure_text("decode", st, left())}
        return {"ok": True, "load_s": load_s, "prompt_tps": pp["prompt_per_second"], "prompt_n": pp.get("prompt_n"),
                "decode_tps": dd["predicted_per_second"], "decode_n": dd.get("predicted_n")}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        try:
            p.terminate(); p.wait(timeout=20)
        except Exception:
            try:
                p.kill(); p.wait(timeout=10)
            except Exception:
                pass
        if rec is not None:
            try:
                errf.seek(0)
                for ln in errf.read().decode("utf-8", "replace").splitlines():
                    rec.feed(ln)
                rec.finish()            # after the server ended: the exit table is in the log too; a load that ran out of GPU memory records its failed edge
            except Exception:
                pass
        try:
            errf.close()
        except Exception:
            pass


def commit_fits(a, cmd, env, argv, model, ctx, ncmoe, ub, kv_q8, gpu, machine, mm_bytes=0):
    """LAUNCHER-1042: (True, "") when the LAUNCHER-991 commit check would start `cmd` as it is; (False, why) when it would refuse it or shrink it (a probe of the unshrunk plan is
    the load that crashed the desktop). Same decision as commit_stage, said nowhere. Without a Windows commit figure, with --no-commit-check or NJAE_COMMIT_CHECK=0
    commit_stage changes nothing, and so everything fits."""
    old_notes, old_quiet, old_cpu = getattr(_TL, "notes", None), getattr(_TL, "quiet", 0), EXPECT_CPU_WORK[0]
    _TL.notes, _TL.quiet = [], old_quiet + 1
    try:
        new_cmd, _n, _u, _k, refusal = commit_stage(a, list(cmd), list(env), argv, model, ctx, ncmoe, ub, kv_q8, gpu, machine, mm_bytes)
    finally:
        _TL.quiet, EXPECT_CPU_WORK[0] = old_quiet, old_cpu
        if old_notes is None:
            del _TL.notes
        else:
            _TL.notes = old_notes
    if refusal:
        return False, refusal
    if list(new_cmd) != list(cmd):
        return False, "the commit check would shrink this plan (smaller batch, mmap, more weights in RAM)"
    return True, ""


_VRAM_AS_GIVEN = object()     # autotune_stage: no vram_user passed (tests, older callers): a.vram is taken as the user's own value


def autotune_ctv_key(k, v):
    """The V part of the auto-tune key: V's type (unset = llama.cpp's f16) whenever it is not K's (unset = f16); None (no entry) when both are the same type or none
    is set, so the keys stored with no type or with q8_0 / q8_0 still match (DeepSeek e4692071 note 3: -ctk q4_0 alone had the key of q4_0 / q4_0)."""
    if k is None and v is None:
        return None
    return (v or "f16") if (v or "f16") != (k or "f16") else None
