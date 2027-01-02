# mcinc_launch_body: part of bin/moe_cache.py (dense spill stage, served-edge checks, commit stage and _launch_plan; CLEANUP-1697 P6), run into its globals
def inherited_kv_env(env):
    """(name, value) of LLAMA_ARG_CACHE_TYPE_K / _V in the inherited environment that the launcher's own env list does not already set (LAUNCHER-2008, critic N-F1):
    an empty value counts as not set on both sides, as kv_given and llama-server treat it, so an empty launcher value does not hide a real inherited one."""
    have = {k for k, v in env if v}
    return [(n, os.environ[n]) for n in KV_ENV if os.environ.get(n) and n not in have]


def dense_rule_off_note(a, cmd, ctx, ls, machine):
    """LAUNCHER-2022 (critic-2 N1): NJAE_DENSE_SPILL_RULE=0 at 128k+: the over line (and the loud one past 2.0 GiB) for the plan as it runs; nothing is changed (your switch)."""
    try:
        tr = dense_gpu_fit_pair(a, a.model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, cmd, machine), swa_full=swa_full_in(cmd), n_seq=np_in(cmd))
        fo = kv_fit_entry(tr, *kv_given(cmd), a.model) if tr else None
        if fo and not fo.get("fits") and fo.get("need_gib") is not None and fo.get("free_gib") is not None:
            dense_over_note(ctx, np_in(cmd), fo["need_gib"], fo["free_gib"], fo["over_gib"], "estimated from the GGUF header", " (NJAE_DENSE_SPILL_RULE=0: the rule is off, the plan runs as planned)",
                            np1_hint=str(np_in(cmd)) != "1")
    except Exception as e:
        if os.environ.get("MOE_CACHE_DEBUG"):
            say(f"njae: dense rule-off line skipped ({type(e).__name__}: {e})", err=True)


def ctx_after_dense(a, ctx):
    """LAUNCHER-2020 (critic-2 N4): the context the later stages plan at: the one dense_spill_stage shortened to (dense_ctx_shrink), else ctx."""
    return a.dense_ctx_shrunk[1] if getattr(a, "dense_ctx_shrunk", None) else ctx


def dense_spill_stage(a, cmd, ub, user_argv, ctx, ls, machine, dense):
    """LAUNCHER-1067 / TEST-1205 arm D, default since LAUNCHER-1225 (items 607 + 614): a dense model that still spills out of GPU memory at 128k+ (after the KV ladder) on Windows gets
    -np 1 (one slot: llama.cpp's per-slot buffers go; 449 MiB freed on the 27B) and -ub 256 (half the compute buffer; at 128k exactly -ub 1024, owner decision 2026-12-19: dense_spill_ub). Measured scope: PC RX 9070 XT, 27B UD-IQ4_XS, 128k,
    6-turn, one A and one B on a quiet PC (forecast): A 270.1 prompt / 8.57 decode, B 382.7 / 10.58 = +41.7 % / +23.5 %; quality gate item 357 passed (KLD ~0, top-1 100 %).
    Below 128k it is OFF by default: at 64k the 27B lost 49 % prompt (item 606_r, +9.4 % decode). The env switch overrides both ways: NJAE_DENSE_SPILL_RULE=1 forces it on
    from 64k up (the old test switch), =0 forces it off. Never with --exact, the user's own -np / --parallel / -ub / --ub, or a plan that does not spill. Returns (cmd, ub)."""
    a.dense_ctx_shrunk = None          # LAUNCHER-2020 (critic-2 N3): one plan's shortened context never carries into the next plan on the same arguments
    PLAN_OVER_MIB[0] = None          # LAUNCHER-1932 (critic-2 N1 on f7bfd95a): a start that is not over keeps no figure
    sw = os.environ.get("MOE_CACHE_DENSE_SPILL_RULE", "")
    sw_m = os.environ.get("MOE_CACHE_DENSE_SPILL_MARGIN", "").strip().lower()
    if sw_m and sw_m not in ("1", "true", "yes", "on", "0", "false", "no", "off"):
        say(f"njae: NJAE_DENSE_SPILL_MARGIN={sw_m}: not understood (1 turns the option on, 0 keeps it off): ignored", err=True)      # critic-fable-2 M2 (R22)
    elif sw_m in ("1", "true", "yes", "on"):
        why_not = ("NJAE_DENSE_SPILL_RULE=0 switches the dense spill logic off" if sw == "0" else "NJAE_DENSE_SPILL_RULE=1 forces the 128k rule" if sw == "1" else
                   "--exact" if a.exact else "this is not a dense model" if not dense else f"{int(ctx or 0) // 1024}k is the dense spill rule's range (128k and up)" if int(ctx or 0) >= DENSE_SPILL_DEFAULT_CTX else "")
        if why_not:
            say(f"njae: NJAE_DENSE_SPILL_MARGIN=1: not applied ({why_not})", err=True)
    if sw == "0":
        if dense and not a.exact and int(ctx or 0) < DENSE_SPILL_DEFAULT_CTX:
            dense_spill_unruled_line(a, cmd, ctx, ls, machine, user_argv)       # critic-opus-20 low: the rule's own switch off still says the plan spills
        elif dense and not a.exact and machine.windows:          # LAUNCHER-2022 (critic-2 N1 on ab783995): at 128k+ the switch off said nothing, even 4 GiB over
            dense_rule_off_note(a, cmd, ctx, ls, machine)
        return cmd, ub
    if a.exact or not dense:
        return cmd, ub
    forced = sw == "1"
    floor = DENSE_SPILL_MIN_CTX if forced else DENSE_SPILL_DEFAULT_CTX
    if int(ctx or 0) < floor:
        if not forced:
            done = dense_spill_margin_default(a, cmd, ub, ctx, ls, machine, user_argv)
            if done:
                return done
        dense_spill_unruled_line(a, cmd, ctx, ls, machine, user_argv)
        return cmd, ub
    if not forced and not machine.windows:
        # R19 (critic of 347bbf3): measured only on Windows (AMD Vulkan, where a plan that does not fit spills into shared memory); elsewhere off until measured
        say(f"njae: dense spill rule: off on this machine (measured only on Windows; NJAE_DENSE_SPILL_RULE=1 turns it on)", err=True)
        return cmd, ub
    why = "NJAE_DENSE_SPILL_RULE=1, forced on" if forced else f"default at {DENSE_SPILL_DEFAULT_CTX // 1024}k+; NJAE_DENSE_SPILL_RULE=0 turns it off"
    if a.ub != "auto" or any(x in ("-np", "--parallel", "-ub", "--ubatch-size") or x.startswith(("--parallel=", "--ubatch-size=")) for x in user_argv):
        say(f"njae: dense spill rule ({why}): your own -np / -ub win: not applied", err=True)
        try:            # LAUNCHER-1932 (critic-2 F4): say how far your plan is over, as below 128k (it said nothing)
            tr = dense_gpu_fit_pair(a, a.model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, cmd, machine), swa_full=swa_full_in(cmd), n_seq=np_in(cmd))
            fo = kv_fit_entry(tr, *kv_given(cmd), a.model) if tr else None
            if machine.windows and fo and not fo.get("fits") and fo.get("need_gib") is not None and fo.get("free_gib") is not None:      # critic-2 N4: Windows only
                dense_over_note(ctx, np_in(cmd), fo["need_gib"], fo["free_gib"], fo["over_gib"], "estimated from the GGUF header", " (with your own -np / -ub: the rule is not applied)",
                                np1_hint=str(np_in(cmd)) != "1")
        except Exception:
            pass
        return cmd, ub
    try:
        triple = dense_gpu_fit_pair(a, a.model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, cmd, machine), swa_full=swa_full_in(cmd), n_seq=np_in(cmd))
        fit = kv_fit_entry(triple, *kv_given(cmd), a.model)
    except Exception:
        fit = None
    if not fit or fit.get("fits"):
        say(f"njae: dense spill rule ({why}): " + ("the plan does not spill: not applied" if fit else "no GPU memory estimate: not applied"), err=True)
        return cmd, ub
    new = [x for x in cmd]
    # Opus critic #2 L1: "fits at -np 1 -ub 256" is read from the SAME sized plan the KV ladder uses (rule=True: its stored -np 1 -ub 256 record when there is one), so the two cannot disagree
    fits256 = None
    try:
        tr = dense_gpu_fit_pair(a, a.model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, cmd, machine), rule=True, swa_full=swa_full_in(cmd), n_seq=np_in(cmd))
        fr = kv_fit_entry(tr, *kv_given(cmd), a.model) if tr else None
        if fr and fr.get("one_slot"):
            fits256 = bool(fr.get("fits"))          # L6: an entry that is not the -np 1 plan says nothing about -ub 256: stay unknown and use the default plan's estimate
    except Exception:
        fits256 = None
    rub = dense_spill_pick_ub(ctx, fit.get("np1_saves_gib", 0.0), fit.get("over_gib"), fits256)
    new = set_cmd_flag(new, "-ub", str(rub), ("--ubatch-size",))
    new = set_cmd_flag(new, "-np", "1", ("--parallel",))
    a.spill_locked = True             # the auto-tune leaves -ub / -np alone (autotune_stage)
    ub_saves = dense_spill_ub_saves(rub)
    after = max(fit['over_gib'] - fit.get('np1_saves_gib', 0.0) - ub_saves, 0.0)
    a.dense_spill_after_gib = after
    c_run, after_run = ctx, after          # critic-2 N-a on 05add229: `after` stays the rule's figure at ctx (its line, a.dense_spill_after_gib); after_run is the plan that runs
    if round(after, 1) > DENSE_OVER_LOUD_GIB and machine.windows:       # LAUNCHER-2022 (rule 8; critic-2 F2): still past the crash mark after the rule: shrink FIRST, then the note is for the plan that runs
        shr = dense_ctx_shrink(a, ctx, machine, ls, new, after, credit=ub_saves, why=f"the -np 1 / -ub {rub} rule leaves it there")
        if shr:
            new = shr
            _, c_run, after_run = (getattr(a, "dense_ctx_shrunk", None) or (ctx, ctx, after))[:3]
    if after_run > 0 and machine.windows and fit.get("need_gib") is not None and fit.get("free_gib") is not None:      # critic-2 N4: a forced rule elsewhere says nothing of shared memory       # LAUNCHER-1932 (critic-2 F4): still over after the rule: the same plain line as below 128k, read by chainkit and the spill watch
        dense_over_note(c_run, 1, fit["free_gib"] + after_run, fit["free_gib"], after_run, "planner estimate after the rule's -np 1 and -ub " + str(rub) + (f" at the shortened context" if c_run != ctx else ""), "", np1_hint=False)
    say(f"njae: dense spill rule ({why}): the plan spills {fit['over_gib']:.1f} GiB at {ctx // 1024}k (estimate with 4 slots and -ub 512): "
        f"-np 1 (frees {fit.get('np1_saves_gib', 0.0):.1f} GiB of per-slot state, from the GGUF header) and -ub {rub} (" + (f"frees about {ub_saves:.2f} GiB" if ub_saves >= 0 else f"costs about {-ub_saves:.2f} GiB more than -ub 512: faster prompts, the memory estimate counts it") + ", compute buffer scaled from one measurement on the 27B) "
        f"leave about {after:.1f} GiB spilled (planner estimate, not measured on this run); GPU weights {fit['model_gib']:.1f} GiB = file minus token embedding {fit['host_side_gib']:.1f} GiB (kept on the CPU)" + (" (a tied model: its output copy of the embedding is on the GPU and counted)" if (fit.get("head") or {}).get("tied") else "")
        + (f" minus MTP {fit['mtp_skipped_gib']:.1f} GiB (not loaded while MTP is off)" if fit['mtp_skipped_gib'] > 0 else "") + (f"; -ub {rub} at 128k: PC 27B UD-IQ4_XS, forecast n=2 per arm: prompt +25 %, decode -4 %, whole conversation 16 % shorter; the owner chose it knowing decode loses 4 %; NJAE_DENSE_SPILL_RULE=0 turns the rule off" if rub == DENSE_SPILL_UB_128K else "; rule tried on our test PC (27B UD-IQ4_XS, 128k); no speed figure is claimed") + ("; the learned FFN-in-RAM placement in this command stays (the estimate does not count it)" if any(str(x).endswith(".weight=CPU") for x in cmd) else ""))
    return new, str(rub)


def set_cmd_flag(cmd, name, value, also=()):
    """cmd with `name value` (every spelling in also replaced) at the place of the first one, or appended."""
    names = (name,) + tuple(also)
    out, i, done = [], 0, False
    while i < len(cmd):
        if cmd[i] in names and i + 1 < len(cmd):
            if not done:
                out += [name, value]
                done = True
            i += 2
            continue
        out.append(cmd[i])
        i += 1
    return out if done else out + [name, value]


def tune_mtp_ok(a, cmd):
    """LAUNCHER-1169 (test switch NJAE_TUNE_MTP=1, off by default): MTP drafting is an auto-tune candidate for a DENSE model with an MTP head on a llama-server that has
    draft-mtp, when the plan has no drafting yet (a dense model is off by default: measured slower; --mtp turns it on). False on any doubt."""
    if os.environ.get("MOE_CACHE_TUNE_MTP") != "1" or (getattr(a, "plan_facts", None) or {}).get("model") != "dense" or "--spec-type" in cmd:
        return False
    try:
        planner_path()
        from gguf_plan import mtp_layers
        return bool(mtp_layers(a.model)[0]) and "draft-mtp" in ls_help(cmd[0])
    except Exception:
        return False


def tune_threads_of(cmd):
    """LAUNCHER-1225 step 2 (test switch NJAE_TUNE_THREADS=1, off by default): the plan's thread count for a 'two fewer threads' auto-tune candidate: -t in the command, else
    the physical cores (llama.cpp's own default). None when switched off or unknown."""
    if os.environ.get("MOE_CACHE_TUNE_THREADS") != "1":
        return None
    t = arg_after(cmd, "-t", "--threads")
    if t is not None:
        return int(t) if str(t).isdigit() else None
    try:
        return int(physical_cores()) or None
    except Exception:
        return None


def never_facts(listing, dense, ctx):
    """The scope facts the never-list (planner/never_list.py) checks a row against: GPU backend from the device listing, dense or MoE, context."""
    try:
        planner_path()
        import never_list as nl
        backend = nl.backend_of(listing)
    except Exception:
        backend = None
    return {"backend": backend, "model": "dense" if dense else "moe", "ctx": int(ctx or 0)}


def never_filter(cands, facts):
    """(candidates without the ones the never-list forbids here or whose answer class needs a quality gate that has not passed, ["id (why)", ...] of those left out).
    C0 always stays. Never raises. A missing or broken never_list.json vetoes no row; the answer classes then come from never_list.BUILTIN_CLASSES (the known
    dimensions), and an unknown dimension still counts as changing answers (fail closed)."""
    try:
        planner_path()
        import never_list as nl
    except Exception:
        return cands, []
    kept, out = cands[:1], []
    for c in cands[1:]:
        r = nl.veto(c.edits, facts)
        ok, why = nl.tuner_may_pick(c.edits)          # answer classes: a setting that can change answers needs its passed quality gate
        if r:
            out.append(f"{c.id} ({nl.title(r)})")
        elif (facts or {}).get("model") == "dense" and any(e.get("dim") == "mtp" for e in (c.edits or [])):
            out.append(f"{c.id} (MTP on a dense model: {MTP_DENSE_WHY}; the launcher's own per-machine rule decides it, not the tuner)")       # LAUNCHER-1641: the forecast stage owns the dense MTP default
        elif not ok:
            out.append(f"{c.id} (changes answers: {why})")
        else:
            kept.append(c)
    return kept, out


def never_user_notes(cmd, env, facts):
    """The never-list's notes for listed settings in the finished command or the environment (the user's own; the launcher picks none). [] on any error."""
    try:
        planner_path()
        import never_list as nl
        return nl.user_notes(cmd, env, facts or {})
    except Exception:
        return []


def _max_floor(*floors):
    """The highest of the fit limits given (None = none)."""
    f = [x for x in floors if x is not None]
    return max(f) if f else None


def served_oom_line(line):
    """LAUNCHER-1433: llama-server's Vulkan line for a request whose graph ran out of GPU memory (bytes or str)."""
    t = line if isinstance(line, bytes) else str(line).encode("utf-8", "replace")
    return b"graph compute failed" in t and b"OutOfDeviceMemory" in t


FAST_SERVER_REST_GIB = 3.0 + 3.5      # the margin and the rest of the server the cache plan takes off its RAM figure (memory_env_stage; guesses from our test PC)


# ENGINE-1969 (critic-2 092186cc F1/F2/N4): the one wording of the --fast line; {share} is the planned share in %. The figures are n0102fastdrop1969b
# (our test PC, Qwen4-35B-A3B-UD-Q4_K_M, a cache of about 20 %, drafting off, one short run; same top token 91 % is the test's own noise floor).
FAST_SHARE_LINE = ("njae: --fast: the planned expert cache holds about {share:.0f} % of the CPU-side experts (a plan figure). On our test PC with a cache of "
                   "about 20 % (Qwen4-35B-A3B-UD-Q4_K_M, drafting off, one short run), --fast got 140 of 202 tasks right against 143 without it, and the "
                   "same top token 89 % of the time against 91 % for the test's own noise floor. Leave --fast off for same-meaning answers.")


def experts_moved_by_ot(cmd):
    """True when the plan's -ot / --override-tensor moves expert tensors (a pattern naming exps): the layers it moves are not known here."""
    c = [str(t) for t in (cmd or [])]
    for i, t in enumerate(c[:-1]):
        if t in ("-ot", "--override-tensor") and "exps" in c[i + 1]:
            return True
    return any(t.startswith(("-ot=", "--override-tensor=")) and "exps" in t for t in c)


def fast_cache_share_line(a, model, cache_gib, n_cpu_moe=None, expert_bytes_per_layer=None, n_layers=None, all_layers=False):
    """ENGINE-1969 guard (rule 8, main 01-01): --fast gives up the lowest-ranked expert picks that are not in RAM; with a cache that holds under half of the
    experts it serves it changed answers on our test PC (n0102fastdrop1969b: a 4 GiB cache for about 20 GB of experts, 35 % of the low-ranked picks given up).
    One line at start, no refusal, no default change (--fast is opt-in). The share is the PLANNED cache (the plugin sizes its own at run time) against the
    experts the final plan leaves on the CPU side (--n-cpu-moe layers; those on the GPU never go through the cache). Returns the line or None."""
    if not getattr(a, "fast", None) or cache_gib is None:
        return None
    try:
        if expert_bytes_per_layer is None or n_layers is None:
            from gguf_plan import model_layout
            lay = model_layout(model)
            expert_bytes_per_layer, n_layers = float(lay["expert_bytes_per_layer"]), int(lay["n_layers"])
        if n_cpu_moe is None and not all_layers:
            return None         # critic-2 N2: no --n-cpu-moe and no expert -ot: the experts are on the GPU (or the plan cannot say): no line
        cpu_layers = n_layers if n_cpu_moe is None else max(0, min(int(n_cpu_moe), n_layers))
        cpu_bytes = float(expert_bytes_per_layer) * cpu_layers
    except Exception:
        return None
    if cpu_bytes <= 0:
        return None
    share = max(0.0, float(cache_gib)) * 2**30 / cpu_bytes
    if share >= 0.5:
        return None
    return FAST_SHARE_LINE.format(share=100 * share)


def fast_cache_share_stage(a, model, env, n_cpu_moe, stock, environ=None, cmd=()):
    """Prints the ENGINE-1969 --fast line on the final plan: the planned cache is the NJAE_RAM_GIB this plan passes, else the user's own one in the
    environment, minus FAST_SERVER_REST_GIB (at least 0.5 GiB, as the plan line says); no figure, no line."""
    if stock or not getattr(a, "fast", None):
        return None
    environ = os.environ if environ is None else environ
    # critic-2 N3: read the way the plugin reads it (env_ram_gib, mcinc_sysinfo): a typo or nan is no figure, and 0 is "no figure" as in the plugin
    plan_env = dict(env)
    raw = env_ram_gib(plan_env) if plan_env.get("MOE_CACHE_RAM_GIB") else env_ram_gib(environ)
    try:
        gib = float(leading_number(raw, 1048576)) if raw is not None else None       # leading_number returns the checked text
    except ValueError:
        gib = None
    if gib is None or not gib > 0:
        return None
    line = fast_cache_share_line(a, model, max(gib - FAST_SERVER_REST_GIB, 0.5), n_cpu_moe=n_cpu_moe, all_layers=experts_moved_by_ot(cmd))
    if line:
        say(line, err=True)
    return line


def mtp_served_edge_stage(a, cmd, ncmoe, user_args, machine, ls, model, ctx, engine, n_layers):
    """LAUNCHER-1433: an MTP plan at or below a --n-cpu-moe that ran out of GPU memory here before (a failed load, or a server that failed while serving:
    load_record.save_served_oom) takes one layer more than that value. Only with MTP on, only when the user did not set --n-cpu-moe, and also when auto-tune
    did not run (a model bigger than the memory the server may use is never tuned, so the walk's own edge floor never applies to it). -> (cmd, ncmoe)."""
    try:
        if (not mtp_in_args(cmd) or arg_after(user_args, "--n-cpu-moe", "-ncmoe") is not None
                or any(str(x).startswith(("--n-cpu-moe=", "-ncmoe=")) for x in user_args)):
            return cmd, ncmoe
        cur = arg_after(cmd, "--n-cpu-moe", "-ncmoe")
        if cur is None or not str(cur).isdigit():
            return cmd, ncmoe
        failed = known_failed_edge(a, machine, ls, model, ctx, cmd, engine)
        if failed is None or int(cur) > failed:
            return cmd, ncmoe
        cap = None
        if n_layers:
            cap = int(n_layers)
            if arg_after(cmd, "-md", "--model-draft") is None:       # the head inside the model file adds its block(s): --n-cpu-moe 41 is real on a 40-layer Qwen4 + 1 MTP block
                try:
                    planner_path()
                    from gguf_plan import mtp_layers
                    cap += int(mtp_layers(model)[0] or 0)
                except Exception:
                    pass
        new = failed + 1 if cap is None else min(failed + 1, cap)
        if new <= int(cur):
            return cmd, ncmoe
        out = list(cmd)
        for i, x in enumerate(out[:-1]):
            if x in ("--n-cpu-moe", "-ncmoe"):
                out[i + 1] = str(new)
        say(f"njae: MTP: --n-cpu-moe {new} instead of {cur}: an MTP server ran out of GPU memory here at {failed} (recorded on this machine)", err=True)
        return out, str(new)
    except Exception:
        return cmd, ncmoe


def known_failed_edge(a, machine, ls, model, ctx, cmd, engine):
    """Follow-up 7: the highest --n-cpu-moe a load of this model failed at here (the recorded failed edge, planner/load_record.lookup_edge), or None. The auto-tune walk
    does not load it again: it stops one step above, as at a failed load. Never raises."""
    try:
        if not load_record_on() or getattr(a, "vram_user", a.vram):
            return None
        planner_path()
        import load_record as lr
        gid = (machine.gpu_identity() if hasattr(machine, "gpu_identity") else "") or getattr(a, "plan_gpu_ident", "")
        build, mid = lr.build_id(ls), lr.model_id(model)
        ub = ub_of_cmd(cmd, ctx)                 # LAUNCHER-1480 (Codex d061ace4 M): edges are keyed by the micro-batch llama.cpp runs, as the recorder stores them
        kv = kv_key(cmd)
        free = free_before_load(machine, getattr(a, "plan_free_mib", None))        # the same kind of reading as the one stored with the edge
        return lr.lookup_edge(CACHE_DIR, gid, build, mid, int(arg_after(cmd, "-c", "--ctx-size") or ctx), ub or 0, kv, engine,
                              mtp_in_args(cmd), free_now_mib=free, draft_ub=draft_ub_of(cmd, ls))
    except Exception:
        return None


def cuda_backend(ls):
    """True when the CUDA backend of ggml sits next to this llama-server (ggml-cuda.dll / libggml-cuda.so)."""
    try:
        d = os.path.dirname(which(ls) or ls)
        return any(os.path.isfile(os.path.join(d, n)) for n in ("ggml-cuda.dll", "libggml-cuda.so"))
    except Exception:
        return False


def nvidia_commit_warning(est_words, free, limit, vulkan_counted):
    """TOOLS-1642 item 14.5: the one warning line of an NVIDIA start whose estimated free commit is tight. It used to say 'the estimate is for AMD / Intel GPUs' on every NVIDIA start,
    although an NVIDIA card on the Vulkan build (the kit's llama-server) IS counted like AMD in the estimate (vulkan_counted: no CUDA backend beside llama-server). What is not
    known is whether such a card's memory really takes Windows commit; the outside 8 GB laptop (RTX 3070 Laptop, Vulkan build, 2026-12-21, 5 models) saw free commit fall from 12-17 GB to
    4-8 GB during runs that all finished (records: commit_free_gb), so it is a warning with the run-time guard behind it, never a refusal."""
    how = ("the estimate counts the card's memory like an AMD / Intel Vulkan driver does (this llama-server has no CUDA backend)" if vulkan_counted else
           "the estimate leaves the card's memory out (the CUDA backend is beside llama-server)")
    return (f"njae: WARNING: free commit may be tight for this plan (estimate: {est_words}; {free / 1e9:.1f} GB free of {limit / 1e9:.1f} GB; {how}). "
            "Whether an NVIDIA card's memory takes Windows commit is not proven, so this is a warning, not a refusal and the plan is not changed: starting as planned; "
            "the memory guard stops llama-server if commit runs out. Close big programs if you can")


def commit_stage(a, cmd, env, argv, model, ctx, ncmoe, ub, kv_q8, gpu, machine, mm_bytes=0):
    """LAUNCHER-991, stage "commit": Windows charges GPU allocations (AMD / Intel Vulkan drivers), copied weights, the KV cache of a CPU-only run, the prompt cache and
    llama-server's own buffers to the commit limit (RAM + page file); when it runs out Windows kills programs (the PC, 2026-11-09: claude.exe, dwm.exe, codex.exe).
    Estimates the whole server (planner/commit_guard.py), and when free commit after the load would be under max(6 GB, 12.5 % of the limit) tries smaller layouts (mmap instead of
    copies, smaller -ub, smaller prompt cache, more weights in RAM, last of all the q8_0 KV cache (LAUNCHER-1354); never a shorter context (the one exception is before this stage: LAUNCHER-2020 shortens the launcher's own context of a dense plan still over the crash mark with no RAM left); anything the user fixed stays) and otherwise refuses.
    Returns (cmd, ncmoe, ub, kv_q8, refusal text or None). Linux and macOS: nothing here (the run-time guard watches MemAvailable)."""
    import moe_cache_approx as ax
    if not machine.windows or a.no_commit_check or os.environ.get("MOE_CACHE_COMMIT_CHECK") == "0":
        return cmd, ncmoe, ub, kv_q8, None
    limit, free = machine.win_commit()
    if not limit or free is None:         # free commit of exactly 0 is a figure (the PC is out of commit: the worst case to refuse for), not "not reported"
        say("njae: warning: Windows did not report the commit figures: the commit check is skipped for this start", err=True)
        return cmd, ncmoe, ub, kv_q8, None
    try:
        planner_path()
        import commit_guard as cgd
        f = cgd.facts_from_model(model)
    except Exception as e:
        say(f"njae: warning: the commit check is skipped for this start (the model's layout could not be read: {type(e).__name__}: {e})", err=True)
        return cmd, ncmoe, ub, kv_q8, None
    vram = gpu[2] * 2**20 if gpu and gpu[2] > 0 else (float(a.vram) * 2**30 if a.vram else None)
    L = cgd.layout_from_cmd(cmd, env, f, vram_free=vram, mm_bytes=mm_bytes)
    ev = dict(env)
    user = " ".join(argv)
    flags = lambda *names: any(re.search(r"(^| )" + re.escape(n) + r"( |=|$)", user) for n in names)
    locked = set()
    if LOAD_NONE_BY_RULE[0]: locked.add("loadmode")      # critic L2: the commit check may not undo the launcher's own --load-mode none (it would bring back the mmap staging spike)
    if a.ub != "auto" or flags("-ub", "--ubatch-size", "-b", "--batch-size"): locked.add("ub")
    if a.exact or flags("-ctk", "--cache-type-k", "-ctv", "--cache-type-v") or any(os.environ.get(n) for n in KV_ENV): locked.add("kv")      # env types are yours too
    if flags("--cache-ram", "-cram") or arg_after(cmd, "--cache-ram") is None: locked.add("cache")      # no --cache-ram in the command: this llama-server may not have the option
    if ev.get("GGML_CPU_GPU_SPLIT") or flags("-ot", "--override-tensor", "-ngl", "--n-gpu-layers", "--gpu-layers", "--n-cpu-moe") or a.n_cpu_moe is not None or a.hybrid:
        locked.add("weights")
    # AMD / Intel Vulkan drivers charge GPU allocations to commit (measured: PC 2026-11-09). NVIDIA through the CUDA backend is not known to; an NVIDIA card on the Vulkan
    # build (the kit's llama-server) is not known either way, so it counts like AMD (errs high) unless the CUDA backend sits next to llama-server (LAUNCHER-991 review).
    gpu_counts = not (machine.nvidia_reports() and cuda_backend(cmd[0]))
    d = cgd.decide(f, L, free, limit, locked=locked, allow_q8=not a.exact and not a.stock and ax.default_on("kv-fit"), windows=gpu_counts)      # LAUNCHER-1354: the 8-bit step follows the kv-fit row (last step, D3)
    if d["ok"] and not d["steps"]:
        return cmd, ncmoe, ub, kv_q8, None
    if machine.nvidia_reports():
        # LAUNCHER-991 review: whether an NVIDIA card's memory is charged to Windows commit is NOT measured (CUDA or Vulkan): nothing here may refuse a start, or change the layout, on
        # that guess. It says so, with the estimate, and starts as planned; the run-time guard stops llama-server before Windows runs out of commit.
        say(nvidia_commit_warning(cgd.parts_words(d['est']), free, limit, gpu_counts), err=True)
        return cmd, ncmoe, ub, kv_q8, None
    if not d["ok"]:
        txt = cgd.refusal_text(d, free, limit, (machine.win_memory() or (None, None))[0] or machine.mem_total())
        if "weights" in locked:
            txt += " (-ot / -ngl / --n-cpu-moe given by you are not changed)"
        return cmd, ncmoe, ub, kv_q8, txt
    new_cmd, n_moe, new_ub, new_q8, ffn = cgd.apply_layout_to_cmd(cmd, L, d["layout"], f)
    say(cgd.apply_plan_text(d["steps"]) + f" (estimate: {cgd.parts_words(d['est'])}; {free / 1e9:.1f} GB free of {limit / 1e9:.1f} GB; --no-commit-check keeps the first plan)", err=True)
    if ffn or (not f["dense"] and n_moe and n_moe > (L.get("n_cpu_moe") or 0)):
        EXPECT_CPU_WORK[0] = True
    return new_cmd, (str(n_moe) if (n_moe is not None and not f["dense"]) else ncmoe), (str(new_ub) if new_ub != L["ub"] else ub), new_q8, None


def _launch_plan(a, extra, argv, machine):
    _SAID_ONCE.clear()                # LAUNCHER-1158: each plan (a control page plan, a nested quiet one) tells its own fallbacks once
    extra = split_equals_flags(extra)          # review finding 1/2: callers that did not come through parse_server (tests, on-demand, plan files)
    win = machine.windows
    dry = a.dry_run or a.plan_json         # a plan that only describes (or prints) what would run: no files written, llama-server need not exist
    if not a.model:
        from moe_cache_pick import picked       # bin/moe_cache_pick.py
        p = picked()
        if not p:
            from moe_cache_pick import pick_missing
            raise SystemExit("usage: njae-server MODEL.gguf [options]  (no model given: " +
                             (pick_missing() or "none picked: `njae pick` recommends one for this machine") + ")")
        a.model = p[0]
        a.ctx_from_pick = not a.ctx          # LAUNCHER-1165: a context the picker filled is not the user's own --ctx (the shorter-context hint still shows)
        a.ctx = a.ctx or p[1]
        a.agent = a.agent or p[2]
        say(f"njae: no model given: using the picked one, {a.model} (context {a.ctx}" + (", agent mode" if a.agent else "") + "; njae pick)")
    if a.max_ram:
        _TL.max_ram = a.max_ram          # the launcher's planning reads it (this thread, this plan); llama-server gets it through the plan's env
    if not win and any(x == "--api-key" or x.startswith("--api-key=") for x in argv):
        # llama-server gets it through the environment, but this launcher's own command line stays readable (/proc) for the server's lifetime
        say("njae: note: a key on the command line is visible to other users of this machine (ps); LLAMA_API_KEY or the stored key "
            "(njae key) keep it private", err=True)
    if not win:
        os.umask(0o077)       # the usage profile is private to this user
    ram_flag_check(a, machine)       # LAUNCHER-1382: only the user's own --ram is there at this point
    if a.leave_room:
        if a.ram:
            say(f"njae: --leave-room: --ram {a.ram} GB as given")
        elif (lr := leave_room_ram_gb(machine)):
            a.ram = lr
            say(f"njae: --leave-room: the server may use {lr} GB of RAM (the rest stays for your own programs) and runs at a lower priority: smoother PC, slower model "
                "(the GPU memory and CPU cores it leaves free are reported below when they were applied)")
    if not getattr(a, "no_share_ram", False):
        share_ram_start(a, machine)      # MULTIMODEL-003: on by default (silent when no other llama-server runs); --no-share-ram turns it off
    last_c = str(arg_after(extra, "-c", "--ctx-size") or "").strip()      # llama-server takes the LAST -c (fourth critic F1: -c 0 -c 8192 is 8192)
    user_flags, extra = adopt_user_flags(extra)
    _fp = flag_positions(extra)
    if any(x == "-nopo" and i in _fp for i, x in enumerate(extra)):        # LAUNCHER-1464 second critic, finding 2: llama.cpp has no -nopo and would refuse to start
        extra = ["--no-op-offload" if x == "-nopo" and i in _fp else x for i, x in enumerate(extra)]
        say("njae: -nopo is not a llama.cpp flag (llama-server would refuse to start): passed as --no-op-offload")
    def _drop_c(xs):        # every "-c NUMBER" / "--ctx-size NUMBER" pair; a -c with no value or a non-number (-c foo) stays, so llama-server still reports it
        num = lambda i: i < len(xs) and re.fullmatch(r"[+-]?[0-9]+", xs[i]) is not None            # (fifth critic F4, sixth critic F3)
        fp = flag_positions(xs)                # a -c that is another flag's value (--alias -c 8192) is kept (LAUNCHER-1464 follow-up)
        pair = {j for i, x in enumerate(xs) if x in ("-c", "--ctx-size") and i in fp and num(i + 1) for j in (i, i + 1)}
        return [x for i, x in enumerate(xs) if i not in pair]
    if re.fullmatch(r"[0-9]+", last_c) and int(last_c) > 0:      # the same test adopt_user_flags uses (fifth critic F3: ASCII digits only)
        # adopted: an earlier -c of yours that adopt_user_flags left (-c 0) would follow the launcher's own -c in the command and win there (fourth critic F1)
        extra = _drop_c(extra)
    if re.fullmatch(r"[+-]?0+", last_c):       # 0, 00, +0, -0: llama.cpp's stoi reads all of them as 0 (fifth critic F2)
        # LAUNCHER-1464 third critic, finding 4: llama-server runs -c 0 at the model's own training context, so the plan must use that length too
        user_flags.pop("ctx", None)            # an earlier -c N of yours loses to the later -c 0, as in llama-server (both branches: fifth critic F1)
        own = model_train_ctx(a.model)
        if own:
            extra = _drop_c(extra)
            a.ctx, a.ctx_from_pick = own, False    # set here, so the generic "context N from the flags after '--'" line is not said too (fourth critic F2)
            say(f"njae: -c {last_c} = the model's own context: {own} tokens (read from the GGUF header); the plan and the command use that number")
        else:
            say(f"njae: WARNING: -c {last_c} asks for the model's own context, which could not be read from the GGUF header (or is 0): the memory plan uses "
                f"{a.ctx or (65536 if a.agent else 8192)} tokens while llama-server runs the model's own length; pass --ctx N instead", err=True)
    _ub = a.ub if str(a.ub).isdigit() else arg_after(extra, "-ub", "--ubatch-size")
    a.plan_ub = int(_ub) if _ub and str(_ub).isdigit() else None          # LAUNCHER-1131 F1: the user's own -ub (None: the dense plan runs at llama.cpp's default 512)
    global _ENV_OT_FOLDED
    _ENV_OT_FOLDED = False
    env_ot = os.environ.get("LLAMA_ARG_OVERRIDE_TENSOR") or ""      # LAUNCHER-1692 (rule 8): the RAW value, as llama-server parses it (a whitespace-only value is not "unset": llama-server stops on it, and so does the same text as a flag)
    if env_ot and not a.exact:
        # llama-server (common/arg.cpp, b13565) handles every variable BEFORE the command line and -ot APPENDS: with the variable AND an -ot after -- both lists are used, the variable's rules first (the first matching rule wins).
        # So the variable's rules go first in extra, the plan counts both in that order, and child_environ() leaves the variable out of what the server and the probes inherit, so llama-server sees each rule once, exactly as planned.
        had_flag = any(x in ("-ot", "--override-tensor") or x.startswith("--override-tensor=") for x in extra)
        _ENV_OT_FOLDED = True       # child_environ() leaves the variable out of every environment a server or probe of this launcher gets
        extra = ["-ot", env_ot] + list(extra)
        say("njae: LLAMA_ARG_OVERRIDE_TENSOR is set" + (" and -ot is given after --: llama-server uses both lists, the variable's rules first (the first matching rule wins); the plan counts both in that order"
                                                              if had_flag else ": taken as your -ot rule (planned, counted and named in the start line, as if it were given after --)"))
    user_extra = list(extra)             # LAUNCHER-994: what the user gave after `--` (the stages below add their own flags to extra); the auto-tune leaves those settings alone
    if "port" in user_flags and user_flags["port"] != a.port:
        say(f"njae: port {user_flags['port']} from the flags after '--' (the health checks, warm sessions and agent snippets use it)")
        a.port = user_flags["port"]
    if "ctx" in user_flags and user_flags["ctx"] != a.ctx:
        say(f"njae: context {user_flags['ctx']} from the flags after '--' (the GPU plan uses it)")
        a.ctx = user_flags["ctx"]
        a.ctx_from_pick = False
    if "ncmoe" in user_flags and a.n_cpu_moe is None:
        a.n_cpu_moe = user_flags["ncmoe"]
    ls, model, port = a.llama_server, a.model, a.port
    ctx_defaulted = not a.ctx and arg_after(user_extra, "-c", "--ctx-size") is None      # LAUNCHER-1464: said at start (server_default_lines); a -c 0 of yours is not a default
    ctx = a.ctx or (65536 if a.agent else 8192)     # agents send 5-20k-token preambles (tools, instructions); Hermes needs at least 64000
    gcache = a.gpu_cache or "off"
    if a.hybrid and gcache != "off":
        say("njae: --hybrid replaces --gpu-cache: the GPU memory goes to the hybrid bank"); gcache = "off"
    if not os.path.isfile(model):
        raise SystemExit(f"usage: njae-server MODEL.gguf [options]  (model file not found: '{model}')")
    planner_path()
    from gguf_plan import missing_parts, split_refusal, refused_text
    bad = split_refusal(model)      # LAUNCHER-2023 N1: a name that is not a real part set gets its own advice (rename), not "put every part in the same folder"
    if bad:
        raise SystemExit("njae: " + refused_text(os.path.basename(model), bad))
    gap = missing_parts(model)      # LAUNCHER-1984: a split model with a part missing is never planned over the parts that are there (part 1 missing would read a later part as the header)
    if gap:
        raise SystemExit(f"njae: {os.path.basename(model)} is one part of a split model, but not found next to it: {', '.join(gap)}; put every part in the same folder")
    ls = model_compat_stage(a, ls, model, argv)
    approx_stage(a, model)
    if a.stock and (a.fast or a.hybrid or a.always_plugin):
        raise SystemExit("--stock runs without the plugin: it cannot go with --fast, --hybrid or --always-plugin")
    try:
        a.mem_cap_now = None if a.ram else machine.mem_cap()      # ENGINE-1644: THIS machine's stable figure, for every fits-in-RAM test of this plan (a test's machine gives its own)
    except Exception:
        a.mem_cap_now = None
    stock, size, avail = decide(model, a.ram, plugin_wanted=bool(a.fast or a.hybrid or a.always_plugin), stock_wanted=a.stock, machine=machine)
    mm_file, mm_bytes, dense = None, 0, False
    mm_file, mm_bytes, dense, stock, size = vision_dense_start(a, extra, model, stock, size, avail)
    # LAUNCHER-1382: --always-plugin only forces the engine; whether the model fits in RAM still decides the long-prompt default (it was switched on for a fitting model)
    a.model_fits_ram = bool(size and avail and fits_ram_stable(model, size, avail, a.ram, cap=a.mem_cap_now))           # Opus critic #4 H2: decide()'s own size test (partial_offload stays False when --fast / --approx force the plugin); ENGINE-1644: with its margin
    a.forced_plugin_fits = bool((a.always_plugin or a.fast or a.hybrid) and a.model_fits_ram)
    vram_user, listing, gpu = gpu_stage(a, ls, win, machine, extra)         # the GPU facts first: the engine below is chosen with the memory the plan will have (follow-up 5)
    a.vram_user = vram_user           # a.vram may now be the launcher's own reading (Windows --list-devices, --multi-gpu): only this one is the user's
    a.plan_gpu_ident = f"listdev:{gpu[1]}:{int(gpu[3])}" if gpu and len(gpu) > 3 and gpu[3] else ""        # Windows AMD / Intel: no nvidia-smi, no sysfs
    if a.plan_gpu_ident:
        try:
            a.plan_gpu_ident += ";driver " + (machine.win_driver_version(gpu[1]) or "?")         # a new driver changes the buffer sizes: measured anew (follow-up 6)
        except Exception as e:
            say(f"njae: could not read the GPU driver version ({type(e).__name__}: {e}): the plan keeps no driver tag", err=True)      # the version was lost silently
    if stock and not dense and not a.stock:
        why = plugin_for_partial_offload(a, ls, model, ctx, machine, gpu, mm_bytes, extra)
        if why and loop_keeps_stock(a, extra, model, ls, listing, machine, ctx):
            why = None                    # INKLING-1250: only where the plugin would have run; _loop_switch_plan keeps it only inside the measured case
        if why:
            say(why); stock = False
            a.partial_offload = True          # LAUNCHER-1236: the model fits in RAM; the long-prompt default (measured only on a model bigger than RAM) stays off here
    a.api_stock = None
    if not stock and api_mismatch_stage(a, ls, machine, argv):
        stock = True                  # LAUNCHER-1224: the plugin cannot load into this llama-server: plan the stock path, not a plugin-shaped plan that plain llama.cpp would run
    if a.llama_server != ls:          # LAUNCHER-1224 follow-up: switched to an installed server that a plugin build fits
        ls = a.llama_server
        if win or not vram_user:                       # critic of 59abd70: on Windows the device listing, the picked GPU (and --device below) come from llama-server itself: read them from the new one (LAUNCHER-1519: Linux too when the figure came from the list)
            a.vram = vram_user
            vram_user, listing, gpu = gpu_stage(a, ls, win, machine, extra)
            a.plan_gpu_ident = f"listdev:{gpu[1]}:{int(gpu[3])}" if gpu and len(gpu) > 3 and gpu[3] else ""
            if a.plan_gpu_ident:
                try:
                    a.plan_gpu_ident += ";driver " + (machine.win_driver_version(gpu[1]) or "?")
                except Exception:
                    pass
    lib = plugin_lib_stage(ls, dry, stock, win, machine)
    block_cap_lib_stage(a, lib, stock, machine, ctx, extra)
    try:
        ag = auto_gpu_device(extra, listing if listing is not None else machine.list_devices(ls), a.cpu_only, a.multi_gpu)
    except Exception:
        ag = None
    try:
        _ig_note = user_device_igpu_note(extra, listing if listing is not None else machine.list_devices(ls))
    except Exception:
        _ig_note = None
    if _ig_note:
        say(_ig_note, err=True)               # LAUNCHER-1679: a --device that names the integrated GPU next to a discrete card is said, not silent
    a.vk_visible = None
    a.ho_gpu, a.ho_ag, a.ho_pin = gpu, ag, None          # CACHE-1421 hand-over default: the facts handover_scope_why reads (phase A below probes the raw device order, nothing is set yet)
    _vk_devs = re.findall(VK_DEV_RE, (listing if listing is not None else machine.list_devices(ls)) or "", re.M)
    a.ho_n_vulkan = len(_vk_devs)
    if not gpu:          # DEFAULTS-1613: no GPU tuple from the memory stage (Linux: the figure came from nvidia-smi or your --vram): the card is the launcher's pick, else the one Vulkan device
        _pick = [d for d in _vk_devs if ag and d[0] == str(ag[0])] or (_vk_devs if len(_vk_devs) == 1 and not ag else [])
        if _pick:
            a.ho_gpu = (_pick[0][0], _pick[0][1].strip(), int(_pick[0][3]), int(_pick[0][2]))
    if ag:
        gpu_line = (f"njae: GPUs: {', '.join(ag[2])}; using {ag[0]} ({ag[1]}): the integrated GPU is left out (it shares system RAM and is far slower); "
                    "--device after -- chooses otherwise")
        pin = vk_visible_pin(ag, listing if listing is not None else machine.list_devices(ls), ls, machine, exact=getattr(a, "exact", False))
        user_vk = (os.environ.get("GGML_VK_VISIBLE_DEVICES") or "").strip()
        if pin and pin[0]:
            a.vk_visible = pin[0]                 # LAUNCHER-1501: memory_env_stage passes it to llama-server
            extra += ["--device", pin[1]]
            say(gpu_line)
            say(f"njae: the hand-over is on (GGML_SCHED_HANDOVER={(os.environ.get('GGML_SCHED_HANDOVER') or '').strip()}): llama.cpp sees only {ag[1]} (GGML_VK_VISIBLE_DEVICES={pin[0]}, Vulkan's raw device order), "
                + (f"so it is {pin[1]} there; " if pin[1] != ag[0] else "")
                + "with the integrated GPU also visible the hand-over stayed off on our test PC (n1213ho7, RX 9070 XT + iGPU). "
                  "Your own GGML_VK_VISIBLE_DEVICES or --device wins")
        else:
            extra += ["--device", ag[0]]
            say(gpu_line)
            if pin:
                say(f"njae: the hand-over is on, but the integrated GPU stays visible to llama.cpp: {pin[2]}; the hand-over may then stay off "
                    "(it did on our test PC, n1213ho7). Set GGML_VK_VISIBLE_DEVICES to the card's Vulkan index yourself to hide it", err=True)
    else:
        user_vk = (os.environ.get("GGML_VK_VISIBLE_DEVICES") or "").strip()
    _ho_asked, _ho_off = handover_switch()
    if ag and not getattr(a, "exact", False) and not _ho_off and (_ho_asked or (HANDOVER_DEFAULT_ON and not handover_kit_why(ls) and not handover_vendor_why(a, machine))) and not user_vk and not os.environ.get("GGML_SCHED_HANDOVER", "").strip():      # DEFAULTS-1613: the default probes only a kit that has the hand-over
        try:
            a.ho_pin = vk_visible_pin(ag, listing if listing is not None else machine.list_devices(ls), ls, machine, exact=False, force=True)         # phase A: the raw index of the picked card, a probe only
        except Exception as e:
            a.ho_pin = (None, None, f"the device probe failed ({type(e).__name__}: {e})")
    if user_vk and _handover_on(os.environ.get("GGML_SCHED_HANDOVER")):      # low A (critic round 2); the same atoi rule as the pin (Opus critic of 8d355ee9: "2" kept the note out): said only where the launcher would otherwise set it
        say(f"njae: your GGML_VK_VISIBLE_DEVICES={user_vk} is kept; the device names above follow its numbering")
    ncmoe_user = a.n_cpu_moe
    mg = multi_gpu_start(a, extra, machine, ls, listing, vram_user, win) if a.multi_gpu else None       # PROTOTYPE (--multi-gpu); None = off
    ncmoe = a.n_cpu_moe
    ncmoe, planner_info, planner_error = plan_placement(a, model, ctx, ncmoe, machine)
    # API key (DECISION_LLAMA_SERVER_KEY, option C): a key given on our command line or after `--` goes to llama-server through the environment
    # (LLAMA_API_KEY), not its argument list; agent mode and --project always get the stable per-user key. Plain chat servers get none, but a CORS
    # allow-list so a normal web page cannot read their answers.
    lan_addr = lan_stage(a, extra)
    api_key, key_env = api_key_stage(a, extra, lan_addr, dry=dry)
    extra += amd_windows_checkpoint_args(gpu, model, extra, agent=a.agent)
    deep_ckpt_stage(a, extra, model, ctx, ls, machine, size, avail)      # SERVER-1743: before agent_stage, which keeps a -ctxcp already there
    alias, slotdir = agent_stage(a, extra, model)
    # LAUNCHER-1244 (R19): --exact turns the chat-template fix and the model-card sampling defaults off too (your own flags after -- still win)
    # LAUNCHER-1464 (trap 2): --stock is the comparison arm, so it skips them too
    extra += template_own_note(a, extra, model) if (a.exact or a.stock) else template_stage(a, extra, model, dry)
    ngram_over_mtp(a, extra, ls=ls, model=model, dense=dense, ctx=ctx, machine=machine)          # DEFAULTS-1703 (main 12-25, rule 8): your --ngram wins over the MTP default; with your --mtp too it is refused
    _mtp = mtp_args(a.mtp, a.agent, ls, model, extra, exact=a.exact, dense=dense, tier=getattr(a, "approx_spec", False), stock=bool(getattr(a, "stock", False)))
    extra += _mtp
    mtp_added = bool(getattr(_mtp, "added", False))          # this plan's own answer: carried on the plan
    extra += ngram_args(a, ls, model, extra, ctx, machine, exact=a.exact)          # DECODE-1612: before the placement and fit stages below, so they plan with its buffers
    extra += sampling_args(a.no_sampling_defaults or a.exact or a.stock, a.agent, model, extra)
    host = bind_host(extra)
    if not (host == "" or __import__("moe_cache_lan").is_loopback_host(host)) and not api_key:
        say(f"WARNING: llama-server will listen on '{host}' without --api-key: anyone who can reach this machine can use the model and the web UI. "
            "Add --api-key KEY after the -- or bind to 127.0.0.1.", err=True)
    pname = a.profile or ""
    if pname and not NAME_RE.fullmatch(pname):
        raise SystemExit("--profile NAME may only contain letters, digits, _ and -")
    if a.project:
        if not NAME_RE.fullmatch(a.project):
            raise SystemExit("--project NAME may only contain letters, digits, _ and -")
        pname = pname or a.project
        slotdir = os.path.join(CACHE_DIR, "slots", a.project); os.makedirs(slotdir, exist_ok=True)
        extra += ["--slot-save-path", slotdir]
    profile = profile_stage(a, model, pname, dry)
    load, method, gcache, env, cap = memory_env_stage(a, ls, lib, model, profile, stock, gcache, machine)
    a.scale_guard = scale_guard_needed(model, lib, method == "none (stock)", extra, a)      # ENGINE-1652: decided once, before the stages that plan or describe the block
    a.exec_guard = exec_guard_needed(model, lib, method == "none (stock)", extra, a)        # E1: the executor apart (E4 --fast, E5 the looped note read it)
    a.exec_scaled_aside = (method != "none (stock)" and not a.exec_guard and lib_has_scale_pack(lib) and exec_user_on()
                           and not lib_exec_scales_applied(lib)      # F1 (critic e6b7fc42): a 2.1 build's executor runs the scaled layers itself
                           and scale_state(model, extra, a) == "scaled")      # L2: a fixed (packed2) plugin's executor leaves the scaled layers to llama.cpp (W3: not when your MOE_CACHE_EXEC turns it off)
    dev_listing = listing if listing is not None else machine.list_devices(ls)        # the server's own device list (Linux gives None up to here)
    a.cuda_listing = cuda_only_listing(dev_listing)
    refusal = hybrid_cuda_refusal(a.hybrid, dev_listing, ls_build_cached(ls) if a.hybrid and ls else None)       # CACHE-1199
    if refusal:
        raise SystemExit(refusal)
    a.vk_devices = vk_devices_listed(dev_listing)          # PATCH-1674 G4: True / False from the server's own list, None when no list was read
    a.vulkan_listing = vulkan_listing(dev_listing)          # LAUNCHER-1303 critic: a looped model's bias is counted only on Vulkan (loop_bias_dense)
    a.fa_off = flash_attn_off(extra)                         # DEFAULTS-1613: the compact-bias default (loop_compact_ub) needs flash attention: the compact bias exists only inside it
    gcache = default_gpu_cache_stage(a, extra, ls, machine, dev_listing, dense, method == "none (stock)", gcache, ncmoe_user)
    if gcache not in ("", "off") and a.vulkan_listing:        # CACHE-1834 (main 01-01): the one Vulkan measurement, with its label (rule 7); never on by default there
        # critic-2 on 2a81ed39 N3: printed at plan time, before the load, so it says "if the cache is used" (the load can still refuse or shrink it)
        say("njae: note: if the GPU expert cache is used on Vulkan, expect it to be slower: on our test PC (Windows, RX 9070 XT, Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS, "
            "64k context, drafting off, 2 runs each, 2027-01-01) the whole 6-turn conversation took 2.1 times as long with --gpu-cache "
            "(llama.cpp's own cache, --stock, asked 1705 MiB): 3.5 tok/s decode, 264 tok/s prompt; without it (our default launch, auto-tune off): "
            "23.2 tok/s decode, 347 tok/s prompt. "
            "Measured with one model whose experts were larger than RAM; other models and cards are not measured. --gpu-cache off turns it off")
    # --fast also stores the KV cache as q8_0 (idea I6: KL 0.0045 on its own, RESULTS 53): half the KV memory, which at agent-sized contexts is the
    # VRAM a bigger micro-batch needs. Your own -ctk / -ctv after the -- win.
    # LAUNCHER-1354 (owner 2026-12-03): the KV cache is f16 at every context; the 128k+ q8_0 default of 2026-10-30 is gone (quality gate at 4k only; users report lower quality on Flash-Next). q8_0 comes
    # only from --fast / --fast=kv / --approx safe, or when f16 cannot fit the GPU at all (kv_stage for a dense model, kv_fit_stage after the tuner for a MoE model). Not with --stock and not without a GPU
    # (q8_0 KV aborted on the CPU-only build in CI). --exact (or your own -ctk/-ctv after --) keeps llama.cpp's f16 KV.
    _mtp = mtp_dense_stage(a, extra, ctx, ls, machine, _mtp, dense)        # LAUNCHER-1641: a dense model's MTP default per machine, before the KV ladder sizes the plan
    kv_q8 = kv_stage(a, extra, ctx, ls, listing, machine, stock, dense)
    fast_env_stage(a, env, stock, model, machine)
    pinargs = cpu_pin_stage(a, env, extra, stock, win, machine, dense, model)
    # micro-batch size and GPU cache size: one shared tuner (planner/gguf_plan.py: tune), so the launcher and the benchmark tool decide the same way
    # (a micro-batch the user chose, with --ub N or llama-server's own -ub, goes into the same decision: the layers must still leave the long-prompt
    # block its room; before, a chosen -ub skipped the tuner and long prompts ran on the CPU, Flash-Next at 34k tokens 121-141 tok/s, RESULTS 61)
    prompt_offload_stage(a, env, stock, gcache)
    cache_policy_stage(a, env, stock or method == "none (stock)")      # CACHE-1874: opt-in ClassLRU for the plugin's RAM expert cache
    a.plan_plugin = method != "none (stock)" and not a.prompt_offload       # the plugin's long-prompt GPU block is planned for only when the plugin runs it (LAUNCHER-1177; PROMPT-1362: not in the hybrid)
    tuned, desk_kw, ub_asked = tune_launch(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes)
    tuned, desk_kw, ub_asked, _mtp = mtp_fit_stage(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes, tuned, desk_kw, ub_asked, _mtp)
    mtp_added = bool(getattr(_mtp, "added", False))
    a.mtp_launcher_args = list(_mtp) if mtp_added else []          # DEFAULTS-1613: what a restart without MTP takes out (start check, load out of memory)
    kv_q8, tuned, desk_kw, ub_asked = kv_fit_stage(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes, tuned, desk_kw, ub_asked, dense)
    kv_q8, tuned, desk_kw, ub_asked = long_prompt_stage(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes, tuned, desk_kw, ub_asked)
    draft_memory_line(tuned)
    ub, ncmoe, no_vram = layers_stage(a, extra, model, ctx, ncmoe, ncmoe_user, gcache, kv_q8, tuned, desk_kw, machine, ls, mm_bytes)
    # LAUNCHER-1285 (loop-speed-2): the looped-model stage runs on the ncmoe the GPU-cache stage resolved (a cache too small to keep becomes the planner's static N, a normal spilled
    # placement that gets the use-count order; a real cache plan, 999, stays untouched). That order changes the CUDA auto-cache fallback command (-ub 2048 + op-offload -> -ub 128 +
    # --no-op-offload; critic, unmeasured), so it is opt-in with MOE_CACHE_LOOP_FIT=1; without it the old order stands (stage first, owner rule: defaults stay as today).
    if loop_fit_on():
        ncmoe = gpu_cache_stage(a, extra, env, ls, model, listing, gcache, ncmoe, tuned, stock, profile, machine, ctx)
        ub, ncmoe = inkling_loop_stage(a, extra, model, ub, ncmoe, ncmoe_user, stock, ctx=ctx, tuned=tuned, ls=ls, dense=dense)
    else:
        ub, ncmoe = inkling_loop_stage(a, extra, model, ub, ncmoe, ncmoe_user, stock, ctx=ctx, tuned=tuned, ls=ls, dense=dense)
        ncmoe = gpu_cache_stage(a, extra, env, ls, model, listing, gcache, ncmoe, tuned, stock, profile, machine, ctx)
    # short prompts: in the approximate modes, batches under 64 tokens stay on the CPU (the exact default keeps llama.cpp's own threshold, 32)
    # DELIBERATE (owner decision 2026-11-08): the long-prompt default (and the 128k+ default) used to set a.fast = "kv", so this 64-token threshold applies to every default launch of a big
    # model at 32k+ context, not only to --fast users. LAUNCHER-1354: a.fast is no longer set by those defaults (the KV cache stays f16), so a.min_tokens_64 (kv_stage) keeps the threshold exactly
    # where it was; tests/kv_f16_test.py pins it. It is part of what the +77 % prompt speed (claim v038-longprompt-default) measured; do not drop it without a new measurement.
    if (a.hybrid or a.fast or getattr(a, "min_tokens_64", False)) and not os.environ.get("MOE_CACHE_GPU_MIN_TOKENS"):
        env.append(("MOE_CACHE_GPU_MIN_TOKENS", "64"))
    env = plugin_no_op_offload_stage(a, env, user_extra, stock, extra)
    env = scale_block_guard_stage(env, model, stock, a=a, lib=lib, ncmoe=ncmoe, extra=extra)
    env = block_cap_stage(env, tuned, stock or getattr(a, "scale_guard", False), ncmoe_user, ncmoe, a.exact, extra, user_extra)      # ENGINE-1652 S4: no block room to cap when the block is off
    env = gpu_others_stage(env, stock)          # PLUGIN-1928 F3a: the plugin's VRAM-only block buffer fit check gets the others the driver's figure does not leave out
    env = floor_block_off_stage(a, env, tuned, stock or getattr(a, "scale_guard", False), ncmoe, extra, user_extra)                     # the guard has the block off already: not the floor's doing
    env = pinned_block_stage(a, env, tuned, stock or getattr(a, "scale_guard", False), ncmoe_user, ncmoe, a.exact, extra, user_extra)  # LAUNCHER-1892: your --n-cpu-moe, the same room check
    # llama-server keeps finished prompts in host RAM (--cache-ram, 8 GiB by default), which competes with the expert cache: capped at 2 GiB here
    # (the plugin keeps the same amount free). Pass --cache-ram yourself to change it.
    # LAUNCHER-1473: the size of a conversation's saved state (KV type as planned so far): the start says how long a conversation the cache holds
    cram = prompt_cache_stage(a, extra, env, ls, machine, win, dry, state_parts=conv_state_parts(model, ctx, kv_plan_type(extra, kv_q8)), ctx=ctx,
                              ckpt=ckpt_reserve_mib(model, ctx, kv_plan_type(extra, kv_q8), extra), stock=stock)
    env, method = stock_env_stage(a, env, stock, ncmoe, size, avail, method, dense=dense)
    if not env_has(env, "ZES_ENABLE_SYSMAN"):
        env += sycl_sysman_env(ls, listing)
    extra = leave_room_stage(a, env, extra, pinargs, machine)
    ncmoe, extra = multi_gpu_stage(a, env, extra, mg, model, ctx, kv_q8, ub, gcache, ncmoe, ncmoe_user, tuned, stock, machine, win)
    if getattr(a, "ub_over_line", None) and (not getattr(a, "mg_placed", False) or getattr(a, "mg_ub_over", False)):      # Codex d061ace4 B2: a split that is over-full too says it
        # the final plan's over-full warning: after the kv-fit retune (a q8_0 plan that fits cleared it; Codex aa551d2b note 3) and after the multi-GPU placement
        # (a split across the cards is judged by its own fit check, not by one card's estimate; Codex 3a3f83f4 note 1)
        say(a.ub_over_line, err=True)
    cmd, extra = command_stage(a, ls, model, ctx, port, ncmoe, extra, pinargs, vram_user, dense, method, profile, machine, kv_q8, mm_bytes, user_extra)
    vk_pipeline_cache_stage(a, ls, env, cmd, machine, dry)          # PATCH-1648: the kit's Vulkan pipeline cache (patch 0110) on by default; after the CPU-only choice
    if dry:                      # LAUNCHER-1744 (rule 6): a real start says both lines at ready, with what it found then (pinned sizes, /slots)
        try:
            planner_path()
            import vram_watch as _vw, stall_watch as _sw
            say("njae: " + _vw.plan_line(WINDOWS, _vw.enabled(WATCH_OFF)) + "; " + _sw.plan_line(_sw.enabled(WATCH_OFF)))
        except Exception:
            pass
    cmd = cpu_gpu_split_stage(a, env, cmd, ls, dense)
    cmd, ub = dense_spill_stage(a, cmd, ub, list(argv) + user_extra, ctx, ls, machine, dense)
    ctx = ctx_after_dense(a, ctx)          # LAUNCHER-2020: the later stages (commit, auto-tune, plan file) plan at the shortened context
    cmd = handover_stage(a, cmd, env, ctx, ls, machine, list(argv) + user_extra)          # CACHE-1421 hand-over default (opt-in until the PC bar): GGML_SCHED_HANDOVER + the pin, before the auto-tune sees the command
    cmd, warm_line = drafting_warmup(cmd, list(argv) + user_extra)          # DECODE-1520: drafting skips llama-server's load-time probe graph
    if warm_line:
        say(warm_line)
    for line in server_default_lines(a, cmd, ctx_defaulted, list(argv) + user_extra) + llama_arg_env_lines(cmd):      # LAUNCHER-1464 (traps 13, 14)
        say(line, err="WARNING" in line)
    a.plan_facts = never_facts(dev_listing, dense, ctx)      # LAUNCHER-1225: the scope the never-list rows are checked in (auto-tune candidates, the user's own settings)
    # LAUNCHER-994: the measured pick (stored per model + machine + context) edits the finished command; the commit check below still has the last word on memory
    ncmoe0, ub0, kv_q80 = ncmoe, ub, kv_q8
    cmd, env_t, tune_info = autotune_stage(a, list(argv) + user_extra, cmd, env, key_env, model, ctx, ls, machine, "stock" if method == "none (stock)" else "plugin", (planner_info or {}).get("layers"),
                                          size=size, avail=avail, vram_user=vram_user,
                                          fits=lambda c_cmd, c_env: commit_fits(a, c_cmd, c_env, list(argv) + user_extra, model, ctx, arg_after(c_cmd, "--n-cpu-moe", "-ncmoe") or ncmoe, arg_after(c_cmd, "-ub", "--ubatch-size") or ub,
                                                                                 kv_quantized(c_cmd), gpu, machine, mm_bytes))
    env[:] = env_t                          # the same list object the plan keeps
    if tune_info and tune_info.get("changed"):
        ub = arg_after(cmd, "-ub", "--ubatch-size") or ub
        n_ = arg_after(cmd, "--n-cpu-moe", "-ncmoe")
        ncmoe = n_ if n_ is not None else ncmoe
        kv_q8 = kv_quantized(cmd)        # q8_0, the dense ladder's K q8_0 / V q4_0 and q4_0/q4_0 all count (a plain == "q8_0" read q4_0 as f16 and let the commit check put q8_0 back)
    cmd, ncmoe = mtp_served_edge_stage(a, cmd, ncmoe, list(argv) + user_extra, machine, ls, model, ctx, "stock" if method == "none (stock)" else "plugin",
                                       (planner_info or {}).get("layers"))
    cmd_picked = list(cmd)
    for line in never_user_notes(cmd, env, a.plan_facts):
        say(line, err=True)
    cmd, ncmoe, ub, kv_q8, commit_refusal = commit_stage(a, cmd, env, list(argv) + user_extra, model, ctx, ncmoe, ub, kv_q8, gpu, machine, mm_bytes)
    if apply_cache_record(a, cmd, machine, ls, model, ctx, tuned) == 0:
        ncmoe, ub = arg_after(cmd, "--n-cpu-moe", "-ncmoe") or ncmoe, arg_after(cmd, "-ub", "--ubatch-size") or ub
    fast_cache_share_stage(a, model, env, arg_after(cmd, "--n-cpu-moe", "-ncmoe") or ncmoe, method == "none (stock)", cmd=cmd)      # ENGINE-1969: on the final placement
    cmd = ngram_verify(a, cmd)          # DECODE-1612: an undo only (the decision was made before placement)
    cmd = handover_verify(a, cmd, env, ctx, ls, machine, list(argv) + user_extra)        # the finished command still inside the hand-over's scope, else it is undone with the pin
    tune_fallback = None
    if tune_info and tune_info.get("changed") and tune_info.get("before") and tune_info.get("state") in ("cached", "tuned"):
        # LAUNCHER-1041: the commit check may have changed the picked plan after all: the end state is said, not the pick alone
        diff = [f"{n} {arg_after(cmd_picked, *f)} -> {arg_after(cmd, *f)}" for n, f in (("-ub", ("-ub", "--ubatch-size")), ("--n-cpu-moe", ("--n-cpu-moe", "-ncmoe")), ("-np", ("-np", "--parallel")))
                if arg_after(cmd_picked, *f) != arg_after(cmd, *f)]
        if diff:
            line = f"njae: auto-tune: the commit check changed the picked plan; the server starts with: {', '.join(diff)}"
            say(line)
            tune_info["lines"] = list(tune_info.get("lines", [])) + [line]
            tune_info["final_differs"] = diff
        before_cmd, before_env = tune_info["before"]
        tuned_env = {k for k, v in env_t if (k, v) not in before_env} | {k for k, v in before_env if (k, v) not in env_t}
        def tune_fallback():
            """LAUNCHER-1045: the plan as the planner made it (through the same commit check), for the one retry when the picked plan does not load -> (cmd, env list) or None."""
            c2, _n, _u, _k, refusal = commit_stage(a, list(before_cmd), list(before_env), list(argv) + user_extra, model, ctx, ncmoe0, ub0, kv_q80, gpu, machine, mm_bytes)
            if refusal:
                return None
            return c2, [(k, v) for k, v in env if k not in tuned_env] + [(k, v) for k, v in before_env if k in tuned_env]
    new_cram = arg_after(cmd, "--cache-ram")
    if new_cram is not None and cram is not None and re.fullmatch(r"[0-9]+", str(new_cram)) and str(new_cram) != str(cram):
        cram = new_cram                     # the stage shrank the prompt cache: the plan and the plugin's host reserve follow
        env[:] = [(k, str(host_reserve_mib(new_cram, a.agent, (getattr(a, "ckpt_reserve", None) or (0,))[0])) if k == "MOE_CACHE_HOST_RESERVE_MIB" else v) for k, v in env]
    if not dense:
        weights_ram_stage(a, model, ctx, cmd, machine, method == "none (stock)")      # LAUNCHER-1165: warns (never changes the plan) when the weights left in RAM will not fit beside the open apps
    if commit_refusal:
        say(commit_refusal, err=True)       # the plan still describes the launch (--dry-run, the control page); run_launch_plan refuses to start it
    if getattr(a, "gpu_plan", False) or getattr(a, "kv_pool", None):
        # LAUNCHER-1954: the final command's GPU memory per part (--gpu-plan) and the hard KV floor (--kv-pool GIB: a plan under it is refused, never shrunk silently)
        import gguf_plan
        free_mib = getattr(a, "plan_free_mib", None)
        # N2: llama-server also reads LLAMA_ARG_CACHE_TYPE_K / _V from the INHERITED environment (kv_given); `env` holds only what the launcher adds
        kv_env = inherited_kv_env(env)
        gp = gguf_plan.gpu_plan_parts(model, cmd, list(env) + kv_env, free_mib / 1024 if free_mib else (planner_info or {}).get("free_vram_GiB") or None, getattr(a, "room_used_gib", None))
        if getattr(a, "gpu_plan", False):
            for line in gguf_plan.gpu_plan_lines(gp):
                say(line)
        pool_why = gguf_plan.kv_pool_problem(gp, float(a.kv_pool)) if getattr(a, "kv_pool", None) else None
        if pool_why:
            say(pool_why, err=True)
            commit_refusal = commit_refusal or pool_why
    say(f"njae: web UI and API will be at http://127.0.0.1:{port}")
    # Windows has no cgroups: --ram became a job memory limit on llama-server when the plugin runs (WP3). Stock runs are not limited by it (their
    # model lives in the file cache, which job limits do not count), so it is left off there. A job limit caps committed memory, and Windows
    # commits Vulkan's GPU allocations too: with the file-view cache (the default since RESULTS 59) the experts use no commit, so the limit no
    # longer bounds the cache at all, only llama.cpp's own GPU memory (--ram 16 on the PC: "ggml_vulkan: Device memory allocation ... failed",
    # RESULTS 60). A Linux cgroup does not count GPU memory either. So the job limit is set only for the private-memory cache
    # (MOE_CACHE_WIN_VIEW=0); --ram still sizes the cache (MOE_CACHE_RAM_GIB).
    win_view = view_switch_on(os.environ.get("MOE_CACHE_WIN_VIEW"))
    win_limit = float(a.ram) * 1e9 if (win and a.ram and method != "none (stock)" and not win_view) else None
    if a.project and not dry and not getattr(a, "floor_twin", False):
        # after the long-prompt stage: the KV types in cmd are final. The floor's stock twin (a quiet plan made after ours, only to compare) never writes it: a floor that
        # keeps our first plan would otherwise leave the twin's KV types in server.id (--fast: q8_0 runs, f16 recorded; project_id_test, found with LAUNCHER-1728 fix 1)
        write_server_id(slotdir, model, ctx, cmd)
    plan = LaunchPlan()
    plan.mtp_added = mtp_added
    plan.a, plan.extra, plan.argv_in = a, extra, argv
    plan.model, plan.ls, plan.lib, plan.port, plan.ctx = model, ls, lib, port, ctx
    plan.stock, plan.size, plan.avail, plan.method = stock, size, avail, method
    if not plan.a.stock and size and avail:       # the final pick (after the sidecar sizing and the plugin checks), not the first one
        say(f"njae: engine: {'stock llama-server' if stock else 'the plugin'}. Rule: stock when the model plus a {STOCK_HEADROOM / 1e9:.1f} GB headroom (our-PC rule, not measured: a fixed figure) "
            f"fits the memory the server may use: {size / 1e9:.1f} + {STOCK_HEADROOM / 1e9:.1f} GB against {avail / 1e9:.1f} GB (--stock / --always-plugin / --fast / --hybrid, a vision or MTP file and the plugin checks can change the pick)")
    plan.engine = "stock" if method == "none (stock)" else "plugin"
    plan.n_cpu_moe, plan.ncmoe_user, plan.ub, plan.kv_q8 = ncmoe, ncmoe_user, ub, kv_q8
    plan.ncmoe_floor = getattr(a, "floor_offset", None)          # LAUNCHER-1792: the floor set these layers (its measured offset), not you
    plan.cache_ram, plan.profile, plan.alias, plan.slotdir, plan.host = cram, profile, alias, slotdir, host
    plan.api_key, plan.cmd, plan.env, plan.key_env, plan.win_limit = api_key, cmd, env, key_env, win_limit
    plan.machine, plan.commit_refusal = machine, commit_refusal
    plan.mm_bytes = mm_bytes          # LAUNCHER-1324: the out-of-memory re-plans take the projector's share off the free figure too
    plan.tuned, plan.planner_info, plan.planner_error = tuned, planner_info, planner_error
    plan.autotune = tune_info
    plan.tune_fallback = tune_fallback
    plan.user_flags, plan.user_extra = user_flags, user_extra
    plan.commit_changed = {n: (arg_after(cmd_picked, *f), arg_after(cmd, *f)) for n, f in (("ub", ("-ub", "--ubatch-size")), ("n_cpu_moe", ("--n-cpu-moe", "-ncmoe")), ("kv_type", ("-ctk", "--cache-type-k")),
                                                                                         ("cache_ram_mib", ("--cache-ram",)), ("load_mode", ("--load-mode",)))
                           if arg_after(cmd_picked, *f) != arg_after(cmd, *f)}     # what the Windows commit check changed after the plan was made          # the plan file says which settings are yours (moe_cache_planfile.py)
    return plan
