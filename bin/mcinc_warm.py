# mcinc_warm: part of bin/moe_cache.py (run_launch_plan, start checks, warm keeper, server info and on-demand; CLEANUP-1697 P6), run into its globals
def run_launch_plan(plan):
    """--dry-run: print the plan's command; otherwise start llama-server with it and keep it running (warm-keeper, snippets, OOM retry)."""
    a, extra, machine = plan.a, plan.extra, plan.machine
    model, ls, port, ctx, host = plan.model, plan.ls, plan.port, plan.ctx, plan.host
    cmd, env, key_env, method, win_limit = plan.cmd, plan.env, plan.key_env, plan.method, plan.win_limit
    api_key, alias, slotdir, kv_q8, ncmoe_user = plan.api_key, plan.alias, plan.slotdir, plan.kv_q8, plan.ncmoe_user
    if plan.commit_refusal and not a.dry_run:
        raise SystemExit(plan.commit_refusal)
    if a.dry_run:
        if plan.job_limit_note():
            say(plan.job_limit_note())
        say(plan.command_line())
        if plan.commit_refusal:
            # LAUNCHER-1409: the plan is printed (it describes the launch), but a real start would refuse: say so and exit non-zero (chainkit's plan check reports it as a problem)
            say("njae: --dry-run: a real start would REFUSE this plan (the reason is printed above); exit code 1", err=True)
            return 1
        return 0
    # audit 2026-10-29 L2: checked before any helper thread starts, as learn and check do: with another server on the port the restore thread
    # sent it our project state (with the stored key) and the plugin check called it ours (a missing llama-server is refused further up)
    if port_busy(port):
        raise SystemExit(f"njae: port {port} is already in use (another llama-server, or on-demand: njae on-demand --status); "
                         f"stop it or pick another with --port")
    say(loading_line(model, cached_disk_kind(model), drive_fs_class(model, remote=_win_remote(model))[0]))      # Windows: the kind is asked once per drive (PowerShell, about a second), then kept 30 days      # CACHE-181: the first load of a big model is silent for minutes
    preload_lazy()                # the HTTP openers (SSL context, CA certificates) and lazy modules, built here: never first inside the threads below (track 3 crash fix)
    pl = llama_patch_line(ls)     # the kit's patched llama.cpp says so (every patch built in and off); an official build prints nothing
    if pl:
        say(f"njae: {pl}")
    live = {"cmd": cmd}          # the command the server really runs: kv_retry (below) replaces it with the f16 one (LAUNCHER-1985)
    if a.project and os.path.isfile(os.path.join(slotdir, a.project + ".bin")):
        def restore():
            for _ in range(900):
                if healthy(port, api_key):
                    # LAUNCHER-1985: judged now, when the server is up: the f16 KV retry rewrites server.id, and a state saved with the quantized cache is not this server's
                    if not project_id_ok(slotdir, a.project):
                        say(f"njae: not restoring the saved state of project {a.project}: it has no record of the model, context and cache types it was made with, "
                            "or they differ from this server's (a state is only valid for the same model file); save it again with `njae project save`", err=True)
                        return
                    start_check_wait()          # ENGINE-1617 N1
                    st, body = http(f"http://127.0.0.1:{port}/slots/0?action=restore", {"filename": a.project + ".bin"}, api_key, timeout=600)
                    if st == 200:
                        say(f"njae: restored the saved prompt state of project {a.project}", err=True)
                    else:
                        say(f"njae: could not restore project {a.project} (HTTP {st}): {body[:200]}", err=True)
                    return
                time.sleep(1)
        threading.Thread(target=restore, daemon=True).start()
    if a.agent and not a.no_warm and not a.project and slotdir:
        # a saved state is only valid for the same model file, context and KV settings: all of them go into the name
        pinned = {}
        def warm_tag():
            """The saved-state name of the command that runs NOW: file name + size + content fingerprint + ctx + KV types (your LLAMA_ARG_CACHE_TYPE_K / _V too: a state is never
            reused across KV types, DeepSeek c203654e note 4); "" when the model cannot be read. After the f16 KV retry it names f16, not the quantized cache that failed (LAUNCHER-1985)."""
            ident = model_identity(model, ctx, *kv_given(live["cmd"]))
            base = ident.rsplit("-", 2)[0] if ident else ""          # everything but the two KV types: file name, size, content fingerprint, context
            if not ident or ("base" in pinned and base != pinned["base"]):
                return ""          # LAUNCHER-2025: unreadable now, or the file was replaced since launch (the server may still hold the old one): no name, so nothing is restored or saved
            pinned.setdefault("base", base)          # the first call is the launch: the file the server is started on
            return re.sub(r"[^A-Za-z0-9_-]", "_", f"{alias}-{ident}").rstrip("-_")
        def prune_old(now_tag):
            if now_tag and not a.exact and slotdir and SLOT_DIR_OURS[0] == slotdir:
                prune_old_slot_saves(slotdir, now_tag)      # LAUNCHER-1429 #13: only the folder the launcher chose itself; any --slot-save-path of yours (even one under the cache) is never pruned
        tag = warm_tag()
        prune_old(tag)          # at launch, as before
        old_ident = legacy_model_identity(model, ctx, *kv_given(live["cmd"]))      # LAUNCHER-1981: a split model's states made before the later shards counted
        if old_ident:
            old_tag = re.sub(r"[^A-Za-z0-9_-]", "_", f"{alias}-{old_ident}").rstrip("-_")
            try:
                left = [n for n in os.listdir(slotdir) if re.fullmatch(re.escape(old_tag) + r"-s\d+(\.new)?\.bin", n)]
            except OSError:
                left = []
            import hashlib
            folder_id = hashlib.sha256(os.path.normcase(os.path.realpath(slotdir)).encode("utf-8", "replace")).hexdigest()[:12]          # normcase: on Windows C:\Slots and c:/slots are one folder, so one marker (a no-op on Linux, where the case is part of the name)
            marker = os.path.join(CACHE_DIR, "notes", f"{old_tag}.{folder_id}.legacy-noted")      # the launcher's own state folder, never the folder of a --slot-save-path of yours; one marker per slot folder AND model, so one folder never hides or removes another's (critic e97fde4b N3)
            old_id = hashlib.sha256(os.path.realpath(slotdir).encode("utf-8", "replace")).hexdigest()[:12]      # the id before normcase: where an earlier version wrote this folder's marker
            if old_id != folder_id:        # (Windows, a folder with capital letters) the marker under the old id would stay in the notes folder for good: removed, the new one is written below
                try:
                    os.remove(os.path.join(CACHE_DIR, "notes", f"{old_tag}.{old_id}.legacy-noted"))
                except OSError:
                    pass
            if not left:
                try:
                    os.remove(marker)      # no old file left: the line comes back if old files appear again
                except OSError:
                    pass
            elif not os.path.exists(marker):
                days = slot_save_days() if SLOT_DIR_OURS[0] == slotdir and not a.exact else 0      # the 30-day cleanup only runs in the folder the launcher chose, and only when it is on
                clause = f"; they are removed after {days:g} days" if days else ""
                say(f"njae: saved warm states for this split model were made by an older version and are not reused (they could match the wrong shards){clause}.", err=True)
                try:
                    os.makedirs(os.path.dirname(marker), exist_ok=True)
                    open(marker, "w", encoding="utf-8").write("noted\n")
                except OSError:
                    pass
        # LAUNCHER-1985: after an f16 KV retry the name changes: the cleanup runs again with the final name (it keeps that name's files), from the keeper once the server is up.
        # This second run also deletes the saves of the quantized-KV name that are older than the usual 30 days, as the 30-day rule always did for any other name (critic 29094d4e N1): kept on purpose.
        if tag: threading.Thread(target=warm_keeper, args=(port, api_key, slotdir, tag), kwargs={"tag_fn": warm_tag, "on_tag": prune_old}, daemon=True).start()
    if a.agent:
        def snippets():
            for _ in range(1800):
                if healthy(port, api_key):
                    say(agent_snippets(port, alias, ctx, api_key, host, hide_key=True), err=True)
                    return
                time.sleep(1)
        threading.Thread(target=snippets, daemon=True).start()
    if a.open:
        def opener():
            for _ in range(600):
                if healthy(port, api_key):
                    import webbrowser
                    webbrowser.open(f"http://127.0.0.1:{port}")
                    return
                time.sleep(1)
        threading.Thread(target=opener, daemon=True).start()
    launcher_cache = LAUNCHER_CACHE[0]          # LAUNCHER-1200: the cache in this command is the launcher's own choice, not yours
    def _oom_replan():
        """llama-server could not allocate GPU memory at load: measure the free memory again, plan again with it (never fewer CPU expert layers than
        before + 1) and return the new command; None when nothing can be changed (the user fixed --n-cpu-moe, or there is no GPU figure)."""
        what_cache = cache_oom_decision(cmd, launcher_cache, a.exact, plan.engine)
        kv_r = kv_plan_type(extra, kv_q8)        # your own -ctk / -ctv sized as given, as the first plan does (DeepSeek 3a8fce84 follow-up, R22)
        if what_cache == "refuse":
            say("njae: llama-server ran out of GPU memory while loading with a GPU expert cache that you asked for (--moe-cache-mib after --, --gpu-cache with --exact, or the plugin engine): "
                "no second try (it would keep the cache). Use a smaller cache, --gpu-cache off, or free some GPU memory", err=True)
            return None
        if what_cache == "fallback":
            # LAUNCHER-1200: the cache is the launcher's own choice: start once more with the static plan and no cache, and remember the size that failed
            try:
                planner_path()
                from gguf_plan import tune, gpu_total_free_bytes
                def free_now():
                    if WINDOWS:
                        g = pick_gpu_full(list_devices(ls, ttl=0))       # ttl=0: fresh numbers after a failed load (the memo must not answer with the plan-time free MiB)
                        return (g[3] * 2**20, g[2] * 2**20) if g and g[3] > 0 else None
                    return gpu_total_free_bytes()
                time.sleep(2)                          # the failed server's memory is given back a moment after it exits
                tf = free_now()
                def tune_free(tf_):
                    free_b, reserve = oom_replan_free(a, tf_, plan.mm_bytes)
                    t = tune(model, ctx, free=free_b, want_cache=False, kv_q8=kv_r, reserve_gb=reserve, plugin=False, mtp_head_loaded=getattr(a, "mtp_head_always", True), mtp=mtp_in_args(cmd), mtp_draft_ub=draft_ub_of(cmd, ls) if mtp_in_args(cmd) else None, mtp_draft_shared=mtp_in_args(cmd) and draft_compute_shared(ls, cmd), draft_model=user_draft_spec(a, cmd, model, ls), fit_params=plan_fit_params(ls),
                             free_source=retry_free_source(machine))
                    return t["n_cpu_moe"], t["ub"]
                def record_fail(mib, free_mib):
                    rid = cache_record_ident(a, machine, ls, model)
                    if not rid:
                        return False
                    return rid[0].save_cache_fail(CACHE_DIR, rid[1], rid[2], rid[3], int(arg_after(cmd, "-c", "--ctx-size") or ctx), kv_key(cmd), "stock", mib, free_mib)
                return cache_fallback_retry(cmd, tf, plan.tuned, tune_free, record_fail)
            except Exception as e:
                say(f"njae: llama-server could not load with the GPU expert cache; the retry without it could not be planned ({e})", err=True)
            return None
        if ncmoe_user is None and ("--n-cpu-moe" not in cmd or is_dense_model(model)):       # LAUNCHER-850: a dense model (with --no-auto-fit its command keeps --n-cpu-moe, LAUNCHER-1324)
            raw = []
            free = dense_retry_free(a, machine, ls, plan.mm_bytes, raw)
            margin = a.gpu_margin if a.gpu_margin is not None else 0.25
            user_ot = any(x in ("-ot", "--override-tensor") or x.startswith("--override-tensor=") for x in extra)
            kvq = kv_plan_type(extra, kv_q8)
            new, what = dense_oom_replan(cmd, model, ctx, kvq, free, margin, user_ot, free_source=(None if getattr(a, "vram_user", a.vram) else retry_free_source(machine)))
            REAL_ROOM.pop("dense_k", None)          # critic fb1ebf75 N1: this re-planned start runs another count (or -ub) than the plan said, so the dense record learns nothing from it
            if not new:
                say(f"njae: llama-server ran out of GPU memory while loading ({what}): free some GPU memory (a game or browser may have taken it), or use a smaller --ctx / -ub / --gpu-margin", err=True)
                return None
            say("njae: llama-server ran out of GPU memory while loading (another program took some after the plan" + (f", now {raw[0] / 2**30:.1f} GiB free" + (f", {free / 2**30:.1f} GiB of it for the model after the vision projector or MTP head file" if plan.mm_bytes else "") if raw and raw[0] else "") + f"): trying again once with {what} " + ("" if a.gpu_margin is not None else f" (it keeps a fixed {margin:.2f} GiB margin: a value from our test PC, not measured on this machine; --gpu-margin sets it)"))
            return new
        if ncmoe_user is not None or "--n-cpu-moe" not in cmd:
            say("njae: llama-server ran out of GPU memory while loading: free some GPU memory, or give a larger --n-cpu-moe / smaller -ub / --gpu-margin"
                + (f" (the {ncmoe_user} CPU expert layers are the floor's measured offset for this model shape; --no-floor turns it off)" if getattr(a, "floor_offset", None) else ""), err=True)
            return None
        try:
            planner_path()
            from gguf_plan import tune, gpu_total_free_bytes, model_layout
            if WINDOWS:
                g = pick_gpu_full(list_devices(ls, ttl=0))       # ttl=0: fresh numbers after a failed load (the memo must not answer with the plan-time free MiB)
                tf = (g[3] * 2**20, g[2] * 2**20) if g and g[3] > 0 else None
            else:
                tf = gpu_total_free_bytes()
            if not tf:
                return None
            free_b, reserve = oom_replan_free(a, tf, plan.mm_bytes)
            # the tables, not the load records, after an out-of-memory load (a record may be what was too tight); the same engine, free-figure and MTP terms as the plan
            t = tune(model, ctx, free=free_b, want_cache=False, kv_q8=kv_r, reserve_gb=reserve, plugin=plan.engine == "plugin", mtp_head_loaded=getattr(a, "mtp_head_always", True), mtp=mtp_in_args(cmd), mtp_draft_ub=draft_ub_of(cmd, ls) if mtp_in_args(cmd) else None, mtp_draft_shared=mtp_in_args(cmd) and draft_compute_shared(ls, cmd), draft_model=user_draft_spec(a, cmd, model, ls), fit_params=plan_fit_params(ls),
                     free_source=retry_free_source(machine), cut_block=block_cut_on(a))
            lay = model_layout(model)
            old_n = int(cmd[cmd.index("--n-cpu-moe") + 1])
            new_n = min(lay["n_layers"] or 999, max(int(t["n_cpu_moe"]), old_n + 1)) if lay["n_layers"] else old_n + 1
            new = list(cmd)
            new[new.index("--n-cpu-moe") + 1] = str(new_n)
            new_ub = None
            if "-ub" in new and t["ub"] < int(new[new.index("-ub") + 1]):
                new_ub = str(t["ub"])
                new[new.index("-ub") + 1] = new_ub
                if "-b" in new:
                    new[new.index("-b") + 1] = str(max(int(new_ub), 2048))
            say(f"njae: llama-server ran out of GPU memory while loading (now {tf[1] / 2**30:.1f} GiB free, another program took some after the plan): "
                f"trying again once with {new_n} layers of experts on the CPU (was {old_n})" + (f" and -ub {new_ub}" if new_ub else ""))
            return new
        except Exception as e:
            say(f"njae: llama-server ran out of GPU memory while loading; could not plan again ({e})", err=True)
            return None
    def oom_retry():
        """_oom_replan(), and DEFAULTS-1613: when the launcher put MTP on (the default), the one restart also runs without it, said: the draft context is GPU memory the plan
        estimated (an out-of-memory load is a bug to guard against, not a reason for MTP off by default). The failed load is recorded as before, so the next start plans MTP
        again with more expert layers on the CPU (mtp_served_edge_stage). Your own --mtp or speculation flags are kept."""
        new = _oom_replan()
        mt = list(getattr(a, "mtp_launcher_args", None) or [])
        if new and mt and getattr(a, "mtp", None) is not True:
            n2 = mtp_strip(new, mt)
            if n2 != [str(x) for x in new]:
                say("njae: MTP off for this restart (its draft context takes GPU memory; the next start plans MTP again with this failed load counted); --no-mtp keeps it off", err=True)
                return n2
        return new
    def kv_retry():
        """llama.cpp aborted at load (the scheduler's hash set is full) with the quantized K and V cache this launcher chose (--fast, the MoE no-fit step, or the dense KV ladder:
        q8_0/q8_0, K q8_0 / V q4_0, q4_0/q4_0): start once more with the f16 cache. Never for your own types (-ctk / -ctv after --, or LLAMA_ARG_CACHE_TYPE_K / _V:
        a.kv_user, saved by kv_stage before the launcher adds flags of its own), even when the auto-tune set kv_q8 from the command."""
        if not kv_q8 or getattr(a, "kv_user", False):          # your own types (flags or environment) are never dropped, even after the auto-tune set kv_q8 from the command
            return None
        new, was = kv_retry_cmd(cmd)
        if not was:
            return None
        live["cmd"] = new          # LAUNCHER-1985: the warm keeper names its saved states after the command that runs now
        if a.project and slotdir:
            write_server_id(slotdir, model, ctx, new)      # the retry runs with the f16 KV cache: server.id must say so
        # LAUNCHER-1222 (3): the 'fatal error' line just above comes from llama.cpp and reads like a crash of the whole start; say first that it is handled
        say(f"njae: the 'fatal error' line above came from llama.cpp at load; most likely it refused the {was} KV cache for this model (a known llama.cpp limit, seen on Granite 1B "
            "with q8_0 at any context): starting again once with the f16 KV cache, nothing else changes; if that start fails too, the cause was something else (--exact starts with f16)", err=True)
        return new
    def tune_retry(rc, seen):
        """LAUNCHER-1045: llama-server stopped before it was ready with a plan the auto-tune picked (a stored pick is applied at every start, so a pick that fails once would fail
        at every start): mark the stored pick bad, start once with the plan as the planner made it. None when no pick was applied or the plan cannot be rebuilt."""
        nonlocal cmd, env
        t = plan.autotune
        if not (t and t.get("changed") and t.get("key_parts") and plan.tune_fallback):
            return None
        new = plan.tune_fallback()
        if not new:
            return None
        import moe_cache_autotune as at
        try:
            at.mark_bad(CACHE_DIR, t["key_parts"], f"llama-server stopped before it was ready (exit {rc}) with {t.get('picked')}")
        except OSError:
            pass
        say(f"njae: auto-tune: llama-server did not come up with the picked plan {t.get('picked')} (exit {rc}): the pick is marked bad and the plan as it is starts once; "
            "--retune measures again", err=True)
        cmd, env = new
        return new[0], child_environ(env + key_env)
    try:
        _LOAD_RECORDER[0] = make_load_recorder(plan)          # every load is a measurement (planner map fix 1)
    except Exception:
        _LOAD_RECORDER[0] = None
    pkw = {}
    START_CHECK_DONE.set()
    try:
        pcfg = start_check_config(a, cmd, child_environ(env + key_env), model, port, api_key, extra, (a.ub if a.ub != "auto" else arg_after(extra, "-ub", "--ubatch-size")))
        if pcfg:
            START_CHECK_DONE.clear()           # N1: set again by probe_check when it has finished
            pkw = {"probe": pcfg["probe"], "probe_retry": pcfg["retry"]}
    except Exception as e:            # never block a start by the check's own setup
        say(f"njae: start check not set up ({type(e).__name__}: {e}); the server starts without it", err=True)
    release_setup_job_windows()          # critic 644ebfd7 M1: setup is over, the launcher's own job stops killing on close (llama-server gets its own job)
    return run_child(cmd, child_environ(env + key_env), port=port, expect_plugin=method != "none (stock)", mem_limit=win_limit,
                     allow_sleep=a.allow_sleep, oom_retry=oom_retry, kv_retry=kv_retry, tune_retry=tune_retry, mtp_added=bool(getattr(plan, "mtp_added", False)), **pkw)


def _with_ub_2048(argv):
    """ENGINE-1617 H1: --ub 2048 goes BEFORE the first bare "--" (what follows it is llama-server's own extras, e.g. `-- --reasoning-budget 0`)."""
    argv = list(argv)
    i = argv.index("--") if "--" in argv else len(argv)
    return argv[:i] + ["--ub", "2048"] + argv[i:]


def start_check_known_bad(a, plan):
    """ENGINE-1617 N4: True when an earlier start with exactly this plan (long-prompt mode, -ub 4096) was found garbage and the safe -ub 2048 is the launcher's to choose. The caller
    plans the start again as --ub 2048 through the planner (placement, buffers and cache sized for 2048), not by swapping text in the 4096 plan."""
    import moe_cache_probe as pr
    if a.dry_run or a.plan_json:
        return False
    env = child_environ(plan.env + plan.key_env)
    if not pr.applies(plan.cmd, env, disabled=bool(getattr(a, "no_probe", False))):
        return False
    ub_asked = a.ub if a.ub != "auto" else arg_after(plan.extra, "-ub", "--ubatch-size")
    if not pr.retry_cmd(plan.cmd, str(ub_asked or "").isdigit(), bool(getattr(a, "long_prompt", False))):
        return False
    return pr.cache_get(CACHE_DIR, pr.cache_key(plan.model, plan.cmd, env)) == "bad"


def start_check_config(a, cmd, env, model, port, api_key, extra, ub_asked):
    """ENGINE-1617: what run_child needs for the start check: {"probe": {...}, "retry": fn, "cmd": new cmd or None}, or None when the check does not apply (--no-probe,
    NJAE_PROBE=0, an embedding or reranking server, a plan that only describes). The cache key covers the model file, server and plugin build and every
    setting that can change the numbers. A key already marked bad at -ub 4096 (an earlier start found garbage there) starts at -ub 2048 at once and says so."""
    import moe_cache_probe as pr
    if a.dry_run or a.plan_json or not pr.applies(cmd, env, disabled=bool(getattr(a, "no_probe", False))):
        return None
    ub = arg_after(cmd, "-ub", "--ubatch-size")
    ub_n = int(ub) if str(ub or "").isdigit() else 0
    ub_user = str(ub_asked or "").isdigit()                 # your own -ub / --ub: never changed by the check
    lp = bool(getattr(a, "long_prompt", False))
    pdir = CACHE_DIR
    def settings(c):
        v = lambda f: arg_after(c, f)
        return f"-ub {arg_after(c, '-ub') or 'default'}, -ngl {v('-ngl') or 'default'}, --n-cpu-moe {v('--n-cpu-moe') or 'none'}, -fa {v('-fa') or 'default'}, -c {v('-c') or 'default'}"
    def post(body, timeout):
        return http(f"http://127.0.0.1:{port}/completion", body, api_key, timeout=timeout)
    key1 = pr.cache_key(model, cmd, env)
    can_retry = bool(pr.retry_cmd(cmd, ub_user, lp))
    mtp_off = [str(x) for x in (getattr(a, "mtp_launcher_args", None) or [])] if getattr(a, "mtp", None) is not True else []
    can_mtp = bool(mtp_off) and mtp_strip(cmd, mtp_off) != [str(x) for x in cmd]          # DEFAULTS-1613: MTP the launcher put on can be taken off for a restart
    probe = {"settings": settings(cmd)}
    long_probe = str(os.environ.get("MOE_CACHE_START_CHECK_LONG", "")).lower() in ("1", "on", "true", "yes") and long_probe_fits(cmd, ub_n)
    def first_run():
        kind, why, cached, text = pr.run_full(post, pdir, key1, ub_n, long_chunk=long_probe)
        probe["first"] = probe["last"] = (kind, why, text)
        if kind in ("ok", "indeterminate"):
            return True, "", cached
        if kind == "unchecked":
            return True, why, cached
        if kind == "wrong" and not can_retry and not can_mtp:
            pr.cache_put(pdir, key1, "indeterminate", why)          # a note, not a pass: the next start does not ask again but is not told the settings were checked
            return True, f"start check: {why}; with your own settings (or no long-prompt mode) there is no safe setting to compare with, so this is only a note", cached
        return False, why, cached
    probe["run"] = first_run
    def retry(why):
        new = pr.retry_cmd(cmd, ub_user, lp)
        if not new:
            return None
        env2, how = env, "the placement of the -ub 4096 plan is kept, not re-planned; `--ub 2048` on its own plans the GPU split again"
        rp = getattr(a, "start_check_replan", None)
        if rp:
            try:
                r = rp()
                if r and str(arg_after(r[0], "-ub", "--ubatch-size")) == "2048" and arg_after(r[0], "--port") == arg_after(cmd, "--port"):
                    new, env2, how = r[0], r[1], "planned again for -ub 2048: the smaller compute buffer frees GPU memory, so the GPU split is decided again"
            except Exception:
                pass
        say(f"njae: start check: llama-server answered a plain 8-token request with {why} at -ub {ub_n} (the long-prompt mode; issue 4): starting again once at -ub 2048 ({how})", err=True)
        key2 = pr.cache_key(model, new, env2)
        def run_again():
            kind, why2, cached, text = pr.run_full(post, pdir, key2, 2048, long_chunk=long_probe)
            k1, w1, t1 = probe.get("first", ("garbage", why, ""))
            probe["last"] = (kind, why2, text)
            if kind == "ok":
                pr.cache_put(pdir, key1, "bad", w1)
                return True, "", cached
            if kind == "unchecked":
                return True, why2, cached
            if kind == "wrong" and k1 == "wrong" and text == t1:
                pr.cache_put(pdir, key1, "indeterminate", "same wrong answer at both settings: the model's own answer; not a pass")
                return True, ("start check: the same answer at -ub 4096 and -ub 2048 (not the expected count): this model's own answer, not the long-prompt mode; the check could not tell, so it is not a pass; "
                              "this start keeps -ub 2048, the next one uses the planned -ub"), cached
            if kind == "wrong":
                pr.cache_put(pdir, key1, "indeterminate", "wrong at both settings, answers differ: no evidence against the mode, and no pass either")
                return True, ("start check: neither setting continued the count and the answers differ (rounding differs with -ub): no evidence against the long-prompt mode, so it is NOT turned "
                              "off for this file; this start keeps -ub 2048, the next one uses the planned -ub (a note, not a refusal)"), cached
            return False, why2, cached
        probe["run_again"] = run_again
        probe["say_ok"] = "njae: start check passed at -ub 2048; -ub 4096 stays off for these settings until the model file, server build or plugin changes"
        return new, env2
    def mtp_retry(prev, why):
        """DEFAULTS-1613: (the command without the launcher's MTP, its check) for one more start, or None. Judged like the -ub restart: right without MTP = MTP is broken
        with these settings (remembered: the next start plans without it, start_check_mtp_bad); the same wrong answer both ways = the model's own answer (passed); garbage = stop."""
        if not can_mtp:
            return None
        new = mtp_strip(prev, mtp_off)
        if new == [str(x) for x in prev]:
            return None
        ub3 = arg_after(new, "-ub", "--ubatch-size")
        ub3 = int(ub3) if str(ub3 or "").isdigit() else 0
        key_prev, key3 = pr.cache_key(model, prev, env), pr.cache_key(model, new, env)
        say(f"njae: start check: llama-server answered a plain 8-token request with {why} with MTP on (the launcher's default): starting again once without MTP "
            "(the rest of the plan is kept; --no-mtp turns it off yourself)", err=True)
        def run3():
            kind, why3, cached, text = pr.run_full(post, pdir, key3, ub3, long_chunk=long_probe and long_probe_fits(new, ub3 or ub_n))
            lk, lw, lt = probe.get("last", ("garbage", why, ""))
            if kind == "ok":
                for k in dict.fromkeys((key_prev, key1)):     # critic 09e5f6a7 #1: also under the FIRST command's key (the 4096 plan the next start looks up), not only the -ub 2048 restart's
                    pr.cache_put(pdir, k, "mtp-bad", lw)
                return True, "", cached
            if kind == "indeterminate":
                return True, "", cached
            if kind == "unchecked":
                return True, why3, cached
            if kind == "wrong" and lk == "wrong":
                pr.cache_put(pdir, key_prev, "indeterminate", "wrong with and without MTP: no evidence against MTP, and no pass either")
                return True, ("start check: neither start continued the count, with MTP or without it: no evidence against MTP, so it is NOT turned off for this file; "
                              "the check could not tell, so it is not a pass; this start runs without MTP, the next one with it (a note, not a refusal)"), cached
            return False, why3, cached
        return new, run3
    probe["mtp_retry"] = mtp_retry
    probe["say_ok_mtp"] = ("njae: start check passed without MTP; MTP stays off for these settings until the model file, server build or plugin changes "
                           "(--mtp turns it on anyway)")
    return {"probe": probe, "retry": retry}


def start_check_mtp_bad(a, plan):
    """DEFAULTS-1613: True when an earlier start with exactly this plan answered the start check wrongly with the launcher's MTP on and right without it (cache "mtp-bad"):
    this start is planned with --no-mtp (said by the caller). Only for MTP the launcher put on."""
    import moe_cache_probe as pr
    if a.dry_run or a.plan_json or getattr(a, "mtp", None) is not None or not getattr(a, "mtp_launcher_args", None):
        return False
    env = child_environ(plan.env + plan.key_env)
    if not pr.applies(plan.cmd, env, disabled=bool(getattr(a, "no_probe", False))):
        return False
    return pr.cache_get(CACHE_DIR, pr.cache_key(plan.model, plan.cmd, env)) == "mtp-bad"


def _with_no_mtp(argv):
    """--no-mtp before the first bare "--" (what follows it is llama-server's own)."""
    argv = list(argv)
    i = argv.index("--") if "--" in argv else len(argv)
    return argv[:i] + ["--no-mtp"] + argv[i:]


def long_probe_fits(cmd, ub):
    """ENGINE-1617c L4: the optional long start-check prompt (about ub + 420 tokens) has to fit ONE slot: -c is split over -np slots unless the KV cache is unified (-kvu)."""
    try:
        c = int(arg_after(cmd, '-c', '--ctx-size') or 0)
        n = 1 if ({"-kvu", "--kv-unified"} & set(cmd)) else max(1, int(arg_after(cmd, '-np', '--parallel') or 1))
    except (TypeError, ValueError):
        return False
    return c // n >= ub + 600


def warm_save_wait(n_tokens, last_tokens, bytes_per_token, poll=10, idle_polls=2, per_gb=20, small_wait=180, small_per_gb=30, small_cap=600):
    """Idea N27: seconds a slot must stay unchanged before warm_keeper saves it. A save rewrites the whole slot (~7 GB at 256k on Flash-Next) and
    llama-server serves nothing else while it writes, so the bigger the file, the longer the wait (20 s + 20 s per GB). A slot that only grew a little
    since its last save (less than max(4096 tokens, a quarter)) waits much longer (180 s + 30 s per GB, at most 10 min): the file on disk is an older
    prefix of the same conversation, which a restore picks up exactly (llama-server processes only the tokens after it). A new or shorter
    conversation counts as a big change. bytes_per_token comes from the last save (None before the first: the plain 20 s)."""
    gb = n_tokens * bytes_per_token / 1e9 if bytes_per_token else 0.0
    base = poll * idle_polls
    if last_tokens is None or n_tokens < last_tokens or n_tokens - last_tokens >= max(4096, last_tokens // 4):
        return base + per_gb * gb
    return min(small_wait + small_per_gb * gb, small_cap)


def clean_stale_saves(slotdir, tag, older_than=120):
    """LAUNCHER-005 (A3-28): deletes <tag>-sN.new.bin files a server died in the middle of saving (multi-GB, never counted in disk checks). A file touched in the last
    `older_than` seconds may be a save in progress (another server on this tag) and stays. Returns the number deleted."""
    n = 0
    for f in glob.glob(os.path.join(glob.escape(slotdir), tag + "-s*.new.bin")):
        try:
            if time.time() - os.path.getmtime(f) > older_than:
                os.unlink(f)
                n += 1
        except OSError:
            pass
    return n


SLOT_SAVE_DAYS_DEFAULT = 30
SLOT_DIR_OURS = [None]      # the slot folder the launcher chose itself (no --slot-save-path from the user); never a folder of yours


def slot_save_days():
    """LAUNCHER-1429 #13: days after which a slot save of another model is deleted at start. NJAE_SLOT_SAVE_DAYS=N changes it; 0, off or no turns pruning off."""
    v = os.environ.get("MOE_CACHE_SLOT_SAVE_DAYS", "").strip().lower()
    if v in ("0", "off", "no", "false"):
        return 0
    try:
        return float(v) if v and float(v) > 0 else SLOT_SAVE_DAYS_DEFAULT
    except ValueError:
        return SLOT_SAVE_DAYS_DEFAULT


def prune_old_slot_saves(slotdir, keep_tag, days=None, now=None, emit=None):
    """LAUNCHER-1429 #13 (owner 2026-12-12 "Auto-delete after 30 days"): deletes saved conversations (<tag>-sN.bin, .new.bin) of OTHER model tags whose file time is
    older than `days`, one line per file (name, size, age) and a total. Never touches `keep_tag`'s files; only plain files directly inside `slotdir`; a file
    that is a symlink, or whose real path is outside the real slot folder, is refused (named, not deleted). Returns (files deleted, bytes freed)."""
    days = slot_save_days() if days is None else days
    emit = emit or (lambda m: say(m, err=True))
    if not days or not slotdir:
        return 0, 0
    now = time.time() if now is None else now
    try:
        root = os.path.realpath(slotdir)
        names = sorted(os.listdir(root))
    except OSError:
        return 0, 0
    cur = re.compile(re.escape(keep_tag) + r"-s\d+(\.new)?\.bin")
    n = freed = 0
    for name in names:
        if not re.search(r"-s\d+(\.new)?\.bin$", name) or cur.fullmatch(name):
            continue
        f = os.path.join(root, name)
        try:
            if os.path.islink(f) or not os.path.isfile(f) or os.path.dirname(os.path.realpath(f)) != root:
                emit(f"njae: slot saves: {name} is a link or not a plain file in {root}: left alone")
                continue
            age = now - os.path.getmtime(f)
            if age <= days * 86400:
                continue
            size = os.path.getsize(f)
            os.unlink(f)
        except OSError:
            continue
        n += 1; freed += size
        emit(f"njae: slot saves: deleted {name} ({size / 2**20:.0f} MiB, {age / 86400:.0f} days old; another model or other context / KV settings, older than {days:g} days)")
    if n:
        emit(f"njae: slot saves: deleted {n} file(s), {freed / 2**20:.0f} MiB in total (--exact or NJAE_SLOT_SAVE_DAYS=0 turns this off)")
    return n, freed


def warm_keeper(port, api_key, slotdir, tag, poll=10, idle_polls=2, min_tokens=2048, keep=2, tag_fn=None, on_tag=None):
    """Ideas I29 / I34: at start, restore the saved conversations (one file per slot, at most `keep`, longest first) into the slots they came from; afterwards
    save every idle slot of min_tokens or more (with its context checkpoints) once it has been unchanged for warm_save_wait() seconds (N27: longer for
    big files and for small changes). Each agent keeps
    its own slot (llama-server picks the slot whose prompt matches best), so Hermes and OpenCode both start warm after a restart. Saves go to a
    temporary name first, so a stop during a save never leaves a broken file. When the shared KV pool fills, llama-server clears idle slots itself."""
    # idea S09 (MOE_CACHE_WARM_KEEP=N, default 2): restore only the N longest saved conversations at start (0 = none), not the two largest states every time
    kv = os.environ.get("MOE_CACHE_WARM_KEEP", "")
    keep = int(kv) if kv.isdigit() else keep
    url = f"http://127.0.0.1:{port}"
    for _ in range(3600):
        if healthy(port, api_key):
            break
        time.sleep(1)
    else:
        return
    start_check_wait()          # ENGINE-1617 N1: the start check uses a slot; a restore must not race it
    if tag_fn:                  # LAUNCHER-1985: the server is up, so any KV retry is over: the name of the command that really runs
        new_tag = tag_fn()
        if not new_tag:          # LAUNCHER-2025: the model file cannot be identified now, or is not the one the launch named: the first name may carry other KV types or other weights
            say("njae: warm sessions are off for this run: the model file changed or cannot be read since the start, so no saved state is restored or saved under a name that may not match", err=True)
            return
        if new_tag != tag and on_tag:
            on_tag(new_tag)     # the cleanup of old saves with the final name (it ran at launch with the first one)
        tag = new_tag
    clean_stale_saves(slotdir, tag)
    saved_tokens = {}           # slot -> token count of its file on disk (N27)
    bytes_per_token = None      # from the last save or restore (file size / tokens); sets the waits of warm_save_wait()
    files = [f for f in glob.glob(os.path.join(glob.escape(slotdir), tag + "-s*.bin")) if re.search(r"-s(\d+)\.bin$", f) and not f.endswith(".new.bin")]
    for f in sorted(files, key=os.path.getsize, reverse=True)[:keep]:
        to = int(re.search(r"-s(\d+)\.bin$", f).group(1))      # back into the slot it came from, so later saves replace this file
        t0 = time.time()
        st, body = http(f"{url}/slots/{to}?action=restore", {"filename": os.path.basename(f)}, api_key, timeout=600)
        try:
            n = json.loads(body).get("n_restored") if st == 200 else None
        except ValueError:
            n = None
        if n:
            saved_tokens[to] = n     # the file on disk holds n tokens: the slot's next save is judged against it (N27)
            bytes_per_token = os.path.getsize(f) / n
        say(f"njae: warm session: restored a saved agent conversation ({n} tokens) into slot {to} in {time.time() - t0:.1f} s" if st == 200
            else f"njae: warm session: could not restore {os.path.basename(f)} (HTTP {st}): {body[:160]}", err=True)
    saved, seen, tries = {}, {}, {}
    while True:
        time.sleep(poll)
        st, body = http(f"{url}/slots", api_key=api_key)
        if st != 200:
            if st == 0 and not healthy(port, api_key):
                return       # the server is gone
            continue
        try:
            slots = json.loads(body)
        except ValueError:
            continue
        if any(x.get("is_processing") for x in slots):
            seen.clear()
            continue
        for x in slots:
            if (x.get("n_prompt_tokens") or 0) < min_tokens:
                continue
            sid = x["id"]
            key = (x.get("id_task"), x.get("n_prompt_tokens"))
            # Codex #38: track only the current state per slot (bounded O(n_slots), never grows with history)
            prev_key, prev_n = seen.get(sid, (None, 0))
            n_idle = (prev_n + 1) if prev_key == key else 1
            seen[sid] = (key, n_idle)
            if saved.get(sid) == key:
                continue
            wait = warm_save_wait(x["n_prompt_tokens"], saved_tokens.get(sid), bytes_per_token, poll, idle_polls)
            if n_idle * poll < wait:
                continue
            fname, tmp = f"{tag}-s{sid}.bin", f"{tag}-s{sid}.new.bin"
            t0 = time.time()
            st, body = http(f"{url}/slots/{sid}?action=save", {"filename": tmp}, api_key, timeout=600)
            tr_key, tr_n = tries.get(sid, (None, 0))
            tr_n = (tr_n + 1) if tr_key == key else 1
            tries[sid] = (key, tr_n)
            if tr_n >= 3:
                saved[sid] = key       # three failures for the same state: stop trying until the conversation changes
            if st != 200:
                say(f"njae: warm session: save failed (HTTP {st}): {body[:160]}", err=True)
                continue
            try:
                os.replace(os.path.join(slotdir, tmp), os.path.join(slotdir, fname))
                saved[sid] = key       # only a save that really landed counts (a failed one is tried again at the next idle moment)
                saved_tokens[sid] = x["n_prompt_tokens"]
                bytes_per_token = os.path.getsize(os.path.join(slotdir, fname)) / x["n_prompt_tokens"]
                say(f"njae: warm session: saved slot {sid} ({x.get('n_prompt_tokens')} tokens, "
                    f"{os.path.getsize(os.path.join(slotdir, fname)) / 1e6:.0f} MB) in {time.time() - t0:.1f} s", err=True)
            except OSError as e:
                say(f"njae: warm session: save failed ({e})", err=True)


def server_info(url, api_key=None):
    """(model name, context) of a running llama-server, from /v1/models and /props; (None, None) when it cannot be reached."""
    st, body = http(url.rstrip("/") + "/v1/models", api_key=api_key)
    if st != 200:
        return None, None
    try:
        name = json.loads(body)["data"][0]["id"]
    except (ValueError, KeyError, IndexError):
        name = None
    ctx = None
    st, body = http(url.rstrip("/") + "/props", api_key=api_key)
    if st == 200:
        try:
            ctx = int(json.loads(body)["default_generation_settings"]["n_ctx"])
        except (ValueError, KeyError, TypeError):
            pass
    return name, ctx


def server_thinks(url, api_key=None):
    """LAUNCHER-1464 (trap 15): True when the running server's chat template can think (Qwen's enable_thinking switch or a <think> block), so an agent
    config does not tell the client the model never reasons. None when /props cannot be read."""
    st, body = http(url.rstrip("/") + "/props", api_key=api_key)
    if st != 200:
        return None
    try:
        t = json.loads(body).get("chat_template") or ""
    except ValueError:
        return None
    return "enable_thinking" in t or "<think>" in t


def server_models(url, api_key=None):
    """Every model id /v1/models lists (one for llama-server; all of them for an on-demand endpoint with several models)."""
    st, body = http(url.rstrip("/") + "/v1/models", api_key=api_key)
    try:
        return [m["id"] for m in json.loads(body)["data"]] if st == 200 else []
    except (ValueError, KeyError, TypeError):
        return []


def default_agent_url():
    """The agents' URL: the on-demand endpoint's port when one is set up (njae on-demand), else the launcher's default 8080."""
    try:
        c = json.load(open(os.path.join(CACHE_DIR, "on-demand.json"), encoding="utf-8"))
        port = c.get("port", 8080) if isinstance(c.get("model"), str) and c.get("model") else 8080       # a file without a model is no choice: the listener does not run on it
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:       # the rule of the on-demand choice cleaner: a port it would drop is 8080 here too
            port = 8080
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        port = 8080
    return f"http://127.0.0.1:{port}"


def pick_cmd(argv):
    from moe_cache_pick import pick      # bin/moe_cache_pick.py
    return pick(argv)


def on_demand_cmd(argv):
    from moe_cache_on_demand import on_demand      # bin/moe_cache_on_demand.py
    return on_demand(argv)
