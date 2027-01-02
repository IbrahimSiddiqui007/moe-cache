# mcinc_loads: part of bin/moe_cache.py (measured loads and -ub checks; CLEANUP-1697 P5), run into its globals
def measured_loads(a, ls, model, ctx, kv_q8, machine, plugin, mtp, ub_asked=None, free_source=None, draft_ub=None, fa=None, fit_probe=True):
    """What the last real loads of this model on this machine and llama.cpp build measured (planner/load_record.py), in the form gguf_plan.tune takes. Nothing measured
    (the record is off with NJAE_LOAD_RECORD=0, --vram was given, the GPU is unknown, nothing recorded): no sizes, and LAUNCHER-1480 (R22) "miss" says why; "miss_by_ub"
    says it per micro-batch that found no buffers (a plan at -ub 4096 with a record only at 2048 names it), "miss_weights" for the weights."""
    if not load_record_on():
        return {"miss": "the load record is off (NJAE_LOAD_RECORD=0): recorded loads are neither stored nor used"}
    if getattr(a, "vram_user", a.vram):
        return {"miss": "your --vram: the plan does not use recorded loads (they were measured against the card's own free memory, not a figure you set)"}
    try:
        planner_path()
        import load_record as lr
        if not os.path.isfile(lr.store_path(CACHE_DIR)):
            return {"miss": lr.NO_LOAD_YET, "miss_weights": lr.NO_LOAD_YET}       # nothing recorded yet on this machine: no GPU name asked for
        gid = (machine.gpu_identity() if hasattr(machine, "gpu_identity") else "") or getattr(a, "plan_gpu_ident", "")
        build, mid = lr.build_id(ls), lr.model_id(model)
        if not (gid and build and mid):
            why = ("the GPU (no name and driver could be read)" if not gid else "the llama.cpp build (its server program was not found)" if not build else "the model file")
            return {"miss": f"{why} could not be identified, so no recorded load can be matched"}
        engine = "plugin" if plugin else "stock"
        base_tag = llama_base_tag(ls)
        out, bufs = {}, {}
        # LAUNCHER-1303: also the looped-model rule's small micro-batches (LOOP_UBS, 128 is what runs): a load recorded at -ub 128 was never looked up, so the plan
        # kept the table's compute buffer and the PC placed 5 CPU layers with 2.5 GB free after a recorded load
        ubs = sorted({512, 1024, 2048, 4096} | set(LOOP_UBS) | ({int(ub_asked)} if (ub_asked or "").isdigit() else set()))
        fp_ = None if (getattr(a, "exact", False) or not fit_probe) else fit_probe_for(ls, model, ctx, kv_q8, fa, device=fit_device_for(a), pin=None, budget=fit_budget_for(a))          # LAUNCHER-1592 B': only a donor of another build runs it (lookup calls it then); one ~10 s budget for the whole start
        for u in ubs:
            m = lr.lookup(CACHE_DIR, gid, build, mid, ctx, u, kv_q8, engine, mtp, free_source, draft_ub=draft_ub if mtp else None, base=base_tag, fa=fa, patches=llama_patch_codes(ls),
                          fit_now=(lambda u=u, fp_=fp_: fp_(u)) if fp_ else None)          # the draft micro-batch the command gives it (None: it runs at the target's -ub, and a record at a smaller one is not used)
            for k in ("non_expert_mib", "gap_mib", "gap_mib_at", "gap_mib_how", "draft_mib"):
                if k in m:
                    out[k] = m[k]
            if "draft_mib" in m:
                out.setdefault("drafts", {})[u] = m["draft_mib"]       # LAUNCHER-813: a draft measured at one -ub is used only at that -ub
                if "draft_shared_compute_mib" in m:
                    out.setdefault("drafts_shared_compute", {})[u] = m["draft_shared_compute_mib"]       # LAUNCHER-1635: the draft's own compute if the plan turns the sharing off
            b = {k: m[k] for k in ("compute_mib", "context_mib", "compute_mib_at", "buffer_loads", "buffer_engine", "buffer_gap", "buffer_forecast", "buffer_legacy") if k in m}
            if b.get("buffer_forecast") and getattr(a, "floor_twin", False):
                # LAUNCHER-1784: the floor's stock twin is a bound to compare against, not a load: a margin that errs high would let our plan keep MORE CPU layers
                # (a lenient floor), so the twin plans with the other engine's raw figure. Under-counting stock's buffer puts the twin's placement on the GPU-heavy
                # side, which makes the floor STRICTER: the safe side for never-slower (main 12-26). A real --stock start keeps the margin (it must not spill)
                b["compute_mib"] = b["buffer_forecast"]["raw_mib"]
                b["buffer_forecast"] = dict(b["buffer_forecast"], margin_mib=0.0, twin=True)     # LAUNCHER-1688: the plan row says when, over how many loads, whose
            if b and m.get("compute_from"):
                b["from_build"] = m["compute_from"]           # LAUNCHER-1521: the compute buffer is another build's (same base tag) plus a margin
            if b and m.get("compute_from_kv"):
                b["from_kv"] = m["compute_from_kv"]           # LAUNCHER-1676: the compute buffer is another KV type's load plus a margin
            if b:
                bufs[u] = b
        if bufs:
            out["buffers"] = bufs
        if getattr(a, "floor_twin", False):
            out["twin"] = True            # LAUNCHER-1784: a figure scaled from another -ub takes no margin in the floor's twin (it errs strict there)
        missing = [u for u in ubs if not bufs.get(u, {}).get("compute_mib")]
        if missing or "non_expert_mib" not in out:
            # LAUNCHER-1480 (R22): a part with no record says why: which stored load of this model was skipped and for what (the plan rows gpu_* print it)
            why = lr.explain_miss(CACHE_DIR, gid, build, mid, ctx, ubs, kv_q8, mtp, base=base_tag, engine=engine, fa=fa)
            if not bufs and why.get("buffers"):
                out["miss"] = why["buffers"]
            if missing:
                out["miss_by_ub"] = {u: t for u, t in (why.get("buffers_by_ub") or {}).items() if u in missing}
            if "non_expert_mib" not in out and why.get("weights"):
                out["miss_weights"] = why["weights"]
        return out
    except Exception as e:
        return {"miss": f"the load records could not be read ({type(e).__name__}: {e})"}


def lan_stage(a, extra):
    """SERVER-016, stage "network address": --lan serves the home network (the server listens on all interfaces because the launcher and the page reach it through
    127.0.0.1; the address told to the user is the PC's private one), and any explicit --host is checked: a public address is refused without --allow-public. The
    address rules live in bin/moe_cache_lan.py. extra gets "--host 0.0.0.0" for --lan. Returns the address to tell the user (None without --lan)."""
    lan_addr = None
    if a.lan or bind_host(extra):
        import moe_cache_lan as lan
        addrs = lan.local_addresses()
        if a.lan:
            if arg_after(extra, "--host"):
                raise SystemExit("--lan chooses the address itself: remove --host (or name the address with --lan-address ADDR)")
            lan_addr, err = lan.pick_address(addrs, a.lan_address)
            if err:
                raise SystemExit("--lan: " + err)
            extra += ["--host", "0.0.0.0"]
        err = lan.check_bind(bind_host(extra), addrs, a.allow_public) if bind_host(extra) else None
        if err:
            raise SystemExit(bind_host_source(extra) + ": " + err if not a.lan else "--lan: " + err)
    return lan_addr


DRY_RUN_KEY = "(made at start)"      # LAUNCHER-2064: a dry run's stand-in for a key not made yet (the plan shows LLAMA_API_KEY hidden; nothing starts with it)


def api_key_stage(a, extra, lan_addr=None, dry=False):
    """ENGINE-029, stage "API key": a key given on our command line or after `--` goes to llama-server through the environment (LLAMA_API_KEY), never its argument list; agent mode, --project, --lan and any other non-loopback --host always get the stable per-user key; plain chat servers get none, but a CORS allow-list. Returns (api_key or None, the environment settings for it)."""
    api_key = take_api_key_from_args(extra) or a.api_key
    import moe_cache_lan as lan
    host_open = bool(bind_host(extra)) and not lan.is_loopback_host(bind_host(extra))        # ANY non-loopback bind gets a key, --lan or not
    if not api_key and (a.agent or a.project or a.lan or host_open):
        api_key = (stored_key() or DRY_RUN_KEY) if dry else stored_key(create=True)      # LAUNCHER-2064 (rule 8): a dry run (--dry-run, --plan-json) writes no key file
        later = " when the server starts (a dry run writes no file)" if api_key == DRY_RUN_KEY else ""
        say(f"njae: this server needs an API key ({'--lan: other computers can reach it' if a.lan else bind_host_source(extra) + ' ' + bind_host(extra) + ': other computers can reach it' if host_open else 'agent mode / projects keep conversations on disk'}); it is {'made and ' if later else ''}stored in {KEY_FILE}{later} "
            "(`python3 bin/moe_cache.py key` prints it; `connect hermes|opencode --write` puts it into the agent's config)")
    if a.lan:
        for line in lan.risk_lines(f"http://{lan_addr}:{a.port}", KEY_FILE if api_key == stored_key() else None):      # critic N1: a dry run's stand-in key is not stored; the line above says it is made at start
            say(line)
    key_env = [("LLAMA_API_KEY", api_key)] if api_key else []
    if "--cors-origins" not in extra and "LLAMA_ARG_CORS_ORIGINS" not in os.environ:
        # llama-server answers any website's cross-origin request by default (it echoes the Origin back); `localhost` allows only local pages (b12207) or, since
        # llama.cpp b12651, only the same origin (the built-in page; a browser app on another local port such as :3000 gets 403 unless the user passes --cors-origins http://localhost:3000).
        # Passed as the environment variable so a llama-server without the flag just ignores it
        key_env.append(("LLAMA_ARG_CORS_ORIGINS", "localhost"))
        # LAUNCHER-1464 (trap 14): said, not silent
        say("njae: browser access: only pages from this machine's own server may call the API (LLAMA_ARG_CORS_ORIGINS=localhost); a web app on "
            "another origin gets HTTP 403: pass -- --cors-origins http://localhost:3000 (its address) to allow it")
    return api_key, key_env


def agent_stage(a, extra, model):
    """ENGINE-029, stage "agent flags": --jinja, recurrent checkpoints, slot similarity, the alias and (without --no-warm / --project) the folder for saved conversations. extra grows in place. Returns (alias or None, slot folder or None)."""
    alias = None
    slotdir = None
    if a.agent:
        if not any(x in ("--jinja", "--no-jinja") for x in extra):
            extra.append("--jinja")         # the default in current llama.cpp; explicit for older builds (tool calls need the model's own template)
        if arg_after(extra, "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints") is None:
            # models with recurrent layers keep a copy of that state per checkpoint in host RAM (about 60 MiB on Qwen3.6-35B), outside the cache's budget
            # idea S03 (MOE_CACHE_CKPT=N, default 8): how many recurrent checkpoints each conversation keeps; more cost host RAM, fewer cost reprocessing
            # LAUNCHER-1848: a numeric MOE_CACHE_CKPT already reached extra in deep_ckpt_stage (every mode), so this branch only runs without it (or non-numeric)
            ck = os.environ.get("MOE_CACHE_CKPT", "8")
            extra += ["--ctx-checkpoints", ck if ck.isdigit() else "8"]
            if not os.environ.get("MOE_CACHE_CKPT", "").isdigit():
                say("njae: context checkpoints: 8 per conversation (our default from tests on our test PC, not measured on this machine; NJAE_CKPT=N or -- --ctx-checkpoints N changes it)")
        # idea S02 (MOE_CACHE_SLOT_SIMILARITY=0..1, default unset = the server's own): a request takes a busy conversation's slot only if its prompt is at least
        # this similar to what the slot holds, so a short request from another agent goes to a free slot instead of displacing a long conversation
        sps = os.environ.get("MOE_CACHE_SLOT_SIMILARITY")
        if sps and arg_after(extra, "-sps", "--slot-prompt-similarity") is None:
            try:
                if 0.0 <= float(sps) <= 1.0:
                    extra += ["--slot-prompt-similarity", sps]
            except ValueError:
                pass
        alias = arg_after(extra, "-a", "--alias")
        if alias is None:
            alias = default_alias(model)
            extra += ["--alias", alias]
        if not a.no_warm and not a.project:
            if arg_after(extra, "--slot-save-path") is None:
                slotdir = os.path.join(CACHE_DIR, "slots", "agent"); os.makedirs(slotdir, exist_ok=True)
                extra += ["--slot-save-path", slotdir]
                SLOT_DIR_OURS[0] = slotdir          # LAUNCHER-1429 #13: only this folder, the one the launcher chose, is ever pruned
            else:
                slotdir = arg_after(extra, "--slot-save-path")
                SLOT_DIR_OURS[0] = None
    return alias, slotdir


def commit_check_on(a, machine):
    """LAUNCHER-991: the whole-server commit estimate (commit_stage) is active: Windows, and neither --no-commit-check nor NJAE_COMMIT_CHECK=0. It then owns the
    prompt-cache shrink too (the older commit_plan rule stays for --no-commit-check)."""
    return bool(machine.windows and not a.no_commit_check and os.environ.get("MOE_CACHE_COMMIT_CHECK") != "0")


_GPU_PROC = [0.0, "", None]       # time, text, the reader that gave it (LAUNCHER-1725, critic F3: kept with the text, not read from the module's last-reader global)
GPU_PROC_TTL_S = 15.0       # the control page plans every model of its list: one PowerShell read serves them all (a plan only describes; a start a few seconds later sees the same desktop)


def win_gpu_process_text():
    """LAUNCHER-1133: every process's dedicated GPU memory now (Windows counters, one PowerShell read, kept GPU_PROC_TTL_S seconds); '' when it fails (not kept). Its own function so the
    recorded launch-plan tests can replace it."""
    now = time.monotonic()
    if _GPU_PROC[1] and now - _GPU_PROC[0] < GPU_PROC_TTL_S:
        return _GPU_PROC[1]
    planner_path()
    from gguf_plan import counters_text
    text = counters_text()
    if text:
        try:
            import win_counters as wc_
            src = wc_.LAST_SOURCE[0]
        except Exception:
            src = None
        _GPU_PROC[:] = [now, text, src]
    return text


REAL_ROOM = {}        # LAUNCHER-1131: {"device": GPU name, "room_mib": pre-load room} while the planner plans against the room the card really gives; the watcher of _run_child learns for it


DENSE_COMPUTE_BASE_GIB, DENSE_COMPUTE_PER_512_GIB = 0.20, 0.15      # the table's compute buffer of a dense plan (planner/commit_guard.py): 0.20 GiB at -ub 512, +0.15 GiB per further 512


def measured_kv_applies(model, ctx, rung, m, ub, swa_full, n_seq=4):
    """critic b16e4ae9 (SWA): a stored load's KV figure holds for this plan only when the sliding-window cache would have the same size: a model with window layers sizes
    them by -ub and --swa-full, so a load at another -ub or another --swa-full mode is not used (the formula sizes the plan instead). Models without window layers: always."""
    try:
        import gguf_plan as gp_
        kvq = gp_.kv_type_of(*rung)[0]
        if "swa_full" not in m:
            return False             # a record that does not say its window mode
        # this plan's slots against the record's (critic c355c01f: a one-slot load approved a four-slot plan)
        now = gp_.kv_bytes(model, int(ctx), kvq, n_seq=int(n_seq), ub=ub, swa_full=swa_full)
        then = gp_.kv_bytes(model, int(ctx), kvq, n_seq=int(m.get("np") or 1), ub=int(m.get("ub") or 512), swa_full=bool(m["swa_full"]))
        return now is not None and now == then          # an unknown size never matches (critic bf6c89db low: None == None was a match)
    except Exception:            # sizes not computable: only an exact match of the plan counts
        return ("swa_full" in m and bool(m["swa_full"]) == bool(swa_full) and int(m.get("np") or 1) == int(n_seq) and int(m.get("ub") or 512) == int(ub))


def measured_need(model, ctx, rung, ub=512, swa_full=False, n_seq=4, spec_gib_per_slot=0.0):
    """LAUNCHER-1131 (every load is a measurement): GiB an earlier load of this model at this context with this KV type needed on the GPU (llama-server's own buffer lines), or None. Only on the
    Windows AMD / Intel path that knows the GPU (REAL_ROOM); never raises."""
    try:
        dev = REAL_ROOM.get("device")
        if not dev:
            return None
        path_first(os.path.join(HERE, "planner"))      # LAUNCHER-1906
        from real_room import measure_load, measured_need_gib, enabled
        if not enabled():
            return None
        m = measure_load(CACHE_DIR, model, ctx, rung[0], rung[1], dev, exe=REAL_ROOM.get("ls"))
        ub = int(ub or 512)
        if m and not measured_kv_applies(model, ctx, rung, m, ub, swa_full, n_seq):
            return None           # critic F1: the stored compute buffer belongs to the -ub it was measured with; another -ub takes the table's figure for THIS -ub
        if not m:
            return None
        v = measured_need_gib(m, ub, DENSE_COMPUTE_BASE_GIB + DENSE_COMPUTE_PER_512_GIB * max(0, ub - 512) / 512)[0]
        # DECODE-1612 (critic H1): a stored load that ran WITHOUT n-gram drafting does not hold the flag's output buffers: they are added on top (per slot of THIS plan); one that ran with it already holds them
        return v + (float(spec_gib_per_slot or 0.0) * max(1, int(n_seq or 1)) if not m.get("spec") else 0.0)
    except Exception:
        return None


def _demand_plan_config(a, extra):
    """The plan shape a demand record belongs to (planner/real_room.py demand_config): the model file's name, the context, the KV types and the -ub the plan
    ASKS for (the user's own flags, else our defaults), read at the room stage, before the tuner moves anything: the start that learns and the start that
    reuses must build the same tuple, so the launcher stashes it in REAL_ROOM and the load-time detection passes it to demand_learn instead of reading the
    final command line (the tuner may trim -ub after the room, and the launcher's own trims follow the room, which is what is being learned). None when this
    plan's shape is not known (no model: a test's bare namespace, a stage that plans without one)."""
    try:
        model = getattr(a, "model", None)
        if not model:
            return None
        ctx = getattr(a, "ctx", None) or (65536 if getattr(a, "agent", False) else 8192)      # the same default the plan runs with
        # the plan's own pick as far as it is known before the room: --fast / --approx safe ask for the 8-bit KV; a step-down forced by the room is not known yet
        kv_default = "q8_0" if (getattr(a, "fast", None) or getattr(a, "approx_kv", False)) else "f16"
        ctk = arg_after(extra or [], "-ctk", "--cache-type-k") or os.environ.get("LLAMA_ARG_CACHE_TYPE_K") or kv_default
        ctv = arg_after(extra or [], "-ctv", "--cache-type-v") or os.environ.get("LLAMA_ARG_CACHE_TYPE_V") or kv_default
        ub = getattr(a, "plan_ub", None) or (int(a.ub) if str(getattr(a, "ub", "")).isdigit() else 512)      # the user's -ub, else llama.cpp's own default
        from real_room import demand_config
        return demand_config(model, ctx, ctk, ctv, ub)
    except Exception:
        return None


def room_by_driver(total, driver, others):
    """LAUNCHER-1649 (rule 8): llama-server's free figure minus the part of the other programs' use it does not already count, in MiB.
    The old rule took the others off only when the figure was at or above the card's size minus the others, and took the figure whole just under
    that line: a 16304 MiB card with 15000 free gave 14.36 GiB of room at 1300 MiB of desktop use and 13.08 GiB at 1304 MiB. At or above the line
    the answer stays as before (all of the others' use comes off: on our test PC the RX 9070 XT's figure did not count the desktop, 15770 of
    16304 MiB free with about 1.3 GiB held). At or under the card's size minus twice the others the figure is taken as it is, as before. In
    between, the part that comes off grows with the figure, so the room there is the card's size minus twice the others: the narrowest band that
    keeps the room smooth, never rising when the others' use rises and never falling when the figure rises. Inside the band it is the careful
    side (critic N2's 12000 free with 2400 held: 11504 MiB, not 12000)."""
    total, driver, others = float(total), float(driver), max(0.0, float(others))
    part = min(others, max(0.0, driver - (total - 2.0 * others)))
    return driver - part


def real_room_stage(a, g, machine, extra=None):
    """LAUNCHER-1133 (Windows AMD / Intel, --vram not given; build's LAUNCHER-1131 WIP, pre-load half only): llama-server's free figure is the Vulkan budget; with the desktop on the card the
    process keeps only its dedicated share and the rest is paged silently (PC 2026-11-11, RX 9070 XT: 15.4 GiB "free", 13.1-13.5 GiB kept; q8_0 KV at 64k ran 18.5 tok/s against 27.8 with q4_0).
    Sets a.room_gib = the card's size minus the other programs' dedicated use minus a reserve when that is smaller than the driver's figure (the dense fit plans against it) and a.room_used_gib
    (what the desk reserve counts as used). A learned ceiling of an earlier paging start, and the demand bracket of an earlier start of THIS plan shape (LAUNCHER-1839 part 2, planner/real_room.py
    demand_room), can lower it further, each with its own start line. The counters unreadable: the driver's figure as before, said in one line. Never raises."""
    try:
        planner_path()
        from gguf_plan import others_dedicated_mib, pid_dedicated_mib, real_room_mib, ROOM_RESERVE_MIB
        from real_room import _age_text
        from real_room import room_ceiling_info, room_forget, enabled, NEAR_ROOM_MIB, OTHERS_MOVED_MIB, others_moved, const_label, demand_room
        total, driver = float(g[3]), float(g[2])
        REAL_ROOM.clear(); REAL_ROOM["device"] = g[1]
        REAL_ROOM["gpu_dev"] = g[0]          # the device id llama-server is placed on (Vulkan1 ...): the demand check counts only its buffers, not an iGPU's
        REAL_ROOM["driver_mib"] = driver    # LAUNCHER-1685 F3c: llama-server's free figure at start (a fixed budget on Windows AMD: 15419 MiB at others 2665 and at 1191, PC 12-31)
        REAL_ROOM["total_mib"] = total      # LAUNCHER-1744 critic F1: the spill watch's full test (dedicated + others near the card's size)
        text = machine.gpu_process_text()
        # ENGINE-1876 (review item 11): the card's adapter LUID, resolved once: the other programs' use here, the spill watch and the paging watch read only its counters
        # (before, the others came from the busiest adapter and the server's own use was summed over all of them, against this one card's room)
        from vram_watch import resolve_luid
        try:
            adapters = machine.dxgi_adapters() if hasattr(machine, "dxgi_adapters") else []
        except Exception:
            adapters = []
        luid, luid_how, luid_amb = resolve_luid(g[1], total, adapters, text)
        REAL_ROOM["luid"] = luid
        if luid_amb:
            say(f"njae: GPU room: which Windows adapter is {g[1]} could not be told ({luid_how}): the GPU counters may mix several cards, so nothing is learned for it on this start")
        others = others_dedicated_mib(text, luid=luid)
        # LAUNCHER-1861 (b): a llama-server stopped seconds ago (a stop of this launcher, whose job object kills it asynchronously, or one someone else ended)
        # can still be tearing down on Windows and still hold most of the card: the one read above counts it among the other programs and the plan puts every
        # expert layer on the CPU (the owner's PC, RX 9070 XT 16 GB: about 11 GiB still held seconds after the stop, 2 GiB of room planned, prompts about 3x
        # slower). While a llama-server that is not this launcher's own holds more than 256 MiB of this card, re-read the counters every second and plan with
        # the last reading. The wait goes on only while the held memory FALLS: after 3 re-reads whose figure did not fall by at least 64 MiB (the oldest of the
        # last 3 reads against the newest) the server counts as the other programs' use, as today -- a live second server (a user running two models), whether
        # steady or still loading and growing its KV cache, would otherwise make every start wait the full limit. A plan that starts no server (--dry-run,
        # --plan-json; the control page's describe and plan calls plan with --plan-json) skips the wait entirely: no start of ours is about to claim the card
        # (the counters are still read once, as before). Linux, macOS, no counters, MOE_CACHE_ROOM_SETTLE_S=0, no other llama-server on the card or any error:
        # exactly as before (no wait, no line).
        settle_still = None       # (pids, held MiB) when the limit ran out with a server still holding the card; its line names the room the plan uses, so it is said where the room is settled below
        first_others, first_text = others, text
        try:
            if others is not None and (machine.windows if hasattr(machine, "windows") else WINDOWS) and ROOM_SETTLE_S > 0 \
                    and not (getattr(a, "dry_run", False) or getattr(a, "plan_json", False)):
                try:
                    out_pids = [q for q, _b in other_llama_servers()]
                except Exception:
                    out_pids = []
                by_pid = pid_dedicated_mib(text, luid=luid)
                wait_pids = sorted(q for q in out_pids if (by_pid.get(q) or 0.0) > 256.0)
                live, pids = wait_pids, ", ".join(str(q) for q in wait_pids)
                if wait_pids:
                    t_settle, hist = time.monotonic(), []
                    while True:
                        if time.monotonic() - t_settle >= ROOM_SETTLE_S:
                            settle_still = (", ".join(str(q) for q in live), sum((by_pid.get(q) or 0.0) for q in live))
                            break
                        time.sleep(1)
                        _GPU_PROC[0] = 0.0       # the read is kept GPU_PROC_TTL_S s for the page's rapid re-plans: a settle re-read must see the card now, not that cache
                        text = machine.gpu_process_text()
                        try:
                            out_pids = [q for q, _b in other_llama_servers()]
                        except Exception:
                            out_pids = []
                        by_pid = pid_dedicated_mib(text, luid=luid)
                        others = others_dedicated_mib(text, luid=luid)
                        live = sorted(q for q in out_pids if (by_pid.get(q) or 0.0) > 256.0)
                        hist = (hist + [others])[-3:]
                        if not live:
                            waited = time.monotonic() - t_settle
                            if waited >= 1:
                                say(f"njae: GPU room: waited {waited:.0f} s for a stopping llama-server (pid {pids}) to free "
                                    f"{max(0.0, first_others - (others if others is not None else 0.0)) / 1024:.1f} GiB of the card")
                            break
                        if len(hist) >= 3 and all(h is not None for h in hist) and hist[0] - hist[-1] < 64.0:
                            # not falling by 64 MiB over the last 3 re-reads: a live server (steady or growing), not one giving the card back
                            waited = time.monotonic() - t_settle
                            if waited >= 1:
                                say(f"njae: GPU room: another llama-server (pid {pids}) holds {sum((by_pid.get(q) or 0.0) for q in live) / 1024:.1f} GiB of "
                                    f"this card: planning with what is left")
                            break
        except Exception:
            others, text, settle_still = first_others, first_text, None      # never raises: any error falls back to the first reading
        how = {"native": ", Windows counters read natively", "PowerShell": ", Windows counters read through PowerShell"}.get((_GPU_PROC[2:] or [None])[0], "")     # LAUNCHER-1725 (R19): which reader gave the text this plan used
        learn = enabled() and not luid_amb                 # MOE_CACHE_LEARN_ROOM=0: no learned ceiling, no stored measurements (the pre-load room below stays); an adapter that cannot be told apart: neither
        if not learn:
            REAL_ROOM.pop("device")
        if learn:
            REAL_ROOM["demand_config"] = _demand_plan_config(a, extra)     # the plan shape a demand record belongs to; None when it is not known: nothing is learned or reused for it
            try:          # LAUNCHER-1839 part 3 r2: a dense model learns how many of its last layers get their FFN weights in RAM (planner/real_room.py dense_k)
                from gguf_plan import model_layout, ffn_layers
                from real_room import dense_k
                lay = model_layout(a.model) if getattr(a, "model", None) else None
                fl = ffn_layers(a.model) if lay and not lay.get("expert_bytes_per_layer") else None      # model_layout's n_layers counts expert layers only (0 on a dense model)
                main = sorted((b for b in fl[0] if b < fl[1] - fl[2]), reverse=True) if fl else []
                if main and REAL_ROOM.get("demand_config"):
                    REAL_ROOM["dense_learn"] = True        # a dense model on this path: command_stage sets REAL_ROOM["dense_k"] to the count that really runs (critic a56dc14c F1)
                    got = dense_k(CACHE_DIR, g[1], REAL_ROOM["demand_config"], n_layers=len(main),
                                  layers_mib=[fl[0][b] / 1048576 for b in main])
                    if got:
                        a.dense_ffn_k, a.dense_ffn_line = got        # applied (and said) only where the command really gets the -ot (bin/moe_cache.py command_stage)
            except Exception:
                pass
        ci = room_ceiling_info(CACHE_DIR, g[1]) if learn else None
        ceil_ = ci[0] if ci else None                      # LAUNCHER-1131: what an earlier start of this GPU kept in dedicated memory when it paged
        if ceil_ and others is not None:
            by_card0 = total - others
            pre = real_room_mib(min(by_card0, room_by_driver(total, driver, others)), 0.0)      # the same room as below (critic N1-N3)
            mv = others_moved(CACHE_DIR, g[1], others)     # LAUNCHER-1154: the other programs' use moved since the ceiling was stored: measure again, do not wait for 30 days
            if mv:
                room_forget(CACHE_DIR, g[1])
                say(f"njae: GPU room: the other programs held {mv[0] / 1024:.1f} GiB of the card when the {ceil_ / 1024:.1f} GiB ceiling was learned ({_age_text(ci[1])} ago), they hold {mv[1] / 1024:.1f} GiB now (a move of more than {OTHERS_MOVED_MIB} MiB: "
                    f"{const_label('OTHERS_MOVED_MIB')}): that ceiling is dropped and the room is measured again (NJAE_LEARN_ROOM=0 turns the learning off)")
                ceil_ = None
            elif pre and pre > ceil_ + NEAR_ROOM_MIB:      # critic F2: the desktop gave the room back (the counters show it now): do not plan against the stale ceiling, and forget it
                room_forget(CACHE_DIR, g[1])
                say(f"njae: GPU room: the card has {pre / 1024:.1f} GiB of room now, more than the {ceil_ / 1024:.1f} GiB learned {_age_text(ci[1])} ago: that ceiling is dropped ({const_label('NEAR_ROOM_MIB')}; NJAE_LEARN_ROOM=0 turns the learning off)")
                ceil_ = None
        if others is None:
            say("njae: GPU room: the other programs' GPU memory use could not be read (Windows counters, natively and through PowerShell): planning with llama-server's free figure as before")
            if ceil_ and ceil_ < driver - 256:
                a.room_gib = ceil_ / 1024
                a.room_fresh = False          # placement-1: a learned ceiling, not a fresh measurement
                say(f"njae: GPU room: planning with {a.room_gib:.2f} GiB, the most an earlier start kept in dedicated memory before the card paged, learned {_age_text(ci[1])} ago (trusted for {const_label('ROOM_KEEP_S')} unless the room changes; `njae room --reset` forgets it)")
            return
        a.room_used_gib = others / 1024
        REAL_ROOM["others_mib"] = others
        # critic N1-N3: the room is the smaller of (a) the card's size minus the others and (b) llama-server's free figure minus the others, then the growth reserve comes off the result.
        # (b) only when that figure does not already count the others (driver >= card - others); otherwise the driver's figure is taken as it is.
        by_card = total - others
        by_driver = room_by_driver(total, driver, others)          # LAUNCHER-1649: continuous in the others' use (no 1.3 GiB jump for 4 MiB)
        which = ("the card's size minus that" if by_card <= by_driver else "llama-server's own free figure minus that" if driver >= by_card
                 else "llama-server's own free figure as it is" if by_driver >= driver else "the card's size minus twice that, since llama-server's figure may or may not count it already")      # LAUNCHER-1649
        room = real_room_mib(min(by_card, by_driver), 0.0)     # the reserve off the smaller term; None when implausible (< 1 GiB)
        if room is None:
            say_once("room_implausible", f"njae: GPU room: after the other programs' use and the reserve the card has under 1 GiB ({min(by_card, by_driver):.0f} MiB before the reserve), too little to plan with: the driver's own free figure ({driver:.0f} MiB) or a learned ceiling plans instead")
        try:      # LAUNCHER-1685 step 1 (compact-1 F2): the exact inputs of the room, so readings at different desktop loads can be compared; changes no plan
            psum = sum((pid_dedicated_mib(text, luid=luid) or {}).values())
            say(f"njae: GPU room figures (MiB): card {total:.0f}, llama-server's free figure {driver:.0f}, other programs {others:.0f} (per-process sum on this card "
                f"{psum:.0f}), card minus others {by_card:.0f}, free figure rule {by_driver:.0f}, reserve {ROOM_RESERVE_MIB}, room {room:.0f}" if room else
                f"njae: GPU room figures (MiB): card {total:.0f}, llama-server's free figure {driver:.0f}, other programs {others:.0f} (per-process sum on this card "
                f"{psum:.0f}), card minus others {by_card:.0f}, free figure rule {by_driver:.0f}, reserve {ROOM_RESERVE_MIB}, room none")
        except Exception:
            pass
        if room:
            REAL_ROOM["room_mib"] = room
        why_ceil = bool(ceil_ and (room is None or ceil_ < room))
        if why_ceil:
            room = ceil_
        # LAUNCHER-1839 part 2, the learned demand bracket (the detection that feeds it is built separately): an earlier start of this same plan shape on this
        # card paged, so plan between what ran clean and what did not, never under the guard floor. One entry per GPU in the same gpu_room.json.
        why_demand, demand_txt = False, None
        if learn and room is not None and REAL_ROOM.get("demand_config"):
            try:
                dr = demand_room(CACHE_DIR, g[1], room, others, REAL_ROOM["demand_config"])
                if dr:
                    demand_txt = dr[1]
                    if dr[0] < room:
                        room = int(dr[0])
                        why_demand = True
                        REAL_ROOM["demand_room_mib"] = room     # the pre-load room this start planned with (the detection's demand_learn call takes it from here)
            except Exception:
                why_demand, demand_txt = False, None
        if room is None or room >= (driver - 256 if why_ceil else driver):
            if settle_still:
                # LAUNCHER-1861 (b): the room never replaced the driver's figure on this path, so that is what the plan uses
                say(f"njae: GPU room: llama-server (pid {settle_still[0]}) still holds {settle_still[1] / 1024:.1f} GiB of this card after {ROOM_SETTLE_S:g} s: "
                    f"planning with {driver / 1024:.2f} GiB; stop it, or start again when it has ended")
            return
        a.room_gib = room / 1024
        a.room_driver_mib = driver; a.room_total_mib = total; a.room_gpu = g          # LAUNCHER-1395 default: llama-server's own free figure and the card's size of THIS start
        a.room_fresh = not (why_ceil or why_demand)          # placement-1 (Codex e2e23c66): MOE_CACHE_ROOM_RESERVE=single only on a fresh measurement (others' use + 300 MiB reserve), not a learned one
        if settle_still:
            # LAUNCHER-1861 (b): said here, where the room figure is settled, so the line names the room the plan really uses
            say(f"njae: GPU room: llama-server (pid {settle_still[0]}) still holds {settle_still[1] / 1024:.1f} GiB of this card after {ROOM_SETTLE_S:g} s: "
                f"planning with {a.room_gib:.2f} GiB; stop it, or start again when it has ended")
        if why_ceil:
            say(f"njae: GPU room: planning with {a.room_gib:.2f} GiB, the most an earlier start kept in dedicated memory before the card paged, learned {_age_text(ci[1])} ago (the desktop and other programs hold {others / 1024:.1f} GiB now; "
                f"trusted for {const_label('ROOM_KEEP_S')} unless the room changes; `njae room` shows what was learned, `njae room --reset` forgets it, NJAE_LEARN_ROOM=0 turns it off)")
            if demand_txt:
                say(demand_txt)          # the guard floor kept today's room; the line says so
            return
        if why_demand:
            # critic F6: the pre-load room line (what the desktop holds) is still said, then the demand line that lowers it
            say(f"njae: GPU room: the card's room before learning is {(REAL_ROOM.get('room_mib') or room) / 1024:.2f} GiB, not llama-server's {driver / 1024:.2f} GiB (the desktop and other programs hold {others / 1024:.1f} GiB of the card's "
                f"{total / 1024:.1f} GiB{how}: {which}, minus a {ROOM_RESERVE_MIB} MiB reserve for their growth)")
            say(demand_txt)             # the learned demand bracket's own line (it names today's room, the one the plan would otherwise take)
            return
        # LAUNCHER-1480 (R22): said whenever the room replaces the driver's figure; with under 1 GiB held by others it was silent
        say(f"njae: GPU room: planning with {a.room_gib:.2f} GiB, not llama-server's {driver / 1024:.2f} GiB (the desktop and other programs hold {others / 1024:.1f} GiB of the card's "
            f"{total / 1024:.1f} GiB{how}: {which}, minus a {ROOM_RESERVE_MIB} MiB reserve for their growth); --vram GiB sets it by hand")
        if demand_txt:
            say(demand_txt)              # the guard floor kept today's room; the line says so
    except Exception:
        pass


def gpu_memory_line(a, vram_user, machine):
    """LAUNCHER-1153 (release critic #5): ONE plain line saying which GPU memory figure the plan uses when no other line already said it (the Windows AMD / Intel path says it with llama-server's own figure):
    the user's --vram, nvidia-smi or the amdgpu sysfs (Linux and NVIDIA), or none (no GPU memory is read, the plan is made without one). Never raises."""
    try:
        if vram_user:
            say(f"njae: GPU memory: planning with {float(vram_user):.1f} GiB, as you gave with --vram")
            return
        pr = getattr(a, "gpu_probe", None)
        f, fsrc = pr if pr else (machine.free_vram_bytes(), machine.free_vram_source() if hasattr(machine, "free_vram_source") else None)       # the probe gpu_stage already made
        if f:
            src = {"nvidia-smi-free": "nvidia-smi (memory.free)", "nvidia-smi": "nvidia-smi (total - used)", "amd-sysfs": "the AMD GPU's sysfs (mem_info_vram_total - used)"}.get(fsrc, "nvidia-smi or the AMD GPU's sysfs")      # LAUNCHER-1519 (R19): the source, not both
            say(f"njae: GPU memory: planning with {f / 2**30:.1f} GiB free (read now from {src}; --vram GiB sets it by hand)")
        else:
            say("njae: GPU memory: no figure could be read (no NVIDIA GPU through nvidia-smi, no AMD GPU through sysfs" + ("; " + a.gpu_why if getattr(a, "gpu_why", "") else "") + "): planning without GPU memory; --vram GiB sets it by hand")
    except Exception:
        pass


def gpu_stage(a, ls, win, machine, extra=None):
    """ENGINE-029, stage "GPU facts": which GPU llama-server will use and how much of its memory is free. On Windows with an AMD or Intel GPU nothing else answers, so --list-devices does (an integrated GPU plans without dedicated VRAM; Vulkan allocations are charged to the free commit). Sets a.vram when it found the figure. Returns (the --vram the user gave, the device listing or None, the picked GPU or None)."""
    vram_user = a.vram
    said_gpu = False
    REAL_ROOM.clear()               # LAUNCHER-1131: no state of an earlier plan in this process (the control page plans many times)
    USER_DEVICE[0] = typed_device(extra) if win else None      # LAUNCHER-1935: a typed --device card is the one measured (Machine.pick_gpu_full and the re-reads after a failed load use it)
    listing = machine.list_devices(ls) if win else None
    gpu = machine.pick_gpu_full(listing) if win else None
    if win and not a.vram and not machine.nvidia_reports():
        # the planner reads free VRAM from nvidia-smi or Linux sysfs; on Windows with an AMD or Intel GPU neither answers and it would plan without a GPU
        # (nvidia-smi.exe can stay installed after an NVIDIA card is gone: seen on the desktop PC)
        g = gpu
        ded = dedicated_vram_of(g[1], machine.win_dedicated_vram()) if g else None
        if g and ded is not None and ded < 2**30:
            # an integrated GPU (the Claw's Arc 140V, Ryzen APUs): Vulkan's "free" is shared system RAM, which the cache also counts;
            # plan with the dedicated carve-out only, as Linux does (planner/plan.py amd_free)
            say(f"njae: GPU {g[1]} ({g[0]}) is integrated ({ded / 2**20:.0f} MiB of its own memory): planning without dedicated VRAM")
            said_gpu = True
            g = None
        if g and g[2] > 0:
            a.vram = f"{g[2] / 1024:.2f}"
            a.vram_mib = g[2]          # the exact figure the list gave (L-D: the 6 GB stock-row cutoff is compared on it, not on the 2-decimal GiB text)
            say(f"njae: GPU {g[1]} ({g[0]}): {a.vram} GiB free (llama-server --list-devices; --vram GiB to override)")
            said_gpu = True
            real_room_stage(a, g, machine, extra)
            if REAL_ROOM.get("device"):
                REAL_ROOM["ls"] = ls          # the llama-server binary a measurement belongs to (planner/real_room.py exe_ident)
            # (Vulkan's GPU allocations are charged to Windows commit on AMD / Intel drivers: commit_stage estimates the whole server after the plan; LAUNCHER-991
            # replaced the old cap of the GPU plan, free commit minus a fixed 4 GiB, which ignored the KV cache and the compute buffers)
    a.vram_from_list = False
    a.gpu_probe = None
    a.gpu_why = ""
    if not win and not a.vram and not getattr(a, "cpu_only", False):
        # LAUNCHER-1519: Linux with no nvidia-smi and no readable amdgpu sysfs (a ROCm / HIP build in a container or on a driver without sysfs memory files, Intel Arc, a non-AMD
        # Vulkan card) planned every expert layer on the CPU. The server's own device list names the card and its free memory for every backend, so it answers here too, but only
        # when it is unambiguous which card the server will use: ONE discrete GPU listed and no --device / --main-gpu / --split-mode / --tensor-split given (critic ea87ab03).
        try:
            f = machine.free_vram_bytes()                        # ONE probe: the figure and its source are used below by the plan line too
            a.gpu_probe = (f, machine.free_vram_source() if hasattr(machine, "free_vram_source") else None)
            if not f:
                pinned = gpu_pinned(extra)
                lst = None if pinned else (machine.list_devices_stdout(ls) if hasattr(machine, "list_devices_stdout") else machine.list_devices(ls))      # LAUNCHER-1519 (critic 4547f36d L-A): device rows are on stdout; an indented `word: text` line of the driver's stderr is not a device
                # every device the list names counts, whether or not its memory figures are usable (critic 5d329e56: a second card with a missing or impossible figure was not counted)
                # llama.cpp prints rows while it queries each device's memory (arg.cpp), so a probe that died after one row looks like a complete one-card list: only exit code 0 counts
                # here (the LAUNCHER-1471 crash-at-exit case stays valid for the other callers). Every row under the header is a GPU unless its name says integrated, whatever its backend
                # prefix is (an unknown one such as GPUOpenCL0 counts), and a CPU row is not a GPU.
                # only the rows under the "Available devices:" header (not other indented `word: text` lines of the probe's output); an ACCEL backend (BLAS, ZenDNN, zDNN, AMX) lists 0 MiB and is no GPU;
                # an RPC device (`RPC[host:port]`) is a GPU on another machine and counts
                sect = re.split(r"^Available devices:[ \t]*\r?$", lst or "", maxsplit=1, flags=re.M)
                named = [d for d in re.findall(r"^[ \t]+(\S+?): (.+?)(?: \(\d+ MiB, \d+ MiB free\))?[ \t]*$", sect[1] if len(sect) > 1 else "", re.M)
                         if not re.match(r"(?i)(cpu|blas|zendnn|zdnn|amx)\d*$", d[0])]
                real = [d for d in named if not is_igpu_name(d[1].strip())]
                if lst and _LIST_DEVICES_RC.get(ls, 0) != 0:
                    lst = None
                    a.gpu_why = "the server's device probe did not exit cleanly: its list is not trusted"
                if a.gpu_why:
                    pass
                elif pinned:
                    a.gpu_why = "a GPU was chosen or added with --device / --main-gpu / --split-mode / --tensor-split / --rpc, or LLAMA_ARG_DEVICE / LLAMA_ARG_MAIN_GPU / LLAMA_ARG_SPLIT_MODE / LLAMA_ARG_TENSOR_SPLIT / LLAMA_ARG_RPC: not guessed from the device list"
                elif not lst:
                    a.gpu_why = "the server's device list could not be read"
                elif len(real) > 1:
                    a.gpu_why = f"the server's device list names {len(real)} discrete GPUs: which one it uses is not guessed"
                elif len(real) == 1:
                    g = machine.pick_gpu_full(lst)
                    if g and g[2] > 0 and g[3] > 0 and not is_igpu_name(g[1]) and g[1].strip() == real[0][1].strip():     # an integrated GPU lists shared system RAM as its memory: not counted, as on Windows
                        listing, gpu = lst, g
                        a.vram = f"{g[2] / 1024:.2f}"
                        a.vram_mib = g[2]          # the exact figure the list gave (L-D: the 6 GB stock-row cutoff is compared on it, not on the 2-decimal GiB text)
                        a.vram_from_list = True
                        say(f"njae: GPU {g[1]} ({g[0]}): {a.vram} GiB free (read from the server's --list-devices: no nvidia-smi and no amdgpu sysfs figure on this machine; --vram GiB to override)")
                        said_gpu = True
                    else:
                        if g and g[2] == 0 and g[3] > 0 and not is_igpu_name(g[1]):
                            a.gpu_why = f"the one discrete GPU in the server's device list ({g[1]}) reports 0 MiB free of {g[3]} MiB right now: no usable memory figure to plan with (free some GPU memory and start again, or --vram GiB)"      # LAUNCHER-1514 F2': 0 free is said as 0 free, not as 'no figure'
                        else:
                            a.gpu_why = "the one discrete GPU in the server's device list has no usable memory figure"
                else:
                    a.gpu_why = "the server's device list has no discrete GPU"
        except Exception:
            pass
    if not said_gpu and not getattr(a, "cpu_only", False):
        gpu_memory_line(a, vram_user, machine)         # LAUNCHER-1153: which GPU memory figure the plan uses, on NVIDIA and Linux too
    return vram_user, listing, gpu


def dense_fit_free(a, machine):
    """(free GPU bytes, gap in GiB) for the dense fit estimate: --vram or the figure llama-server's own --list-devices gave (Windows AMD / Intel; no gap) else nvidia-smi / sysfs
    (SMI_GAP_GIB too high, see planner/gguf_plan.py); (None, 0) without a GPU figure."""
    try:
        planner_path()
        from gguf_plan import smi_gap_gib
        if a.vram:
            room = getattr(a, "room_gib", None)           # LAUNCHER-1133: the room the card really gives (gpu_stage; never set for the user's own --vram)
            return (min(float(a.vram), room) if room is not None else float(a.vram)) * 2**30, 0.0
        f = machine.free_vram_bytes()
        return (f, smi_gap_gib(machine.free_vram_source() if hasattr(machine, "free_vram_source") else None)) if f else (None, 0.0)
    except Exception:
        return None, 0.0


LLAMA_SYSTEM_CONFIG = None      # tests point this at a file; None = the pinned server's own system path


def llama_config_ini_paths(env):
    """The config files the pinned llama-server applies before env and CLI (common/arg.cpp common_params_apply_system_config): system-wide, then user-level."""
    paths = []
    if LLAMA_SYSTEM_CONFIG is not None:
        paths.append(LLAMA_SYSTEM_CONFIG)
    elif os.name == "nt":
        if env.get("PROGRAMDATA"):
            paths.append(os.path.join(env["PROGRAMDATA"], "llama.cpp", "config.ini"))
    else:
        paths.append("/etc/llama.cpp/config.ini")
    if os.name == "nt":
        base = env.get("APPDATA")
    else:
        base = env.get("XDG_CONFIG_HOME") or (os.path.join(env.get("HOME") or os.path.expanduser("~"), ".config"))
    if base:
        paths.append(os.path.join(base, "llama.cpp", "config.ini"))
    return paths


_SPEC_OPT_KEYS = {
    "spec-type": ("spec-type", "LLAMA_ARG_SPEC_TYPE"),
    "model": ("spec-draft-model", "md", "model-draft", "LLAMA_ARG_SPEC_DRAFT_MODEL"),
    "hf": ("spec-draft-hf", "hfd", "hfrd", "hf-repo-draft", "LLAMA_ARG_SPEC_DRAFT_HF_REPO"),
    "draft_ub": ("spec-draft-n-ubatch", "LLAMA_ARG_SPEC_DRAFT_N_UBATCH"),
}


def parse_llama_ini(text):
    """The pinned server's config.ini parser (common/preset.cpp parse_ini_from_file): {section: {key: value}}. Lines before any header belong to `default`; a header
    resets that section; a repeated key keeps its LAST value; a value ends at the first `;` or `#` (no whitespace needed before it), trailing blanks dropped (critic fda6e34e L3)."""
    out, sec = {"default": {}}, "default"
    for ln in text.splitlines():
        s = ln.strip(" \t")
        if not s or s[0] in ";#":
            continue
        if s[0] == "[" and "]" in s:
            sec = s[1:s.index("]")].lstrip(" \t")      # the server skips blanks after "[" and keeps the ones before "]"
            out[sec] = {}
            continue
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        out[sec][k.strip(" \t")] = re.split(r"[;#]", v, 1)[0].strip(" \t")
    return out


# LAUNCHER-1792 follow-up (n1227fnmid, main 12-26): a measured win of more CPU expert layers under an FLOOR_UB_WINS entry, per model shape (gguf_plan.model_shape):
# (shape, CPU layers above llama.cpp's own placement, record). Taken only where the entry's win holds, its extra layers cover it, the plan kept fewer layers, and the
# layers are not yours; the re-plan must keep the same -ub and meet the floor, else the first plan stays.
FLOOR_UB_LAYER_OFFSET = (
    (("qwen4exp", 48, 2560, 512, 10), 3,
     "Qwen3.8-Flash-Next at -ub 4096: our test PC (RX 9070 XT), 64k, 6-turn replay, drafting off, auto-tune off, alternated runs, 2 each: 45 CPU expert layers took 11.5 % less time "
     "over the conversation than 44, with short-turn decode no slower (the screen before it: 10.7 %, and 46 decoded 2.4 % slower on the first turn)"),
)


def floor_layer_offset(pa):
    """-> (layers above llama.cpp's own placement, record) for the planned model's shape, or None."""
    sh = floor_model_shape(pa)
    return next(((o, r) for s, o, r in FLOOR_UB_LAYER_OFFSET if sh == s), None)


def floor_model_shape(pa):
    """-> gguf_plan.model_shape of the planned model, None when unreadable."""
    try:
        planner_path()
        from gguf_plan import model_shape
        return model_shape(getattr(pa, "model", None))
    except Exception:
        return None


def _floor_offset_plan(a, a0, x0, extra, argv, machine, plan, v, twin):
    """LAUNCHER-1792 follow-up: where a plan that meets the floor runs a -ub by a measured win (FLOOR_UB_WINS) and its model shape has a measured layer offset
    (FLOOR_UB_LAYER_OFFSET), the plan is made again with llama.cpp's CPU layers + that offset, the way the measured run was planned (a typed --n-cpu-moe).
    -> (plan, verdict, notes) when that plan holds the same -ub and meets the floor, else None (the first plan stays, `a` as it was)."""
    import copy
    n_o, ub_o, _kv = v["ours"]
    n_s = v["stock"][0]
    pa = getattr(plan, "a", None) or a
    off = floor_layer_offset(pa)
    if not off:
        return None
    win_e = floor_ub_win(pa, ub_o)
    if not win_e or n_o is None or n_s is None or n_o == 999 or ub_o is None or ub_o <= (v["stock"][1] or 0):
        return None if not win_e else f"the measured layer offset for this model shape was not tried (layers {n_o} vs {n_s}, -ub {ub_o} vs {v['stock'][1]})"
    if getattr(a0, "n_cpu_moe", None) is not None or any(x in ("-ot", "--override-tensor", "--n-cpu-moe", "-ncmoe", "--cpu-moe", "-cmoe") for x in x0):
        return f"the measured layer offset for this model shape is not applied: the expert layers are set (--n-cpu-moe {getattr(a0, 'n_cpu_moe', None)})"
    if getattr(a0, "exact", False):
        return None
    target = n_s + off[0]
    if not (n_o < target <= n_s + win_e[2]):
        return None if n_o >= target else f"the measured layer offset for this model shape ({target} CPU layers) is past the win's margin here"
    keep_a, keep_x = copy.deepcopy(a.__dict__), list(extra)
    a.__dict__.clear(); a.__dict__.update(copy.deepcopy(a0).__dict__)
    extra[:] = x0
    a.n_cpu_moe = str(target)          # as argparse gives it (a string; the PC plan check of 47dc810c failed on an int)
    a.floor_offset = target
    notes_t = []
    saved = _TL.__dict__.get("notes")
    _TL.notes = [notes_t]
    _TL.quiet = getattr(_TL, "quiet", 0) + 1
    err = None
    try:
        plan_t = _loop_switch_plan(a, extra, argv, machine, notes_t, _TL.quiet)
        v_t = _floor_compare(a0, x0, plan_t, twin)
    except Exception as e:
        plan_t, v_t, err = None, None, f"{type(e).__name__}: {e}"
    finally:
        _TL.quiet -= 1; _TL.notes = saved
    if plan_t is None or not v_t["ok"] or v_t["ours"][0] != target or v_t["ours"][1] != ub_o:
        a.__dict__.clear(); a.__dict__.update(keep_a)
        extra[:] = keep_x
        return (f"the measured layer offset for this model shape ({target} CPU layers at -ub {ub_o}) was not taken: " +
                (f"its plan failed ({err})" if err else f"its plan came out at {v_t['ours'][0]} layers, -ub {v_t['ours'][1]}" + ("" if v_t["ok"] else ", below the floor")))
    v_t["notes"].append(f"{target} CPU layers where the first plan kept {n_o}: a measured win at -ub {ub_o} for this model shape ({off[1]})")
    v_t["first"] = v["ours"]
    return plan_t, v_t, notes_t
