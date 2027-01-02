# mcinc_loadrec: part of bin/moe_cache.py (load recorder, readback lines, guard_child and run_child_once, exit_reason; CLEANUP-1697 P3b), run into its globals
_LOAD_RECORDER = [None]         # planner map fix 1: a function cmd -> planner/load_record.Recorder (or None) for the launch running now; set by run_launch_plan


from moe_cache_cwdguard import cwd_backend_libs, refuse_cwd_backends, tool_dir, probe_prog  # noqa: E402  (bin/: the current-folder guard for llama.cpp children, critic N1)


def user_set_log_verbosity(cmd, env):
    """The user chose llama-server's log level (flag after -- or LLAMA_ARG_LOG_VERBOSITY): the launcher then neither raises it nor hides lines."""
    return any(x in ("-lv", "--verbosity", "--log-verbosity", "-v", "--verbose", "--log-verbose") or x.startswith(("--verbosity=", "--log-verbosity="))
               for x in cmd) or "LLAMA_ARG_LOG_VERBOSITY" in env or "LLAMA_ARG_LOG_VERBOSE" in env or log_prefix_off(cmd, env)


def log_prefix_off(cmd, env):
    """The user turned llama-server's log timestamps or prefix off: the extra lines could not be told apart, so the level is left alone (critic L2)."""
    if any(x in ("--no-log-timestamps", "--no-log-prefix") for x in cmd):
        return True
    for flag, var in (("--log-timestamps", "LLAMA_ARG_LOG_TIMESTAMPS"), ("--log-prefix", "LLAMA_ARG_LOG_PREFIX")):
        v = arg_after(cmd, flag) if flag in cmd else env.get(var)
        if v is not None and str(v).strip().lower() in ("0", "off", "false", "no"):
            return True
    return False


FREE_DRIFT_MIB = 256           # the free GPU memory may move this much between the plan and the first load before the learned gap is dropped
RECORD_SKIP_FLAGS = ("-ot", "--override-tensor", "-ts", "--tensor-split", "-sm", "--split-mode", "-mg", "--main-gpu")     # not --device: the launcher sets it itself for the GPU it picked


def make_load_recorder(plan):
    """For a real start: a function cmd -> Recorder that stores what this load measured (planner/load_record.py); see load_recorder_for."""
    return load_recorder_for(plan.a, plan.cmd, plan.machine, plan.ls, plan.model, plan.ctx, plan.engine)


def free_before_load(machine, fallback):
    """The free GPU memory (MiB) read now, just before a load starts; the plan's figure when the machine cannot read it."""
    try:
        v = machine.free_vram_bytes()
        return v / 2**20 if v else fallback
    except Exception:
        return fallback


def _gap_stock(rec):
    """LAUNCHER-1690: a load whose ready-time overhead is learned (plain llama-server). The same test as learn_ready_gap's (critic 94ccb03d F6)."""
    return rec is not None and str((getattr(rec, "ctx", None) or {}).get("engine") or "stock") == "stock"


def demand_judge_load(ded, b, cmd, dev, cache_dir, real_room):
    """LAUNCHER-1839 part 1, the load-time half of the demand record: judged at the room watch's first reading after ready, from what this load itself said. llama.cpp's
    buffer lines name the GPU memory it asked for (expected); llama-server's own dedicated counter says what it got (held). Got less than it asked for, by vram_watch's
    SPILL_MIB or more (a rule of ours): Windows placed part of the buffers straight into shared system memory at load, with no eviction -- a paging start, one warning
    line and one record (planner/real_room.py demand_learn). Anything else is a clean start: a record with nothing spilled, and (held - expected) learned as this
    card's driver overhead (demand_overhead; per GPU, a clean start holds more than its buffers, +220 MiB on our test PC). The plugin's own GPU buffers are not added
    to the ask: its long-prompt block is uploaded per prompt and given back after it, so at this reading none is held. What both halves need is stashed into real_room
    (the shared state; the plan's own room, others and config were stashed there by the room stage): the buffers' ask and one expert layer's size, read the same way the
    placement readback reads it (run_child_once's model layout). No buffer lines or no reading: nothing is judged, one line. Only with the learning on; never raises."""
    try:
        planner_path()
        import real_room as rr
        import vram_watch as vw
        if not rr.enabled():
            return
        by_dev = (b or {}).get("gpu_by_dev") or {}
        dev_id = real_room.get("gpu_dev")
        if dev_id and dev_id in by_dev:
            gpu = by_dev[dev_id]                       # only the card llama-server is placed on: an iGPU's buffers are not in its dedicated counter
        elif len(by_dev) == 1:
            gpu = next(iter(by_dev.values()))          # one GPU device holds buffers: that is the card
        else:
            gpu = {} if by_dev else ((b or {}).get("gpu") or {})
        if ded is None or not gpu:
            why = ("llama.cpp's buffers sit on several GPUs and the planned one is not among them" if len(by_dev) > 1 else "llama.cpp's buffer lines were not seen")
            say(f"njae: GPU demand: not judged for this start ({why})", err=True)
            return
        expected, held = float(sum(gpu.values())), float(ded)
        over = rr.demand_overhead(cache_dir, dev)
        short = expected + (over if over is not None else 0.0) - held
        layer_mib, lay = None, None
        mp = arg_after(cmd, "-m", "--model")
        if mp:
            import gguf_plan
            try:
                lay = gguf_plan.model_layout(mp)
            except Exception:
                lay = None          # an unreadable header: no layer size, so nothing is learned (said in the warning)
            if lay and lay.get("expert_bytes_per_layer"):
                layer_mib = lay["expert_bytes_per_layer"] / 1048576
        # LAUNCHER-1839 part 3 r2: a dense model (its header read, no experts, and its FFN layers read: gguf_plan.ffn_layer_mib) is learned by how many of its last layers had their FFN weights in RAM
        # (planner/real_room.py dense_learn), stepped by one layer's FFN weights. Only with one GPU device holding buffers (critic 0f0063ff F2, F3)
        dense_ffn = None
        if not layer_mib and lay and not lay.get("expert_bytes_per_layer") and len(by_dev) <= 1 and real_room.get("dense_k") is not None:      # model_layout's n_layers counts expert layers only (0 on a dense model): ffn_layer_mib reads the layers      # critic a56dc14c F1: only the count that really ran
            import gguf_plan
            dense_ffn = gguf_plan.ffn_layer_mib(mp)
        real_room["demand_mib"] = expected          # what this start asked of the card; the run-side record (a spill during the run) reuses it
        if layer_mib:
            real_room["demand_layer_mib"] = layer_mib
        room_mib = real_room.get("demand_room_mib") or real_room.get("room_mib")
        others_mib, cfg = real_room.get("others_mib"), real_room.get("demand_config")
        if short >= vw.SPILL_MIB:
            over_txt = f"{over:.0f} MiB of driver overhead learned on this card" if over is not None else "none learned yet"
            say(f"njae: warning: GPU spill at load: llama.cpp's buffers on the GPU add up to {expected:.1f} MiB but llama-server holds {held:.1f} MiB of "
                f"dedicated GPU memory ({over_txt}), so about {short:.0f} MiB sit in shared system memory, which slows decode and prompts; "
                + (f"the next start of this model, context and KV plans a smaller GPU room" if (layer_mib and cfg and room_mib) else
                   f"the next start of this model, context and KV puts the FFN weights of more layers in RAM" if (dense_ffn and cfg) else
                   "nothing is learned from it for the next start (the plan's layer size or room is not known here, or a dense model on several GPUs: --vram GiB sets the room by hand)")
                + f" (rules of ours: {vw.SPILL_MIB} MiB; NJAE_LEARN_ROOM=0 turns the learning off)", err=True)
            if dense_ffn:
                rr.dense_learn(cache_dir, dev, cfg, real_room["dense_k"], short, dense_ffn)
            else:
                rr.demand_learn(cache_dir, dev, room_mib, expected, short, layer_mib, others_mib, cfg)
        else:
            if dense_ffn:
                rr.dense_learn(cache_dir, dev, cfg, real_room["dense_k"], 0, dense_ffn)
            else:
                rr.demand_learn(cache_dir, dev, room_mib, expected, 0, layer_mib, others_mib, cfg)
            rr.demand_overhead_learn(cache_dir, dev, held - expected)
    except Exception:
        pass


def room_watch_start(rec, cmd, pid, seen, alive, windows=None, real_room=None, cache_dir=None, watch=None, thread=True):
    """LAUNCHER-1131 / LAUNCHER-1690 / LAUNCHER-1839 part 1: start the Windows room watch for a running server (paging detector, learned ceiling, load measurement, the
    demand record's load-time judgment, and on a plain llama-server load the ready-time overhead from its own dedicated GPU memory). Rule 8 (PC Part 4b 12-25: a stock start
    learned nothing and said nothing): where the watch is the only way this load's overhead can be learned (Windows, plain llama-server, no free-memory reading: AMD / Intel
    cards; critic 94ccb03d F1), every way it ends without a figure says one line, and its first reading is said. windows, real_room, cache_dir, watch (real_room.watch_room)
    and thread=False are for tests. Never raises."""
    windows = WINDOWS if windows is None else windows
    real_room = REAL_ROOM if real_room is None else real_room
    cache_dir = CACHE_DIR if cache_dir is None else cache_dir
    if not windows or "--device none" in " ".join(cmd):
        return None
    only = _gap_stock(rec) and (getattr(rec, "ctx", None) or {}).get("free_before_raw") is None       # the watch is the only overhead reading for this load
    tail = "; the next start plans with what was learned before (no change in what is learned, only in what is said)"
    try:
        path_first(os.path.join(HERE, "planner"))      # LAUNCHER-1906
        import real_room as rr
    except Exception as e:
        if only:
            say(f"njae: GPU overhead: not learned for this load (the GPU room watch could not be loaded: {type(e).__name__}: {e}){tail}", err=True)
        return None
    if not real_room.get("device"):
        if only:
            try:
                off = not rr.enabled()
            except Exception:
                off = False
            say_once("gap_nowatch", "njae: GPU overhead: not learned for this load (no GPU room watch on this start: "
                     + ("NJAE_LEARN_ROOM=0" if off else "the GPU's per-process counters were not set up when it was planned") + f"){tail}", err=True)
        return None
    dev, done = real_room["device"], []
    def first_reading(ded, sha):
        if done:
            return
        done.append(1)                    # the first reading after the load: the overhead (first, critic F4a), then the buffers and counters as this plan's measurement
        if only:
            say(f"njae: GPU room watch: first reading after ready: llama-server's own dedicated GPU memory {ded:.0f} MiB, shared {sha or 0:.0f} MiB", err=True)
        if rec is not None and ded is not None:
            try:
                learn_ready_gap(rec, dedicated_mib=ded)       # LAUNCHER-1690: Windows has no free-memory reading; llama-server's own counter instead
            except Exception as e:
                if only:
                    say(f"njae: GPU overhead: not learned for this load ({type(e).__name__}: {e}){tail}", err=True)
        b = None
        try:
            b = rr.parse_load_buffers(seen.get("buf", []))
            if b:
                rr.measure_save(cache_dir, cmd, dev, b, ded, sha)
        except Exception:
            pass
        try:      # LAUNCHER-1839 part 1: the demand record's load-time half (kind a); the run-side half sits in the spill watch (planner/vram_watch.py)
            demand_judge_load(ded, b, cmd, dev, cache_dir, real_room)
        except Exception:
            pass
    def run():
        try:
            (watch or rr.watch_room)(pid, dev, cache_dir, lambda m: say(m, err=True), alive, lambda: seen.get("ready"),
                                     room_mib=real_room.get("room_mib"), others_mib=real_room.get("others_mib"), on_reading=first_reading,
                                     **({"pinned": lambda: pinned_now(seen), "luid": real_room.get("luid")} if watch is None else {}))
        except Exception as e:
            if only and not done:
                say(f"njae: GPU overhead: not learned for this load (the GPU room watch stopped: {type(e).__name__}: {e}){tail}", err=True)
                done.append(1)
        if only and not done:
            say("njae: GPU overhead: not learned for this load (the GPU room watch ended before its first reading: the server ended or never became ready, "
                f"or the GPU's per-process counter could not be read){tail}", err=True)
    if thread:
        threading.Thread(target=run, daemon=True).start()
    else:
        run()
    return True


def learn_ready_gap(rec, dedicated_mib=None):
    """LAUNCHER-1690: after "model loaded", what the load held on the GPU beyond its printed buffers, stored for the next start of this machine and build (the
    largest of its last 8, a lone outlier left out) and said in one line. Learned on plain llama-server's loads only: the plugin allocates its long-prompt block and
    cache banks after the server is ready, which would read as overhead (the plugin's plan reads plain llama-server's figure). Two readings:
    - dedicated_mib given (Windows: llama-server's own '\\GPU Process Memory' dedicated usage, read after ready by the room watch): that minus the buffers;
    - else the machine's free memory just before the server started minus after the load (nvidia-smi, amdgpu sysfs), minus the buffers.
    Windows AMD / Intel cards have no free-memory reading (free_vram_bytes is None there), so the first path is the one our test PC uses."""
    try:
        planner_path()
        import load_record as lr
        c = rec.ctx
        last = getattr(rec, "last_rec", None)
        if c.get("ready_gap_saved"):
            return None
        if str(c.get("engine") or "stock") != "stock":
            return None                        # the plugin's plan uses plain llama-server's figure (no line: nothing is wrong)
        if not last:
            if dedicated_mib is not None:      # LAUNCHER-1690 rule 8 (PC 4b 12-25: nothing learned, nothing said): the Windows reading came, the load's buffers did not
                say(f"njae: GPU overhead: not learned from this load (llama-server's own dedicated GPU memory read {dedicated_mib:.0f} MiB, but this load's buffer sizes "
                    "were not parsed by then); the next start plans with what was learned before", err=True)
            return None
        if c.get("mmproj"):
            return None                        # critic 818d126c M1: a projector's memory would read as overhead (the exit-table path skips it too; no line: nothing is wrong)
        if not last.get("model_mib"):
            say("njae: GPU overhead: not learned from this load (llama-server printed no model buffer size); the next start plans with what was learned before", err=True)
            return None
        used = sum(float(last.get(k) or 0) for k in ("model_mib", "context_mib", "compute_mib", "draft_mib"))
        if dedicated_mib is not None:
            gap, how = lr.process_gap(last, dedicated_mib), f"llama-server's own dedicated GPU memory {dedicated_mib:.0f} MiB minus its buffers {used:.0f} MiB"
            why = None if gap is not None else (f"llama-server's own dedicated GPU memory {dedicated_mib:.0f} MiB is below its printed buffers {used:.0f} MiB"
                                                if dedicated_mib < used else f"{dedicated_mib - used:.0f} MiB is outside 0..{lr.READY_GAP_CAP_MIB} MiB")
        else:
            before, reader = c.get("free_before_raw"), c.get("read_free_mib")
            if reader is None:
                return None
            after = reader() if before is not None else None
            if before is None:
                return None                    # this machine cannot read its free memory: Windows learns from the process counter instead (no line here)
            gap = lr.ready_gap(last, before, after)
            how = f"free memory before the load {before:.0f} MiB minus after {after if after is None else round(after)} MiB minus its buffers {used:.0f} MiB"
            why = None if gap is not None else lr.ready_gap_why(last, before, after)
        if gap is None:
            say(f"njae: GPU overhead: not learned from this load ({why}); the next start plans with what was learned before", err=True)
            return None
        use = lr.save_ready_gap(c["cache_dir"], c["machine"], c["build"], "stock", c.get("free_source"), gap)
        c["ready_gap_saved"] = True
        if use is None:
            say(f"njae: GPU overhead: this load held {gap:.0f} MiB beyond its buffers at ready time, but it could not be stored (the next start plans with what was learned before)", err=True)
            return gap
        say(f"njae: GPU overhead: this load held {gap:.0f} MiB beyond its buffers at ready time ({how}); "
            f"the next start plans with {round(use)} MiB (the largest of the last loads, one figure far above the rest left out)", err=True)
        return gap
    except Exception as e:
        say(f"njae: GPU overhead: not learned from this load ({type(e).__name__}: {e})", err=True)          # critic O6, rule 8: never silent
        return None


def load_recorder_for(a, plan_cmd, machine, ls, model, ctx, engine, fit_probe=True):
    """A function cmd -> Recorder that stores what one load of llama-server measured (planner/load_record.py), keyed by this machine's GPU and driver, the llama.cpp
    build and the model; None when the record is off (NJAE_LOAD_RECORD=0), --vram was given, the GPU or build is unknown, or the plan places no experts. Used for the
    real start and for the auto-tune's probe loads (follow-up 2: a probe is a load like any other)."""
    if not load_record_on() or getattr(a, "vram_user", a.vram) or arg_after(plan_cmd, "--n-cpu-moe", "-ncmoe") is None:
        return None
    planner_path()
    import load_record as lr
    from gguf_plan import model_layout, gpu_expert_bytes, loaded_layout
    gid = (machine.gpu_identity() if hasattr(machine, "gpu_identity") else "") or getattr(a, "plan_gpu_ident", "")
    build, mid = lr.build_id(ls), lr.model_id(model)
    if not (gid and build and mid):
        return None
    lay = model_layout(model)
    runs = [0]

    def make(cmd):
        n = arg_after(cmd, "--n-cpu-moe", "-ncmoe")
        if n is None or not str(n).isdigit():
            return None
        if any(x in RECORD_SKIP_FLAGS or x.startswith(tuple(f + "=" for f in RECORD_SKIP_FLAGS)) for x in cmd) or arg_after(cmd, "-ngl", "--n-gpu-layers", "--gpu-layers") not in (None, "99", "999"):
            return None                     # the user's own tensor placement or GPU split: the weights figure would not be the plan's (critic M4)
        ub_run = ub_of_cmd(cmd, ctx)            # LAUNCHER-1480: the micro-batch llama.cpp runs (your -ub capped by -b and the context): the record's key
        # LAUNCHER-1433: a draft at its own --spec-draft-n-ubatch IS recorded now: the entry carries the draft's micro-batch (draft_ub, from its log line) and the lookup uses it only for plans that give the draft at least that
        runs[0] += 1
        free_plan = getattr(a, "plan_free_mib", None)
        if runs[0] == 1 and free_plan and getattr(a, "plan_free_source", None) in ("nvidia-smi", "nvidia-smi-free"):
            # the auto-tune can run up to 180 s between the plan's reading and this load: when the free memory moved meanwhile (another program), the gap is not learned (critic M5)
            try:
                now = machine.free_vram_bytes()
                if now is None or abs(now / 2**20 - free_plan) > FREE_DRIFT_MIB:
                    free_plan = None
            except Exception:
                free_plan = None
        # LAUNCHER-1592: the experts this load placed on the GPU are counted on the model as llama-server loads it (MTP off: the head's layer is not there), the same layout tune() uses
        lay_run = loaded_layout(lay, mtp_in_args(cmd), getattr(a, "mtp_head_always", True))
        mtp = mtp_in_args(cmd)            # an MTP load is recorded with the draft context told apart (follow-up 1); its gap is not learned (planner/load_record.py: entries)
        return lr.Recorder({"cache_dir": CACHE_DIR, "machine": gid, "build": build, "base": llama_base_tag(ls), "patches": llama_patch_codes(ls), "fa": fa_key(cmd, "auto"), "model": mid, "ctx": int(arg_after(cmd, "-c", "--ctx-size") or ctx),
                            "ub": ub_run or 0,
                            "kv": kv_key(cmd),
                            "engine": engine, "mtp": mtp, "draft_ub": draft_ub_of(cmd, ls) if mtp else None, "cache_mib": int(arg_after(cmd, "--moe-cache-mib")) if (LAUNCHER_CACHE[0] and (arg_after(cmd, "--moe-cache-mib") or "").isdigit()) else 0,
                            "gpu_expert_mib": gpu_expert_bytes(lay_run, min(int(n), lay_run["n_layers"])) / 2**20,
                            # a load that runs out of GPU memory is a failed edge at this value (follow-up 7): with the free memory read just before this load, not the plan's
                            # (a plan with a GPU cache does not walk --n-cpu-moe: no edge from it)
                            "n_cpu_moe": None if "--moe-cache-mib" in cmd else int(n), "free_now_mib": free_before_load(machine, getattr(a, "plan_free_mib", None)),
                            # LAUNCHER-1690: the same reading, raw (None when the machine cannot read it), and a reader for after the load: the ready-time overhead
                            "free_before_raw": free_before_load(machine, None), "read_free_mib": (lambda: free_before_load(machine, None)),
                            "mmproj": bool(arg_after(cmd, "--mmproj", "-mm")),          # critic 818d126c M1: a projector's buffers are not llama's overhead
                            # the exit-table gap is learned only on the first load against the figure the plan used (a retry re-reads the memory; a projector's memory is not
                            # llama's) and only on the stock engine without a GPU cache: the plugin's long-prompt block and llama.cpp's cache banks are allocated after load and
                            # would read as overhead (the plan counts them itself). The ready-time gap (learn_ready_gap) keeps the same engine rule.
                            "free_plan_mib": free_plan if (runs[0] == 1 and engine == "stock" and not arg_after(cmd, "--mmproj", "-mm")
                                                           and "--moe-cache-mib" not in cmd) else None,
                            "free_source": getattr(a, "plan_free_source", None), "planned_compute": getattr(a, "planned_compute", None),
                            # LAUNCHER-1592 B': after the load, this build's own fit figure for the same plan is stored beside it (a later new kit compares its own with it)
                            "fit_probe": None if (getattr(a, "exact", False) or not fit_probe) else fit_probe_for(ls, model, int(arg_after(cmd, "-c", "--ctx-size") or ctx), kv_key(cmd), fa_key(cmd, "auto"),
                                                                              device=fit_device_for(a), pin=None),
                            "fit_recipe": None if getattr(a, "exact", False) else fit_recipe_now(fit_device_for(a), None),
                            "say": (lambda t: say(t, err=True))})
    return make


OFFLOAD_RE = re.compile(r"load_tensors: offloaded ([0-9]+)/([0-9]+) layers to GPU")


def offload_readback_line(gpu_layers, total_layers, ngl_planned, n_cpu_moe=None):
    """LAUNCHER-1561 (R16 'compare what ran'): a run without the plugin (stock llama-server, a dense model whose layers llama.cpp's --fit places) has no placement in the plan:
    the number of layers on the GPU is what the server printed at load. Returns the line, or None."""
    if gpu_layers is None or not total_layers:
        return None
    return (f"njae: placement that ran (read from the server log): {gpu_layers} of {total_layers} layers on the GPU, {total_layers - gpu_layers} on the CPU"
            + (f"; the plan asked for -ngl {ngl_planned}" if ngl_planned else "; the plan sets no -ngl (llama.cpp's --fit places the layers by the GPU memory free at that moment)")
            # LAUNCHER-1675 (n1224engpick): "41 of 41 on the GPU, 0 on the CPU" with --n-cpu-moe 4 read as if no experts ran on the CPU; llama.cpp counts whole layers
            + (f"; the experts of {n_cpu_moe} of them stay on the CPU (--n-cpu-moe {n_cpu_moe}; llama.cpp's count is whole layers)" if n_cpu_moe and int(n_cpu_moe) > 0 else ""))


MOE_ROW_RE = re.compile(r"memory_breakdown_print: \|\s+- MOE_CACHE\s+\|\s*([0-9]+)\s*=\s*([0-9]+)")


def placement_readback_line(held_mib, per_layer_mib, n_layers, planned_ncmoe):
    """LAUNCHER-1564 (R22, R16 'compare what ran'): the plugin places expert layers itself (its cache placeholder), so the plan's --n-cpu-moe is not always what runs (Inkling 2 Mini 4k on
    the PC: plan 0, server 5). The server's own memory projection at load has a MOE_CACHE row: the expert weights the plugin holds in host memory. That divided by one expert layer's
    size is the number of expert layers on the CPU side. Returns the line to print, or None when a figure is missing. An estimate ('about'): the projection is llama's, not a per-layer list."""
    if not held_mib or not per_layer_mib or not n_layers:
        return None
    k = held_mib / per_layer_mib
    differs = planned_ncmoe is None or abs(k - float(planned_ncmoe)) >= 1.0
    return (f"njae: placement that ran (read from the server's memory projection at load): the plugin holds {held_mib:.0f} MiB of expert weights in host memory = about {k:.1f} of "
            f"{n_layers} expert layers on the CPU side" + (f"; the plan said --n-cpu-moe {planned_ncmoe}" + (" (differs: the plugin's own placement decides, the plan's number is a placeholder here)" if differs else "")
                                                         if planned_ncmoe is not None else ""))


STOP_ASKED = False        # a SIGTERM reached the launcher during this run_child call (reset at its start): no retry starts after it
SYSD_GRACE_S = 10.0       # DeepSeek d290e818 item 1 / b0d5c451 item 2: a SIGTERM whose source could not be read waits this long for the server to end on systemd's own stop


def dense_placement_line(buf_lines, who="llama.cpp's --fit"):
    """DENSE-PLACE: the start line that says where llama.cpp's --fit put a dense model, from the load's buffer lines (planner/real_room.py parse_load_buffers): layers on the GPU,
    model weights in GPU memory and in system RAM (the token embedding always stays in RAM). None when no buffer line was seen."""
    try:
        planner_path()
        import real_room as rr
        b = rr.parse_load_buffers(buf_lines)
    except Exception:
        return None
    if not b:
        return None
    # a figure the log did not give says "not recorded", never 0 (critic 7d636f2a low 2: a log with only a compute-buffer line read as 0 MiB of weights and KV)
    mib = lambda *v: "not recorded" if all(x is None for x in v) else f"{sum(x or 0.0 for x in v):.0f} MiB"
    gm, cm = b["gpu"].get("model"), b["cpu"].get("model")
    off = b.get("offloaded")
    layers = f"{off[0]} of {off[1]} layers on the GPU, " if off else ""
    return (f"njae: {who} placed this dense model: {layers}weights in GPU memory {mib(gm)} and in system RAM {mib(cm)} "
            f"(the token embedding stays in RAM by design; more than that in RAM means part of the model runs on the CPU and decodes slower); "
            f"KV cache {mib(b['gpu'].get('kv'), b['cpu'].get('kv'))}, compute buffers on the GPU {mib(b['gpu'].get('compute'))}")


_CHILD = threading.local()


def stop_child_safely(p, grace=10.0):
    """Codex critic 12-15 fix 2: terminate, then kill, then reap, and a Ctrl-C (or any exception) during this cleanup neither skips the kill nor replaces the error being
    handled: a further Ctrl-C only shortens the wait for the SIGTERM."""
    end = time.monotonic() + grace
    termed = killed = False
    for _ in range(1000000):
        try:
            if p.poll() is not None:
                return
            if not termed:
                termed = True
                p.terminate()
            elif not killed and time.monotonic() >= end:
                killed = True
                p.kill()
            time.sleep(0.05)
        except KeyboardInterrupt:
            end = 0.0            # a second Ctrl-C: no more waiting for SIGTERM
        except OSError:
            return


def soft_stop(p):
    """TOOLS-2065: the clean stop of llama-server. Windows: Ctrl+Break to its own process group (server.cpp:407 shuts down on it and runs its exit path);
    terminate() there is TerminateProcess, used only when the break cannot be sent (no console shared with the server). Elsewhere SIGTERM, as before."""
    if WINDOWS:
        try:
            os.kill(p.pid, signal.CTRL_BREAK_EVENT)
            return
        except (OSError, AttributeError):
            pass
    p.terminate()


def _sig_int(h):
    """Set the Ctrl-C handler, and on Windows the Ctrl+Break one with it (LAUNCHER-1787, critic c18560aa F1): the spawn hold (LAUNCHER-1431) then
    counts a Ctrl+Break exactly as a Ctrl-C, so a break inside Popen never leaves an unnamed llama-server behind."""
    signal.signal(signal.SIGINT, h)
    if WINDOWS and hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _counting_break(h))


BREAKS = [0]      # TOOLS-2065 (critic 270025aa): console Ctrl+Breaks seen by this launcher
def _counting_break(h):
    """TOOLS-2065: a console Ctrl+Break reaches every process on the console whatever its group, llama-server too: counted, so fwd_int does not pass it on
    (a second one force-exits the server, server.cpp:41-46); a Ctrl-C, which the server's own group ignores, is passed on."""
    def hb(n, f):
        BREAKS[0] += 1
        return h(n, f)
    return hb


class _ExitKeys:
    """LAUNCHER-1788 (critic 4c8d7bf3 F4): once the server has exited, a stop key (Ctrl-C, or Ctrl+Break on Windows) no longer raises at once, so it
    cannot cut the exit work (the exit line, the load record, the plan file's removal at exit). The first such key is only counted; a second one raises, so a
    launcher stuck in its exit work can still be forced out. A later spawn (guard_child) takes the default handler back, and a counted key stops that spawn."""
    def __init__(self):
        self.n = 0
    def __call__(self, signum, frame):
        self.n += 1
        if self.n >= 2:
            raise KeyboardInterrupt


EXIT_KEYS = _ExitKeys()


def exit_keys_on():
    """From here on (the server has exited) the first stop key is only counted (EXIT_KEYS). Main thread only, and only over the default handler."""
    if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGINT) is signal.default_int_handler:
        EXIT_KEYS.n = 0
        _sig_int(EXIT_KEYS)


def exit_keys_off():
    """Before a new spawn: the default handler is back; a key counted since the last server exited stops this spawn (KeyboardInterrupt)."""
    if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGINT) is EXIT_KEYS:
        n, EXIT_KEYS.n = EXIT_KEYS.n, 0
        _sig_int(signal.default_int_handler)
        if n:
            raise KeyboardInterrupt


def guard_child(f):
    """LAUNCHER-1431: an exception out of run_child_once (a thread that cannot start, say) leaves neither llama-server running nor the Ctrl-C hold handler installed."""
    @functools.wraps(f)
    def run(*args, **kwargs):
        exit_keys_off()                        # LAUNCHER-1788: a retry's spawn gets the default handler back (and a key counted since the last exit stops it)
        before = signal.getsignal(signal.SIGINT)
        _CHILD.p = None
        try:
            return f(*args, **kwargs)
        except BaseException:
            p = _CHILD.p
            if threading.current_thread() is threading.main_thread() and before is signal.default_int_handler and signal.getsignal(signal.SIGINT) is not EXIT_KEYS:
                _sig_int(before)      # LAUNCHER-1788 F1: never over EXIT_KEYS (the server has exited; it stays until the next spawn). The hold handler goes first: a Ctrl-C during the cleanup is then seen (and shortens the wait) instead of swallowed
            if p is not None:
                stop_child_safely(p)
            raise
        finally:
            if threading.current_thread() is threading.main_thread() and before is signal.default_int_handler and signal.getsignal(signal.SIGINT) is not EXIT_KEYS:
                _sig_int(before)
    return run


WATCH_OFF = []        # LAUNCHER-1744: "--no-vram-watch" / "--no-stall-watch" as given on this command line


def watches_start(cmd, env, p, seen, port, windows=None, thread=True, http_get=None, others=None, sampler=None, sleep=None, clock=None):
    """LAUNCHER-1744: the GPU spill watch (Windows; planner/vram_watch.py) and the stall heartbeat (every platform; planner/stall_watch.py) for a running server. Both warn only.
    seen["watch_feed"]: the functions the reader thread gives every server line; seen["vram_state"]: the spill watch's state (its summary is said at the end).
    windows, thread, http_get, others, sampler, sleep and clock are for tests. Never raises."""
    windows = WINDOWS if windows is None else windows
    feeds = []
    seen["watch_feed"] = feeds
    try:
        planner_path()
        import vram_watch as vw
        import stall_watch as sw
    except Exception as e:
        say(f"njae: GPU spill watch and stall heartbeat: not started ({type(e).__name__}: {e})", err=True)
        return None
    alive = lambda: p.poll() is None
    sayw = lambda m: say(m, err=True)
    cmds = [str(x) for x in cmd]
    try:
        gpu = not ("--device" in cmds and arg_after(cmds, "--device") == "none")
        if windows and gpu:
            pinned = vw.Pinned()
            seen["pinned"] = pinned                # also read by the opt-in paging watch (real_room.watch_room, plan F3), so fed with the spill watch off too
            feeds.append(pinned.feed)
            if vw.enabled(WATCH_OFF):
                st = {}
                seen["vram_state"] = st
                def ready_v():
                    if not seen.get("ready"):
                        return False
                    if "said" not in st:           # llama.cpp's pinned buffers are all printed by now (the ready line of LAUNCHER-1716 came before ready)
                        st["said"] = True
                        pinned_now(seen)
                        sayw(vw.start_line(True, True, pinned.known, plugin=bool(pinned.plugin_mib)))
                    return True
                def others_now():
                    import gguf_plan as gp
                    return gp.others_dedicated_mib(gp.counters_text(), exclude_pid=p.pid, luid=REAL_ROOM.get("luid"))      # ENGINE-1876 (review item 11): this card only
                vw.start(p.pid, sayw, alive, ready_v, pinned, thread=thread, room_mib=REAL_ROOM.get("room_mib"), total_mib=REAL_ROOM.get("total_mib"), ncmoe=arg_after(cmds, "--n-cpu-moe", "-ncmoe"),
                         luid=REAL_ROOM.get("luid"), plan_over_mib=PLAN_OVER_MIB[0],      # LAUNCHER-1932: the launcher's own over-room estimate (dense warn-only line), for the at-start check
                         others=others or others_now, state=st, sampler=sampler, sleep=sleep, clock=clock,
                         demand=({"room": REAL_ROOM, "cache_dir": CACHE_DIR} if REAL_ROOM.get("device") else None))     # LAUNCHER-1839 part 1: the run-side demand record (kind b); no device (learning off): none
            else:
                sayw(vw.start_line(True, False))
        if port:
            if sw.enabled(WATCH_OFF):
                try:
                    ub = int(arg_after(cmds, "-ub", "--ubatch-size") or 512)
                except ValueError:
                    ub = 512
                w = sw.StallWatch(ub=ub)
                sleep_s = arg_after(cmds, "--sleep-idle-seconds")
                if sleep_s is not None and str(sleep_s).strip() != "-1":
                    # critic F1 (compact-1 on 79add7c3): /slots waits for a sleeping server to wake (b13565 server-context.cpp get_slots: create_response() without
                    # bypass_sleep) and resets its idle clock, so a poll would wake it and keep it awake: no /slots requests when the user asked for idle sleep.
                    w.start_log_only(f"--sleep-idle-seconds {sleep_s}: a /slots request would wake the server and keep it awake")
                key = arg_after(cmds, "--api-key") or (env or {}).get("LLAMA_API_KEY") or (env or {}).get("LLAMA_ARG_API_KEY")
                get = http_get or (lambda: http(f"http://127.0.0.1:{port}/slots", api_key=key, timeout=sw.SLOTS_TIMEOUT_S))
                feeds.append(lambda line: w.feed_log(time.monotonic(), line))
                seen["stall_watch"] = w
                sw.start(w, get, sayw, alive, lambda: seen.get("ready"), thread=thread, sleep=sleep, clock=clock)
            else:
                sayw(sw.start_line(False))
    except Exception as e:
        say(f"njae: GPU spill watch / stall heartbeat: stopped at start ({type(e).__name__}: {e})", err=True)
    return True


def pinned_now(seen):
    """LAUNCHER-1744: the server's pinned host buffers in MiB (llama.cpp's _Host lines + the plugin's total), or None when not known (no buffer sizes at this log level,
    or not ready yet). seen["pinned"] is fed by the reader thread (watches_start)."""
    pin = seen.get("pinned")
    if pin is None or not seen.get("ready"):
        return None
    if not getattr(pin, "llama_set", False):
        pin.set_llama(seen.get("host_buf") or [], bool(seen.get("any_buf")))
        pin.llama_set = True
    return pin.total() if pin.known else None


def watches_end(seen):
    """LAUNCHER-1744 V2-5: the spill watch's summary line when the server ends (by itself, a crash, or a stop we asked for). Never raises."""
    try:
        planner_path()
        import vram_watch as vw
        ln = vw.summary_line(seen.get("vram_state"))
        if ln:
            say(ln, err=True)
    except Exception:
        pass


@guard_child
def run_child_once(cmd, env, port=None, expect_plugin=False, mem_limit=None, allow_sleep=False, final=False, mtp_added=None, probe=None):
    """_run_child_once with the keep-awake helper (and its check thread) always stopped, also when the run ends in an exception (LAUNCHER-1967 F3)."""
    cmd, release_awake, awake_note = keep_awake(cmd, allow_sleep, say)
    if awake_note:
        say(awake_note)
    try:
        return _run_child_once(cmd, env, port, expect_plugin, mem_limit, allow_sleep, final, mtp_added, probe, release_awake)
    finally:
        release_awake()


def _run_child_once(cmd, env, port, expect_plugin, mem_limit, allow_sleep, final, mtp_added, probe, release_awake):
    """Run llama-server as a child (so helper threads can keep working), pass Ctrl-C / SIGTERM on and return its exit code.
    The child dies with the launcher. Its log is passed through; when the plugin was meant to load and the server becomes ready without a single
    'njae:' line, a warning says it is running stock (found on the MSI Claw, 2026-10-15: the plugin failed to load and nothing said so)."""
    rec, hide_extra = None, False
    if _LOAD_RECORDER[0]:
        try:
            rec = _LOAD_RECORDER[0](cmd)
        except Exception:
            rec = None
    place_watch = DENSE_PLACEMENT_WATCH[0] and "--device none" not in " ".join(cmd)
    if (rec is not None or place_watch) and not user_set_log_verbosity(cmd, env):
        # llama-server prints its buffer sizes (and 'offloaded N/M layers') only at verbosity 4: raised through the environment (the command stays as planned), the extra
        # lines are kept off the terminal. DENSE-PLACE: a dense --fit plan too, so its placement is shown and the LAUNCHER-983 offload warning can fire
        env, hide_extra = dict(env, LLAMA_ARG_LOG_VERBOSITY="4"), True
    kw = {"env": env, "stderr": subprocess.PIPE}
    low = env.get("MOE_CACHE_LEAVE_ROOM", "0") not in ("", "0")       # --leave-room: the user's own programs come first
    own_group = sys.platform.startswith("linux")
    sysd_group = own_group and systemd_kills_group()      # read before the server starts: the SIGTERM handler below must be in place at once
    if own_group:
        kw["preexec_fn"] = (lambda: _own_group_linux(low))
    elif WINDOWS:     # TOOLS-2065: its own process group (as Linux's own session), so a stop is Ctrl+Break and llama-server runs its exit path, never TerminateProcess first
        kw["creationflags"] = 0x00000200 | (0x00004000 if low else 0)      # CREATE_NEW_PROCESS_GROUP | BELOW_NORMAL_PRIORITY_CLASS with --leave-room
    held = [0]                         # LAUNCHER-1431: a Ctrl-C between the spawn and the wait loop below is only counted here and handled in the loop, or the launcher would leave the server behind
    hold = threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGINT) is signal.default_int_handler
    if hold:
        def hold_int(sig, frame):
            held[0] += 1
        _sig_int(hold_int)
    try:
        prof_path = env.get("MOE_CACHE_PROFILE") if expect_plugin and not WINDOWS else None     # LAUNCHER-1630: was the plugin's profile written at exit?
        prof_before = file_mtime(prof_path)
        prof_at_stop = [None]
        def _mark_prof_at_stop():
            if prof_path and prof_at_stop[0] is None:
                prof_at_stop[0] = file_mtime(prof_path)
        if rec is not None and callable(getattr(rec, "ctx", {}).get("read_free_mib")):
            try:
                rec.ctx["free_before_raw"] = rec.ctx["read_free_mib"]()      # LAUNCHER-1690 critic O4: the free figure read just before the server starts
            except Exception:
                pass
        refuse_cwd_backends(cmd[0])
        p = _CHILD.p = subprocess.Popen(cmd, **kw)
        OWN_SERVER_PIDS.add(p.pid)        # MULTIMODEL-003: never counted as "another" llama-server by a later check of this launcher
    except BaseException:
        if hold:
            _sig_int(signal.default_int_handler)
        raise
    # term["at"]: monotonic time at which a SIGTERM is passed on; "sent": when it was (at most one forward per run, DeepSeek b0d5c451 item 4); "asked": a
    # SIGTERM came; "kill": a later SIGTERM asked for the kill (DeepSeek 73a87bcd item 2); "why": why the launcher killed it (said once, by say_exit).
    # Only the main thread signals or polls the server (b0d5c451 item 1); the decide thread sets "at" and prints, and never signals the server
    term = {"at": None, "sent": None, "asked": False, "kill": False, "why": None}
    escalated = [False]                # True once the launcher itself terminated or killed the server (a graceful exit after Ctrl-C or SIGTERM stays silent)
    def note(msg):
        try:
            say(msg, err=True)
        except Exception:              # stderr gone (closed pipe, no console): the stop goes on without its line (DeepSeek 73a87bcd item 1)
            pass
    def forward_term():
        """Main thread only (the wait loop, or the SIGTERM handler on the plain path): passes a pending SIGTERM on, once; a server that has not exited
        STOP_KILL_S later, or when a second SIGTERM asked for it, is killed (DeepSeek 73a87bcd item 2)."""
        try:
            if term["at"] is not None and term["sent"] is None and time.monotonic() >= term["at"]:
                term["sent"] = time.monotonic()
                if p.poll() is None:
                    soft_stop(p)
            elif term["sent"] is not None and p.poll() is None and (term["kill"] or time.monotonic() - term["sent"] > STOP_KILL_S):
                term["why"] = "a second SIGTERM came" if term["kill"] else f"it did not exit {STOP_KILL_S:g} s after the SIGTERM"
                p.kill()
                escalated[0] = True
                term["sent"], term["kill"] = float("inf"), False        # once; the line comes from say_exit (DeepSeek aaef9082 item 2)
        except OSError:
            pass
    def stop(sig, frame):
        global STOP_ASKED
        STOP_ASKED = True
        if term["asked"]:
            if term["sent"] is not None and time.monotonic() - term["sent"] >= STOP_REPEAT_S:
                term["kill"] = True                                    # the main loop kills it within a second and says so
            return
        term["asked"] = True
        _mark_prof_at_stop()
        if not sysd_group:
            term["at"] = time.monotonic()
            forward_term()
            return
        def decide():
            """DeepSeek d290e818 item 1: only systemd's own stop of a KillMode=control-group unit also signals llama-server; any other SIGTERM (kill <pid>,
            the on-demand idle stop) is passed on. State unreadable: the server gets SYSD_GRACE_S to end on systemd's signal, then it is passed on.
            Only decides: the main loop sends (item 1) and says nothing else to the server."""
            st = systemd_stopping(sysd_group)
            if st is True:
                note("njae: SIGTERM: systemd is stopping this unit and signals llama-server itself; not passed on")
            elif st is False:
                term["at"] = time.monotonic()
                note("njae: SIGTERM: not a systemd stop of this unit (unit still active): passed on to llama-server")
            else:
                term["at"] = time.monotonic() + SYSD_GRACE_S
                note(f"njae: SIGTERM: this unit's state could not be read: llama-server gets {SYSD_GRACE_S:g} s to end on systemd's stop, then it is passed on")
        threading.Thread(target=decide, daemon=True).start()
    if not WINDOWS:
        signal.signal(signal.SIGTERM, stop)        # at once after the start (DeepSeek d290e818 item 4): a SIGTERM from here on reaches the server
    else:
        def win_stop():
            """LAUNCHER-1765: the GUI / on-demand stop (named event) instead of TerminateProcess on this launcher: save request, then the SIGTERM
            path's own forward (the main loop terminates llama-server, kills it STOP_KILL_S later); this launcher lives on for its exit work."""
            global STOP_ASKED
            STOP_ASKED = True
            if term["asked"]:
                return
            term["asked"] = True
            note("njae: stop asked (control page or on-demand listener): the usage profile is saved, then llama-server is stopped")
            if env.get("MOE_CACHE_PROFILE") and p.poll() is None:
                win_request_save(p.pid, env["MOE_CACHE_PROFILE"], timeout=30, proc=p)
            term["at"] = time.monotonic()
        import moe_cache_stopevent
        moe_cache_stopevent.listen(win_stop)
    brk_seen = [BREAKS[0]]
    def fwd_int():
        """SERVER-1375: on Linux the server is in its own session, so the terminal's Ctrl-C does not reach it: the launcher passes each one on.
        TOOLS-2065: on Windows its own process group ignores the console's Ctrl-C, so each one is passed on as Ctrl+Break (llama-server treats both alike)."""
        if WINDOWS and BREAKS[0] != brk_seen[0]:
            brk_seen[0] = BREAKS[0]          # a Ctrl+Break: the console gave it to llama-server too; one sent to our group only reaches it after STOP_TERM_S (escalate)
            return
        if own_group or WINDOWS:
            try:
                if p.poll() is None:
                    soft_stop(p) if WINDOWS else p.send_signal(signal.SIGINT)
            except OSError:
                pass
    if env.get("MOE_CACHE_GPU_MEM_LOG", "") not in ("", "0"):         # R2-06, default off: dedicated / shared GPU memory of llama-server, once a second
        try:
            planner_path()
            from gguf_plan import start_gpu_mem_log
            start_gpu_mem_log(p.pid, lambda m: say(m, err=True), WINDOWS, env, lambda: p.poll() is None)
        except Exception:
            pass
    if WINDOWS:
        try:
            _kill_with_parent_windows(p, mem_limit)
        except Exception as e:
            say(f"njae: warning: could not tie llama-server to the launcher ({e})", err=True)
    if WINDOWS and env.get("MOE_CACHE_PROFILE"):
        def save_now_and_then():      # closing the console window kills llama-server: keep at most 10 minutes of learning unsaved
            while p.poll() is None:
                time.sleep(600)
                if p.poll() is None:
                    win_request_save(p.pid, env["MOE_CACHE_PROFILE"], timeout=0)
        threading.Thread(target=save_now_and_then, daemon=True).start()
    vk_dev = arg_after(cmd, "--device", "-dev") or next((str(x).split("=", 1)[1] for x in cmd if str(x).startswith(("--device=", "-dev="))), None) or env.get("LLAMA_ARG_DEVICE")
    seen = {"plugin": False, "disabled": "", "last": "", "ready": False, "oom": False, "vk_device": vk_dev}
    try:
        seen["guard"] = start_commit_guard(p, env, loading=lambda: not seen["ready"])       # LAUNCHER-991
    except Exception as e:
        say(f"njae: warning: the memory guard did not start ({e})", err=True)
    try:
        start_ram_note(p, env)       # LAUNCHER-1145: read-only note when this server squeezes the RAM
    except Exception:
        pass
    def pump():
        out = getattr(sys.stderr, "buffer", None)
        planner_path()
        from load_record import LineFilter
        shown = LineFilter()
        plugin_held_mib = [None]
        for line in iter(p.stderr.readline, b""):
            for f in seen.get("watch_feed") or ():         # LAUNCHER-1744: the spill watch's pinned lines, the heartbeat's progress and device-lost lines
                try:
                    f(line)
                except Exception:
                    pass
            if b"ggml_" in line:
                try:
                    note_backend_line(line.decode(errors="replace"), seen)       # LAUNCHER-1630: which backend and devices ran (the driver-crash line is for one case only)
                except Exception:
                    pass
            if not expect_plugin and not seen.get("offload_said"):
                try:
                    om = OFFLOAD_RE.search(line.decode(errors="replace"))
                    if om:
                        seen["offload_said"] = True
                        ng = arg_after(cmd, "-ngl", "--gpu-layers", "--n-gpu-layers")
                        ln = offload_readback_line(int(om.group(1)), int(om.group(2)), ng, arg_after(cmd, "--n-cpu-moe", "-ncmoe"))
                        if ln:
                            say(ln, err=True)
                except Exception:
                    pass
            if expect_plugin:
                try:
                    mm = MOE_ROW_RE.search(line.decode(errors="replace"))
                    if mm:
                        plugin_held_mib[0] = float(mm.group(2))         # the expert weights the plugin holds (MiB): the last projection before the load is the one that ran
                    elif b"model loaded" in line and plugin_held_mib[0] and not seen.get("placement_said"):
                        seen["placement_said"] = True
                        mp = arg_after(cmd, "-m", "--model")
                        lay = None
                        if mp:
                            planner_path()
                            import gguf_plan
                            lay = gguf_plan.model_layout(mp)
                        if lay and lay.get("expert_bytes_per_layer"):
                            nc = arg_after(cmd, "--n-cpu-moe", "-ncmoe")
                            ln = placement_readback_line(plugin_held_mib[0], lay["expert_bytes_per_layer"] / 1048576, lay["n_layers"], int(nc) if nc and str(nc).isdigit() else None)
                            if ln:
                                say(ln, err=True)
                except Exception:
                    pass
            if rec is not None:
                try:
                    rec.feed(line)
                    if b"model loaded" in line:
                        _ent = rec.finish()                 # the load's figures, kept even when the server is killed later
                        threading.Thread(target=learn_ready_gap, args=(rec,), daemon=True).start()     # LAUNCHER-1690: never on the reader thread
                        _pc, _real = rec.ctx.get("planned_compute"), ((_ent or {}).get("buffers") or {}).get("compute_mib")
                        if _pc and _real and not seen.get("compute_said"):
                            seen["compute_said"] = True          # LAUNCHER-1592 B' (R22): a plan sized from another build's load says how it compared with the real one
                            _d = _pc[0] - float(_real)
                            say(f"njae: compute buffer: planned at the first sizing {_pc[0]:.0f} MiB ({_pc[1]}), this load's real figure {float(_real):.0f} MiB ({_d:+.0f} MiB)"
                                + ("" if _d >= -0.01 * float(_real) else ": the plan was LOW, the card may be over-filled; the next start of this build plans with its own figure"), err=True)
                        if rec.note and not getattr(rec, "note_said", False):     # LAUNCHER-1480 (R22): a load whose buffer sizes were not stored as planned says so, once
                            rec.note_said = True
                            say(f"njae: load record: {rec.note}", err=True)
                except Exception:
                    pass
            try:                                # LAUNCHER-1716: llama.cpp's pinned host buffers, said once at ready (chainkit's spill tool subtracts them, TOOLS-1721)
                if b"buffer size" in line:
                    seen["any_buf"] = True
                    if b"_Host" in line:
                        seen.setdefault("host_buf", []).append(line)
                elif b"model loaded" in line and not seen.get("host_said"):
                    seen["host_said"] = True              # N1 (critic 28d12a42): always one line at ready, 0 or "not known" when no pinned buffer was printed
                    planner_path()
                    import load_record as _lr
                    say(_lr.host_pinned_ready_line(seen.get("host_buf") or [], bool(seen.get("any_buf"))), err=True)
            except Exception:
                pass
            if place_watch and b"model loaded" in line and not seen.get("place_said"):
                seen["place_said"] = True
                who = DENSE_PLACEMENT_WATCH[0] if isinstance(DENSE_PLACEMENT_WATCH[0], str) else "llama.cpp's --fit"          # LAUNCHER-1916: whose placement it was
                pl = dense_placement_line(seen.get("buf", []), who)
                say(pl or (f"njae: {who} chose the layer split, but llama-server printed no buffer sizes (verbosity set by you, or an older build): "
                           "the split is not shown"), err=True)
            # a verbosity-4 line the user did not ask for (it was fed to the recorder above) is not printed; the checks below still read every line
            if out is not None and not (hide_extra and not shown.show(line.decode(errors="replace"))):
                try:
                    out.write(line); out.flush()
                except (OSError, ValueError):
                    out = None          # our own stderr is gone (closed pipe, no console): keep draining, or llama-server blocks in its next log write
            if GPU_OOM_RE.search(line.decode(errors="replace")):
                seen["oom"] = True
            # LAUNCHER-1433: an MTP server that came up and then runs out of GPU memory in a request keeps running but fails that request (and often the next
            # ones). Said once; stored so the next start with this plan takes one more CPU layer (load_record.save_served_oom). No restart from here.
            # Vulkan's text only (served_oom_line); CUDA / ROCm say it differently and are not caught here (untested there, and on Windows). Any graph's failure
            # counts, the target's own too (conservative: one more CPU layer). Limits: one served entry per plan key (a failure with another draft micro-batch
            # replaces it); it does not expire on free-memory change, only by age (EDGE_MAX_AGE_DAYS); a user --n-cpu-moe only skips the stage that applies it, the entry stays stored.
            if seen["ready"] and not seen.get("served_oom") and served_oom_line(line):
                _is_mtp = mtp_in_args(cmd, env)
                _unk = None if _is_mtp else mtp_head_unchecked(cmd, env)
                if _is_mtp or _unk:
                    seen["served_oom"] = True
                    saved = False
                    if rec is not None and _is_mtp:           # the stored layer is an MTP-draft fact: not stored for a draft that is not known to be an MTP head (it could be the target's own failure)
                        try:
                            saved = rec.served_oom()
                        except Exception:
                            saved = False
                    say(("njae: MTP ran out of GPU memory while serving" if _is_mtp else f"njae: the GPU ran out of memory while serving, with a draft model (-hfd {_unk}) that was not checked for an MTP head (not found in the launcher's HF cache)")
                        + ": this request failed and later ones may too. " + mtp_off_advice(cmd, env, launcher_added=bool(mtp_added))
                        + (", or restart: the next start with this plan takes one more expert layer on the CPU unless you set --n-cpu-moe" if saved else ""), err=True)
            if b"buffer size" in line or b"offloaded " in line:           # LAUNCHER-1131: the load's own buffer lines (a measurement of this plan)
                seen.setdefault("buf", []).append(line.decode(errors="replace").strip()) if len(seen.get("buf", ())) < 400 else None
            cpn = None if EXPECT_CPU_WORK[0] else cpu_placement_note(line, cpu_run=("--device none" in " ".join(cmd) or " -ngl 0 " in " ".join(cmd) + " "))
            if cpn and cpn[0] not in seen.setdefault("cpuplace", set()):
                seen["cpuplace"].add(cpn[0])
                say(cpn[1], err=True)
            if GGML_ABORT_RE.search(line.decode(errors="replace")):
                seen["kvabort"] = line.decode(errors="replace").strip()[-200:] or True       # the matched line, so the retry can say which abort it answered
            if b"purging slot" in line and not seen.get("purge"):
                pn = slot_purge_note(line.decode(errors="replace"))
                if pn:
                    seen["purge"] = True
                    say(pn, err=True)
            if b"moe-cache:" in line or b"njae:" in line:
                seen["plugin"] = True
                seen["last"] = line.decode(errors="replace").strip()
                if "long-prompt block" in seen["last"]:      # ENGINE-1616 (issue 4): which block path this start took, quoted if its start check fails
                    bl = seen.setdefault("blocklines", [])
                    if len(bl) < 6 and seen["last"][:200] not in bl:
                        bl.append(seen["last"][:200])
                note = slow_path_note(seen["last"])
                if note and note[0] not in seen.setdefault("slow", set()):
                    seen["slow"].add(note[0])
                    say(note[1], err=True)
                if plugin_off_line(line):
                    seen["disabled"] = line.decode(errors="replace").strip()
    pump_t = threading.Thread(target=pump, daemon=True)
    pump_t.start()
    room_watch_start(rec, cmd, p.pid, seen, lambda: p.poll() is None)      # LAUNCHER-1131 paging detector and load measurement; LAUNCHER-1690 the Windows overhead
    watches_start(cmd, env, p, seen, port)                                 # LAUNCHER-1744: GPU spill watch (Windows) and stall heartbeat, warn only
    if port:
        def check():       # seen["ready"] for every engine (LAUNCHER-1045 needs it for stock runs too); the plugin warnings only when the plugin was meant to load
            while True:    # no cap: a model that loads in 20 minutes is ready then, and a crash hours later must not look like "never came up"
                if p.poll() is not None:
                    return
                if healthy(port):
                    seen["ready"] = True
                    if probe and not probe_check(probe, seen, p):         # ENGINE-1617: garbage answer: the server was stopped, the caller decides the restart
                        return
                    if not expect_plugin:
                        return
                    time.sleep(1)
                    if seen["disabled"]:
                        say(f"njae: WARNING: the plugin loaded but disabled itself ({seen['disabled']}): llama-server runs stock", err=True)
                    elif not seen["plugin"]:
                        say("njae: WARNING: the plugin did not load: llama-server is running stock llama.cpp. Likely causes: the plugin library "
                            "does not match this llama-server's ggml version (API 2 vs 3), a wrong NJAE_LIB path, or (preload method) a llama-server "
                            "without shared ggml libraries. Run: njae check MODEL --llama-server ...", err=True)
                    return
                time.sleep(1)
        threading.Thread(target=check, daemon=True).start()
    if sysd_group:
        say("njae: this systemd unit has KillMode=control-group (installed before v0.3.10): systemd stops llama-server itself, so the launcher does not "
            "pass systemd's stop on (other SIGTERMs still are). Install the unit again (on-demand --install-autostart, or add KillMode=mixed to your own unit) for a clean stop", err=True)
    saved = False
    first_int = [None, 0]              # audit 2026-12-06 row 9: time of the first Ctrl-C, and how many came
    def escalate():
        """After a Ctrl-C the child got the same signal and may still be saving: it gets time. A second Ctrl-C (or 30 s after the first) terminates it, a third (or 45 s) kills it:
        a server that ignores the signal can always be stopped from here."""
        try:
            if p.poll() is not None or not first_int[0]:
                return
            waited = time.monotonic() - first_int[0]
            if first_int[1] >= 3 or waited > STOP_KILL_S:
                p.kill(); escalated[0] = True
            elif (first_int[1] >= 2 or waited > STOP_TERM_S) and not escalated[0]:
                soft_stop(p); escalated[0] = True          # once (Windows: Ctrl+Break, TOOLS-2065): a server that handles it gets its cleanup time until the kill threshold
        except OSError:
            pass
        except KeyboardInterrupt:          # another Ctrl-C while signalling: counted, and the next look escalates further
            first_int[1] += 1
            fwd_int()
    while True:
        try:
            try:
                if hold:                           # from here a Ctrl-C raises inside this try again; the ones held during setup are raised now
                    hold = False
                    _sig_int(signal.default_int_handler)
                    if held[0]:
                        first_int[1] += held[0] - 1
                        raise KeyboardInterrupt
                rc = p.wait(timeout=1)             # never an unbounded wait: on Windows Ctrl-C cannot interrupt WaitForSingleObject, and after a first Ctrl-C the time limits above must act
                break
            except subprocess.TimeoutExpired:
                forward_term()
                escalate()
            except KeyboardInterrupt:      # the child got the same Ctrl-C (Linux: passed on by fwd_int); wait for it to finish
                _mark_prof_at_stop()
                first_int[0] = first_int[0] or time.monotonic()
                first_int[1] += 1
                fwd_int()
                try:
                    if WINDOWS and env.get("MOE_CACHE_PROFILE") and not saved and p.poll() is None:
                        saved = True           # Windows may end the server without its save at exit: ask for the save first (at most 30 s)
                        win_request_save(p.pid, env["MOE_CACHE_PROFILE"], timeout=30, proc=p)
                except KeyboardInterrupt:      # a second Ctrl-C (also inside poll()): stop waiting for the save, count it
                    first_int[1] += 1
                    fwd_int()
                escalate()
                continue
        except KeyboardInterrupt:          # a Ctrl-C that landed inside a handler or between two lines of the loop: counted like any other, the next pass escalates
            _mark_prof_at_stop()
            first_int[0] = first_int[0] or time.monotonic()
            first_int[1] += 1
            fwd_int()
    if first_int[1] or term["asked"]:
        exit_keys_on()                 # LAUNCHER-1788: a stop was asked, so no retry follows: a further key no longer cuts the exit work below
    if prof_path:
        base_mtime = prof_at_stop[0] if prof_at_stop[0] is not None else prof_before
        seen["profile"] = (base_mtime, file_mtime(prof_path))
    seen["user_stop"] = bool(first_int[1]) or term["asked"]      # DeepSeek aaef9082 item 1: any SIGTERM (passed on or systemd's own) is a stop, never a failure to retry
    seen["stop_why"] = term["why"]
    seen["user_escalated"] = escalated[0]
    release_awake()
    pump_t.join(timeout=5)             # the last lines llama-server printed (why it stopped) come before the launcher's own verdict
    watches_end(seen)                  # LAUNCHER-1744 V2-5: the spill watch's summary, also after a kill or a crash
    if rec is not None:
        try:
            rec.finish()                       # the exit table (what was really held) or the size a failed load asked for
        except Exception:
            pass
    if WINDOWS:
        import moe_cache_stopevent
        moe_cache_stopevent.release(win_stop)      # LAUNCHER-1765 F2: a stop before the next run (retry) is kept for it, not taken by this ended run
    if final:
        say_exit(rc, seen, expect_plugin and port)
    return rc, seen


def exit_reason(rc, ready, after_stop=False):
    """One line on why llama-server stopped (the Claw's cache-mode crash ended the launcher without a word: RESULTS 50). after_stop: a Ctrl-C or SIGTERM
    came first, so a SIGKILL is the end of that stop (systemd's, or another process's), not an out-of-memory kill (DeepSeek 62d202bd item 1)."""
    when = "" if ready is None else (" after it was ready" if ready else " before it was ready")
    if WINDOWS:
        code = rc & 0xFFFFFFFF
        names = {0xC0000005: "access violation", 0xC0000409: "stack buffer overrun / fast fail", 0xC000001D: "illegal instruction (CPU lacks an instruction set)",
                 0xC0000135: "a DLL was not found", 0xC0000139: "a DLL entry point was not found", 0xC00000FD: "stack overflow", 0xC0000017: "out of memory",
                 0xFFFFFFFF: "stopped from outside (Stop-Process, Task Manager), not a crash"}
        return f"llama-server exited{when} with code 0x{code:08X}" + (f" ({names[code]})" if code in names else "")
    if rc < 0:
        try:
            nm = signal.Signals(-rc).name
        except ValueError:
            nm = f"signal {-rc}"
        hint = ("" if -rc != signal.SIGKILL else
                " (killed after the stop request, by systemd or another process; not a crash)" if after_stop else
                " (killed: out of memory? check 'journalctl -k' or the cgroup limit)")
        return f"llama-server was stopped{when} by {nm}{hint}"
    return f"llama-server exited{when} with code {rc}"


