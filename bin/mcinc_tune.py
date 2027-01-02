# mcinc_tune: part of bin/moe_cache.py (autotune, dense spill -ub, n-gram and hand-over stages; CLEANUP-1697 P6), run into its globals
_SAMPLE_SAID = set()
AUTOTUNE_EXPLICIT = {"ub": ("-ub", "--ubatch-size", "-b", "--batch-size"), "threads": ("-t", "--threads"), "np": ("-np", "--parallel"),
                     "ncmoe": ("--n-cpu-moe", "-ncmoe", "-ngl", "--n-gpu-layers", "--gpu-layers", "-ot", "--override-tensor", "--cpu-moe"),
                     "mtp": ("--spec-type", "--model-draft", "-md", "--mtp", "--no-mtp")}


# the resolved settings of `a` (command line, profile or environment all end here) that stand for a fixed dimension: the key reads these first, the command's own flags after
AUTOTUNE_RESOLVED = {"ub": ("ub",), "ncmoe": ("n_cpu_moe", "hybrid"), "mtp": ("mtp",)}


def autotune_explicit(cmd, locked, a=None):
    """LAUNCHER-1986: the key of a stored pick carried only the NAMES of the dimensions the user fixed ("threads"), so -t 4 and -t 16 shared one pick, measured under one and replayed
    under the other. For every dimension the user fixed (a reason that starts with "your") this is the value the command carries for its flags (a long value, an -ot pattern, as a
    short hash), and for "your NJAE_RAM_LOCK / DROP_READAHEAD" the two variables' values. {"explicit": {...}}, or {} when the user fixed none."""
    import hashlib
    out = {}
    for dim, why in locked.items():
        if not str(why).startswith("your"):
            continue
        if dim == "ramlock":
            vals = [f"{n}={os.environ.get(n, '')}" for n in ("MOE_CACHE_RAM_LOCK", "MOE_CACHE_DROP_READAHEAD")]
        else:
            vals = []
            for n in AUTOTUNE_RESOLVED.get(dim, ()):          # rule 8: a value set by a profile or the environment has no flag in argv, but it is in the resolved settings
                v = getattr(a, n, None) if a is not None else None
                if v is not None and v is not False and not (n == "ub" and str(v) == "auto"):
                    vals.append(f"{n}={v}")
            for n in AUTOTUNE_EXPLICIT.get(dim, ()):
                if n in cmd or any(isinstance(x, str) and x.startswith(n + "=") for x in cmd):
                    v = arg_after(cmd, n)
                    vals.append(f"{n}={'' if v is None else v}")
        vals = [x if len(x) <= 48 else x[:24] + "~" + hashlib.sha256(x.encode()).hexdigest()[:12] for x in vals]
        if vals:
            out[dim] = ",".join(vals)
    return {"explicit": out} if out else {}


def autotune_stage(a, argv, cmd, env, key_env, model, ctx, ls, machine, engine, n_layers, say_fn=None, runner=None, size=None, avail=None, fits=None, vram_user=_VRAM_AS_GIVEN):
    """LAUNCHER-994: returns (cmd, env, info). info is None when the tuner does not apply (silent: --exact / --stock / NJAE_NO_AUTOTUNE), else a dict for the plan:
    {"state": cached|tuned|too_slow|pending|..., "lines": [...], "picked", "rows", ...}. Reads the stored pick for this model + machine + context; measures only when
    a.autotune_probe is set (a real start, not --dry-run / --plan-json / the control page's plan) and there is no stored pick or --retune was given."""
    import moe_cache_autotune as at
    say_fn = say_fn or say
    if not model or not os.path.isfile(model):
        return cmd, env, None
    off = "--exact" if a.exact else "--stock" if a.stock else ("--no-autotune" if getattr(a, "no_autotune", False) else "NJAE_NO_AUTOTUNE is set") if os.environ.get("MOE_CACHE_NO_AUTOTUNE", "") not in ("", "0") else None
    if off:            # said, not silent: a user who looks for the tuner finds out why it is not there
        line = f"njae: auto-tune: off ({off})"
        say_fn(line)
        return cmd, env, {"state": "off", "lines": [line], "why": f"off ({off})"}
    locked = at.locked_dims(a, argv, os.environ, windows=machine.windows, agent=bool(a.agent), project=bool(a.project), engine=engine)
    for k, v in loop_autotune_locks(a).items():
        locked.setdefault(k, v)
    if getattr(a, "spill_locked", False):           # critic of 59abd70: the dense spill rule set -ub and -np; the tuner leaves them as the rule set them
        locked.setdefault("ub", "set by the dense spill rule")
        locked.setdefault("np", "set by the dense spill rule")
    if getattr(a, "margin_locked", False):
        if not getattr(a, "margin_slots_kept", False):
            locked.setdefault("np", "set by the dense spill margin option")
        locked.setdefault("ub", "kept by the dense spill margin option")
    # what else shapes the plan a pick was measured on (LAUNCHER-1041): the user's memory caps, the modes (--fast, --mtp, --approx, long-prompt, --hybrid) and the settings the
    # tuner does not touch but the speed depends on (the prompt cache size the USER asked for - the planner's own value is not keyed: on Windows it follows the free commit of the moment -,
    # the KV type of the plan, flash attention)
    limits = {k: str(getattr(a, k)) for k in ('ram', 'vram', 'max_ram', 'gpu_margin', 'leave_room', 'fast', 'mtp', 'approx', 'long_prompt', 'no_long_prompt', 'hybrid', 'always_plugin') if getattr(a, k, None)}
    # the opt-in candidates and the dense spill rule change what was measured: a result tuned with them is kept apart from one without (LAUNCHER-1225 step 2)
    limits.update({k.lower(): "1" for k in ("MOE_CACHE_TUNE_MTP", "MOE_CACHE_TUNE_THREADS") if os.environ.get(k) == "1"})
    if getattr(a, "spill_locked", False):
        limits["moe_cache_dense_spill_rule"] = "1"
    if getattr(a, "margin_locked", False):
        limits["moe_cache_dense_spill_margin"] = "1"          # critic-fable-2 L1: a pick measured under the margin option is kept apart from one on the same typed plan
    if getattr(a, "handover_on", False):
        limits["moe_cache_handover"] = "1"          # R21 F5: a pick tuned under the hand-over is kept apart from one without (it changes the cost of CPU expert layers)
    if getattr(a, "mtp_layout", None) and "ncmoe" not in locked:
        limits["mtp_layout"] = "1"           # DEFAULTS-1478: a tune with the layout candidate and the conversation score is kept apart from older MTP tunes
    limits.update({k: str(v) for k, v in (("cache_ram", arg_after(argv, "--cache-ram", "-cram")), ("ctk", kv_given(cmd)[0]), ("ctv", autotune_ctv_key(*kv_given(cmd))), ("fa", arg_after(cmd, "-fa", "--flash-attn"))) if v is not None})
    limits.update(autotune_explicit(cmd, locked, a))          # LAUNCHER-1986: the values of the settings the user gave, not only their names
    if vram_user is not _VRAM_AS_GIVEN:
        # gpu_stage / multi_gpu_start overwrite a.vram with the free memory of the moment (Windows AMD / Intel: "14.65"); keyed on that, a stored pick was found again only when free
        # GPU memory was the same to 0.01 GiB, so nearly every start measured anew (up to 180 s). Only the --vram the USER gave is a limit of the key. (Found by the outside review of 7c3d024.)
        limits.pop("vram", None)
        if vram_user:
            limits["vram"] = str(vram_user)
    try:
        planner_path()
        from load_record import build_id
        build = build_id(ls)
    except Exception:
        build = ""
    # said once per model and process, and only on a real start (a dry run / --plan-json text stays the golden plan): not silent about what the stored pick is keyed by
    if getattr(a, "autotune_probe", False) and autotune_id_is_sample(model) and model not in _SAMPLE_SAID:
        _SAMPLE_SAID.add(model)
        say_fn("njae: auto-tune: the stored pick is keyed by the model's name, size and a sample of its bytes (the file is above 256 MiB, so it is not hashed whole): "
               "a different file that agrees on size and every sampled spot would share the pick; --retune measures again")
    parts = at.key_parts(autotune_model_id(model), ctx, autotune_machine_sig(machine, ls), locked, a.agent, engine, limits, launcher=VERSION, build=build)
    def apply_stored(stored):
        if stored.get("state") == "too_slow":
            info = dict(stored, state="too_slow", lines=[f"njae: auto-tune: not tried again: {stored.get('why')}"], locked=locked)
            say_fn(info["lines"][0])
            return cmd, env, info
        if stored.get("bad"):           # LAUNCHER-1045: this pick did not load once; the plan as it is runs until --retune measures again
            line = (f"njae: auto-tune: the stored pick {stored.get('picked')} failed to load on {stored['bad'].get('at')} ({stored['bad'].get('why', '')[:120]}) and is not used again: "
                    "the plan as it is runs; --retune measures again")
            say_fn(line)
            return cmd, env, dict(stored, state="bad", lines=[line], locked=locked, key=at.key_of(parts), changed=False)
        edits, held = at.replay_edits(cmd, stored, autotune_free_vram(a, machine), floor=getattr(a, "walk_floor", None))      # LAUNCHER-994 review: a part that puts more on the GPU needs as much free GPU memory as when it was measured
        new_cmd, new_env, skipped = at.apply_edits(cmd, env, edits, locked)
        lines = at.summary_lines(stored, cached=True, skipped=skipped, locked=locked, ran=at.flag_value(new_cmd, "--n-cpu-moe", "-ncmoe"))
        lines = [lines[0]] + [l for l in lines[1:] if "picked" in l or "stays" in l or "left alone" in l or "not applied" in l or "--retune" in l]       # the table is in the control page / --plan-json
        if held:
            lines.append("njae: auto-tune: " + held)
        for l in lines:
            say_fn(l)
        # "before": the plan as the planner made it (for the fall-back when this pick does not load); "key_parts": where the file lives (to mark it bad)
        info = dict(stored, state="cached", lines=lines, locked=locked, key=at.key_of(parts), key_parts=parts, before=(list(cmd), list(env)))
        if held:
            info["held_back"] = held
            info["changed"] = bool(edits)       # nothing of the pick applied: a failed load is then not the pick's fault (tune_retry leaves the file alone)
        return new_cmd, new_env, info
    expired = []
    cut_hold = [None]          # LAUNCHER-1185 (critic a8748470): a cut pick held while it is measured again; used as it is when this start cannot measure
    def fresh(stored):
        """None for a stored pick older than PICK_MAX_AGE_DAYS (said once; the plan as it is runs and the next real start measures again)."""
        age = at.pick_age_days(stored) if stored else None
        if at.walk_cut_retry(stored) and stored.get("state") != "too_slow" and getattr(a, "autotune_probe", False) and cut_hold[0] is None:
            cut_hold[0] = stored          # held: said and counted only once this start really measures (count_cut_try; DeepSeek ab0493e3 item 1)
            return None
        if age is not None and age > at.PICK_MAX_AGE_DAYS and stored.get("state") != "too_slow":
            expired.append(f"njae: auto-tune: the stored pick is {age:.0f} days old (tuned {stored.get('tuned_at')}; picks expire after {at.PICK_MAX_AGE_DAYS} days): measured again at the next real start")
            say_fn(expired[-1])
            return None
        if (stored and stored.get("state") in ("tuned", "cached") and not stored.get("bad") and not stored.get("free_vram_mib")
                and at.adds_gpu_use(cmd, at.pick_edits(stored, cmd)) and autotune_free_vram(a, machine)):
            # a result stored before the free GPU memory was recorded: a pick that adds GPU use cannot be compared with anything, and would stay unusable for good (a stored result is
            # never measured again). It counts as stale: the next real start measures again and records the figure.
            expired.append("njae: auto-tune: the stored result has no record of the free GPU memory it was measured with, and its pick puts more on the GPU: measured again at the next real start")
            say_fn(expired[-1])
            return None
        return stored
    stored = None if a.retune else fresh(at.load(CACHE_DIR, parts))
    if stored:
        return apply_stored(stored)
    # LAUNCHER-1044: a model that cannot be loaded 3-5 times in the budget is not tuned (the default 75 GB model: one load alone is longer than 180 s). The size rule is now only
    # "bigger than the memory the server may use" (every load reads from the drive again). The old "more than 40 % of the RAM" part left the usual case (a 30B on a 32 GB machine)
    # untuned (LAUNCHER-1225 step 2); a model that fits is tuned, and the load-time gate in the tuner (at.SLOW_LOAD_S) stops after the first load when one load is too slow.
    if size and avail and float(size) > float(avail):
        line = (f"njae: auto-tune: skipped: the model ({float(size) / 1e9:.1f} GB) is bigger than the memory the server may use ({float(avail) / 1e9:.1f} GB): every load reads it "
                f"from the drive again, so loading it up to 5 times does not fit the {at.BUDGET_S:.0f} s budget; the plan as it is runs untuned")
        if getattr(a, "autotune_probe", False):
            say_fn(line)             # a plan that only describes (--dry-run, --plan-json, the control page) shows it in plan.autotune and stays as it was
        if cut_hold[0]:
            return apply_stored(cut_hold[0])
        return cmd, env, {"state": "skipped", "lines": [line], "locked": locked}
    if not getattr(a, "autotune_probe", False):
        line = "njae: auto-tune: " + ("--retune: the plans are measured again on the next real start" if a.retune else
                                           (expired[0].split("auto-tune: ", 1)[1] if expired else
                                            f"no stored pick for this model, machine and context yet: the first real start measures up to {at.BUDGET_S:.0f} s (--exact skips it)"))
        return cmd, env, {"state": "pending", "lines": [line], "locked": locked}      # not said: a plan that only describes stays as it was (the goldens); plan.autotune carries it
    why_not = None
    try:
        others = machine.other_llama_servers()
    except Exception:
        others = []
    if others:
        why_not = "another llama-server is running (its memory and speed would change the probe)"
    elif port_busy(a.port):
        why_not = f"port {a.port} is busy"
    if why_not:
        line = f"njae: auto-tune: not measured now: {why_not}; it is tried again at the next start"
        say_fn(line)
        if cut_hold[0]:
            return apply_stored(cut_hold[0])          # the cut pick runs as before; it is measured again at a later start
        return cmd, env, {"state": "skipped", "lines": [line], "locked": locked}
    got, holder = at.acquire_lock(CACHE_DIR)             # LAUNCHER-1041: one tuning at a time
    if not got:
        line = (f"njae: auto-tune: another start (pid {holder}) is measuring right now: the plan as it is runs untuned this time and the pick is looked up again at the next start"
                if holder else "njae: auto-tune: the tuning lock could not be taken: the plan as it is runs untuned this time")
        say_fn(line)
        if cut_hold[0]:
            return apply_stored(cut_hold[0])
        return cmd, env, {"state": "skipped", "lines": [line], "locked": locked}
    try:
        if not a.retune:                                  # the other start may have finished while this one waited for its turn
            now_s = at.load(CACHE_DIR, parts)
            held = cut_hold[0]
            if not (held and now_s and at.same_tune(now_s, held)):      # re-critic 9b4e97a6: the held cut pick itself is measured, not applied
                stored = fresh(now_s)
                if stored:
                    return apply_stored(stored)
        a._cut_prev = cut_hold[0]                         # the tries count from the pick as it was before this start counted its try
        if cut_hold[0]:
            tries = int(cut_hold[0].get("walk_cut_tries") or 1)
            try:
                at.save(CACHE_DIR, parts, dict(cut_hold[0], walk_cut_tries=tries + 1))     # the try counts when it starts: an aborted measure cannot retry for ever
            except OSError:
                pass
            say_fn(f"njae: auto-tune: the last tune's edge walk was cut by the {at.BUDGET_S:.0f} s budget (tune {tries + 1} of at most {at.WALK_CUT_TRIES}): "
                   "measured again now, so the pick does not depend on how fast the first loads were")
        try:
            recorder = load_recorder_for(a, cmd, machine, ls, model, ctx, engine, fit_probe=False)       # critic-opus-25 N2: no tool run beside the auto-tune's timed loads
        except Exception:
            recorder = None
        failed_at = known_failed_edge(a, machine, ls, model, ctx, cmd, engine)       # a load that ran out of GPU memory at this --n-cpu-moe before: the walk stops one step above
        out = _autotune_measure(a, cmd, env, key_env, ctx, n_layers, locked, parts, say_fn, runner, fits, free_vram=autotune_free_vram(a, machine), recorder=recorder,
                                 edge_floor=(failed_at + 2) if failed_at is not None else None)
        if cut_hold[0] and out[2].get("state") in ("too_slow", "aborted", "slow_load"):
            return apply_stored(cut_hold[0])          # LAUNCHER-1466: a re-measure that measured nothing keeps the held pick (this start and later)
        return out       # F failed, F + 1 was its edge: loaded with the reserve eaten, never picked; neither is loaded again
    finally:
        at.release_lock(CACHE_DIR)


def autotune_free_vram(a, machine):
    """Free GPU memory in bytes now (--vram, else the machine's own reading), None when unknown."""
    try:
        v = getattr(a, "vram", None)
        if v:
            return float(v) * 2**30
        return machine.free_vram_bytes() or None
    except Exception:
        return None


def _autotune_measure(a, cmd, env, key_env, ctx, n_layers, locked, parts, say_fn, runner, fits, free_vram=None, recorder=None, edge_floor=None):
    import moe_cache_autotune as at
    def default_probe(c, e, l, n, load_cap=None):
        kw = {"record": recorder} if recorder is not None else {}
        if load_cap and _takes_kw(autotune_probe, "load_cap"):          # a stand-in probe (tests) may not take it
            kw["load_cap"] = load_cap
        return autotune_probe(c, e, l, n, **kw)
    probe = runner or default_probe
    walk = at.walk_start(cmd, locked)          # planner map fix 2: --n-cpu-moe is walked down from the plan to the edge, one layer per load
    cands = at.build_candidates(cmd, env, locked, ctx, n_layers, walk=walk is not None, mtp=tune_mtp_ok(a, cmd), threads=tune_threads_of(cmd))
    lay = getattr(a, "mtp_layout", None) if "ncmoe" not in locked else None
    lay_c = at.layout_candidate(lay["mtp_ncmoe"], lay["nomtp_ncmoe"]) if lay else None
    if lay_c is not None and str(at.flag_value(cmd, "--n-cpu-moe", "-ncmoe")) == str(lay["mtp_ncmoe"]):
        cands = cands[:1] + [lay_c] + cands[1:]          # DEFAULTS-1478: the --no-mtp placement with MTP on, measured against the MTP plan (C0)
    else:
        lay_c = None
    cands, vetoed = never_filter(cands, getattr(a, "plan_facts", None) or {"ctx": ctx})       # LAUNCHER-1225: a setting measured as a loss in this scope is never tried
    if vetoed:
        say_fn("njae: auto-tune: not tried (measured as a loss, or changes answers without a passed quality gate; planner/never_list.json): " + ", ".join(vetoed))
    if fits is not None and len(cands) > 1:          # LAUNCHER-1042: every command that would be loaded has passed the commit check first
        ok, why = fits(cmd, env)
        if not ok:
            line = f"njae: auto-tune: skipped: the commit check does not start the plan as it is unchanged ({why[:200]}), so nothing is loaded to measure"
            say_fn(line)
            return cmd, env, {"state": "skipped", "lines": [line], "locked": locked}
        kept, dropped = [cands[0]], []
        for c in cands[1:]:
            c_cmd, c_env, _ = at.apply_edits(cmd, env, c.edits)
            ok, why = fits(c_cmd, c_env)
            (kept if ok else dropped).append(c if ok else c.id)
        if dropped:
            say_fn(f"njae: auto-tune: not tried (the commit check would refuse or shrink them): {', '.join(dropped)}")
        cands = kept
    if len(cands) < 2 and walk is None:
        res = {"rows": [{"id": "C0", "label": "the plan as it is", "status": "not measured", "edits": []}], "total_s": 0, "budget_s": at.BUDGET_S, "picked": "C0", "changed": False,
               "state": "tuned", "why": "every setting that could be tuned is yours or does not apply here; nothing to try", "tuned_at": time.strftime("%Y-%m-%d %H:%M")}
        at.save(CACHE_DIR, parts, res)
        lines = at.summary_lines(res, locked=locked)
        for l in lines:
            say_fn(l)
        return cmd, env, dict(res, lines=lines, locked=locked)
    how_many = (f"{len(cands)} plans" if walk is None else
                f"the plan, then one more expert layer on the GPU per load from --n-cpu-moe {walk} until a load fails or decode stops rising, then {len(cands) - 1} other plan(s)")
    def walk_check(c):
        if fits is None:
            return True, ""
        c_cmd, c_env, _ = at.apply_edits(cmd, env, c.edits)
        return fits(c_cmd, c_env)
    if a.retune:       # not "first start": the stored pick is being replaced
        say_fn(f"njae: auto-tune: --retune: measuring again, trying {how_many} for at most {at.BUDGET_S:.0f} s (the stored result for this model, machine and context is replaced)")
    else:
        say_fn(f"njae: auto-tune: first start for this model, machine and context: tuning now, once: up to {at.BUDGET_S:.0f} s before the server starts (the result is stored; "
               f"later starts skip this; --retune measures again, --exact skips it). Trying {how_many}")
    kv_f16 = [False]         # after llama.cpp's known load abort with the launcher's q8_0 KV: this and the later plans are measured with f16 KV (the start's own retry ends there too)
    def run(c, left_s, n):
        c_cmd, c_env, _ = at.apply_edits(cmd, env, c.edits)
        if kv_f16[0]:
            c_cmd = kv_retry_cmd(c_cmd)[0]
            if fits is not None:        # the plans above passed the commit check with the KV types they had; f16 needs more, so this command is checked again (LAUNCHER-1042)
                ok, why = fits(c_cmd, c_env)
                if not ok:
                    return {"ok": False, "error": f"not loaded: the commit check does not pass this plan with the f16 KV cache ({why[:120]})"}
        t_start = time.monotonic()
        cap = getattr(c, "load_cap", None)
        r = (probe(c_cmd, child_environ(c_env + key_env), left_s, n, load_cap=cap) if cap and _takes_kw(probe, "load_cap")
             else probe(c_cmd, child_environ(c_env + key_env), left_s, n))
        if not r.get("ok") and r.get("kv_abort") and not kv_f16[0] and "kv" not in locked:       # a KV type the user gave (or --exact) is never changed
            new_cmd, was = kv_retry_cmd(c_cmd)
            if was and (fits is None or fits(new_cmd, c_env)[0]):
                say_fn(f"njae: auto-tune: llama.cpp aborted at load with the {was} KV cache (known: stock llama-server on Granite 1B): the plans are measured with the f16 KV cache from here, like the start's own retry")
                kv_f16[0] = True
                r = probe(new_cmd, child_environ(c_env + key_env), left_s - (time.monotonic() - t_start), n)
        return r
    res = at.tune(cands, run, agent=bool(a.agent), say=lambda t: say_fn("njae: auto-tune:   " + t), progress=lambda t: say_fn("njae: auto-tune: " + t),
                  walk=walk, check=walk_check, floor=_max_floor(getattr(a, "walk_floor", None), edge_floor),
                  floor_edge=edge_floor if (edge_floor is not None and (getattr(a, "walk_floor", None) is None or edge_floor > a.walk_floor)) else None,
                  conv=lay_c is not None)
    if lay_c is not None:
        res["mtp_layout"] = dict(lay)
    if free_vram:
        res["free_vram_mib"] = int(free_vram / 2**20)       # what a pick that puts more on the GPU is later compared with (apply_stored)
    if walk is not None:
        res["base_ncmoe"] = walk                            # the plan's --n-cpu-moe the deltas were measured from (a later plan that learned from loads may differ)
    elif lay_c is not None:
        res["base_ncmoe"] = int(lay["mtp_ncmoe"])           # critic 0b9234a7 F1: a layout tune without a walk re-bases its delta on the MTP plan it was measured from too
    try:
        if res.get("state") == "too_slow" and getattr(a, "_cut_prev", None):
            pass                    # LAUNCHER-1466: a re-measure of a held cut pick that measured nothing does not overwrite the pick
        elif res.get("state") not in ("aborted", "slow_load"):          # LAUNCHER-1042: a guard stop stores nothing; a load over SLOW_LOAD_S neither (tried again at the next start)
            if res.get("walk_cut"):
                prev = getattr(a, "_cut_prev", None)
                if prev is None:
                    try:
                        prev = at.load(CACHE_DIR, parts)
                    except Exception:
                        prev = None
                res["walk_cut_tries"] = at.walk_cut_tries(res, prev)
            at.save(CACHE_DIR, parts, res)
    except OSError as e:
        say_fn(f"njae: auto-tune: could not store the result ({e}); it is measured again at the next start", err=True)
    new_cmd, new_env, skipped = at.apply_edits(cmd, env, at.pick_edits(res, cmd, getattr(a, "walk_floor", None)), locked)
    lines = [l for l in at.summary_lines(res, locked=locked, ran=at.flag_value(new_cmd, "--n-cpu-moe", "-ncmoe")) if not l.startswith("njae: auto-tune:   ")]
    for l in lines:
        say_fn(l)
    return new_cmd, new_env, dict(res, lines=lines, locked=locked, key=at.key_of(parts), key_parts=parts, before=(list(cmd), list(env)))


PLAN_OVER_MIB = [None]               # LAUNCHER-1932: set by dense_spill_unruled_line (MiB the estimate puts this plan over the room); the spill watch's at-start check reads it
DENSE_OVER_LOUD_GIB = 2.0            # LAUNCHER-1932: over this, the warn-only line gets a WARNING of its own: the highest over that ran without a crash on our test PC (13 runs, 1.7-2.0 GiB, Qwen3.8-27B 64k, one ~44k prompt each); the 09:22 bluescreen of 12-29 ran 2.4 GiB over (80k, 14 requests to 60k tokens). One crash, cause not proven: a rule of ours, not measured
DENSE_SPILL_MIN_CTX = 65536          # the floor of the env override MOE_CACHE_DENSE_SPILL_RULE=1
DENSE_SPILL_DEFAULT_CTX = 131072     # the default turns on from here (LAUNCHER-1225 items 607 + 614); below it the rule lost 49 % prompt at 64k (item 606_r)
DENSE_SPILL_UB = 256                 # the rule's micro-batch above 128k (not measured against another there)
DENSE_SPILL_UB_128K = 1024           # LAUNCHER-1225 (owner decision 2026-12-19): at 128k exactly, -ub 1024 (27B UD-IQ4_XS, PC RX 9070 XT, 6-turn A B B A, n=2/arm, forecast: prompt +24.7 %, decode -4.4 % (misses the 3 % decode bar), whole-conversation time -16.0 %; B wrote 1290 vs 1029 decode tokens; raw record kept outside this repository). The owner judged it by the whole-conversation time (R23) with those figures shown.
DENSE_SPILL_UB_SAVES_GIB = 0.137     # 140 MiB, half the 280 MiB compute buffer, 27B on the PC, TEST-1121 (the saving of -ub 256 against the plan's -ub 512); a bigger -ub costs the same per token: see dense_spill_ub_saves


def dense_over_note(ctx, nslots, need_gib, free_gib, over_gib, how, tail, np1_hint=True):
    """LAUNCHER-1932 (critic-2 F4): the plain over-room line for the cases the measured line below does not cover (your own -np, under 64k, 128k and over), in the same
    form chainkit's plan check reads ("dense model at Nk, N slots: the plan needs X GiB (...) against a GPU room of Y GiB, Z GiB over"); keeps the figure for the spill watch
    and adds the loud line over DENSE_OVER_LOUD_GIB. Windows only (the callers check): elsewhere the driver does not page a plan into shared memory."""
    say(f"njae: dense model at {int(ctx) // 1024}k, {nslots} slots: the plan needs {need_gib:.1f} GiB ({how}) against a GPU room of {free_gib:.1f} GiB, "
        f"{over_gib:.1f} GiB over; part of it may end up in shared GPU memory (slower){tail}", err=True)
    dense_over_loud(over_gib, np1_hint=np1_hint and str(nslots) != "1")


def dense_over_loud(over_gib, np1_hint=True):
    """LAUNCHER-1932: keep the over figure for the spill watch's at-start check; over DENSE_OVER_LOUD_GIB (judged on the printed figure, critic-2 F3) a WARNING of its own."""
    PLAN_OVER_MIB[0] = over_gib * 1024
    if round(over_gib, 1) > DENSE_OVER_LOUD_GIB:
        say(f"njae: WARNING: this plan is {over_gib:.1f} GiB over the GPU room, more than the {DENSE_OVER_LOUD_GIB:.1f} GiB that ran without a crash on our test PC "
            f"(AMD RX 9070 XT, Windows, Vulkan, Qwen3.8-27B; a plan 2.4 GiB over at 80k with 4 slots ended in a bluescreen there (bugcheck 0x133, DPC watchdog), one case). "
            f"The plan is not changed (your settings run as given); a smaller --ctx" + (" or `-- -np 1`" if np1_hint else "") + " brings it closer to the card", err=True)      # critic-2 N3: no -np 1 advice where it is already 1


def dense_spill_ub(ctx):
    """The micro-batch of the dense spill rule at this context: 1024 at 128k exactly (measured), else 256."""
    return DENSE_SPILL_UB_128K if int(ctx or 0) == DENSE_SPILL_DEFAULT_CTX else DENSE_SPILL_UB


def dense_spill_pick_ub(ctx, np1_saves_gib, over_gib=None, fits256=None):
    """The rule's micro-batch for this plan: 1024 at 128k exactly, but ONLY when the plan spills even with the memory-saving -ub 256 (Opus critic of 8d355ee9: the owner approved 1024 for a
    model that still spills; a plan that fits at -ub 256 stays there, 1024 would push it 0.41 GiB over). over_gib: how far the default plan (-np 4, -ub 512) is over the free memory
    (None: unknown, treated as spilling at 256 too). And the -ub 1024 compute buffer costs 0.27 GiB more than -ub 512, so it needs -np 1 to free at least that (the 27B: 0.44 GiB,
    hybrid recurrent state); a model whose one slot frees less keeps -ub 256."""
    ub = dense_spill_ub(ctx)
    if ub == DENSE_SPILL_UB:
        return ub
    if fits256 is None and over_gib is not None:
        fits256 = over_gib - np1_saves_gib - dense_spill_ub_saves(DENSE_SPILL_UB) <= 0
    if fits256:
        return DENSE_SPILL_UB            # fits at 256: no spill, nothing to trade for speed
    return ub if np1_saves_gib + dense_spill_ub_saves(ub) >= 0 else DENSE_SPILL_UB


def dense_spill_ub_saves(ub):
    """GiB of GPU memory the rule's -ub saves against the plan's -ub 512 (negative: it costs): the compute buffer is linear in -ub, 280 MiB at 512 (TEST-1121), so 0.137 GiB at 256 and -0.274 GiB at 1024."""
    return DENSE_SPILL_UB_SAVES_GIB * (512 - int(ub)) / 256.0


def dense_spill_unruled_line(a, cmd, ctx, ls, machine, user_argv):
    """LAUNCHER-1395 (R22, PC 2026-12-20, kit f5d65826, Qwen3.8-27B UD-Q3_K_XL 64k, 4 slots, -ub 512, q8_0 KV, one short replay, n=1, forecast): the plan needs more GPU memory than the room it printed
    (log: model 11671 + KV 2176 + recurrent state 598 + compute 217 = 14666 MiB against 13.52 GiB) and llama.cpp's --fit only keeps its fit target (the launcher's -fitt, 256 MiB there) of ITS OWN free figure, so
    everything is placed on the GPU and Windows puts +959 MiB into the card's shared GPU memory (-np 1 alone: +360; per-adapter columns of the raw record, kept outside this repository; the iGPU
    adapter's ~630 MiB is the pinned host buffers, by design). The dense spill rule is off below 128k (at 64k it lost 49 % prompt: a different experiment), so the start said nothing. It says it now, only where it
    was measured: Windows, 64k to below 128k, a dense model the estimate puts over its room, no -np of yours (argument or LLAMA_ARG_N_PARALLEL). The plan itself is unchanged. The fit sentence is left out when the
    fit is off or unknown (your --fit off, -ngl, LLAMA_ARG_FIT; critic-sonnet-12 L2). NJAE_DEBUG=1 prints why the line did not appear (L5)."""
    PLAN_OVER_MIB[0] = None          # critic-2 F2: an early return leaves no figure from an earlier plan
    try:
        if a.exact or not getattr(machine, "windows", False) or int(ctx or 0) >= DENSE_SPILL_DEFAULT_CTX:
            return
        own_np = any(x in ("-np", "--parallel") or str(x).startswith("--parallel=") for x in list(user_argv) + list(cmd)) or bool(os.environ.get("LLAMA_ARG_N_PARALLEL"))
        short = own_np or int(ctx or 0) < DENSE_SPILL_MIN_CTX          # LAUNCHER-1932 (critic-2 F4): these used to say nothing; the measured paragraph is for 64k+ with 4 slots only
        triple = dense_gpu_fit_pair(a, a.model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, cmd, machine), swa_full=swa_full_in(cmd), n_seq=np_in(cmd))
        fit = kv_fit_entry(triple, *kv_given(cmd), a.model)
    except Exception as e:
        if os.environ.get("MOE_CACHE_DEBUG"):
            say(f"njae: dense spill line skipped ({type(e).__name__}: {e})", err=True)
        return
    if not fit or fit.get("fits"):
        return
    n_ram, g_ram = learned_ffn_ram(a, a.model, cmd=cmd)
    if n_ram and fit["over_gib"] <= g_ram:          # rule 8 (main 12-27): the learned FFN-in-RAM placement in the command covers what the estimate is over: no spill warning
        return
    if n_ram:
        fit = dict(fit, over_gib=fit["over_gib"] - g_ram, need_gib=fit["need_gib"] - g_ram)
    fit_off = (arg_after(cmd, "--fit", "-fit") or "").lower() in ("off", "0", "false", "no") or arg_after(cmd, "-ngl", "--n-gpu-layers", "--gpu-layers") is not None or (os.environ.get("LLAMA_ARG_FIT") or "").lower() in ("off", "0", "false", "no")
    ft = arg_after(cmd, "-fitt", "--fit-target") or os.environ.get("LLAMA_ARG_FIT_TARGET")
    if fit_off:
        fitnote = "llama.cpp is not told to place the layers by free memory here (your --fit / -ngl)"
    elif ft is not None:
        fitnote = f"llama.cpp's --fit keeps only {ft} MiB of its own free figure (--fit-target)"
    else:
        fitnote = "llama.cpp's --fit keeps its own default margin of its own free figure"
    how = "measured on an earlier load of this plan" if fit.get("measured") else "estimated from the GGUF header"
    if short:
        dense_over_note(ctx, np_in(cmd), fit["need_gib"], fit["free_gib"], fit["over_gib"], f"{how}, including a {fit.get('margin_gib', 0.0):.2f} GiB reserve",
                        f" ({fitnote}; " + ("with your own -np" if own_np else "under 64k") + ": not measured on our test PC; --ctx smaller or fewer slots are yours to choose)")
        return
    say(f"njae: dense model at {int(ctx) // 1024}k, {np_in(cmd)} slots: the plan needs {fit['need_gib']:.1f} GiB ({how}, including a {fit.get('margin_gib', 0.0):.2f} GiB reserve) against a GPU room of {fit['free_gib']:.1f} GiB, "
        f"{fit['over_gib']:.1f} GiB over; {fitnote}, so part of it may end up in shared GPU memory (slower). On our test PC (AMD RX 9070 XT, Vulkan, Qwen3.8-27B UD-Q3_K_XL, 64k, 4 slots, one short replay, n=1, forecast; other GPUs not measured) "
        f"the card's own shared GPU memory rose +959 MiB (the integrated GPU's adapter shows another ~630 MiB: the pinned host buffers for the token embedding and compute, by design); `-- -np 1` (frees {fit.get('np1_saves_gib', 0.0):.1f} GiB of per-slot state) gave +360 MiB there (n=1; a later n=2 test, A B C C B A, showed no whole-conversation gain from -np 1 alone (decode 0 to +15 %, unsettled)). "
        f"The automatic -np 1 / -ub rule starts at 128k (at 64k it lost 49 % prompt in a different test); --ctx smaller or `-- -np 1` are yours to choose.", err=True)
    dense_over_loud(fit["over_gib"])


DENSE_MARGIN_DEFAULT_ON = True       # DEFAULTS-1613 (owner 2026-12-21: every built speed feature on for users): on for users wherever its own check passes (was opt-in until the PC gates n1223np1q items 001/002); MOE_CACHE_DENSE_SPILL_MARGIN=0 or --exact turns it off
DENSE_MARGIN_MAX_OVER_GIB = 2.5      # no longer a cap (LAUNCHER-2020: the margin applies at any over; kept for the docstring's history). LAUNCHER-1932 (owner E-554 12-29: "build it so users can't hit that 2.4 GiB GPU hang"; plan rev 1, compact-1 PASS): the margin applies up to this far over the room (was 1.25). The 09:22 PC bluescreen plan was 2.4 GiB over; the PC screen of that plan with the margin decides before this reaches experimental
DENSE_MARGIN_MEASURED_OVER_GIB = 1.25  # LAUNCHER-1395: the measured range (0.4 GiB placed, 1.1 GiB estimated, 64k); over it the start line says more layers stay on the CPU than were measured
DENSE_MARGIN_MIN_FREE_GIB = 4.0      # DEFAULTS-1613 (main 12-21, PC n1223np1q: 27B IQ4_XS at 64k with the margin + -np 1 peaked at 16.6 GB, 3.9 GB of RAM left): not applied when the RAM left would drop under this
DENSE_MARGIN_CARD_FRACTION = 0.20    # the margin never exceeds this share of the card (3.2 GiB on 16 GB, 1.6 GiB on 8 GB; R21 review of plan_1395_default.md, finding 8)


def dense_spill_margin_default(a, cmd, ub, ctx, ls, machine, user_argv):
    """LAUNCHER-1395 default (owner decision 2026-12-20: on, with its checks; after a plan review): a dense/hybrid model at 64k to below 128k on Windows whose plan the estimate puts over the GPU room,
    by any amount (LAUNCHER-2020: the DENSE_MARGIN_MAX_OVER_GIB cap is gone), on any GPU (DEFAULTS-1613; measured only on the AMD Vulkan 15.5-16.5 GiB class), with a FRESH room measurement, gets -np 1 and a fit target of (llama-server's free
    figure minus the room), at most 20 % of the card and at least today's 256 MiB, so llama.cpp's --fit keeps room for what the desktop and other programs hold instead of placing everything and letting Windows page.
    PC n=2 per arm, kit f5d65826, Qwen3.8-27B UD-Q3_K_XL, 64k, 6 turns (n1221np1; A default, B -np 1, C -np 1 + margin 1.54 GiB): C placed 63 of 66 layers on the GPU (A 66, paging ~960 MiB into shared memory), prompt +61..+108 %
    per band, decode -2..0 %, whole-conversation time at fixed work -34 % (main's R23 figure), answers differ in length; -np 1 alone gave nothing (B = A). Not applied: --exact, NJAE_DENSE_SPILL_MARGIN=0, NJAE_DENSE_SPILL_RULE set,
    your own -np / -ub / -fitt / --fit / -ngl / --gpu-margin (or LLAMA_ARG_N_PARALLEL / _FIT / _FIT_TARGET), a learned (not fresh) room. --agent / --project (LAUNCHER-1932): their slots stay, the fit margin only. Returns (cmd, ub) when applied, else None."""
    try:
        sw_m = os.environ.get("MOE_CACHE_DENSE_SPILL_MARGIN", "").strip().lower()
        asked = sw_m in ("1", "true", "yes", "on")

        def skip(why):          # critic-fable-1 M1 (R22): a switch you set that is not applied says which condition failed
            if asked:
                say(f"njae: NJAE_DENSE_SPILL_MARGIN=1: not applied ({why})", err=True)
            return None
        if a.exact or sw_m in ("0", "false", "no", "off") or not (DENSE_MARGIN_DEFAULT_ON or asked):
            return None
        if os.environ.get("MOE_CACHE_DENSE_SPILL_RULE", ""):
            return skip("NJAE_DENSE_SPILL_RULE is set: that switch decides")
        if not getattr(machine, "windows", False) or not (0 < int(ctx or 0) < DENSE_SPILL_DEFAULT_CTX):
            return skip("only on Windows below 128k")
        keep_slots = bool(a.agent or a.project)      # LAUNCHER-1932 (main 12-29, owner E-554): the 09:22 bluescreen run was agent mode (4 slots): --agent / --project keep their slots and get the fit margin only
        if a.gpu_margin is not None or a.ub != "auto":
            return skip("your own --gpu-margin / -ub wins")
        if not getattr(a, "room_fresh", False):
            return skip("the GPU room is a learned ceiling or was not measured at this start, not a fresh measurement")
        names = ("-np", "--parallel", "-ub", "--ubatch-size", "-fitt", "--fit-target", "--fit", "-fit", "-ngl", "--n-gpu-layers", "--gpu-layers", "-ot", "--override-tensor", "-ts", "--tensor-split", "-sm", "--split-mode", "-mg", "--main-gpu")
        if any(str(x) in names or str(x).startswith(("--parallel=", "--ubatch-size=", "--fit-target=", "--fit=", "--n-gpu-layers=", "--gpu-layers=", "-ngl=", "-np=", "-ub=", "-fitt=", "--override-tensor=", "--tensor-split=", "--split-mode=", "--main-gpu=", "-sm=", "-mg=", "-ts=", "-ot=")) for x in user_argv):
            return skip("your own -np / -ub / -fitt / --fit / -ngl / -ot / --tensor-split / --split-mode / --main-gpu wins")
        # LAUNCHER-1932 (main 12-29): --device picks the card, it does not size the plan; it keeps the margin when it names the ONE card whose room this start measured
        # (users with an iGPU + a dGPU type it often). Another card, or several, still skip: the room was not measured there
        udev = arg_after(list(user_argv), "--device", "-dev") or os.environ.get("LLAMA_ARG_DEVICE")
        mdev = (getattr(a, "room_gpu", None) or (None,))[0]
        if udev and (("," in str(udev)) or not mdev or str(udev).strip().lower() != str(mdev).strip().lower()):
            return skip(f"your --device {udev} is not the one card whose GPU room this start measured ({mdev or 'unknown'})")
        envs = [v for k, v in LLAMA_ARG_ENV.items() if any(n in ("-np", "--parallel", "-ub", "--ubatch-size", "-ngl", "--n-gpu-layers", "--gpu-layers", "-fitt", "--fit-target", "--fit", "-fit", "-ot", "--override-tensor", "-ts", "--tensor-split") for n in k)]
        if any(os.environ.get(k) for k in envs + ["LLAMA_ARG_N_PARALLEL", "LLAMA_ARG_UBATCH", "LLAMA_ARG_N_GPU_LAYERS", "LLAMA_ARG_FIT", "LLAMA_ARG_FIT_TARGET", "LLAMA_ARG_MAIN_GPU", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_TENSOR_SPLIT", "LLAMA_ARG_OVERRIDE_TENSOR"]):
            return skip("a LLAMA_ARG_ environment variable of yours sets one of these")
        # DEFAULTS-1613: MTP / speculative decoding on is no longer a gate (not measured with it; the draft is part of the plan the estimate counts)
        # Codex ac112b91 (2): only a command whose auto-fit the LAUNCHER owns: it carries its own -fitt, and no -ngl / --fit off (--no-auto-fit sets -ngl 99; a builder that declined -fitt adds none)
        if arg_after(cmd, "-fitt", "--fit-target") is None or arg_after(cmd, "-ngl", "--n-gpu-layers", "--gpu-layers") is not None or (arg_after(cmd, "--fit", "-fit") or "on").lower() in ("off", "0", "false", "no"):
            return skip("the launcher does not own llama.cpp's auto-fit on this command (--no-auto-fit, no fit target, or -ngl / --fit off)")
        # DEFAULTS-1613: any GPU on Windows (was: the AMD Vulkan 15.5-16.5 GiB class it was measured on; other cards are not measured, which the line says). Windows stays a gate: the
        # margin exists to stop Windows paging the plan into shared GPU memory; elsewhere the driver does not page, so the margin would only move layers to the CPU
        driver, total, room = getattr(a, "room_driver_mib", None), getattr(a, "room_total_mib", None), getattr(a, "room_gib", None)
        if not driver or not total or room is None:          # critic-2 N1 on 56498069: a room of 0.0 (others hold the card) is a figure, not unknown
            return skip("the room figures of this start are not known")
        triple = dense_gpu_fit_pair(a, a.model, ctx, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, cmd, machine), swa_full=swa_full_in(cmd), n_seq=np_in(cmd))
        fit = kv_fit_entry(triple, *kv_given(cmd), a.model)
        if not fit:
            return skip("no GPU memory estimate for this model")
        if fit.get("fits"):
            return skip("the plan fits the room")
        if int(ctx) < DENSE_SPILL_MIN_CTX and round(fit["over_gib"], 1) <= DENSE_OVER_LOUD_GIB:      # LAUNCHER-2022 (critic-2 C1): under 64k only past the crash mark
            return skip(f"under 64k it runs only past the {DENSE_OVER_LOUD_GIB:.1f} GiB crash mark; this plan is {fit['over_gib']:.1f} GiB over")
        want_margin = int(driver - room * 1024)      # LAUNCHER-2020: no upper cap (the old DENSE_MARGIN_MAX_OVER_GIB only warned past the crash mark)
        margin = int(max(256, want_margin if round(fit["over_gib"], 1) > DENSE_OVER_LOUD_GIB else min(want_margin, total * DENSE_MARGIN_CARD_FRACTION)))      # LAUNCHER-2022 (PC 01-01: 11.8 over, capped 3.2 of 11.5 GiB): no card cap past the crash mark
        if margin <= 256:
            return skip("the room is not below llama-server's own free figure: no margin to add")
        # DEFAULTS-1613 RAM check: the layers the margin keeps on the CPU are read from the mapped file every token, so the whole file (the moved layers are part of it) and ~1 GiB of host buffers must
        # stay in RAM; when the RAM available now minus that would leave less than DENSE_MARGIN_MIN_FREE_GIB, the margin is not applied (said: it is a default the user may wonder about)
        try:
            avail = machine.mem_available() if hasattr(machine, "mem_available") else mem_available_now()
        except Exception:
            avail = mem_available_now()
        mbytes = sum(os.path.getsize(p) for p in model_parts(a.model)) if a.model and os.path.exists(model_parts(a.model)[0]) else 0
        kv_frac = (fit["kv_gib"] / fit["need_gib"]) if fit.get("kv_gib") and fit.get("need_gib") else 1.0
        kv_cpu = margin * 2**20 * min(1.0, kv_frac)      # LAUNCHER-1932 (compact-1 Q4): the KV cache of the layers the margin keeps on the CPU lives in RAM too (its share of the margin, from the GGUF estimate; forecast)
        if avail and mbytes:
            left = (avail - mbytes - 2**30 - kv_cpu) / 2**30
            crash = round(fit["over_gib"], 1) > DENSE_OVER_LOUD_GIB
            if left < DENSE_MARGIN_MIN_FREE_GIB and crash and not asked:      # LAUNCHER-2020/2022 (rule 8; main 01-01): past the crash mark the RAM floor gives way
                if left < 0:          # main 01-01 (keeps E-596): first a shorter context of the launcher's own (it cuts the KV and the over); the margin anyway only when none fits
                    new = dense_ctx_shrink(a, ctx, machine, ls, cmd, fit["over_gib"], fail="the fit margin is applied anyway (below)")
                    if new:
                        return new, ub
                dense_margin_past_mark_line(a, left, mbytes, fit["over_gib"])
            elif left < DENSE_MARGIN_MIN_FREE_GIB:
                if not asked:
                    say(f"njae: dense spill margin not applied: about {left:.1f} GiB of RAM would be left with the model file ({mbytes / 2**30:.1f} GiB) held in RAM, under the {DENSE_MARGIN_MIN_FREE_GIB:.0f} GiB floor "
                        f"plus about {kv_cpu / 2**30:.1f} GiB of KV cache for the layers kept on the CPU (our PC run with it peaked at 16.6 GB with 3.9 GB left); closing programs or NJAE_DENSE_SPILL_MARGIN=1 changes it", err=True)
                    return None
                say(f"njae: NJAE_DENSE_SPILL_MARGIN=1: applied although about {left:.1f} GiB of RAM would be left (under the {DENSE_MARGIN_MIN_FREE_GIB:.0f} GiB floor of the default)", err=True)
    except Exception as e:
        if os.environ.get("MOE_CACHE_DEBUG") or os.environ.get("MOE_CACHE_DENSE_SPILL_MARGIN", "").strip().lower() in ("1", "true", "yes", "on"):
            say(f"njae: NJAE_DENSE_SPILL_MARGIN=1: not applied ({type(e).__name__}: {e})", err=True)
        return None
    if getattr(a, "room_gib", None) is not None and a.room_gib < 1.0:          # LAUNCHER-2022 (critic-2 N-b, N1 on 528bf4c6): on every route where the margin applies
        say("njae: other programs leave under 1 GiB of the GPU; this runs mostly on the CPU", err=True)
    new = list(cmd) if keep_slots else set_cmd_flag(list(cmd), "-np", "1", ("--parallel",))
    new = set_cmd_flag(new, "-fitt", str(margin), ("--fit-target",))
    a.margin_slots_kept = bool(keep_slots)      # critic-2 N1 on ebe29f1d: --agent / --project keep their slots, so -np is not the margin's and stays the tuner's / plan's own
    a.margin_locked = True          # critic-fable-1 L3: its own flag, so the auto-tune result is not filed under the 128k dense spill rule
    a.dense_margin_mib = margin
    a.dense_margin_source = f"dense spill margin option (llama-server free {driver:.0f} MiB - room {room * 1024:.0f} MiB)"
    say(f"njae: dense model at {int(ctx) // 1024}k: the plan needs {fit['need_gib']:.1f} GiB against a GPU room of {fit['free_gib']:.1f} GiB ({fit['over_gib']:.1f} GiB over), so llama.cpp would place everything and Windows may then page part of it into shared GPU memory (a risk, measured +959 MiB on our PC): "
        + ("--" + ("agent" if a.agent else "project") + "'s slots stay (it serves several requests at once), and a fit margin of " if keep_slots else "-np 1 (one request at a time) and a fit margin of ") + f"{margin} MiB" + (f" (capped from {want_margin} MiB at {int(DENSE_MARGIN_CARD_FRACTION * 100)} % of the card)" if want_margin > margin else (f" (not capped at {int(DENSE_MARGIN_CARD_FRACTION * 100)} % of the card: the plan is past the {DENSE_OVER_LOUD_GIB:.1f} GiB crash mark)" if margin > total * DENSE_MARGIN_CARD_FRACTION else "")) + f" (llama-server's free figure {driver / 1024:.2f} GiB minus the room; this --fit-target replaces the 256 MiB one named above), so --fit leaves that much free and may keep a few layers on the CPU. "
        + (f"This plan is {fit['over_gib']:.1f} GiB over, beyond the measured range (about {DENSE_MARGIN_MEASURED_OVER_GIB - 0.15:.1f} GiB over, at 64k): more layers stay on the CPU than were measured, and decode may be slower than below. " if fit["over_gib"] > DENSE_MARGIN_MEASURED_OVER_GIB else "") +
        f"On our test PC, two separate tests with different arms (not comparable with each other; both drafting off): (A) AMD RX 9070 XT, Vulkan, Qwen3.8-27B UD-Q3_K_XL, 64k, 6 turns, n=2 per arm, forecast; measured with typed -np 1 --gpu-margin 1.54, q8_0 KV, -ub 512; this launcher-chosen path is built, not measured; other models and GPUs not measured): prompt +61 to +108 % per context band, decode -2 to 0 %, "
        f"whole conversation 34 % shorter at fixed work (raw wall 116 s vs 186 s), 63 of 66 layers on the GPU instead of 66; (B) a later run with its own arms, Qwen3.8-27B IQ4_XS at 64k: decode +6.8 % at equal prefill (n1223np1q, forecast). Same-meaning quality check passed on our PC (27B Q3_K_XL -ngl 63 against stock: KLD 0.0011, top-1 98.56 %, 0 task flips, n1223np1q, forecast). "
        f"--exact, NJAE_DENSE_SPILL_MARGIN=0, or your own -np / -fitt / --fit-target turn it off (on " + ("because NJAE_DENSE_SPILL_MARGIN=1" if asked else "by default") + ")", err=True)
    return new, ub


NGRAM_DEFAULT_ON = True              # DEFAULTS-1613 (owner 2026-12-21: "why is MTP and [n-gram] not already on? ... Why do we have to turn something on?"): drafting is ON for users on any dense, non-recurrent model (measured: dense qwen3 wholly on the GPU; main 12-21 widened it), OFF only in our own speed tests (chainkit arms pass --no-ngram, TOOLS-1614); --no-ngram / MOE_CACHE_NGRAM=0 / --exact turn it off
NGRAM_ARCHS = ("qwen3",)            # GGUF general.architecture values measured: Qwen3-4B-Instruct-2507 (dense) only; a hybrid / recurrent file is never in scope (checkpoints, not measured)
NGRAM_ARGS = ["--spec-type", "ngram-simple"]
NGRAM_MEASURED = ("Qwen3-4B Q4_K_M on our test laptop (RTX 4060, Vulkan b12969 build, one pass, forecast): a typo-fix answer 7.4x decode (74.8 to 553.8 tok/s), chat / extract / rewrite 0.98-1.00x, "
                  "same-meaning check passed on this one model, 48 copy-edit prompts, with the model wholly on the GPU and with half its layers on the CPU (as many tasks right as without it, no looping, drafts accepted; speed with layers on the CPU not measured); "
                  "other dense models, --agent / --project, several slots and a vision projector are not measured "
                  "(on there too; --no-ngram turns it off); the PC check is pending")
# LAUNCHER-1855 (rule 8, decode-1741-1 12-27): only a flag that PICKS a drafter is your own speculation: --spec-type, --spec-default, a draft model (-md / -hfd and their
# spellings). Tuning flags (--spec-ngram-*, --spec-draft-n-*, --spec-draft-p-min, draft-model threads / devices / cache types ...) pick no drafter: before this fix any --spec-*
# counted, the launcher dropped its n-gram and the run had no drafting at all. They now pass through beside the launcher's own speculation and the start line names them.
NGRAM_USER_PICK = ("--spec-type", "--spec_type", "--spec-default", "--spec_default", "--spec-draft-model", "--spec_draft_model", "-md", "--model-draft", "--model_draft",
                   "--spec-draft-hf", "--spec_draft_hf", "-hfd", "-hfrd", "--hf-repo-draft", "--hf_repo_draft")
NGRAM_USER_TUNE = ("--spec-", "--spec_", "--draft", "--lookup-cache", "-lcs", "-lcd", "-ctkd", "-ctvd", "-devd", "-ngld", "-td", "-tbd", "-otd", "-cmoed", "-ncmoed",
                   "--device-draft", "--gpu-layers-draft", "--n-gpu-layers-draft", "--threads-draft", "--threads-batch-draft", "--cache-type-k-draft", "--cache-type-v-draft",
                   "--override-tensor-draft", "--cpu-moe-draft", "--n-cpu-moe-draft", "--prio-draft", "--poll-draft")
NGRAM_USER_PREFIX = NGRAM_USER_PICK          # older name, kept for callers outside this file
NGRAM_USER_ENV = ("LLAMA_ARG_SPEC_TYPE", "LLAMA_ARG_SPEC_DRAFT_MODEL", "LLAMA_ARG_SPEC_DRAFT_HF_REPO",          # this build's names (critic e6163149 N1; --spec-default has none)
                  "LLAMA_ARG_MODEL_DRAFT", "LLAMA_ARG_HFD", "LLAMA_ARG_HF_REPO_DRAFT")                             # older builds' spellings: harmless extras
NGRAM_USER_INI = ("spec-type", "spec-default", "spec-draft-model", "model-draft", "md", "spec-draft-hf", "hf-repo-draft", "hfd", "hfrd")
NGRAM_EMBED_FLAGS = ("--embedding", "--embeddings", "--rerank", "--reranking", "--pooling")


def _flag_name(x):
    return str(x).split("=", 1)[0]


def ngram_user_spec(extra, env=None):
    """The reason (text) when your own arguments, LLAMA_ARG_* variables or a config.ini PICK a drafter (--spec-type, --spec-default or a draft model, `=` forms too), else None.
    Tuning flags alone are not (ngram_user_tuning; LAUNCHER-1855). The MTP flags the launcher itself added are the caller's to tell apart (mtp_in_args)."""
    e = os.environ if env is None else env
    for x in [str(t) for t in extra]:
        if _flag_name(x) in NGRAM_USER_PICK:
            return f"your own {_flag_name(x)}"
    for k in e:
        if k.startswith(NGRAM_USER_ENV) and (e.get(k) or "").strip():
            return f"your own {k}"
    if config_ini_spec_types(e):
        return "a spec-type in your config.ini"
    try:                    # critic L2: a drafter key of a config.ini (spec-type, spec-default, a draft model); tuning keys such as draft-max pick no drafter (LAUNCHER-1855)
        for path in llama_config_ini_paths(e):
            try:
                ini = parse_llama_ini(open(path, encoding="utf-8", errors="replace").read())
            except OSError:
                continue
            for sec in ("*", "default"):
                for k, v in (ini.get(sec) or {}).items():
                    if str(v).strip() and str(k).lstrip("-").replace("_", "-") in NGRAM_USER_INI:
                        return f"your config.ini ({k})"
    except Exception:
        pass
    return None


def ngram_user_tuning(extra):
    """LAUNCHER-1855: your speculation tuning flags (they pick no drafter, so they pass through beside the launcher's own speculation), for the start line."""
    out = []
    for x in [str(t) for t in extra]:
        n = _flag_name(x)
        if n.startswith(NGRAM_USER_TUNE) and n not in NGRAM_USER_PICK and n not in ("--special",) and n not in out:
            out.append(n)
    return out


def _ngram_tuning_note(f):
    """LAUNCHER-1855 (critic e6163149 F1): ngram-simple reads only the --spec-ngram-simple-* settings; the other tuning flags pass through and do nothing for it."""
    t = f.get("user_tuning") or []
    own = [x for x in t if x.replace("_", "-").startswith("--spec-ngram-simple-")]
    other = [x for x in t if x not in own]
    out = ""
    if own:
        out += f"; your {', '.join(own)} tune{'s' if len(own) == 1 else ''} it"
    if other:
        out += f"; your {', '.join(other)} pass{'es' if len(other) == 1 else ''} through but do{'es' if len(other) == 1 else ''} nothing for ngram-simple (settings of other drafters)"
    return out


def ngram_decide(want, f):
    """LAUNCHER-1855: _ngram_decide, and an off line says when your tuning flags then tune nothing (no drafter runs: not MTP, not one of yours)."""
    on, line, say_it = _ngram_decide(want, f)
    t = f.get("user_tuning") or []
    if not on and t and not f.get("user_spec") and not f.get("mtp_on"):
        line += f"; your {', '.join(t)} pick{'s' if len(t) == 1 else ''} no drafter, so no drafting runs (--spec-type or --ngram picks one)"
    return on, line, say_it


def _ngram_decide(want, f):
    """DECODE-1612: -> (on, one-line reason, say). want: True (--ngram), False (--no-ngram), None (default). f: the facts (see ngram_args). say: print the reason (on, or asked for and refused,
    or turned off by you); DEFAULTS-1703 (rule 6, main 12-25): every start says it, off included, with the reason. Order: your own choice, the scope conditions, then the default.
    A --ngram (or NJAE_NGRAM=1) of yours is honoured on a mixture-of-experts or recurrent model too (the default there stays off: not measured), and the on line says so."""
    asked = want is True or (f.get("env") or "").strip() == "1"
    off_by_you = want is False or (f.get("env") or "").strip() == "0"
    if f.get("exact"):
        return False, "njae: n-gram drafting off (--exact)", True
    if off_by_you:
        return False, f"njae: n-gram drafting off ({'--no-ngram' if want is False else 'NJAE_NGRAM=0'})", True
    if f.get("user_spec") and not f.get("stock") and not f.get("mtp_on"):
        # DEFAULTS-1703 (engine-b2-1 12-25): your own --spec-type is not "off": it runs as you gave it; the launcher adds no n-gram flags of its own
        return False, (f"njae: n-gram drafting not added by the launcher: {f['user_spec']} sets the speculation, and it runs as you gave it"
                       + (f"; {f['user_spec'].replace('your own ', 'your ')} wins over --ngram (one speculation setting at a time)" if asked else "")), True
    if not (NGRAM_DEFAULT_ON or asked):
        return False, "njae: n-gram drafting off: off by default in this build (--ngram or NJAE_NGRAM=1 turns it on)", True
    why = None
    if f.get("stock"):
        why = "--stock is the comparison arm"
    elif f.get("user_spec"):
        why = f"speculation is set by {f['user_spec']}: left as given"
    elif f.get("mtp_on"):
        why = "MTP is on (the two were not measured together)"
    elif not f.get("dense") and not asked:
        why = "a mixture-of-experts model (each drafted token reads more experts; MTP is the drafting there; --ngram turns it on anyway)"         # DEFAULTS-1613 (main 12-21): dense models of any architecture only
    elif f.get("recurrent") and not asked:
        why = "the model has recurrent / hybrid layers (not measured; --ngram turns it on anyway)"
    elif f.get("embeddings"):
        why = "an embeddings / rerank server"
    elif not f.get("server_has"):
        why = "this llama-server has no ngram-simple speculative type in its --help"
    # DEFAULTS-1613 (main 12-21, owner "Yes, all ON"): CPU offload is no longer a gate (measured with the whole model on the GPU only: said in the on line); ngram-simple drafts only where it
    # finds a match, so text with no repeats costs little (chat / extract / rewrite 0.98-1.00x measured)
    if why:
        # DEFAULTS-1613: with the default on, a model of the measured kind (qwen3, not recurrent) that loses it says why (a default the user would have had); other models stay quiet
        return False, f"njae: n-gram drafting off: {why}", True
    unmeasured = "a mixture-of-experts" if not f.get("dense") else ("a recurrent / hybrid" if f.get("recurrent") else "")
    if unmeasured:       # DEFAULTS-1703: your --ngram on a model kind we have not measured: on, and said so
        return True, (f"njae: n-gram drafting on ({' '.join(NGRAM_ARGS)}) because you asked for it; NOT measured on {unmeasured} model (the default there is off); "
                      + "--no-ngram turns it off" + _ngram_tuning_note(f)), True
    return True, (f"njae: n-gram drafting on ({' '.join(NGRAM_ARGS)}): copies runs of tokens already in the prompt or the answer and lets the model check them; "
                  f"{NGRAM_MEASURED}; --no-ngram or NJAE_NGRAM=0 turns it off" + _ngram_tuning_note(f)), True


def ngram_over_mtp(a, extra, env=None, ls=None, model=None, dense=False, ctx=None, machine=None, will_ngram=None):
    """DEFAULTS-1703 (main 12-25, rule 8: a refused --ngram is a silent ignore): a --ngram (or NJAE_NGRAM=1) of yours turns the MTP DEFAULT off, with one line; with --mtp
    of yours as well the start is refused (one drafting at a time). Not under --exact or --stock, or with a --spec-type of your own (that one wins, and ngram_decide says so)."""
    env = os.environ if env is None else env
    a.ngram_blocked_why = None          # compact-1 cc2d555e N1: each plan decides afresh (no reason carried over from an earlier plan of the same a)
    asked = getattr(a, "ngram", None) is True or (env.get("MOE_CACHE_NGRAM") or "").strip() == "1"
    if not asked or getattr(a, "exact", False) or getattr(a, "stock", False) or ngram_user_spec(extra, env):
        return
    src = "--ngram" if getattr(a, "ngram", None) is True else "NJAE_NGRAM=1"          # compact-1 3956a2ca N2: name where it came from
    if getattr(a, "mtp", None) is True:
        raise SystemExit(f"njae: --mtp and {src} both asked for: llama-server runs one speculative drafting at a time. Keep one: --mtp (the default on a model with an MTP "
                         "head) or --ngram (then MTP is turned off)")
    if getattr(a, "mtp", None) is None:
        # compact-1 3956a2ca F1: MTP goes off only when the n-gram drafting will really go on (a server with ngram-simple, not an embeddings server, not --cpu-only,
        # a readable header): the n-gram verdict is taken first, quietly, on a copy, with MTP off
        import copy
        probe = copy.copy(a); probe.mtp = False
        if will_ngram is None:
            try:
                will_ngram = bool(ngram_args(probe, ls, model, list(extra), ctx, machine, exact=getattr(a, "exact", False), quiet=True)) if model else False
            except Exception as e:          # compact-1 a10210de N4: the failure is named, not swallowed
                will_ngram = False
                probe.ngram_why = f"njae: n-gram drafting off: the n-gram check failed: {e or type(e).__name__}"
        if not will_ngram:
            # main 12-25: MTP stays, and the n-gram line says why your --ngram did not take. compact-1 a10210de N1: the real ngram_args runs after mtp_args put MTP in the
            # command, and would say "MTP is on" (as if --no-mtp --ngram would run it); it prints the probe's reason instead (a.ngram_blocked_why), so the cause is said once, truly
            if getattr(probe, "ngram_why", "") and probe.ngram_why != "not decided":
                a.ngram_blocked_why = probe.ngram_why
            if model and mtp_will_run(a, ls, model, extra, dense):
                say(f"njae: MTP stays on: your {src} cannot run here (the n-gram line says why)", err=True)
            return
        would = bool(model) and mtp_will_run(a, ls, model, extra, dense)          # said only when MTP would have run (a model with a head, a server with draft-mtp)
        a.mtp = False
        if would:
                say(f"njae: MTP off because you asked for {src} (one speculative drafting at a time; --mtp instead of --ngram keeps MTP)")          # DEFAULTS-1761: doing what you asked: information


def _ngram_asked(a, env=None):
    """DEFAULTS-1761: a --ngram (or NJAE_NGRAM=1) of yours: only then is an n-gram off line a warning (stderr)."""
    env = os.environ if env is None else env
    return getattr(a, "ngram", None) is True or (env.get("MOE_CACHE_NGRAM") or "").strip() == "1"


def ngram_args(a, ls, model, extra, ctx, machine, exact=False, quiet=False):
    """The --spec-type ngram-simple arguments (an empty list when off) and the reason, decided BEFORE the placement and fit stages so their GPU plan counts the output buffers the flag adds
    (plan review F1: +(1 + 48 rows) x vocab x 4 B per slot at most; a.ngram_gib_per_slot). Sets a.ngram_on / a.ngram_why for the plan file. The auto-tune never sees it: the scope is a dense model
    wholly on the GPU, where it tunes no placement (critic L4); a probe load that did run with it would be stored with spec=True and counted as such."""
    a.ngram_on, a.ngram_why, a.ngram_gib_per_slot = False, "not decided", 0.0
    a.ngram_moe_bytes = 0
    blocked = getattr(a, "ngram_blocked_why", None)
    if blocked:          # compact-1 a10210de N1: ngram_over_mtp's probe found your --ngram cannot run here; that reason, not "MTP is on"
        a.ngram_why = blocked
        if not quiet:
            say(blocked, err=True)
        return []
    if getattr(a, "cpu_only", False):
        a.ngram_why = "njae: n-gram drafting off: --cpu-only (the n-gram stage plans GPU buffers; not set up for a CPU-only server)"
        if not quiet:
            say(a.ngram_why, err=_ngram_asked(a))          # DEFAULTS-1703 (compact-1 F2): every start says it; DEFAULTS-1761: a warning only when you asked for it
        return []
    try:
        planner_path()
        from gguf_plan import ngram_header_facts, ngram_gib_per_slot
        h = ngram_header_facts(model)
    except Exception as e:
        a.ngram_why = f"njae: n-gram drafting off: the model header could not be read ({e or type(e).__name__})"
        if not quiet:
            say(a.ngram_why, err=_ngram_asked(a))          # DEFAULTS-1703 (compact-1 F2); DEFAULTS-1761
        return []
    mtp_on = bool(mtp_in_args(extra))
    own = None if mtp_on else ngram_user_spec(extra)
    np_arg = arg_after(extra, "-np", "--parallel") or os.environ.get("LLAMA_ARG_N_PARALLEL")
    try:
        _dense = bool(is_dense_model(model))
    except Exception:
        _dense = False
    f = {"exact": exact, "stock": bool(getattr(a, "stock", False)), "agent": bool(getattr(a, "agent", False) or getattr(a, "project", None)), "env": os.environ.get("MOE_CACHE_NGRAM", ""), "user_spec": own, "user_tuning": ngram_user_tuning(extra), "mtp_on": mtp_on, "arch": h["arch"], "recurrent": h["recurrent"],
         "mmproj": bool(arg_after(extra, *MMPROJ_FLAGS) or getattr(a, "mmproj", None) or any(str(x).startswith(("--mmproj=", "-hf", "--hf-repo")) for x in extra)),
         "embeddings": any(str(x).split("=", 1)[0] in NGRAM_EMBED_FLAGS for x in extra), "np_user": np_in(extra) if np_arg else None, "in_scope_hint": bool(_dense and not h["recurrent"]), "dense": _dense,
         "server_has": False, "fits": None}
    quick = ngram_decide(getattr(a, "ngram", None), {**f, "server_has": True, "fits": True})        # the cheap conditions first: the help text and the GPU check run only when everything else holds
    if quick[0]:
        try:
            f["server_has"] = "ngram-simple" in ls_help(ls)
        except Exception:
            f["server_has"] = False
        if f["server_has"] and not h.get("vocab"):
            # DEFAULTS-1703 (main 12-25 test): ngram_header_facts gives vocab 0 for a file it cannot read (it does not raise); checked only here, where the buffers are sized,
            # so --exact, --stock and the other reasons keep their own line
            a.ngram_why = "njae: n-gram drafting off: the model header could not be read (no vocabulary size in it)"
            if not quiet:
                say(a.ngram_why, err=_ngram_asked(a))          # DEFAULTS-1761
            return []
        if f["server_has"]:
            a.ngram_gib_per_slot = ngram_gib_per_slot(h["vocab"])          # the dense fit and the MoE placement below count it (a.ngram_moe_bytes)
            f["fits"] = True          # DEFAULTS-1613: not a gate any more; the plan counts the n-gram buffers (a.ngram_gib_per_slot) wherever it puts the layers
    on, why, say_it = ngram_decide(getattr(a, "ngram", None), f)
    a.ngram_on, a.ngram_why = on, why
    # DEFAULTS-1703 (compact-1 F1, main 12-25): the dense fit counts the buffers per slot (dense_gpu_fit_pair / measured_need); the MoE placement takes them off its free figure,
    # all slots at once (gpu_room_inputs and the out-of-memory re-plan, as the vision projector's share), so a --ngram of yours on a MoE model is planned with them
    a.ngram_moe_bytes = int(a.ngram_gib_per_slot * np_in(extra) * 2**30) if (on and not f.get("dense")) else 0
    if not on:
        a.ngram_gib_per_slot = 0.0
    if say_it and not quiet:
        say(why, err=(not on) and _ngram_asked(a))          # DEFAULTS-1761 (compact-1 babbe402 N2): a plain default's off line is information (stdout, plan notes); a warning only for a --ngram of yours that does not run
    return list(NGRAM_ARGS) if on else []


def ngram_verify(a, cmd):
    """DEFAULTS-1613 (main 12-21): n-gram drafting stays on when the finished plan puts layers on the CPU (it was the late undo of the whole-model-on-GPU scope, plan review F1); kept as the hook
    for a later check of the finished command."""
    return cmd


HANDOVER_DEFAULT_ON = True           # CACHE-1421 hand-over default; DEFAULTS-1613 (owner 2026-12-21: every built speed feature on for users): on for users wherever its own check passes, not only our PC class; MOE_CACHE_HANDOVER=0 or --exact turns it off. The same-meaning gate ran on the b12969 patch build (digest a7fb5fd531b7c5ab); its re-run on the b13565 port (HANDOVER_PATCH_DIGEST) and the 0107 PC proof are owed to the PC confirm night (PATCH-1336 P7)
HANDOVER_CAP = 400                   # GGML_SCHED_HANDOVER_MAX_NODES (patch 0101): one Inkling 4-arm run and one Qwen3.6 n=1 no-cap arm on our PC, no sweep
HANDOVER_PATCHES = ("0099", "0101", "0107")      # the hand-over, its cap + engage counter, the NaN fix (CACHE-1518)
HANDOVER_PATCH_DIGEST = "1de73fd28ea89302"       # PATCH-1336: the b13565 port of 0099/0101/0107. First 16 hex of sha256(cat 0099-* 0101-* 0107-*) at review time (tests/handover_default_launch_test.py recomputes it from patches/llama.cpp: an edited patch fails until re-reviewed)
HANDOVER_MEASURED = ("our test PC only: Windows, AMD RX 9070 XT 16 GB, Vulkan; 8k, 64k and 128k; one client; MTP off (typed env, n=2, forecast, Qwen4-35B-A3B Q4_K_M, 12-20): faster decode; same-meaning gate passed on our test laptop with the llama.cpp b12969 build of these patches (RTX 4060, Qwen4-35B-A3B UD-IQ3_XXS, 31 expert layers on the CPU, one run: same top token 100 %, 142 of 202 tasks right with and without it, no looping); "
                     "the gate is not yet re-run on this b13565 build (planned on our test PC); other machines, contexts, --agent / --project and MTP are not measured")     # DEFAULTS-1613: what is measured is said, no longer a gate (the owner: not measured = on)
HANDOVER_USER_FLAGS = ("-ot", "--override-tensor", "-dev", "--device", "-ts", "--tensor-split", "-sm", "--split-mode", "-mg", "--main-gpu", "-ngl", "--n-gpu-layers", "--gpu-layers")
HANDOVER_USER_ENV = ("LLAMA_ARG_OVERRIDE_TENSOR", "LLAMA_ARG_DEVICE", "LLAMA_ARG_TENSOR_SPLIT", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_MAIN_GPU", "LLAMA_ARG_N_GPU_LAYERS")


def llama_handover_digest(ls):
    """The 'patch handover content <16 hex>' line of the kit's PATCHES-moe-cache.txt (tools/bundle_llama_patched.sh: the digest of patches 0099 + 0101 + 0107 as built), or None."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(ls)), "PATCHES-moe-cache.txt"), encoding="utf-8", errors="replace") as f:
            for line in f:
                m = re.fullmatch(r"patch handover content ([0-9a-f]{16})", line.rstrip("\r\n"))
                if m:
                    return m.group(1)
    except Exception:
        return None
    return None


def handover_kit_why(ls):
    """None when the kit carries the hand-over patches with exactly the reviewed content, else why not (R21 F7/F10)."""
    codes = llama_patch_codes(ls)
    if not codes:
        return "the kit's patch list is missing or unreadable (PATCHES-moe-cache.txt)"
    missing = [c for c in HANDOVER_PATCHES if c not in codes]
    if missing:
        return "the kit lacks patch " + ", ".join(missing) + " (the hand-over needs " + ", ".join(HANDOVER_PATCHES) + ")"
    d = llama_handover_digest(ls)
    if d != HANDOVER_PATCH_DIGEST:
        return "the kit's hand-over patches are not the reviewed ones (digest " + (d or "missing") + ")"
    return None


HANDOVER_FLAG_OFF = [False]      # set from --no-handover at the end of every parse_server() call (as WATCH_OFF is)


def handover_switch():
    """-> (asked, off): NJAE_HANDOVER=1 asks for it where the scope holds, 0 turns it off; junk is said and ignored."""
    if HANDOVER_FLAG_OFF[0]:        # --no-handover (DEFAULTS-1613 rule 6): the feature's own off flag wins over MOE_CACHE_HANDOVER
        return False, True
    v = os.environ.get("MOE_CACHE_HANDOVER", "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True, False
    if v in ("0", "false", "no", "off"):
        return False, True
    if v:
        say(f"njae: NJAE_HANDOVER={v}: not understood (1 or 0): ignored", err=True)
    return False, False


HANDOVER_NO_PROBE_WHY = "the card could not be isolated (no device probe result)"
HANDOVER_NVIDIA_RE = re.compile(r"nvidia|geforce|quadro|tesla", re.I)
HANDOVER_NVIDIA_WHY = ("the picked GPU is an NVIDIA card on Vulkan: the server hung at its first request with the hand-over on, on our one test laptop (RTX 4060, "
                       "Linux, NVIDIA driver 620.85, Qwen4-35B-A3B UD-IQ3_XXS at 64k: 7 of 8 starts hung with it on, 4 of them knob-screen arms; 6 of 6 answered with it off). "
                       "Other NVIDIA drivers and Windows are not tested either way. Off until that is fixed; NJAE_HANDOVER=1 turns it on anyway")


HANDOVER_RDNA4_RE = re.compile(r"gfx12\d\d|\bRX\s*9\d{3}\b|\bR9\d{3}\b", re.I)    # RDNA4: RX 9060 / 9070 (XT), Radeon AI PRO R9700; RADV adds "(RADV GFX1201)"
HANDOVER_SCRATCH_WHY = ("in long prompts llama.cpp's flash attention copies the KV cache into a scratch buffer that grows in 16 MiB steps, and with the hand-over on the old buffers "
                        "stay allocated until the prompt ends, so the card can run out of GPU memory (HTTP 500 after about 41k tokens on our test laptop, RTX 4060 8 GB, f16 KV cache). "
                        "llama.cpp takes that path in llama-server's default setup (several slots sharing one KV cache, flash attention) on AMD and NVIDIA cards, on Intel Xe cards whose "
                        "flash-attention kernel reads row lists, on AMD cards before RDNA4 also without shared slots, and on every card with a quantized KV cache. "
                        "It stays on only on an AMD RDNA4 card on Windows (our test PC ran 64k and 128k with it without an error, one run each; Windows probably moves what does not fit into shared memory instead of failing). "
                        "Off until the fix is in; NJAE_HANDOVER=1 turns it on anyway")
HANDOVER_KV_WHY = ("the KV cache is quantized (--cache-type-k / --cache-type-v, or the draft model's -ctkd / -ctvd): llama.cpp's flash attention then converts it into a scratch buffer "
                   "that grows in 16 MiB steps in long prompts, and with the hand-over on the old buffers stay allocated until the prompt ends, so the card can run out of GPU memory. "
                   "Off until the fix is in; NJAE_HANDOVER=1 turns it on anyway")
HANDOVER_KV_PLAIN = ("f16", "bf16", "f32")


def handover_vendor_why(a, machine=None):
    """ENGINE-1673 / ENGINE-1705 (rule 8 guards): why the hand-over default stays off on this card, or None. NVIDIA on Vulkan: 1673 (a hang). Any other Vulkan card: 1705
    (the gated scratch growth can run the card out of GPU memory; llama-server's shared-slot default sends AMD, NVIDIA and Intel Xe down that path), except an AMD RDNA4 card
    on Windows, the one class measured with it (our test PC, 64k and 128k, n=1 each, no error; that Windows pages what does not fit instead of failing is likely, not recorded).
    machine None (unknown OS) counts as Windows, the measured case, only for RDNA4. Not applied when NJAE_HANDOVER=1 asks for it (handover_stage).
    Called before the command exists (phase A), so the KV type is checked apart (handover_kv_why). Remove the 1705 part when patches 0127 and 0128 (ENGINE-1705 fix) are in the kit and their PC A/B is done."""
    gpu = getattr(a, "ho_gpu", None)
    if gpu and str(gpu[0]).startswith("Vulkan"):
        if HANDOVER_NVIDIA_RE.search(str(gpu[1])):
            return HANDOVER_NVIDIA_WHY
        if not HANDOVER_RDNA4_RE.search(str(gpu[1])):
            return "the picked GPU is not an AMD RDNA4 card (RX 9000 series): " + HANDOVER_SCRATCH_WHY
        if machine is not None and not getattr(machine, "windows", False):
            return "the picked GPU is an AMD RDNA4 card, but not on Windows: " + HANDOVER_SCRATCH_WHY
    return None


def handover_kv_why(cmd):
    """ENGINE-1705 (rule 8 guard): the hand-over default stays off when the command quantizes the KV cache (llama.cpp's flash attention then takes the growing-scratch path on every
    vendor), or None. Not applied when NJAE_HANDOVER=1 asks for it."""
    for flags, env_name in ((("--cache-type-k", "-ctk"), "LLAMA_ARG_CACHE_TYPE_K"), (("--cache-type-v", "-ctv"), "LLAMA_ARG_CACHE_TYPE_V"),
                            (("--spec-draft-type-k", "-ctkd", "--cache-type-k-draft"), "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K"),
                            (("--spec-draft-type-v", "-ctvd", "--cache-type-v-draft"), "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V")):
        t = arg_after(cmd, *flags) or os.environ.get(env_name, "")   # llama-server reads the env when the flag is absent
        if t and str(t).strip().lower() not in HANDOVER_KV_PLAIN:
            return HANDOVER_KV_WHY
    return None


HANDOVER_USER_ENV_WHY = "your own GGML_SCHED_HANDOVER / GGML_VK_VISIBLE_DEVICES decides"   # ENGINE-2052: handover_stage says "on" instead when yours turns it on


def handover_scope_why(a, cmd, ctx, ls, machine, user_argv, final=False):
    """The first condition of the hand-over default that fails (a short reason), or None when all hold (R21 plan_handover_default.md, conditions 1-9). Pure: says nothing, changes nothing.
    final=True is the check on the finished command (after the auto-tune and the commit check): the kit and pin conditions were decided already."""
    if getattr(a, "exact", False):
        return "--exact"
    gpu = getattr(a, "ho_gpu", None)
    if not gpu:
        return "no GPU listing"
    if not str(gpu[0]).startswith("Vulkan"):
        return "the picked GPU is not a Vulkan device (patch 0099 has the hand-over hooks only in the Vulkan backend)"
    if is_igpu_name(str(gpu[1])):
        return "the picked GPU is an integrated GPU / APU (it shares system RAM: nothing to overlap)"
    ag = getattr(a, "ho_ag", None)
    if ag is not None and "," in str(ag[0]):
        return "more than one GPU is picked (patch 0099 hands over to exactly one GPU backend)"
    if ag is None and int(getattr(a, "ho_n_vulkan", 0) or 0) != 1:
        return "more than one Vulkan device is visible and the launcher picked none (the patch refuses every graph then, n1213ho7)"
    if os.environ.get("GGML_SCHED_HANDOVER", "").strip() or os.environ.get("GGML_VK_VISIBLE_DEVICES", "").strip():
        return HANDOVER_USER_ENV_WHY
    # your own GGML_SCHED_HANDOVER_MAX_NODES is not a reason to stay off: it is kept below (handover_stage)
    # DEFAULTS-1613: Windows, the AMD 16 GB class, the 8k/64k/128k bands, --agent / --project and MTP were 'not measured' limits, not correctness ones: dropped (HANDOVER_MEASURED says what was run)
    if any(str(x) in HANDOVER_USER_FLAGS or str(x).startswith(("--override-tensor=", "--device=", "--tensor-split=", "--split-mode=", "--main-gpu=", "--n-gpu-layers=", "--gpu-layers=", "-ngl=")) for x in user_argv):
        return "your own -ot / --device / --tensor-split / --split-mode / --main-gpu / -ngl wins"
    if any(os.environ.get(k) for k in HANDOVER_USER_ENV):
        return "a LLAMA_ARG_ environment variable of yours sets one of those"
    ncm = arg_after(cmd, "--n-cpu-moe", "-ncmoe")
    ot = arg_after(cmd, "-ot", "--override-tensor") or ""
    if not ((ncm and str(ncm).isdigit() and int(ncm) > 0) or ("exps" in ot and "=CPU" in ot)):
        return "no expert layers on the CPU in the final command (nothing to hand over)"
    if not final:
        kit = handover_kit_why(ls)
        if kit:
            return kit
        pin = getattr(a, "ho_pin", None)
        if pin and not pin[0]:
            return "the card could not be isolated: " + str(pin[2])
        if ag is not None and not pin:
            return HANDOVER_NO_PROBE_WHY
    return None


def handover_stage(a, cmd, env, ctx, ls, machine, user_argv):
    """CACHE-1421 hand-over default, phase B (R21 F4): called once with the command the auto-tune is about to see. When NJAE_HANDOVER=1 (or HANDOVER_DEFAULT_ON) and every condition of
    handover_scope_why holds, the server gets GGML_SCHED_HANDOVER=1, the cap, and llama.cpp sees only the picked card (GGML_VK_VISIBLE_DEVICES + --device from the early raw-order probe, phase A).
    Returns the command; env is changed in place. a.handover_on / a.handover_why record the outcome for the plan file."""
    a.handover_on, a.handover_why, a.handover_undo = False, None, None
    asked, off = handover_switch()
    if off or not (HANDOVER_DEFAULT_ON or asked):
        a.handover_why = ("--no-handover" if HANDOVER_FLAG_OFF[0] else "MOE_CACHE_HANDOVER=0") if off else "off by default (opt-in with NJAE_HANDOVER=1)"
        if HANDOVER_FLAG_OFF[0]:
            say("njae: hand-over off: --no-handover", err=True)
        return cmd
    try:
        why = handover_scope_why(a, cmd, ctx, ls, machine, user_argv)
        if not asked and (not why or why == HANDOVER_NO_PROBE_WHY):
            why = handover_vendor_why(a, machine) or handover_kv_why(cmd) or why   # ENGINE-1673 / 1705: checked last, so a start that is off for another reason says that one (phase A skips the probe for this card, so 'no device probe result' is the guard's)
    except Exception as e:
        why = f"not decided ({type(e).__name__}: {e})"
    if why:
        a.handover_why = why
        kit_has = not handover_kit_why(ls) if ls else False        # DEFAULTS-1613: said where it could have run (our kit), not on every stock llama-server or all-GPU plan
        user_ho = (os.environ.get("GGML_SCHED_HANDOVER") or "").strip()
        if user_ho and _handover_on(user_ho) and why == HANDOVER_USER_ENV_WHY:
            # ENGINE-2052 (rule 8; n0102ho2052 arm B): the user's own GGML_SCHED_HANDOVER has it ON, so "off" would be wrong; the launcher keeps it (critic 978be53d F1: and says whether it hid a device itself)
            if (os.environ.get("GGML_VK_VISIBLE_DEVICES") or "").strip() or arg_after(user_argv, "--device", "-dev"):
                devs = ("the launcher leaves it and the devices as you set them (your own GGML_VK_VISIBLE_DEVICES or --device); when llama.cpp runs on a Vulkan device "
                        "other than Vulkan0 (the first one, which holds all of Vulkan's pinned memory unless both import it) it can keep the normal path on every graph (engaged on 0 % of decode graphs in our test PC runs, RX 9070 XT behind its iGPU): "
                        "see the plugin's start line and the hand-over summary")
            elif getattr(a, "vk_visible", None):
                devs = f"the launcher leaves it as you set it and shows llama.cpp only the picked card (GGML_VK_VISIBLE_DEVICES={a.vk_visible}, the line above)"
            else:
                devs = ("the launcher leaves it as you set it; it found no other Vulkan device to hide, or could not read the device order: "
                        "see the plugin's start line and the hand-over summary for whether it engaged")
            # critic 978be53d F2: the plan file's reason carries the same caveat
            a.handover_why = f"on by your own GGML_SCHED_HANDOVER={user_ho}; " + devs
            say(f"njae: hand-over: on by your own GGML_SCHED_HANDOVER={user_ho}; {devs}", err=True)
            return cmd
        if asked or (kit_has and "no expert layers on the CPU" not in why and "not a Vulkan device" not in why):
            say(f"njae: hand-over off: {why}", err=True)
        return cmd
    pin = getattr(a, "ho_pin", None)
    prev_dev = arg_after(cmd, "--device", "-dev")
    new = list(cmd)
    undo = {"env": [], "device": prev_dev}
    if pin and pin[0]:
        new = set_cmd_flag(new, "--device", pin[1], ("-dev",))
        env.append(("GGML_VK_VISIBLE_DEVICES", pin[0]))
        undo["env"].append("GGML_VK_VISIBLE_DEVICES")
        a.vk_visible = pin[0]
    env.append(("GGML_SCHED_HANDOVER", "1"))
    undo["env"].append("GGML_SCHED_HANDOVER")
    cap_user = os.environ.get("GGML_SCHED_HANDOVER_MAX_NODES", "").strip()
    if not cap_user:
        env.append(("GGML_SCHED_HANDOVER_MAX_NODES", str(HANDOVER_CAP)))
        undo["env"].append("GGML_SCHED_HANDOVER_MAX_NODES")
    a.handover_on, a.handover_undo = True, undo
    a.handover_cap = cap_user or str(HANDOVER_CAP)
    a.handover_cap_user = bool(cap_user)
    card = (getattr(a, "ho_gpu", None) or ("", "the card"))[1]
    say(f"njae: hand-over ON ({'MOE_CACHE_HANDOVER=1' if asked else 'default'}): GGML_SCHED_HANDOVER=1 (the next GPU split is submitted before the CPU split runs), cap GGML_SCHED_HANDOVER_MAX_NODES={a.handover_cap}"
        + (" (yours)" if cap_user else " (our measurement: one Inkling run and one Qwen3.6 arm on our PC, no sweep)")
        + (f", llama.cpp sees only {card} (GGML_VK_VISIBLE_DEVICES={pin[0]}, Vulkan's raw device order" + (f"; it is {pin[1]} there" if pin[1] != prev_dev else "") + ")" if pin and pin[0] else "")
        + f". Measured on {HANDOVER_MEASURED}; this launcher path built, not measured. The server prints 'hand-over: ... engaged on N % of decode graphs' every 512 graphs and at exit. "
          "NJAE_HANDOVER=0 or --exact turns it off", err=True)
    return new


def handover_verify(a, cmd, env, ctx, ls, machine, user_argv):
    """Phase B check on the FINISHED command (after the auto-tune, the commit check and the cache record): a later stage may have taken the experts off the CPU or changed the plan below a condition.
    Then the hand-over and the pin are undone together (the pin alone was never measured: its docstring says ONLY while the hand-over is on). Returns the command."""
    if not getattr(a, "handover_on", False):
        return cmd
    try:
        why = handover_scope_why(a, cmd, ctx, ls, machine, user_argv, final=True)
        if not why and not handover_switch()[0]:
            why = handover_kv_why(cmd)   # ENGINE-1705: a later stage (the KV ladder) may have quantized the KV cache
    except Exception as e:
        why = f"not decided ({type(e).__name__}: {e})"
    if not why:
        return cmd
    undo = a.handover_undo or {}
    drop = set(undo.get("env") or [])
    env[:] = [(k, v) for k, v in env if k not in drop]
    if undo.get("device"):
        cmd = set_cmd_flag(list(cmd), "--device", undo["device"], ("-dev",))
    a.vk_visible = None
    a.handover_on, a.handover_why = False, why
    say(f"njae: hand-over OFF after all: {why} (the final command changed after the hand-over was chosen; the card pin is undone with it)", err=True)
    return cmd
