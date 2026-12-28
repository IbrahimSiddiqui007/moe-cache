# mcinc_loopfloor: part of bin/moe_cache.py (loop -ub switch, floor rules, fit budget; CLEANUP-1697 P5), run into its globals
def _loop_switch_plan(a, extra, argv, machine, notes, outer_quiet):
    """INKLING-1250 (critics of c6bcca23, 438f6399, c6755b25, 12-05): the engine switch of loop_keeps_stock is used only when the stock plan has what the PC measured: op-offload
    on, no loop-layer experts on the CPU and -ub LOOP_DEFAULT_UB, at a context up to LOOP_SWITCH_MAX_CTX. A looped model is first planned quietly with the switch armed and no
    auto-tune measurement (a plan, not a start); then the real plan is made from the same inputs, printed live: with the switch armed when the check held (and the switch line
    after it), else with the old engine choice (a.loop_no_switch). Every other model, and a model picked by the launcher (no MODEL given): one plan, as before.
    12-11 (INKLING-1250 128k cliff): when only the GPU room failed in the 128k tier, the same layout is checked once more at -ub LOOP_UB_STEP (the graded step); a failed check is
    printed with its reason (the plugin line), never silent."""
    import copy
    planner_path()                                # loop_meta reads the header through planner/gguf_plan (critic c6755b25: without this the check was skipped on a real launch)
    mdl = str(getattr(a, "model", "") or "")
    a.loop_armed = False
    if not (mdl and os.path.isfile(mdl) and loop_meta(mdl)) or getattr(a, "loop_no_switch", False):
        return _launch_plan(a, extra, argv, machine)
    if floor_skip_why(a, extra) is None:
        # LAUNCHER-1646 (owner 12-22: "Why should it run plain llama.cpp when we should be the one improving upon it?"): with the never-slower floor on, a looped
        # model is not handed to plain llama-server; the plugin runs and the floor holds its placement to llama.cpp's own (PC Inkling 2 Mini 64k, one run each, forecast: stock with
        # 9 CPU expert layers 242-261 prompt / 36.5-38.7 decode tok/s, with all 24 on the CPU 84.7-85.4 / 17.9-18.4: the placement is the speed). --no-floor gives the old switch.
        a.loop_no_switch = True
        a.loop_check_why = "the never-slower floor runs the plugin at plain llama.cpp's own placement instead (--no-floor gives the old switch)"
        return _launch_plan(a, extra, argv, machine)
    try:
        fit_budget_for(a)                                 # critic-opus-25 S1: made before the copies, so every pass spends from the same one
        a0, x0 = copy.deepcopy(a), list(extra)
    except Exception:
        return _launch_plan(a, extra, argv, machine)      # cannot plan twice from the same inputs: the old engine choice (not armed)
    ok, why, room = _loop_check_pass(a0, x0, argv, machine, notes, outer_quiet, mdl)
    step, why512 = None, why
    mine_ub = str(getattr(a0, "ub", "auto")) != "auto" or any(x in ("-ub", "--ubatch-size") or x.startswith("--ubatch-size=") for x in x0)
    if not ok and room and loop_ub_step_on() and not mine_ub:
        ok, why, _r = _loop_check_pass(a0, x0, argv, machine, notes, outer_quiet, mdl, step=LOOP_UB_STEP)
        step = LOOP_UB_STEP if ok else None
        if not ok:
            why = f"at -ub {LOOP_DEFAULT_UB}: {why512}; the -ub {LOOP_UB_STEP} step did not pass either: {why}"
    elif not ok and room and not mine_ub:
        why += f" (the -ub {LOOP_UB_STEP} step is off: MOE_CACHE_LOOP_UB_STEP)"
    a.__dict__.clear(); a.__dict__.update(copy.deepcopy(a0).__dict__)
    extra[:] = x0
    n0 = len(notes)
    if ok:
        a.loop_armed = True
        a.loop_ub_step = step
        plan = _launch_plan(a, extra, argv, machine)
        ub = arg_after(getattr(plan, "cmd", None) or [], "-ub", "--ubatch-size")
        if _loop_case_ok(a, getattr(plan, "cmd", None) or [], mdl):
            if loop_wide_ctx(arg_after(plan.cmd, "-c", "--ctx-size")):
                if step:
                    say(f"moe-cache: looped model: plain llama-server runs it instead of the plugin's expert executor, with -ub {ub}, op-offload on and two loop layers on the CPU: "
                        f"a step down from the measured -ub {LOOP_DEFAULT_UB}, which had no room here ({why512}); -ub {ub} "
                        f"{'was measured at 128k on our test PC in two runs (not paired, a forecast, figures later in this line)' if str(arg_after(plan.cmd, '-c', '--ctx-size')) == '131072' else 'was measured only at 128k (two runs, a forecast), not at context ' + str(arg_after(plan.cmd, '-c', '--ctx-size'))}; op-offload then also moves batches from {ub} tokens up); the -ub {LOOP_DEFAULT_UB} layout was faster on our test PC (RX 9070 XT 16 GB, Inkling 2 Mini "
                        "UD-IQ4_XS at 128k, one run, thinking off, against two v0.3.9.2 runs: prompt about 3.8x, decode +40 %, a forecast); the -ub 256 step itself on that PC with 13.2 GiB of GPU room: "
                        "prompt about 2x, decode +24 % against v0.3.9.2 (two runs each, not paired, a forecast), with about 165 MiB spilled into shared GPU memory; 128k context quality not measured; MOE_CACHE_LOOP_UB_STEP=0 keeps the old "
                        "rule (the plugin); --always-plugin keeps the plugin")
                    return plan
                say(f"moe-cache: looped model: plain llama-server runs it instead of the plugin's expert executor, because with -ub {ub} and op-offload (two loop layers on the CPU) "
                    "it was faster on our test PC (RX 9070 XT 16 GB, Inkling 2 Mini UD-IQ4_XS at 128k, one run, thinking off, against two v0.3.9.2 runs: prompt about 3.8x, decode +40 %, a forecast; that run had more GPU room, and this default was checked by a plan on that PC only; "
                    "other contexts between 64k and 128k use the same rule and were not run; 128k context quality not measured); op-offload's copies have "
                    "no room reserved in this plan (see the op-offload line); --always-plugin keeps the plugin")
                return plan
            say(f"moe-cache: looped model: plain llama-server runs it instead of the plugin's expert executor, because its compact-bias default (here -ub {ub}, op-offload on, "
                "no loop layer on the CPU) exists only there (on our test PC, RX 9070 XT 16 GB, Inkling 2 Mini UD-IQ4_XS at 64k: prompt about 2.5x, decode about +1 % against v0.3.9.2, A B B A, two runs each, thinking off; "
                "--always-plugin keeps the plugin)")
            return plan
        why = f"the real plan left the measured case after the check pass (-ub {ub}): " + _loop_case_why(a, getattr(plan, "cmd", None) or [], mdl)[0]
        del notes[n0:]                            # the real plan left the measured case after all: plan again with the old choice
        a.__dict__.clear(); a.__dict__.update(copy.deepcopy(a0).__dict__)
        extra[:] = x0
    a.loop_no_switch = True
    a.loop_check_why = why
    plan = _launch_plan(a, extra, argv, machine)
    if getattr(plan, "engine", None) == "plugin" and why:
        if getattr(a, "exec_guard", False):
            who = "the plugin runs it (its CPU executor is off for this model)"
        elif getattr(a, "exec_scaled_aside", False):     # ENGINE-1652 L2: never say the executor runs the layers it leaves to llama.cpp
            who = "the plugin runs it (its CPU executor leaves the expert layers with per-expert scales to llama.cpp's own CPU kernels)"
        elif not exec_user_on():                          # W3: your MOE_CACHE_EXEC turned the executor off
            who = "the plugin runs it (its CPU executor is off: your MOE_CACHE_EXEC)"
        else:
            who = "the plugin's expert executor runs it"
        say(f"moe-cache: looped model: {who}, not plain llama-server (the old rule), because the stock plan is outside the measured case: {why}")
    return plan


FLOOR_DEFAULT_ON = True        # LAUNCHER-1646: the floor runs on every default plan; tests of the rules beneath it (long-prompt, looped models, auto-tune) set it False to test those rules alone


FLOOR_UB_WINS = (
    # critic d76e9601 B4 (main 12-23): empty until a real run of ours against the stock twin's placement backs an entry (rule 7); the floor pins -ub to the twin's.
    # The two forecasts that stood here (lp_shape35: PC 12-19 Q4_K_M -ub 4096 vs our -ub 2048, neither arm at the twin's placement; lp_kv: items 361/613, an older KV form,
    # two dates and builds) are a staged laptop screen (LAUNCHER-1646 notes). Entry form: (flag on the planned options, record with its raw link, extra layers covered).
    # LAUNCHER-1792: backed by the twin-pack runs of 12-26, which ran our -ub 4096 plan against both the stock twin's placement and our own plan at the twin's -ub.
    # lp_shape35 (Qwen3.6-35B-A3B) is NOT here: its -ub 4096 plan won the whole conversation but decoded 3.7 % slower on the short turn of the 6-turn replay
    # (bar 3 %, written before the run; about 1 GB of spill over the turns), so it waits for its next screen (LAUNCHER-1792 notes, 12-26).
    # Qwen3.8-Flash-Next (same flag, n1226fn6t): main 12-26 on owner E-441's gate (our default at most 3 % slower than --no-floor, which runs -ub 4096): kept on -ub 4096
    # although its short turns decode 4.5 / 8.2 % fewer tokens per second (the bench's decode_tps; about 9 % more decode time on turn 5; our own 3 % bar) with 495-687 MiB of spill; booked as a known cost, a middle screen at 45/46 CPU layers is staged.
    ("lp_kv", "long-prompt mode with the f16 KV cache, a model bigger than its RAM budget (Qwen4-35B-A3B UD-Q4_K_M): our test PC (RX 9070 XT), kit 9f5ad9a0, 64k, "
              "one 58k-token request + 512 tokens, A B S S B A n=2 per arm, auto-tune off, a screen: -ub 4096 with 27 CPU expert layers 53.3 s against plain llama-server's "
              "own plan (24, -ub 2048) 136.7 s and our plan at -ub 2048 (26) 55.7 s, forecast (raw records kept outside this repository, item f1a_main_q4); "
              "Qwen3.8-Flash-Next IQ3_XXS, same PC, 64k, 6-turn replay, drafting off, A P P A n=2, forecast: -ub 4096 at 44 CPU layers (our plan with the floor off) "
              "3.8 % less time over the conversation than -ub 2048 at 44, at a known cost: decode 4.5 % and 8 % fewer tokens per second on the two short turns and 495-687 MiB of GPU spill; the answers were judged the same in meaning on the saved answers, a weak pass (P answered shorter on three turns) (item fn6t_p1b)", 3),
)
# LAUNCHER-1792, critic d1ffd762 F2: an entry does not apply where one of these flags is also set on the planned options (lp_kv is also set in the
# Qwen3.6-35B-A3B long-prompt shape, lp_shape35, whose -ub 4096 plan failed the short-turn bar of 12-26: it waits for its own screen, n1227q36ub)
FLOOR_UB_WINS_NOT = {"lp_kv": ("lp_shape35",)}


def floor_ub_win(pa, ub):
    """-> the FLOOR_UB_WINS entry that backs -ub `ub` on the planned options `pa`, or None."""
    return next((e for e in FLOOR_UB_WINS if ub == 4096 and getattr(pa, e[0], False)
                 and not any(getattr(pa, f, False) for f in FLOOR_UB_WINS_NOT.get(e[0], ()))), None)


FLOOR_UB_WINS_PARKED = (
    # LAUNCHER-1646: the only plans whose -ub may sit above the stock twin's: a measured win, with its record (owner 2026-12-23: "whatever we build always has to be faster than llama.cpp").
    # (flag on the planned options, record, extra layers covered): the record's -ub 4096 arm carried more CPU expert layers than its -ub 2048 arm and still won, so up to that many
    # more layers than the stock twin are part of the measured win (the mean of the record's repeats, rounded down); beyond it the layers come first and the -ub falls back to the twin's.
    ("lp_shape35", "Qwen3.6-35B-A3B on a Windows Vulkan GPU at 64k-128k, -ub 4096 with the f16 KV cache: PC RX 9070 XT 2026-12-19, a typed --ub 4096 (the launcher placed the layers for it) "
                   "against our -ub 2048 default, A B B A n=2 per arm, whole conversation -7.6 % (64k) / -8.3 % (128k), decode -1.3 / -1.9 %, forecast; the 4096 arm kept 6 and 1 more CPU layers than the 2048 arm in its repeats", 3),
    ("lp_kv", "long-prompt mode, a model bigger than RAM (Qwen3.8-Flash-Next): PC 2026-11-21 items 361 (64k, prompt +50.7 %, decode +5.3 %) and 613 (128k, +17.6 % / +5.9 %), one A B B A each, "
              "forecast; our default with 3 more CPU expert layers than stock's plan (46 vs 43) decoded 20.87 vs 11.45 and read prompts at 359.8 vs 43.4 tok/s (PC 64k 6-turn, ours 12-10 v0.3.10, stock 11-25 b12651, kept outside this repository)", 3),
)


def _floor_num(cmd, *flags):
    v = arg_after(cmd or [], *flags)
    return int(v) if v is not None and re.fullmatch(r"[0-9]+", str(v)) else None


def floor_facts(plan):
    """LAUNCHER-1646: the three numbers the floor compares, read from a finished plan's command: (--n-cpu-moe, -ub, KV type). -ub absent = llama.cpp's own 512; KV absent = f16."""
    cmd = list(getattr(plan, "cmd", None) or [])
    n = _floor_num(cmd, "--n-cpu-moe", "-ncmoe")
    ot = [cmd[i + 1] for i, x in enumerate(cmd[:-1]) if x in ("-ot", "--override-tensor")]
    if ot:
        # an -ot placement (looped models: the layers by use count, inkling_loop_stage): the expert layers it sends to the CPU, plus any --n-cpu-moe on top
        lay, readable = set(), True
        for o in ot:
            for part in str(o).split(","):
                m = re.match(r"^blk\\?\.\(?([0-9|]+)\)?\\?\.ffn_.*exps.*=CPU$", part)
                if not m:
                    readable = False            # an -ot of another shape: no layer count to compare (said in the floor line)
                    break
                lay.update(int(x) for x in m.group(1).split("|"))
        n = len(lay) + (n or 0) if readable else None
    ub = _floor_num(cmd, "-ub", "--ubatch-size") or 512
    k = arg_after(cmd, "-ctk", "--cache-type-k") or "f16"
    v = arg_after(cmd, "-ctv", "--cache-type-v") or "f16"
    return n, ub, (k, v)


def floor_skip_why(a, extra):
    """None when the floor applies; else (why, say_it). The floor holds our own default plan to plain llama.cpp's own plan; it does not judge the comparison arm itself (--stock),
    --exact (unchanged by design), a plan made for the floor's own twin, or a GPU-less run (no placement to compare)."""
    if not FLOOR_DEFAULT_ON or getattr(a, "stock", False) or getattr(a, "floor_twin", False) or getattr(a, "exact", False):
        return "", False
    if getattr(a, "no_floor", False):
        return "off (--no-floor): the plan is not checked against plain llama.cpp's own plan", True
    if getattr(a, "cpu_only", False) or str(getattr(a, "vram", "") or "") in ("0", "0.0"):
        return "", False
    if getattr(a, "hybrid", False) or str(getattr(a, "gpu_cache", "") or "").strip().lower() not in ("", "off"):
        if getattr(a, "hybrid", False):          # LAUNCHER-1790: decided before the plan, so it cannot know yet whether the bank applies; the stage line says so when it does not
            return ("not checked: you asked for --hybrid, a mode with its own expert placement (a GPU bank, not layers) when it applies; "
                    "where the bank does not apply, the floor checks the plan as usual and a '--hybrid NOT applied' line says so"), True
        return f"not checked: you asked for --gpu-cache {a.gpu_cache}, a mode with its own expert placement (a GPU bank or cache, not layers)", True
    if getattr(a, "multi_gpu", False):
        return "not checked: --multi-gpu (prototype) splits the model across cards, which plain llama.cpp's one-card plan does not", True
    return None


FLOOR_KV_BITS = {"f32": 32, "f16": 16, "bf16": 16, "q8_0": 8, "q5_1": 5, "q5_0": 5, "q4_1": 4, "q4_0": 4, "iq4_nl": 4}     # bits per value, to tell a smaller KV type from a bigger one


def _floor_kv_why(a, ours_kv, stock_kv, extra):
    """Why our KV type may be smaller than the stock twin's (None = it may not). "same" for the same types or a type at least as big as the twin's on both K and V
    (critic d76e9601 N3: ours f16 against a twin on q8_0 is bigger, not smaller, and used to be reported as "smaller")."""
    if ours_kv == stock_kv:
        return "same"
    if all(FLOOR_KV_BITS.get(o, 16) >= FLOOR_KV_BITS.get(t, 16) for o, t in zip(ours_kv, stock_kv)):
        return "same"
    if getattr(a, "dense_kv", False):          # the dense ladder sets a.fast = "kv" itself: not your --fast
        if getattr(a, "dense_kv_spills", False):
            # owner decision D2 (2026-12-03) / LAUNCHER-982: q8_0 even when the model still spills, for the smaller spill (more of the model on the GPU; PC 27B at 64k with f16 spilling:
            # 18.9 tok/s against 35 at 24k). PREFILL-1640 L2 (prompt 0.47x, noisy, outside laptop) questions it: left to that row, not overruled by the floor
            return "more of the model stays on the GPU that way (the smaller spill, an owner decision of 2026-12-03)"
        return "the context only fits the GPU that way"
    if kv_user_set(extra) or getattr(a, "fast", None) or getattr(a, "approx_kv", False) or getattr(a, "kv_4bit", False):
        return "you asked for it"
    if getattr(a, "kv_nofit", None):
        return "the context only fits the GPU that way"
    return None


def _floor_twin(a0, x0, argv, machine, mtp=False):
    """The stock twin: the same machine, model, context and options planned the way --stock plans them (bench-report's stock arm), quietly, its lines kept apart.
    mtp: our plan drafts with the model's MTP head, so the twin does too (plain llama.cpp runs MTP with --spec-type draft-mtp): the floor compares placement like with like,
    and whether MTP pays for its GPU memory is the MTP fit stage's own forecast (LAUNCHER-1641), not the floor's."""
    import copy
    a_s, x_s = copy.deepcopy(a0), list(x0)
    a_s.stock, a_s.floor_twin = True, True
    a_s.fast, a_s.hybrid, a_s.always_plugin, a_s.autotune_probe = None, False, False, False
    if mtp:
        a_s.mtp = True
    saved = _TL.__dict__.get("notes")
    _TL.notes = [[]]
    _TL.quiet = getattr(_TL, "quiet", 0) + 1
    try:
        return _loop_switch_plan(a_s, x_s, argv, machine, _TL.notes[0], _TL.quiet)
    finally:
        _TL.quiet -= 1
        _TL.notes = saved if saved is not None else []


def _floor_keeps_block_on():
    """LAUNCHER-1728 fix 1's off flag: MOE_CACHE_FLOOR_KEEPS_BLOCK=0 (or false / no / off) gives the old floor (never more CPU expert layers than llama.cpp's own plan)."""
    return os.environ.get("MOE_CACHE_FLOOR_KEEPS_BLOCK", "").strip().lower() not in ("0", "false", "no", "off")


def _floor_block_layers(plan):
    """LAUNCHER-1728 fix 1: the expert layers the plugin plan's long-prompt block reserve costs (tune's block_cost_layers), or 0 where the block does not run as planned:
    not the plugin engine, MOE_CACHE_FLOOR_KEEPS_BLOCK=0 (the old floor), or your MOE_CACHE_GPU_MIN_TOKENS=0 (block off by you; critic plan review F7)."""
    if getattr(plan, "engine", None) != "plugin" or os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "").strip() == "0":
        return 0
    if any(x in ("-ot", "--override-tensor") for x in (getattr(plan, "cmd", None) or [])):
        return 0                          # an -ot placement (looped models by use count, inkling_loop_stage): its own rule, not the block's layers (floor_test R1)
    if not _floor_keeps_block_on():
        return 0
    try:
        return max(int((getattr(plan, "tuned", None) or {}).get("block_cost_layers") or 0), 0)
    except (TypeError, ValueError):
        return 0


def _floor_user_ub(a, extra):
    """True when the micro-batch is the user's own: a --ub / --ubatch-size they gave (after `--`), a.ub set (not "auto"), or a mode they asked for that sets its
    own -ub (--fast, --approx, --long-prompt). The ONE test for it: _floor_compare and the LAUNCHER-1861 (a) fixed--ub re-plan guard in _floor_plan_checked ask
    through this helper, so the two cannot drift apart (the guard used to copy _floor_compare's expression term by term)."""
    return (str(getattr(a, "ub", "auto")) != "auto" or any(x in ("-ub", "--ubatch-size") for x in extra)
            or bool(getattr(a, "fast", None)) or bool(getattr(a, "approx", None)) or bool(getattr(a, "long_prompt", False)))


def _floor_compare(a, extra, ours, twin):
    """-> dict: the floor's verdict on `ours` against the stock twin: ok, the three numbers both ways, the pin a re-plan needs, and the line to print."""
    n_o, ub_o, kv_o = floor_facts(ours)
    n_s, ub_s, kv_s = floor_facts(twin)
    user_n = getattr(a, "n_cpu_moe", None) is not None or any(x in ("-ot", "--override-tensor", "--n-cpu-moe", "-ncmoe", "--cpu-moe", "-cmoe") for x in extra)
    user_ub = _floor_user_ub(a, extra)     # a mode you asked for (--fast, --approx, --long-prompt) sets its own -ub
    bad, pin, why = [], {}, []
    pa = getattr(ours, "a", None) or a          # the planned options carry the measured-win flags (lp_shape35, lp_kv), the copy made before planning does not
    win_e = floor_ub_win(pa, ub_o)
    win = win_e[1] if win_e else None
    if n_o == 999 and n_s != 999:
        why.append("a GPU expert cache plan (its experts are not placed by layer)")
    elif not user_n and n_o is not None and n_s is not None and n_s < n_o <= n_s + (win_e[2] if win_e else 0) and ub_o > ub_s:
        why.append(f"{n_o} CPU layers where llama.cpp keeps {n_s}: the cost of -ub {ub_o}, inside its measured win")
    elif not user_n and n_o is not None and n_s is not None and n_s < n_o <= n_s + _floor_block_layers(ours):
        # LAUNCHER-1728 fix 1 (owner 12-25 E-376): on the plugin the layers the long-prompt block's reserve costs stay on the CPU (PC, Qwen3.6-35B-A3B, 58k prompt,
        # n=2: 43.6 s with the block's room vs 90.0 s at the twin's placement with the block off, forecast until twin_pack)
        why.append(f"{n_o} CPU layers where llama.cpp keeps {n_s}: the long-prompt block's room ({_floor_block_layers(ours)} layers; one PC run, forecast; "
                   "MOE_CACHE_FLOOR_KEEPS_BLOCK=0 holds the plan to llama.cpp's placement)")
    elif not user_n and n_o is not None and n_s is not None and n_o > n_s:
        bad.append(f"{n_o} expert layers on the CPU where llama.cpp keeps {n_s}")
        pin["ncmoe"] = n_s
    elif user_n:
        why.append("layers yours")
    if not user_ub and ub_o > ub_s and not win:
        bad.append(f"-ub {ub_o} where llama.cpp runs {ub_s} (no measured win for it)")
        pin["ub_max"] = ub_s
    elif win and ub_o > ub_s:
        why.append(f"-ub {ub_o} by a measured win ({win})")
    kv_why = _floor_kv_why(pa, kv_o, kv_s, extra)
    if kv_why is None:
        bad.append(f"KV {kv_o[0]}/{kv_o[1]} smaller than llama.cpp's {kv_s[0]}/{kv_s[1]} without a reason")

    elif kv_why != "same":
        why.append(f"KV {kv_o[0]} ({kv_why})")
    trow = next((r for r in ((getattr(twin, "tuned", None) or {}).get("inputs") or []) if r.get("setting") == "gpu_compute_mib"), None)
    if trow and "the floor's comparison plan: no margin" in str(trow.get("why", "")):
        # LAUNCHER-1784, critic 7bd1c042 F6: plain llama-server has no load of its own here, so "llama.cpp keeps N" comes from the plugin's (smaller) compute figure:
        # strict for the floor, but real llama.cpp may hold fewer layers on the GPU than that (a first --stock start spilled 1237 MiB to shared memory on our PC)
        why = list(why) + [f"llama.cpp's placement here is planned from the plugin's compute buffer ({trow.get('value')} MiB): plain llama-server has no load of its own on this machine yet"]
    return {"ok": not bad, "ours": (n_o, ub_o, kv_o), "stock": (n_s, ub_s, kv_s), "bad": bad, "pin": pin, "notes": why}


def floor_line(v, adopted=None, engine=None, block_off=False):
    n_o, ub_o, kv_o = v["ours"]
    n_s, ub_s, kv_s = v["stock"]
    lay = (f"layers {n_o} vs {n_s} on the CPU" if n_o is not None and n_s is not None else "layers: none to compare (a dense model, or a placement that is not by expert layer)")
    # critic d76e9601 B1/N6: the check is placement, -ub and KV, not speed; with the long-prompt block off the plugin reads long prompts' CPU-layer experts on the CPU
    head = ("floor: llama.cpp's own placement, long-prompt GPU block off" if block_off else "floor: placement, -ub and KV at least llama.cpp's own plan") if v["ok"] else "floor: NOT MET: placement below llama.cpp's own plan"
    off = (["the room left after llama.cpp's GPU layers is under the plugin's 128 MiB block headroom, or so small that the block would be split into many parts and run "
            "slower than without it (one PC run, forecast), so the long-prompt GPU block is off "
            "(prompt work of the CPU-held layers runs on the CPU; not measured against plain llama.cpp)"] if block_off else [])
    tail = ([f"took llama.cpp's own {adopted}" + (" (the plugin keeps running)" if engine == "plugin" else "")] if adopted else []) + off + v["notes"] + v["bad"]
    return f"moe-cache: {head} ({lay}, ub {ub_o} vs {ub_s}, kv {kv_o[0]} vs {kv_s[0]})" + ("; " + "; ".join(tail) if tail else "") + "; --no-floor turns the check off (built, not measured)"


def _floor_plan(a, extra, argv, machine, notes, outer_quiet):
    """LAUNCHER-1646 (owner 2026-12-23), the never-slower floor: our default plan is held to plain llama.cpp's own plan for the same machine, model and context (the stock twin,
    planned as --stock plans it): never more expert layers on the CPU, never a bigger -ub without a measured win (FLOOR_UB_WINS), never a smaller KV type without a reason. When our
    plan is below it, the plan is made again with the twin's numbers as caps (a.floor_pin): the engine stays ours (the plugin keeps running, its long-prompt block gets what room is
    left, or none when that is under the plugin's block headroom: critic d76e9601 B1). Where that re-plan still cannot hold llama.cpp's placement on a model that nearly fits
    the GPU, the old nearly-fits rule runs it on plain llama-server, with a line saying why (critic d76e9601 B2, main 12-23; row LAUNCHER-1655 for a plugin plan there).
    The first plan, the twin and the re-plan are made quietly; the plan that is kept prints its lines, then the floor line."""
    import copy
    skip = floor_skip_why(a, extra)
    if skip is not None and hybrid_only_skip(a, extra, skip):
        # LAUNCHER-1866 (rule 8, PC n1227hyb1806 050, Inkling-2-Mini UD-IQ4_XS): --hybrid skipped the floor before the plan knew whether the bank applies; where it did
        # not, the start ran our ordinary plan with no floor (11 CPU expert layers at -ub 1024 against the floor's 9 at -ub 512 in the same screen's default arm).
        # Now a quiet first plan decides: bank applied = the old skip, its lines said as made; not applied = the plan is made again under the floor like any other.
        try:
            a0, x0 = copy.deepcopy(a), list(extra)
        except Exception:
            a0 = None
        if a0 is not None:
            mine = []
            saved = _TL.__dict__.get("notes")
            _TL.notes = [mine]
            _TL.quiet = getattr(_TL, "quiet", 0) + 1
            try:
                plan = _loop_switch_plan(a, extra, argv, machine, mine, _TL.quiet)
            except BaseException:
                _TL.quiet -= 1; _TL.notes = saved
                for t, e in mine:
                    say(t, err=e)
                raise
            _TL.quiet -= 1; _TL.notes = saved
            if getattr(a, "hybrid_applied", None) is not False:
                for t, e in mine:
                    say(t, err=e)
                plan.floor = {"applied": False, "why": skip[0]}
                say(f"moe-cache: floor: {skip[0]}")
                return plan
            why_not = getattr(a, "hybrid_not_applied_why", None)
            a.__dict__.clear(); a.__dict__.update(a0.__dict__)
            extra[:] = x0
            plan = _floor_plan_checked(a, extra, argv, machine, notes, outer_quiet)
            if getattr(a, "hybrid_applied", None) is False:
                say(f"moe-cache: --hybrid NOT applied to this start ({getattr(a, 'hybrid_not_applied_why', None) or why_not}): "
                    "the plan here is our ordinary plan, held to the floor like any other")
            return plan
    if skip is not None:
        plan = _loop_switch_plan(a, extra, argv, machine, notes, outer_quiet)
        plan.floor = {"applied": False, "why": skip[0]}
        if skip[1]:
            say(f"moe-cache: floor: {skip[0]}")
        return plan
    return _floor_plan_checked(a, extra, argv, machine, notes, outer_quiet)


def _floor_plan_checked(a, extra, argv, machine, notes, outer_quiet):
    """_floor_plan's checking path (the floor applies)."""
    import copy
    try:
        fit_budget_for(a)                     # one probe budget for every pass (FitBudget is shared by deepcopy): the twin and the re-plan spend from it, never a fresh one
        a0, x0 = copy.deepcopy(a), list(extra)
    except Exception as e:
        say(f"moe-cache: floor: not checked: the options could not be copied for the twin plan ({type(e).__name__}: {e})", err=True)
        return _loop_switch_plan(a, extra, argv, machine, notes, outer_quiet)
    a.floor_active = a0.floor_active = True        # the nearly-fits rule leaves the plugin running only under a floor that checks the plan (critic d76e9601 B2)

    def old_nearly_plan(why, counts=None):
        """critic d76e9601 B2 (main's decision 12-23): where the floor cannot hold llama.cpp's placement and the model nearly fits the GPU, the plan is made again with
        a.floor_old_nearly and printed live. LAUNCHER-1675 (n1224engpick, 12-24): that plan is the plugin's own (it was 2x faster there than plain llama-server); it used to be
        plain llama-server."""
        a.__dict__.clear(); a.__dict__.update(copy.deepcopy(a0).__dict__)
        extra[:] = x0
        a.floor_old_nearly = True
        a.floor_counts = counts              # LAUNCHER-1675: (plain llama.cpp's, our first plan's) CPU expert layers, from the twin and the first plan; None when not known
        say(f"moe-cache: floor: {why}; the model nearly fits the GPU, so the nearly-fits rule picks the engine (its line says which: the plugin's own plan "
            "up to the CPU-layer ratio measured as a win, else plain llama-server); a plugin plan that meets the floor here is not built yet", err=True)
        return _loop_switch_plan(a, extra, argv, machine, notes, outer_quiet)
    mine = []
    saved = _TL.__dict__.get("notes")
    _TL.notes = [mine]
    _TL.quiet = getattr(_TL, "quiet", 0) + 1
    try:
        plan = _loop_switch_plan(a, extra, argv, machine, mine, _TL.quiet)
    except BaseException:
        _TL.quiet -= 1; _TL.notes = saved
        for t, e in mine:
            say(t, err=e)
        raise
    _TL.quiet -= 1; _TL.notes = saved
    waived = getattr(a, "floor_waived_nearly", None)          # the first plan gave up the nearly-fits switch (the re-plans below start from a0 again)
    try:
        twin = _floor_twin(a0, x0, argv, machine, mtp=bool(getattr(plan, "mtp_added", False)))
        v = _floor_compare(a0, x0, plan, twin)
        if getattr(plan, "mtp_added", False):
            v["notes"].append("MTP drafting on in both plans")
    except SystemExit as e:
        twin, v = None, None
        twin_why = f"the stock twin was refused ({e.code})"
    except Exception as e:
        twin, v = None, None
        twin_why = f"the stock twin could not be planned ({type(e).__name__}: {e})"
    if v is None:
        if waived:
            plan = old_nearly_plan(f"not checked: {twin_why}")
            plan.floor = {"applied": False, "why": twin_why, "old_nearly": True}
            return plan
        for t, e in mine:
            say(t, err=e)
        plan.floor = {"applied": False, "why": twin_why}
        say(f"moe-cache: floor: not checked: {twin_why}", err=True)
        return plan
    adopted = None
    if not v["ok"] and v["pin"]:
        pin = dict(v["pin"])
        if "ncmoe" in pin and "ub_max" not in pin and v["ours"][1] > v["stock"][1]:
            # the layers come first (owner's floor rule 1): a -ub above the twin's by a measured win stays only if it still holds the twin's GPU layers; else the twin's -ub (a quiet try)
            a.__dict__.clear(); a.__dict__.update(copy.deepcopy(a0).__dict__)
            extra[:] = x0
            a.floor_pin = dict(pin)
            try_notes = []
            _TL.notes = [try_notes]
            _TL.quiet = getattr(_TL, "quiet", 0) + 1
            try:
                trial = _loop_switch_plan(a, extra, argv, machine, try_notes, _TL.quiet)
            finally:
                _TL.quiet -= 1; _TL.notes = saved
            tn = floor_facts(trial)[0]
            if tn is not None and v["stock"][0] is not None and tn > v["stock"][0]:
                pin["ub_max"] = v["stock"][1]
                pin["ub_why"] = f"-ub {v['ours'][1]} (a measured win on our test PC, forecast) cannot hold llama.cpp's GPU layers here ({tn} vs {v['stock'][0]} on the CPU): the layers come first"
        def replan(p):
            a.__dict__.clear(); a.__dict__.update(copy.deepcopy(a0).__dict__)
            extra[:] = x0
            if p.get("ub_fixed") is not None:
                # LAUNCHER-1861 (a): the floor's own fixed -ub, on an attribute of its own, NOT a.ub: many readers (long_prompt_stage, the plan file's ub row, the autotune,
                # warm and dense-spill stages) take a.ub != "auto" to mean the USER chose the micro-batch, and would print or act on the floor's as yours. tune_launch turns
                # it into the plan's fixed -ub (kw["ub"]), and layers_stage's -ub line comes from that plan. a is restored from a0 by every replan, and a0 never has it, so
                # it never leaks into another pass; _floor_compare's user_ub reads a0, so the floor's own -ub is never reported as yours
                a.floor_ub_fixed = int(p["ub_fixed"])
            a.floor_pin = {k: p[k] for k in ("ncmoe", "ub_max") if k in p}
            notes_ = []
            _TL.notes = [notes_]
            _TL.quiet = getattr(_TL, "quiet", 0) + 1
            try:
                got = _loop_switch_plan(a, extra, argv, machine, notes_, _TL.quiet)   # quiet: printed below unless the old nearly-fits rule takes over
            except BaseException:
                _TL.quiet -= 1; _TL.notes = saved
                for t, e in notes_:
                    say(t, err=e)
                raise
            _TL.quiet -= 1; _TL.notes = saved
            return got, notes_
        room = _floor_block_layers(plan)          # the first plan's block room (its tune's block_cost_layers), before the re-plans below replace `plan`
        first_engine = getattr(plan, "engine", None)
        plan, v2, re_notes, room_why = None, None, [], None
        if "ncmoe" in pin and room > 0:
            # LAUNCHER-1728 fix 1a (main 12-26): a pinned plan keeps the long-prompt block's room too: llama.cpp's CPU layers plus the layers the block costs, at the -ub the pin
            # allows, taken only when that plan meets the floor with its block running (PC 12-26 ft_main_q4, Qwen4-35B-A3B UD-Q4_K_M 64k, -ub 2048 pinned in every arm, n=2:
            # 26 CPU layers with the block 49.5 s vs llama.cpp's 23-24 with the block off 133 s vs plain llama-server 122 s, a screen, forecast); else llama.cpp's own placement
            try_pin = dict(pin, ncmoe=pin["ncmoe"] + room)
            plan_r, notes_r = replan(try_pin)
            v_r = _floor_compare(a0, x0, plan_r, twin)
            block_runs = getattr(plan_r, "engine", None) == "plugin" and not getattr(a, "floor_block_off", False) and _floor_block_layers(plan_r) > 0
            if v_r["ok"] and block_runs:
                plan, v2, re_notes, pin = plan_r, v_r, notes_r, try_pin
                pin["room"] = room
            else:                                 # said in the floor line: which plan the floor took and why (main 12-26)
                room_why = (f"the long-prompt block's room ({room} layers) was not kept: " +
                            ("the plan with it would run without its block" if v_r["ok"] else "the plan with it does not meet the floor (" + "; ".join(v_r["bad"]) + ")"))
        elif "ncmoe" in pin and first_engine == "plugin" and not _floor_keeps_block_on():
            room_why = "the long-prompt block's room is not kept (MOE_CACHE_FLOOR_KEEPS_BLOCK=0)"
        if plan is None:
            plan, re_notes = replan(pin)
            v2 = _floor_compare(a0, x0, plan, twin)
        # LAUNCHER-1861 (a), rule 8 (the owner's PC, RX 9070 XT 16 GB, Qwen3.6-35B-A3B UD-IQ3_XXS, 64k, two of four starts): the pin's cap can be lost on the way to the -ub
        # decision (there both re-plans came back at -ub 4096 above the twin's 2048 and the launcher ran the NOT MET plan: about 1 GB spilled into shared GPU memory, the prompt
        # time doubled). Whatever loses the cap, the plan is made ONCE more with the micro-batch FIXED at the twin's -ub (replan's ub_fixed, the launcher's own --ub path, so it
        # cannot be lost the same way), and taken only when it holds the cap without more CPU expert layers than the kept plan; else the kept plan stays, its NOT MET line stays
        # true and the options are restored (plan.a / plan.extra are the live objects, so a dropped trial puts them back, as _floor_offset_plan does). Your own -ub is never
        # touched: the same _floor_user_ub test _floor_compare uses, read on a0 (the floor's own fixed -ub is not "yours").
        if "ub_max" in pin and isinstance(v2["ours"][1], int) and v2["ours"][1] > pin["ub_max"] and not _floor_user_ub(a0, x0):
            keep_a, keep_x = copy.deepcopy(a.__dict__), list(extra)
            taken = False
            try:
                plan_f, notes_f = replan(dict(pin, ub_fixed=pin["ub_max"]))
                v_f = _floor_compare(a0, x0, plan_f, twin)
                if v_f["ours"][1] is not None and v_f["ours"][1] <= pin["ub_max"] \
                        and (v_f["ours"][0] is None or v2["ours"][0] is None or v_f["ours"][0] <= v2["ours"][0]):
                    v_f["notes"].append(f"the re-plan kept -ub {v2['ours'][1]} above llama.cpp's {pin['ub_max']}; planned again at -ub {pin['ub_max']}")
                    plan, v2, re_notes = plan_f, v_f, notes_f
                    taken = True
            except Exception as e:
                v2["notes"].append(f"the re-plan at llama.cpp's -ub {pin['ub_max']} was not taken: it failed ({type(e).__name__}: {e})")
            if not taken:
                a.__dict__.clear(); a.__dict__.update(keep_a)      # not taken (or it failed): the kept plan stays, and its options never see the floor's own -ub
                extra[:] = keep_x
        if room_why:
            v2["notes"].append(room_why)
        if not v2["ok"] and "ncmoe" in pin and waived and (v2["ours"][0] is None or v2["ours"][0] > pin["ncmoe"]):
            plan = old_nearly_plan(f"the plugin plan cannot hold llama.cpp's placement ({v2['ours'][0]} vs {pin['ncmoe']} expert layers on the CPU)",
                                   counts=(v["stock"][0], v["ours"][0]))
            v3 = _floor_compare(a0, x0, plan, twin)
            v3["notes"].append(f"the plugin's best plan kept {v2['ours'][0]} expert layers on the CPU")
            v3["first"] = v["ours"]
            plan.floor = {"applied": True, "ok": v3["ok"], "ours": list(v3["ours"]), "stock": list(v3["stock"]), "bad": v3["bad"], "pin": pin, "adopted": "plain llama-server",
                          "first": list(v["ours"]), "twin_cmd": list(getattr(twin, "cmd", None) or []), "block_off": False, "old_nearly": True}
            say(floor_line(v3, "plan on plain llama-server (the nearly-fits rule)", getattr(plan, "engine", None)), err=not v3["ok"])
            return plan
        for t, e in re_notes:
            say(t, err=e)
        # only what the re-plan reached is said to be taken (a pin the planner could not hold is named as such, never claimed)
        got_n = "ncmoe" in pin and v2["ours"][0] is not None and v2["ours"][0] <= pin["ncmoe"]
        got_ub = "ub_max" in pin and v2["ours"][1] is not None and v2["ours"][1] <= pin["ub_max"]
        # fix 1a: a pin that kept the block's room is not llama.cpp's placement; the compare's note says "the long-prompt block's room (N layers ...)" for it
        adopted = ", ".join(x for x in ((f"placement (--n-cpu-moe {pin['ncmoe']})" if got_n and not pin.get("room") else ""),
                                        (f"-ub {pin['ub_max']}" if got_ub else "")) if x) or None
        if "ncmoe" in pin and not got_n:
            v2["notes"].append(f"llama.cpp's placement (--n-cpu-moe {pin['ncmoe']}) could not be taken: " + (
                "this plugin build cannot cap its long-prompt block, so the block keeps the GPU room those layers need (a current plugin build meets the floor here)"
                if getattr(a, "plan_lib_nocap", False) else f"the plan still needs {v2['ours'][0]} expert layers on the CPU"))
        if pin.get("ub_why"):
            v2["notes"].append(pin["ub_why"])
        v2["first"] = v["ours"]
        v2["pin"] = pin
        v = v2
    else:
        got = _floor_offset_plan(a, a0, x0, extra, argv, machine, plan, v, twin)
        if isinstance(got, str):
            v["notes"].append(got)               # rule 8: a measured offset that was not taken says why
        elif got:
            plan, v, mine = got
        for t, e in mine:
            say(t, err=e)
    block_off = bool(getattr(a, "floor_block_off", False)) and getattr(plan, "engine", None) == "plugin"
    plan.floor = {"applied": True, "ok": v["ok"], "ours": list(v["ours"]), "stock": list(v["stock"]), "bad": v["bad"], "pin": v.get("pin"), "adopted": adopted,
                  "first": list(v["first"]) if v.get("first") else None, "twin_cmd": list(getattr(twin, "cmd", None) or []), "block_off": block_off}
    # LAUNCHER-1728 fix 1: the CPU layers the block's room keeps above the twin are said in the floor line ("the long-prompt block's room (N layers"), not a plan key:
    # a new key would change the launch-plan contract (rust/moe-cache-cli/CONTRACT.md, v1)
    say(floor_line(v, adopted, getattr(plan, "engine", None), block_off), err=not v["ok"])
    return plan


_PLAN_MODULE = []
_PLAN_LOCK = threading.Lock()      # ENGINE-029 (critic BR-16): the control page and the launcher can ask at once; plan.py is loaded once


def planner_answer(model, ctx, ram_gib=None, vram_gib=None):
    """ENGINE-029: planner/plan.py's answer (the dict `plan.py --json` prints), computed in this process. The launcher used to start a second Python for it (about
    0.06 s of every launch, and a second decision path nobody could step into); plan.py stays runnable as a script for people who call it directly.
    Raises planner.plan.PlanError (a message for the user) or the GGUF reader's ValueError / OSError for a model it cannot read."""
    with _PLAN_LOCK:
        if not _PLAN_MODULE:
            import importlib.util
            spec = importlib.util.spec_from_file_location("moe_cache_plan", os.path.join(HERE, "planner", "plan.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _PLAN_MODULE.append(mod)
    return _PLAN_MODULE[0].plan_info(model, ctx=ctx, ram_gib=ram_gib, vram_gib=vram_gib)


def plan_placement(a, model, ctx, ncmoe, machine):
    """ENGINE-029, stage "model facts": planner/plan.py's answer, which the control page shows (layers, experts, cache size, free VRAM). Since the planner map
    fix 1 (LAUNCHER-1177) it no longer decides --n-cpu-moe: the one placement function is gguf_plan.tune (layers_stage takes its answer, always; the old
    "plan.py said 0, keep it" shortcut let a formula with fixed sizes put every expert on the GPU and spill 2.2 GiB on the PC 35B at 32k, LAUNCHER-1152).
    ncmoe: --n-cpu-moe as the user gave it (None: the tuner decides; "999" stands in until it does). Returns (n_cpu_moe as text, the planner's answer as a dict or None, why it failed or None)."""
    planner_info, planner_error = None, None       # planner/plan.py's answer (the control page shows its numbers) or why it failed
    if ncmoe is None:
        ram_gib = float(f"{(avail_reserve_gib(a, machine, model=model) or (machine.mem_for_server(a.ram) / 2**30,))[0]:.3f}") if (a.ram or machine.mem_cap()) else None      # the planner plans with the capped memory too
        vram_gib = float(a.vram) if a.vram else None
        try:
            planner_info = machine.planner_answer(model, ctx, ram_gib, vram_gib)
            ncmoe = "999"           # all experts on the CPU until the tuner (gguf_plan.tune) places them
        except Exception as e:
            # say why (the Claw's planner failed on /proc/meminfo and this line blamed the gguf package, which was not the cause)
            why = str(e) if type(e).__name__ == "PlanError" else f"{type(e).__name__}: {e}"
            planner_info, planner_error = None, why
            if "does not look like a MoE" in why:       # LAUNCHER-732: a dense model has no experts to place; the old line blamed the planner and talked about experts
                say("moe-cache: this model has no expert tensors (dense): the cache has nothing to manage (llama.cpp places the layers, see below)"); ncmoe = "999"
            else:
                say(f"moe-cache: planner failed ({why}); keeping all experts on the CPU"); ncmoe = "999"
    return ncmoe, planner_info, planner_error


def plan_vram_bytes(a, machine):
    """The free GPU bytes the plan starts from: --vram / the figure gpu_stage read (GiB text), else the machine's own reading. A figure read from the server's device list is used in its
    exact MiB while --vram still holds its rounded text (LAUNCHER-1323 L-D: the 6 GB stock-row cutoff and the layer count are not decided on a 2-decimal GiB figure)."""
    if not a.vram:
        return machine.free_vram_bytes()
    vmib = getattr(a, "vram_mib", None)
    if vmib and a.vram == f"{vmib / 1024:.2f}":
        return vmib * 2**20
    return float(a.vram) * 2**30


ROOM_RESERVE_SINGLE_GB = 0.25      # MOE_CACHE_ROOM_RESERVE=single: the tuner's reserve on the room figure (see gpu_room_inputs)


def gpu_room_inputs(a, machine, gpu, mm_bytes, say_desk=None, say_leave=None):
    """The GPU memory the placement plans with, the one place it is worked out (follow-ups 4, 5, 9, 11): the free figure (--vram, the exact figure of the server's device list, the Windows AMD / Intel room, or the machine's
    own reading; the projector's share off), the reserve to keep free next to everything the tuner places (the user's --gpu-margin, else what the desktop and other programs
    hold, else --leave-room's 2 GB, else the tuner's own 0.5 GB), and where the figure came from. On the room figure the tuner's default 0.5 GB stays on top of the room's own
    growth reserve (ROOM_RESERVE_MIB): dropping it (follow-up 4) is HELD for the owner (decision (b)); a --gpu-margin is the user's number and stays as given, --leave-room
    keeps its 2 GB in all (the room's own reserve counts toward them). say_desk / say_leave: called with the line about the desk reserve / --leave-room's reserve (None: not said).
    Returns {"free": bytes or None, "kw": the tune() arguments reserve_gb / free_source, "desk_kw": GB the desktop forced or None, "use_room": bool}."""
    planner_path()
    from gguf_plan import plan_free_bytes
    fresh = plan_vram_bytes(a, machine)
    mmb = (mm_bytes + MMPROJ_VRAM_HEADROOM) if mm_bytes else 0        # MM6: the projector's weights and its compute buffer sit in VRAM too
    mmb += int(getattr(a, "ngram_moe_bytes", 0) or 0)          # DEFAULTS-1703: a --ngram of yours on a MoE model: its output buffers, all slots
    kw = {"reserve_gb": a.gpu_margin * 2**30 / 1e9} if a.gpu_margin is not None else {}     # default: the tuner's own 0.5 GB
    desk_kw = None
    room = getattr(a, "room_gib", None)          # LAUNCHER-1133: Windows AMD / Intel, the room the card really gives (never set for the user's own --vram)
    free, use_room = plan_free_bytes(fresh, room if a.vram else None, mmb)          # LAUNCHER-1182 (c): the shared free-memory calculation
    if use_room:
        # planner map fix 1, "real room on every path": the MoE plan used the Vulkan budget (PC, desktop on the card: 15.4 GiB "free", 13.1-13.5 GiB kept); without the plugin's
        # block on the stock path that alone put every expert of the 35B on the card at 32k (the 2.2 GiB spill of LAUNCHER-1152). The room already leaves the other programs
        # their memory and a growth reserve, so the desk reserve is not added on top of it; the tuner's default 0.5 GB still is (follow-up 4 is held, owner decision (b)).
        from gguf_plan import ROOM_RESERVE_MIB
        room_reserve_gb = ROOM_RESERVE_MIB * 2**20 / 1e9
        if a.gpu_margin is None:
            # follow-up 4 (the tuner's 0.5 GB on top of the room's own 300 MiB) is HELD: dropping it moves every Windows AMD / Intel plan one layer onto the GPU and leaves the
            # auto-tune walk no room (owner decision (b), LAUNCHER-1182). Without --leave-room the tuner's own 0.5 GB stays, as in 404dfd5.
            if a.leave_room:
                kw["reserve_gb"] = max(LEAVE_ROOM_VRAM_GB - room_reserve_gb, 0.0)
                desk_kw = kw["reserve_gb"]
                if say_leave:
                    say_leave(f"moe-cache: --leave-room: {LEAVE_ROOM_VRAM_GB:.0f} GB of GPU memory kept free for the desktop (the room's own {ROOM_RESERVE_MIB} MiB reserve counts toward them)")
            elif os.environ.get("MOE_CACHE_ROOM_RESERVE", "").strip().lower() == "single" and getattr(a, "room_fresh", False):
                # placement-1 (LAUNCHER-1236, opt-in, default OFF): the room figure already holds the other programs and a 300 MiB growth reserve; the tuner's own 0.5 GB on top is a
                # SECOND growth reserve (n1214l1323 PC plan: room 13.85 GiB, peak use 13795 of ~16300 MiB at 3 CPU layers). One reserve = the room's 300 MiB + 0.25 GB here.
                # Not measured: the PC pair is staged as spec placement1_ncm, item 030, in the maintainers' private notes; the default stays the owner's (decision (b) above).
                kw["reserve_gb"] = ROOM_RESERVE_SINGLE_GB
                desk_kw = kw["reserve_gb"]
                if say_desk:
                    say_desk(f"moe-cache: MOE_CACHE_ROOM_RESERVE=single: the plan keeps {ROOM_RESERVE_SINGLE_GB:.2f} GB free on top of the room's own {ROOM_RESERVE_MIB} MiB growth reserve "
                             f"(default {0.5:.2f} GB; source: your setting, forecast: about one more expert layer on the GPU; watch for GPU memory spilling into shared memory)")
            elif os.environ.get("MOE_CACHE_ROOM_RESERVE", "").strip().lower() == "single" and say_desk:
                say_desk("moe-cache: MOE_CACHE_ROOM_RESERVE=single is not used: the GPU room is a ceiling learned from an earlier start (it holds no fresh growth reserve), so the usual 0.5 GB stays")
    if a.gpu_margin is None and not use_room:
        # the margin grows with the VRAM other programs (desktop, browser) already hold: their use grows while the server runs
        from gguf_plan import desk_reserve_gb
        tf = (gpu[3] * 2**20, gpu[2] * 2**20) if (a.vram and gpu and gpu[3] > 0 and abs(float(a.vram) * 1024 - gpu[2]) < 2) else (None if a.vram else machine.gpu_total_free_bytes())      # --vram given by the user: no way to know what others hold
        if tf and getattr(a, "room_used_gib", None) is not None and a.vram and gpu and tf[0]:
            tf = (tf[0], max(tf[0] - a.room_used_gib * 2**30, 0.0))       # LAUNCHER-1133: "used" = the other programs' dedicated use from the counters, not total minus the driver's budget figure
        if tf:
            res, used = desk_reserve_gb(*tf)
            if res > 0.5:
                desk_kw = kw["reserve_gb"] = res
                if say_desk:
                    say_desk(f"moe-cache: other programs hold {used:.1f} GiB of the GPU memory: keeping {res:.1f} GB free for them and the long-prompt block "
                             f"(--gpu-margin GiB to change)")
        if a.leave_room and kw.get("reserve_gb", 0) < LEAVE_ROOM_VRAM_GB:
            desk_kw = kw["reserve_gb"] = LEAVE_ROOM_VRAM_GB
            if say_leave:
                say_leave(f"moe-cache: --leave-room: {LEAVE_ROOM_VRAM_GB:.0f} GB of GPU memory kept free for the desktop")
    kw["free_source"] = ("user" if getattr(a, "vram_user", a.vram) else "llama-server" if a.vram else
                         (machine.free_vram_source() if hasattr(machine, "free_vram_source") else None))
    if use_room:
        kw["free_source"] = "room"
    kw["reread"] = False      # LAUNCHER-1585: tune() must not look at this host's nvidia-smi when the launcher's own reading gave no figure
    return {"free": free, "kw": kw, "desk_kw": desk_kw, "use_room": use_room}


def plan_fit_params(ls):
    """LAUNCHER-1236: the llama-fit-params path the plan rule measures with, or None when the rule is off (then tune() uses the table, as before)."""
    planner_path()
    from gguf_plan import plan_rule_active, find_fit_params
    fp = find_fit_params(ls)
    return fp if plan_rule_active(fp) else None


def tune_launch(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes):
    """ENGINE-029, stage "tuner": micro-batch, GPU expert cache and the number of static expert layers, from the one shared tuner (planner/gguf_plan.py: tune),
    with the VRAM other programs hold (desk reserve), --gpu-margin and --leave-room counted (gpu_room_inputs). Returns (tuned dict or None, the reserve in GB when the desktop
    forced one or None, the micro-batch the user asked for or None)."""
    a.draft_ls = ls          # Q2 (critic 24d15b7c): set first, so every later stage (--multi-gpu, the re-plans) reads the draft micro-batch with the same server
    tuned = None
    desk_kw = None
    a.walk_floor = None
    a.mtp_layout = None           # DEFAULTS-1478: set by mtp_layout_alt for this plan only
    a.ub_over_line = None          # Codex aa551d2b note 3: the over-full warning of THIS tune; said once, for the final plan (over_full_line), not for a provisional one
    # LAUNCHER-1480 (Codex d061ace4 B1): the plan sizes, and looks up records at, the micro-batch llama.cpp will RUN: your -ub capped by your -b / LLAMA_ARG_BATCH and
    # the context size (a `-- -ub 4096 -b 2048` launch was sized at 4096 while its own load was recorded at 2048, so a warm start never used it)
    bp = batch_plan(a, extra, ctx)
    ub_asked = str(bp["eff"]) if bp["asked"] else (a.ub if a.ub != "auto" else arg_after(extra, "-ub", "--ubatch-size"))
    a.batch_plan = bp
    a.loop_ub_over = str(ub_asked or "").isdigit() and int(ub_asked) > LOOP_COMPACT_MAX_UB      # your -ub above the measured compact range: see loop_default_on
    # DeepSeek 3a8fce84 (pre-existing): your own -ctk / -ctv after -- are sized as given (q4_0, a K q8_0 / V q4_0 pair), as the dense path does (kv_plan_type); kv_q8 alone is
    # False whenever you set them, so a q4_0 KV cache was planned as f16. Without -ctk / -ctv this is kv_q8 itself (the kv-fit comparison passes True / False).
    kv_plan = kv_plan_type(extra, kv_q8)
    kv_user = kv_user_set(extra)
    if a.ub == "auto" or gcache == "auto" or (ub_asked or "").isdigit():
        try:
            planner_path()
            from gguf_plan import tune
            inp = gpu_room_inputs(a, machine, gpu, mm_bytes, say_desk=None if getattr(a, "lp_retune", False) else say, say_leave=say)
            free, kw, desk_kw, use_room = inp["free"], inp["kw"], inp["desk_kw"], inp["use_room"]
            if (ub_asked or "").isdigit():
                kw["ub"] = int(ub_asked)
            elif getattr(a, "floor_ub_fixed", None):
                # LAUNCHER-1861 (a): the floor's own fixed -ub (the re-plan at llama.cpp's -ub, replan's ub_fixed), not yours: the plan is sized at exactly that -ub (the
                # planner's ladder is that one value, gguf_plan's fixed_ub), and every "your -ub" test below (the WARNING lines, ub_too_big) keys on ub_asked, which stays
                # None here, so none of them fires for it
                kw["ub"] = int(a.floor_ub_fixed)
            from gguf_plan import plan_rule_active, find_fit_params
            fp = find_fit_params(ls)
            if plan_rule_active(fp):          # MOE_CACHE_PLAN_RULE=1 (default off): reserve measured by llama-fit-params or from the formula, monotone in -ub
                from gguf_plan import plan_table, plan_table_lines
                kw["fit_params"] = fp
                say("moe-cache: plan rule: compute-buffer reserve " + ("measured with " + kw["fit_params"] if kw["fit_params"] else "from the formula (no llama-fit-params found)"))
                if a.dry_run and free:
                    for line in plan_table_lines(plan_table(model, ctx, free=free, kv_q8=kv_plan, reserve_gb=kw.get("reserve_gb", 0.5), fit_params=kw["fit_params"]), ctx):
                        say(line)
            if getattr(a, "long_prompt", False) and not (ub_asked or "").isdigit() and getattr(a, "lp_kv", False):
                kw["long_prompt"] = True
            kw["plugin"] = getattr(a, "plan_plugin", True)          # the long-prompt GPU block only when the plugin runs (LAUNCHER-1177)
            from gguf_plan import model_shape, SCALABLE_SHAPES
            kw["stock_row_ok"] = not kw["plugin"] and not a.exact and not getattr(a, "prompt_offload", False) and fa_on_in(extra)          # the prompt-offload prototype is not the measured stock path
            if model_shape(model) in SCALABLE_SHAPES:          # LAUNCHER-1382: only these ask llama-server for its build; LAUNCHER-1323: the stock path too (its one measured point)
                kw["llama_build"] = ls_build_cached(ls)
            kw["keep_ub"] = bool(getattr(a, "cuda_listing", False))        # CUDA llama-server: a stock cache keeps -ub 2048 (CACHE-1187); other backends keep the old 1024 rule
            kw["mtp"] = mtp_in_args(extra)
            kw["mtp_head_loaded"] = a.mtp_head_always = mtp_head_loaded_lazy(ls, machine)          # critic 6404c994: the weights estimate drops the MTP head only on a build that really skips it
            kw["mtp_draft_ub"] = draft_ub_of(extra, ls) if kw["mtp"] else None          # LAUNCHER-813: the draft's compute buffer follows its micro-batch
            kw["mtp_draft_shared"] = bool(kw["mtp"]) and draft_compute_shared(ls, extra)          # LAUNCHER-1635: the draft uses the target's compute buffers on this build
            kw["draft_model"] = user_draft_spec(a, extra, model, ls)                   # LAUNCHER-813: a draft model you gave is counted too
            # LAUNCHER-1284/1303 (2026-11-25, default for looped models; was opt-in with MOE_CACHE_LOOP_FIT=1): when the looped-model rule will run a small -ub (inkling_loop_stage),
            # the planner plans at that -ub (loop_ubs, loop_plan) and counts the model's dense bias buffer there. Only on a Vulkan llama-server, where the bias is a dense buffer
            # (PC buffer lines); on CUDA it is not (laptop 4060, -ub 2048, 4k: 547 MiB of compute in all), so other backends keep the old plan, as do --exact / --cpu-only.
            lm_ = loop_meta(model)
            ld_ = bool(lm_) and loop_default_on(a, extra, model, ls, not a.plan_plugin and not getattr(a, "prompt_offload", False))      # INKLING-1250: the compact-bias default
            _lrc_on, _lrc_off = loop_rule_compact_why(a, extra, ls, lm_) if (lm_ and not ld_ and kw.get("plugin")) else (False, None)
            _over_scope = bool(_lrc_off) and getattr(a, "loop_ub_over", False) and bool(lm_) and bool(kw.get("plugin")) and loop_rule_compact_why(a, extra, ls, lm_, over_ok=True)[0]
            if _lrc_off and not _over_scope and not getattr(a, "loop_compact_note_said", False) and not getattr(a, "lp_retune", False):
                # INKLING-1250 critic d14a8412 (R22): the compact-bias sizing of the plugin path is skipped by a switch: said, not silent
                say(f"moe-cache: looped model on the plugin engine: the compact-bias compute-buffer sizing at -ub {LOOP_RULE_UB} is not used ({_lrc_off}); the plan sizes the "
                    "compute buffer by that setting's own rule (see MOE_CACHE_LOOP_COMPACT_SIZING in docs/reference/configuration.md)")
                a.loop_compact_note_said = True
            if ld_:
                kw["loop_n_head"] = 0
                kw["loop_compact"] = True
                kw["loop_ub_max"] = getattr(a, "loop_ub_step", None) or LOOP_DEFAULT_UB      # INKLING-1250: the -ub 256 step plans at 256
                if "--no-op-offload" not in extra and "-nopo" not in extra and os.environ.get("MOE_CACHE_INKLING_OP_OFFLOAD", "").strip().lower() not in ("0", "false", "no", "off"):
                    kw["loop_stage_mib"] = loop_stage_bytes(model) / 1048576
                    kw["loop_stage_by_tensor"] = True          # LAUNCHER-1303 (a): the planner sizes it from the layers it puts on the CPU (the scalar stays the fallback)
            elif a.exact or a.cpu_only or not lm_ or not loop_bias_dense(a, gpu) or loop_compact_ub(a, ls, extra, lm_)[0]:      # PATCH-1336: compact bias = no dense buffer to count
                kw["loop_n_head"] = 0
                if lm_ and not (a.exact or a.cpu_only) and loop_compact_ub(a, ls, extra, lm_)[0]:
                    kw["loop_compact"] = True       # PATCH-1336: plan at -ub <= LOOP_COMPACT_MAX_UB with the measured compact-bias buffer (gguf_plan.loop_compact_mib)
            elif getattr(a, "loop_ub_over", False) and lm_ and kw.get("plugin") and loop_rule_compact_why(a, extra, ls, lm_, over_ok=True)[0]:
                # LAUNCHER-1598 (R22, PC 64k 2026-12-19: a typed -ub 4096 kept 24 expert layers on the CPU where the default keeps 10, 4 GB of the card unused): above -ub 1024 the plan
                # counted the DENSE bias (2 x ctx x -ub x heads x 4 B = 48 GiB at 64k -ub 4096) that a Vulkan b12931+ llama-server with flash attention on does not build. Same scope
                # as the compact rule, the line carried up linearly in -ub (forecast, said in the plan line). No op-offload room: the plugin runs it with op-offload off.
                kw["loop_n_head"] = 0
                kw["loop_compact"] = True
                kw["loop_compact_over"] = True
                if not getattr(a, "loop_over_said", False) and not getattr(a, "lp_retune", False):
                    say(f"moe-cache: looped model on the plugin engine: your -ub {ub_asked} is above the measured compact range (-ub {LOOP_COMPACT_MAX_UB}); the compute buffer is the compact-bias line carried up linearly in -ub, a forecast, not the dense bias (see the gpu_compute_mib line of the plan)")
                    a.loop_over_said = True
            elif _lrc_on:
                # INKLING-1250 (128k cliff, 12-11; review F9): the old rule's plan (the plugin engine) counted a DENSE relative-position bias (2 x ctx x -ub x heads x 4 B: 3 GiB
                # at 128k -ub 128) that a Vulkan llama-server of b12931+ with flash attention on does not build (compact bias; the engine does not change llama.cpp's
                # attention), so the -ub 128 plan came out no better than the -ub 2048 one and that one (3150 MiB compute) was kept: 20 CPU layers where 14 fit (laptop dry-run
                # at the PC's 13.44 GiB). Now planned at the -ub the rule runs, with the compact-bias buffer. Built, not measured on the PC (spec n1212b).
                kw["loop_n_head"] = 0
                kw["loop_compact"] = True
                a.loop_rule_compact = True
                if a.ub == "auto" and not (ub_asked or "").isdigit():
                    kw["loop_ub_max"] = LOOP_RULE_UB
            else:
                kw["loop_n_head"] = lm_[5]
                if a.ub == "auto" and not (ub_asked or "").isdigit():
                    kw["loop_ubs"] = LOOP_UBS if loop_fit_on() else (LOOP_RULE_UB,)
            a.loop_compact_fit = False
            if kw.get("loop_compact"):
                kw["loop_compact_fit"], _lcf_why = loop_compact_fit_why(gpu)        # INKLING-1250 critic m-4: the PC fit of the recorded compact-bias loads, inside its scope
                a.loop_compact_fit = kw["loop_compact_fit"]          # the 128k headroom check counts what that sizing no longer hides (loop_stage_headroom)
                if _lcf_why and not getattr(a, "loop_compact_fit_said", False) and not getattr(a, "lp_retune", False):
                    say(f"moe-cache: looped model: compute buffer of the compact bias sized by {_lcf_why}")
                    a.loop_compact_fit_said = True
            kw["cut_block"] = block_cut_on(a)          # --exact / MOE_CACHE_GPU_CHUNKS=0: the full long-prompt block room at every context (LAUNCHER-1303/1236)
            _fp = getattr(a, "floor_pin", None) or {}          # LAUNCHER-1646: the never-slower floor (plain llama.cpp's own plan for this machine) caps layers and -ub
            if _fp.get("ncmoe") is not None:
                kw["floor_ncmoe"] = int(_fp["ncmoe"])
            if _fp.get("ub_max") and not (ub_asked or "").isdigit():
                kw["floor_ub_max"] = int(_fp["ub_max"])
            kw["measured"] = measured_loads(a, ls, model, ctx, kv_plan, machine, kw["plugin"], kw["mtp"], ub_asked, kw["free_source"], draft_ub=kw["mtp_draft_ub"], fa=fa_key(extra, "on"))
            a.plan_free_mib = (free / 2**20) if free else None
            a.plan_free_source = kw["free_source"]
            tuned = tune(model, ctx, free=free, want_cache=gcache != "off", kv_q8=kv_plan, **kw)
            cap = min(bp["user_b"], int(ctx)) if (bp["user_b"] and ctx) else bp["user_b"]
            if not bp["asked"] and cap and tuned.get("ub") and int(tuned["ub"]) > cap:
                # LAUNCHER-1480 (Codex d061ace4 M): your own batch size caps the micro-batch the launcher picks (llama.cpp would run min(-b, -ub) anyway): planned at what runs
                u = next((x for x in (4096, 2048, 1024, 512) if x <= cap), cap)
                say(f"moe-cache: your batch size {bp['user_b']} ({bp['b_src']}) caps the micro-batch: planned at -ub {u}, not the -ub {tuned['ub']} the plan would pick")
                kw["ub"] = u
                kw["measured"] = measured_loads(a, ls, model, ctx, kv_plan, machine, kw["plugin"], kw["mtp"], str(u), kw["free_source"], draft_ub=kw["mtp_draft_ub"], fa=fa_key(extra, "on"))
                tuned = tune(model, ctx, free=free, want_cache=gcache != "off", kv_q8=kv_plan, **kw)
            if kw["mtp"] and kw["mtp_draft_ub"] is None and int(tuned.get("ub") or 0) > 2048 and not getattr(a, "cpu_only", False):
                # critic f7c54b6b M2 / a36c155b N3: the draft then runs at the target's -ub, and past 2048 its size is an extrapolation that was short on the PC (Qwen4-35B-A3B, 64k, -ub 4096: about 1.9 GiB planned,
                # about 2.6 GiB loaded). The launcher's own pick is capped at the measured-safe 2048; a -ub you asked for stays, with the warning. The cause is named: no flag on the server, or your own MTP flags.
                own = arg_after(extra, "--model-draft", "-md") is not None or bool(spec_type_values(extra, os.environ))          # P4: --spec-type, LLAMA_ARG_SPEC_TYPE and a config.ini spec-type are all your own
                zero = draft_ub_zero_source(extra) if server_has_draft_ub(ls) else None
                cause = (f"{zero} makes the draft run at the target's -ub: unset it, or give a number" if zero
                         else "you gave your own MTP settings (--spec-type / -md, LLAMA_ARG_SPEC_TYPE or a config.ini spec-type), so the launcher added no --spec-draft-n-ubatch: add --spec-draft-n-ubatch 512 yourself" if own and server_has_draft_ub(ls)
                         else "this llama-server has no --spec-draft-n-ubatch (a newer build has it)")
                if not (ub_asked or "").isdigit():
                    say(f"moe-cache: MTP draft at the target's -ub: {cause}; planned at -ub 2048 instead of {tuned['ub']} (the draft's size is measured up to -ub 2048 only; --ub N asks for another)")
                    kw["ub"] = 2048
                    kw["measured"] = measured_loads(a, ls, model, ctx, kv_plan, machine, kw["plugin"], kw["mtp"], "2048", kw["free_source"], draft_ub=kw["mtp_draft_ub"], fa=fa_key(extra, "on"))
                    tuned = tune(model, ctx, free=free, want_cache=gcache != "off", kv_q8=kv_plan, **kw)
                else:
                    say(f"moe-cache: WARNING: the MTP draft runs at -ub {tuned['ub']} ({cause}); its GPU memory is planned from a line measured at -ub 512 and 2048 only and may be short here: --ub 2048 or --no-mtp avoids it", err=True)
            if kw["mtp"] and (kw["mtp_draft_ub"] or 0) > 2048 and not getattr(a, "cpu_only", False):
                # critic 54829abb F1: a draft micro-batch you set above 2048 is yours and stays; its GPU memory is the extrapolated estimate. No cap: the target's -ub does not change the draft's size
                # (the draft is sized by its own micro-batch), so capping the target would not help; the warning names the measured risk instead.
                say(f"moe-cache: WARNING: the MTP draft micro-batch is {kw['mtp_draft_ub']} (set by you): its GPU memory is planned from a line measured up to 2048 only, and on the PC (Qwen4-35B-A3B UD-Q4_K_M, 64k, "
                    f"the draft at the target's 4096) it was short: the plugin fell back to the CPU for expert blocks (one PC run, with the draft at 512 the same card had none, but those runs also placed a different number of expert layers on the CPU, so the draft size alone is not shown; forecast, n=1 each; numbers: the CHANGELOG row on the MTP draft micro-batch). --spec-draft-n-ubatch 512 (the launcher's own) avoids it; "
                    f"the plan is not changed here, your value stays", err=True)
            if tuned.get("ub_nofit"):
                say(f"moe-cache: WARNING: -ub {ub_asked} leaves no room on the GPU for the long-prompt block ({tuned.get('block_mib', 0)} MiB) and no smaller -ub fits "
                    "either: long prompts are read on the CPU (fewer GPU expert layers, --gpu-margin or a smaller context leave room)", err=True)
            if tuned.get("ub_over") and not a.cpu_only:          # stage-2 arm B (main38 12-10): an asked -ub that does not fit even without the block was planned silently
                o = tuned["ub_over"]
                blk = bool(o.get("block_mib"))          # a stock plan reserves no long-prompt block: no word about one (Codex aa551d2b note 3)
                parts = "model weights, KV cache, compute buffer" + (f", {o.get('draft_what') or 'the draft'} ({o['draft_mib']} MiB)" if o.get("draft_mib") else "") + " and reserve"   # DeepSeek 099eedcc note 3
                a.ub_over_line = (f"moe-cache: WARNING: -ub {ub_asked} does not fit on the GPU by this plan" + (", even without the long-prompt block" if blk else "") + f": {parts} "
                    f"are about {o['over_mib']} MiB more than the card's free memory (estimates). llama-server may fail to allocate or run slowly"
                    + (", and long prompts are read on the CPU; " if blk else "; ") + (f"-ub {o['fit']} fits" + (" with the block" if blk else "") if o.get("fit") else "no smaller -ub fits either")
                    + ". Kept as asked: a smaller --ub" + (", a smaller context or --fast=kv leaves" if not kv_q8 and not kv_user else " or a smaller context leaves") + " room")
                # --fast=kv is offered only for an f16 KV cache the launcher chose: your own -ctk / -ctv win over it (q8_0: it does nothing; q4_0: it would be bigger)
            if tuned.get("ub_fit") and lm_:
                say(f"moe-cache: WARNING: -ub {ub_asked} leaves no room on the GPU for the long-prompt block: long prompts are read on the CPU; -ub {tuned['ub_fit']} fits "
                    "(a looped model keeps its own -ub rules, so it is not changed here)", err=True)
            if tuned.get("ub_fit") and not lm_:          # a looped model keeps its own -ub rules (its loop decisions were made from the asked -ub)
                tuned, ub_asked = ub_too_big(a, extra, tuned, ub_asked, lambda u: tune(model, ctx, free=free, want_cache=gcache != "off", kv_q8=kv_plan, **dict(kw, ub=u)))
            if tuned.get("compute_note") and not getattr(a, "lp_retune", False):          # LAUNCHER-1382: a figure that is not this -ub's own measurement is said
                say(f"moe-cache: GPU {tuned['compute_note']} ({tuned.get('compute_mib') or 0:.0f} MiB)")
            _lay_ub, _lay_fa = layout_record_keys(tuned, kw, ub_asked, extra)
            a.mtp_layout = mtp_layout_alt(a, tuned, kw, lambda **k: tune(model, ctx, free=free, want_cache=gcache != "off", kv_q8=kv_plan, **k),
                                          # critic d6743bfa: the --no-mtp plan reads the load records of MTP-off loads (non_expert_mib / gap_mib are MTP-keyed), same fa and -ub
                                          remeasure=lambda: measured_loads(a, ls, model, ctx, kv_plan, machine, kw["plugin"], False, _lay_ub, kw["free_source"], draft_ub=None, fa=_lay_fa))
            try:            # the walk's limit never costs the placement (critic F3)
                a.walk_floor = walk_floor(tune, model, ctx, free, kv_plan, kw, tuned, a, spill=bool(getattr(machine, "windows", False)), use_room=use_room)
            except Exception as e:
                say(f"moe-cache: the autotune walk-floor could not be computed ({type(e).__name__}: {e}): continuing without it", err=True)       # a bug here must not be invisible
                a.walk_floor = None
        except Exception as e:
            say(f"moe-cache: the model header or GPU plan is unreadable, so every expert stays on the CPU ({type(e).__name__}: {e})", err=True)      # the fallback stays, the reason is no longer silent
            tuned = None
    a.planned_compute = None
    try:       # LAUNCHER-1592 B' (R22): the compute buffer this plan used, and whether it came from another build's load: told against the real figure after the load
        row = next((r for r in ((tuned or {}).get("inputs") or []) if r.get("setting") == "gpu_compute_mib"), None)
        if row and isinstance(row.get("value"), (int, float)) and "measured on build" in str(row.get("why") or ""):
            a.planned_compute = (float(row["value"]), str(row["why"]).split(" (", 1)[0])
    except Exception:
        a.planned_compute = None
    planner_path()
    import gguf_plan as _gp
    _tb = next((r for r in (tuned.get("inputs") or []) if r.get("setting") == "gpu_compute_mib" and _gp.COMPUTE_TABLE_LABEL in str(r.get("why", ""))), None)
    if _tb:          # LAUNCHER-1784 (main 12-26, z): the one start line when the compute buffer comes from the table of another model; once per plan (critic 7bd1c042 F2)
        line = f"moe-cache: compute buffer {_tb['value']} MiB at -ub {tuned.get('ub')}: {_gp.COMPUTE_TABLE_LABEL}"
        recs = getattr(_TL, "notes", None) or []
        if not (recs and any(t == line for t, _e in recs[0])):
            say(line)
    return tuned, desk_kw, ub_asked


def ub_too_big(a, extra, tuned, ub_asked, retune):
    """LAUNCHER-1378 (not covered: -ub set through LLAMA_ARG_UBATCH, and multi-GPU plans): your -ub leaves the card no room for the long-prompt GPU block (every block of a long prompt would stay on the CPU, much slower, with
    no word before). The plan says why and uses the largest micro-batch whose block fits; --exact keeps your -ub (and says what it costs).
    Returns (tuned, ub_asked)."""
    asked, fit = int(ub_asked), int(tuned["ub_fit"])
    if a.exact:
        say(f"moe-cache: WARNING: -ub {asked} leaves no room on the GPU for the long-prompt block ({tuned.get('block_mib', 0)} MiB): long prompts are read on the CPU, "
            f"much slower; -ub {fit} fits (kept as asked because of --exact)", err=True)
        return tuned, ub_asked
    say(f"moe-cache: -ub {asked} leaves no room on the GPU for the long-prompt block ({tuned.get('block_mib', 0)} MiB), so long prompts would be read on the CPU: "
        f"using -ub {fit}, the largest that fits (--exact keeps your -ub)", err=True)
    if str(a.ub) != "auto":
        a.ub = str(fit)
    for i, x in enumerate(extra):
        if x in ("-ub", "--ubatch-size") and i + 1 < len(extra):
            extra[i + 1] = str(fit)
        elif x.startswith("--ubatch-size="):
            extra[i] = f"--ubatch-size={fit}"
    return retune(fit), str(fit)


def layout_record_keys(tuned, kw, ub_asked, extra):
    """(-ub as text or None, fa key) the --no-mtp layout plan and its load-record lookup use: the -ub the server RUNS (the final plan's tuned["ub"], which ub_too_big may
    have made smaller than your --ub; critic d636ebeb FIX-1), else the planned / asked one; fa as the MTP plan's own lookup reads it."""
    ub = (tuned or {}).get("ub") or kw.get("ub")
    return (str(ub) if ub else ub_asked), fa_key(extra, "on")


def mtp_layout_alt(a, tuned, kw, retune, remeasure=None):
    """DEFAULTS-1478 (MTP layout auto-pick, owner 2026-12-14): with MTP on, the --n-cpu-moe the planner gives the same start with MTP off (the --no-mtp placement), next to
    the MTP plan's. The auto-tune measures both layouts and keeps the faster (moe_cache_autotune.layout_candidate). None when MTP is off, --exact / --cpu-only, the plan has a
    GPU expert cache or no static expert layers, or both plans place the same layers. Never raises (the plan as it is runs).
    remeasure(): the load records for MTP OFF (measured_loads with mtp=False): the records of MTP-on loads count the draft, so the --no-mtp plan must not reuse them
    (critic d6743bfa). A plan with MTP on and static expert layers that ends with no layout to measure says why (R22), once per start; --exact, --cpu-only and an
    unreadable plan (said elsewhere) stay silent here."""
    def no_choice(why):
        if not getattr(a, "mtp_layout_said", False) and not getattr(a, "lp_retune", False):
            say(f"moe-cache: MTP layout: only the MTP plan is used: {why}", err=True)
            a.mtp_layout_said = True
        return None
    try:
        if not kw.get("mtp") or a.exact or getattr(a, "cpu_only", False) or not tuned:
            return None
        if tuned.get("gpu_cache_mib"):
            return no_choice("the plan uses a GPU expert cache, not static expert layers")
        n_m = int(tuned.get("n_cpu_moe", 999))
        if not 0 < n_m < 999:
            return no_choice("no expert layer is on the CPU" if n_m <= 0 else "the plan has no static expert-layer count")
        kw_off = dict(kw, mtp=False, mtp_draft_ub=None)
        if tuned.get("ub"):
            kw_off["ub"] = int(tuned["ub"])          # critic d636ebeb FIX-1: the layout candidate runs at the MTP plan's final -ub, so the --no-mtp placement is planned there
        if remeasure is not None:
            kw_off["measured"] = remeasure()
        alt = retune(**kw_off)
        if not alt or alt.get("gpu_cache_mib"):
            return no_choice("the --no-mtp plan uses a GPU expert cache" if alt else "the --no-mtp plan could not be made")
        n_n = int(alt.get("n_cpu_moe", 999))
        if not 0 <= n_n < n_m:
            return no_choice(f"the --no-mtp plan puts as many or more expert layers on the CPU (--n-cpu-moe {n_n} vs {n_m})")
        return {"mtp_ncmoe": n_m, "nomtp_ncmoe": n_n}
    except Exception as e:
        say(f"moe-cache: MTP layout: the --no-mtp placement could not be planned ({type(e).__name__}: {e}): the MTP plan runs", err=True)       # R22: said, not silent
        return None


WALK_DESK_GIVE_GB = 0.25          # LAUNCHER-1182 (a): how much of the desk reserve the auto-tune walk's fit limit gives back


def walk_floor(tune, model, ctx, free, kv_q8, kw, tuned, a, spill=True, use_room=False):
    """The auto-tune walk's fit limit on a machine where a load that does not fit spills into shared memory instead of failing (Windows; critic H1): the lowest
    --n-cpu-moe the same tuner places with a smaller reserve at the plan's micro-batch. The reserve kept is the user's --gpu-margin / --leave-room or the desk reserve
    for other programs minus 0.25 GB when one applies (their memory grows while the server runs; the 0.25 GB given back is what lets the walk go past the plan, LAUNCHER-1182 a), else none on the room figure (the room keeps its own) and 0.25 GB on another figure.
    None where a failed load stops the walk itself (Linux, macOS: there the walk goes to the edge) or the plan places no static expert layers. Written into the plan's inputs."""
    if not spill or not tuned or tuned.get("gpu_cache_mib") or not (0 < int(tuned.get("n_cpu_moe", 999)) < 999):
        return None
    if a.gpu_margin is not None or a.leave_room:
        reserve = kw.get("reserve_gb", 0.5)          # the user's margin or --leave-room, kept whole
    elif kw.get("reserve_gb", 0.5) > 0.5:
        reserve = max(kw["reserve_gb"] - WALK_DESK_GIVE_GB, 0.0)          # LAUNCHER-1182 (a): the desk reserve minus 0.25 GB, so the walk can run past the plan on Windows
    else:
        reserve = 0.0 if use_room else 0.25
    fkw = dict(kw, reserve_gb=reserve, ub=tuned["ub"])
    fkw.pop("long_prompt", None)
    fkw.pop("loop_ubs", None)
    # explicit heads without loop_ubs (Vulkan with your own -ub): tune counted the bias at that -ub, so the floor counts it too (coordinator follow-up of LAUNCHER-1303 c)
    counted = bool(kw.get("loop_n_head")) and not kw.get("loop_ubs")
    if not counted and not any(r.get("setting") == "loop_plan_ub" for r in tuned.get("inputs", [])):
        fkw["loop_n_head"] = 0             # LAUNCHER-1303 critic: a looped model's bias only where loop_plan planned at the rule's -ub (the usual plan does not count it)
    ftuned = tune(model, ctx, free=free, want_cache=False, kv_q8=kv_q8, **fkw)
    floor = min(int(ftuned["n_cpu_moe"]), int(tuned["n_cpu_moe"]))
    srcs = {r["source"] for r in ftuned.get("inputs", []) if r["setting"] in ("gpu_weights_mib", "gpu_kv_mib", "gpu_compute_mib", "gpu_overhead_mib")}
    tuned.setdefault("inputs", []).append({"setting": "walk_floor_n_cpu_moe", "value": floor,
                                           "source": "measured" if srcs == {"measured"} else "constant" if "constant" in srcs else "probe",
                                           "why": f"the lowest --n-cpu-moe the auto-tune walk may load here (a load that does not fit spills instead of failing): the same sizes "
                                                  f"with {reserve:.2f} GB kept free"})
    return floor


FIT_START_BUDGET_S = 10.0      # critic-opus-25 M2: all fit probes of one start together


def fit_probe_tool(ls):
    """LAUNCHER-1592 B': the llama-fit-params of THIS build for the other-build fit rule: the one next to llama-server (or the one MOE_CACHE_FIT_PARAMS names). A binary found only on
    PATH may belong to another build, so it is refused (review M1). None when there is none."""
    planner_path()
    import gguf_plan as gp
    fp = gp.find_fit_params(ls)
    if not fp:
        return None
    if os.environ.get("MOE_CACHE_FIT_PARAMS") and os.path.abspath(os.environ["MOE_CACHE_FIT_PARAMS"]) == os.path.abspath(fp):
        return fp
    return fp if ls and os.path.dirname(os.path.abspath(fp)) == os.path.dirname(os.path.abspath(ls)) else None


class FitBudget(list):
    """critic-opus-25 S1: the probe budget [seconds left]; a deepcopy of the launch args (the looped-model check plans several passes from copies) shares it instead of copying it."""
    def __deepcopy__(self, memo):
        return self


def fit_budget_for(a):
    """critic-opus-25 R1: ONE probe budget per start, kept on `a` and created once (every measured_loads call of the start spends from it)."""
    b = getattr(a, "fit_budget", None)
    if b is None:
        b = FitBudget([FIT_START_BUDGET_S])
        try:
            a.fit_budget = b
        except Exception:
            pass
    return b


def fit_device_for(a):
    """critic-opus-25 N1: the device of the fit probe's recipe, the same on the store side and the plan side: the card the launcher's own listing picked (before any Vulkan pin renames it),
    probed in the launcher's own environment, never the child's pin: the figure is only compared with the same recipe on this machine, so the bias cancels. None with no pick."""
    ag = getattr(a, "ho_ag", None)
    return str(ag[0]) if ag else None


def fit_recipe_now(device, pin):
    planner_path()
    import gguf_plan as gp
    return gp.fit_recipe_tag(device, pin)


def fit_probe_for(ls, model, ctx, kv, fa, device=None, pin=None, budget=None):
    """-> a function ub -> (fit figure MiB, probe recipe) from this build's own llama-fit-params with the plan's context, KV types and flash-attention setting, or None
    (LAUNCHER-1592 B'); None for the whole when the tool is not next to the server or the switch is off (MOE_CACHE_OTHER_BUILD_FIT=0, --exact is checked by the callers)."""
    planner_path()
    import load_record as lr
    import gguf_plan as gp
    if not lr.other_build_fit_on():
        return None
    fp = fit_probe_tool(ls)
    if not fp:
        return None

    def probe(ub):
        # critic-opus-25 M2: one shared deadline for all probes of a start (budget = [seconds left]); when it is spent the margin stays and the reason says so
        t = gp.FIT_PROBE_SECONDS
        if budget is not None:
            if budget[0] < 0.5:
                return (None, None, f"this start's probe budget ({FIT_START_BUDGET_S:.0f} s) was spent")
            t = min(t, budget[0])
        t0 = time.monotonic()
        v = gp.fit_probe_mib(fp, model, int(ctx), int(ub), kv, fa, timeout=t, device=device, pin=pin)
        if budget is not None:
            budget[0] -= time.monotonic() - t0
        return (v, gp.fit_recipe_tag(device, pin)) if v else None
    return probe


def load_record_on():
    """Every load is a measurement (planner map fix 1): on unless MOE_CACHE_LOAD_RECORD=0."""
    return os.environ.get("MOE_CACHE_LOAD_RECORD", "1") != "0"
