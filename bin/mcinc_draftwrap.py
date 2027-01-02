# mcinc_draftwrap: part of bin/moe_cache.py (draft-model wrappers, HF cache, KV and load-mode helpers, GPU pick, Vulkan raw cache, plugin choice; CLEANUP-1697 P6), run into its globals
# ---- draft-model helpers: bin/moe_cache_draft.py (CLEANUP-812 part 1); the moved functions this file calls keep a thin wrapper here ----

def config_ini_spec_options(env):
    return _draft_mod().config_ini_spec_options(env)


def config_ini_spec_types(env):
    return _draft_mod().config_ini_spec_types(env)


def draft_compute_shared(ls, extra=(), n_devices=1, env=None):
    return _draft_mod().draft_compute_shared(ls, extra, n_devices, env)


def draft_repo_missing_line(hfd, md):
    return _draft_mod().draft_repo_missing_line(hfd, md)


def hf_draft_cached(spec, env, md=None, types=()):
    return _draft_mod().hf_draft_cached(spec, env, md, types)


def mtp_head_loaded_lazy(ls, machine):
    return _draft_mod().mtp_head_loaded_lazy(ls, machine)


def mtp_head_unchecked(args, env=None):
    return _draft_mod().mtp_head_unchecked(args, env)


def mtp_in_args(args, env=None):
    return _draft_mod().mtp_in_args(args, env)


def mtp_layer_skipped(ls, extra, machine):
    return _draft_mod().mtp_layer_skipped(ls, extra, machine)


def resolve_draft_model(args, env):
    return _draft_mod().resolve_draft_model(args, env)


def spec_type_values(args, env):
    return _draft_mod().spec_type_values(args, env)


def hf_cache_base(env):
    """The HF cache folder the pinned llama-server reads (common/hf-cache.cpp): LLAMA_CACHE, HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE, HF_HOME/hub, XDG_CACHE_HOME/huggingface/hub, then
    <home>/.cache/huggingface/hub where home is USERPROFILE on Windows and HOME elsewhere (a Git Bash HOME is not what the Windows server reads; critic fda6e34e L4)."""
    for var, sub in (("LLAMA_CACHE", ()), ("HF_HUB_CACHE", ()), ("HUGGINGFACE_HUB_CACHE", ()), ("HF_HOME", ("hub",)), ("XDG_CACHE_HOME", ("huggingface", "hub"))):
        if env.get(var):
            return os.path.join(env[var], *sub)
    home = env.get("USERPROFILE" if os.name == "nt" else "HOME") or os.path.expanduser("~")
    return os.path.join(home, ".cache", "huggingface", "hub") if home else None


def hf_snapshot_dir(root):
    """LAUNCHER-1497 L1: the snapshot folder the server reads from a cache: the commit named by refs/main (hf-cache.cpp), else every snapshot ('*', the first copy of a
    path wins). The online repo list the server prefers when it can reach the hub may differ: this is what the cache holds."""
    try:
        ref = open(os.path.join(os.path.dirname(root), "refs", "main"), encoding="utf-8").read().strip()
        if ref and os.path.isdir(os.path.join(root, ref)):
            return os.path.join(root, ref)
    except OSError:
        pass
    return os.path.join(root, "*")


def hf_repo_in_cache(repo, env):
    """True when the HF cache holds any GGUF of `user/model` (a repo that is downloaded, whether or not hf_pick_draft_file picks one of its files)."""
    import glob
    base = hf_cache_base(env) if "/" in repo else None
    if not base:
        return False
    root = os.path.join(base, "models--" + repo.partition(":")[0].replace("/", "--"), "snapshots")
    return bool(glob.glob(os.path.join(hf_snapshot_dir(root), "**", "*.gguf"), recursive=True))


def dense_spill_rule_applies(a, ctx, machine, user_argv):
    """LAUNCHER-1486: True when dense_spill_stage will run -np 1 -ub 256 on this plan (the same conditions as that stage, before it looks at the fit): the ladder then sizes the plan that runs."""
    sw = os.environ.get("MOE_CACHE_DENSE_SPILL_RULE", "")
    if sw == "0" or a.exact or int(ctx or 0) < (DENSE_SPILL_MIN_CTX if sw == "1" else DENSE_SPILL_DEFAULT_CTX):
        return False
    if sw != "1" and not machine.windows:
        return False
    return not (a.ub != "auto" or any(x in ("-np", "--parallel", "-ub", "--ubatch-size") or x.startswith(("--parallel=", "--ubatch-size=")) for x in user_argv))


def swa_full_in(args):
    """--swa-full among the llama-server arguments (or LLAMA_ARG_SWA_FULL set): every sliding-window layer then keeps the whole context (critic 7d636f2a med 5)."""
    return "--swa-full" in (args or []) or os.environ.get("LLAMA_ARG_SWA_FULL", "").strip().lower() in ("1", "true", "on", "yes", "enabled")


def np_in(args):
    """The slots llama-server will run: -np / --parallel among its arguments, else LLAMA_ARG_N_PARALLEL, else 4 (its default; -1 = auto = 4) (main 12-19 N2)."""
    v = arg_after(args or [], "-np", "--parallel") or os.environ.get("LLAMA_ARG_N_PARALLEL") or ""
    try:
        n = int(str(v).strip())
    except ValueError:
        return 4
    return n if n > 0 else 4


def head_cpu_asked(a):
    """LAUNCHER-1067: you asked for it yourself: --head-cpu or NJAE_HEAD_CPU=1 (then a plan with nothing to do says why, and the dense FFN plan moves the head whatever its size)."""
    return bool(getattr(a, "head_cpu", False)) or os.environ.get("MOE_CACHE_HEAD_CPU", "").strip().lower() in ("1", "true", "yes", "on")


def head_cpu_on(a):
    """LAUNCHER-1889 (rule 6, on by default since the LAUNCHER-1067 screen; was opt-in): a dense model whose plan does not fit the GPU keeps its output head (output.weight, or a tied
    model's token_embd copy) in host RAM, memory-mapped from the GGUF, before llama.cpp's --fit moves a layer or the launcher moves FFN weights. --no-head-cpu, NJAE_HEAD_CPU=0
    and --exact turn it off; MoE models never (an expert layer of the same size costs far less per token on the CPU)."""
    if getattr(a, "exact", False) or getattr(a, "no_head_cpu", False):
        return False
    if os.environ.get("MOE_CACHE_HEAD_CPU", "").strip().lower() in ("0", "false", "no", "off"):
        return False
    return True


def dense_room_cause_line(a, over=None):
    """LAUNCHER-2022 (main 01-01, PC plan-only: other programs held 11.2 GiB of the card): when the plan stays past the crash mark, name the cause a user can act on; only when
    the other programs' share explains most of the gap (critic-2 N-c on 05add229: a desktop holds 2-3 GiB), once per start."""
    used = getattr(a, "room_used_gib", None)
    if used and used > 2.0 and (over is None or used > over / 2) and not getattr(a, "_room_cause_said", False):
        a._room_cause_said = True
        say(f"njae: other programs hold {used:.1f} GiB of the GPU (the room for this model is {getattr(a, 'room_gib', 0) or 0:.1f} GiB); close them or use a smaller --ctx", err=True)


def dense_margin_past_mark_line(a, left, mbytes, over):
    """LAUNCHER-2020/2022 (critic-2 F-a, N-b on 05add229): the margin applied past the crash mark under the 4 GiB RAM floor. The layers kept on the CPU are mapped pages of the
    model file (not commit: the commit check does not see them), so with RAM short they are read from the file: slow, not a crash."""
    say(f"njae: dense spill margin applied although about {left:.1f} GiB of RAM will be left (under the {DENSE_MARGIN_MIN_FREE_GIB:.0f} GiB floor) with the model file ({mbytes / 2**30:.1f} GiB) "
        f"held in RAM: the plan is {over:.1f} GiB over the GPU room, past the {DENSE_OVER_LOUD_GIB:.1f} GiB that ran without a crash on our test PC, and a GPU hang is worse than a slow start; "
        "the layers kept on the CPU are read from the model file" + ("; expect it to be slow" if left < 0 else "") + "; closing programs gives more room, NJAE_DENSE_SPILL_MARGIN=0 turns the margin off", err=True)
    dense_room_cause_line(a, over)


def dense_ctx_shrink(a, ctx, machine, ls, cmd, over, credit=0.0, why="no RAM is left to keep layers on the CPU", fail="it runs as planned (see the warning below)"):
    """LAUNCHER-2020 (owner E-596 12-31, "yes"; critic-2 2cc84d88 F1, N1, N2): the plan stays over the crash mark (the margin could not apply: no RAM left for the layers it
    keeps on the CPU; LAUNCHER-2022: or at 128k+ after the -np 1 / -ub rule, credit = the GiB its -ub saves (signed: negative when it costs) against the estimate's -ub 512; why = the reason the line gives). The launcher's own context is shortened, in 4k steps from the largest multiple of 4096 below it, until the plan is at most DENSE_OVER_LOUD_GIB over the GPU
    room, with a line; never below 8192, and in agent / project mode never below the agent's 64000 window. A --ctx you typed is not shortened (rule 6: your own value wins): the
    line names the context that would fit. Returns the new command, or None (said; the loud warning follows)."""
    typed = bool(getattr(a, "ctx", None)) and not getattr(a, "ctx_from_pick", False)
    agent = bool(getattr(a, "agent", None) or getattr(a, "project", None))
    floor = 64000 if agent else 8192
    try:
        top = (int(ctx) // 4096) * 4096
        steps = [c for c in range(top if top < int(ctx) else top - 4096, floor - 1, -4096)]
        if agent and floor not in steps and floor < int(ctx):
            steps.append(floor)
        for c in steps:
            tr = dense_gpu_fit_pair(a, a.model, c, machine, with_q4=True, skip_mtp=mtp_layer_skipped(ls, cmd, machine), swa_full=swa_full_in(cmd), n_seq=np_in(cmd))
            fo = kv_fit_entry(tr, *kv_given(cmd), a.model) if tr else None
            # LAUNCHER-2022 (critic-2 F1 on ab783995): signed credit: -ub 1024 COSTS 0.274 GiB against the estimate's -ub 512, so it adds to the over
            left_over = max(float(fo.get("over_gib") or 0.0) - credit, 0.0) if fo else 99.0
            if fo and round(left_over, 1) <= DENSE_OVER_LOUD_GIB:
                at = "within the room" if left_over <= 0 else f"{left_over:.1f} GiB over"
                if typed:
                    say(f"njae: --ctx {c} would bring this plan within {DENSE_OVER_LOUD_GIB:.1f} GiB of the GPU room ({at}); your --ctx {int(ctx)} is kept (the launcher shortens only its own "
                        f"context); {fail}", err=True)
                    dense_room_cause_line(a, over)
                    return None
                a.dense_ctx_shrunk = (int(ctx), c, left_over)
                PLAN_OVER_MIB[0] = left_over * 1024 if left_over > 0 else None      # critic-2 F2: the spill watch judges the plan that runs, not the one before the shrink
                say(f"njae: context shortened from {int(ctx)} to {c} tokens: the plan was {over:.1f} GiB over the GPU room, past the {DENSE_OVER_LOUD_GIB:.1f} GiB that ran without a crash "
                    f"on our test PC, and {why}; at {c} it is {at}" + (" (the agent window is at least 64000)" if agent else "") +
                    "; --ctx N or --exact keeps a context of yours, closing programs gives more room", err=True)
                return set_cmd_flag(list(cmd), "-c", str(c), ("--ctx-size",))
    except Exception as e:
        say(f"njae: context not shortened ({type(e).__name__}: {e})", err=True)
        return None
    say(f"njae: no context down to {floor}" + (" (the agent's 64000-token window)" if agent else "") + f" brings this plan within {DENSE_OVER_LOUD_GIB:.1f} GiB of the GPU room: "
        f"{fail}", err=True)
    dense_room_cause_line(a, over)
    return None


def dense_gpu_fit_pair(a, model, ctx, machine, with_q4=False, skip_mtp=False, rule=False, swa_full=False, n_seq=4, head=False):
    """LAUNCHER-982: (f16 fit, q8_0 fit) of a model without experts at `ctx` from planner/gguf_plan.py dense_gpu_fit(); None when the layout or the GPU memory is unknown.
    with_q4 (LAUNCHER-1063): the whole ladder (f16, q8_0, K q8_0 / V q4_0, q4_0 fit).
    Constants: with llama-server's own free-memory figure (--vram, or --list-devices on Windows AMD / Intel) compute buffer + context 0.20 GiB and no margin, calibrated on the PC
    (Qwen3.8-27B Q3_K_XL on the 16 GB RX 9070 XT, 14.65 GiB free, 2026-11-08: f16 KV at 32k and q8_0 KV at 64k run all on the GPU at 26.5 / 26.6 tok/s, f16 at 64k spills to 18.9);
    with nvidia-smi / sysfs the CUDA-measured 0.30 GiB + 0.25 GiB margin and the 0.4 GiB reporting gap."""
    free, gap = dense_fit_free(a, machine)
    if free is None:          # critic-2 N1 on 43b774d3: 0.0 free (other programs hold the card) is a reading, not "no reading"
        return None
    try:
        from gguf_plan import dense_gpu_fit
        if a.vram:
            fixed, m = 0.20, (a.gpu_margin if a.gpu_margin is not None else 0.0)
        else:
            fixed, m = None, (a.gpu_margin if a.gpu_margin is not None else 0.25)
        pub = getattr(a, "plan_ub", None) or (int(a.ub) if str(getattr(a, "ub", "")).isdigit() else 512)       # the -ub this dense plan will run with (the user's, else llama.cpp's 512)
        rungs = (("f16", "f16"), ("q8_0", "q8_0"), KV_K8V4, ("q4_0", "q4_0"))
        kvs = (False, True, KV_K8V4, "q4_0")
        spec_kw = {"spec_gib_per_slot": a.ngram_gib_per_slot} if getattr(a, "ngram_gib_per_slot", 0.0) else {}          # DECODE-1612: passed only when the flag is on (older callers and stubs keep their signature)
        # LAUNCHER-1889: the head is the LAST placement step: only the command stage asks (head=True), at the KV type the ladder already picked with the head on the GPU, so the
        # KV ladder, the 128k -ub rule, MTP and the tuner size as before (moving the head never turns a q8_0 KV plan into an f16 one: that trade is not measured)
        fit_kw = dict(spec_kw, head_cpu=True) if head and head_cpu_on(a) else spec_kw          # LAUNCHER-1067: dense_gpu_fit only (measured_need has no such argument; critic 9bea912e F2)
        ms = [measured_need(model, ctx, rung, pub, swa_full, n_seq, **spec_kw) for rung in rungs]      # LAUNCHER-1131: what an earlier load of this exact plan needed
        # LAUNCHER-1889 (was critic 9bea912e N4: --head-cpu sized from the tables): a stored load now says how much head it kept in RAM and measured_need adds it back, so the
        # measured figure is the all-on-GPU need with or without the head rule, and dense_gpu_fit takes the head off it only when the plan does not fit


        def sized(i):
            # LAUNCHER-1487 (critic N1): ONE decision for the plan that runs. The default plan (-np 4, -ub 512 or the user's) is sized first, exactly as dense_spill_stage sizes it; only
            # when that does not fit and the rule would run (rule=True), the -np 1 -ub 256 plan is sized (its own measured record, keyed on -ub 256) and the fit says one_slot.
            f4 = dense_gpu_fit(model, ctx, free, kvs[i], m, gap, fixed, skip_mtp, ms[i], ub=pub, swa_full=swa_full, n_seq=n_seq, **fit_kw)
            if not rule or not f4 or f4["fits"]:
                return f4
            # Opus critic of 8d355ee9 (HIGH): the KV ladder is sized with the memory-saving -ub 256 plan, as before -ub 1024 existed (the KV pick is unchanged). The 128k rule takes -ub 1024
            # only in dense_spill_stage, and only when the plan spills even at -ub 256 (dense_spill_pick_ub): a plan that fits at 256 must not be moved to 1024 (it would spill 0.41 GiB).
            rub = DENSE_SPILL_UB
            f1 = dense_gpu_fit(model, ctx, free, kvs[i], m, gap, fixed, skip_mtp, measured_need(model, ctx, rungs[i], rub, swa_full, 1, **spec_kw), True, dense_spill_ub_saves(rub),
                               ub=rub, swa_full=swa_full, **fit_kw)
            if f1:
                f1["one_slot_measured"] = bool(f1.get("measured"))
                f1["rule_ub"] = rub
            return f1 or f4
        f16, q8 = sized(0), sized(1)
        kq8vq4 = sized(2) if with_q4 else True
        q4 = sized(3) if with_q4 else True
    except Exception:
        return None
    if not (f16 and q8 and kq8vq4 and q4):
        return None
    return (f16, q8, kq8vq4, q4) if with_q4 else (f16, q8)


def kv_quantized(cmd):
    """True when the command stores the KV cache in a quantized type (-ctk / -ctv: q8_0, q4_0 or a mix; LAUNCHER-1063 review: callers compared -ctk with "q8_0" only)."""
    kv = kv_plan_type(cmd, False)
    q = lambda t: t is True or (isinstance(t, str) and t in KV_QUANT)
    return any(q(t) for t in kv) if isinstance(kv, (tuple, list)) else q(kv)       # bf16 / f32 are not quantized (DeepSeek 7ad814bb note 2)


KV_4BIT_COST = ("floor-corrected on Qwen3-30B-A3B MoE, a different model, laptop, one run each: K q8_0 / V q4_0 +0.003 to +0.006 KL, q4_0 / q4_0 +0.022 to +0.040 KL (limit 0.015), same top token up to 5.8 points under f16; "
               "the dense 27B is not measured with a floor")
KV_K8V4 = ("q8_0", "q4_0")          # LAUNCHER-1063: K q8_0 / V q4_0 (laptop, 27B, against f16: top-1 94.6 % between q8/q8 96.5 % and q4/q4 92.9 %: K matters more than V)


KV_QUANT = ("q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl")      # the quantized KV types of llama.cpp (kv_quantized)
KV_ENV = ("LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V")      # llama-server reads these when -ctk / -ctv are not on its command line
KV_ENV_DRAFT = ("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V")      # ... and these when -ctkd / -ctvd are not (llama.cpp common/arg.cpp, pin and master)
KV_FLAGS = (("-ctk", "--cache-type-k"), ("-ctv", "--cache-type-v"))
KV_FLAGS_DRAFT = (("-ctkd", "--cache-type-k-draft", "--spec-draft-type-k"), ("-ctvd", "--cache-type-v-draft", "--spec-draft-type-v"))


def kv_given(cmd, draft=False):
    """(K, V) the KV cache types llama-server gets from this command (-ctk / -ctv) or, for a type the command does not give, from its environment
    (LLAMA_ARG_CACHE_TYPE_K / _V, read per argument as llama-server does); an empty variable counts as not set; None for a type set nowhere (f16).
    The one place every decision and key reads the KV types from (DeepSeek c203654e: the flags alone missed your environment types).
    draft=True: the draft model's types (-ctkd / -ctvd, else LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K / _V; DeepSeek e4692071 note 8)."""
    fk, fv = KV_FLAGS_DRAFT if draft else KV_FLAGS
    k, v = arg_after(cmd, *fk), arg_after(cmd, *fv)
    ek, ev = (os.environ.get(n) or None for n in (KV_ENV_DRAFT if draft else KV_ENV))
    return (k if k is not None else ek), (v if v is not None else ev)


def kv_user_set(extra):
    """True when you chose the KV types yourself (-ctk / -ctv after --, or LLAMA_ARG_CACHE_TYPE_K / _V): your types win over --fast=kv, so the launcher suggests no
    other KV type then (DeepSeek e76491fe note 2: one rule for the MoE and the dense path; your own explicit f16 is a choice too)."""
    return any(x is not None for x in kv_given(extra))


def kv_plan_type(extra, kv_q8=False):
    """The KV type the memory planner sizes: your -ctk / -ctv (after --), else LLAMA_ARG_CACHE_TYPE_K / _V from the environment llama-server inherits (your types too:
    the launcher then adds no -ctk / -ctv of its own, DeepSeek 7ad814bb), else the launcher's own q8_0 flag, else f16. -> False (f16 both), True (q8_0 both), a type name
    (q4_0, q5_1, bf16, f32 ...), or a (K, V) pair (gguf_plan.kv_type_of). A type the planner does not know is sized as f16, with one line (note 3)."""
    k, v = kv_given(extra)                   # your flags, else LLAMA_ARG_CACHE_TYPE_K / _V (yours too: the launcher then adds no -ctk / -ctv of its own)
    if k is None and v is None:
        return bool(kv_q8)
    planner_path()
    from gguf_plan import kv_type_of
    kv, unknown = kv_type_of(k, v)
    for t in unknown:
        say_once(f"kv-unknown-{t}", f"njae: KV cache type {t} is not in the planner's table: its memory is sized as f16 (errs high; the plan may keep fewer layers on the GPU than fit)")
    return kv


KV_LADDER = (("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0"))      # the entries of dense_gpu_fit_pair(..., with_q4=True), largest first


def kv_fit_index(kv_k, kv_v=None, model=None):
    """Which entry of the dense_gpu_fit_pair(..., with_q4=True) ladder (KV_LADDER: f16, q8_0/q8_0, K q8_0 / V q4_0, q4_0/q4_0) sizes these KV types: the entry itself, else
    the smallest entry that is NOT smaller (bytes per K + V value, gguf_plan.KV_ELEM_BY_NAME; an unknown type counts as f16), so a fit is never judged on a smaller cache.
    None when every entry is smaller (f32): the fit is unknown then. A type not given is llama.cpp's f16, for V as for K (DeepSeek e4692071 note 2: -ctk q4_0 alone counted
    as q4_0 / q4_0 and was sized too small). model: the bytes are the model's own KV cache (gguf_plan.kv_bytes: its K and V widths, which differ on MLA and some
    other layouts; Codex aa551d2b note 2), else bytes per K + V value."""
    kv = (kv_k or "f16", kv_v or "f16")
    if kv in KV_LADDER:
        return KV_LADDER.index(kv)
    planner_path()
    import gguf_plan as gp_
    size = {p: sum(gp_.KV_ELEM_BY_NAME.get(t, 2.0) for t in p) for p in KV_LADDER + (kv,)}
    if model:
        try:
            real = {p: gp_.kv_bytes(model, 65536, gp_.kv_type_of(*p)[0]) for p in size}
            if all(real.values()):          # a layout kv_bytes does not model (None): bytes per value, as before
                size = real
        except Exception:
            pass
    b = size.__getitem__
    fits = [i for i, e in enumerate(KV_LADDER) if b(e) >= b(kv)]
    return max(fits, key=lambda i: -b(KV_LADDER[i])) if fits else None


def kv_fit_entry(pair, kv_k, kv_v=None, model=None):
    """The ladder entry of dense_gpu_fit_pair for these KV types (kv_fit_index, with the model's K / V widths; a shorter ladder takes its last entry, which is larger); None when unknown."""
    i = kv_fit_index(kv_k, kv_v, model)
    return pair[min(i, len(pair) - 1)] if pair and i is not None else None


LAUNCHER_CACHE = [False]       # set by gpu_cache_stage when the LAUNCHER (--gpu-cache auto / MIB) added --moe-cache-mib; a user's own `-- --moe-cache-mib` leaves it False


LAZY_AUTO_MIN = 4 * 2**30       # llama.cpp b13565 lazy_read::add: in --lazy-mode auto a TENSOR_READ_LAZY tensor above 4 GiB is read on demand (never prefetched, never MAP_POPULATE)


def lazy_table_bytes(model):
    """LAUNCHER-1010: bytes of the per-layer token-embedding tables (per_layer_token_embd: Flash-Next's 28.8 GB n-gram table, Gemma 4's PLE) that llama.cpp reads
    lazily in its default --lazy-mode auto (each tensor above LAZY_AUTO_MIN); 0 when there is none or the header cannot be read."""
    try:
        planner_path()
        import gguf_plan as gp_
        return sum(sz for p in gp_.shards(model) for name, sz in gp_.read_tensors(p) if "per_layer_token_embd" in name and sz > LAZY_AUTO_MIN)
    except Exception:
        return 0


def lazy_table_plan(table, load_mode, by_rule, igpu, lazy_user):
    """LAUNCHER-1010 (pure): what keeps a big sparse table (table bytes) out of RAM at start. llama.cpp b13565 maps it lazily and leaves it out of the whole-file
    prefetch (patch 0097 or not: madvise WILLNEED / PrefetchVirtualMemory cover only the other ranges, MAP_POPULATE is skipped, the table gets MADV_RANDOM),
    UNLESS lazy reads are off: --lazy-mode off, or a load without mmap (none, mlock; or auto, which drops mmap) on a machine whose GPU has no mmap support (an
    integrated GPU: Vulkan and CUDA report it), when the whole table is read into RAM. Returns (the --load-mode to use instead or None, the start line or None)."""
    if not table:
        return None, None
    gb = f"{table / 1e9:.1f} GB"
    if str(lazy_user or "").lower() == "off":
        return None, (f"njae: note: --lazy-mode off: the model's {gb} per-layer embedding table is read into RAM at start (llama.cpp's default, auto, reads "
                      "its rows from the file when a token needs them)")
    no_mmap = str(load_mode or "auto").lower() in ("none", "mlock", "auto")
    if no_mmap and igpu:
        if by_rule:
            return "mmap", (f"njae: --load-mode mmap kept: without mmap, llama.cpp turns its lazy reads off on an integrated GPU and would read the model's {gb} "
                            "per-layer embedding table into RAM at start")
        return None, (f"njae: note: --load-mode {load_mode or 'auto'} on an integrated GPU: llama.cpp turns its lazy reads off, so the model's {gb} per-layer "
                      "embedding table is read into RAM at start; --load-mode mmap keeps it in the file")
    return None, f"njae: the model's {gb} per-layer embedding table stays in the file: llama.cpp reads its rows when a token needs them (lazy, not prefetched at start)"


def lazy_table_stage(cmd, extra, model, machine, ls, by_rule):
    """LAUNCHER-1010, after the load-mode rules: one line for a model with a big lazy table, and the launcher's own --load-mode none undone where it would read the
    whole table into RAM. Nothing for any other model (no extra probe, no line)."""
    table = lazy_table_bytes(model)
    if not table:
        return
    user_lm = arg_after(extra, "--load-mode", "-lm")
    mode = user_lm or (cmd[cmd.index("--load-mode") + 1] if "--load-mode" in cmd else None)
    igpu = False
    if str(mode or "auto").lower() in ("none", "mlock", "auto"):
        try:
            listing = machine.list_devices(ls) or ""
            devs = re.findall(r"^\s+((?:CUDA|Vulkan|ROCm|HIP|SYCL)\d*): (.+?) \(", listing, re.M)
            dev = arg_after(extra, "--device", "-dev")
            used = [d for d in devs if not dev or d[0] in str(dev).split(",")]
            igpu = bool(used) and any(is_igpu_name(d[1].strip()) for d in used) and str(dev or "").lower() != "none"
        except Exception:
            igpu = False
    new, line = lazy_table_plan(table, mode, by_rule and not user_lm, igpu, arg_after(extra, "--lazy-mode", "-lzm"))
    if new and "--load-mode" in cmd:
        cmd[cmd.index("--load-mode") + 1] = new
        LOAD_NONE_BY_RULE[0] = False
    if line:
        say(line)


def load_mode_cache_none(a, cmd, extra, machine, model, cram, gpu_cache=True):
    """CACHE-1187 / LAUNCHER-1188: when the launcher itself turns on llama.cpp's GPU expert cache (--gpu-cache auto / MIB, stock engine) for a MoE model that fits the RAM the
    server may use, the load is `--load-mode none` instead of mmap. Measured once (laptop 4060, 35B IQ3_XXS, b12207, single request at 8k and 60k, stock cache 3000 with and without it,
    2 runs with it, 1 without): prompt +14-20 %, decode +8-11 %; llama.cpp itself warns that mmap is slow with CPU-side experts. `none` copies the whole file into private RAM, so only when the
    file plus the prompt cache (`cram` MiB) plus the reserve fit the server's RAM; the reserve is the one load_mode_low_ram uses (the larger of 4 GiB and what the machine keeps free).
    Not for --exact / --stock, -ot, a load flag of your own, or a cache flag you passed yourself after --. Returns the plain note, or None."""
    if a.exact or a.stock or ("-ot" in cmd or "--override-tensor" in cmd) or any(x in ("--load-mode", "-lm", "--mmap", "--no-mmap", "--mlock") or x.startswith(("--load-mode=", "-lm=")) for x in extra):
        return None
    try:
        size = model_file_bytes(model, strict=True)
        avail = machine.mem_for_server(a.ram)
        total, cap = machine.mem_total(), machine.mem_cap()
    except (OSError, TypeError):
        return None
    if not size or not avail:
        return None
    margin = max(LOAD_MODE_RAM_MARGIN_GIB, (total - cap) / 2**30 if total and cap and total > cap else 0.0)
    need = size / 2**30 + cram_gib(cram, 0.0) + margin
    if need > avail / 2**30:
        return None
    if not gpu_cache:      # LAUNCHER-1691: the stock-path default (our test PC, b13565, Qwen3.6-35B-A3B UD-IQ3_XXS at 64k, 4 expert layers on the CPU, n=2, forecast)
        return (f"load: --load-mode none (default on the stock path with CPU-side experts): the {size / 2**30:.1f} GiB model fits the {avail / 2**30:.1f} GiB of RAM this server may use "
                f"(with the prompt cache and a {margin:.1f} GiB reserve). On our test PC (two runs per arm, drafting off, a forecast) it held 3.3 GiB in RAM instead of 13.8, the server was "
                "ready in 14 s instead of 32, decode was within the run-to-run spread, and its private memory peak was 1.3 GiB higher (16.4 instead of 15.1); "
                "--load-mode mmap after -- or --exact keeps mmap")
    return (f"GPU expert cache: the {size / 2**30:.1f} GiB model fits the {avail / 2**30:.1f} GiB of RAM this server may use (with the prompt cache and a {margin:.1f} GiB reserve): "
            "--load-mode none (llama.cpp warns that mmap is slow with CPU-side experts; --exact or --load-mode after -- keeps mmap)")


def load_mode_fit_none(a, cmd, extra, machine, ctx, pair, kv_name, kv_v=None):
    """LAUNCHER-1068: Windows, a dense model that fits fully on the GPU (the LAUNCHER-982 estimate, not --fit spilling, no -ot) loads with `--load-mode none`: the default mmap load
    spiked used RAM by ~12 GB for Qwen3.8-27B on the PC (2026-11-10), `--load-mode none` added 2-6 GB and was ready in under a minute. Returns the plain note, or None (mmap stays):
    Linux, --exact / --stock, a layout that spills to RAM (mmap keeps those weights file-backed), an unknown fit, or a load flag of your own (--load-mode / -lm / --mmap / --no-mmap / --mlock)."""
    if not machine.windows or a.exact or a.stock or not pair or ("-ot" in cmd or "--override-tensor" in cmd) or arg_after(cmd, "-ngl", "--n-gpu-layers") == "0":
        return None
    if any(x in ("--load-mode", "-lm", "--mmap", "--no-mmap", "--mlock") or x.startswith(("--load-mode=", "-lm=")) for x in extra):
        return None
    r = kv_fit_entry(pair, kv_name, kv_v, a.model)          # LAUNCHER-1063: each ladder type is sized as itself, any other as the nearest entry that is not smaller (unknown: mmap stays)
    if not r or not r["fits"]:
        return None
    return "the model fits fully on the GPU: --load-mode none (no memory-mapped copy of the file in RAM while loading; seen on one PC run, no published record yet; --exact or --load-mode after -- keeps llama.cpp's default)"


LOAD_MODE_RAM_MARGIN_GIB = 4.0
LOAD_MODE_SMALL_SPILL_GIB = 3.0      # the part of a dense model that stays in RAM (planner) up to which the GPU takes "almost all" of it


def mmap_working_set_short(size_gib, avail_gib, cram_gib, margin_gib):
    """True when a memory-mapped load leaves less than the reserve: the whole file (every page it reads, also the part that stays in RAM) enters the working set, plus the prompt cache
    (`--cache-ram`), against the RAM available to the server. Pure; GiB in, bool out."""
    return avail_gib - size_gib - cram_gib < margin_gib


LLAMA_PROMPT_CACHE_GIB = 8.0      # llama-server's own --cache-ram default (and what -1, "no limit", is counted as: a floor, the real use can be larger)


def cram_gib(v, absent=LLAMA_PROMPT_CACHE_GIB):
    """GiB of host RAM a --cache-ram value lets llama-server's prompt cache take (one parser for load_mode_low_ram and load_mode_cache_none): "0" is off (0), "-1" is no limit (counted as
    llama's own default of 8 GiB: unknown / large), digits are MiB, a missing flag is `absent` (llama's default of 8 GiB unless the caller knows better; anything else unreadable counts as `absent`)."""
    if v is None:
        return absent
    v = str(v).strip()
    if v == "-1":
        return LLAMA_PROMPT_CACHE_GIB
    if v.isdigit():
        return int(v) / 1024
    return absent


def prompt_cache_gib(extra):
    """GiB of host RAM llama-server's prompt cache may take, read from the --cache-ram in the command (command_stage has put the launcher's own value there by then: 2048 MiB, 0 below 16 GB
    of memory, NJAE_PROMPT_CACHE_MIB, cut to the free commit): 0 = off, -1 = unknown / large (8 GiB), no flag = llama's own default (8 GiB)."""
    return cram_gib(arg_after(extra, "--cache-ram", "-cram"))


MMAP_SPIKE_ENV = "MOE_CACHE_MMAP_SPIKE"


def mmap_spike_on():
    """The whole-file working-set rule of load_mode_low_ram is OFF unless NJAE_MMAP_SPIKE=1 (owner R1: a default change; not measured at a 5-9 GiB spill, where `none` puts the spill
    into pinned Vulkan host memory)."""
    return os.environ.get(MMAP_SPIKE_ENV, "") == "1"


def model_file_bytes(model, strict=False):
    """Bytes of the whole model: every shard of a split GGUF, else the file. strict (audit 2026-12-06, critic): a split model with a missing shard, or a shard that cannot be read,
    raises OSError instead of falling back to the first file's size (a rule that decides by the size must not decide on an undercount)."""
    try:
        planner_path()
        import gguf_plan
        # LAUNCHER-2023 N3 (critic dc7af1db): strict takes gguf_plan.shards, the one bounded list (exactly parts 1..N at the name's index width, checked to be
        # files; a count past MAX_SHARDS or 0, a part number outside 1..N, or a missing part raises SplitModelError, an OSError). Its own :05d names refused an
        # unpadded set (m-1-of-3.gguf) the planner accepts. Not strict: the parts that are there (shards_found), the old fallback for the other callers.
        paths = gguf_plan.shards(model) if strict else gguf_plan.shards_found(model)
        if strict and not (paths and all(os.path.isfile(p) for p in paths)):
            raise OSError("not every shard is a file")       # LAUNCHER-1431: a folder with a shard's name has a size too
        return sum(os.path.getsize(p) for p in paths)
    except Exception as e:
        if strict:
            raise OSError(f"cannot size every shard of {os.path.basename(model)} ({e})") from e
        return os.path.getsize(model)


def load_mode_low_ram(a, cmd, extra, machine, model, spill_gib=None):
    """LAUNCHER-1133 follow-up (critic 2026-11-12: bounded, margin from the cap): a dense model that does NOT fit fully on the GPU keeps mmap (the weights that stay in RAM are file-backed and
    can be evicted), unless the mmap load itself would eat the RAM the server may use: chain's real load of f5af74c (27B UD-Q3_K_XL, 64k, q4_0, mmap) read ~9-12 GB of mapped file pages into
    the working set and tripped the 26 GB guard; 29520bb used `--load-mode none` for the same model. Then `--load-mode none` (the GPU takes the weights as they are read), but ONLY when
      - the file is at least as big as the RAM the server may use minus the reserve (mmap would fill it), and
      - the part that stays in RAM (spill_gib, the planner's over-GiB of the chosen KV rung) plus the reserve still fits in that RAM (none copies it into private memory: commit and used RAM
        go up by that part; a 40 GiB file with 14 GiB available stays mmap).
    The reserve is the larger of 4 GiB and what the machine keeps free (physical RAM minus mem_cap(): max(4 GiB, 12.5 %)). Same exceptions as load_mode_fit_none (Linux, --exact / --stock, -ot,
    CPU-only, a load flag of your own). Unknown spill -> mmap stays. Returns the plain note, or None."""
    if not machine.windows or a.exact or a.stock or ("-ot" in cmd or "--override-tensor" in cmd) or arg_after(cmd, "-ngl", "--n-gpu-layers") == "0" or spill_gib is None:
        return None
    if any(x in ("--load-mode", "-lm", "--mmap", "--no-mmap", "--mlock") or x.startswith(("--load-mode=", "-lm=")) for x in extra):
        return None
    try:
        size = model_file_bytes(model)
        avail = machine.mem_for_server(a.ram)
        total, cap = machine.mem_total(), machine.mem_cap()
    except (OSError, TypeError):
        return None
    if not size or not avail:
        return None
    margin = max(LOAD_MODE_RAM_MARGIN_GIB, (total - cap) / 2**30 if total and cap and total > cap else 0.0)
    # chain's real load of 28b80a9 (27B, 64k, q4_0, plan "0.7 GiB over", 19 GB available, apps open): mmap staged ~11.5 GB through RAM, available fell 16.0 -> 4.4 GB in 3 s and the RAM guard
    # stopped it; `--load-mode none` on the same plan peaks at 3.8 GB. When the GPU takes almost all of the model (the planner's spill is small), mmap only adds that staging spike.
    if spill_gib <= min(LOAD_MODE_SMALL_SPILL_GIB, 0.25 * size / 2**30):
        return (f"the GPU takes almost all of the {size / 2**30:.1f} GiB model (about {spill_gib:.1f} GiB stays in RAM): --load-mode none (a memory-mapped load would stage the file "
                "through RAM first, measured once as ~11.5 GB at once for the 27B; the part that stays in RAM is the planner's estimate; --exact or --load-mode after -- keeps llama.cpp's default)")
    # critic L3: the mmap load stages what goes to the GPU (file minus the part that stays in RAM) through RAM at once; mmap stays only when that, the reserve and a second reserve for the
    # desktop's own growth fit in the RAM available to the server; and `none` copies the part that stays in RAM, which has to fit too (a 40 GiB file with 14 GiB available stays mmap).
    stage = size / 2**30 - spill_gib
    if spill_gib + margin > avail / 2**30:
        return None                                                    # `none` would copy the part that stays in RAM, and that does not fit either
    cram = prompt_cache_gib(extra)
    # critic fix 8: the whole-file rule reads the RAM available now (not clipped at mem_cap(), which already holds the reserve) and the size of every shard
    avail_now = machine.mem_for_server(a.ram) if a.ram else (getattr(machine, "mem_available", lambda: None)() or avail)
    ws_short = mmap_spike_on() and mmap_working_set_short(size / 2**30, avail_now / 2**30, cram, margin)
    if avail / 2**30 >= stage + 2 * margin and not ws_short:
        return None
    if ws_short and avail / 2**30 >= stage + 2 * margin:
        return (f"the memory-mapped load would put the whole {size / 2**30:.1f} GiB file into the working set (file-backed pages, also the part that stays in RAM) and, with the "
                f"{cram:.1f} GiB prompt cache, leave under the {margin:.1f} GiB the machine keeps free ({avail_now / 2**30:.1f} GiB available now): --load-mode none (switched on by "
                f"{njae_env.canonical_name(MMAP_SPIKE_ENV)}=1; not measured at this size; --exact or --load-mode after -- keeps llama.cpp's default)")
    return (f"the model file is {size / 2**30:.1f} GiB, {avail / 2**30:.1f} GiB of RAM is available to the server and a memory-mapped load would stage about {stage:.1f} GiB of it through RAM "
            f"(plus {margin:.1f} GiB the machine keeps free, twice); about {spill_gib:.1f} GiB stays in RAM: --load-mode none (the weights are read into memory as the GPU takes them; "
            "--exact or --load-mode after -- keeps llama.cpp's default)")


def gpu_fit_words(r, kv_name):
    """The numbers behind a fit estimate, plain: model + KV + compute (+ margin) = need of free."""
    return (f"model {r['model_gib']:.1f} + {kv_name} KV {r['kv_gib']:.1f} + compute {r['fixed_gib']:.1f}" + (f" + margin {r['margin_gib']:.2f}" if r['margin_gib'] else "")
            + f" = {r['need_gib']:.1f} GiB of {r['free_gib']:.1f} GiB free" + (" (sized with -np 1 -ub " + str(r.get("rule_ub") or DENSE_SPILL_UB) + ", what the 128k rule runs" + ("; the earlier load's slot count is not adjusted" if r.get("one_slot_measured") else "") + ")" if r.get("one_slot") else ""))


LOAD_NONE_BY_RULE = [False]   # set by command_stage when the launcher itself chose --load-mode none (fits-fully, small spill, low RAM): the commit check must not turn it back into mmap
EXPECT_CPU_WORK = [False]     # set by command_stage: the plan itself puts work on the CPU (the log scan then stays quiet)
# DENSE-PLACE (R22, minmax-research-1 12-15): set by command_stage for a dense model placed by llama.cpp's --fit. Such a plan has no load recorder (it places no experts), so
# llama-server stayed at verbosity 3, where it prints neither 'offloaded N/M layers' nor its buffer sizes (PC record rel27b_20261206: none in 135 lines): the
# LAUNCHER-983 'only N of M layers are on the GPU' warning could never fire and the layer split --fit chose was never shown or recorded (TEST-1245).
DENSE_PLACEMENT_WATCH = [False]
CPU_ATTN_RE = re.compile(r"layer\s+(\d+) is assigned to device (\S+) but Flash Attention over K/V rows is assigned to device CPU")
OFFLOADED_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")


def cpu_placement_note(line, cpu_run=False):
    """LAUNCHER-983: (key, warning) for a llama-server log line that says work was placed on the CPU although a GPU is used, else None. cpu_run: the launcher itself asked for the
    CPU (--cpu-only / --device none / -ngl 0), so 'offloaded 0/N' is expected."""
    text = line.decode(errors="replace") if isinstance(line, bytes) else line
    m = CPU_ATTN_RE.search(text)
    if m:
        # LAUNCHER-1222 (3): llama.cpp prints this line for two causes it does not tell apart ("usually due to missing support"): the GPU backend cannot run this model's
        # attention with these settings (it then turns flash attention off; Granite 1B on the PC's Vulkan decoded 530 tok/s after it), or the KV cache did not fit
        return ("attn", f"njae: WARNING: llama-server runs the attention over the KV cache of layer {m.group(1)} (weights on {m.group(2)}) on the CPU. Either the GPU backend "
                        "does not support this model's attention with these settings (llama.cpp then turns flash attention off; often harmless, e.g. on a small model), or the KV "
                        "cache did not fit in GPU memory next to the model, and then decode is much slower (seen on our test PC, Qwen3.8-27B at 64k). "
                        "If the decode speed looks fine, nothing to do; if it is slow, a smaller --ctx or an 8-bit KV cache keeps it on the GPU")
    m = OFFLOADED_RE.search(text)
    if m and not cpu_run and int(m.group(1)) < int(m.group(2)):
        return ("offload", f"njae: WARNING: only {m.group(1)} of {m.group(2)} layers are on the GPU: the rest run on the CPU and decode will be slower. "
                           "Free GPU memory, use a smaller --ctx or an 8-bit KV cache")
    return None


IGPU_NAME_RE = re.compile(r"(Radeon(?:\(TM\))? Graphics|Radeon\s+\d{3}M|Radeon\s+80[56]0S|UHD Graphics|Iris|Intel\(R\) Graphics|Graphics(?: \(.*\))?$)", re.I)
ARC_NAME_RE = re.compile(r"\bArc(?:\(TM\))?\s+(?:Pro\s+)?[AB]\d{2,3}", re.I)       # a discrete card: Arc A770, Arc B580, Arc Pro A60; `Intel(R) Arc(TM) Graphics` (Core Ultra) stays integrated


def fa_value(extra):
    """Your own flash-attention setting after `--` (the last one wins, as in llama.cpp): the lower-cased value of -fa / --flash-attn[=V], "off" for --no-flash-attn, None when you gave none
    (the launcher's own command then has `-fa on`)."""
    v = None
    ex = [str(x) for x in (extra or [])]
    for i, x in enumerate(ex):
        k, eq, val = x.partition("=")
        if k == "--no-flash-attn":
            v = "off"
        elif k in ("-fa", "--flash-attn"):
            v = (val if eq else (ex[i + 1] if i + 1 < len(ex) else "")).strip().lower()
    return v


def fa_key(args, default):
    """LAUNCHER-1521: flash attention as the load record names it: "on" / "off" / the other value given (auto). default: what no -fa in args means (the launcher's own command
    has -fa on: "on" for a plan's `extra`; llama.cpp's own default for a finished command: "auto")."""
    v = fa_value(args)
    if v is None:
        return default
    if v == "" or v.startswith("-"):
        return "on"          # LAUNCHER-1521 L2: a bare -fa (nothing after it, or the next flag) is an ERROR in llama.cpp b12969 (arg.cpp:1746-1760; warned at start); "on" is only the record's label
    return "on" if v in ("on", "1", "true", "enabled") else "off" if v in ("off", "0", "false", "disabled") else v


def fa_on_in(extra):
    """The stock rows were measured with flash attention on: yes when you gave no -fa (the launcher's own is `-fa on`) or the last one is on; off or auto is not."""
    v = fa_value(extra)
    return v is None or v in ("on", "1", "true", "enabled")


GPU_PIN_FLAGS = ("--rpc", "--device", "-dev", "-ts", "--tensor-split", "-sm", "--split-mode", "--main-gpu", "-mg")
GPU_PIN_ENV = ("LLAMA_ARG_RPC", "LLAMA_ARG_DEVICE", "LLAMA_ARG_TENSOR_SPLIT", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_MAIN_GPU")


def gpu_pinned(extra):
    """LAUNCHER-1519 (critic 5d329e56): the user chose the GPU(s) the server uses, with a flag or with llama.cpp's own environment variable (LLAMA_ARG_DEVICE=none included)."""
    if any(x in GPU_PIN_FLAGS or x.startswith(("--device=", "--tensor-split=", "--split-mode=", "--main-gpu=")) for x in (extra or [])):
        return True
    return any(os.environ.get(k) not in (None, "") for k in GPU_PIN_ENV)


def is_igpu_name(name):
    """Audit 2026-12-06 row 6: integrated by name. Mesa/RADV names a Ryzen iGPU `AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)` (no `(TM)`, a codename after it: a card is
    `AMD Radeon RX 9070 XT (RADV GFX1201)`), and a discrete Intel Arc is `Intel(R) Arc(TM) A770 Graphics`, which the trailing `Graphics` would flag: an Arc with a model letter+number is a card (the Core Ultra iGPU is plain `Intel(R) Arc(TM) Graphics`)."""
    return not ARC_NAME_RE.search(name) and bool(IGPU_NAME_RE.search(name))


def auto_gpu_device(extra, listing, cpu_only=False, multi_gpu=False):
    """LAUNCHER-983 (owner's choice 2026-11-09): the --device value that leaves integrated GPUs out when the listing has at least one integrated GPU (by name: 'Radeon(TM) Graphics',
    'UHD Graphics', 'Iris') AND at least one card that is not: (ids joined by commas, names, all listed ids). The plan, the control page and now the server use the same cards; two real
    cards still split as llama.cpp does by default. None when there is nothing to leave out, an integrated GPU is the only kind (used as before), the user chose (--device / -dev / -ts /
    -sm / --main-gpu), or the CPU / the multi-GPU prototype is wanted."""
    if cpu_only or multi_gpu or not listing:
        return None
    if gpu_pinned(extra):
        return None
    devs = re.findall(r"^\s+((?:CUDA|Vulkan|ROCm|HIP|SYCL)\d*): (.+?) \((\d+) MiB, (\d+) MiB free\)", listing, re.M)
    igpu = [d for d in devs if is_igpu_name(d[1].strip())]
    real = [d for d in devs if not is_igpu_name(d[1].strip())]
    if not igpu or not real:
        return None
    return ",".join(d[0] for d in real), ", ".join(d[1].strip() for d in real), [d[0] for d in devs]


VK_DEV_RE = r"^\s+(Vulkan\d+): (.+?) \((\d+) MiB, (\d+) MiB free\)"


def user_device_igpu_note(extra, listing):
    """LAUNCHER-1679 (n1224kvonly, PC 12-24): your own --device names an integrated GPU while a discrete card is listed. -> the line, or None. A pin copied from an earlier
    command of ours can do this: with the hand-over on, llama.cpp sees only the picked card (GGML_VK_VISIBLE_DEVICES), which is then Vulkan0; without that filter Vulkan0 is
    the first raw device, on that PC the integrated GPU. The server then ran on the iGPU (its memory is system RAM: 13 GB private, the RAM guard stopped every run), while
    the plan was sized for the discrete card. Your choice stays (it is yours); the line says which card it is."""
    if not listing:
        return None
    want = None
    ex = list(extra or [])
    for i, x in enumerate(ex):
        if x in ("--device", "-dev") and i + 1 < len(ex):
            want = ex[i + 1]
        elif x.startswith("--device="):
            want = x.split("=", 1)[1]
    if not want:
        return None
    devs = re.findall(r"^\s+((?:CUDA|Vulkan|ROCm|HIP|SYCL)\d*): (.+?) \((\d+) MiB, (\d+) MiB free\)", listing, re.M)
    names = {d[0]: d[1].strip() for d in devs}
    real = [d for d in devs if not is_igpu_name(d[1].strip())]
    chosen = [w.strip() for w in want.split(",") if w.strip()]
    ig = [w for w in chosen if w in names and is_igpu_name(names[w])]
    if not ig or not real:
        return None
    return (f"njae: WARNING: your --device {want} names {', '.join(f'{w} ({names[w]})' for w in ig)}, an integrated GPU: it shares system RAM and is far slower; "
            f"the discrete card here is {', '.join(f'{d[0]} ({d[1].strip()})' for d in real)}. The memory plan is sized for the discrete card. A device number copied "
            "from an earlier command of ours can point elsewhere: with the hand-over on, our command shows llama.cpp the picked card alone, which is then Vulkan0. "
            f"Leave --device out to let the launcher pick, or name {real[0][0]}")


def _handover_on(v):
    """patch 0099 reads GGML_SCHED_HANDOVER with atoi: optional leading white space, an optional sign, then the decimal digits; the rest of the text is ignored ("2debug" is 2, "0_2" is 0,
    "x" is 0). 1 = on, 2 and more = on with debug lines (the PC pairs ran 2). LAUNCHER-1501 pinned only the exact text "1"; Codex e2e23c66: same prefix rule as the patch."""
    m = re.match(r"[ \t\n\v\f\r]*([+-]?[0-9]+)", str(v or ""))      # C isspace / isdigit: ASCII only (Codex 1b6a5302: Python's \d took a full-width "２" that atoi reads as 0)
    return bool(m) and int(m.group(1)) >= 1


HANDOVER_USER_ENV_WHY = "your own GGML_SCHED_HANDOVER / GGML_VK_VISIBLE_DEVICES decides"   # ENGINE-2052: handover_scope_why's reason; handover_stage says "on" instead when yours turns it on


def handover_user_on_said(a, user_argv):
    """ENGINE-2052: when the user's own GGML_SCHED_HANDOVER has the hand-over ON, says so (never "off") and whether the launcher hid a device itself (critic 978be53d F1);
    the plan file's reason carries the same text (F2). Returns False when theirs is unset or off."""
    user_ho = (os.environ.get("GGML_SCHED_HANDOVER") or "").strip()
    if not (user_ho and _handover_on(user_ho)):
        return False
    if (os.environ.get("GGML_VK_VISIBLE_DEVICES") or "").strip() or arg_after(user_argv, "--device", "-dev"):
        devs = ("the launcher leaves it and the devices as you set them (your own GGML_VK_VISIBLE_DEVICES or --device); when llama.cpp runs on a Vulkan device "
                "other than Vulkan0 (the first one, which holds all of Vulkan's pinned memory unless both import it) it can keep the normal path on every graph (it did on our test PC, an RX 9070 XT behind its integrated GPU): "
                "see the plugin's start line and the hand-over summary")
    elif getattr(a, "vk_visible", None):
        devs = f"the launcher leaves it as you set it and shows llama.cpp only the picked card (GGML_VK_VISIBLE_DEVICES={a.vk_visible}, the line above)"
    else:
        devs = ("the launcher leaves it as you set it; it found no other Vulkan device to hide, or could not read the device order: "
                "see the plugin's start line and the hand-over summary for whether it engaged")
    a.handover_why = f"on by your own GGML_SCHED_HANDOVER={user_ho}; " + devs
    say(f"njae: hand-over: {a.handover_why}", err=True)
    return True


VK_RAW_MAX_AGE_S = 7 * 86400


def _vk_raw_key(ls, listed):
    try:
        st = os.stat(ls)
        return json.dumps([os.path.basename(ls), st.st_size, st.st_mtime_ns, sorted(listed.items())])
    except OSError:
        return None


def vk_raw_disk_get(ls, listed):
    """L5 / F12 (critic-opus-25): the raw Vulkan device order of this server file with this listing, stored by an earlier launch (a verified-complete probe only), or None."""
    k = _vk_raw_key(ls, listed)
    if not k:
        return None
    try:
        with open(os.path.join(CACHE_DIR, "vk-raw-order.json"), encoding="utf-8") as f:
            d = json.load(f)
        e = d.get(k)
        if isinstance(e, dict) and time.time() - float(e.get("at", 0)) < VK_RAW_MAX_AGE_S and isinstance(e.get("raw"), list) and e["raw"]:
            return [(str(n), int(m)) for n, m in e["raw"]]
    except (OSError, ValueError, TypeError):
        pass
    return None


def vk_raw_hit_ok(ls, ids, listed, raw, machine):
    """T1 (critic-opus-25 round 5): a stored raw order is used only after ONE listing with the stored pick: llama-server must list exactly the picked cards (names and MiB, in
    the picked order). Anything else (an error, another card, a missing one) = not trusted, the order is probed in full (the Codex 12-15 fix: a changed raw order behind an identical filtered listing)."""
    try:
        idx = []
        for x in ids:
            hits = [i for i, d in enumerate(raw) if d == listed[x]]
            if len(hits) != 1:
                return False
            idx.append(hits[0])
        rc, text = machine.list_devices_env(ls, {"GGML_VK_VISIBLE_DEVICES": ",".join(str(i) for i in idx)})
        found = [(d[1].strip(), int(d[2])) for d in re.findall(VK_DEV_RE, text or "", re.M)]
        return rc == 0 and found == [listed[x] for x in ids]
    except Exception:
        return False


def vk_raw_disk_put(ls, listed, raw):
    k = _vk_raw_key(ls, listed)
    if not k:
        return
    try:
        p = os.path.join(CACHE_DIR, "vk-raw-order.json")
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = {}

        def _fresh(v):
            try:
                return isinstance(v, dict) and time.time() - float(v.get("at", 0)) < VK_RAW_MAX_AGE_S
            except (TypeError, ValueError):
                return False                       # T3: one bad "at" value is dropped, it does not block the save
        d = {x: v for x, v in d.items() if _fresh(v)}
        d[k] = {"at": time.time(), "raw": [list(r) for r in raw]}
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = p + f".{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(tmp, p)
    except (OSError, TypeError, ValueError):
        pass


def vk_visible_pin(ag, listing, ls, machine, environ=None, exact=False, max_raw=16, force=False):
    """LAUNCHER-1501 (CACHE-1421 P2, PC 12-13): auto_gpu_device leaves the integrated GPU out with --device, but llama.cpp still sees every Vulkan device, and the
    hand-over (patch 0099, GGML_SCHED_HANDOVER=1) then refuses every graph at its check 12 (PC n1213ho7: RX 9070 XT + iGPU, never engaged; with only the 9070
    visible it engaged, n1213ho5). So, ONLY while the hand-over is on (the measured scope, R19; stock and plugin speed without it were not measured with the pin)
    and not under --exact, the picked Vulkan card(s) become the only ones llama.cpp sees.
    GGML_VK_VISIBLE_DEVICES takes Vulkan's RAW device order (vkEnumeratePhysicalDevices), while the VulkanN of --list-devices skips CPU / software devices
    (lavapipe) and merges a GPU seen through two drivers (critic of 0194c389, ggml-vulkan.cpp env path vs default path). The raw order is read by listing the
    devices with GGML_VK_VISIBLE_DEVICES=0..M (M grows until llama.cpp refuses the index), and each picked card is matched by name AND total MiB to exactly one
    raw device. Returns (value, --device value, None) or (None, None, why) or None when nothing applies (hand-over off, --exact, your own variable, no Vulkan pick)."""
    env = os.environ if environ is None else environ
    if not ag or exact or not (force or _handover_on(env.get("GGML_SCHED_HANDOVER"))) or (env.get("GGML_VK_VISIBLE_DEVICES") or "").strip():
        return None       # force: the launcher's own hand-over default (phase A, a probe only: nothing is set here; handover_stage applies it once the final command is known)
    ids = [x.strip() for x in ag[0].split(",")]
    if not all(re.fullmatch(r"Vulkan\d+", x) for x in ids):
        return None
    listed = {d[0]: (d[1].strip(), int(d[2])) for d in re.findall(VK_DEV_RE, listing or "", re.M)}
    if not all(x in listed for x in ids):
        return None, None, "the picked card is not in the device listing"
    # low B (critic round 2): the raw order is probed once per launch (memoized 60 s like the device listing, keyed by server and listing). The probe
    # ends with one refused index: that is how the end of the raw list is found, since a device after the listed ones (a second driver's copy of the
    # same GPU) would otherwise be missed and the pin could pick the wrong copy.
    # T1 (round 5): a stored order from an earlier launch (disk, 7 days) is only used after one listing with its stored pick lists exactly the picked cards (vk_raw_hit_ok), else it is probed in full.
    # Codex critic 12-15 (24d0b2bf) fix 1: the memo lives on the machine object (one launch, not the process: a changed raw order behind an identical filtered listing is
    # re-probed by the next launch) and only a VERIFIED-COMPLETE enumeration is kept: the refused index must be refused again on a second probe, so a transient failure,
    # an exception or the max_raw limit never caches a partial list that could hide a duplicate device.
    memo = getattr(machine, "_vk_raw_cache", None)
    if memo is None:
        memo = {}
        try:
            machine._vk_raw_cache = memo
        except Exception:
            pass
    key = (ls, tuple(sorted(listed.items())))
    raw = memo.get(key)
    if raw is None:
        raw = vk_raw_disk_get(ls, listed)          # L5 / F12 (critic-opus-25): a verified order of an earlier launch (same server file, same listing), at most VK_RAW_MAX_AGE_S old
        if raw and not vk_raw_hit_ok(ls, ids, listed, raw, machine):
            raw = None                             # T1: the stored order does not list the picked cards any more (a driver or device change): probed in full below
        if raw:
            memo[key] = raw
    if raw is None:
        t_probe = time.monotonic()
        verified = False
        for m in range(len(listed) - 1, max_raw):
            ids_m = {"GGML_VK_VISIBLE_DEVICES": ",".join(str(i) for i in range(m + 1))}
            devs = None
            for _try in (1, 2):        # a refusal is the end of the list only when it repeats: one transient failure is not
                try:
                    rc, text = machine.list_devices_env(ls, ids_m)
                except Exception as e:
                    say(f"njae: Vulkan raw device order probe ended by an error after {time.monotonic() - t_probe:.1f} s ({type(e).__name__}: {e})", err=True)      # T4
                    return None, None, f"the device listing failed ({type(e).__name__}: {e})"
                found = re.findall(VK_DEV_RE, text or "", re.M)
                if rc == 0 and len(found) == m + 1:
                    devs = found
                    break
            if devs is None:
                verified = bool(raw)
                break
            raw = [(d[1].strip(), int(d[2])) for d in devs]
        if raw and verified:
            memo[key] = raw
            vk_raw_disk_put(ls, listed, raw)
        say(f"njae: Vulkan raw device order probed in {time.monotonic() - t_probe:.1f} s" + (" (stored for the next starts)" if raw and verified else " (not verified complete: not stored)"), err=True)
    if not raw:
        return None, None, "llama-server could not list the Vulkan devices by their raw index"
    pick = []
    for x in ids:
        hits = [i for i, d in enumerate(raw) if d == listed[x]]
        if len(hits) != 1:
            return None, None, (f"{listed[x][0]} ({listed[x][1]} MiB) matches {len(hits)} of the {len(raw)} raw Vulkan devices"
                                + (" (one GPU through two drivers?)" if hits else ""))
        pick.append(hits[0])
    return ",".join(str(i) for i in pick), ",".join(f"Vulkan{i}" for i in range(len(pick))), None

# LAUNCHER-1675 (n1224engpick, PC 12-24): the largest plugin / plain llama.cpp ratio of CPU expert layers measured as a plugin win where the model nearly fits the GPU
# (7 vs 4, Qwen3.6-35B-A3B UD-IQ3_XXS 64k: decode 98.9 vs 44.6 tok/s, prompt 2146 vs 1033). A plan with more CPU layers than that is not measured, so the old rule keeps plain llama-server.
ENGPICK_MAX_RATIO = 7 / 4


def nearly_fits_engine(ncmoe, ncmoe_p, a):
    """LAUNCHER-1675: which engine a model that nearly fits the GPU gets. ncmoe: plain llama.cpp's CPU expert layers; ncmoe_p: the plugin's own plan's.
    -> "fits" (the plugin keeps no more than PLUGIN_EXECUTOR_BEST_GAIN x: the usual plugin rule), "floor" (the never-slower floor holds the plugin at llama.cpp's placement),
    "plugin-own" (the floor could not hold it: the plugin's own plan runs, up to ENGPICK_MAX_RATIO, measured), "stock" (the old rule: --no-floor, --exact, no floor
    check, or a plugin plan beyond the measured ratio)."""
    if ncmoe <= 0 or ncmoe_p <= ncmoe * PLUGIN_EXECUTOR_BEST_GAIN:
        return "fits"
    if getattr(a, "no_floor", False) or getattr(a, "exact", False) or not getattr(a, "floor_active", False):
        return "stock"
    if not getattr(a, "floor_old_nearly", False):
        return "floor"
    counts = getattr(a, "floor_counts", None)        # the floor's own figures: the stock twin's and our first plan's (this check's quick estimate can differ from both)
    if not counts or counts[0] is None or counts[1] is None or counts[0] <= 0:
        return "stock"                                # no twin to compare with: not measured, the old rule
    return "plugin-own" if counts[1] <= counts[0] * ENGPICK_MAX_RATIO + 1e-9 else "stock"


def plugin_for_partial_offload(a, ls, model, ctx, machine, gpu=None, mm_bytes=0, extra=None):
    """v0.3.8, laptop evidence (RTX 4060 8 GB, Qwen3.6-35B-A3B IQ3_XXS, 30 expert layers on the CPU, 32k chat, A B B A): a model that fits in RAM but not in VRAM decodes
    faster through the plugin's executor than through stock llama-server: +10 to +29 % in all six paired band comparisons (mean +15 %; 8k probe +26 %), prompt speed about 10 %
    lower (-22 % in the short-answer chat); NOT reproduced on the release code (audit 2026-11-12: decode -4 %, prompt -19 %): the user-facing text no longer claims the gain (LAUNCHER-1129). Returns the line to say when the plugin should run although the model fits in RAM, else None. --stock turns it off.
    Stock is kept when: --stock, --cpu-only, NJAE_STOCK_WHEN_FITS=1, no plugin build that loads here (a missing NJAE_LIB counts), a dense or unreadable model,
    or every expert fits the GPU (n_cpu_moe 0).
    NO-GPU MACHINES (owner decision 2026-11-08): deliberately NOT excluded. With no GPU (or --vram 0) the planner puts every expert layer on the CPU, so n_cpu_moe > 0 and
    the plugin runs; only an explicit --cpu-only / --stock / NJAE_STOCK_WHEN_FITS=1 gives stock. The laptop evidence above has a GPU; the no-GPU case rides on the same
    default until a measurement says otherwise. Do not add a GPU requirement here without a new owner decision (tests/planner_test.py pins this)."""
    if a.stock or a.cpu_only or os.environ.get("MOE_CACHE_STOCK_WHEN_FITS") == "1":
        return None
    try:
        # the same library plugin_lib_stage will pick: MOE_CACHE_LIB first (a missing file there means stock, not "ask for the plugin"), else the build that matches the server
        want = machine.ls_api(ls)
        lib = os.environ.get("MOE_CACHE_LIB") or machine.pick_lib(ls)
        have = machine.lib_api(lib)
        if want and have and want != have:
            lib = machine.pick_lib(ls)                    # plugin_lib_stage lets the matching build replace an env value built for another API
            have = machine.lib_api(lib)
        if not machine.lib_exists(lib) or (want and have and want != have):
            return None                                   # no matching plugin build here: stock stays (this only ever adds the plugin when it can load)
        ram_gib = float(f"{(avail_reserve_gib(a, machine, model=model) or (machine.mem_for_server(a.ram) / 2**30,))[0]:.3f}") if (a.ram or machine.mem_cap()) else None
        planner_path()
        from gguf_plan import tune
        # the same GPU room and reserve as the plan itself (gpu_room_inputs: the room figure on Windows AMD / Intel, the desk reserve for the desktop, --gpu-margin, --leave-room): the
        # engine is chosen after the GPU facts are known and with the memory the plan will really have (follow-ups 5 and 9)
        inp = gpu_room_inputs(a, machine, gpu, mm_bytes)
        lay_n = machine.planner_answer(model, ctx, ram_gib, float(a.vram) if a.vram else None)["layers"]       # raises for a dense model: stock stays
        # LAUNCHER-1676 (q4kv pair, PC 12-24): your own -ctk / -ctv size this check as they size the plan; with f16 here it said "stock keeps 4" while the plan ran 0 at q4_0
        kvp = kv_plan_type(extra or [], False)
        t = tune(model, ctx, free=inp["free"], kv_q8=kvp, want_cache=False, plugin=False, fit_params=plan_fit_params(ls), **inp["kw"],
                 measured=measured_loads(a, ls, model, ctx, kvp, machine, False, False, None, inp["kw"]["free_source"], fa=fa_key(extra or [], "on"), fit_probe=False))      # as stock runs it: does every expert fit the GPU?
        ncmoe = min(int(t["n_cpu_moe"]), int(lay_n))
        if ncmoe > 0:
            # LAUNCHER-1236: the plugin keeps room free for its long-prompt GPU block, which moves expert layers to the CPU. Same inputs, plugin on, f16 KV, usual micro-batch:
            # LAUNCHER-1303 critic (pick-3): the same block-room cut the plan will use: none under --exact, MOE_CACHE_GPU_CHUNKS=0 or a plugin build without the block cap
            # (this check runs before block_cap_lib_stage, so it reads the library itself)
            has_cap = getattr(machine, "lib_has_block_cap", None)
            cut = block_cut_on(a) and (has_cap(lib) if has_cap else True)
            # LAUNCHER-1382: no llama_build here on purpose: which ENGINE runs stays decided as before (the shape's smaller buffer is not measured as an engine choice); the plan may then
            # place more layers on the GPU than this check assumed
            tp = tune(model, ctx, free=inp["free"], kv_q8=kvp, want_cache=False, plugin=True, fit_params=plan_fit_params(ls), cut_block=cut, **inp["kw"],
                      measured=measured_loads(a, ls, model, ctx, kvp, machine, True, False, None, inp["kw"]["free_source"], fa=fa_key(extra or [], "on"), fit_probe=False))
            ncmoe_p = min(int(tp["n_cpu_moe"]), int(lay_n))
    except Exception as e:
        say(f"njae: not using the expert executor: the stock check failed ({type(e).__name__}: {e})", err=True)      # "stock stays" was silent — a tuner bug looked like a normal dense-model answer
        return None                                       # dense, unreadable or no planner answer: stock stays
    if ncmoe <= 0:
        return None                                       # every expert fits the GPU: nothing for the executor to do
    if nearly_fits_engine(ncmoe, ncmoe_p, a) == "floor":
        # critic d76e9601 B2: only when the floor really checks this plan (a.floor_active, set by _floor_plan); when its re-plan cannot reach llama.cpp's placement,
        # _floor_plan plans again with a.floor_old_nearly and the old rule below (plain llama-server) runs it
        a.floor_waived_nearly = (ncmoe_p, ncmoe)
        # LAUNCHER-1646 (owner 2026-12-23: "we never end up being like, oh, it'll default to llama.cpp"): the plugin is not given up for plain llama-server here any more. The
        # never-slower floor (_floor_plan) holds the plan to llama.cpp's own placement, so the plugin keeps the GPU layers stock keeps and its long-prompt block takes only the
        # room left. Plugin at stock's placement, PC RX 9070 XT, Qwen3.6-35B-A3B UD-IQ3_XXS 64k 6-turn, A B B A, n=1 per arm (item 331, 2026-11-21, forecast): prompt +1.7 %,
        # decode +3.5 % over plain llama-server on the same plan. Built, not measured as this default.
        if _floor_keeps_block_on() and cut and os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "").strip() != "0":
            # LAUNCHER-1728 fix 1: the floor now lets the plugin keep the CPU layers its long-prompt block's room costs (n1224engpick above measured that plan 2x faster than plain
            # llama-server in this nearly-fits case); the floor line says which placement the plan reached
            return (f"njae: the model nearly fits the GPU: by a first check the plugin's own plan would keep {ncmoe_p} expert layers on the CPU against plain llama.cpp's {ncmoe} (room for its long-prompt block); "
                    "the plugin runs, held by the never-slower floor to llama.cpp's placement plus at most the layers its long-prompt block's room costs (the floor line says which it reached; "
                    "one PC run each, forecast: at llama.cpp's placement decode +3.5 %, prompt +1.7 %; with the block's room 2x plain llama-server's prompt and decode on Qwen3.6-35B-A3B UD-IQ3_XXS at 64k, a kit from before the floor, our PC; no run of this build yet). "
                    "--stock runs plain llama-server; NJAE_FLOOR_KEEPS_BLOCK=0 holds it to llama.cpp's placement; --no-floor gives the old rule (plain llama-server here)")
        return (f"njae: the model nearly fits the GPU: by a first check the plugin's own plan would keep {ncmoe_p} expert layers on the CPU against plain llama.cpp's {ncmoe} (room for its long-prompt block); "
                "the plugin runs with llama.cpp's placement instead (see the floor line), so it keeps every GPU layer plain llama.cpp keeps (one PC run with the same placement: decode +3.5 %, "
                "prompt +1.7 %, a forecast). --stock runs plain llama-server; --no-floor gives the old rule (plain llama-server here)")
    if nearly_fits_engine(ncmoe, ncmoe_p, a) == "plugin-own":
        # LAUNCHER-1675: the floor could not hold llama.cpp's placement for the plugin; the old rule below gave the model to plain llama-server, which judged decode only
        # (more CPU layers vs the executor) and ignored the plugin's -ub and long-prompt GPU block. Measured on the PC the plugin's own plan won by 2x (n1224engpick, PC RX 9070 XT, Qwen3.6-35B-A3B UD-IQ3_XXS 64k 6-turn, drafting off, A B B A, 2026-12-24: plugin 7 CPU layers vs plain llama-server 4, decode 98.9 vs 44.6 tok/s, prompt 2146 vs 1033 tok/s (means of 2 runs per arm); one model, forecast for others)
        return (f"njae: the model nearly fits the GPU: the plugin's own plan keeps {a.floor_counts[1]} expert layers on the CPU against plain llama.cpp's {a.floor_counts[0]} "
                "(room for its long-prompt block), and it runs: with its expert executor and long-prompt block it was faster there on our PC "
                "(n1224engpick, PC RX 9070 XT, Qwen3.6-35B-A3B UD-IQ3_XXS 64k 6-turn, drafting off, A B B A, 2026-12-24: plugin 7 CPU layers vs plain llama-server 4, decode 98.9 vs 44.6 tok/s, prompt 2146 vs 1033 tok/s (means of 2 runs per arm); one model, forecast for others). --stock runs plain llama-server; --no-floor gives the old rule")
    if ncmoe_p > ncmoe * PLUGIN_EXECUTOR_BEST_GAIN:
        # LAUNCHER-1675: --no-floor, --exact, and a plugin plan beyond the measured ratio (ENGPICK_MAX_RATIO) still reach this old rule
        # LAUNCHER-1236 (PC, RX 9070 XT 16 GB, 35B-A3B IQ3_XXS, 64k 6-turn, b12207, n=1 = forecast): stock --n-cpu-moe 3 / -ub 2048 / f16 decoded 98.2 and read prompts at 2603 tok/s;
        # the plugin plan (6 layers on the CPU, then the long-prompt mode) 92.5 / 1859. The executor would have to run the CPU layers ncmoe_p / ncmoe times faster than stock to
        # break even on decode; the best it was ever measured is +29 % (v0.3.8 laptop band, not reproduced on the release code), so a plan that moves more layers than that runs stock
        say(f"njae: the model nearly fits the GPU: stock llama-server keeps {ncmoe} expert layers on the CPU, the plugin would keep {ncmoe_p} (room for its long-prompt block), "
            f"more than its expert executor can make up (a launcher threshold, not a speed claim): plain llama-server runs it (--always-plugin keeps the plugin)"
            + (f"; the plugin's own plan won on our PC only up to {ENGPICK_MAX_RATIO:g}x the CPU layers (7 vs 4), this one is "
               + (f"{a.floor_counts[1]} vs {a.floor_counts[0]}" if getattr(a, "floor_counts", None) and None not in a.floor_counts else "not compared with llama.cpp's plan") + ": not measured"
               if getattr(a, "floor_old_nearly", False) else ""))
        return None
    return ("njae: the model fits in memory but some layers keep their experts on the CPU: the plugin's expert executor runs those layers (on our test laptop with one model it was faster "
            "than stock llama-server, but a later re-run on the release code did not reproduce that, so on your machine it can be slower). --stock runs plain llama-server instead (NJAE_STOCK_WHEN_FITS=1 does the same)")


def plugin_lib_choice(ls, machine):
    """The plugin library for this llama-server, for the launch and for `check` alike: (library, replaced). NJAE_LIB, else the build the launcher picks;
    a NJAE_LIB built for another ggml backend API than the server uses gives way to the matching build (audit A4-01: moe-cache.bat sets it to the first
    DLL it finds, which an older llama-server refuses to load), and then replaced = (the NJAE_LIB value, its API, the server's API), else None."""
    lib = os.environ.get("MOE_CACHE_LIB")
    if not lib:
        return machine.pick_lib(ls), None
    want, have = machine.ls_api(ls), machine.lib_api(lib)
    if want and have and want != have:
        alt = machine.pick_lib(ls)
        if alt != lib and machine.lib_exists(alt) and machine.lib_api(alt) == want:
            return alt, (lib, have, want)
    return lib, None


def api_fallback(ls, machine, argv=()):
    """LAUNCHER-1224, for the launch and for `check` alike: None when no ggml backend API mismatch stops the plugin on this llama-server, else
    (the server's API, the build's API, the build, matching_pair or None, switch): switch = the launch moves to the pair's llama-server."""
    m = plugin_api_mismatch(ls, machine)
    if not m:
        return None
    # first choice: another installed llama-server that a plugin build here fits (the kit's own bundled / patched one first); plain llama.cpp without the cache is the last resort
    pair = matching_pair(ls, machine)
    return m + (pair, bool(pair) and not ls_chosen_by_user(ls, argv))


def plugin_api_mismatch(ls, machine):
    """LAUNCHER-1224: (llama-server's ggml backend API, the plugin build's API, the build) when the build plugin_lib_stage would use is for another API and no build for the
    server's API is found, else None (also when either API cannot be read: nothing is assumed)."""
    lib = plugin_lib_choice(ls, machine)[0]
    want, have = machine.ls_api(ls), machine.lib_api(lib)
    if not (want and have and want != have):
        return None
    return want, have, lib
