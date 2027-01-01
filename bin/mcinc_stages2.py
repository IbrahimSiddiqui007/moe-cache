# mcinc_stages2: part of bin/moe_cache.py (KV fit, MTP fit, batch, layer and loop -ub stages; CLEANUP-1697 P6), run into its globals
def kv_stage(a, extra, ctx, ls, listing, machine, stock=False, dense=False):
    """ENGINE-029, stage "KV cache". LAUNCHER-1354 (owner 2026-12-03): the KV cache stays f16 (full precision) by default at every context; users report that Qwen3.8-Flash-Next
    "lobotomizes" with even an 8-bit KV cache in real use. It becomes q8_0 only when f16 cannot fit the card at all (the kv-fit row of TOKEN_MODES: a dense model here, in
    this stage; a MoE model in kv_fit_stage, after the tuner), or by your own --fast / --fast=kv / --approx safe / --kv-4bit / -ctk -ctv. This is the owner's exception to R19
    ("passes the same-meaning gate = on by default"): q8_0 KV passed that gate at 4k-8k but nothing was measured at 64k+, and real use disagreed.
    Sets a.fast = "kv" only for the dense fallback and adds -ctk/-ctv to extra when it does. a.min_tokens_64 keeps the plugin's 64-token GPU threshold exactly where the old
    defaults set it (128k+ and the long-prompt mode) now that a.fast no longer carries it (review F3). Returns whether the KV cache is q8_0."""
    import moe_cache_approx as ax          # LAUNCHER-984: the defaults below follow the status rows of TOKEN_MODES ("won" / "kept" = on by default)
    own_kv = kv_user_set(extra)         # -ctk / -ctv after --, or LLAMA_ARG_CACHE_TYPE_K / _V: your KV types (DeepSeek 7ad814bb: the environment counts the same)
    a.kv_user = own_kv                  # kept before the launcher adds -ctk / -ctv of its own below (kv_retry asks it; extra then holds the launcher's flags too)
    has_gpu = lambda: bool(a.vram or machine.pick_gpu(listing if listing is not None else machine.list_devices(ls)))        # a GPU: listed, or --vram given (asked only where a default needs it)
    a.min_tokens_64 = False
    a.kv_nofit = None
    # --no-long-prompt also switches the 128k+ plugin threshold off (as before: it used to switch the old q8_0 default off, and with it MOE_CACHE_GPU_MIN_TOKENS=64)
    if not a.fast and not a.exact and not a.stock and not getattr(a, "no_long_prompt", False) and ctx >= 131072 and not own_kv and has_gpu():
        a.min_tokens_64 = True
    if (dense and ax.default_on("kv-fit") and not a.fast and not a.exact and not a.stock and not getattr(a, "approx_kv", False)
            and not own_kv):
        # LAUNCHER-1354: gated on the kv-fit row (not kv8), and it now runs at every context (the 128k default used to skip it). LAUNCHER-982 (PC 2026-11-08: Qwen3.8-27B UD-Q3_K_XL at --agent --ctx 65536 ran 18.9 tok/s against 35 at 24k: the f16 KV cache did not fit beside the model, llama.cpp's --fit
        # moved the attention over the KV cache to the CPU): estimate model + KV + compute against the free GPU memory; f16 if it fits, else the 8-bit cache when that fits (or at least
        # spills less); --exact keeps f16 and the 'all on GPU' line says what it costs
        skip = mtp_layer_skipped(ls, extra, machine)
        rule = dense_spill_rule_applies(a, ctx, machine, extra)           # LAUNCHER-1486: size the plan that runs (-np 1 -ub 256 under the 128k Windows rule)
        triple = dense_gpu_fit_pair(a, a.model, ctx, machine, with_q4=True, skip_mtp=skip, rule=rule, swa_full=swa_full_in(extra), n_seq=np_in(extra))
        if triple and triple[0].get("mtp_skipped_gib", 0) > 0.05:
            say(f"njae: MTP is off, so llama-server does not load the model's MTP layer: its {triple[0]['mtp_skipped_gib']:.2f} GiB is not counted against the GPU")
        pair = triple[:2] if triple else None
        if triple is None:
            note = dense_kv_unknown_note(a.model, ctx)
            if note:
                say(note)
        if pair and not pair[0]["fits"]:
            kv_fit_only = os.environ.get("MOE_CACHE_DENSE_KV_FIT_ONLY", "").strip().lower() in ("1", "true", "yes", "on")
            kv_saved = pair[0]["kv_gib"] - pair[1]["kv_gib"]
            if kv_fit_only and not pair[1]["fits"] and not getattr(a, "kv_4bit", False) and kv_saved < 1.5:
                say(f"njae: context {ctx // 1024}k: keeping f16 KV cache (NJAE_DENSE_KV_FIT_ONLY=1: q8_0 saves only {kv_saved:.2f} GiB and still spills {pair[1]['over_gib']:.1f} GiB, so quantised KV would only slow prompt reading)")
            else:
                a.fast, a.dense_kv = "kv", True
                a.dense_kv_spills = not pair[1]["fits"]          # LAUNCHER-1646: q8_0 that still spills is not "the context only fits that way"
                if not pair[1]["fits"]:
                    # LAUNCHER-1063: f16 -> q8_0/q8_0 -> (only with --kv-4bit: K q8_0 / V q4_0 -> q4_0 / q4_0) -> layers to RAM; each step only when the one before would spill; never a shorter context;
                    # --exact and your own -ctk/-ctv are gated above. The two 4-bit steps were on by default from 2026-11-10; owner 2026-11-20: off (quality cost, floor-corrected on Qwen3-30B-A3B), reachable by --kv-4bit.
                    mixed, q4 = triple[2], triple[3]
                    over8 = pair[1]["over_gib"]
                    k8v4_on = ax.default_on("kv-k8v4") or getattr(a, "kv_4bit", False)
                    q4_on = ax.default_on("kv-q4") or getattr(a, "kv_4bit", False)
                    n_ram, g_ram = learned_ffn_ram(a, a.model, extra=extra)
                    if not (k8v4_on and mixed["fits"]) and not q4_on and n_ram and over8 <= g_ram:
                        say(f"njae: context {ctx // 1024}k: q8_0 KV cache; the GPU estimate is {over8:.1f} GiB over without the learned placement below, whose FFN weights of the last {n_ram} layers "
                            f"in RAM (about {g_ram:.1f} GiB) cover it ({gpu_fit_words(pair[1], 'q8_0')}); approximate: answers differ from the f16 cache's; --exact keeps f16.")
                        a.dense_kv_types = None
                    elif not (k8v4_on and mixed["fits"]) and not q4_on:
                        if n_ram:
                            over8 = over8 - g_ram          # rule 8: the learned FFN-in-RAM layers come off the GPU estimate in what this line says
                        say(f"njae: context {ctx // 1024}k: q8_0 KV cache; it still spills {over8:.1f} GiB ({gpu_fit_words(pair[1], 'q8_0')}), so part of the model runs from system RAM; approximate: answers differ from the f16 cache's; --exact keeps f16. "
                            f"--kv-4bit would store the KV cache as K q8_0 / V q4_0 ({pair[1]['kv_gib'] - mixed['kv_gib']:.1f} GiB less KV cache, " + ("fits" if mixed["fits"] else f"still {mixed['over_gib']:.1f} GiB over") + ") or q4_0 / q4_0 "
                            f"({pair[1]['kv_gib'] - q4['kv_gib']:.1f} GiB less, " + ("fits" if q4["fits"] else f"still {q4['over_gib']:.1f} GiB over") + f"), at a quality cost: {KV_4BIT_COST} (off by default)")
                        a.dense_kv_types = None
                    elif k8v4_on and mixed["fits"]:
                        a.dense_kv_types, step, got = KV_K8V4, "K q8_0 / V q4_0", mixed
                        quality = "approximate (--kv-4bit): " + KV_4BIT_COST
                    else:
                        a.dense_kv_types, step, got = ("q4_0", "q4_0"), "q4_0 / q4_0", q4
                        quality = "approximate (--kv-4bit): " + KV_4BIT_COST + (f"; K q8_0 / V q4_0 would still spill by {mixed['over_gib']:.1f} GiB" if not mixed["fits"] else "")
                    if a.dense_kv_types:
                        saves = pair[1]["kv_gib"] - got["kv_gib"]
                        say(f"njae: context {ctx // 1024}k: KV {step}: q8_0 / q8_0 would spill by {over8:.1f} GiB ({gpu_fit_words(pair[1], 'q8_0')}); this step saves {saves:.1f} GiB of KV cache and " + (
                            f"does not spill ({gpu_fit_words(got, step)}). " if got["fits"] else
                            f"is still {got['over_gib']:.1f} GiB over ({gpu_fit_words(got, step)}), so part of the model runs from system RAM. ") +
                            quality + "; --exact keeps f16, your own -ctk/-ctv after -- win")
                elif pair[1]["fits"]:
                    say(f"njae: context {ctx // 1024}k: the f16 KV cache does not fit the GPU next to the model ({gpu_fit_words(pair[0], 'f16')}): q8_0 KV cache, which does "
                        "(half the GPU memory for the same context); approximate: answers differ from the f16 cache's and plain llama.cpp's "
                        "(the strict quality gate failed on Qwen3.8-Flash-Next); --exact keeps f16 and lets llama.cpp move work to the CPU")
    a.lp_kv = False
    # the long-prompt mode is the default (owner 2026-11-08) for a GPU plan of a big model at agent-sized contexts; --long-prompt asks for it at any context. Not with --no-long-prompt, --exact, --stock,
    # a model that runs on plain llama.cpp or a dense model, and below LONG_PROMPT_MIN_CTX (the prompts of a short chat are shorter than one chunk). LAUNCHER-1354 (owner 2026-12-03, "big batch,
    # unmeasured"): it stays on by default, but with the f16 KV cache: -ub 4096 only. Its quality is NOT MEASURED; its speed was measured once (2026-12-04 PC A B B A, Flash-Next IQ3_XXS 64k). The older PC record of f16 + -ub 4096 against f16 + -ub 2048
    # (2026-11-07 stage 2, Flash-Next IQ3_XXS 64k, ledger TEST-752, not checked at the raw log; the figures live in the ledger only, not in user text) is a forecast; the +77 % of claim v038-longprompt-default was -ub 4096 WITH
    # q8_0 and 45 layers, a different plan. The default mode does not apply from 128k unless --fast / --fast=kv was given (as before); an explicit --long-prompt now also tries -ub 4096 from 128k (before, the 128k q8_0 default set a.fast and it did nothing).
    a.lp_explicit = bool(getattr(a, "long_prompt", False)) and not getattr(a, "no_long_prompt", False)
    a.lp_user = a.lp_explicit and not getattr(a, "lp_from_approx", False)           # Opus critic #4 H1: only a --long-prompt the user typed keeps -ub 4096 on the 35B whatever the RAM and KV type
    if a.lp_explicit and (a.exact or a.stock):           # checked before anything else, so --ub / --fast / -ctk cannot hide the conflict
        raise SystemExit("--long-prompt does not go with --exact or --stock (it changes the micro-batch to 4096, which is not what plain llama.cpp runs)")
    a.long_prompt = a.lp_explicit or (ax.default_on("long-prompt") and not getattr(a, "no_long_prompt", False) and not a.exact and not a.stock and not stock and not dense and ctx >= LONG_PROMPT_MIN_CTX
                                         and not getattr(a, "partial_offload", False) and not getattr(a, "forced_plugin_fits", False))
    # LAUNCHER-1477 (owner decision 2026-12-19, after a plan review): Qwen3.6-35B-A3B (the QWEN35B shape) on the plugin with a partial offload, a Vulkan
    # GPU, 64k to 128k, f16 KV, MTP off: -ub 4096. PC RX 9070 XT, Q4_K_M, --agent --ram 24, A B B A n=2/arm (forecast): 64k prompt +21.3 %, decode -1.3 %, whole-conversation time -7.6 %;
    # 128k prompt +12.0 %, decode -1.9 %, time -8.3 %. Not 32k (never measured), not 256k (RAM: used RAM 28 GB), not CUDA (not measured), not with MTP on (the draft is measured to -ub 2048).
    # The measured arm was a typed --ub 4096 with no other change, so the plugin's 64-token threshold (min_tokens_64) is NOT added below 128k. Quality is NOT measured (B answered shorter).
    a.lp_shape35 = False
    if (not a.long_prompt and ax.default_on("long-prompt") and not getattr(a, "no_long_prompt", False) and not a.exact and not a.stock and not stock and not dense
            and getattr(a, "partial_offload", False) and LP35_MIN_CTX <= ctx <= LP35_MAX_CTX and has_gpu() and vulkan_listing(listing)
            and not mtp_will_run(a, ls, a.model, extra, dense) and not any(x == "--spec-type" for x in extra) and a.ub == "auto" and not any(x in ("-ub", "--ubatch-size") for x in extra)
            # Opus critic of 8d355ee9 (MED): measured with the f16 KV cache only; -ub 4096 + q8_0 KV read prompts 42 % slower (item 351, 1244b). A --fast mode, --approx, or your own KV
            # type keeps the usual micro-batch. Windows is checked explicitly (the rule was measured on Windows + AMD Vulkan, R19); the RAM side is the 64k-128k context bound (256k went over the 24 GB budget).
            and not a.fast and not getattr(a, "approx_kv", False) and not own_kv and machine.windows
            and gguf_plan_qwen35b(a.model)):
        _ram_ok, _ram_line = lp35_ram_ok(a, machine, ctx)
        if _ram_ok:
            a.long_prompt = a.lp_shape35 = True
            say("njae: " + _ram_line)
        else:
            say(f"njae: -ub 4096 for Qwen3.6-35B-A3B at {ctx // 1024}k not taken: {_ram_line}; -ub 2048 stays (--ub 4096 asks for it)")
    # LAUNCHER-1477 M2 (Opus critic #3): the general long-prompt default (a model bigger than the memory it may use) also gave -ub 4096 to this model at --ram 16 / 18: the same RAM check
    # applies there (the figures are this model's, measured on our test PC); --long-prompt asks for it anyway.
    if (a.long_prompt and not a.lp_user and not a.lp_shape35 and not a.exact and not a.stock and gguf_plan_qwen35b(a.model)):
        _ram_ok, _ram_line = lp35_ram_ok(a, machine, ctx)
        # LAUNCHER-1597: say it only where the mode would really have been applied below (a GPU, under 128k or --fast, no -ub of yours): the real-model golden showed the line in 20 cases where -ub was 2048 anyway
        _lp_applies = bool(has_gpu() and (ctx < 131072 or a.fast) and a.ub == "auto" and not any(x in ("-ub", "--ubatch-size") for x in extra))
        if not _ram_ok:
            a.long_prompt = False
            if _lp_applies:
                say(f"njae: long-prompt mode (-ub 4096) not added for Qwen3.6-35B-A3B at {ctx // 1024}k: {_ram_line}; -ub 2048 stays (--long-prompt asks for it)")
        elif _lp_applies and not ((a.fast or getattr(a, "approx_kv", False)) and not own_kv):          # L1 (critic #5): with --fast / --approx the q8_0 rule below drops the mode: one decision, one line, not "enough" then "not added"
            say("njae: " + _ram_line)
    # LAUNCHER-1244b (R19): say where the OFF pick comes from. A model that fits in RAM (stock path, or the plugin for a partial offload) does not get the long-prompt default:
    # PC 2026-11-21, Qwen3.6-35B IQ3_XXS 64k, 6-turn, A B B A, one run each = forecast (item 351, LAUNCHER-1236 row): -ub 4096 + q8_0 KV prompt 1523/1534 vs 2650/2645 tok/s (-42 %), decode -4.5 %.
    # The mode is ON by default only for a model bigger than the memory it may use (Flash-Next 64k, item 361: prompt +50.7 %, decode +5.3 %, forecast, one A B B A, with q8_0 KV).
    if (not a.long_prompt and ax.default_on("long-prompt") and not getattr(a, "no_long_prompt", False) and not a.exact and not a.stock and not dense and ctx >= LONG_PROMPT_MIN_CTX
            and (stock or getattr(a, "partial_offload", False) or getattr(a, "forced_plugin_fits", False))):
        say("njae: long-prompt mode: off by default for a model that fits in RAM (35B at 64k on our test PC: -ub 4096 + q8_0 KV read prompts slower, one A B B A, forecast; "
            "it stays on for a model bigger than RAM; with the f16 KV cache it is measured only for Qwen3.6-35B-A3B on a Vulkan GPU, 64k to 128k, where it is the default); --long-prompt asks for it")
    # LAUNCHER-985: a token mode given by the user (--fast, --fast=2, --fast=fewer, --fast=kv, --approx) only adds its own settings (plugin environment, the q8_0 KV cache it implies) on top of the
    # normal plan: the long-prompt mode (-ub 4096) still applies. lp_with_fast marks that --fast was there first, so its KV cache is never undone and the mode is not switched off.
    a.lp_with_fast = bool(a.fast)
    # LAUNCHER-1477 L2 (Opus critic #2): on the Qwen3.6-35B shape, --fast / --fast=kv / --approx give the q8_0 KV cache, and -ub 4096 with q8_0 read prompts 42 % slower (item 351): the
    # long-prompt default does not add -ub 4096 there (--long-prompt itself still asks for it).
    a.lp_q8_35 = bool(not a.lp_user and (a.fast or getattr(a, "approx_kv", False)) and not own_kv and getattr(a, "long_prompt", False) and gguf_plan_qwen35b(a.model))
    if a.lp_q8_35:
        a.long_prompt = False
        say("njae: long-prompt mode (-ub 4096) not added: --fast / --approx use the q8_0 KV cache and -ub 4096 with q8_0 read prompts 42 % slower on Qwen3.6-35B-A3B (our test PC, a 35B that fits in RAM, 64k, one A B B A, forecast)"
            + ("" if getattr(a, "partial_offload", False) or getattr(a, "model_fits_ram", False) else "; this model does not fit the memory this server may use, which is outside what was measured, so the figure is the closest one, not a measurement of this setup")
            + "; -ub 2048 stays")
    if (getattr(a, "long_prompt", False) and (a.lp_explicit or ctx < 131072 or a.lp_with_fast or a.lp_shape35) and (not a.fast or a.lp_with_fast) and a.ub == "auto" and not any(x in ("-ub", "--ubatch-size") for x in extra)):
        if not own_kv and has_gpu():
            a.lp_kv = True                  # -ub 4096 is tried first by the tuner with the f16 KV cache; LAUNCHER-1354: a.fast is NOT set, the KV type stays f16
            if not a.lp_shape35:
                a.min_tokens_64 = True      # the plugin's 64-token threshold, as the old default set it with a.fast (undone in long_prompt_stage when -ub 4096 does not fit); not for the 35B shape rule: it was measured without it
    if getattr(a, "approx_kv", False) and not a.fast and not own_kv and has_gpu():
        a.fast = "kv"                       # --approx safe: the 8-bit KV cache at any context (where the long-prompt mode did not already switch it on)
    kv_q8 = bool(a.fast) and not own_kv          # your types (flags or environment) win over --fast / --fast=kv
    if kv_q8:
        tk, tv = getattr(a, "dense_kv_types", None) or ("q8_0", "q8_0")
        extra += ["-ctk", tk, "-ctv", tv]
    return kv_q8


def mtp_strip(cmd, added):
    """DEFAULTS-1613: `cmd` without the MTP arguments the launcher added (`added`: mtp_args' (flag, value) pairs); each pair is taken out once. Your own speculation flags
    are never in `added` (mtp_args adds nothing when you set them)."""
    out = [str(x) for x in cmd]
    pairs = [(str(added[i]), str(added[i + 1])) for i in range(0, len(added) - 1, 2)]
    for f, v in pairs:
        for i in range(len(out) - 1):
            if out[i] == f and out[i + 1] == v:
                del out[i:i + 2]
                break
    return out


def mtp_fit_stage(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes, tuned, desk_kw, ub_asked, mtp_list):
    """DEFAULTS-1613 (owner 2026-12-21: drafting ON for users): MTP on by default is taken off again, said, when the plan cannot fit the card AT ALL with the MTP draft
    (hard_room_mib < 0: weights besides the experts + KV cache + the smallest compute buffer + the draft + the reserve are more than the free GPU memory with every expert
    on the CPU). The draft goes before the KV cache is cut to q8_0 (kv_fit_stage) and before any layer: it is the one part of the plan that is a speed extra. Your own --mtp is
    kept (said by the plan's no-fit lines as before). LAUNCHER-1641: when the plan does fit, the per-machine forecast (mtp_forecast_moe) compares it with the plan this start would
    run without MTP and takes MTP off when a conversation on fixed work would take longer with it. Returns (tuned, desk_kw, ub_asked, mtp_list); mtp_list is empty when MTP was taken
    off (extra is changed in place)."""
    if mtp_list and getattr(a, "mtp", None) is True and tuned and isinstance(tuned.get("hard_room_mib"), (int, float)) and tuned["hard_room_mib"] < 0:
        # DEFAULTS-1613 (R22, laptop 12-21: Flash-Next Q2_0 at 64k with --mtp and its 2.7 GB head file: llama-server failed to load the draft after a 4.5 min load, nothing said before): your --mtp
        # is kept, but the start says it is not expected to fit
        side = mtp_sidecar_planned(True, model, extra, getattr(a, "exact", False))
        say(f"njae: warning: with your --mtp the plan is {-int(tuned['hard_room_mib'])} MiB short of the GPU memory even with every expert on the CPU"
            + (f" (the separate head file {os.path.basename(side[0])} is {side[2] / 2**30:.1f} GiB of it)" if side else "")
            + ": llama-server is likely to fail loading the draft; --no-mtp, a smaller --ctx or a GPU with more memory fits it", err=True)
        return tuned, desk_kw, ub_asked, mtp_list
    if not mtp_list or not getattr(mtp_list, "added", False) or getattr(a, "mtp", None) is True or not tuned:
        return tuned, desk_kw, ub_asked, mtp_list
    hr = tuned.get("hard_room_mib")
    if (hr is None or hr >= 0) and is_dense_model(model):
        return tuned, desk_kw, ub_asked, mtp_list        # a dense model's forecast ran before the KV ladder (mtp_dense_stage)
    kept = mtp_strip(extra, list(mtp_list))
    if hr is None or hr >= 0:
        # LAUNCHER-1641: the plan fits with the draft. The per-machine forecast compares it with the plan this start would run WITHOUT MTP (planned here, silently: its
        # expert layers and micro-batch), and weighs MTP's gain against the layers the draft costs and a smaller micro-batch (slower prompts)
        snap, said = dict(a.__dict__), set(_SAID_ONCE)
        old_q, old_n = getattr(_TL, "quiet", 0), _TL.__dict__.setdefault("notes", [])
        _TL.quiet, _TL.notes = old_q + 1, []
        try:
            a.lp_retune = True
            t_off, desk_off, ub_off = tune_launch(a, list(kept), ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes)
        except Exception:
            t_off = desk_off = ub_off = None
        finally:
            _TL.quiet, _TL.notes = old_q, old_n
        fc = mtp_forecast_moe(ctx, tuned, t_off)
        rule = mtp_rule_moe(tuned, t_off, moe_expert_layers(model))
        if rule is not None:                 # v2c': the rule decides; the forecast is kept only as a.mtp_forecast for the plan table
            fc = dict(fc, on=rule["on"], rule=rule)
        if fc["on"] or not t_off:
            a.__dict__.clear()
            a.__dict__.update(snap)              # the MTP plan's own state (mtp_layout, walk floor, batch plan) back
            _SAID_ONCE.clear()
            _SAID_ONCE.update(said)
        a.mtp_forecast = fc
        if rule is not None:
            say(mtp_rule_line(rule))
        else:
            say("njae: MTP: not decided by the per-machine rule: " + (fc["parts"] if not t_off or tuned.get("gpu_cache_mib") or t_off.get("gpu_cache_mib")
                else "the model's expert layer count is not known") + "; the forecast from our PC's constants is used")
            say(mtp_forecast_line(fc, ctx, False))
        if fc["on"] or not t_off:
            return tuned, desk_kw, ub_asked, mtp_list
        a.mtp_fit_off = (rule["why"] if rule is not None else
                         f"the per-machine forecast says a conversation takes {(1 / fc['ratio'] - 1) * 100:.0f} % more time with it ({fc['parts']})")
        extra[:] = kept
        rule is None and say(f"njae: MTP off: {a.mtp_fit_off}, so this start runs without it (--mtp keeps it on)", err=True)
        return t_off, desk_off, ub_off, MtpArgs()
    draft = next((r.get("value") for r in (tuned.get("inputs") or []) if r.get("setting") == "mtp_draft_mib"), None)
    a.mtp_fit_off = (f"the plan does not fit the GPU with the MTP draft ({-int(hr)} MiB short with every expert on the CPU"
                     + (f"; the draft takes {int(draft)} MiB" if isinstance(draft, (int, float)) else "") + ")")
    extra[:] = kept
    a.lp_retune = True
    t2, desk2, ub2 = tune_launch(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes)
    say(f"njae: MTP off: {a.mtp_fit_off}, so this start runs without it (--mtp keeps it on and plans with less room)", err=True)
    return (t2 or tuned), (desk2 if t2 else desk_kw), (ub2 if t2 else ub_asked), MtpArgs()


def kv_fit_stage(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes, tuned, desk_kw, ub_asked, dense=False):
    """LAUNCHER-1354 (owner 2026-12-03, D1), the MoE half of the kv-fit row: the tuner planned with the f16 KV cache (the only default). Only when that plan cannot fit the card AT ALL
    (hard_room_mib < 0: the weights besides the experts, the f16 KV cache, the smallest compute buffer and the reserve are more than the free GPU memory, with every expert on the CPU)
    is the 8-bit KV cache chosen if it does fit, and the plan is made again with it (one retune, the same inputs: gpu_room_inputs, measured loads, MTP, plugin block; the same tune() call, only
    the KV type differs). Losing a few GPU expert layers to f16 is a speed cost, not a reason. The reason goes into the plan table. A dense model has its own ladder in kv_stage.
    Returns kv_q8, tuned, desk_kw, ub_asked."""
    import moe_cache_approx as ax
    if (kv_q8 or dense or a.exact or a.stock or getattr(a, "multi_gpu", False) or not tuned or not ax.default_on("kv-fit")      # --multi-gpu (prototype): the cards' own plan decides, one card's no-fit says nothing
            or kv_user_set(extra)):          # your KV types, flags or environment (DeepSeek 7ad814bb)
        return kv_q8, tuned, desk_kw, ub_asked
    hr = tuned.get("hard_room_mib")
    if hr is None or hr >= 0:
        return kv_q8, tuned, desk_kw, ub_asked
    extra += ["-ctk", "q8_0", "-ctv", "q8_0"]
    a.lp_retune = True                                       # the "other programs hold" line was said by the first plan
    t2, desk2, ub2 = tune_launch(a, extra, ls, model, ctx, machine, gpu, gcache, True, mm_bytes)
    hr2 = (t2 or {}).get("hard_room_mib")
    if t2 is None or hr2 is None or hr2 < 0:
        # owner 2026-12-03 22:5x, "Full precision": the 8-bit cache is taken only when it actually fits (hr2 >= 0). When both spill, f16 stays (first plan again; tune_launch also sets the plan's facts)
        del extra[-4:]
        t1, desk1, ub1 = tune_launch(a, extra, ls, model, ctx, machine, gpu, gcache, False, mm_bytes)
        return kv_q8, (t1 or tuned), (desk1 if t1 else desk_kw), (ub1 if t1 else ub_asked)
    # f16 does not fit at all and q8_0 does fit: q8_0 (a MoE model; the dense ladder has its own rule, D2)
    a.kv_nofit = {"f16_short_mib": -int(hr), "q8_short_mib": 0}
    say(f"njae: context {ctx // 1024}k: the f16 KV cache does not fit the GPU at all ({-int(hr)} MiB short with every expert on the CPU, at the free GPU memory the plan used): q8_0 KV cache, which fits"
        + " (approximate: answers can differ; users report lower quality with an 8-bit KV cache on Qwen3.8-Flash-Next; --exact keeps f16)")
    return True, t2, desk2, ub2


def long_prompt_stage(a, extra, ls, model, ctx, machine, gpu, gcache, kv_q8, mm_bytes, tuned, desk_kw, ub_asked):
    """The long-prompt mode (--long-prompt; the default for a GPU plan of a big model at 32k to 128k context, owner 2026-11-08): -ub 4096 (the tuner tried it first). LAUNCHER-1354 (owner
    2026-12-03, "big batch, unmeasured"): with the f16 KV cache, not q8_0, and its quality is NOT MEASURED (speed: one PC A B B A, 2026-12-04). It applies only when the memory plan of this card leaves room for -ub 4096;
    when it does not, the tuner has already planned the usual -ub (the KV type is f16 either way, so nothing is planned again) and only the mode's flags are undone. Returns kv_q8, tuned, desk_kw, ub_asked."""
    if not getattr(a, "long_prompt", False):
        return kv_q8, tuned, desk_kw, ub_asked
    loud = getattr(a, "lp_explicit", False)                  # the default mode stays quiet when it does not apply; the flag says why
    user_ub = a.ub != "auto" or any(x in ("-ub", "--ubatch-size") for x in extra)
    if user_ub:
        # LAUNCHER-1462 (reporter's side bug 2): the old line ("your own --ub wins, so the long-prompt mode changes nothing") read as if long prompts lost the plugin's
        # GPU path too. The mode is only the 4096-token chunk; the plugin's long-prompt GPU block works at any -ub and is not touched. Said for the default mode too.
        uba = a.ub if a.ub != "auto" else (arg_after(extra, "-ub", "--ubatch-size") or "?")
        if not loud and not (ctx < 131072 or getattr(a, "lp_with_fast", False)):
            return kv_q8, tuned, desk_kw, ub_asked             # the default mode would not have applied here (128k+ without --fast): nothing to say
        # critic 6b4a4fd3 LOW 3: the GPU block needs batches of MOE_CACHE_GPU_MIN_TOKENS+ tokens (32; 64 from 128k context), so a -ub below that does turn it off
        env_min = os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "")
        gmin = int(env_min) if re.fullmatch(r"[0-9]+", env_min) else 0 if getattr(a, "scale_guard", False) else (64 if getattr(a, "min_tokens_64", False) else 32)
        if re.fullmatch(r"[0-9]+", str(uba)) and gmin and int(uba) < gmin:
            block = (f"your -ub {uba} is also below the {gmin} tokens the plugin's long-prompt GPU block needs per batch, so prompt batches stay on the CPU too")
        else:
            block = (f"the plugin's long-prompt GPU block (prompt batches of {gmin}+ tokens on the GPU, where the plugin runs) still runs at -ub {uba}" if gmin else
                     "the plugin's long-prompt GPU block is off by NJAE_GPU_MIN_TOKENS=0")
        say(f"njae: long-prompt mode: OFF because you set the micro-batch yourself (-ub {uba}): the mode is only -ub 4096, so prompts are read in chunks of {uba} tokens; "
            f"{block}; leave out --ub to get the mode" + ("" if loud else " (it is on by default for this plan)"))
        return kv_q8, tuned, desk_kw, ub_asked
    if not getattr(a, "lp_kv", False):
        loud and say("njae: --long-prompt: no GPU found, or your own -ctk/-ctv is set (or a --fast mode runs): the long-prompt mode changes nothing")
        return kv_q8, tuned, desk_kw, ub_asked
    kvn = "q8_0" if kv_q8 else "f16"                          # the KV type the plan really has (no-fit step or --fast may have made it q8_0)
    if tuned and tuned.get("ub") == 4096 and getattr(a, "lp_shape35", False):
        say(f"njae: -ub 4096 (default for Qwen3.6-35B-A3B on a Vulkan GPU at {ctx // 1024}k, {kvn} KV cache" + ("" if not kv_q8 else " (NOT what was measured: the PC test used f16; q8_0 + -ub 4096 read prompts 42 % slower on another run, --ub 2048 to undo)") + f"; PC 2026-12-19, forecast n=2 per arm: prompt +12 to +21 %, decode -1 to -2 %, whole conversation about 8 % shorter; "
            "answers can differ slightly from -ub 2048's; quality not measured; --no-long-prompt or --exact gives -ub 2048)")
        return kv_q8, tuned, desk_kw, ub_asked
    if tuned and tuned.get("ub") == 4096:
        say("njae: long-prompt mode" + ("" if loud else " (the default; --no-long-prompt or --exact turns it off)") + f": a prompt chunk of 4096 tokens with the {kvn} KV cache (long prompts are read in "
            + ("bigger chunks; with the f16 KV cache the speed was checked on one model at 64k only and the quality is NOT MEASURED; answers may be slower; " if not kv_q8 else "bigger chunks; this batch was measured with q8_0 on an older release (v0.3.8, llama.cpp b12064), not on this build and not with the f16 KV cache: answers may be slower there; ")
            + "answers can differ slightly from plain llama.cpp's, since a bigger batch changes the rounding; "
            + "--no-long-prompt gives -ub 2048)")
        return kv_q8, tuned, desk_kw, ub_asked
    if getattr(a, "approx_kv", False) or getattr(a, "lp_with_fast", False):         # --approx safe / --fast asked for the 8-bit KV cache itself: it stays, the micro-batch is the usual one
        a.lp_kv = False
        loud and say("njae: --long-prompt: -ub 4096 does not fit the memory plan of this card; your --fast / --approx keeps its 8-bit KV cache with the usual micro-batch")
        return kv_q8, tuned, desk_kw, ub_asked
    # -ub 4096 does not fit this card's memory plan: the tuner already planned the usual micro-batch with the same f16 KV cache; undo the mode's own flags
    a.lp_kv = False
    if getattr(a, "lp_shape35", False):
        say(f"njae: -ub 4096 (the default for Qwen3.6-35B-A3B at {ctx // 1024}k) does not fit the memory plan of this card: the plan keeps -ub {(tuned or {}).get('ub') or 2048}")
    if ctx < 131072:
        a.min_tokens_64 = False                              # the 64-token threshold came with the mode (at 128k+ it comes with the context rule in kv_stage)
    loud and say("njae: --long-prompt: -ub 4096 does not fit the memory plan of this card (or the plan is not a GPU plan), so nothing changes: the normal micro-batch and the " + kvn + " KV cache stay")
    return kv_q8, tuned, desk_kw, ub_asked


def fast_env_stage(a, env, stock, model, machine):
    """ENGINE-029, stage "approximate modes": the plugin settings and the one plain line for --fast, --fast=2, --fast=fewer and --fast=kv; without --fast, the hint where it would pay (the model is much bigger than the memory it may use). env grows in place."""
    if a.fast == "kv" and getattr(a, "dense_kv", False):
        pass                                                    # the dense KV choice said it in kv_stage
    elif a.fast == "kv":
        say("njae: --fast=kv: q8_0 KV cache only (every expert is computed; KL about 0.005-0.012 against stock, output no longer identical; users report lower quality with an 8-bit KV cache on Qwen3.8-Flash-Next)")
    elif a.fast and getattr(a, "exec_guard", False):
        say("njae: --fast: no expert is skipped for this model: skipping runs in the plugin's CPU executor, which is off here (its experts carry per-expert "
            "scales); the output stays as without --fast")
    elif a.fast:
        env.append(("MOE_CACHE_ROUTE", "skip"))
        if a.fast == "2":
            env.append(("MOE_CACHE_ROUTE_DROP", "4"))
            say("njae: --fast=2: up to 4 low-ranked experts per token that are not in RAM are skipped (for memory much smaller than the model; "
                "changes some tokens)")
        elif a.fast == "fewer":
            env.append(("MOE_CACHE_FEWER", "2"))
            say("njae: --fast=fewer: --fast, and on the CPU-held layers the 2 lowest-ranked experts of every token are never computed (top-10 -> 8 on Flash-Next); "
                "output no longer identical to stock, quality limits in docs/reference/quality-gate.md (level fewer)")
        else:
            say("njae: --fast: low-ranked experts that are not in RAM are skipped (output no longer identical to stock; faster only in a laptop test with memory far below the model, no win on the PC)")
    elif not stock:
        # suggest --fast only where it pays: the model is much bigger than the memory it may use
        try:
            size = sum(os.path.getsize(p) for p in model_parts(model))
            lim = float(a.ram) * 1e9 if a.ram else machine.mem_total()
            if lim and size > 2 * lim:
                say(f"njae: the model is {size / lim:.1f}x the memory it may use: --fast skips rarely needed experts (changes some tokens; faster only in a laptop test with memory far below the model, no win on the PC; off by default)")
        except Exception:
            pass


def dense_runs_on_cpu(a, model, machine):
    """True when a dense model has layers or FFN weights on the CPU next to a GPU: a GPU is there and the model file is bigger than the free GPU memory (--vram wins) minus the
    memory --fit leaves free. model None / unreadable size: unknown, treated as "runs partly on the CPU" (the rule's behaviour before 2026-11-08)."""
    free = float(a.vram) * 2**30 if getattr(a, "vram", None) else machine.free_vram_bytes()
    if not free:
        return False
    try:
        size = sum(os.path.getsize(p) for p in model_parts(model))
    except (OSError, TypeError):
        return True
    return size + DENSE_FIT_TARGET_MIB * 2**20 > free


def cpu_pin_stage(a, env, extra, stock, win, machine, dense=False, model=None):
    """ENGINE-029, stage "CPU cores": efficiency cores for the expert executor and pinning llama-server to the performance cores on hybrid CPUs (Windows core groups, Linux sysfs). env grows in place. Returns the pinning arguments for llama-server."""
    no_pin = a.no_pin or getattr(a, "exact", False)          # rule 6: --exact turns the pinning off too (plain llama.cpp does not pin)
    if getattr(a, "exact", False):          # rule 6: a default turned off for the user's --exact is printed (one line, only when the machine would have used it)
        hm0 = hybrid_masks(machine.win_cores()) if win else None
        free_c = not any(x in ("-C", "--cpu-mask", "-Cr", "--cpu-range") for x in extra)
        off = (["CPU pinning to the performance cores"] if not a.no_pin and free_c and (hm0 or machine.has_cpu_core()) else []) + \
              (["the efficiency cores of the expert executor"] if free_c and not stock and not a.no_ecores and not os.environ.get("MOE_CACHE_EXEC_ECORES") and ((machine.has_cpu_atom() and min(machine.cpu_atom_count(), 4) > 0) or (hm0 and min(len(hm0[1]), 4) > 0)) else [])
        if off:
            say("njae: --exact: " + " and ".join(off) + " off (plain llama.cpp neither pins nor uses them; without --exact both are on)")
    if not stock and not a.no_ecores and not getattr(a, "exact", False) and not os.environ.get("MOE_CACHE_EXEC_ECORES") and machine.has_cpu_atom():      # rule 6: --exact turns every speed feature off
        ne = min(machine.cpu_atom_count(), 4)
        if ne > 0:
            env.append(("MOE_CACHE_EXEC_ECORES", str(ne)))
            say(f"njae: expert executor will also use {ne} efficiency cores (--no-ecores to disable)")
    pinargs = []
    hm = hybrid_masks(machine.win_cores()) if win else None
    if machine.win_core_groups() > 1 and not no_pin:
        say("njae: " + WIN_GROUPS_NOTE)
    if hm and not any(x in ("-C", "--cpu-mask", "-Cr", "--cpu-range") for x in extra):
        pmask, ecpus = hm
        if not no_pin:
            pinargs = ["-C", hex(pmask), "--cpu-strict", "1"]
            env.append(("MOE_CACHE_CPU_MASK", hex(pmask)))
            say(f"njae: hybrid CPU: pinning llama-server threads to the performance cores (-C {hex(pmask)}); --no-pin to disable")
        ne = min(len(ecpus), 4)
        if ne and not stock and not a.no_ecores and not getattr(a, "exact", False) and not os.environ.get("MOE_CACHE_EXEC_ECORES"):      # rule 6: --exact turns it off
            env += [("MOE_CACHE_EXEC_ECORES", str(ne)), ("MOE_CACHE_ECORE_MASK", hex(sum(1 << c for c in ecpus)))]
            say(f"njae: expert executor will also use {ne} efficiency cores (--no-ecores to disable)")
    if not no_pin and machine.has_cpu_core() and not any(x in ("-C", "--cpu-mask", "-Cr", "--cpu-range") for x in extra):
        mask = machine.perf_core_mask()
        # Dense thread rule (laptop, Qwen3-14B with the FFN in RAM: +30-70 % decode): 8 decode threads on 4 P-cores with two cores left for the GPU driver. It only pays when part of the model
        # really runs on the CPU, i.e. the file does not fit the free GPU memory (then the dense route keeps FFN weights in RAM or --fit splits layers). A dense model that fits the GPU
        # runs entirely there: the decode thread is only a driver loop, so it keeps one thread per performance core. No GPU: the two cores are not needed for a driver either.
        # This branch is LINUX ONLY (/sys/devices/cpu_core, Intel hybrid CPUs): on Windows the hybrid branch above pins the performance cores / core groups and the dense decode
        # threads are llama.cpp's default; the +30-70 % was measured on Linux only and has no Windows measurement yet.
        dm = machine.dense_core_mask() if (dense and not a.cpu_only and dense_runs_on_cpu(a, model, machine)) else None
        if dm and not any(x in ("-t", "--threads") or x.startswith("--threads=") for x in extra):
            pinargs = ["-C", dm[0], "--cpu-strict", "1", "-t", str(dm[1])]
            if mask and not any(x in ("-tb", "--threads-batch", "-Cb", "--cpu-mask-batch") for x in extra):
                pinargs += ["-Cb", mask, "--cpu-strict-batch", "1", "-tb", str(bin(int(mask, 16)).count("1"))]       # prompt batches: one thread per performance core (8k chat, 14B: prompt 107 -> 143 tok/s, decode 9.6 -> 10.1; 12 batch threads no better)
            say(f"njae: hybrid CPU, dense model: {dm[1]} decode threads on both hardware threads of all performance cores but two (-C {dm[0]}), the GPU driver keeps the other two; "
                "one thread per hardware thread helps decode when part of the model runs on the CPU (laptop test); prompt batches keep one thread per performance core; --no-pin to disable")
        elif mask:
            pinargs = ["-C", mask, "--cpu-strict", "1"]
            say(f"njae: hybrid CPU: pinning llama-server threads to the performance cores (-C {mask}); --no-pin to disable")
    return pinargs


LLAMA_DEFAULT_BATCH = 2048      # llama-server's own -b when none is given (common/common.h n_batch)


def _num(v):
    return int(v) if str(v or "").isdigit() and int(v) > 0 else None


def user_batch_of(extra):
    """(your own batch size, where it came from): -b / --batch-size / --batch-size=N after --, else LLAMA_ARG_BATCH; (None, None) when you gave none."""
    b = _num(arg_after(extra, "-b", "--batch-size"))
    if b:
        return b, "-b"
    e = _num(os.environ.get("LLAMA_ARG_BATCH"))
    return (e, "LLAMA_ARG_BATCH") if e else (None, None)


def ran_ub(ub, b, ctx):
    """The micro-batch llama.cpp really runs (llama-context.cpp, b12969): n_batch = min(n_ctx, -b) for a causal model (every model the launcher plans), then
    n_ubatch = min(n_batch, -ub). ub / b: what the command gives (None: llama.cpp's defaults 512 / 2048); ctx 0 or None: not capped by the context."""
    n_b = b or LLAMA_DEFAULT_BATCH
    if ctx:
        n_b = min(int(ctx), n_b)
    return min(n_b, ub or 512)


def ub_of_cmd(cmd, ctx=None):
    """LAUNCHER-1480: the micro-batch a llama-server command really runs (ran_ub of its -ub, its -b or LLAMA_ARG_BATCH, and its -c or ctx), or None without a -ub."""
    ub = _num(arg_after(cmd, "-ub", "--ubatch-size"))
    if not ub:
        return None
    b = _num(arg_after(cmd, "-b", "--batch-size")) or _num(os.environ.get("LLAMA_ARG_BATCH"))
    return ran_ub(ub, b, _num(arg_after(cmd, "-c", "--ctx-size")) or ctx)


def batch_plan(a, extra, ctx):
    """LAUNCHER-1480 (Codex d061ace4 B1/M): the micro-batch you asked for and the one llama.cpp will run, decided BEFORE the plan sizes it and looks up records.
    Your -ub is --ub N or -ub / --ubatch-size(=N) after --; your batch size is -b / --batch-size(=N) after -- or LLAMA_ARG_BATCH, and it is never replaced. Without a
    batch size of yours the launcher adds -b equal to a -ub above llama.cpp's default 2048 (only then: below it the default already allows it). llama.cpp also caps
    the batch at the context size. Returns {"asked", "user_b", "b_src", "add_b", "eff", "cap"}: asked/eff None when no -ub was asked (the planner picks one); cap
    names what lowered it ("-b", "LLAMA_ARG_BATCH", "the context size") or None."""
    asked = _num(a.ub) if getattr(a, "ub", "auto") != "auto" else _num(arg_after(extra, "-ub", "--ubatch-size"))
    user_b, b_src = user_batch_of(extra)
    add_b = bool(asked and not user_b and asked > LLAMA_DEFAULT_BATCH)
    b = user_b or (asked if add_b else None)
    eff = ran_ub(asked, b, ctx) if asked else None
    cap = None
    if asked and eff < asked:
        cap = b_src if user_b and eff == user_b and (not ctx or user_b <= int(ctx)) else "the context size"
    return {"asked": asked, "user_b": user_b, "b_src": b_src, "add_b": add_b, "eff": eff, "cap": cap}


def user_batch_stage(extra, a=None, ctx=None):
    """LAUNCHER-1480: llama.cpp caps the micro-batch at the batch size (llama-context.cpp: n_ubatch = min(n_batch, n_ubatch)), so your own `-ub 4096` after -- with no
    -b ran at -ub 2048 without a word, while the plan sized and the load record keyed it as 4096 (the PC's MTP load of 2026-12-11 stored no buffers). For a -ub after --
    (any form) above 2048 and no batch size of yours (flag or LLAMA_ARG_BATCH) the launcher adds -b equal to it and says so; your own batch size is kept, and when it
    (or the context size) caps the -ub the line says which micro-batch llama.cpp will run, the one the plan sizes. --ub N is the launcher's own path (layers_stage).
    Edits extra in place; returns the line said, or None."""
    a = a or argparse.Namespace(ub="auto")
    ub = _num(arg_after(extra, "-ub", "--ubatch-size"))
    if not ub or getattr(a, "ub", "auto") != "auto":
        return None
    bp = batch_plan(a, extra, ctx)
    line = None
    if bp["add_b"]:
        extra += ["-b", str(ub)]
        line = (f"njae: your -ub {ub} is above llama.cpp's default batch size ({LLAMA_DEFAULT_BATCH}), which caps the micro-batch: -b {ub} added so llama.cpp "
                f"can run -ub {ub}" + (f" (it also caps the batch at the context size: it runs -ub {bp['eff']})" if bp["eff"] < ub else "") + "; give your own -b to change it")
    elif bp["cap"]:
        line = (f"njae: WARNING: your -ub {ub} is capped by {bp['cap']}" + (f" ({bp['user_b']})" if bp["cap"] != "the context size" else f" ({ctx})")
                + f": llama.cpp runs -ub {bp['eff']}, and the plan is sized for -ub {bp['eff']}" + (f"; set -b {ub} to run -ub {ub}" if bp["cap"] != "the context size" else ""))
    if line:
        say(line)
    return line


def layers_stage(a, extra, model, ctx, ncmoe, ncmoe_user, gcache, kv_q8, tuned, desk_kw, machine, ls=None, mm_bytes=0):
    """ENGINE-029, stage "micro-batch and static layers": -ub from the tuner (or the user), and without a GPU cache the number of static expert layers from the same decision (the planner alone assumes a small compute buffer, RESULTS 61); the hint for --fast=kv; the MTP warning for an --n-cpu-moe that puts more layers on the GPU than planned. Returns (ub as text, n_cpu_moe as text, whether the tuner had no GPU memory figure)."""
    ub = a.ub
    if ub == "auto":
        ub = "" if arg_after(extra, "-ub", "--ubatch-size") is not None else (str(tuned["ub"]) if tuned else "")      # any form of your -ub (Codex d061ace4 M)
    user_batch_stage(extra, a, ctx)
    if ub and ub != "auto":
        if not ub.isdigit():
            say("njae: --ub must be auto or a number")
        else:
            user_b, b_src = user_batch_of(extra)
            # LAUNCHER-1480 (Codex d061ace4 M): your own batch size (-b after --, LLAMA_ARG_BATCH) is never replaced by the launcher's
            extra += ["-ub", ub] + ([] if user_b else ["-b", str(max(int(ub), 2048))])
            eff = ran_ub(int(ub), user_b or max(int(ub), 2048), ctx)
            say(f"njae: micro-batch -ub {ub} (prompt processing; --ub N to change)" + (f"; llama.cpp runs -ub {eff} (capped by your {b_src} {user_b}" if user_b and eff == user_b and eff < int(ub)
                else f"; llama.cpp runs -ub {eff} (capped by the context size" if eff < int(ub) else "") + (")" if eff < int(ub) else ""))
    # without a GPU cache, take the static expert layers from the same decision as the micro-batch (the planner alone assumes a small compute
    # buffer and fills the card, so the long-prompt GPU block found no room next to -ub 2048: Flash-Next prefill 18 instead of 50+ tok/s)
    no_vram = bool(tuned) and any("no GPU memory information" in w for w in tuned.get("why", []))   # e.g. an integrated GPU: all experts stay on the CPU (tune says 999)
    if gcache == "off" and ncmoe_user is None and tuned is None and ncmoe != "999":
        say("njae: the GPU plan could not be made (model header or GPU memory unreadable): all experts stay on the CPU")
        ncmoe = "999"
    if gcache == "off" and ncmoe_user is None and tuned:
        # the one placement function (planner map fix 1): its answer always wins; the old shortcut kept planner/plan.py's 0 ("every expert fits") without checking
        ncmoe = str(tuned["n_cpu_moe"])
        if not kv_q8 and not a.fast and not kv_user_set(extra):
            # the hint is about an f16 KV cache the launcher chose: your own -ctk / -ctv (or LLAMA_ARG_CACHE_TYPE_K / _V) win over --fast=kv; one rule with the dense path (kv_user_set)
            try:
                from gguf_plan import fast_kv_hint, plan_free_bytes
                # LAUNCHER-1182 (b)+(c): the same free figure as the plan (plan_vram_bytes, the measured room when it is the smaller one, the projector's share off), through the one shared calculation
                h = fast_kv_hint(model, ctx, free=plan_free_bytes(plan_vram_bytes(a, machine), getattr(a, "room_gib", None) if a.vram else None, (mm_bytes + MMPROJ_VRAM_HEADROOM) if mm_bytes else 0)[0], ub=int(ub) if (ub or "").isdigit() else None, fit_params=plan_fit_params(ls),
                                 **({"reserve_gb": a.gpu_margin * 2**30 / 1e9} if a.gpu_margin is not None else ({"reserve_gb": desk_kw} if desk_kw else {})))
                if h:
                    say("njae: " + h)
            except Exception:
                pass
    # MTP's draft context needs GPU memory next to the layers; with more expert layers on the GPU than planned, llama.cpp over-commits the card
    # (it logs "failed to fit params to free device memory") and on Windows the spill then starves host memory: GGML_ASSERT(ctx->mem_buffer != NULL)
    # while creating the draft context (GLM on the PC, 41 and 43 CPU layers with MTP; the planned 45 loads, RESULTS 62). Same warning on Linux.
    if (ncmoe_user or "").isdigit() and not getattr(a, "floor_offset", None) and tuned and not no_vram and gcache == "off" and mtp_in_args(extra) and int(ncmoe_user) < int(tuned["n_cpu_moe"]) < 999:
        say(f"njae: WARNING: --n-cpu-moe {ncmoe_user} puts more expert layers on the GPU than planned ({tuned['n_cpu_moe']}) while MTP is on: "
            "MTP's draft context needs GPU memory too, and llama-server may abort at load (seen on GLM: GGML_ASSERT(ctx->mem_buffer != NULL)). "
            f"Use --n-cpu-moe {tuned['n_cpu_moe']} or more, or --no-mtp", err=True)
    return ub, ncmoe, no_vram


LOOP_OP_OFFLOAD_BUILD = 12642     # first llama.cpp release with PR 32807 (commit 5bacb7c = b12642, checked with the GitHub compare API 2026-11-23): before it, op-offload on a
                                  # looped model gives NaN / '!!!!' (INKLING-1250, upstream 32807 thread)
LOOP_UBS = (512, 256, 128)        # micro-batches tried for a looped model, largest first; 128 is the floor (the old fixed rule)
LOOP_RULE_UB = 128                # the looped-model rule's -ub without MOE_CACHE_LOOP_FIT (inkling_loop_stage), which the planner plans at (LAUNCHER-1303)
# PATCH-1336 (2026-12-03): llama.cpp's compact attention bias (#32740 op, #33053 Inkling graph, #33063 CUDA/HIP FA, #32898 Vulkan FA; the last one first in b12809) replaces the dense
# n_kv x n_tokens x n_head F32 bias, so a looped model no longer needs the small -ub. OPT-IN (MOE_CACHE_LOOP_UB=compact) until the PC pair passes and the owner makes it the default (R1).
LOOP_COMPACT_BIAS_BUILD = 12931   # the LOWEST build this was run on (the pin, laptop kill test); b12809..b12930 have the code but were never run here (R21 finding 4)
LOOP_COMPACT_MAX_UB = 1024        # the largest -ub measured with the compact bias (laptop RTX 4060 Vulkan, Inkling Q2_K_XL, 32k/64k, PATCH-1336 kill test; forecast). R19: never above it
LOOP_MAX_TENSOR_GIB = 2.0         # one bias tensor (ctx x ub x n_head x 4 B) must stay under this: Vulkan drivers often cap one allocation at 2-4 GiB (assumed, not read from the device)
# R19 source label (TOOLS-1309 c): this is an assumed constant (the low end of the 2-4 GiB range drivers are known to use, nothing measured on any device; maxMemoryAllocationSize is not queried),
# not a run-time input. Wherever the plan prints the cap it says so (LOOP_MAX_TENSOR_SRC)
LOOP_MAX_TENSOR_SRC = "our constant, assumed: low end of the 2-4 GiB Vulkan single-allocation range, not read from the device"

LOOP_KNOWN_ARCHS = ("inkling2_loop",)   # where the bias formula, the NaN rule and PR 32704 were seen; any other looped arch gets them as "assumed from Inkling 2" (printed)
_LS_BUILD = {}
_LS_BUILD_TEXT = {}     # the build line of each server (once per plan, see ls_build_cached)


def ls_build_cached(ls):
    """ls_build, asked once per llama-server path (it runs `--version`, up to 20 s)."""
    if ls not in _LS_BUILD:
        _LS_BUILD[ls] = ls_build(ls)
        note = ls_build_note(ls) if ls in _LS_BUILD_SRC else ""
        if note:            # critic b0985538 L4: said once for the server this start uses, so every rule that reads the number (looped -ub, LOOP_FIT, hybrid CUDA) has its source
            b = _LS_BUILD[ls]
            _LS_BUILD_TEXT[ls] = f"njae: llama-server build {'b' + str(b) if b else 'unknown'}{note}"
            if not getattr(_TL, "plan_root", None):
                say(_LS_BUILD_TEXT[ls])                  # asked outside a plan: said once, as before
    root = getattr(_TL, "plan_root", None)
    if root and ls in _LS_BUILD_TEXT and ls not in root[2]:
        # inside a plan: once per plan, into the outermost plan's own lines, printed if that plan prints; a first ask in a quiet sub-plan (the floor's twin, its
        # re-plans) no longer loses it, and a second plan in one process (--plan-json after --dry-run in the tests) has it too (LAUNCHER-1728 1a)
        root[2].add(ls)
        root[0].append((_LS_BUILD_TEXT[ls], False))
        if not root[1]:
            print(_LS_BUILD_TEXT[ls], flush=True)
    return _LS_BUILD[ls]


def loop_meta(model):
    """(arch, n_layers, loop_start, loop_end, loop_count, n_head) of a looped model: any architecture whose GGUF header carries <arch>.loop.start / .loop.end / .loop.count
    with count > 1 and a range inside the layers (Inkling 2 Mini today: inkling2_loop, 6..18 x 3). None for every other model or an unreadable header. Nothing is keyed
    on a model or architecture name (owner 2026-11-23: more looped models are coming)."""
    try:
        from gguf_plan import read_meta
        m = read_meta(model_parts(model)[0])
        arch = m.get("general.architecture") or ""
        if not arch or arch + ".loop.count" not in m:
            return None
        n_l, ls_, le_, cnt = int(m[arch + ".block_count"]), int(m[arch + ".loop.start"]), int(m[arch + ".loop.end"]), int(m[arch + ".loop.count"])
        if cnt <= 1 or not 0 <= ls_ < le_ <= n_l:
            return None
        h = m.get(arch + ".attention.head_count")
        n_head = max(int(x) for x in h) if isinstance(h, (list, tuple)) and h else int(h or 0)
        return arch, n_l, ls_, le_, cnt, n_head
    except Exception:
        return None


def loop_first_order(n_l, ls_, le_):
    """Layer order for putting weights in RAM on a looped model: the once-used layers first (from the back), then the loop layers (from the back), so the layers that run
    loop.count times per token stay on the GPU longest. Used for a dense looped model's FFN weights (dense_ffn_override); MoE experts keep inkling_loop_stage's own order
    (once-used from the front), unchanged since it was measured (1.40x, laptop)."""
    once = [i for i in range(n_l - 1, -1, -1) if not ls_ <= i < le_]
    return once + list(range(le_ - 1, ls_ - 1, -1))


RECURRENT_KEYS = (".ssm.inner_size", ".full_attention_interval", ".shortconv.l_cache", ".wkv.head_size")


def model_type(model):
    """The model's type, read ONCE from the GGUF header (engine-review-2 2026-11-23, R19): dense or MoE (expert tensors in the layout), looped (loop_meta), recurrent or
    conv state (one of RECURRENT_KEYS present), an MTP head (blk.N.nextn.* with experts). -> dict(dense, n_layers, loop, recurrent_key, mtp_blocks, line) or None when the header
    cannot be read. `line` is the one plan line, with its source."""
    try:
        planner_path()
        from gguf_plan import model_layout, read_meta
        lay = model_layout(model)
        m = read_meta(model_parts(model)[0])
    except Exception:
        return None
    dense = not lay["n_layers"] or not lay["expert_bytes_per_layer"]
    arch = m.get("general.architecture") or "?"
    lm = loop_meta(model)
    rec = next((arch + k for k in RECURRENT_KEYS if arch + k in m), None)
    n_l = int(m.get(arch + ".block_count") or lay["n_layers"] or 0)
    mtp_n = lay.get("mtp_head_blocks", 0)
    if not mtp_n:
        try:            # LAUNCHER-1641 / TOOLS-1642 item 7: a dense model's head has no experts, so count blk.N.nextn.* blocks too
            from gguf_plan import mtp_layers
            mtp_n = mtp_layers(model)[0] or lay.get("mtp_blocks", 0)
        except Exception:
            mtp_n = lay.get("mtp_blocks", 0)
    parts = [f"{'dense' if dense else 'MoE'} ({n_l} layers{'' if dense else ', ' + str(lay['n_layers']) + ' with experts'})",
             f"looped: layers {lm[2]}-{lm[3] - 1} x{lm[4]}" if lm else "looped: no",
             f"recurrent/conv state: yes ({rec})" if rec else "recurrent/conv state: no",
             (f"MTP head: {mtp_n} block(s)" if mtp_n else "MTP head: none")]
    return {"dense": dense, "n_layers": n_l, "loop": lm, "recurrent_key": rec, "mtp_blocks": lay.get("mtp_blocks", 0), "mtp_head_blocks": mtp_n,
            "line": f"njae: model type: arch {arch}, " + ", ".join(parts) + " (source: the GGUF header: tensor layout and " + (f"{arch}.loop.*" if lm else "metadata") + " keys)"}


def loop_compute_mib(ctx, ub, n_head, staged_bytes):
    """Our estimate (errs high) of the GPU compute buffer of a looped model at this context and micro-batch, without llama.cpp's compact bias (PR 32740 is not in b12669 and older; on b12931+ NJAE_LOOP_UB=compact plans with gguf_plan.loop_compact_mib instead):
    the relative-position bias is a dense n_kv x n_tokens x n_head F32 tensor and two of them are alive at once (2 x 32768 x 512 x 24 x 4 B = 3 GiB vs 2.8 GiB measured at
    32k -ub 512, INKLING-1243, laptop), plus the normal-model buffer at -ub 512 from our table, plus what op-offload stages (staged_bytes)."""
    from gguf_plan import loop_base_mib
    return 2 * ctx * ub * max(n_head, 1) * 4 / 1048576 + loop_base_mib(ctx, ub) + staged_bytes / 1048576


LOOP_COMPACT_DEFAULT_ON = True    # DEFAULTS-1613 (owner 2026-12-21: every built speed feature on for users): MOE_CACHE_LOOP_UB=compact is the default wherever its own check passes (was opt-in until the PC pair);
                                  # MOE_CACHE_LOOP_UB=dense, --exact or --cpu-only turn it off. Where the stock-engine compact default (loop_default_on) applies, that rule plans first


def loop_compact_switch():
    """-> (on, asked): NJAE_LOOP_UB=compact asks for it; unset = LOOP_COMPACT_DEFAULT_ON; any other value (dense) = off."""
    v = os.environ.get("MOE_CACHE_LOOP_UB", "").strip().lower()
    return (v == "compact" or (not v and LOOP_COMPACT_DEFAULT_ON)), v == "compact"


def loop_compact_ub(a, ls, extra=None, lm=None):
    """PATCH-1336: (on, why) for the compact-bias micro-batch rule. On with NJAE_LOOP_UB=compact or, since DEFAULTS-1613, by default (NJAE_LOOP_UB=dense = off), flash attention not off, a llama-server build >= LOOP_COMPACT_BIAS_BUILD (`--version`,
    read at run time) and a Vulkan device listing (`--list-devices`). R19 scope: only Vulkan was measured (laptop kill test); CUDA also has the indexed bias in that build
    but was never run with it, so a CUDA-only listing keeps the dense-bias rule (critic 945089f8 finding 3). why = the plan line's source, None when the switch is not set. Cached on `a` (the planner and the stage ask it)."""
    if getattr(a, "_loop_compact", None) is not None:
        return a._loop_compact
    r = (False, None)
    want, asked = loop_compact_switch()
    if want and not (getattr(a, "exact", False) or getattr(a, "cpu_only", False)):
        build = ls_build_cached(ls) if ls else None
        if not build or build < LOOP_COMPACT_BIAS_BUILD:
            r = (False, (f"llama-server build {build}" if build else "llama-server build unknown") + f" is older than b{LOOP_COMPACT_BIAS_BUILD}, the first build the compact bias was run on: the dense-bias rule stays")
            if not build and not asked and getattr(a, "vulkan_listing", False) and lm and lm[0] in LOOP_KNOWN_ARCHS:     # LAUNCHER-1646: never a silent fallback
                say("njae: looped model: the compact-bias micro-batch needs llama.cpp b" + str(LOOP_COMPACT_BIAS_BUILD) + "+, and this llama-server's build is unknown"
                    + ls_build_note(ls) + f"; the older dense-bias rule (-ub {LOOP_RULE_UB}, slower prompts) stays")
        elif not getattr(a, "vulkan_listing", False):
            r = (False, "the device list shows no Vulkan device; the compact bias was measured only on Vulkan (CUDA: not measured): the dense-bias rule stays")
        elif not asked and (flash_attn_off(extra or []) or getattr(a, "fa_off", False)):
            r = (False, None)          # the compact bias exists only inside flash attention
        elif not asked and not (lm and lm[0] in LOOP_KNOWN_ARCHS):
            r = (False, None)          # llama.cpp builds the compact bias in the Inkling 2 graph (#33053); another looped architecture may still build the dense one
        elif not asked and (loop_fit_on() or not loop_compact_sizing_on() or getattr(a, "loop_ub_over", False)
                            or (str(getattr(a, "ub", "auto")).isdigit() and int(a.ub) > LOOP_COMPACT_MAX_UB)):       # loop_ub_over: your -ub after -- (extra here may hold the launcher's own -ub)
            r = (False, None)          # their own rules (MOE_CACHE_LOOP_FIT, MOE_CACHE_LOOP_COMPACT_SIZING=0), or your -ub above the largest measured (no compact figure there)
        else:
            r = (True, ("NJAE_LOOP_UB=compact" if asked else "the compact-bias micro-batch (on by default, NJAE_LOOP_UB=dense turns it off; measured on one laptop only, forecast)")
                       + f" and llama-server b{build}{ls_build_note(ls)} has the compact attention bias (llama.cpp #32740/#33053, in flash attention on "
                       f"Vulkan), so no dense bias buffer: the planner's -ub, at most {LOOP_COMPACT_MAX_UB} (the largest measured, laptop forecast)")
        if not asked and not r[0]:
            r = (False, None)          # the default that does not apply here says nothing (CUDA, an older build): the old rule stays, as before
    a._loop_compact = r
    return r


def loop_autotune_locks(a):
    """The dims the auto-tuner leaves alone for a looped model (printed in its 'left alone' line). loop-speed-1 critic: -ub and placement of the compact-bias default and
    NJAE_LOOP_FIT come from the bias estimate (the probe's short prompt never sees the bias); with the -ub 256 step that keeps -ub at 256, where the plan was checked.
    INKLING-1250 (critic d14a8412 M4): the plugin path's compact sizing plans the compute buffer at -ub 128 only, so a -ub 256 probe (r3b's 'ub256' candidate) would need
    about twice that buffer, which the plan did not keep: -ub is locked there too."""
    out = {}
    if getattr(a, "loop_locked", False):
        out["ub"] = "set by the looped-model rule (relative-position bias)" + (f"; the -ub {a.loop_ub_step} step" if getattr(a, "loop_ub_step", None) else "")
        out["ncmoe"] = "set by the looped-model rule (placement)"
    elif getattr(a, "loop_rule_compact", False):
        out["ub"] = f"set by the looped-model rule: the plan sized the compact-bias compute buffer at -ub {LOOP_RULE_UB} only (NJAE_LOOP_COMPACT_SIZING=0 for the old sizing)"
    return out


def loop_compact_sizing_on():
    """INKLING-1250 (main38 12-11): the compact-bias sizing of the plugin path's old looped rule (loop_rule_compact); NJAE_LOOP_COMPACT_SIZING=0/false/no/off turns it off."""
    return os.environ.get("MOE_CACHE_LOOP_COMPACT_SIZING", "").strip().lower() not in ("0", "false", "no", "off")


def loop_rule_compact_why(a, extra, ls, lm, over_ok=False):
    """(on, why_off): on = loop_rule_compact. why_off names the switch that kept the old dense-bias sizing when the hardware scope holds (a known looped arch on a Vulkan
    llama-server >= LOOP_COMPACT_BIAS_BUILD), else None (out of scope: nothing to say). INKLING-1250 critic d14a8412 (R22): the skip is printed, not silent."""
    if not lm or lm[0] not in LOOP_KNOWN_ARCHS or not getattr(a, "vulkan_listing", False):
        return False, None
    build = ls_build_cached(ls) if ls else None
    if not (build and build >= LOOP_COMPACT_BIAS_BUILD):
        return False, None
    mine = str(getattr(a, "ub", "auto"))
    for cond, why in ((getattr(a, "exact", False), "--exact"), (getattr(a, "cpu_only", False), "--cpu-only"), (loop_fit_on(), "NJAE_LOOP_FIT=1"),
                      (os.environ.get("MOE_CACHE_LOOP_UB", "").strip(), "--no-loop-compact" if getattr(a, "no_loop_compact", False) else "NJAE_LOOP_UB is set"), (flash_attn_off(extra), "flash attention is off (the compact bias exists only inside it)"),
                      (not loop_compact_sizing_on(), "NJAE_LOOP_COMPACT_SIZING=0"),
                      ((not over_ok) and (getattr(a, "loop_ub_over", False) or (mine.isdigit() and int(mine) > LOOP_COMPACT_MAX_UB)), f"your -ub is above {LOOP_COMPACT_MAX_UB} (no compact figure there)")):
        if cond:
            return False, why
    return True, None


def loop_rule_compact(a, extra, ls, lm):
    """INKLING-1250 (12-11, review F9): the old looped-model rule (-ub LOOP_RULE_UB, the plugin engine) on a llama-server that builds the compact relative-position bias: a
    Vulkan listing, build >= LOOP_COMPACT_BIAS_BUILD, flash attention not off, a known looped architecture. Not with --exact, --cpu-only, NJAE_LOOP_FIT, NJAE_LOOP_UB
    or NJAE_LOOP_COMPACT_SIZING=0 (their own rules), and not for a -ub of yours above LOOP_COMPACT_MAX_UB (no compact figure there)."""
    return loop_rule_compact_why(a, extra, ls, lm)[0]


LOOP_DEFAULT_UB = 512             # INKLING-1250 (2026-12-05): the micro-batch of the compact-bias default. PC RX 9070 XT, Inkling 2 Mini UD-IQ4_XS 64k, b12969, screen: -ub 1024 +
                                  # op-offload prompt 3.3x, decode -3.25 % (one more CPU layer), forecast; 512 keeps the compute buffer under the old plan's


def flash_attn_off(extra):
    """Your own flags after `--` that switch flash attention off (the compact bias exists only inside llama.cpp's flash attention)."""
    return fa_value(extra) in ("off", "0", "false", "disabled")


def loop_default_on(a, extra, model, ls, stock):
    """INKLING-1250 (2026-12-05): the default for a looped model of a known architecture on the stock engine, a Vulkan llama-server of build >= LOOP_COMPACT_BIAS_BUILD with flash
    attention on: llama.cpp builds the compact relative-position bias there, so the plan is made for it (-ub LOOP_DEFAULT_UB), op-offload is on with room for its copies, and the
    auto-tuner leaves -ub and the placement alone. R19: only the measured scope. Off: --exact, --cpu-only, NJAE_LOOP_UB (dense = the old rule, compact = the earlier
    opt-in), NJAE_LOOP_FIT, your own -ub above LOOP_COMPACT_MAX_UB (the plan reserves no room for op-offload's copies there), any other backend, engine, architecture or build."""
    if getattr(a, "exact", False) or getattr(a, "cpu_only", False) or not stock or loop_fit_on() or os.environ.get("MOE_CACHE_LOOP_UB", "").strip() or flash_attn_off(extra):
        return False
    mine = str(getattr(a, "ub", "auto"))
    if getattr(a, "loop_ub_over", False) or (mine.isdigit() and int(mine) > LOOP_COMPACT_MAX_UB):
        return False
    if not getattr(a, "vulkan_listing", False):
        return False
    mt = getattr(a, "model_type", None)
    lm = mt.get("loop") if isinstance(mt, dict) else loop_meta(model)
    if not lm or lm[0] not in LOOP_KNOWN_ARCHS or (isinstance(mt, dict) and mt.get("dense")):
        return False
    build = ls_build_cached(ls) if ls else None
    return bool(build and build >= LOOP_COMPACT_BIAS_BUILD)


LOOP_SWITCH_MAX_CTX = 65536   # INKLING-1250: up to the context measured at PC 64k: no loop layer on the CPU
LOOP_SWITCH_WIDE_CTX = 131072     # INKLING-1250, 128k scope (PC A B B A 2026-12-06): above 64k and up to here only the measured layout (loop_wide_layout)
LOOP_WIDE_ARCHS = ("inkling2_loop",)   # the only architecture the wide tier was run on: no "assumed" ones here (R19)


def loop_wide_ctx(ctx):
    """A context above the 64k tier and inside the 128k one."""
    return str(ctx or "").isdigit() and LOOP_SWITCH_MAX_CTX < int(ctx) <= LOOP_SWITCH_WIDE_CTX


def loop_wide_layout(n_layers, loop_start, loop_end):
    """INKLING-1250 (128k): the CPU expert layers of the measured run (PC, Inkling 2 Mini at 131072: 0-7,18-23): every once-used layer and the first two loop layers."""
    return sorted([i for i in range(n_layers) if not loop_start <= i < loop_end] + [loop_start, loop_start + 1])


def loop_stage_headroom(tuned, free_mib, source, expert_bytes, cpu_layers, loop_range, fit=False):
    """INKLING-1250 (128k): may op-offload run on this layout although the plan kept no room for its copies? Run-time figures only (R19): the planner's free GPU figure minus
    the plan's GPU total (weights, KV, compute buffer, overhead from the plan's own inputs, plus the experts of every layer not on the CPU) must be at least the largest
    CPU-held layer's experts (the copy, sized as the planner sizes it) plus the memory the plan keeps free for other programs: what the measured run had. The launcher's other
    staging estimate (inkling_loop_stage) counts every CPU-held loop layer's experts together; in the measured layout the bar above is larger than that sum too (668 + 477 =
    1145 MiB against 547 + 547 = 1094 MiB on Inkling 2 Mini), and the line says which way it is. Evidence for the copy's size (owner-approved decision, main38 12-06): measured on our test PC (A B B A records): the GPU held 13251 MiB (adapter peak 14380 minus 1129 idle) against the plan's 12708 MiB, i.e. about 543 MiB beyond the plan, copies and any estimate error together, under the 668 MiB this bar reserves; the 1094 MiB figure counts both loop layers, errs high and was never measured. Returns
    (ok, the sum in words); a missing figure is a no."""
    rows = {r.get("setting"): r.get("value") for r in (tuned or {}).get("inputs", [])}
    keys = ("gpu_weights_mib", "gpu_kv_mib", "gpu_compute_mib", "gpu_overhead_mib", "gpu_reserve_mib")
    if not free_mib or not expert_bytes or not cpu_layers or any(i not in expert_bytes for i in cpu_layers) or any(not isinstance(rows.get(k), (int, float)) for k in keys):
        return False, "the planner's free GPU figure or the plan's GPU sizes are not known"
    draft = rows.get("mtp_draft_mib") if isinstance(rows.get("mtp_draft_mib"), (int, float)) else 0      # not on today's looped model; counted if a plan ever has it
    total = sum(rows[k] for k in keys[:4]) + draft + sum(b for i, b in expert_bytes.items() if i not in cpu_layers) / 2**20
    copy, keep = max(expert_bytes[i] for i in cpu_layers) / 2**20, rows["gpu_reserve_mib"]
    both = sum(expert_bytes[i] for i in cpu_layers if loop_range[0] <= i < loop_range[1]) / 2**20
    left = free_mib - total
    if fit:
        # INKLING-1250 critic m-4 (12-11): with the compute buffer sized by the PC fit of its recorded loads (gguf_plan.loop_compact_fit_mib) the plan of the measured run is
        # 12087 MiB, not 12708: the GPU then held about 1164 MiB beyond the plan (13251), more than the largest layer's 668. The 543 MiB above was measured against a compute
        # buffer counted 2.2-4.7x too high. What the run held beyond the plan matches op-offload copying the experts of BOTH CPU-held loop layers (1094 MiB, PR 32807 copies every
        # expert of a host weight shared by several nodes), so the bar counts both, plus the plan's reserve for other programs.
        need = max(copy, both) + keep
        text = (f"free GPU figure {free_mib:.0f} MiB ({source or 'source not recorded'}) minus the plan's GPU total {total:.0f} MiB (planner: weights, KV, compute buffer by our "
                f"PC's fit of its recorded loads, overhead, experts on the GPU" + (f", a {draft:.0f} MiB MTP draft" if draft else "") + f") leaves {left:.0f} MiB; needed: "
                f"{max(copy, both):.0f} MiB (the experts of both CPU-held loop layers, which op-offload copies, file header) + {keep:.0f} MiB (the plan's reserve for other "
                f"programs) = {need:.0f} MiB; on our test PC the GPU held about 1164 MiB more than this plan's sizing during the measured run (13251 against 12087 MiB, 13.57 GiB room)")
        return left >= need, text
    text = (f"free GPU figure {free_mib:.0f} MiB ({source or 'source not recorded'}) minus the plan's GPU total {total:.0f} MiB (planner: weights, KV, compute buffer, "
            f"overhead, experts on the GPU" + (f", a {draft:.0f} MiB MTP draft" if draft else "") + f") leaves {left:.0f} MiB; needed: {copy:.0f} MiB (the largest CPU-held "
            f"layer's experts, file header) + {keep:.0f} MiB (the plan's reserve for other programs) = {copy + keep:.0f} MiB")
    text += (f", {'which also covers' if copy + keep >= both else 'which is less than'} the experts of both CPU-held loop layers together ({both:.0f} MiB, an estimate that errs high, never measured); "
             "on our test PC the GPU held about 543 MiB more than the plan during the measured run (copies and estimate error together; 13251 against 12708 MiB), under the " + f"{copy:.0f} MiB reserved here")
    return left >= copy + keep, text


def loop_keeps_stock(a, extra, model, ls, listing, machine, ctx=None):
    """INKLING-1250 (PC 2026-12-05, RX 9070 XT 16 GB, Inkling 2 Mini UD-IQ4_XS, 64k 6-turn, patched kit 4953f51f, warm start then A B B A, n=2 = forecast): a looped model that fits
    in RAM went to the plugin's executor (plugin_for_partial_offload), where the compact-bias default (loop_default_on) never applies: -ub 256, 13 CPU layers, no op-offload,
    386.5 / 31.62 tok/s. Plain llama-server with the default: -ub 512, op-offload, 10 CPU layers, 763.9 / 36.20 (prompt +97.7 %, decode +14.5 %). So a looped model whose
    default applies on the stock engine stays on the stock engine. Only reached when the model fits in RAM (the caller's stock decision); --always-plugin, --exact,
    NJAE_LOOP_UB and every other case outside loop_default_on keep the old engine choice."""
    if not getattr(a, "loop_armed", False):
        return False                               # only inside _loop_switch_plan's checked pass (fail closed: a direct call or an unchecked path keeps the old choice)
    if getattr(a, "long_prompt", False) or prompt_offload_wanted(os.environ.get("MOE_CACHE_PROMPT_OFFLOAD")):
        a.loop_switch_why = "your --long-prompt / NJAE_PROMPT_OFFLOAD asks for the plugin's prompt paths"
        return False                               # your --long-prompt / prompt offload asks for the plugin's prompt paths: the old engine choice
    own = ("--n-cpu-moe", "-ncmoe", "--cpu-moe", "-cmoe", "-ot", "--override-tensor")
    if str(getattr(a, "gpu_cache", "") or "") not in ("", "auto") or getattr(a, "n_cpu_moe", None) or any(x in own or x.startswith(tuple(o + "=" for o in own)) for x in extra):
        a.loop_switch_why = "your --gpu-cache, --n-cpu-moe or -ot: not the measured placement"
        return False                               # critic c6755b25 N3/N4: your --gpu-cache, --n-cpu-moe or -ot: not the measured placement, the old engine choice
    if not loop_meta(model) or getattr(a, "multi_gpu", False) or getattr(a, "loop_no_switch", False):
        a.loop_switch_why = "--multi-gpu (one GPU was measured)" if getattr(a, "multi_gpu", False) else "not a looped model here"
        return False                               # --multi-gpu: not the measured scope (one GPU); loop_no_switch: _loop_switch_plan found the stock plan outside it
    if not str(ctx or "").isdigit() or int(ctx) > LOOP_SWITCH_WIDE_CTX:
        a.loop_switch_why = f"context {ctx} is above the measured {LOOP_SWITCH_WIDE_CTX}"
        return False                               # above 64k the checked pass decides: only the measured 128k placement keeps the switch
    ub_asked = a.ub if str(getattr(a, "ub", "auto")) != "auto" else arg_after(extra, "-ub", "--ubatch-size")
    a.loop_ub_over = str(ub_asked or "").isdigit() and int(ub_asked) > LOOP_COMPACT_MAX_UB      # the same rule tune_launch applies later (critic c6bcca23: stale here before)
    try:
        dl = listing if listing is not None else machine.list_devices(ls)
    except Exception:
        a.loop_switch_why = "the llama-server device list could not be read"
        return False
    a.vulkan_listing = vulkan_listing(dl)          # set again after the memory stage from the same listing
    if not loop_default_on(a, extra, model, ls, True):
        a.loop_switch_why = ("the compact-bias default does not apply (needs a Vulkan llama-server of b" + str(LOOP_COMPACT_BIAS_BUILD) + "+ with flash attention on, a known looped "
                             "architecture, and no --exact, --cpu-only, NJAE_LOOP_UB, NJAE_LOOP_FIT or -ub of yours above " + str(LOOP_COMPACT_MAX_UB) + ")")
        return False
    a.loop_switched = True                     # the line is printed by _loop_switch_plan after the plan, with the real -ub, only when the switch is kept
    return True


def loop_stage_bytes(model):
    """The bytes op-offload copies to the GPU while only once-used layers are on the CPU: the largest once-used layer's experts (file header). 0 when unreadable."""
    lm = loop_meta(model)
    if not lm:
        return 0
    try:
        from gguf_plan import model_layout
        by = model_layout(model_parts(model)[0]).get("expert_bytes_by_layer") or {}
    except Exception:
        return 0
    return max((b for i, b in by.items() if not lm[2] <= i < lm[3]), default=0)


def loop_fit_on():
    """NJAE_LOOP_FIT=1/true/yes/on: the opt-in looped-model fit (op-offload by build, -ub sized to the budget, decisions at nothing-on-the-CPU and dense placements)."""
    return os.environ.get("MOE_CACHE_LOOP_FIT", "").strip().lower() in ("1", "true", "yes", "on")


def _cap_skip(ctx_n, pick, n_head, st, ub, fits):
    """TOOLS-1309 (critic): the plan line names the assumed per-tensor cap when it is what kept a larger -ub out."""
    big = [u for u in LOOP_UBS if pick < u <= int(ub) and not loop_tensor_ok(ctx_n, u, n_head) and fits(u, st, cap=False)]
    return (f"; -ub {big[0]} was skipped: its bias tensor passes the {LOOP_MAX_TENSOR_GIB:g} GiB per-tensor cap ({LOOP_MAX_TENSOR_SRC})") if big else ""


def loop_tensor_ok(ctx, ub, n_head):
    """One bias tensor under LOOP_MAX_TENSOR_GIB."""
    return ctx * ub * max(n_head, 1) * 4 <= LOOP_MAX_TENSOR_GIB * 2**30
