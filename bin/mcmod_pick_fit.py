# mcmod_pick_fit: part of bin/moe_cache_pick.py (fit, recommend, download command, settings, the pick command; CLEANUP-1709 P1), run into its globals
def fit(spec, k, ctx, use, local=None):
    """THE fit rule: does model k run on this machine at context `ctx` for `use` (agents | chat | docs)? -> {"verdict": "fits" | "tight" | "no",
    "reason": text, "reasons": [text]}. Built from the launcher's own numbers, not new arithmetic: the memory the server may use (spec["ram_cap"] =
    mem_cap(): RAM minus max(4 GiB, 12.5 %)), the stock-or-plugin rule (moe_cache.decide: file + STOCK_HEADROOM fits the cap = stock llama-server),
    the planner's KV size (kv_estimate -> gguf_plan.kv_bytes) and the VRAM margin of the tuner. The thresholds come from the catalogue's "fit" block.
      no    it will not run or not usefully: llama-server too old, bigger than the memory and below the model's floor (RAM, VRAM), on a hard disk, the
            KV cache alone does not fit, or the model is marked not for this use
      tight it runs, but outside what we measured: the PC is smaller than every machine measured, the context is longer than the longest measured,
            this use or the drive type is untested, or model + KV is more than RAM cap + VRAM
      fits  none of the above."""
    e = CAT[k]
    f = e["fit"]
    local = spec.get("local") if local is None else local
    cap = (spec.get("ram_cap") or 0) / 1e9
    vram = (spec.get("vram") or 0) / GIB
    size = size_of(k, local or {})
    stock = size + mc.STOCK_HEADROOM <= cap * 1e9
    no, tight = [], []
    if use in e["avoid_uses"]:
        no.append(f"not for {USE_SHORT[use]}: {e['name'].split(' ')[0]} is for {' and '.join(e['uses'])} only")
    elif use not in e["uses"]:
        tight.append(f"not tested for {USE_SHORT[use]}")
    build, mb = spec.get("llama_build"), f.get("min_build")
    if mb and build is not None and build < mb:
        no.append(f"your llama-server is b{build}, this model needs b{mb} or newer")
    elif mb and build is None:
        tight.append(f"your llama-server's build could not be read (this model needs b{mb} or newer)")
    if not stock:
        sc = f.get("small_ctx_floor")
        if f.get("stock_only"):
            no.append(f"{size / 1e9:.0f} GB does not fit in the {cap:.0f} GB the server may use, and this model is only suggested where it fits")
        elif spec.get("disk_kind") == "HDD":
            no.append(f"{size / 1e9:.0f} GB is bigger than the {cap:.0f} GB the server may use and the models are on a hard disk (experts are read from the drive all the time)")
        elif cap < f.get("min_cap_gb", 0):
            if sc and ctx <= sc["ctx"] and cap >= sc["min_cap_gb"]:
                tight.append(f"only {cap:.0f} GB for the server: works for context up to {sc['ctx']} and {sc['note']}")
            else:
                no.append(f"needs a server memory of {f['min_cap_gb']} GB or more, you have {cap:.0f} GB")
        elif f.get("needs_ssd") and spec.get("disk_kind") != "SSD":
            tight.append("could not tell whether the models' drive is an SSD; this model reads most of itself from the drive")
        elif f.get("needs_ssd_if_oversize") and spec.get("disk_kind") is None:
            tight.append("could not tell whether the models' drive is an SSD (bigger than memory: experts are read from it)")
        if vram < f.get("min_vram_gib", 0):
            no.append(f"needs a GPU with {f['min_vram_gib']} GiB or more, you have {vram:.0f} GiB")
    kv = kv_estimate(k, ctx, (local or {}).get(k))["bytes"]
    margin = float(spec["gpu_margin"]) if spec.get("gpu_margin") is not None else GPU_MARGIN_GIB
    avail = cap * 1e9 + (max(0.0, vram - margin) * GIB if vram else 0.0)
    if kv > avail:
        no.append(f"the KV cache alone at context {ctx} ({kv / 1e9:.1f} GB) is more than the {avail / 1e9:.0f} GB of RAM cap + VRAM")
    elif stock and size + kv > avail:
        tight.append(f"model {size / 1e9:.1f} GB + KV cache {kv / 1e9:.1f} GB at context {ctx} is more than RAM cap + VRAM ({avail / 1e9:.0f} GB)")
    tested = f.get("ctx_tested_max", 0)
    if ctx > tested:
        tight.append(f"context {ctx} is longer than any we ran it at ({tested})" if tested else "we have never run it")
    if not no:
        done = [x for x in measured_for(k, vram, cap) if x[0].get("covers_fit", True)]      # --fast numbers (approximate) do not make a machine class tested
        if not e["measured"]:
            tight.append("no measurement of it at all")
        elif not done:
            tight.append("measured only on bigger machines than yours (" + ", ".join(sorted({CATALOGUE['machines'][r['machine']]['name'].split(':')[0] + ' ' + str(CATALOGUE['machines'][r['machine']]['vram_gib']) + ' GiB GPU' for r in e['measured']})) + "): untested on this class of machine")
    verdict = "no" if no else "tight" if tight else "fits"
    reasons = no or tight or [("stock llama.cpp: " if stock else "through moe-cache: ") + f"model {size / 1e9:.1f} GB + KV cache {kv / 1e9:.1f} GB at context {ctx}, RAM cap {cap:.0f} GB + VRAM {vram:.0f} GiB; measured on a machine like this one"]
    return {"verdict": verdict, "reason": "; ".join(reasons), "reasons": reasons}


def recommend(spec, use, model=None):
    """One recommendation for `use` (agents | chat | docs) on the machine `spec` (machine_specs()). Returns
    {id, name, file, ctx, args, measured, untested, why[], warnings[], alternatives[{id, name, why}], local, download, memory}.
    model: a candidate id the user chose instead: it is used as asked and only warned about (too big for the memory or the disk, old llama.cpp,
    hard disk), never refused."""
    if use not in USES:
        raise ValueError(f"use: one of {', '.join(USES)}")
    cap = (spec.get("ram_cap") or 0) / 1e9                       # what the whole server may use (RAM minus max(4 GiB, 12.5 %)), GB
    vram = snap_gib((spec.get("vram") or 0) / GIB)
    local = spec.get("local") or {}
    hdd = spec.get("disk_kind") == "HDD"
    build = spec.get("llama_build")
    free = spec.get("disk_free")
    warn = []

    def fits(k):           # the launcher's own rule (moe_cache.decide): stock llama-server when model + 1.5 GB fits, else the plugin
        return size_of(k, local) + mc.STOCK_HEADROOM <= cap * 1e9

    partial = spec.get("partial") or {}

    def free_for(k):       # free disk where the download of k goes: the disk of its partial set's folder when the spec read it (critic MA1), else the model folder's disk
        f_ = (spec.get("partial_free") or {}).get(k)
        if f_ is None and not partial.get(k):
            f_ = spec.get("download_free")          # free disk where a fresh download really goes (~/models), which can be another drive than the first model folder (critic)
        return f_ if f_ is not None else free

    def where(k):      # the folder whose free disk free_for(k) measured
        return partial.get(k) or spec.get("download_path") or spec.get("disk_path")

    def placeable(k):      # already here, or enough free disk for what is still to fetch (2 GB to spare, or the model's own minimum); unknown free disk does not block
        f_ = free_for(k)
        return k in local or f_ is None or f_ >= need_free(k, partial.get(k))

    def drive_ok(k):       # a model bigger than memory reads experts from the drive all the time: not from an HDD
        return fits(k) or not hdd

    def ds_ok():           # DeepSeek-V4.1-Flash: llama.cpp b11870+, 240 GB free (or already here) and a drive known to be an SSD (110 GB of it is read from the drive)
        return (build is None or build >= DSV4_BUILD) and placeable("deepseek-v41-flash") and spec.get("disk_kind") == "SSD"

    def bolt_ok():
        return build is None or build >= BOLT_BUILD

    R = []     # candidate rules in order: (id, condition, ctx, measured text or None = untested here, why)
    if use == "agents":
        R += [("bolt", fits("bolt") and vram >= 12 and bolt_ok(), 131072,
               f"{PC}: an OpenCode session measured (speed figures follow in a later release), 190/202 tasks",
               "fits in your RAM, so llama.cpp runs it stock"),
              ("bolt", fits("bolt") and vram >= 6 and bolt_ok(), 65536, None,
               "fits in your RAM (stock llama.cpp); measured only with a 16 GB GPU: with less VRAM long prompts are slower"),
              ("qwen3.6-35b", True, 65536,
               f"{LAPTOP} and {PC}: measured, speed figures follow in a later release" if vram >= 6 else
               "no GPU, 12 GB RAM: measured with moe-cache on a laptop and a Ryzen mini PC, short prompts; speed figures follow in a later release",
               "the smallest candidate (3B active): the one that still runs agents at 64k on this machine")]
    elif use == "chat":
        R += [("glm-5.3", fits("glm-5.3"), 32768, None, "fits in your RAM: the biggest candidate, stock llama.cpp"),
              # IQ3_XXS is the default Flash-Next file again (owner 2026-11-07: most people use it, and the measured quality loss of Q2_0 is small but the name puts people off);
              # Q2_0 is the smaller option (earlier default: IQ3_XXS 2026-10-30, Q2_0 2026-11-05)
              ("flash-next-iq3_xxs", cap >= 24 and vram >= 12 and drive_ok("flash-next-iq3_xxs"), 32768,
               f"{PC}: 193/202 tasks (the most); speed figures follow in a later release",
               "the default Flash-Next file: 3-bit, reads best and the most tasks right (top-1 agreement with IQ3_S 76.5 % against 73.3 % for Q2_0, measured 2026-11-05, record pending); "
               "bigger than your RAM, moe-cache keeps the hot experts in RAM. Q2_0 is the smaller option (9 GB smaller, " + Q2_FAST + ")"),
              ("flash-next-q2_0", cap >= 24 and vram >= 12 and drive_ok("flash-next-q2_0"), 32768,
               f"{PC}: 191/202 tasks (2026-10-28); speed figures follow in a later release",
               "the smaller option: 9 GB smaller than IQ3_XXS, " + Q2_FAST + "; " + Q2_LESS),
              ("flash-next-q2_0", cap >= 24 and vram >= 6 and drive_ok("flash-next-q2_0"), 32768, None,
               f"the documented default; measured on {LAPTOP} only with the IQ2_XS file of the same size (speed figure follows in a later release)"),
              ("qwen3.5-122b", cap >= 24 and vram >= 6 and drive_ok("qwen3.5-122b"), 32768,
               f"{PC} and {LAPTOP}: measured, speed figures follow in a later release" if vram >= 12 else f"{LAPTOP}: measured, speed figure follows in a later release",
               "36.6 GB on disk instead of Flash-Next's 66 GB"),
              ("bolt", fits("bolt") and vram >= 6 and bolt_ok(), 32768, f"{PC}: measured, speed figure follows in a later release" if vram >= 12 else None,
               "fits in your RAM (stock llama.cpp)"),
              ("qwen3.6-35b", True, 32768,
               f"{LAPTOP}: measured stock and with moe-cache at 12 GB RAM; speed figures follow in a later release" if vram >= 6 else
               "no GPU, 12 GB RAM: measured with moe-cache; speed figures follow in a later release",
               "the smallest candidate (21.7 GB, 3B active)"),
              ("flash-next-q2_0", cap >= 11 and vram >= 6 and drive_ok("flash-next-q2_0"), 16384,
               None,       # the only laptop figures were measured with --fast / --fast=2, which are off (measured as no win) and not what --apply sets
               "a much bigger model through moe-cache; with this little RAM most experts are read from the drive, so it is slow (no speed measured in the default mode)"),
              # never the automatic pick (the rows above always match first): offered as alternatives, or chosen with --model; untested here, so no speed is quoted
              ("gpt-oss-120b", cap >= 24 and vram >= 6 and drive_ok("gpt-oss-120b"), 32768, None,
               "OpenAI's gpt-oss-120b (63.4 GB): general chat and short answers. A reasoning model: if answers come back empty, give it room or lower its effort "
               "(--reasoning-budget); sampling temperature 1.0, top-p 1.0; coding agents at 64k are not tested"),
              ("deepseek-v41-flash", cap >= 24 and vram >= 12 and ds_ok(), 8192, None,
               "DeepSeek-V4.1-Flash-1017 IQ1_M (231 GB, of which 111 GB is the Engram lookup table read from the SSD): chat and short answers only; "
               "long prompts are slow (a llama.cpp user reported very slow prompt reading); needs 240 GB free and a fast drive")]
    else:
        R += [("bolt", fits("bolt") and vram >= 12 and bolt_ok(), 131072,
               f"{PC}: measured at 57k and 114k tokens; speed figures follow in a later release",
               "fits in your RAM (stock llama.cpp)"),
              ("bolt", fits("bolt") and vram >= 6 and bolt_ok(), 65536, None, "fits in your RAM (stock llama.cpp); measured only with a 16 GB GPU"),
              ("qwen3.6-35b", True, 131072 if fits("qwen3.6-35b") and vram >= 12 else 65536,
               f"{PC}: measured at 128k; speed figures follow in a later release" if fits("qwen3.6-35b") and vram >= 12 else None,
               "the smallest candidate; long prompts on a small GPU or none are slow")]

    def placed(k):
        if k in local:
            return True
        if not placeable(k):
            msg_ = (f"{MODELS[k]['name']} needs {need_free(k, partial.get(k)) / 1e9:.1f} GB of free disk ({remaining_bytes(k, partial.get(k)) / 1e9:.1f} GB still to fetch + 2 GB margin; "
                    f"{(free_for(k) or 0) / 1e9:.1f} GB free at {where(k)}): not suggested")
            if msg_ not in warn:
                warn.append(msg_)
            return False
        return True

    if model is not None and model not in MODELS:
        raise ValueError("model: one of " + ", ".join(MODELS))
    chosen = None
    if model:      # the user's own choice: the rule's context and numbers when it has a rule, else a plain default; warnings only
        rule = next((r for r in R if r[0] == model), None)
        placed(model)
        chosen = (model, True, rule[2] if rule else {"chat": 32768}.get(use, 65536), rule[3] if rule else None,
                  "chosen by you" + ("" if rule else f" (not one of the picks for {USES[use]} on this machine)"))
    chosen = chosen or next((r for r in R if r[1] and placed(r[0])), None)
    if not chosen:      # no candidate that suits the machine is here or fits the disk: still the one that suits the machine (warn, never block), said plainly below
        chosen = next(r for r in R if r[1])
    k, _, ctx, measured, why = chosen
    nothing = bool(not model and cap < NOTHING_FITS_BELOW_CAP_GB and not (k in local))     # GUI-1155: the last rule always matched, so an 8 GB machine was told to use a 22 GB model
    hdd_nothing = bool(not model and not nothing and not drive_ok(k))     # DOCS-1546 (R22): the last rule always matched, so an HDD with a small RAM cap was told to use a model that reads experts from the disk
    nothing = nothing or hdd_nothing
    sib = SIBLINGS.get(k)
    if sib and not model and k not in local and sib in local and drive_ok(sib):     # the other Flash-Next file is already here: no 66-76 GB download
        why = f"{MODELS[sib]['name']} is already on this machine (same model, {SIBLINGS_WHY[sib]}); otherwise: {why}"
        k = sib
        chosen = (k, True, ctx, measured, why)
    m = MODELS[k]
    need_disk = need_free(k, partial.get(k))
    free_k = free_for(k)
    fits_disk = k in local or free_k is None or free_k >= need_disk
    missing = 0.0 if fits_disk else need_disk - free_k
    if not fits_disk:
        why = (f"This is the model that suits your machine, but it is not downloaded and the disk is too small: "
               + (f"{need_disk / 1e9:.0f} GB free needed ({m['size'] / 1e9:.1f} GB of files)" if "min_free" in m else f"{(need_disk - 2e9) / 1e9:.1f} GB still to fetch (+2 GB to spare) needed")
               + f", "
               f"{free_k / 1e9:.1f} GB free at {where(k)}, {missing / 1e9:.1f} GB missing. Nothing is downloaded. Free that space or add a model folder on a "
               f"bigger drive; the numbers below are for this model once it is there. " + why)
        warn.append(f"{m['name']}: {missing / 1e9:.1f} GB of disk missing at {where(k)}")
    if k == "bolt" and build is None:
        warn.append(f"Nemotron needs llama.cpp b{BOLT_BUILD} or newer; your llama-server's build could not be read (`llama-server --version`)")
    if k == "deepseek-v41-flash":
        if build is None:
            warn.append(f"DeepSeek-V4.1-Flash needs llama.cpp b{DSV4_BUILD} or newer; your llama-server's build could not be read (`llama-server --version`)")
        elif build < DSV4_BUILD:
            warn.append(f"your llama-server is b{build}: DeepSeek-V4.1-Flash needs b{DSV4_BUILD} or newer (update llama.cpp first, the older ones cannot load it)")
        if hdd:
            warn.append("DeepSeek-V4.1-Flash on a hard disk: 111 GB of it (the Engram table) is read from the drive; it needs a fast SSD")
        elif spec.get("disk_kind") != "SSD":
            warn.append("could not tell whether the models' drive is an SSD: DeepSeek-V4.1-Flash reads its 111 GB Engram table from the drive and needs a fast one")
        if use in ("agents", "docs"):
            warn.append("DeepSeek-V4.1-Flash is for chat and short answers only: long prompts are slow (very slow in a llama.cpp user's report) and "
                        "saved prompt state is unreliable until llama.cpp #31292; do not use it with --agent")
    if k == "gpt-oss-120b" and use in ("agents", "docs"):
        warn.append("gpt-oss-120b with coding agents or 64k prompts is not tested here (a reasoning model: check that the agent handles its reasoning_content)")
    if build is not None and build < BOLT_BUILD and use in ("agents", "docs") and fits("bolt"):
        warn.append(f"your llama-server is b{build}: Nemotron 3.5 Bolt (the pick here) needs b{BOLT_BUILD} or newer")
    if vram and spec.get("gpu_margin") is not None and float(spec["gpu_margin"]) > GPU_MARGIN_GIB + 0.01:
        warn.append(f"counting {float(spec['gpu_margin']):.1f} GiB of VRAM as left free (--gpu-margin), the launcher's default is {GPU_MARGIN_GIB:.1f}")
    elif vram and use in ("agents", "docs") and ctx >= 131072:
        warn.append(f"VRAM is counted minus {GPU_MARGIN_GIB:.1f} GiB, as the launcher does; if this GPU also draws your screen and answers slow down sharply, "
                    "start with --gpu-margin 2")
    if hdd:
        warn.append("the models are on a hard disk: only models that fit in RAM are suggested (moe-cache reads experts from the drive; "
                    "moe_cache.py check times it)")
    if spec.get("avx2") is False:
        warn.append("this CPU has no AVX2: llama.cpp's CPU kernels are much slower; untested")
    if not spec.get("vram"):
        warn.append("no GPU with its own memory found: everything runs on the CPU (set --vram if the GPU was not detected)"
                    + (f"; nvidia-smi is installed but failed and said: \"{spec['gpu_problem']}\"" if spec.get("gpu_problem") else f"; nvidia-smi is installed but failed (exit {spec['gpu_exit']}, no message)" if spec.get("gpu_exit") else ""))
    if use == "agents" and not spec.get("vram"):
        warn.append("agents send 5-20k-token prompts; without a GPU the first answer can take minutes (untested at 64k on such a machine)")
    kv = kv_estimate(k, ctx, local.get(k))
    need = m["size"] + kv["bytes"]
    margin = spec.get("gpu_margin")
    margin = GPU_MARGIN_GIB if margin is None else float(margin)
    usable_vram = max(0.0, (spec.get("vram") or 0) / GIB - margin) * GIB if vram else 0.0          # the same margin the launcher's tuner keeps (--gpu-margin)
    memory = {"model": m["size"], "kv": kv["bytes"], "kv_how": kv["how"], "total": need, "available": cap * 1e9 + usable_vram, "gpu_margin_gib": margin}
    if need > memory["available"] and fits(k):
        warn.append(f"model {m['size'] / 1e9:.1f} GB + KV cache {kv['bytes'] / 1e9:.1f} GB at context {ctx} ({kv['how']}) is more than RAM cap + VRAM "
                    f"({memory['available'] / 1e9:.1f} GB): a smaller context may be needed")
    engine = "stock llama.cpp (fits in RAM)" if fits(k) else "moe-cache (bigger than the memory the server may use)"
    args = (["--agent"] if use == "agents" else []) + ["--ctx", str(ctx)]
    alts = []
    for r in R:
        if r is not chosen and r[1] and r[0] != k and r[0] not in (a["id"] for a in alts) and placeable(r[0]) and drive_ok(r[0]):     # on a hard disk only models that fit in RAM (Codex 11c56798)
            alts.append({"id": r[0], "name": MODELS[r[0]]["name"], "why": r[4] + ("" if r[3] else " (untested on this class of machine)"),
                         "fit": fit(spec, r[0], r[2], use, local)})
    for lk in local:      # a model that is already here is worth knowing about even when it is not the best fit (not on a hard disk when it is bigger than RAM)
        if lk != k and lk not in (a["id"] for a in alts) and len(alts) < 2 and drive_ok(lk):
            alts.append({"id": lk, "name": MODELS[lk]["name"], "why": "already on this machine (not the best fit for it)",
                         "fit": fit(spec, lk, {"chat": 32768}.get(use, 65536), use, local)})
    if use == "agents" and k != "flash-next-iq3_xxs" and cap >= 24 and vram >= 12 and drive_ok("flash-next-iq3_xxs") and placeable("flash-next-iq3_xxs"):
        alts.append({"id": "flash-next-iq3_xxs", "name": MODELS["flash-next-iq3_xxs"]["name"],
                     "why": f"the default Flash-Next file (3-bit, 193/202 tasks), moe-cache; long context measured with Q2_0 on {PC}: "
                            "speed figures follow in a later release (2026-10-28); Q2_0 is the smaller option (" + Q2_FAST + ")",
                     "fit": fit(spec, "flash-next-iq3_xxs", 65536, use, local)})
    if hdd_nothing:
        msg = (f"Nothing fits this machine well: the models are on a hard disk and the server may use {cap:.0f} GB of RAM; even the smallest candidate ({m['name']}, "
               f"{m['size'] / 1e9:.0f} GB) is bigger than that, so its experts would be read from the hard disk while it answers. No recommendation. Put the models "
               f"on an SSD (--models-dir), or choose a model yourself (--model); we have no speed to quote for a hard disk.")
        warn.insert(0, msg); why = msg; measured = None; alts = []
    elif nothing:
        msg = (f"Nothing fits this machine well: the server may use {cap:.0f} GB of RAM and {vram:.0f} GiB of VRAM, and the smallest model we ever ran ({m['name']}, "
               f"{m['size'] / 1e9:.0f} GB) was tried with 12 GB of RAM or more. No recommendation. You can still choose a model yourself (--model), but we have no speed to quote for it.")
        warn.insert(0, msg); why = msg; measured = None; alts = []
    ln = local_note(k, local[k]) if local.get(k) and not nothing else ""
    if ln:
        warn.append(f"{local[k]}: {ln}")
    out = {"id": k, "name": m["name"], "use": use, "local_note": ln, "size": size_of(k, local), "ctx": ctx, "args": args, "engine": engine,
           "measured": measured or "untested on this class of machine", "untested": not measured, "key": key_numbers(measured), "why": [why], "warnings": warn,
           "alternatives": alts[:2], "fit": fit(spec, k, ctx, use, local), "memory": memory, "local": local.get(k), "fits_disk": fits_disk, "disk_missing": missing,
           "download": None if (k in local or not fits_disk or nothing) else download_cmd(k, partial.get(k)), "nothing_fits": nothing}
    return out


def key_numbers(measured):
    """[(label, value)] for the card's one-line summary, from the first machine in the measured text: decode and prompt speed (tok/s), tasks passed."""
    num = r"(\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?)"
    out = []
    for label, rxs in (("decode", (r"decode " + num + r"(?: tok/s| at)", num + " tok/s decode", r"(?<![\w/])" + num + r" tok/s(?! (?:prompts|at 64k))(?!.*decode)")),
                       ("prompt", (r"prompts? " + num + " tok/s", num + " tok/s prompts"))):
        for rx in rxs:
            m = re.search(rx, measured or "")
            if m:
                out.append((label, m.group(1) + " tok/s")); break
    m = re.search(r"(\d+/\d+) tasks", measured or "")
    if m:
        out.append(("tasks", m.group(1)))
    return out


def kv_estimate(k, ctx, path=None):
    """Bytes of KV cache + recurrent state at `ctx` (f16): from the model's header when the file is here (planner/gguf_plan.kv_bytes, the planner's
    own numbers), else Flash-Next from the PC's measured 256k buffers (KV 6144 + indexer 1536 + state 450 MiB), else the planner's flat 40 KB
    per token (an over-estimate for hybrid models)."""
    if path:
        try:
            mc.planner_path()
            import gguf_plan
            v = gguf_plan.kv_bytes(path, ctx)
            if v:
                return {"bytes": float(v), "how": "from the model's header"}
        except Exception:
            pass
    if k.startswith("flash-next"):
        return {"bytes": (6144 + 1536) * 2**20 * ctx / 262144 + 450 * 2**20, "how": "measured on the PC at 256k, scaled"}
    return {"bytes": 40_000.0 * ctx, "how": "flat 40 KB per token, an over-estimate"}


def download_cmd(k, folder=None):
    """What to run to get model k (printed or asked for; never run without the user's yes). "command" is every step, one per line; "steps" the same as a
    list. A model made of several files that must be linked (DeepSeek: the Engram file is also shard 6) gets the linking step after the download."""
    m = MODELS[k]
    d = folder or default_download_folder()
    files = catalogue_files(k)
    inc = [f["path"] for f in files] or includes(m)          # critic pe2: exactly the catalogue files, not a wider glob
    steps = [f'hf download {m["repo"]} ' + " ".join(f'--include "{x}"' for x in inc) + f' --local-dir "{d}"']
    if m.get("link"):
        shard, target = m["link"]
        a, b = os.path.join(d, shard), os.path.join(d, target)
        steps.append(f'mklink /H "{a}" "{b}"' if WINDOWS else f'ln "{b}" "{a}"')
    out = {"size": m["size"], "source": f"https://huggingface.co/{m['repo']}", "folder": d, "steps": steps, "command": "\n".join(steps),
           "own_fetch": own_fetch(k), "files": [(f["path"], f["bytes"]) for f in files], "remaining": remaining_bytes(k, d)}
    if m.get("link"):
        out["note"] = ("the second step makes the Engram file also answer to the name of shard 6 of 6 (a hard link: same drive, no extra disk); "
                       "llama-server is started with the first shard and opens the rest")
    if m.get("sha256"):
        out["sha256"] = m["sha256"]
    if m.get("ollama"):          # TEST-146: no pull command of another tool (its file is another quant than the one measured here); a copy already in its store is used as it is
        out["ollama"] = f"if you already have it in Ollama's model store ({m['ollama']}), that copy is found and used instead, without these numbers (another quant than the measured file)"
    return out


# ---- the settings the launcher and the control page keep ----

def load_settings():
    try:
        d = json.load(open(SETTINGS_FILE, encoding="utf-8"))
    except Exception:
        return {}
    return d if isinstance(d, dict) else {}       # valid JSON that is not an object (a list, null) would break every .get() (AUD-036)


def _backup_damaged():
    """ui.json exists but is not a JSON object: keep it as ui.json.bad before it is replaced (AUD-036), so folders and settings are not lost silently."""
    try:
        d = json.load(open(SETTINGS_FILE, encoding="utf-8"))
        if isinstance(d, dict):
            return
    except FileNotFoundError:
        return
    except Exception:
        pass
    try:
        shutil.copyfile(SETTINGS_FILE, SETTINGS_FILE + ".bad")
        mc.say(f"moe-cache: {SETTINGS_FILE} was damaged: a copy is kept as {SETTINGS_FILE}.bad")
    except OSError:
        pass


class _settings_lock:
    """An exclusive lock on ui.json.lock (fcntl on Linux, msvcrt on Windows): the control page and `pick --apply` take turns."""
    def __enter__(self):
        os.makedirs(mc.CACHE_DIR, exist_ok=True)
        self.f = open(SETTINGS_FILE + ".lock", "a+b")
        if WINDOWS:
            import msvcrt
            self.f.seek(0)
            for _ in range(200):                       # LK_LOCK itself retries for 10 s only
                try:
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
            else:                                      # never go on without the lock: a lost update is worse than a refused one (AUD-035)
                self.f.close()
                raise OSError("could not lock " + SETTINGS_FILE + " (another moe-cache is writing it); try again")
        else:
            import fcntl
            fcntl.flock(self.f.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        try:
            if WINDOWS:
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        self.f.close()


def update_settings(change):
    """Read ui.json, let change(dict) edit it and write it back, under the lock and atomically (a temporary file, then replace), private to this
    user (0600). Each writer changes only its own keys: `pick --apply` and the open control page no longer lose each other's settings, and a
    reader never sees a half-written file (audit 2026-10-29: the page wrote in place; a pick reading it then wrote back only its own keys).
    Returns the new settings."""
    with _settings_lock():
        _backup_damaged()
        s = load_settings()
        change(s)
        tmp = f"{SETTINGS_FILE}.{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=1)
        os.replace(tmp, SETTINGS_FILE)
    return s


def apply(rec, settings=None):
    """Put the recommendation into the settings: "pick" (what was chosen and why) and, when the file is here, "last" (what Start, `server` and
    `on-demand` without a model use). settings=None: written to ui.json (update_settings). A dict: changed in place only (the control page saves
    the two keys itself). Returns the settings. A result that recommends nothing (nothing_fits) is never saved: ValueError, settings untouched."""
    if rec.get("nothing_fits"):          # DOCS-1546 (Codex 2d40ec48 M): "no recommendation" must not become the launcher's default model
        raise ValueError("nothing fits this machine well, so there is no recommendation to save; choose a model yourself with --model")
    if settings is None:
        return update_settings(lambda s: apply(rec, s))
    s = settings
    s["pick"] = {"id": rec["id"], "name": rec["name"], "use": rec["use"], "ctx": rec["ctx"], "args": rec["args"], "model": rec["local"],
                 "time": time.strftime("%Y-%m-%d %H:%M")}
    if rec["local"]:
        last = dict(s.get("last") or {})
        last.update({"model": rec["local"], "ctx": rec["ctx"], "agent": rec["use"] == "agents", "mode": "default", "engine": "auto"})
        s["last"] = last
    return s


def picked():
    """(model path, ctx, agent) of the applied pick, or None (no pick, or its file is gone)."""
    p = load_settings().get("pick") or {}
    path = p.get("model")
    if not path or not os.path.isfile(path):
        return None
    return path, int(p.get("ctx") or 65536), p.get("use") == "agents"


def pick_missing():
    """A line for `server` / `on-demand` without a model when a model was picked but its file is not here (not downloaded yet, or moved),
    else "" (audit 2026-10-29 P1: they said "none picked" right after a pick)."""
    p = load_settings().get("pick") or {}
    if not p.get("id") or picked():
        return ""
    return (f"you picked {p.get('name') or p['id']} ({p.get('use')}), but its file is not here yet: `moe_cache.py pick --use {p.get('use')}` "
            "offers the download (or put the .gguf in a model folder), then `moe_cache.py pick --use " + str(p.get("use")) + " --apply` again")


# ---- output ----

def gb(b):
    return "?" if b is None else f"{b / 1e9:.1f} GB"


def spec_lines(spec):
    return [f"RAM {gb(spec['ram_total'])}, the server may use at most {gb(spec['ram_cap'])} (RAM minus max(4 GiB, 12.5 %))",
            f"GPU {spec['gpu'] or 'none with its own memory'}" + (f", {spec['vram'] / GIB:.1f} GiB VRAM" if spec.get("vram") else ""),
            f"disk {gb(spec['disk_free'])} free at {spec['disk_path']} ({spec['disk_kind'] or 'SSD/HDD unknown'})",
            "CPU " + ", ".join(f"{n} {'yes' if v else 'no' if v is False else '?'}" for n, v in (("AVX2", spec["avx2"]), ("AVX-512", spec["avx512"]))),
            f"llama-server build {spec['llama_build'] or '? (not found or no --version)'}",
            "models here: " + (", ".join(MODELS[k]["name"] for k in spec["local"]) or "none of the candidates")]


def rec_lines(r):
    if r.get("nothing_fits"):          # GUI-1155: no model, no speed, no download
        return [f"{USES[r['use']]}: {r['why'][0]}"]
    out = [f"{USES[r['use']]}: {r['name']}  ({r['size'] / 1e9:.1f} GB, {r['engine']})",
           f"  context {r['ctx']}, options: {' '.join(r['args'])}",
           f"  memory: model {r['memory']['model'] / 1e9:.1f} GB + KV cache {r['memory']['kv'] / 1e9:.1f} GB ({r['memory']['kv_how']}) = {r['memory']['total'] / 1e9:.1f} GB; "
           f"this machine: RAM cap + VRAM (minus {r['memory']['gpu_margin_gib']:.1f} GiB margin) = {r['memory']['available'] / 1e9:.1f} GB",
           f"  measured: {r['measured']}"] + [f"  why: {w}" for w in r["why"]]
    out += [f"  or: {a['name']}: {a['why']}" for a in r["alternatives"]]
    out += [f"  note: {w}" for w in r["warnings"]]
    if r["local"]:
        out.append(f"  file: {r['local']}")
    elif not r["fits_disk"]:
        out.append(f"  not on this machine and {r['disk_missing'] / 1e9:.1f} GB of disk missing: no download is offered")
    else:
        d = r["download"]
        left = d.get("remaining")
        out.append(f"  not on this machine: {d['size'] / 1e9:.1f} GB from {d['source']}" + (f" ({left / 1e9:.1f} GB still to fetch: the rest is already in {d['folder']})" if left is not None and d.get("own_fetch") and left < d["size"] - 1e6 else ""))
        first, *more = d["steps"]
        out.append((f"  download (answer yes below: moe-cache fetches the files itself, resumable and sha256-checked, no hf needed; or by hand): {first}" if d.get("own_fetch")
                    else f"  download (you run it, or answer yes below): {first}"))
        out += [f"  then: {step}" for step in more]
        if d.get("ollama"):
            out.append(f"  ({d['ollama']})")
        if d.get("note"):
            out.append(f"  ({d['note']})")
        if d.get("sha256"):
            out.append(f"  sha256 of the file: {d['sha256']}")
    return out


DOWNLOAD_HINT = ("Run the same command again to continue: `hf download` normally keeps the files that finished (we have not tested that it also resumes a half-written one). "
                 "If it fails again, a proxy or VPN may be in the way: set HTTPS_PROXY for your proxy, or switch the VPN off, and retry.")


def ask(q, default=""):
    try:
        return input(q).strip().lower() or default
    except EOFError:
        return default


def pick(argv):
    ap = argparse.ArgumentParser(prog="moe_cache.py pick", description="recommend a model for this machine and what it is for; --apply uses it")
    ap.add_argument("--use", choices=list(USES), help="agents (coding agents, 64k-256k context), chat, docs (long documents); asked when left out")
    ap.add_argument("--model", choices=list(MODELS), help="use this candidate instead of the recommendation (only warned about, never refused)")
    ap.add_argument("--gpu-margin", type=float, help="GiB of VRAM counted as left free (the launcher's --gpu-margin; default 0.5)")
    ap.add_argument("--apply", action="store_true", help="write the choice into the launcher's settings (server / on-demand without a model use it)")
    ap.add_argument("--models-dir", action="append", default=[], help="another folder with .gguf files (repeatable)")
    ap.add_argument("--llama-server", default=mc.default_llama_server())     # as server / check: LLAMA_SERVER, PATH, C:\\llama or install.sh's folder
    ap.add_argument("--no-verify", action="store_true", help="after a download, do not check the files against the catalogue's sha256")
    ap.add_argument("--json", action="store_true", help="print the machine and the recommendations as JSON")
    a = ap.parse_args(argv)
    spec = machine_specs(a.models_dir, a.llama_server)
    if a.gpu_margin is not None:
        spec["gpu_margin"] = a.gpu_margin
    tty = sys.stdin.isatty() and not a.json
    use = a.use
    if not use and tty:
        mc.say("\n".join(["moe-cache: this machine"] + ["  " + l for l in spec_lines(spec)]))
        mc.say("What is it for?  1) agents / coding (Hermes, OpenCode)  2) plain chat  3) long documents")
        use = {"1": "agents", "2": "chat", "3": "docs"}.get(ask("choose 1-3 [1]: ", "1"), "agents")
    uses = [use] if use else list(USES)
    recs = [recommend(spec, u, a.model) for u in uses]
    others = other_local(model_folders(a.models_dir), spec.get("local", {}).values(), spec.get("ram_cap"), spec.get("vram"))
    if a.json:
        print(json.dumps({"machine": spec, "recommendations": recs, "other_local": others}, indent=1))
    else:
        if not tty:
            mc.say("\n".join(["moe-cache: this machine"] + ["  " + l for l in spec_lines(spec)]))
        for r in recs:
            mc.say("\n".join(rec_lines(r)))
        if others:
            mc.say("\n".join(other_local_lines(others)))
    if len(recs) != 1:
        if a.apply:
            raise SystemExit("--apply needs --use agents|chat|docs")
        if not a.json:
            mc.say("pick one and use it: moe_cache.py pick --use agents|chat|docs --apply")
        return 0
    r = recs[0]
    if not r["local"] and tty and r["download"] and (own_fetch(r["id"]) or shutil.which("hf")):
        d = r["download"]
        notes, refusal = download_precheck(r["id"], d["folder"], model_folders(a.models_dir))          # the same guard and words as `launch`
        for n_ in notes:
            mc.say("moe-cache: " + n_)
        if refusal:
            raise SystemExit(refusal)
        left_ = d.get("remaining") if d.get("own_fetch") else None
        if ask(f"download {((left_ if left_ is not None else d['size']) / 1e9):.1f} GB" + (f" (of {d['size'] / 1e9:.1f} GB; the rest is already there)" if left_ is not None and left_ < d["size"] - 1e6 else "")
               + f" from {d['source']} into {d['folder']} now? [y/N] ", "n") == "y":
            os.makedirs(d["folder"], exist_ok=True)
            m_ = MODELS[r["id"]]
            fetched = []
            if own_fetch(r["id"]):          # critic pe1: the same resumable, sha256-checked fetch as `launch`, no `hf` needed
                err = fetch_catalogue_files(r["id"], d["folder"], mc.say, fetched)
                if err:
                    raise SystemExit(f"{err}\nNothing was started. Run the same command again: the download continues from the .part file(s) already here. If it fails again, a proxy or VPN may be in the way: set HTTPS_PROXY, or switch the VPN off.")
            else:
                conf_ = download_conflicts(r["id"], d["folder"])          # the hard rule holds for the hf branch too (critic m7)
                if conf_:
                    raise SystemExit(conflict_text(conf_, d["folder"]))
                rc = subprocess.call(["hf", "download", m_["repo"], "--include", *([fe["path"] for fe in catalogue_files(r["id"])] or includes(m_)), "--local-dir", d["folder"]])          # critic m5: the exact catalogue files, no glob
                if rc:
                    raise SystemExit(f"download failed (exit {rc}); nothing was changed. {DOWNLOAD_HINT}")
            if not a.no_verify:
                bad, n = verify_download(r["id"], d["folder"], files=[fe for fe in CAT[r["id"]]["files"] if fe["path"] not in fetched])          # fetched files were sha256-checked while written
                if bad:
                    raise SystemExit("the file(s) at the catalogue path do not match the catalogue's sha256 (a file that was already there, or a download that went wrong), so they are NOT used:\n  " + "\n  ".join(bad)
                                     + "\nMove the file(s) away and run pick again (or pass --no-verify to skip the check).")
                mc.say(f"moe-cache: sha256 of {n + len(fetched)} file(s) matches the catalogue" if n + len(fetched) else "moe-cache: no sha256 in the catalogue for this model: not verified")
            if m_.get("link"):          # the Engram file is shard 6 as well: a hard link (same drive, no extra disk)
                shard, target = (os.path.join(d["folder"], x) for x in m_["link"])
                try:
                    if not os.path.exists(shard):
                        os.link(target, shard)
                    mc.say(f"moe-cache: linked {os.path.basename(shard)} -> {os.path.basename(target)}")
                except OSError as e:
                    raise SystemExit(f"the download is done, but the link failed ({e}); run: {d['steps'][1]}")
            r = recommend(dict(spec, local=find_local(model_folders(a.models_dir))), r["use"], a.model)
    elif not r["local"] and tty and r["download"]:
        mc.say("  (the hf command comes with: pip install -U huggingface_hub)")
    if r.get("nothing_fits"):          # no recommendation: nothing to use or save, and no default-yes question
        if a.apply:
            raise SystemExit("moe-cache: nothing fits this machine well, so nothing was saved; choose a model yourself: moe_cache.py pick --use " + r["use"] + " --model NAME --apply")
        return 0
    do = a.apply or (tty and not a.json and ask("use it (the launcher and the control page start this model by default)? [Y/n] ", "y") == "y")
    if do:
        apply(r)
        if r["local"]:
            mc.say(f"moe-cache: saved in {SETTINGS_FILE}. Start it: moe_cache.py server" + (" --agent" if r["use"] == "agents" else "")
                   + (f" (or: moe_cache.py on-demand --install-autostart), then: moe_cache.py connect opencode --write" if r["use"] == "agents" else ""))
        else:
            mc.say(f"moe-cache: choice saved in {SETTINGS_FILE}; after the download run `moe_cache.py pick --use {r['use']} --apply` again to point the launcher at the file")
    return 0
