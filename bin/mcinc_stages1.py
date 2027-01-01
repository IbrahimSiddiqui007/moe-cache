# mcinc_stages1: part of bin/moe_cache.py (plugin, profile, RAM check, Vulkan pipeline cache and memory env stages; CLEANUP-1697 P6), run into its globals
def matching_pair(ls, machine):
    """LAUNCHER-1224 follow-up (owner: "why not our patched llama.cpp?"): (llama-server, plugin build) of another installed server whose ggml API a plugin build here matches,
    the kit's own first; None when there is none. NJAE_LIB counts when its API fits that server."""
    env_lib = os.environ.get("MOE_CACHE_LIB")
    for c in machine.llama_candidates():
        if os.path.abspath(c) == os.path.abspath(ls):
            continue
        want = machine.ls_api(c)
        if not want:
            continue
        for lib in ([env_lib] if env_lib else []) + [machine.pick_lib(c)]:
            if lib and machine.lib_exists(lib) and machine.lib_api(lib) == want:
                return c, lib
    return None


def ls_chosen_by_user(ls, argv=()):
    """True when this llama-server was named by the user (--llama-server, LLAMA_SERVER, the control page's saved path), not found by the launcher's own search.
    A --llama-server on the launcher's command line always counts, even when it is the same path the search finds (critic of 59abd70)."""
    if any(x == "--llama-server" or str(x).startswith("--llama-server=") for x in argv or ()):
        return True
    try:
        found = default_llama_server()
        src = str(_LS.get("source") or "")
    except Exception:
        return True
    return os.path.abspath(ls) != os.path.abspath(found) or src.startswith(("LLAMA_SERVER", "the control page"))


def api_mismatch_stage(a, ls, machine, argv=()):
    """LAUNCHER-1224, before the plugin build stage: the plugin refuses to load into a llama-server of another ggml backend API, and the plan used to stay plugin-shaped
    (expert layers on the CPU for the cache, plugin settings) while plain llama.cpp ran it. Now the plan is made for stock llama-server, with one line that says why and how to
    get the matching build; when the user asked for something only the plugin does (--fast, --hybrid, --always-plugin) the start stops with that advice instead.
    Returns True when the plan must take the stock path (a.api_stock holds the line stock_env_stage prints)."""
    fb = api_fallback(ls, machine, argv)
    if not fb:
        return False
    want, have, lib, pair, switch = fb
    if switch:
        say(f"njae: {ls} needs plugin build api{want}, which is not here; using {pair[0]} (needs build api{machine.ls_api(pair[0])}) with {pair[1]} instead, so the expert "
            f"cache runs (--llama-server PATH chooses another)", err=True)
        a.llama_server = pair[0]
        return False
    hint = (f" (or use {pair[0]}, which the plugin build {pair[1]} fits: --llama-server {pair[0]})" if pair else "")
    if a.fast or a.hybrid or a.always_plugin:
        opt = "--hybrid" if a.hybrid else "--always-plugin" if a.always_plugin else "--fast"
        raise SystemExit(f"njae: {lib} is plugin build api{have} but {ls} needs build api{want}: the plugin cannot load, and {opt} needs it. " + api_advice(want) + hint)
    a.api_stock = (f"njae: WARNING: the plugin build {lib} is api{have} but {ls} needs build api{want}: the plugin cannot load, so this plan is made for "
                   "stock llama-server (no expert cache). To use the plugin: " + api_advice(want) + hint)
    return True


def plugin_lib_stage(ls, dry, stock, win, machine):
    """ENGINE-029, stage "plugin build": which plugin library goes with this llama-server (NJAE_LIB gives way to the matching build when its backend API differs), and the refusals: llama-server missing, plugin not built, API mismatch. Returns the library path."""
    lib, replaced = plugin_lib_choice(ls, machine)
    if replaced:
        say(f"njae: NJAE_LIB {replaced[0]} is plugin build api{replaced[1]}, {ls} needs build api{replaced[2]}: using {lib} instead", err=True)
    if not dry and not (os.path.isfile(ls) or shutil.which(ls)):
        # before the plugin check: without llama-server the build that fits is unknown, and "plugin not built: run ./build.sh" sent kit and
        # tarball users the wrong way (audit 2026-10-29 K2)
        raise SystemExit(f"njae: llama-server not found: {ls}. Pass --llama-server PATH or set LLAMA_SERVER"
                         + (r' (once for good: setx LLAMA_SERVER "D:\path\to\llama-server.exe", then a new window; or unpack llama.cpp to C:\llama; the control page asks for the path and remembers it)' if win else " (Linux: the -ggml0.26 download has llama.cpp inside, or run ./install.sh; with your own llama.cpp the file is build/bin/llama-server)")
                         + f". Looked: {machine.ls_looked()}. The official release: {RELEASES_URL}. (njae check tells what is missing)")
    if (line := machine.ls_found_line(ls)):
        say(line)
    if not stock:     # a model that fits runs stock llama-server: no plugin build needed (Bolt on the PC failed here overnight 2026-10-29, T5)
        want, have = machine.ls_api(ls), machine.lib_api(lib)
        if want and have and want != have:
            say(f"njae: WARNING: {lib} is plugin build api{have} but {ls} needs build api{want}: the plugin will refuse to load; "
                + api_advice(want), err=True)
        if not machine.lib_exists(lib):
            if os.environ.get("MOE_CACHE_LIB"):
                raise SystemExit(f"NJAE_LIB points to a file that does not exist: {lib}")
            raise SystemExit(f"plugin not built: run ./build.sh first (looked for {lib})")
        say(plugin_file_line(ls, lib, want, have))
    return lib


def plugin_file_line(ls, lib, want, have):
    """LAUNCHER-1462: one start line naming the plugin file that is hooked, its build tag (api2 / api3 / api4, the number in the kit's file names) and the build
    tag this llama-server needs (a reporter's logs could not tell which build ran). Build tags, not upstream's backend API number: the api4 build runs on
    backend API 3, and the plugin's own start line prints both.
    An unreadable side is said, with what follows from it: the launcher could not check the match."""
    src = "set by NJAE_LIB" if os.environ.get("MOE_CACHE_LIB") == lib else "picked by the launcher"
    line = f"njae: plugin file: {lib} ({src}; build api{have or ' not readable'}); {ls} needs build api{want or ' not readable'}"
    if not want or not have:
        line += (": the launcher could not check that the two match (the plugin checks the ggml it is loaded into and prints its own line; "
                 "NJAE_LIB picks another build)")
    return line


def profile_stage(a, model, pname, dry):
    """ENGINE-029, stage "usage profile": the path of the profile this model learns into (idea I18: with none yet, the shipped one for the model family is copied there, a learned profile made the first request 2.1-2.4x faster, RESULTS 16). Returns the path."""
    profile = model_profile(model, pname, dry=dry)
    if not os.path.isfile(profile) and not a.no_starter and not dry:
        # idea I18: no profile yet: start from the shipped one for this model family (a learned profile made the first request 2.1-2.4x faster, RESULTS 16)
        try:
            planner_path()
            from gguf_plan import model_key
            key = model_key(model)
            starter = os.path.join(HERE, "profiles", key + ".usage") if key else None
            agent_starter = os.path.join(HERE, "profiles", key + ".agent.usage") if key else None
            if getattr(a, "agent", False) and agent_starter and os.path.isfile(agent_starter):
                starter, which = agent_starter, "the shipped agent one"       # merged per-agent sessions (CACHE-146)
            else:
                which = "the shipped one"
            if starter and os.path.isfile(starter):
                os.makedirs(CACHE_DIR, exist_ok=True)
                shutil.copyfile(starter, profile)
                say(f"njae: no usage profile yet: starting from {which} for {key} (it learns from your prompts from now on)")
        except Exception as e:
            say(f"njae: could not use a starter profile ({e})", err=True)
    return profile


RAM_KEEP_MIN, RAM_KEEP_FRAC = 4 * 2**30, 0.125      # RAM kept free for the OS and the user's programs: max(4 GiB, 12.5 %), the same line as the whole-server cap (mem_cap)
RAM_STREAM_GIB = 2.0         # extra RAM kept free when the model file is bigger than the cache can hold, so every request streams it through memory-mapped pages. ASSUMED, not measured: the
#                              PC re-run with apps open (chain 2026-11-17) is what shows whether it is enough; MOE_CACHE_STREAM_GIB changes it


def ram_keep_bytes(total):
    """Bytes kept free for the OS and the user's programs on a machine with `total` bytes of RAM."""
    return max(RAM_KEEP_MIN, total * RAM_KEEP_FRAC)


def ram_cap_decision(avail, total, *, windows, ram_flag=None, env_ram=None, stock=False, cgroup_limit=None, model_bytes=None, stream_gib=RAM_STREAM_GIB):
    """The one decision of how much RAM the plugin may plan with, from the RAM available at start (bytes). Returns None when it does not apply (stock, the user's --ram or
    NJAE_RAM_GIB, a cgroup limit on Linux (the plugin reads that itself), no figure) or a dict: gib (what NJAE_RAM_GIB gets), avail, keep, stream (GiB kept for
    the streamed file, 0 when the model fits), source (where `avail` came from), why (one line for the plan). Windows: GlobalMemoryStatusEx ullAvailPhys; Linux: MemAvailable
    (page cache and other reclaimable memory count as available there). Pure: no probes, no environment."""
    if stock or ram_flag or env_ram or not avail or not total or (not windows and cgroup_limit):
        return None
    keep = ram_keep_bytes(total)
    stream = 0.0
    if model_bytes and model_bytes > avail - keep:           # the file does not fit next to the reserve: reads go through mapped pages that stay in the working set
        stream = float(stream_gib)
    gib = max((avail - keep) / 2**30 - stream, 4.0)
    if gib * 2**30 >= avail:
        return None
    source = "Windows GlobalMemoryStatusEx" if windows else "Linux MemAvailable"
    why = (f"{avail / 2**30:.1f} GiB available now ({source}), {keep / 2**30:.1f} GiB kept free for your programs (max(4 GiB, 12.5 % of the RAM))"
           + (f" and {stream:.1f} GiB for the model file read through memory-mapped pages (the file is bigger than the cache; assumed, not measured)" if stream else ""))
    return {"gib": gib, "avail": avail, "keep": keep, "stream": stream, "source": source, "why": why}


def live_keep_decision(total, *, stock=False, exact=False, env_keep=None, off=None, windows=False):
    """RAM-LIVE: GiB of the system's available RAM the plugin keeps free WHILE it runs (it gives experts back under it and takes them back slowly above it); None when it is
    off: stock (no plugin), --exact (as before), the user's own NJAE_AVAIL_KEEP_GIB (it passes through untouched), NJAE_LIVE_FOLLOW=0, no RAM figure.
    0.3.9 (owner 2026-11-24, RELEASE-1287): on Windows it is OFF by default (as in v0.3.8) and only NJAE_LIVE_FOLLOW=1 (or on / yes) turns it on; Linux is unchanged. Pure."""
    if stock or exact or env_keep or not total or off in ("0", "off", "no"):
        return None
    if windows and off not in ("1", "on", "yes"):
        return None
    return ram_keep_bytes(total) / 2**30


WEIGHTS_PLUGIN_MIN_GIB = 4.0       # LAUNCHER-1165: the RAM the plugin's expert cache takes at the least (ram_cap_decision never plans it under 4 GiB)
WEIGHTS_CTX_STEPS = (32768, 16384, 8192)     # the shorter contexts weights_ram_check may name (it never applies one: "never a shorter context", R19 + the user's --ctx wins)


def ot_cpu_managed_text(cmd, model, own=False):
    """ENGINE-1639 (rule 8): what the plugin manages when the placement is an -ot rule and --n-cpu-moe is 0: the expert tensors the rules place on the CPU and their size,
    counted PER TENSOR NAME the way llama.cpp's loader matches the rules (planner/gguf_plan.py cpu_override_bytes, the same helper the RAM-for-weights figure uses), so a rule
    that names only some tensor types (ffn_down_exps) is not counted as whole layers. When the rules or the file cannot be read, the text says that instead of a figure."""
    src = "the launcher's own -ot rule" if own else "your -ot rule"      # critic N1: the line is also printed for the launcher's own rule (LAUNCHER-1312), so it says whose rule it is
    r = None
    try:
        planner_path()
        from gguf_plan import cpu_override_bytes
        r = cpu_override_bytes(model, cmd, only_experts=True)
    except Exception:
        r = None
    if not r:
        return f"the experts placed on the CPU side by -ot are managed by the cache ({src}; the rule or the file could not be read, so no size is given)"
    if not r["tensors"]:
        return f"the experts placed on the CPU side by -ot are managed by the cache: {src} places none of this model's expert tensors there"
    layers = sorted(r["by_layer"])
    return f"the experts placed on the CPU side by -ot are managed by the cache ({src}: {len(r['tensors'])} expert tensor(s) of {len(layers)} layer(s), {r['bytes'] / 2**30:.2f} GiB)"


def weights_ram_check(need, avail, total, *, ctx, ctx_user=False, stock_path=True, cpu_expert_bytes=0.0, kv_at=None, table_bytes=0.0):
    """LAUNCHER-1165: will the model's weights that stay in RAM (need, bytes: the plan's CPU-side part) fit beside the programs already open? avail = the RAM available at
    start (Windows ullAvailPhys, Linux MemAvailable), total = physical RAM; the room is avail minus what the machine keeps free (ram_keep_bytes: max(4 GiB, 12.5 %)).
    Returns None when it fits (or a figure is missing), else a dict: need, room, avail, lines (plain text for the plan and the control page's log), ctx_hint (a shorter
    context that would fit by the estimate, or None). A shorter context only helps on the stock path with a GPU: the KV memory it frees takes expert layers off the CPU
    (kv_at(c) = KV bytes at c tokens; the freed bytes are counted 1:1 against the CPU-side experts: an estimate, the tuner places whole layers). Nothing is applied here:
    the launcher never shortens a context by itself, and --load-mode none would make the same bytes private memory, so it is not offered. table_bytes: tables read from
    the file as needed (Flash-Next's n-gram table, 28.8 GB in the 75.8 GB IQ3_XXS): NOT counted in need (how much of it stays in RAM is not measured; counting all of it warned on
    every 32 and 64 GB PC, self-critic), only named in a note when it is bigger than what is left. Pure: no probes."""
    if not need or not avail or not total:
        return None
    keep = ram_keep_bytes(total)
    room = max(avail - keep, 0.0)
    g = lambda b: f"{b / 1e9:.1f}"
    table_note = (f"njae: note: this model also reads a {g(table_bytes)} GB table from the file as it runs; the pages it reads stay in RAM while there is room and can take "
                  f"what is left beside your apps (how much is not measured, so it is not in the launcher's RAM estimate)") if table_bytes and table_bytes > max(room - need, 0.0) else None
    if need <= room:
        return {"need": need, "room": room, "avail": avail, "keep": keep, "lines": [table_note], "ctx_hint": None, "warn": False} if table_note else None
    hint = None
    if stock_path and kv_at and cpu_expert_bytes > 0 and not ctx_user:
        try:
            kv_now = kv_at(ctx)
            for c in WEIGHTS_CTX_STEPS:
                if c >= ctx:
                    continue
                kv_c = kv_at(c)
                if kv_now is None or kv_c is None:
                    break
                if need - min(max(kv_now - kv_c, 0.0), cpu_expert_bytes) <= room:
                    hint = c
                    break
        except Exception:
            hint = None
    lines = [f"njae: warning: this model needs about {g(need)} GB of RAM beside your open apps; {g(room)} GB is free. Close apps or use a smaller context/model."]
    detail = (f"njae: RAM for the weights: {g(need)} GB of the model stays in RAM with this plan "
              + ("(the experts not on the GPU and the input embedding; memory-mapped pages, counted as all read in over a conversation)" if stock_path else
                 f"(the least the plugin's RAM plan ever takes, {WEIGHTS_PLUGIN_MIN_GIB:.0f} GiB, plus {RAM_STREAM_GIB:.0f} GiB for a model file bigger than the room, read through "
                 "memory-mapped pages: both assumed, not measured)")
              + f"; {avail / 1e9:.1f} GB available now minus {keep / 1e9:.1f} GB kept free for your programs = {g(room)} GB (an estimate from the file, not measured)")
    lines.append(detail)
    if hint:
        lines.append(f"njae: a context of {hint} instead of {ctx} would fit by this estimate (the freed GPU memory takes expert layers off the RAM): --ctx {hint}. "
                     "The launcher does not shorten the context by itself.")
    elif ctx_user and stock_path and cpu_expert_bytes > 0:
        lines.append(f"njae: your --ctx {ctx} is kept; a shorter context leaves more of the model on the GPU and less in RAM")
    if table_note:
        lines.append(table_note)
    return {"need": need, "room": room, "avail": avail, "keep": keep, "lines": lines, "ctx_hint": hint, "warn": True}


def dense_weights_ram_warn(over_gib, machine, ctx, ctx_user=False):
    """TOOLS-1642 item 11: a dense model had no RAM check on the stock path (weights_ram_stage is for MoE models): the outside 8 GB laptop ran the 27B dense with 1.0 GiB available at the
    lowest and 4.3 GB free commit, and nothing was said. over_gib = the part of the model the planner leaves in RAM (kv_fit_entry's over_gib). Warns through weights_ram_check (the same
    figures and words as for a MoE plan: what stays in RAM against what is free beside the open apps); changes nothing in the command (a stock run's weights are file-backed pages,
    so there is no cap to set). Returns the check's dict or None."""
    try:
        if not over_gib or over_gib <= 0:
            return None
        avail = getattr(machine, "mem_available", lambda: machine.mem_for_server(None))()
        d = weights_ram_check(float(over_gib) * 2**30, avail, machine.mem_total(), ctx=int(ctx), ctx_user=ctx_user, stock_path=True)
    except Exception:
        return None
    if d:
        for line in d["lines"]:
            say(line, err=True)
    return d


def weights_ram_stage(a, model, ctx, cmd, machine, stock_path):
    """LAUNCHER-1165, plan stage: the weights_ram_check() figures from this plan and machine (Windows and Linux alike) and its lines said (to the terminal and the control
    page's log). Read-only: it changes nothing in the command. MoE models only (a dense model's RAM spill is load_mode_low_ram's job). The CPU-side part: stock path, the
    expert layers under --n-cpu-moe and the -ot expert overrides (gguf_plan.cpu_override_bytes, per tensor name; all of them and every other weight with -ngl 0) + token_embd when the model has its own output layer; plugin path, the plugin's RAM floor
    + the streamed-file term of ram_cap_decision (its own budget already follows the available RAM, LAUNCHER-1145). Tables read from the file (Flash-Next's n-gram table) are only
    named in a note. Linux inside a cgroup limit: the system's MemAvailable is used, not the limit (not handled). Returns the check's dict or None."""
    try:
        planner_path()
        from gguf_plan import model_layout, kv_bytes, cpu_override_bytes
        lay = model_layout(model)
        if not lay.get("n_layers") or not lay.get("expert_bytes_per_layer"):
            return None
        experts = float(sum((lay.get("expert_bytes_by_layer") or {}).values()) or lay["n_layers"] * lay["expert_bytes_per_layer"])
        ngl = arg_after(cmd, "-ngl", "--n-gpu-layers", "--gpu-layers")
        if str(ngl) == "0" or "--cpu-moe" in cmd or "-cmoe" in cmd:
            cpu_exp = experts
        else:
            ov = cpu_override_bytes(model, cmd)        # per tensor name, as llama.cpp places them (-ot and --n-cpu-moe in command order; ENGINE-1639 review finding 4)
            if ov is None:
                say("njae: could not read this plan's -ot / --n-cpu-moe placement: the RAM the weights need is not estimated", err=True)
                return None
            cpu_exp = ov["bytes"]
        table = float(lay.get("table_bytes", 0) or 0)
        side = float(lay.get("cpu_only_bytes", 0) or 0)
        if str(ngl) == "0":
            side = float(lay.get("total_bytes", 0)) - experts - table
        avail = getattr(machine, "mem_available", lambda: machine.mem_for_server(None))()
        total = machine.mem_total()
        if stock_path:
            need = side + cpu_exp
        else:              # the plugin sizes its own RAM from the available RAM (LAUNCHER-1145): only its floor (cache + the rest of the server) and the streamed-file term can fail to fit
            room0 = (avail or 0) - ram_keep_bytes(total or 0)
            need = WEIGHTS_PLUGIN_MIN_GIB * 2**30 + (RAM_STREAM_GIB * 2**30 if float(lay.get("total_bytes", 0)) > room0 else 0.0)
        kvq = kv_plan_type(cmd, False)          # the exact KV type (q4_0 sized as q4_0, not as q8_0; DeepSeek e76491fe note 3)
        d = weights_ram_check(need, avail, total, ctx=int(ctx), ctx_user=bool(getattr(a, "ctx", None)) and not getattr(a, "ctx_from_pick", False), stock_path=stock_path, cpu_expert_bytes=cpu_exp,
                              kv_at=(lambda c: kv_bytes(model, c, kv_q8=kvq)) if str(ngl) != "0" else None, table_bytes=table)
    except Exception as e:
        say(f"njae: could not estimate the RAM the weights need ({type(e).__name__}: {e})", err=True)
        return None
    if d:
        for line in d["lines"]:
            say(line, err=True)
    return d


def avail_reserve_gib(a, machine, stock=False, model=None):
    """GiB the plugin's cache may plan with: ram_cap_decision() with this machine's figures: (gib, avail, keep, decision) or None when it does not apply. Windows and Linux; --exact
    behaves as before (Windows keeps the reserve, Linux has none). Chain's Flash-Next probe 2026-11-13 and the 2026-11-17 daily-use run: without it the cache left 1.3 GB, then 0, available beside the open programs."""
    windows = bool(getattr(machine, "windows", False))      # (a test double without the field is not Windows)
    if not windows and getattr(a, "exact", False):
        return None
    try:
        avail, total = getattr(machine, "mem_available", lambda: machine.mem_for_server(None))(), machine.mem_total()
        limit = None if windows else getattr(machine, "cgroup_limit", lambda: None)()
    except Exception:
        return None
    size = None
    if model:
        try:
            size = sum(os.path.getsize(p) for p in model_parts(model))
        except OSError:
            size = None
    try:
        sg = float(os.environ.get("MOE_CACHE_STREAM_GIB", RAM_STREAM_GIB))
    except ValueError:
        sg = RAM_STREAM_GIB
    if getattr(a, "exact", False):
        size = None                       # --exact: exactly the figure of before the stream term
    d = ram_cap_decision(avail, total, windows=windows, ram_flag=a.ram, env_ram=env_ram_gib(), stock=stock, cgroup_limit=limit, model_bytes=size, stream_gib=sg)
    return (d["gib"], d["avail"], d["keep"], d) if d else None


LIMIT_FLOOR_GIB = 4.0       # LAUNCHER-1249: the whole-server limit is never under this (nor under the announced cache size)


def avail_limit_gb(decision, cap):
    """LAUNCHER-1249 (default ON, owner 2026-11-25): the whole-server memory limit (decimal GB) a ram_cap_decision() implies: available RAM at the start minus the reserve kept for the
    user's programs, never under max(4 GiB, the cache size the plan announced via NJAE_RAM_GIB = decision["gib"]). None when that limit is not below the plugin's own default cap
    `cap` (bytes, or None = no cap): then nothing is passed and the plugin keeps its cap. When it IS below, a start on a busy machine gets this lower limit (a change from before the
    release: the plugin used to cap at physical RAM minus 12.5 %). Pure."""
    if not decision:
        return None
    lim = decision["avail"] - decision["keep"]
    floor = max(LIMIT_FLOOR_GIB, float(decision.get("gib") or 0.0)) * 2**30
    lim = max(lim, floor)
    if cap and lim >= cap:
        return None
    return lim / 1e9


def live_follow_off_path(machine, stock=False):
    """LAUNCHER-1277: True when the plugin will NOT follow the system's RAM while running because it keeps its experts as file mappings: Linux's default path (NJAE_LINUX_VIEW
    not 0; the plugin's mclive::follows(file_view, is_windows) is the same rule). The plugin's own start-up line is the final word (a pack or a failed mapping uses private memory)."""
    return (not stock and not bool(getattr(machine, "windows", False)) and sys.platform.startswith("linux") and view_switch_on(os.environ.get("MOE_CACHE_LINUX_VIEW"))
            and not pack_wanted(os.environ.get("MOE_CACHE_PACK")))


def _prefetch_switch_on(v):
    """NJAE_PREFETCH_EXPERTS as the plugin reads it (src/mc_env.h flag_value, default on here): unset or blank = on; 0 / off / no / false = off; 1 / on / yes / true = on;
    a whole number is on when it is above 0 (so 00 and -1 are off); any other text = on."""
    s = (v or "").strip(C_SPACE).lower()
    if not s:
        return True
    if s in ("off", "false", "no"):
        return False
    if s in ("on", "true", "yes"):
        return True
    return int(s, 10) > 0 if re.fullmatch(r"[+-]?[0-9]+", s) else True      # strtoll over all of it: "0_0" is a word, not the number 0


VK_PIPELINE_CACHE_SUB = "vk-pipeline-cache"


def vk_pipeline_cache_dir(windows=None, env=None):
    """PATCH-1648 (engine-b2 12-23, critic_e97c669356db M1): the folder is the user's own. Linux: <CACHE_DIR>/vk-pipeline-cache (XDG_CACHE_HOME, the install's own cache, or
    ~/.cache). Windows: %LOCALAPPDATA%\\moe-cache\\vk-pipeline-cache (per user; patch 0110 uses the folder as given there), CACHE_DIR when LOCALAPPDATA is not set."""
    windows = (os.name == "nt") if windows is None else windows
    env = os.environ if env is None else env
    if windows and (env.get("LOCALAPPDATA") or "").strip():
        return os.path.join(env["LOCALAPPDATA"], "moe-cache", VK_PIPELINE_CACHE_SUB)
    return os.path.join(CACHE_DIR, VK_PIPELINE_CACHE_SUB)


def vk_pipeline_cache_private_dir(d, windows=None, make=True):
    """PATCH-1648 (main 12-23, 0110 review): the pipeline cache folder is the user's own and private. It is made here (mode 0700 on Linux, under the user's cache folder,
    never a shared temp folder; patch 0110 would otherwise make it with the umask). On Linux a folder that is a link, not a folder, not owned by this user, or open to group
    or others is not used (an existing one of ours is narrowed to 0700 first). On Windows the folder inherits the profile's access rules (per user). Then a test file is
    written and removed (critic f6b8e5f1 F2: a full disk or read-only folder is said at start, not only by llama.cpp's later warning). make=False (--dry-run,
    --plan-json; critic F5): nothing is made or written, only a folder that is already there is checked. None = ready, else why not."""
    windows = (os.name == "nt") if windows is None else windows
    try:
        if not os.path.lexists(d):
            if not make:
                return None
            os.makedirs(d, mode=0o700, exist_ok=True)
        if windows:
            if not os.path.isdir(d):
                return f"{d} is not a folder"
        else:
            st = os.lstat(d)
            import stat as _stat
            if not _stat.S_ISDIR(st.st_mode):
                return f"{d} is not a folder"
            if st.st_uid != os.getuid():
                return f"{d} belongs to another user"
            if st.st_mode & 0o077:
                if not make:
                    return None             # a real start narrows it to 0700
                os.chmod(d, 0o700)
                if os.lstat(d).st_mode & 0o077:
                    return f"{d} is open to other users and could not be made private"
        if make:
            fd, tmp = tempfile.mkstemp(prefix=".write-test-", dir=d)
            try:
                os.write(fd, b"x")
            finally:
                os.close(fd)
                os.remove(tmp)
        return None
    except OSError as e:
        return f"{d} cannot be used: {e.strerror or e}"


VK_CACHE_NAME_RE = re.compile(r"^ggml-vk-([0-9a-f]{4})-([0-9a-f]{4})-([0-9a-f]{8})-([0-9a-f]{32})\.cache$")
VK_CACHE_OLD_DAYS = 30                      # a file for an older driver of the same card goes after this many days without a save (a value of ours)
VK_WRITE_TEST_OLD_S = 3600                  # a .write-test-* file of a start killed between write and remove (PATCH-1674 G2)


def vk_pipeline_cache_sweep(d, now=None):
    """PATCH-1670 (critic f6b8e5f1 F8): patch 0110 writes one file per card and driver, ggml-vk-<vendor>-<device>-<driver>-<uuid>.cache, about 5-7 MB each, and never
    removes the file of an older driver. Per card (vendor and device) the newest file stays; any other file of that card whose last save (mtime) is over 30 days old is
    removed. mtime is the last SAVE, not the last use: 0110 saves only after a graph that compiled new pipelines, so a file loaded at every
    start keeps an old mtime (critic 0210a4df F1). One driver per card is never affected (its file is the newest); a card used with two drivers (dual boot, two
    Vulkan ICDs) can lose the older driver's file about monthly, which costs one slow first request on that driver (a patch-side touch on load would fix it). Files of another card, newer files, files that are not 0110's and links are left alone.
    Also removes our own .write-test-* files over 1 h old (a start killed between write and remove, PATCH-1674 G2). Returns the names removed; never raises."""
    now = time.time() if now is None else now
    gone, cards = [], {}
    try:
        names = os.listdir(d)
    except OSError:
        return gone
    for n in names:
        p = os.path.join(d, n)
        try:
            st = os.lstat(p)
        except OSError:
            continue
        import stat as _stat
        if not _stat.S_ISREG(st.st_mode):
            continue
        if n.startswith(".write-test-"):
            if now - st.st_mtime > VK_WRITE_TEST_OLD_S:
                try:
                    os.remove(p)
                    gone.append(n)
                except OSError:
                    pass
            continue
        m = VK_CACHE_NAME_RE.match(n)
        if m:
            cards.setdefault((m.group(1), m.group(2)), []).append((st.st_mtime, n, p))
    for files in cards.values():
        files.sort(reverse=True)
        for mt, n, p in files[1:]:
            if now - mt > VK_CACHE_OLD_DAYS * 86400:
                try:
                    os.remove(p)
                    gone.append(n)
                except OSError:
                    pass
    return gone


def vk_pipeline_user_dir_note(d, windows=None):
    """PATCH-1648 (critic f6b8e5f1 F3): patch 0110 turns the cache off for a folder that is not the user's own or is writable by group or others (Linux, macOS). Say so at
    start for the user's own GGML_VK_PIPELINE_CACHE_DIR, so the reason is not only in the server log. '' = nothing to add."""
    windows = (os.name == "nt") if windows is None else windows
    if windows:
        return ""
    try:
        st = os.stat(d)
    except OSError:
        return ""                           # 0110 makes a missing folder itself (mode 0700)
    if st.st_uid != os.getuid():
        return f"; llama.cpp will not use it: {d} belongs to another user"
    if st.st_mode & 0o022:
        return f"; llama.cpp will not use it: {d} is writable by group or others (chmod 700 {d} to use it)"
    return ""


def vk_pipeline_cache_stage(a, ls, env, cmd=None, machine=None, dry=False):
    """PATCH-1648 (main 12-23, the owner-approved fix; DECODE-1385 patch 0110): the pinned llama.cpp compiles every Vulkan compute pipeline again on each start, inside the
    first request (laptop RTX 4060, Qwen3.6-35B-A3B UD-IQ3_XXS, plain llama-server, forecast: first request 401-437 tok/s prompt and 16-17 s TTFT without a cache vs 888-890 and
    7.9-8.0 s with a warm one; later requests the same). Patch 0110 keeps the driver's compiled pipelines in GGML_VK_PIPELINE_CACHE_DIR. Exact: the driver builds the same
    pipelines, only the compile time changes. Set only where the kit's note lists 0110 (an official or older build would ignore it, but the start line would then be untrue);
    your own GGML_VK_PIPELINE_CACHE_DIR wins (empty = off); --no-vk-pipeline-cache and --exact leave it off; a command with --device none (CPU-only) has no Vulkan device and
    gets no folder (critic f6b8e5f1 F1). Runs after the command stage, so the CPU-only choice is known. One start line in every case where 0110 is in the kit."""
    _pm = re.search(r"patches ([0-9,]+)", llama_patch_line(ls) or "")
    if not (_pm and "0110" in _pm.group(1).split(",")):
        return None
    windows = bool(machine.windows) if machine is not None else None
    user = os.environ.get("GGML_VK_PIPELINE_CACHE_DIR")
    if user is not None:
        if user.strip():
            say(f"njae: Vulkan pipeline cache: your GGML_VK_PIPELINE_CACHE_DIR={user!r} is kept (llama.cpp warns if it cannot use it; the file it loads is shown from -lv 4){vk_pipeline_user_dir_note(user, windows)}")
        else:
            say("njae: Vulkan pipeline cache: off (your GGML_VK_PIPELINE_CACHE_DIR is empty)")
        return None
    dev = str(arg_after(cmd or [], "--device", "-dev") or "").strip().lower()
    if dev == "none":
        say("njae: Vulkan pipeline cache: not used (--device none: no GPU device)")
        return None
    if getattr(a, "vk_devices", None) is False:
        say("njae: Vulkan pipeline cache: not used (this llama-server lists no Vulkan device)")      # PATCH-1674 G4: a kit with 0110 but no Vulkan backend
        return None
    if getattr(a, "exact", False) or getattr(a, "no_vk_pipeline_cache", False):
        say("njae: Vulkan pipeline cache: off (" + ("--exact" if getattr(a, "exact", False) else "--no-vk-pipeline-cache") + "): llama.cpp compiles its GPU pipelines again in the first request of each start")
        return None
    d = vk_pipeline_cache_dir(windows=windows)
    why = vk_pipeline_cache_private_dir(d, windows=windows, make=not dry)
    if why:
        say(f"njae: Vulkan pipeline cache: off ({why}); llama.cpp compiles its GPU pipelines again in the first request of each start")
        return None
    if not dry:
        gone = [n for n in vk_pipeline_cache_sweep(d) if n.endswith(".cache")]        # a left .write-test-* file goes without a line
        if gone:
            say(f"njae: Vulkan pipeline cache: removed {len(gone)} old file(s) ({', '.join(gone[:4])}{', ...' if len(gone) > 4 else ''}): "
                "a newer file for the same card exists (a driver update makes a new file), and llama.cpp had not saved to this one for 30 days")
    env.append(("GGML_VK_PIPELINE_CACHE_DIR", d))
    say(f"njae: Vulkan pipeline cache: on (default): GPU pipelines compiled once are kept in {d} (GGML_VK_PIPELINE_CACHE_DIR"
        + ("; a dry run makes no folder" if dry else "") + "), so later starts answer the first request sooner "
        "(the first start after an install or a driver update still compiles them); --no-vk-pipeline-cache turns it off")
    return d


# ENGINE-1873 P9a: launcher flag -> plugin variable for the L3 engine paths (all opt-in, not measured; the plugin prints whether each one is used and why not)
L3_FLAGS = (("l3_hot", "--l3-hot", "MOE_CACHE_L3_HOT", "the L3 hot set: the most-used experts stay on one L3 cache group each"),
            ("l3_nta", "--l3-nta", "MOE_CACHE_L3_NTA", "cold rows prefetched 4 ahead with PREFETCHNTA, hot rows not (AMD x86 only; needs --l3-hot)"),
            ("l3_pf", "--l3-pf", "MOE_CACHE_L3_PF", "cold rows prefetched 4 ahead, hot rows not (x86; needs --l3-hot)"),
            ("l3_cat", "--l3-cat", "MOE_CACHE_L3_CAT", "an L3 way split through Linux resctrl (needs root)"),
            ("large_pages", "--large-pages", "MOE_CACHE_LARGE_PAGES", "large pages for the expert cache (Linux transparent huge pages)"),
            ("ccd_wa", "--ccd-wa", "MOE_CACHE_CCD_WA", "the weight / attention CCD split: the expert executor on the L3 groups outside llama.cpp's -C / -Cr mask"))


def l3_engine_env(a, env, environ=None, stock=False):
    """ENGINE-1873 P9a. Each flag sets its plugin variable to 1, with one start line. --exact refuses the flags (placement only, but not measured, and --exact
    is the plain path); a value you set yourself is kept and said (LAUNCHER-1872 pattern). --l3-nta without --l3-hot is refused (the plugin uses it only
    inside the hot set). Appends to env; returns the variables set."""
    environ = os.environ if environ is None else environ
    exact = getattr(a, "exact", False)
    hot = bool(getattr(a, "l3_hot", False)) or (environ.get("MOE_CACHE_L3_HOT") or "").strip() not in ("", "0")
    out = []
    for dest, flag, var, what in L3_FLAGS:
        user = environ.get(var)
        if getattr(a, dest, False):
            if stock:       # critic 011df4a1 F5: said, not dropped silently
                say(f"njae: {flag} not used: the stock engine runs without the plugin ({what})")
                continue
            if exact:
                say(f"njae: --exact: {flag} not used ({what}; opt-in and not measured, --exact keeps the plain path)")
                continue
            if dest in ("l3_nta", "l3_pf") and not hot:
                say(f"njae: {flag} not used: it needs --l3-hot (it changes how the rows of experts outside the hot set are prefetched)", err=True)
                continue
            if user is not None and user.strip() != "1":
                say(f"njae: {flag}: your {var}={user!r} is kept (the flag would set 1)")
                continue
            if user is None:
                env.append((var, "1"))
                out.append(var)
            say(f"njae: {flag}: {var}=1 ({what}; opt-in, not measured; the plugin prints whether it is used)")
        elif exact and not stock and user is not None and user.strip() not in ("", "0"):
            say(f"njae: --exact: your {var}={user!r} is kept ({what}; opt-in, not measured); the plugin prints whether it is used")
    return out


FAST_SERVER_REST_GIB = 3.0 + 3.5      # the margin and the rest of the server the cache plan takes off its RAM figure (memory_env_stage; guesses from our test PC)


def fast_cache_share_line(a, model, cache_gib, n_cpu_moe=None, expert_bytes_per_layer=None, n_layers=None):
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
        cpu_layers = n_layers if n_cpu_moe is None else max(0, min(int(n_cpu_moe), n_layers))
        cpu_bytes = float(expert_bytes_per_layer) * cpu_layers
    except Exception:
        return None
    if cpu_bytes <= 0:
        return None
    share = max(0.0, float(cache_gib)) * 2**30 / cpu_bytes
    if share >= 0.5:
        return None
    return (f"njae: --fast: the planned expert cache holds about {100 * share:.0f} % of the experts on the CPU side; on our test PC a cache this small changed answers "
            "(KLD 0.044, same top token 89 %, a deliberately small cache, drafting off); leave --fast off for same-meaning answers")


def fast_cache_share_stage(a, model, env, n_cpu_moe, stock, environ=None):
    """Prints the ENGINE-1969 --fast line on the final plan: the planned cache is the MOE_CACHE_RAM_GIB this plan passes, else the user's own one in the
    environment, minus FAST_SERVER_REST_GIB (at least 0.5 GiB, as the plan line says); no figure, no line."""
    if stock or not getattr(a, "fast", None):
        return None
    environ = os.environ if environ is None else environ
    raw = dict(env).get("MOE_CACHE_RAM_GIB") or environ.get("MOE_CACHE_RAM_GIB")
    try:
        gib = float(raw)
    except (TypeError, ValueError):
        return None
    line = fast_cache_share_line(a, model, max(gib - FAST_SERVER_REST_GIB, 0.5), n_cpu_moe=n_cpu_moe)
    if line:
        say(line, err=True)
    return line


def memory_env_stage(a, ls, lib, model, profile, stock, gcache, machine):
    """ENGINE-029, stage "plugin environment": how the plugin is loaded (preload or backend path), the cache and memory settings of the plugin in environment form (RAM, cap, peers) and the memory cap the plan prints. --gpu-cache falls back to static layers when the plugin can only be loaded as a file. Returns (load settings, load method, gpu cache setting, environment, memory cap or None)."""
    load, method = ([], "none (stock)") if stock else plugin_load_env(ls, lib, a.load_method, model, stock, machine=machine, say_line=False, exact=getattr(a, "exact", False))
    if gcache != "off" and not stock and method == "path":
        # the plugin can feed llama.cpp's GPU cache only when preloaded; loaded as a file it would let the GPU read experts that are not in RAM (T7)
        say("njae: --gpu-cache needs a llama-server that links its backends directly (LD_PRELOAD loading); this one loads them as files "
            "(GGML_BACKEND_PATH): using static GPU expert layers instead", err=True)
        gcache = "off"
    env = load + [("MOE_CACHE_SIZE_GIB", "auto"), ("MOE_CACHE_GGUF", model), ("MOE_CACHE_PROFILE", profile)]
    if getattr(a, "vk_visible", None):
        env.append(("GGML_VK_VISIBLE_DEVICES", a.vk_visible))      # LAUNCHER-1501: the card auto_gpu_device picked, alone (stock and plugin alike)
    limit_env = [None]            # LAUNCHER-1249: the limit passed as MOE_CACHE_MAX_RAM_GB by this plan (decimal GB), shown by the cap line below
    if a.ram:
        env.append(("MOE_CACHE_RAM_GIB", ram_gib(a.ram)))
    elif (ar := avail_reserve_gib(a, machine, stock, model)):
        gib, avail, keep, dec = ar
        env.append(("MOE_CACHE_RAM_GIB", f"{gib:.3f}"))
        # the plugin's budget = this - margin (1 GiB + the prompt-cache reserve, up to 2 GiB) - the rest of the process (3.5 GiB guess until measured), at least 0.5 GiB; fixed at the start
        # (with the variable set the plugin does not read the available RAM again after the upload)
        expect = gib - 3.0 - 3.5
        say(f"njae: RAM: {dec['why']}: the cache plans with "
            f"{gib:.1f} GiB, about {max(expect, 0.5):.1f} GiB of expert cache after the margin and the rest of the server; fixed at the start (--ram GB sets it by hand). "
            "Source: the 3.0 GiB margin and the 3.5 GiB for the rest of the server are guesses from our test PC, not measured on this machine")
        if expect < 2.0:
            say("njae: warning: very little RAM is available for the expert cache (under 2 GiB): the server will be slow; close programs, or pass --ram GB to give it more", err=True)
        # LAUNCHER-1249: the whole-server limit this plan computed (available RAM at the start minus the reserve) goes to the plugin too, so its own cap (physical RAM minus
        # 12.5 %, above this limit on a busy machine) can never exceed the launcher's. The user's own --max-ram / MOE_CACHE_MAX_RAM_GB wins (the lines below).
        lim_gb = avail_limit_gb(dec, machine.mem_cap())
        if lim_gb is not None and not a.max_ram and not os.environ.get("MOE_CACHE_MAX_RAM_GB"):
            env.append(("MOE_CACHE_MAX_RAM_GB", f"{lim_gb:.3f}"))
            limit_env[0] = lim_gb
    try:
        lk = live_keep_decision(machine.mem_total(), stock=stock, exact=getattr(a, "exact", False), env_keep=os.environ.get("MOE_CACHE_AVAIL_KEEP_GIB"),
                                off=os.environ.get("MOE_CACHE_LIVE_FOLLOW"), windows=bool(getattr(machine, "windows", False)))
    except Exception:
        lk = None
    if (not lk and getattr(machine, "windows", False) and not stock and not getattr(a, "exact", False) and not os.environ.get("MOE_CACHE_AVAIL_KEEP_GIB")
            and os.environ.get("MOE_CACHE_LIVE_FOLLOW") not in ("0", "off", "no")):       # R19: the plan says where the pick comes from
        say("njae: live RAM follow: off (default on Windows; the cache keeps the size it was planned with); NJAE_LIVE_FOLLOW=1 turns it on")
    if lk:
        env.append(("MOE_CACHE_AVAIL_KEEP_GIB", f"{lk:.3f}"))
        if live_follow_off_path(machine, stock):
            say("njae: live RAM follow: off on Linux's default path (the cached experts are read-only file mappings: page cache the kernel manages itself); "
                "NJAE_LINUX_VIEW=0 uses private memory, where the cache follows the system's available RAM; the plugin's own line says which applies")
        else:
            say(f"njae: live RAM follow: while the server runs the cache gives experts back when the system's available RAM falls under {lk:.1f} GiB and takes them back slowly above it "
                "(about 1 GiB over the line, 256 MiB a second); it can only give back the cache's own memory; NJAE_LIVE_FOLLOW=0 turns it off" + ("" if not getattr(machine, "windows", False) else " (switched on here by NJAE_LIVE_FOLLOW=1)"))
    # MEM-1387 (owner 2026-12-05, PC A/B mem1387_20261205: load peak 30.9/27.9 -> 19.6/19.4 GB, prompt and decode equal, answers identical 4/4): on Windows the kit's
    # llama.cpp (patch 0097) maps the model without the whole-file PrefetchVirtualMemory. Your own LLAMA_NO_MMAP_PREFETCH (0 = off) wins; --exact leaves it unset; Linux unchanged.
    if getattr(machine, "windows", False) and not getattr(a, "exact", False) and "LLAMA_NO_MMAP_PREFETCH" not in os.environ:
        env.append(("LLAMA_NO_MMAP_PREFETCH", "1"))      # harmless on an official llama.cpp (it ignores it); the plan line only where the server carries patch 0097
        _pm = re.search(r"patches ([0-9,]+)", llama_patch_line(ls) or "")
        if _pm and "0097" in _pm.group(1).split(","):
            say("njae: model load: no whole-file prefetch (LLAMA_NO_MMAP_PREFETCH=1, default on Windows: lower RAM peak while loading; LLAMA_NO_MMAP_PREFETCH=0 or --exact keeps llama.cpp's)")
    # ENGINE-1569 (owner 2026-12-19: "Turn AVX512 by default"): the kit's llama.cpp (patch 0108) runs its AVX-512 IQ dot kernels by default in AVX-512 builds
    # (bit-identical to the AVX2 ones: speed only) and prints its own on/off line. R19: --exact turns them off explicitly, unless you set GGML_IQ_AVX512 yourself.
    if getattr(a, "exact", False):
        _iq_user = os.environ.get("GGML_IQ_AVX512")
        if _iq_user is None:
            env.append(("GGML_IQ_AVX512", "0"))          # harmless on an official llama.cpp (it ignores it); the plan line only where the server carries patch 0108
        _pm = re.search(r"patches ([0-9,]+)", llama_patch_line(ls) or "")
        if _pm and "0108" in _pm.group(1).split(","):
            if _iq_user is None:
                say("njae: --exact: llama.cpp's AVX-512 IQ kernels off (GGML_IQ_AVX512=0; they are on by default, bit-identical to the AVX2 ones)")
            else:
                say(f"njae: --exact: your GGML_IQ_AVX512={_iq_user!r} is kept (--exact would set 0); llama.cpp prints whether its AVX-512 IQ kernels are on")
        # ENGINE-1757 (patch 0118): the AVX-512 Q4_K/Q6_K/IQ4_XS/MXFP4 kernels are on by default where their start check picks them (bit-identical to the AVX2
        # ones); --exact turns them off the same way, unless you set GGML_K_AVX512 yourself.
        _k_user = os.environ.get("GGML_K_AVX512")
        if _k_user is None:
            env.append(("GGML_K_AVX512", "0"))           # harmless on an official llama.cpp (it ignores it); the plan line only where the server carries patch 0118
        if _pm and "0118" in _pm.group(1).split(","):
            if _k_user is None:
                say("njae: --exact: llama.cpp's AVX-512 Q4_K/Q6_K/IQ4_XS/MXFP4 kernels off (GGML_K_AVX512=0; they are on by default where their start check picks them, bit-identical to the AVX2 ones)")
            else:
                say(f"njae: --exact: your GGML_K_AVX512={_k_user!r} is kept (--exact would set 0); llama.cpp prints whether its AVX-512 Q4_K/Q6_K/IQ4_XS/MXFP4 kernels are on")
    # DECODE-1424 (patch 0112, off unless GGML_VK_MMVQ_IQ=1): the Vulkan integer-dot mat-vec for IQ2/IQ3 weights quantizes the activations to q8_1, so its
    # answers are not plain llama.cpp's. --exact turns it off even when you set it yourself (critic 274f85dd F5, main's ruling 2026-12-24) and says so.
    if getattr(a, "exact", False) and (os.environ.get("GGML_VK_MMVQ_IQ") or "").strip() == "1":
        env.append(("GGML_VK_MMVQ_IQ", "0"))
        say("njae: --exact: your GGML_VK_MMVQ_IQ=1 is set to 0 (patch 0112's integer mat-vec quantizes the activations, so its answers are not plain llama.cpp's)")
    # ENGINE-1767 (main's ruling 12-27, rule 6): the plugin's expert executor splits experts by CCD (MOE_CACHE_CCD_SPLIT, default pinned on CPUs with two or more L3 groups;
    # the same bytes computed). --exact turns it off unless you set it yourself. The plugin prints its own on / off line; the launcher line only where the plugin runs.
    if getattr(a, "exact", False):
        _ccd_user = os.environ.get("MOE_CACHE_CCD_SPLIT")
        if _ccd_user is None:
            env.append(("MOE_CACHE_CCD_SPLIT", "0"))
            if not stock:
                say("njae: --exact: the expert executor's CCD split off (NJAE_CCD_SPLIT=0; on by default on CPUs with two or more L3 cache groups, same bytes computed)")
        elif not stock:
            say(f"njae: --exact: your NJAE_CCD_SPLIT={_ccd_user!r} is kept (--exact would set 0); the plugin prints whether its CCD split is on")
    # PREFILL-093 (patch 0111, on in the kit's llama.cpp): with a unified KV cache, an idle conversation too big for --cache-ram keeps its cells when another request
    # starts, instead of being cleared and read again in full. Rule 6: one start line, its own off switch (LLAMA_IDLE_KEEP_UNCACHED=0), and --exact sets it to 0 (stock)
    # unless you set it yourself. Only where the server carries patch 0111; an official llama.cpp ignores the variable.
    _pm = re.search(r"patches ([0-9,]+)", llama_patch_line(ls) or "")
    if _pm and "0111" in _pm.group(1).split(","):
        _ik_user = os.environ.get("LLAMA_IDLE_KEEP_UNCACHED")
        if _ik_user is not None:
            say(f"njae: idle slots: your LLAMA_IDLE_KEEP_UNCACHED={_ik_user!r} is kept (0 = llama.cpp's own: an idle conversation too big for --cache-ram is cleared when another request starts)")
        elif getattr(a, "exact", False):
            env.append(("LLAMA_IDLE_KEEP_UNCACHED", "0"))
            say("njae: --exact: idle slots as in llama.cpp (LLAMA_IDLE_KEEP_UNCACHED=0): an idle conversation too big for --cache-ram is cleared when another request starts")
        else:
            say("njae: idle slots: a conversation too big for --cache-ram stays in the KV cache while another request runs, and is cleared only when the cells are needed "
                "(patch 0111, default on; LLAMA_IDLE_KEEP_UNCACHED=0 or --exact clears it as llama.cpp does)")
    # SERVER-1743 (patch 0119, on in the kit's llama.cpp): context checkpoints also at tool turns, so an agent history sent in one request (a resumed session, a new
    # server) is not read again from the start after an edit back. Rule 6: one start line, its own off switch (LLAMA_CKPT_TOOL_TURNS=0), and --exact sets it to 0
    # unless you set it yourself. Only where the server carries patch 0119; an official llama.cpp ignores the variable.
    if _pm and "0119" in _pm.group(1).split(","):
        _ct_user = os.environ.get("LLAMA_CKPT_TOOL_TURNS")
        if _ct_user is not None:
            say(f"njae: checkpoints at tool turns: your LLAMA_CKPT_TOOL_TURNS={_ct_user!r} is kept (0 = llama.cpp's own: checkpoints only where a user message starts)")
        elif getattr(a, "exact", False):
            env.append(("LLAMA_CKPT_TOOL_TURNS", "0"))
            say("njae: --exact: checkpoints as in llama.cpp (LLAMA_CKPT_TOOL_TURNS=0): only where a user message starts")
        else:
            say("njae: checkpoints at tool turns: an agent conversation sent in one request (a resumed session, a new server) keeps checkpoints between its tool "
                "results, so an edit back is not read again from the start (patch 0119, default on; LLAMA_CKPT_TOOL_TURNS=0 or --exact turns it off)")
    # LAUNCHER-1396 (owner 2026-12-06, "Preload in background"): patch 0097 leaves the model file cold, so the plugin's warm start read about 12.6 GiB from disk inside turn 1
    # (35B at 128k, Windows: prompt -12 %). The plugin now asks the system to read exactly the warm start's file ranges in the background while llama.cpp loads
    # (MOE_CACHE_PREFETCH_EXPERTS; default on Windows, off on Linux, where llama.cpp keeps its own read-ahead; needs a plugin newer than v0.3.9.2, an older one ignores it).
    # R19: --exact turns it off explicitly (not left to the plugin's default), unless you set the variable yourself; the plan line says where the pick comes from.
    if not stock:
        _pf_user = os.environ.get("MOE_CACHE_PREFETCH_EXPERTS")
        if getattr(a, "exact", False):
            if _pf_user is None:
                env.append(("MOE_CACHE_PREFETCH_EXPERTS", "0"))
        elif getattr(machine, "windows", False) and _prefetch_switch_on(_pf_user) and profile and os.path.exists(profile):
            # owner 2026-12-06 "only when the file fits RAM": the plugin decides (the smallest of its RAM cap, physical RAM minus its margin and the limit the cache is sized under),
            # so the launcher does not predict it: the two could disagree (critic 2026-12-06, --max-ram 0, caps above physical RAM)
            say(f"njae: expert read-ahead: the cache's warm-start experts (from the usage profile {profile}) are asked for from the system in the background while the model loads (a hint) when the model file fits "
                "the RAM limit; the plugin prints its decision (built, not measured at this version); NJAE_PREFETCH_EXPERTS=0 turns it off; --exact passes 0 unless you set "
                "NJAE_PREFETCH_EXPERTS yourself (your value wins)")
    # PREFILL-1786: token slices change a long-prompt block's batch shape, and the laptop check (12-27, Qwen3.6-35B-A3B-UD-IQ3_XXS) showed the first token's
    # probabilities move a little (same top token): --exact turns them off explicitly, unless you set MOE_CACHE_TOKEN_SLICE yourself (your value wins)
    if not stock and getattr(a, "exact", False) and os.environ.get("MOE_CACHE_TOKEN_SLICE") is None:
        env.append(("MOE_CACHE_TOKEN_SLICE", "0"))
    cap = machine.mem_cap()
    if a.max_ram:
        env.append(("MOE_CACHE_MAX_RAM_GB", a.max_ram))
    elif limit_env[0] is not None:
        cap = limit_env[0] * 1e9
    if a.peers and not stock:
        # N2/MM2 (PROTOTYPE): the plugin writes its memory use into this folder once a second and reads the other servers' files; a quiet server gives memory to a busy
        # one. --ram stays this server's own share. A stock llama-server (no plugin) is not in the folder: --share-ram counts it at start.
        peers_dir = os.path.join(CACHE_DIR, "peers")
        env.append(("MOE_CACHE_PEERS", peers_dir))
        if cap:
            env.append(("MOE_CACHE_PEER_CAP_GIB", f"{cap / 2**30:.2f}"))
        say(f"njae: --peers is a PROTOTYPE: this server shares {(cap or 0) / 2**30:.1f} GiB with every njae server that names {peers_dir}; not run with two real servers yet (docs/reference/platforms.md)")
    l3_engine_env(a, env, stock=stock)
    if cap:
        say(f"njae: memory cap {cap / 2**30:.1f} GiB ({cap / 1e9:.1f} GB) for the whole server (" + ("--max-ram" if a.max_ram else "MOE_CACHE_MAX_RAM_GB" if os.environ.get("MOE_CACHE_MAX_RAM_GB")
            else "RAM available now minus the reserve for your programs, at least max(4 GiB, the cache size), passed to the plugin" if limit_env[0] is not None
            else "physical RAM minus max(4 GiB, 12.5 %)") + "; --max-ram GB changes it)")
        if a.ram and float(a.ram) * 1e9 > cap:
            say(f"njae: --ram {a.ram} GB is above the memory cap: the cap ({cap / 1e9:.1f} GB) wins", err=True)
    return load, method, gcache, env, cap


def approx_stage(a, model):
    """QUALITY-970, stage "approximate tier": --approx safe|careful|aggressive turns on a group of the switches below (bin/moe_cache_approx.py): a.fast, the 8-bit KV cache
    (a.approx_kv) and the model's own MTP drafting (a.approx_spec). Off unless asked. Your own --fast wins; --exact and --stock refuse. Sets a.approx_info (the control page and --plan-json show it)."""
    a.approx_kv = a.approx_spec = False
    a.approx_info = None
    if getattr(a, "preset", None):          # LAUNCHER-1770: --preset max takes, per class, the strongest mode with a passing gate record for this model
        import moe_cache_preset as mp
        ps = mp.preset_settings(a.preset, os.path.basename(model), dense=is_dense_model(model), no_mtp=getattr(a, "mtp", None) is False)
        for line in ps["lines"]:
            say(line)
        if a.preset == "max":
            a.approx, a.approx_off = ps["approx"], list(ps["approx_off"])
    try:          # critic M1 (R22): a file named like a catalogue model that is not byte-equal to it is said at every start (server, launch --model PATH, the page's plan)
        import moe_cache_pick as pk0
        k0 = next((k_ for k_, m_ in pk0.MODELS.items() if re.search(m_["pattern"], os.path.basename(model))), None)
        n0 = pk0.local_note(k0, model) if k0 and os.path.isfile(model) else ""
        if n0:
            say(f"njae: {os.path.basename(model)} is named like {pk0.MODELS[k0]['name']}: {n0}")
    except Exception:
        pass
    if a.exact and (a.fast or a.mtp) and not a.long_prompt:          # (--long-prompt --exact is refused with its own message in kv_stage)
        raise SystemExit(f"--exact does not go with {'--fast' if a.fast else '--mtp'}: --exact turns every mode off that changes tokens and gives the answers of plain llama.cpp")
    if not a.fast and not a.approx and not a.exact and not a.stock:         # LAUNCHER-984: an expert-skipping row marked "won" in TOKEN_MODES is on by default (none is today)
        import moe_cache_approx as ax0
        lvl = ax0.default_expert_level()
        if lvl:
            a.fast = lvl
            say(f"njae: --fast={lvl} is on by default (measured as a win, TOKEN_MODES in bin/moe_cache_approx.py); --exact turns it off")
    if not a.approx:
        if a.approx_off or a.approx_unverified:
            raise SystemExit("--approx-off / --approx-unverified need --approx safe|careful|aggressive")
        return
    import moe_cache_approx as ax
    if a.approx != "exact" and is_dense_model(model):         # critic M1 (R22): a dense model has no experts to skip; the gates were measured on MoE models only
        say(f"njae: --approx {a.approx} is NOT applied: this model is dense (no expert tensors); the tiers' 8-bit KV cache, expert skipping and drafting "
            "were gate-checked on MoE models only, so a dense file runs with the default settings (pass -- -ctk q8_0 -ctv q8_0 to choose a KV type yourself)")
        a.approx = ""
        a.approx_off = a.approx_unverified = None
        return
    if a.approx != "exact" and (a.exact or a.stock):
        raise SystemExit(f"--approx {a.approx} does not go with --{'exact' if a.exact else 'stock'}: the tier changes the answers, that option asks for the same answers as stock")
    try:
        r = ax.resolve(a.approx, os.path.basename(model), off=a.approx_off, unverified=a.approx_unverified, user_fast=a.fast, dense=is_dense_model(model))
    except ax.ApproxError as e:
        raise SystemExit(str(e))
    if r["fast"] and not a.fast:
        a.fast = r["fast"]
        a.fast_from_approx = a.approx            # critic #6 low: the lines that name the flag say --approx, not --fast, when --approx set it
    a.approx_kv, a.approx_spec = r["kv"], r["spec"]
    if r["kv"] and not a.fast and not getattr(a, "long_prompt", False) and not a.no_long_prompt:
        a.long_prompt = a.lp_from_approx = True              # (lp_from_approx: set by --approx, not typed by the user: the 35B rules below treat it like the default) safe keeps the long-prompt mode where it applies (-ub 4096 with the same 8-bit KV cache); kv_stage turns the KV cache on anyway where it does not
    for l in r["lines"]:
        say(l)
    a.approx_info = {"tier": r["tier"], "gate": r["gate"], "modes": r["modes"], "canary": None}


def dense_kv_unknown_note(model, ctx):
    """DENSE-SWA (R22: no silent skip): the start line for a dense model whose KV cache layout the planner does not model (kv_bytes() is None: MLA, a sliding-window
    architecture not read at the llama.cpp source, chunked windows), so the f16 -> q8_0 KV step cannot be checked; None when the layout is known (the fit was skipped for
    another reason, e.g. no GPU memory figure, which gpu_stage reports) or the header cannot be read."""
    try:
        planner_path()
        import gguf_plan as gp_
        if gp_.kv_bytes(model, int(ctx)) is not None:
            return None
        arch = gp_.read_meta(gp_.shards(model)[0]).get("general.architecture", "?")
    except Exception:
        return None
    return (f"njae: context {int(ctx) // 1024}k: the launcher cannot size the KV cache of this model's layout ({arch}: not modelled), so it does not check that the f16 KV "
            "cache fits the GPU next to the model and keeps f16; llama.cpp's --fit places the layers and may move some to the CPU (slower decode). "
            "If decode is slow, -- -ctk q8_0 -ctv q8_0 halves the KV cache (answers can differ slightly)")


def mtp_dense_stage(a, extra, ctx, ls, machine, mtp_list, dense):
    """LAUNCHER-1641: a dense model's MTP default per machine (mtp_decide turns it on like a MoE model's; this stage keeps it or takes it off). The GPU fit of the plan with MTP (its head
    layer plus the draft context, mtp_draft_estimate_mib) and without (the head is skipped where llama-server skips it) at the KV type the dense ladder picks (f16 when it fits, else
    q8_0), then mtp_forecast. Only the launcher's own default: your --mtp, --no-mtp, --exact and your own --spec-type never reach it. Returns mtp_list (empty when MTP was taken
    off; extra is changed in place). Unknown fit (no GPU figure, an unreadable layout): MTP stays on, said."""
    if not dense or not mtp_list or not getattr(mtp_list, "added", False) or getattr(a, "mtp", None) is True:
        return mtp_list
    try:
        planner_path()
        from gguf_plan import mtp_draft_estimate_mib
        rule = dense_spill_rule_applies(a, ctx, machine, extra)
        off_extra = mtp_strip(extra, list(mtp_list))
        on = dense_gpu_fit_pair(a, a.model, ctx, machine, skip_mtp=False, rule=rule, swa_full=swa_full_in(extra), n_seq=np_in(extra))
        off = dense_gpu_fit_pair(a, a.model, ctx, machine, skip_mtp=mtp_layer_skipped(ls, off_extra, machine), rule=rule, swa_full=swa_full_in(extra), n_seq=np_in(extra))
        if not on or not off:
            say("njae: MTP on (dense): the GPU fit of this model is not known here, so the per-machine forecast cannot weigh it; --no-mtp turns it off")
            return mtp_list
        dub = arg_after(extra, "--spec-draft-n-ubatch")
        draft_gib = mtp_draft_estimate_mib(a.model, ctx, int(dub) if str(dub or "").isdigit() else int(getattr(a, "plan_ub", None) or 512), floor=False,
                                           shared=draft_compute_shared(ls, extra))[0] / 1024     # the estimate, not the fit floor; shared as the fit counts it (LAUNCHER-1635, critic 0fec64fd M5 low)
        pick = lambda pr: pr[0] if pr[0]["fits"] else pr[1]             # the dense ladder's pick (kv_stage): f16 when it fits, else q8_0
        r_off, r_on = pick(off), pick(on)
        over_on = max(r_on["need_gib"] + draft_gib - r_on["free_gib"], 0.0)
        fc = mtp_forecast(ctx, dense=True, ram_gib_off=r_off["over_gib"], ram_gib_on=over_on, weights_gib=r_off["model_gib"] + r_off["kv_gib"])
        rule = mtp_rule_dense(r_off["over_gib"], r_off["model_gib"])
    except Exception as e:          # R22: said, not silent; MTP stays as mtp_decide left it
        say(f"njae: MTP on (dense): the per-machine forecast could not be made ({type(e).__name__}: {e}); --no-mtp turns it off", err=True)
        return mtp_list
    if rule is not None:                     # v2c': the rule decides; the forecast is kept for the plan table
        fc = dict(fc, on=rule["on"], rule=rule)
        say(mtp_rule_line(rule))
    else:
        say(f"njae: MTP: not decided by the per-machine rule: under {MTP_RULE_DENSE_RAM * 100:.0f} % of the model runs from system RAM without MTP; "
            "the forecast from our PC's and an outside tester's constants is used")
        say(mtp_forecast_line(fc, ctx, True))
    a.mtp_forecast = fc
    if fc["on"]:
        return mtp_list
    extra[:] = mtp_strip(extra, list(mtp_list))
    return MtpArgs()


def learned_ffn_ram(a, model, cmd=None, extra=()):
    """LAUNCHER-1839 part 3 (rule 8, main 12-27): (blocks, GiB) of the FFN weights the learned dense count puts in RAM, or (0, 0.0). From the -ot in cmd when given
    (the command already holds it), else from the learned count the room stage found (a.dense_ffn_k) when command_stage will apply it (no --no-ffn-ram, no -ot / -ngl of
    yours). The GPU estimates of the dense plan do not count this, so the lines that report a spill subtract it."""
    try:
        planner_path()
        from gguf_plan import ffn_layers
        ffn, blocks, n_next = ffn_layers(model)
        main = sorted(b for b in ffn if b < blocks - n_next)
        off = []
        if cmd is not None:
            ot = arg_after(cmd, "-ot", "--override-tensor") or ""
            m = re.match(r"blk\\\.\(([0-9|]+)\)\\\.ffn_", ot)
            off = [int(x) for x in m.group(1).split("|")] if m else []
        else:
            k = getattr(a, "dense_ffn_k", None)
            applies = not getattr(a, "cpu_only", False) and (getattr(a, "auto_fit", False) or not getattr(a, "no_auto_fit", False))      # command_stage's own gate (critic 3b9e22a9 N1)
            if k and applies and not getattr(a, "no_ffn_ram", False) and not any(x in ("-ot", "--override-tensor", "-ngl", "--n-gpu-layers", "--gpu-layers") or str(x).startswith(("--override-tensor=", "--n-gpu-layers=", "--gpu-layers=")) for x in extra):
                off = main[-int(k):]
        return len(off), sum(ffn.get(b, 0) for b in off) / 2**30
    except Exception:
        return 0, 0.0


def user_min_tokens_warn(env, slack, where, who, under=None):
    """Your NJAE_GPU_MIN_TOKENS keeps the long-prompt block on where the room left for it is too small: cap it to that room (unless your own cap stands) and say the risk.
    where: what took the room ("after llama.cpp's GPU layers", "after your --n-cpu-moe N's GPU expert layers"); who: what would have switched it off. Returns env."""
    user_cap = (os.environ.get("MOE_CACHE_GPU_BLOCK_CAP_MIB") or "").strip()
    if user_cap or env_has(env, "MOE_CACHE_GPU_BLOCK_CAP_MIB"):
        capped = f"your NJAE_GPU_BLOCK_CAP_MIB={user_cap} stands" if user_cap else f"it is capped at {dict(env).get('MOE_CACHE_GPU_BLOCK_CAP_MIB')} MiB"
    else:
        capped = f"it is capped at {max(64, slack)} MiB"
        env = env + [("MOE_CACHE_GPU_BLOCK_CAP_MIB", str(max(64, slack)))]
    under = under or f"the plugin's {BLOCK_HEADROOM_MIN_MIB_LAUNCHER} MiB block headroom"
    say(f"njae: WARNING: your NJAE_GPU_MIN_TOKENS={os.environ['MOE_CACHE_GPU_MIN_TOKENS'].strip()} keeps the long-prompt GPU block on, but {where} only "
        f"{slack} MiB is left for it, under {under}: its blocks will mostly run on the CPU, and on cards whose free figure "
        f"overstates the room (Windows AMD / Intel) a block can spill. {capped[0].upper() + capped[1:]}; unset it to let {who} switch the block off", err=True)
    return env


def pinned_block_stage(a, env, tuned, stock, ncmoe_user, ncmoe, exact=False, extra=(), user_extra=()):
    """LAUNCHER-1892 (rule 8, found by mtp-fit-1): with a --n-cpu-moe of yours the floor's block-off and the block cap (floor_block_off_stage, block_cap_stage) did not act,
    so the long-prompt GPU block came back on, silently, where the room left after the GPU expert layers is under the plugin's headroom (a spill risk on Windows AMD / Intel).
    The room now follows the --n-cpu-moe that runs, whoever chose it (the planner's block_room_by_cpu_layers): under block_off_under_mib (the plugin's headroom, critic bcfaa275 F2) the block is off
    (NJAE_GPU_MIN_TOKENS=0), under the block's full room it is capped there (NJAE_GPU_BLOCK_CAP_MIB), each with one start line. Your --n-cpu-moe stands; a
    NJAE_GPU_MIN_TOKENS or NJAE_GPU_BLOCK_CAP_MIB of yours wins (the first with the floor's warning). Not with stock, --exact, NJAE_GPU_CHUNKS=0, a GPU
    expert cache or a plugin without the cap (no room list then). Returns env."""
    t = tuned or {}
    rooms = t.get("block_room_by_cpu_layers")
    if stock or exact or ncmoe_user is None or not rooms or t.get("gpu_cache_mib") or gpu_chunks_off(env) or getattr(a, "plan_lib_nocap", False) or getattr(a, "hybrid", False):
        return env
    n = running_cpu_layers(ncmoe, extra, user_extra)
    if n is None:
        say(f"njae: long-prompt GPU block: not sized against your placement (an -ot of yours moves expert layers); the plugin's own room check at load applies")
        return env
    n = min(max(int(n), 0), len(rooms) - 1)
    room, full, off_under = int(rooms[n]), int(t.get("block_mib") or 0), int(t.get("block_off_under_mib") or 0)
    if room >= full:
        return env                                   # the block's full room is left: nothing to change
    where = f"after the GPU expert layers of your --n-cpu-moe {n}"
    if any(k == "MOE_CACHE_GPU_MIN_TOKENS" and v == "0" for k, v in env) or os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "").strip() == "0":
        return env                                   # already off (your 0, --no-op-offload or the floor)
    if os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "").strip():
        return (user_min_tokens_warn(env, max(room, 0), where, "the launcher", f"the plugin's {off_under} MiB block headroom") if room < off_under else env)
    if n == 0 and not os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "").strip():
        # main 12-28: no CPU expert layers, so the block has nothing to work on; costs nothing, said plainly
        say("njae: long-prompt GPU block off: no CPU expert layers (your --n-cpu-moe 0), so it has nothing to work on")
        return [(k, v) for k, v in env if k != "MOE_CACHE_GPU_MIN_TOKENS"] + [("MOE_CACHE_GPU_MIN_TOKENS", "0")]
    if room < off_under:
        left = f"{room} MiB is left for it" if room >= 0 else f"nothing is left for it (those layers alone are {-room} MiB over the planned room)"
        say(f"njae: long-prompt GPU block off: {where} {left}, under the plugin's {off_under} MiB block headroom (of its {full} MiB room); "
            f"a block there would run mostly on the CPU or spill on cards whose free figure "
            f"overstates the room (Windows AMD / Intel). Your --n-cpu-moe stands; NJAE_GPU_MIN_TOKENS=<n> keeps the block on")
        return [(k, v) for k, v in env if k != "MOE_CACHE_GPU_MIN_TOKENS"] + [("MOE_CACHE_GPU_MIN_TOKENS", "0")]
    if os.environ.get("MOE_CACHE_GPU_BLOCK_CAP_MIB") or env_has(env, "MOE_CACHE_GPU_BLOCK_CAP_MIB"):
        return env
    say(f"njae: long-prompt GPU block capped at {room} MiB: {where} that much is left of its {full} MiB room, so a block splits instead of growing into the layers "
        f"(NJAE_GPU_BLOCK_CAP_MIB). Your --n-cpu-moe stands")
    return env + [("MOE_CACHE_GPU_BLOCK_CAP_MIB", str(room))]


def head_fit_rule(a, r, ctx, mm_bytes=0):
    """LAUNCHER-1916 (rule 8): the head rule on the --fit path, only when the plan r (dense_gpu_fit with the head moved) then puts EVERY layer on the GPU, margin included.
    llama.cpp's --fit refuses to run beside any tensor override, so a head rule there turns --fit off and llama.cpp loads every layer on the GPU: a plan that still does not fit
    would spill into shared GPU memory (LAUNCHER-1889 PC 030: 1157 MiB at 120k). Then the head stays where --fit puts it and one line says why. -> the rule or None.
    mm_bytes (critic ffff126a F1): a vision projector's weights sit in the same VRAM, with its compute headroom (as the FFN path counts them); dense_gpu_fit does not see it."""
    mm_gib = (mm_bytes + MMPROJ_VRAM_HEADROOM) / 2**30 if mm_bytes else 0.0
    if r and r.get("head_cpu") and (not r.get("fits") or r["need_gib"] + mm_gib > r["free_gib"]):
        need = r["need_gib"] + mm_gib
        say(f"njae: output head: stays where llama.cpp's --fit puts it: even with the head in host RAM the model and its KV cache"
            f"{' and the vision projector' if mm_gib else ''} need {need:.1f} GiB of {r['free_gib']:.1f} GiB free at {ctx} tokens, and an -ot of ours would turn --fit off "
            "(llama.cpp refuses to fit beside any tensor override); --fit places the layers")
        return None
    return head_cpu_part(a, r)


def head_cpu_part(a, r):
    """LAUNCHER-1067 / LAUNCHER-1889: the -ot rule for the output head when the dense plan r (dense_ffn_split or dense_gpu_fit) moved it to host RAM, with its start line; None otherwise.
    On by default: a plan with nothing to do says why only when you asked for it yourself (--head-cpu, NJAE_HEAD_CPU=1; R22: never a silent ignore of your flag)."""
    if not head_cpu_on(a):
        return None
    if not r or not r.get("head_cpu"):
        h = (r or {}).get("head") or {}
        why = (r.get("head_skip_why") if r and r.get("head_skip_why") else
               "the model and its KV cache fit the GPU" if r and (r.get("fits_all") or r.get("fits")) else
               "the model has no output head tensor" if r and not h.get("bytes") else "no dense GPU plan was made")
        if head_cpu_asked(a) or (r and r.get("head_skip_why")):
            say(f"njae: {'--head-cpu' if head_cpu_asked(a) else 'output head'}: the output head stays where llama.cpp puts it ({why})")
        return None
    h = r["head"]
    planner_path()
    from gguf_plan import head_cpu_rule
    say(f"njae: output head in host RAM ({'--head-cpu' if head_cpu_asked(a) else 'on by default for a dense model that does not fit the GPU'}): {h['tensor']}"
        f"{', tied to the input embedding' if h['tied'] else ''}, {h['bytes'] / 2**20:.0f} MiB, memory-mapped from the GGUF, before any layer or FFN weight leaves the GPU: "
        "decode reads it from RAM every token, a prompt only for its logits rows (-ot; --no-head-cpu or NJAE_HEAD_CPU=0 turns it off)")
    return head_cpu_rule(h["tensor"])


def planned_kv(a, extra, kv_q8):
    """(K, V) the plan runs with at command_stage: your -ctk / -ctv or LLAMA_ARG_CACHE_TYPE_K / _V, else the ladder's pick (kv_stage: q8_0, or the 4-bit types with --kv-4bit), else f16
    (critic a42560d4 F1: the launcher's own -ctk is not in extra yet, so kv_given alone sized the f16 rung and moved the head where q8_0 fits)."""
    k, v = kv_given(extra)
    if k is not None or v is not None:
        return k, v
    t = getattr(a, "dense_kv_types", None)
    if t:
        return tuple(t)
    return ("q8_0", "q8_0") if kv_q8 else (None, None)


def dense_ram_side_warn(a, machine, ctx, gib):
    """LAUNCHER-1889 (rule 8): the RAM check of a dense plan that sends weights to RAM by rule (FFN weights, the output head): gib = what this plan keeps in RAM besides the input embedding."""
    if gib and gib > 0:
        dense_weights_ram_warn(gib, machine, ctx, ctx_user=bool(getattr(a, "ctx", None)) and not getattr(a, "ctx_from_pick", False))
