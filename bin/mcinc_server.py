# mcinc_server: part of bin/moe_cache.py (server start, settle, child cleanup, other servers, share-RAM, multi-GPU; CLEANUP-1697 P5), run into its globals
def settle_first_start(plan, replan):
    """LAUNCHER-1323 (R19): the first start of a model on a machine plans with our compute-buffer table; the auto-tune's own probe loads then record llama-server's real buffer sizes
    (planner/load_record), and the NEXT start plans from them. PC RX 9070 XT, 35B UD-IQ3_XXS (records 2026-11-28, chain30 day_b): compute buffer 1750 -> 676 MiB at 64k, 3150 -> 816 at
    128k, so the first start ran --n-cpu-moe 8 / 17 and the second 4 / 8 (decode 76.5 -> 93.3, 59.8 -> 80.4, n=1 each, forecast). The walk could not close it: its fit limit used the same table.
    Right after a tune that measured in THIS start, the plan is made once more the way the next start makes it (replan() -> a plan with the stored pick replayed on the measured buffers,
    the commit check included), and that plan starts the server when its command or environment differs (not counted: the port, the live --cache-ram value and the RAM-derived environment values, SETTLE_LIVE_ENV: they drift between two plans made seconds apart). Nothing new is guessed: it is the plan the second start already runs. Not done when
    the tune did not measure here (stored pick, --exact, skipped, too slow, aborted), when the replan is not the replay of the same stored result, or is refused/failed: then the first plan
    starts as before. A STRICTER re-plan (more expert layers on the CPU, smaller -ub, a smaller GPU expert cache, any step down the KV ladder f16 > q8_0/q8_0 > K q8_0 + V q4_0 > q4_0/q4_0) is taken only when the measured compute buffer is bigger than the planned one: a smaller GPU room alone
    is not a measurement of the buffers (the free figure moves right after the probe servers stop). Returns the plan to run."""
    info = getattr(plan, "autotune", None)
    if not isinstance(info, dict) or info.get("state") != "tuned" or not info.get("key") or plan.commit_refusal:
        return plan
    # the plan functions keep their last answers in module globals that run time reads (cache fallback retry, load record, CPU note): a re-plan that is not taken must leave plan 1's
    saved = (LAUNCHER_CACHE[0], EXPECT_CPU_WORK[0], LOAD_NONE_BY_RULE[0])
    def keep():
        LAUNCHER_CACHE[0], EXPECT_CPU_WORK[0], LOAD_NONE_BY_RULE[0] = saved
        pa = getattr(plan, "a", None)
        if pa is not None and getattr(pa, "project", None) and not getattr(pa, "dry_run", False) and getattr(plan, "slotdir", None):
            try:
                write_server_id(plan.slotdir, plan.model, plan.ctx, plan.cmd)        # a pinned re-plan (never the stock twin, which writes none) wrote server.id from its own command (--project): plan 1's again
            except Exception:
                pass
        return plan
    try:
        p2 = replan()
    except Exception as e:                       # never costs the launch: the first plan runs
        say(f"moe-cache: auto-tune: the re-plan from the measured buffers failed ({type(e).__name__}: {e}); the first plan runs", err=True)
        return keep()
    i2 = getattr(p2, "autotune", None)
    if (p2 is None or p2.commit_refusal or not isinstance(i2, dict) or i2.get("state") != "cached" or i2.get("key") != info.get("key")
            or getattr(p2, "engine", None) != plan.engine or getattr(p2, "model", None) != plan.model or getattr(p2, "ctx", None) != plan.ctx):
        return keep()
    def mib(pl):
        v = next((r.get("value") for r in (getattr(pl, "tuned", None) or {}).get("inputs", []) if r.get("setting") == "gpu_compute_mib"), None)
        return v if isinstance(v, (int, float)) else None
    def num(cmd, *names):
        v = arg_after(cmd, *names)
        return int(v) if isinstance(v, str) and v.isdigit() else None
    diff = [f"{n} {arg_after(plan.cmd, *f)} -> {arg_after(p2.cmd, *f)}" for n, f in SETTLE_FLAGS if arg_after(plan.cmd, *f) != arg_after(p2.cmd, *f)]
    same = _settle_view(p2.cmd, p2.env) == _settle_view(plan.cmd, plan.env)
    if same:
        return keep()
    if not diff:
        diff = ["other settings (cache size, -ot, environment other than the RAM readings)"]
    n1, n2, u1, u2 = num(plan.cmd, "--n-cpu-moe", "-ncmoe"), num(p2.cmd, "--n-cpu-moe", "-ncmoe"), num(plan.cmd, "-ub", "--ubatch-size"), num(p2.cmd, "-ub", "--ubatch-size")
    g1, g2 = num(plan.cmd, "--moe-cache-mib"), num(p2.cmd, "--moe-cache-mib")
    kvq = ((kv_fit_index(*kv_given(p2.cmd)) or 0)
           > (kv_fit_index(*kv_given(plan.cmd)) or 0))          # a step down the KV ladder (f16, q8/q8, K q8 / V q4, q4/q4): less memory, a quality cost
    stricter = (kvq or (n1 is not None and n2 is not None and n2 > n1) or (u1 is not None and u2 is not None and u2 < u1)
                or (g1 is not None and g2 is not None and g2 < g1))          # a smaller GPU expert cache and a KV switch to a quantized type count too (-ot moves are not looked at: slower, never an out-of-memory risk, but a quantized KV cache is a quality change, so it needs its measured reason)
    c1, c2 = mib(plan), mib(p2)
    if stricter and not (c1 is not None and c2 is not None and c2 > c1):
        return keep()
    say("moe-cache: auto-tune: first start: the tune's own loads measured this machine (llama-server's buffer sizes), so the server starts with the plan the next start would make: "
        + ", ".join(diff))
    line = settle_line(getattr(plan, "engine", None), n1, n2)
    if line:
        say(line)
    return p2


def plan_file_stage(a, plan):
    """The plan as a data file and a short summary: written on a real start (<cache>/plans/port-PORT.json) or where --plan-file says (also with --dry-run); printed on a
    real start. Describes the finished plan only: no decision and no command line changes."""
    import moe_cache_planfile as pf
    try:
        rec = pf.build(plan)
    except Exception as e:                       # never stops a launch
        say(f"moe-cache: plan file not written ({type(e).__name__}: {e})", err=True)
        return
    real = not (a.dry_run or a.plan_json)
    path = a.plan_file or (pf.default_path(CACHE_DIR, plan.port) if real else None)
    if path and real and not a.plan_file and port_busy(plan.port):
        path = None                                   # another server holds this port: its plan file stays (run_launch_plan refuses this start)
    if path and real and not a.plan_file:
        rec["launcher_pid"] = os.getpid()            # LAUNCHER-1765: a file whose launcher died without its atexit (SIGKILL, TerminateProcess) is swept at the next start
        pf.sweep_dead(os.path.dirname(path), skip=path)
    if path and pf.write(path, rec) and not a.plan_json:
        say(f"moe-cache: plan file: {path}")
        if real and not a.plan_file:
            import atexit
            atexit.register(pf.remove, path, rec)     # a plan file describes a running server: gone when this launcher ends
    if not a.plan_json and (a.plan_file or not a.dry_run):
        for line in pf.summary(rec):
            say(line)


def approx_canary(plan):
    """QUALITY-970 startup canary for --approx: about 256 scored tokens (tools/approx_canary.txt: prose, code, French and German, numbers, SQL) through llama-perplexity with this
    launch's own placement flags, against the exact setting of the same model (no route skip, f16 KV cache). The tier is stepped down when the KL divergence or the top-token share
    is past its gate (bin/moe_cache_approx.py GATE_LEVELS). A result is stamped per model file, plugin library and tier, so the next start does not measure again. It guards, it never proves,
    and a canary that cannot run (no llama-perplexity, a failed run) leaves the tier as asked and says so. Returns the tier to run, or None when nothing was checked."""
    import tempfile
    import moe_cache_approx as ax
    a = plan.a
    info = a.approx_info
    if a.no_approx_canary or a.approx == "exact":
        info["canary"] = "off"
        return None
    if a.fast not in {"safe": (None, "kv"), "careful": ("1",), "aggressive": ("2",)}[a.approx]:
        info["canary"] = "skipped: your own --fast replaced the tier's expert mode, so the tier's gate does not describe this run"
        say("moe-cache: --approx: canary skipped (your own --fast replaced the tier's expert mode): nothing was checked")
        return None
    perp = shutil.which("llama-perplexity", path=os.path.dirname(os.path.abspath(plan.ls)) + os.pathsep + os.environ.get("PATH", "")) or shutil.which("llama-perplexity.exe", path=os.path.dirname(os.path.abspath(plan.ls)))
    if not perp or not os.path.isfile(ax.CANARY_TEXT):
        info["canary"] = "skipped: no llama-perplexity next to llama-server"
        say("moe-cache: --approx: canary skipped (llama-perplexity not found next to llama-server): the tier runs as asked, nothing was checked")
        return None
    stampdir = os.path.join(CACHE_DIR, "approx")
    lib = getattr(plan, "lib", None) or ""
    base_env = {k: v for k, v in plan.env if k not in ax.ROUTE_ENV}
    place = ax.model_args_from_cmd(plan.cmd)
    with tempfile.TemporaryDirectory(prefix="approx_canary_") as work:
        raw = ax.make_measure(perp, plan.model, ax.CANARY_TEXT, place, ax.tier_kv, ax.tier_env, base_env, work)

        def measure(tier):
            key = ax.canary_key(plan.model, lib, tier)
            rec = ax.stamp_read(stampdir, key)
            if rec and "kld" in rec:
                return rec["kld"], rec["top1"]
            say(f"moe-cache: --approx {tier}: startup canary (about 256 tokens against the exact setting; the first start of this model and kit only; "
                "a minute or two on a GPU; each llama-perplexity run is stopped after 1 h; --no-approx-canary skips it)")
            got = raw(tier)
            if got:
                ax.stamp_write(stampdir, key, {"kld": got[0], "top1": got[1], "tier": tier, "model": os.path.basename(plan.model), "time": int(time.time())})
            return got
        final, hist, note = ax.canary_decide(a.approx, measure)
    for t, kld, top1, ok in hist:
        say(f"moe-cache: --approx {t}: canary mean KL {kld:.4f}, same top token {top1:.1f} % -> " + ("within its gate" if ok else f"PAST its gate (limit {ax.GATE_LEVELS[ax.TIERS[t]['gate']][0]}): stepping down"))
    if note:
        say("moe-cache: --approx: " + note, err=final != a.approx)
    info["canary"] = ("passed" if final == a.approx and not note else note or f"stepped down to {final}")
    info["canary_history"] = [{"tier": t, "kld": k, "top1": p, "ok": ok} for t, k, p, ok in hist]
    return final if hist or note else None


MMPROJ_VRAM_HEADROOM = 0.5e9      # compute buffer of the vision encoder, on top of the projector's file size (estimate; llama.cpp's own memory margin does not count it either)


def find_mmproj(model):
    """The vision projector next to a model: mmproj*.gguf in the same folder, the one that shares the model's name when several; None when not exactly clear."""
    d = os.path.dirname(os.path.abspath(model))
    try:
        found = sorted(f for f in os.listdir(d) if f.lower().startswith("mmproj") and f.lower().endswith(".gguf"))
    except OSError:
        return None
    if len(found) == 1:
        return os.path.join(d, found[0])
    stem = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", os.path.basename(model)).lower()
    close = [f for f in found if stem and stem.split("-")[0] in f.lower()]
    return os.path.join(d, close[0]) if len(close) == 1 else None


MMPROJ_FLAGS = ("--mmproj", "-mm")
MMPROJ_OPT_OUT = ("--no-mmproj", "--no-mmproj-auto", "--mmproj-url", "-mmu")      # llama.cpp (common/arg.cpp): no projector, or one fetched from a URL: the launcher adds none beside them


def normalize_mmproj(launcher_value, extra, finder, base_dir=None):
    """ONE place for every spelling of the projector (critics 7a70bb23, cc3ed9ea): -> (extra without any projector token, the projector file or None, error text or None).
    User tokens after `--` in all four spellings (`--mmproj X`, `--mmproj=X`, `-mm X`, `-mm=X`) are found with the shared flag parser; a dangling flag or an empty value is an
    error (also the launcher's own `--mmproj ""`). A value that starts with "-" is taken when that file exists. The LAST value wins (llama.cpp's rule), else the launcher's;
    "auto" (any case) is resolved by `finder()` (None = no single projector next to the model). `--no-mmproj`, `--no-mmproj-auto`, `--mmproj-url` / `-mmu` after `--` are the
    user's choice: the launcher adds no projector and says so (their tokens and values are never read as projector tokens). An earlier value that loses is named in one line
    (after every error check, with the file `auto` resolved to). A relative file is looked for in the current folder, then in `base_dir` (the model's folder); a file whose
    name starts with "-" is taken when it exists, with one line saying so. The caller appends exactly one `--mmproj FILE`."""
    def resolve(v):
        if os.path.isfile(v):
            return v, "the current folder"
        if base_dir and not os.path.isabs(v) and os.path.isfile(os.path.join(base_dir, v)):
            return os.path.join(base_dir, v), "the model's folder"
        return None
    dashed = set()
    if launcher_value is not None and not launcher_value:
        return list(extra), None, "--mmproj: no projector file given (pass a file, or auto, as --mmproj auto)"
    pos = flag_positions(list(extra))
    vals, spells, drop, opt_out, i = [], [], set(), None, 0
    while i < len(extra):
        x = extra[i]
        name = x.split("=", 1)[0]
        if i in pos and name in MMPROJ_OPT_OUT and opt_out is None:
            opt_out = name
        if i in pos and name in MMPROJ_FLAGS and (x == name or "=" in x):
            drop.add(i)
            if "=" in x:
                v = x.split("=", 1)[1]
                if v.startswith("-"):
                    dashed.add(v)
            elif i + 1 < len(extra) and (not extra[i + 1].startswith("-") or resolve(extra[i + 1])):
                v = extra[i + 1]; drop.add(i + 1); i += 1
                if v.startswith("-"):
                    dashed.add(v)
            else:
                v = ""
            if not v:
                nxt = extra[i + 1] if "=" not in x and i + 1 < len(extra) else ""
                why = f": '{nxt}' starts with - and is not a file here, so it is read as the next flag" if nxt.startswith("-") else ""
                return list(extra), None, f"{name} after --: no projector file given{why} (pass a file, or auto, as --mmproj auto)"
            vals.append(v)
            spells.append(x if "=" in x else f"{x} {v}")      # the user's own spelling, for the lines below
        elif i in pos and name in ("--mmproj-url", "-mmu") and x == name and i + 1 < len(extra):
            i += 1                                      # the URL is the flag's value, never a projector token
        i += 1
    rest = [x for n, x in enumerate(extra) if n not in drop]
    if opt_out:      # your choice: no projector from the launcher and none of your own --mmproj tokens beside it (the opt-out flag and the URL stay)
        if launcher_value:
            say(f"moe-cache: --mmproj {launcher_value} not added: {opt_out} after -- is your choice (no projector from the launcher)")
        for sp in spells:
            say(f"moe-cache: {sp} dropped: {opt_out} after -- is your choice")
        return rest, None, None
    chosen = vals[-1] if vals else launcher_value
    if not chosen:
        return rest, None, None
    where = None
    if chosen.lower() == "auto":
        f = finder()
        if not f or not os.path.isfile(f):
            return rest, None, "--mmproj auto: no single mmproj*.gguf next to the model; pass the file: --mmproj FILE"
    else:
        hit = resolve(chosen)
        if not hit:
            return rest, None, f"--mmproj {chosen}: file not found: {chosen}"
        f, where = hit
    if where and (chosen in dashed or where == "the model's folder"):
        say(f"moe-cache: --mmproj takes the file {f} ({'its name starts with - and it is a file in ' + where if chosen in dashed else 'found in ' + where})")
    for sp in spells[:-1] + ([f"--mmproj {launcher_value}"] if vals and launcher_value else []):      # only after every error check
        say(f"moe-cache: {sp} ignored: a later --mmproj wins ({f})")
    return rest, f, None


def vision_dense_start(a, extra, model, stock, size, avail):
    """Two jobs. (1) --mmproj (PROTOTYPE, MM6): find the projector (`--mmproj auto` or a file), pass it to llama-server, count its size in the RAM decision
    (added to the model's size) and report it for the VRAM plan. (2) Every launch (LAUNCHER-732): read the GGUF header and detect a dense model (no experts), which gets
    the dense route. Returns (mmproj file, its bytes, dense, stock, size)."""
    planner_path()
    mm, mmb = None, 0
    new_extra, mm_want, mm_err = normalize_mmproj(a.mmproj, extra, lambda: find_mmproj(model), os.path.dirname(os.path.abspath(model)))
    if mm_err:
        raise SystemExit(mm_err)
    extra[:] = new_extra + (["--mmproj", mm_want] if mm_want else [])       # every non-error path: exactly one --mmproj on the command, or none (opt-out); llama.cpp logs "specified multiple times" otherwise
    if mm_want:
        mm = mm_want
        mmb = os.path.getsize(mm)
        size = (size or 0) + mmb
        if not a.stock and not (a.fast or a.hybrid or a.always_plugin) and size and avail:
            stock = fits_ram_stable(model, size, avail, a.ram, cap=getattr(a, "mem_cap_now", None))
        say(f"moe-cache: --mmproj (PROTOTYPE): vision projector {os.path.basename(mm)} ({mmb / 1e9:.2f} GB) counted in the RAM floor and, with {MMPROJ_VRAM_HEADROOM / 1e9:.1f} GB "
            "for its compute buffer, taken off the GPU memory the planner may use; never run with a real vision model by the author")
    # LAUNCHER-732: every launch asks the header, a dense model gets the dense route. engine-review-2 (2026-11-23): the type is read once here (model_type), printed as one
    # plan line with its source, and kept on `a` for the later stages (inkling_loop_stage, dense_ffn_override)
    mt = model_type(model)
    a.model_type = mt
    if mt:
        say(mt["line"])
    dense = bool(mt and mt["dense"])
    side = mtp_sidecar_planned(a.mtp, model, extra, a.exact)
    if side:                                # MODELS-1364: a separate head file takes memory of its own; counted like the projector (weights + a compute buffer)
        mmb += side[2] + (MMPROJ_VRAM_HEADROOM if mm else 0)      # a compute buffer for each side file (the users of mm_bytes add one headroom)
        size = (size or 0) + side[2]
        if not a.stock and not (a.fast or a.hybrid or a.always_plugin) and size and avail:
            stock = fits_ram_stable(model, size, avail, a.ram, cap=getattr(a, "mem_cap_now", None))
        say(f"moe-cache: MTP head file {os.path.basename(side[0])} ({side[2] / 1e9:.2f} GB) counted in the RAM floor and, with {MMPROJ_VRAM_HEADROOM / 1e9:.1f} GB "
            "for compute (an estimate), taken off the GPU memory the planner may use; not measured")
    return mm, mmb, dense, stock, size


OWN_SERVER_PIDS = set()      # MULTIMODEL-003 (critic N5 12-23): the llama-servers this launcher started itself (run_child, the probe): never "another" server, on every path


def _win_structs():
    """The Windows structures win_llama_processes() reads (PROCESSENTRY32W, PROCESS_MEMORY_COUNTERS_EX, FILETIME), at module level so tests can check their
    sizes on any machine (critic 12-23: the Windows reader ran in no test): 568 and 80 bytes on 64-bit Windows, as the SDK headers give."""
    import ctypes
    U32, I32 = ctypes.c_uint32, ctypes.c_int32          # DWORD / LONG are 32-bit on Windows; fixed widths keep the layout the same wherever it is checked

    class PE32(ctypes.Structure):
        _fields_ = [("dwSize", U32), ("cntUsage", U32), ("th32ProcessID", U32), ("th32DefaultHeapID", ctypes.c_void_p),
                    ("th32ModuleID", U32), ("cntThreads", U32), ("th32ParentProcessID", U32), ("pcPriClassBase", I32),
                    ("dwFlags", U32), ("szExeFile", ctypes.c_uint16 * 260)]

        @property
        def exe(self):          # WCHAR[260] (UTF-16 code units), read up to the first 0
            units = list(self.szExeFile)
            n = units.index(0) if 0 in units else len(units)
            return bytes((ctypes.c_uint16 * n)(*units[:n])).decode("utf-16-le", errors="replace")

    class PMCX(ctypes.Structure):
        _fields_ = [("cb", U32), ("PageFaultCount", U32)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]

    class FT(ctypes.Structure):
        _fields_ = [("lo", U32), ("hi", U32)]
    return PE32, PMCX, FT


def win_process_table():
    """MULTIMODEL-003, Windows: {pid: (parent pid, exe name, creation time or None, private bytes or None)} of every process, from one Toolhelp snapshot; the creation
    time (FILETIME ticks) and private bytes (PROCESS_MEMORY_COUNTERS_EX.PrivateUsage) only for llama-server.exe and for the processes asked in `ctime_of` later.
    Query rights only (PROCESS_QUERY_LIMITED_INFORMATION): the processes are never touched. None when the API cannot be used."""
    try:
        import ctypes
        from ctypes import wintypes
        PE32, PMCX, FT = _win_structs()
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.OpenProcess.restype = wintypes.HANDLE
        snap = k32.CreateToolhelp32Snapshot(0x2, 0)          # TH32CS_SNAPPROCESS
        if not snap or snap == wintypes.HANDLE(-1).value:
            return None
        table, pe = {}, PE32()
        pe.dwSize = ctypes.sizeof(PE32)
        try:
            ok = k32.Process32FirstW(snap, ctypes.byref(pe))
            while ok:
                table[int(pe.th32ProcessID)] = (int(pe.th32ParentProcessID), pe.exe, None, None)
                ok = k32.Process32NextW(snap, ctypes.byref(pe))
        finally:
            k32.CloseHandle(snap)

        def facts(pid):
            h = k32.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION: read its counters and times, nothing else
            if not h:
                return None, None
            try:
                c, e, kt, ut = FT(), FT(), FT(), FT()
                ct = (c.hi << 32 | c.lo) if k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut)) else None
                pm = PMCX(); pm.cb = ctypes.sizeof(PMCX)
                priv = int(pm.PrivateUsage) if psapi.GetProcessMemoryInfo(h, ctypes.byref(pm), pm.cb) else None
                return ct, priv
            finally:
                k32.CloseHandle(h)
        win_process_table.facts = facts
        for pid, (pp, name, _, _) in list(table.items()):
            if name.lower() == "llama-server.exe" or pid == os.getpid():
                table[pid] = (pp, name) + facts(pid)
        return table
    except Exception:
        return None


def win_parent_of(table):
    """parent_of(pid) for is_descendant over a Windows process table, safe against pid reuse (critic N7 12-23): Windows keeps a dead parent's pid in its
    children's records, and a later process may get that pid; a parent counts only when it was created before the child (creation times read as needed)."""
    facts = getattr(win_process_table, "facts", None)

    def ctime(pid):
        rec = table.get(pid)
        if rec is None:
            return None
        if rec[2] is None and facts:
            table[pid] = rec[:2] + facts(pid)
        return table[pid][2]

    def parent_of(pid):
        rec = table.get(pid)
        if rec is None:
            return None
        pp = rec[0]
        c, cp = ctime(pid), ctime(pp)
        if c is None or cp is None or cp > c:
            return None          # unknown or reused: not a parent link
        return pp
    return parent_of


def win_llama_processes():
    """MULTIMODEL-003, Windows: [(pid, private bytes, parent pid)] of every llama-server.exe (exact name), read with the process API (win_process_table), no
    subprocess, so it costs a few ms at every start. Private bytes leave out the mapped model file, which the system can drop (critic N6). None when the API
    cannot be used (then the caller asks PowerShell, then tasklist). Its own function so the recorded launch-plan tests can replace it."""
    t = win_process_table()
    if t is None:
        return None
    win_llama_processes.table = t
    return [(p, rec[3] or 0, rec[0]) for p, rec in t.items() if rec[1].lower() == "llama-server.exe"]


def share_ram_skip():
    """Pids the user (or the control page, for the server a restart will stop first: critic N4) asks the check to leave out: MOE_CACHE_SHARE_RAM_SKIP="pid,pid"."""
    return {int(x) for x in re.findall(r"\d+", os.environ.get("MOE_CACHE_SHARE_RAM_SKIP", ""))}


def linux_ppid(pid, proc="/proc"):
    """The parent pid of a Linux process from /proc/PID/stat (the field after the parenthesised name, which may itself hold spaces or ')'); None when gone."""
    try:
        st = open(os.path.join(proc, str(pid), "stat"), encoding="utf-8").read()
        return int(st[st.rindex(")") + 2:].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def is_descendant(pid, root, parent_of, depth=64):
    """True when `root` is an ancestor of `pid` (parent_of(pid) -> parent pid or None), at most `depth` steps."""
    for _ in range(depth):
        pid = parent_of(pid)
        if not pid or pid <= 1:
            return False
        if pid == root:
            return True
    return False


def linux_private_rss(status_text):
    """Linux: bytes of a process's own resident memory from /proc/PID/status: RssAnon + RssShmem (critic N6: VmRSS also counts the mapped model file, page cache
    the kernel can drop). Falls back to VmRSS on a kernel without the split. None when neither is there."""
    kv = {}
    for line in status_text.splitlines():
        k, _, v = line.partition(":")
        m = re.match(r"\s*(\d+)\s*kB", v)
        if m:
            kv[k] = int(m.group(1)) * 1024
    if "RssAnon" in kv:
        return kv["RssAnon"] + kv.get("RssShmem", 0)
    return kv.get("VmRSS")


def linux_is_llama_server(pid, proc="/proc"):
    """Linux: True when the process is a llama-server: its name is exactly llama-server (comm), or its program file is (critic N6: a prefix match also took
    llama-server-anything)."""
    try:
        if open(os.path.join(proc, str(pid), "comm"), encoding="utf-8").read().strip() == "llama-server":
            return True
    except OSError:
        return False
    try:
        return os.path.basename(os.readlink(os.path.join(proc, str(pid), "exe"))).removesuffix(" (deleted)") == "llama-server"
    except OSError:
        return False


def win_ps_llama_processes():
    """Windows fallback when the process API fails: [(pid, private bytes, parent pid, creation time ticks)] of every llama-server.exe and of this launcher itself
    (its creation time is what a child's is compared with), from PowerShell's Win32_Process (a second or so; critic N5: tasklist has no parent pid). None when
    PowerShell fails."""
    try:
        r = subprocess.run([win_tool("powershell"), "-NoProfile", "-NonInteractive", "-Command",
                            f"Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe' OR ProcessId={os.getpid()}\" | " + "ForEach-Object { \"$($_.ProcessId),$($_.PrivatePageCount),$($_.ParentProcessId),$($_.CreationDate.ToFileTimeUtc())\" }"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        if r.returncode != 0:
            return None
        return [tuple(int(x) for x in row.strip().split(",")) for row in r.stdout.splitlines() if re.fullmatch(r"\s*\d+,\d+,\d+,\d+\s*", row)]
    except Exception:
        return None


def other_llama_servers():
    """[(pid, bytes of the process's own RAM)] of the llama-server processes that are not this launcher's own (the servers it started, OWN_SERVER_PIDS, and its
    descendants: its own child on a re-plan or a retry is not "another" server) nor its parent, nor the pids in MOE_CACHE_SHARE_RAM_SKIP. The same answer on Linux
    (/proc: RssAnon + RssShmem) and Windows (the process API: private bytes; PowerShell, then tasklist, when that fails). Read only: nothing is sent to these
    processes (MULTIMODEL-003: never kill or touch them)."""
    out, me = [], os.getpid()
    mine = {me, os.getppid()} | OWN_SERVER_PIDS | share_ram_skip()
    if WINDOWS:
        procs = win_llama_processes()
        if procs is not None:
            parent_of = win_parent_of(getattr(win_llama_processes, "table", {}))
            return [(p, b) for p, b, pp in procs if p not in mine and not is_descendant(p, me, parent_of)]
        ps = win_ps_llama_processes()
        if ps is not None:
            mine_ct = next((ct for p, _, _, ct in ps if p == me), None)
            return [(p, b) for p, b, pp, ct in ps if p not in mine and not (pp == me and (mine_ct is None or ct >= mine_ct))]
        try:          # last resort: working set (counts mapped file pages), no parent pid; the launcher's own servers are left out by OWN_SERVER_PIDS
            r = subprocess.run([win_tool("tasklist"), "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
            for row in r.stdout.splitlines():
                f = [x.strip('"') for x in row.split('","')]
                if len(f) >= 5 and f[0].lower() == "llama-server.exe" and f[1].isdigit() and int(f[1]) not in mine:
                    out.append((int(f[1]), int(re.sub(r"[^0-9]", "", f[4]) or 0) * 1024))
        except Exception:
            pass
        return out
    try:
        for d in os.listdir("/proc"):
            if not d.isdigit() or int(d) in mine:
                continue
            try:
                if not linux_is_llama_server(int(d)):
                    continue
                if is_descendant(int(d), me, linux_ppid):
                    continue          # this launcher's own server (a re-plan or a retry while it runs)
                b = linux_private_rss(open(f"/proc/{d}/status", encoding="utf-8").read())
                if b is not None:
                    out.append((int(d), b))
            except OSError:
                pass
    except OSError:
        pass
    return out


DRM_VRAM_KEYS = ("drm-memory-vram", "drm-resident-vram0", "drm-total-vram0")       # amdgpu's own key first, then the common DRM keys (xe, i915, newer amdgpu)


def drm_vram_bytes(pid, proc="/proc"):
    """Linux: bytes of GPU memory (VRAM) a process holds, from its DRM fdinfo (one figure per DRM client, a client opened through several fds counted once);
    None when it holds none or the files cannot be read (another user's process). Read only. `proc` is an argument for tests."""
    seen, total = set(), None
    try:
        names = os.listdir(os.path.join(proc, str(pid), "fdinfo"))
    except OSError:
        return None
    for n in names:
        try:
            lines = open(os.path.join(proc, str(pid), "fdinfo", n), encoding="utf-8").read().splitlines()
        except OSError:
            continue
        kv = {}
        for line in lines:
            k, _, v = line.partition(":")
            kv[k.strip()] = v.strip()
        client = (kv.get("drm-pdev"), kv.get("drm-client-id"))
        if client[1] is None or client in seen:
            continue
        for key in DRM_VRAM_KEYS:
            m = re.fullmatch(r"(\d+)\s*(KiB|MiB|GiB)?", kv.get(key, ""))
            if m:
                seen.add(client)
                total = (total or 0) + int(m.group(1)) * {"KiB": 1024, "MiB": 2**20, "GiB": 2**30, None: 1}[m.group(2)]
                break
    return total


def nvidia_vram_by_pid():
    """{pid: bytes} of the CUDA processes nvidia-smi lists (compute apps); {} when there is no nvidia-smi or it fails. Read only."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        r = subprocess.run([exe, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    except Exception:
        return {}
    out = {}
    for row in r.stdout.splitlines():
        f = [x.strip() for x in row.split(",")]
        if len(f) == 2 and f[0].isdigit() and f[1].isdigit():
            out[int(f[0])] = out.get(int(f[0]), 0) + int(f[1]) * 2**20
    return out


def win_vram_by_pid(text):
    """{pid: bytes} of dedicated GPU memory from the Windows 'GPU Process Memory' counters (win_gpu_process_text's 'path|value;...')."""
    out = {}
    for item in (text or "").replace("\n", ";").split(";"):
        path, _, val = item.rpartition("|")
        m = re.search(r"gpu process memory\(pid_(\d+)_", path.lower())
        if not m or not path.lower().endswith("dedicated usage"):
            continue
        try:
            out[int(m.group(1))] = out.get(int(m.group(1)), 0) + int(float(val))
        except ValueError:
            pass
    return out


def other_servers_vram(pids):
    """{pid: bytes of VRAM} for the given processes (Linux: DRM fdinfo, then nvidia-smi; Windows: the GPU Process Memory counters); a pid with no figure is left out."""
    if not pids:
        return {}
    if WINDOWS:
        by = win_vram_by_pid(win_gpu_process_text())
        return {p: by[p] for p in pids if p in by}
    out = {}
    for p in pids:
        v = drm_vram_bytes(p)
        if v:
            out[p] = v
    if len(out) < len(pids):
        nv = nvidia_vram_by_pid()
        out.update({p: nv[p] for p in pids if p not in out and nv.get(p)})
    return out


def mem_cap_off():
    """True when the user switched the memory cap off (--max-ram 0 / MOE_CACHE_MAX_RAM_GB=0), as mem_cap() reads it; False when it is on or only unknown."""
    v = getattr(_TL, "max_ram", None)
    if v is None:
        v = os.environ.get("MOE_CACHE_MAX_RAM_GB")
    try:
        return v is not None and float(leading_number(v)) == 0
    except ValueError:
        return False


def share_ram_plan(others, vram, cap, mine, ram_given, cap_off=True):
    """MULTIMODEL-003 (pure): (the --ram GB text to set or None, the start line, True when too little is left) for the other llama-servers found. `others` [(pid, RSS bytes)], `vram` {pid: bytes},
    `cap` the one memory cap for all servers (bytes, or None when the cap is off: --max-ram 0), `mine` what this server could use alone (bytes or None; free RAM, which
    already leaves out what the others hold), `ram_given` the user's --ram or None.
    With a cap: the RAM the others hold comes off the cap, and this server's share is the smaller of that and what it could use alone. With no cap there is nothing
    to share: free RAM already counts the others, so the budget is not cut (critic F3 12-23: it was taken off twice). A --ram of yours is kept."""
    held = sum(b for _, b in others)
    each = ", ".join(f"pid {p}: RAM {b / 1e9:.1f} GB, VRAM " + (f"{vram[p] / 1e9:.1f} GB" if p in vram else "not readable") for p, b in others)
    msg = f"moe-cache: other llama-server(s) running: {len(others)} ({each}); they hold {held / 1e9:.1f} GB of their own RAM (not counting mapped model files), left untouched"
    if ram_given:
        left = f" (the cap leaves {max(cap - held, 0) / 1e9:.1f} GB for this one)" if cap else ""
        return None, msg + f"; --ram {ram_given} GB as given{left}. --no-share-ram stops this check", False
    if not cap:
        room = f"free RAM ({mine / 1e9:.1f} GB) already leaves out what they hold" if mine else "free RAM could not be read"
        why = "the memory cap is off (--max-ram 0)" if cap_off else "the memory cap is not known (total RAM could not be read)"
        return None, msg + f"; {why}, so the budget is not cut: {room}. --no-share-ram stops this check", False
    mine = mine or cap
    share = max(min(mine, cap - held), 0)
    if share >= 2e9:
        if share >= mine:
            return None, msg + f"; this server's own RAM room ({mine / 1e9:.1f} GB) already fits under the {cap / 1e9:.1f} GB cap. --no-share-ram stops this check", False
        return f"{share / 1e9:.1f}", msg + f": this server's RAM budget is cut to {share / 1e9:.1f} GB of the {cap / 1e9:.1f} GB cap (--no-share-ram keeps the full budget; --ram GB sets it)", False
    return None, msg + f": only {share / 1e9:.1f} GB of the {cap / 1e9:.1f} GB cap is left, the budget is not cut below 2 GB; stop one of them, or --ram GB forces a size (--no-share-ram stops this check)", True


def share_ram_start(a, machine):
    """MULTIMODEL-003 (default on since 2026-12-23; --no-share-ram turns it off; was the MM7 --share-ram prototype): other llama-servers hold RAM the cap (28 GiB on a
    32 GiB PC) is meant to cover once; their use is taken off this server's share unless --ram was given. One line names each one with its RAM and VRAM; nothing
    is printed when none runs, unless --share-ram was asked for. The other processes are only read, never stopped or signalled."""
    others = machine.other_llama_servers()
    if not others:
        if getattr(a, "share_ram", False):
            say("moe-cache: --share-ram (PROTOTYPE): no other llama-server is running")
        return
    try:
        vram = machine.other_servers_vram([p for p, _ in others])
    except Exception:
        vram = {}
    ram, line, short = share_ram_plan(others, vram, machine.mem_cap(), machine.mem_for_server(None), a.ram, cap_off=mem_cap_off())
    if ram:
        a.ram = ram
    say(line, err=short)


def multi_gpu_start(a, extra, machine, ls, listing, vram_user, win):
    """--multi-gpu, first half (PROTOTYPE): read the cards and, when the planner will be asked for one card's number anyway, make that the card the launcher
    names (MG4: the planner took line 0 of nvidia-smi, the launcher's pick_gpu the card with most free memory). Returns the facts for multi_gpu_apply."""
    say("moe-cache: --multi-gpu is a PROTOTYPE: planned from the device list, not speed-tested on a machine with two discrete GPUs (docs/reference/platforms.md)")
    planner_path()
    import multigpu
    listing = listing if listing is not None else machine.list_devices(ls)
    cards = multigpu.list_cards(listing, machine.win_dedicated_vram() if win else None)
    mg = {"cards": cards, "listing": listing, "vram_user": vram_user, "ls": ls}
    left = multigpu.skipped_igpus(listing, cards)
    if cards:
        say("moe-cache: GPUs: " + "; ".join(f"{c['dev']} {c['name']} ({c['free_mib'] / 1024:.1f} GiB free)" for c in cards) + (f"; left out: {', '.join(left)}" if left else ""))
    if len(cards) >= 2 and not vram_user and not multigpu.user_split_flags(extra):
        c = cards[0]
        a.vram = f"{c['free_mib'] / 1024:.2f}"            # until the split is known, plan with the card the plugin's GPU work will use (the largest, listed first)
    elif len(cards) >= 2 and not vram_user:
        dev = arg_after(extra, "--device", "-dev")
        first = next((c for c in cards if dev and c["dev"] == dev.split(",")[0]), None)
        if first:
            a.vram = f"{first['free_mib'] / 1024:.2f}"     # the user named the card: plan with that one
    return mg


def multi_gpu_apply(mg, a, extra, model, ctx, kv_q8, ub, gcache, ncmoe, ncmoe_user, tuned, machine, win):
    """--multi-gpu, second half: replace the one-card answer with the split plan when 2+ cards are usable and nothing the user chose is in the way.
    Returns (ncmoe, extra)."""
    import multigpu
    cards = mg["cards"]
    why = None
    if len(cards) < 2:
        why = f"{len(cards)} usable GPU(s)"
    elif mg["vram_user"]:
        why = "--vram given (one pool of memory)"
    elif ncmoe_user is not None:
        why = "--n-cpu-moe given"
    elif multigpu.user_split_flags(extra):
        why = "--device / -ts / -sm / --main-gpu given after --"
    elif gcache != "off" or a.hybrid:
        why = "--gpu-cache / --hybrid manage one GPU"
    elif ncmoe == "0" or ncmoe == "999" and not tuned:
        why = "nothing to place"
    if why:
        if len(cards) >= 2 or a.multi_gpu:
            say(f"moe-cache: --multi-gpu: not applied ({why}): the one-card plan stands")
        return ncmoe, extra
    free = [c["free_mib"] * 2**20 for c in cards]
    kv = kv_plan_type(extra, kv_q8)          # your own -ctk / -ctv sized as given (q4_0, a K / V pair), as the one-card plan does
    # (Windows commit: commit_stage counts the whole server after the plan; the old fixed 4 GiB cap of the pool is gone, LAUNCHER-991)
    kw = {"reserve_gb": a.gpu_margin * 2**30 / 1e9} if a.gpu_margin is not None else {}
    kw["cut_block"] = block_cut_on(a)          # --exact / MOE_CACHE_GPU_CHUNKS=0: the first card keeps the full long-prompt block room, as the one-card plan does (LAUNCHER-1303/1236)
    # LAUNCHER-1635 (critic 94a80126 F1): more than one device can mean pipeline parallelism, where llama.cpp does not share: mtp_draft_shared=False, the full draft reserve
    kw.update(mtp=mtp_in_args(extra), mtp_draft_ub=draft_ub_of(extra, getattr(a, "draft_ls", None)) if mtp_in_args(extra) else None, mtp_draft_shared=False, draft_model=user_draft_spec(a, extra, model, getattr(a, "draft_ls", None)), mtp_head_loaded=getattr(a, "mtp_head_always", True))      # LAUNCHER-813
    # LAUNCHER-1480 (Codex d061ace4 B2): the split is sized for the micro-batch the command will run: your -ub after -- (layers_stage returns no -ub for it) or --ub,
    # capped as llama.cpp caps it; else the launcher's own -ub
    bp = batch_plan(a, extra, ctx)
    ub_n = bp["eff"] if bp["asked"] else (int(ub) if (ub or "").isdigit() else None)
    kw["drop_slow"] = not (getattr(a, "exact", False) or getattr(a, "no_mg_drop", False))      # MULTIGPU-1699 P1: leave out a card the bandwidth model says slows decode (spec-sheet bandwidth; unknown card = all cards)
    res = multigpu.launch_args([dict(c, free_mib=f / 2**20) for c, f in zip(cards, free)], model, ctx, kv_q8=kv, ub=ub_n, **kw)
    if res.get("kept") and len(res["kept"]) < len(cards):
        cards = res["kept"]                                  # the cards the plan uses: the fit check below and the one-card memory figure follow them
        a.vram = f"{cards[0]['free_mib'] / 1024:.2f}"
    a.mg_ub_over = bool((res.get("plan") or {}).get("ub_over"))      # the split's own estimate: that -ub does not fit even the largest card (used when llama-fit-params gives no projection)
    if "skip" in res:
        say(f"moe-cache: --multi-gpu: not applied ({res['skip']}): the one-card plan stands")
        return ncmoe, extra
    say("moe-cache: --multi-gpu (PROTOTYPE, estimate not measured): " + res["line"])
    import gguf_plan
    fp = gguf_plan.find_fit_params(mg.get("ls"))
    if fp:       # MG2 (PROTOTYPE): llama.cpp's own projection for the same flags, per card, next to our plan; it only reports, the plan stands
        ubn = int(res["plan"]["ub"]) if res.get("plan") else 1024
        chk = multigpu.fit_check(fp, model, ctx, ubn, res["args"], res["n_cpu_moe"], cards, kv_q8=kv)
        if chk:
            a.mg_ub_over = False         # llama.cpp's own projection per card judges the split (and says a card that is over): no second, one-card estimate (Codex 3a3f83f4 note 1)
            say("moe-cache: --multi-gpu: llama-fit-params projects " + "; ".join(f"{d} {need / 1024:.1f} of {free / 1024:.1f} GiB free" for d, need, free in chk["rows"]) +
                (f"; {', '.join(chk['over'])} would not leave 256 MiB for the plugin's block: use a smaller --ub or context" if chk["over"] else ""), err=bool(chk["over"]))
        else:
            say("moe-cache: --multi-gpu: llama-fit-params gave no figures for this plan; the plan stands")
    return str(res["n_cpu_moe"]), extra + res["args"]


def ram_flag_notes(ram_gb, avail, cgroup_limit=None, cap=None):
    """LAUNCHER-1382: warning lines for the user's own --ram (GB, 1e9 bytes), which was never checked against what the machine can give: above the process's cgroup memory
    limit (Linux), and above the RAM available at the start (bytes; None: unknown). cap: the launcher's memory cap in bytes; a --ram above it is clamped to it elsewhere,
    so the RAM check uses the smaller of the two and says so when even the cap is more than what is free. A warning only: nothing in the plan changes. Pure: no probes."""
    if not ram_gb:
        return []
    want = float(ram_gb) * 1e9
    out = []
    if cgroup_limit and want > cgroup_limit:
        out.append(f"moe-cache: warning: --ram {ram_gb} GB is above this process's cgroup memory limit of {cgroup_limit / 1e9:.1f} GB: past it the system slows the server "
                   "or stops it; give a smaller --ram or raise the limit (a warning only: the plan is not changed)")
    use = min(want, cap) if cap else want
    if avail and use > avail:
        what = f"--ram {ram_gb} GB is" if use == want else f"--ram {ram_gb} GB, and even the memory cap of {use / 1e9:.1f} GB it is cut to, is"
        out.append(f"moe-cache: warning: {what} more than the {avail / 1e9:.1f} GB of RAM available now: the machine can run out of memory, swap or stop programs; "
                   "close programs or give a smaller --ram (a warning only: the plan is not changed)")
    return out


def ram_flag_check(a, machine):
    """LAUNCHER-1382: say ram_flag_notes for a --ram the user typed. Call before the launcher fills a.ram itself (--leave-room, --share-ram)."""
    if not a.ram:
        return
    try:
        limit = None if machine.windows else machine.cgroup_limit()
        avail = machine.mem_free() if limit else machine.mem_available()          # with a cgroup limit mem_available() IS that limit, not the free RAM
        for line in ram_flag_notes(a.ram, avail, limit, machine.mem_cap()):
            say(line, err=True)
    except (OSError, ValueError, TypeError):
        pass          # an unreadable figure never stops a start


def launch_plan(a, extra, argv, machine=None, quiet=False):
    """Every launch decision in one place (XA-2): stock or plugin, GPU layers, micro-batch, KV type, cache and prompt-cache sizes, environment and the final
    llama-server command line, from the parsed options `a`, the arguments for llama-server after `--` (`extra`, changed in place), the launcher's own
    arguments `argv` and the facts of the machine (`machine`, a Machine; tests pass a fake). Returns a LaunchPlan; the lines the launcher said while
    deciding are in plan.notes, errors (warnings) flagged. quiet=True: nothing is printed (the control page, bench-report, --plan-json read the plan).
    server() runs the plan; --dry-run prints it."""
    machine = machine or Machine()
    notes = []
    recorders = _TL.__dict__.setdefault("notes", [])
    recorders.append(notes)
    old_quiet, old_max_ram = getattr(_TL, "quiet", 0), getattr(_TL, "max_ram", None)
    _TL.quiet = old_quiet + (1 if quiet else 0)
    old_umask = None
    lock = _UMASK_LOCK if quiet and not WINDOWS else None
    if lock:
        lock.acquire()
        old_umask = os.umask(0o077)       # the plan builder sets 0077 for the files a launch writes; a caller that only describes a launch keeps its own
    try:
        root = not getattr(_TL, "plan_depth", 0)
        if root:
            _TL.plan_root = (notes, bool(_TL.quiet), set())      # the outermost plan's own lines: a per-plan line (the build line) goes here even from a quiet sub-plan
        _TL.plan_depth = getattr(_TL, "plan_depth", 0) + 1
        try:
            plan = _floor_plan(a, extra, argv, machine, notes, _TL.quiet)
        finally:
            _TL.plan_depth -= 1
            if root:
                _TL.plan_root = None
    finally:
        recorders.remove(notes)
        _TL.quiet, _TL.max_ram = old_quiet, old_max_ram
        if lock:
            os.umask(old_umask)
            lock.release()
    plan.notes = notes
    return plan


def loop_final_ok(cmd, model, allow_ub=None):
    """INKLING-1250 (critic d608376c B1): the measured case judged on the FINAL llama-server command (after the commit check and every later stage): -ub LOOP_DEFAULT_UB,
    no --no-op-offload, no GPU-cache placement (999), and no loop-layer expert on the CPU by --n-cpu-moe N (layers 0..N-1) or by an -ot ...=CPU pattern. The final -c picks the tier: up to 64k (or none) no loop layer on the CPU; above it, up to 128k, exactly the CPU layers of loop_wide_layout; above 128k never."""
    lm = loop_meta(model)
    if not lm or not cmd:
        return False
    ls_, le_ = lm[2], lm[3]
    ctx = arg_after(cmd, "-c", "--ctx-size")
    wide = loop_wide_ctx(ctx)
    if (str(ctx or "").isdigit() and int(ctx) > LOOP_SWITCH_WIDE_CTX) or (wide and lm[0] not in LOOP_WIDE_ARCHS):
        return False
    loop_cpu, all_cpu = set(), set()
    # INKLING-1250 graded step (12-11): allow_ub is set only by _loop_switch_plan's ub 256 step (a.loop_ub_step) and only counts in the wide tier; a -ub 256 of yours, the 64k tier
    # and any later stage that moves -ub stay outside the measured case (tests/inkling_loop_test.py)
    want_ub = str(allow_ub) if (allow_ub and wide) else str(LOOP_DEFAULT_UB)
    if str(arg_after(cmd, "-ub", "--ubatch-size")) != want_ub or "--no-op-offload" in cmd or "-nopo" in cmd:
        return False
    nc = arg_after(cmd, "--n-cpu-moe", "-ncmoe")
    if nc is not None and (not str(nc).isdigit() or int(nc) > ls_):
        return False                              # 999 (GPU cache) or layers 0..N-1 reaching into the loop range
    for i, x in enumerate(cmd):
        if x in ("-ot", "--override-tensor") and i + 1 < len(cmd):
            for part in str(cmd[i + 1]).split(","):
                if not part.endswith("=CPU"):
                    continue
                m = re.match(r"^blk\\\.\(([0-9|]+)\)\\\.", part)
                if not m:
                    return False                  # an -ot the check cannot read: not the measured case
                got = {int(n) for n in m.group(1).split("|")}
                all_cpu |= got
                loop_cpu.update(n for n in got if ls_ <= n < le_)
    if wide:
        return all_cpu | set(range(int(nc or 0))) == set(loop_wide_layout(lm[1], ls_, le_))
    return not loop_cpu


def _loop_case_ok(a, cmd, model):
    """The loop stage's facts and the final command together are a measured case: up to 64k no loop layer on the CPU; above it the measured layout (two loop layers), with its headroom check passed."""
    wide = loop_wide_ctx(arg_after(cmd, "-c", "--ctx-size"))
    layers = a.loop_cpu_loop == 2 and getattr(a, "loop_wide_ok", False) if wide else a.loop_cpu_loop == 0
    return bool(a.loop_switched and a.loop_opo is True and layers and loop_final_ok(cmd, model, getattr(a, "loop_ub_step", None) if wide else None))


LOOP_UB_STEP = 256       # INKLING-1250 graded step (owner 12-11 "Fix all, tag tomorrow"): the stock 128k layout at -ub 256 when -ub 512 has no room for op-offload's copies.
                         # Compute buffer by the planner (gguf_plan.loop_compact_mib): on Windows + AMD Vulkan the PC fit of the recorded compact-bias loads (critic m-4,
                         # 12-11): 649 MiB at 128k -ub 512, 324 at 256 (+15 % in both), so the step frees ~324 MiB; elsewhere the older sizing (1270 / 635, errs high).
                         # A fit, not a recorded load at -ub 256. NOT measured at 64k-128k before v0.3.10 (PC spec n1212b).
                         # MOE_CACHE_LOOP_UB_STEP=0 turns it off (the old rule: the plugin).


def loop_compact_fit_why(gpu, windows=None):
    """INKLING-1250 critic m-4 (12-11), scope narrowed after the critic of 991a5da8 (N-A, R19): (use the PC fit, why or None) for the compact-bias compute buffer
    (gguf_plan.loop_compact_fit_mib). The fit comes from loads recorded on one RX 9070 XT (16 GB) under Windows' AMD Vulkan driver, so it is on by default only for that
    class of card: Windows, a Vulkan device whose name says AMD / Radeon, and 15.5 to 16.5 GiB of total VRAM. Anywhere else the older sizing stays (errs high: 2.2-4.7x the PC's
    records) and the reason is said. MOE_CACHE_LOOP_COMPACT_FIT=0 turns the fit off, =1 uses it on any GPU. why is None only when the default applies as measured.
    Model scope (critic a1662324 N3): the only caller is the looped-model branch of tune_launch (a GGUF with loop.start / loop.end: today Inkling 2); the fit's records are Inkling 2 Mini only,
    two quants, so for another looped model it is an extrapolation (the 15 % margin and the printed line say so)."""
    want = os.environ.get("MOE_CACHE_LOOP_COMPACT_FIT", "").strip().lower()
    if want in ("0", "false", "no", "off"):
        return False, "the older formula (MOE_CACHE_LOOP_COMPACT_FIT=0; errs high, 2.2-4.7x the loads recorded on our PC)"
    if want in ("1", "true", "yes", "on"):
        return True, "our PC's fit of its recorded loads (MOE_CACHE_LOOP_COMPACT_FIT=1: used outside the GPU class it was measured on, Windows + AMD Vulkan with 15.5-16.5 GiB of VRAM)"
    windows = WINDOWS if windows is None else windows
    if not gpu and windows:             # Windows but no device answered: the older sizing, and the line says so (R22)
        return False, ("the older formula (errs high, 2.2-4.7x the loads recorded on our PC): no GPU listing, so it is not known whether this is the card our PC's fit was measured on "
                       "(one RX 9070 XT, 16 GB, Windows, AMD Vulkan). MOE_CACHE_LOOP_COMPACT_FIT=1 uses the fit anyway (not measured here)")
    problems = []
    if not windows:                     # Linux: tune_launch has no device list (gpu is None there), and the answer does not depend on one
        problems.append("not Windows")
    if gpu:
        total_gib = (gpu[3] / 1024) if len(gpu) > 3 and isinstance(gpu[3], (int, float)) else None
        if not str(gpu[0]).startswith("Vulkan"):
            problems.append("not a Vulkan device")
        if not re.search(r"AMD|Radeon", str(gpu[1])):
            problems.append("not an AMD GPU")
        if total_gib is None or not 15.5 <= total_gib <= 16.5:
            problems.append("GPU memory " + (f"{total_gib:.1f} GiB" if total_gib is not None else "not known") + " is outside 15.5-16.5 GiB")
    if problems:
        return False, ("the older formula (errs high, 2.2-4.7x the loads recorded on our PC): our PC's fit was measured on one RX 9070 XT (16 GB, Windows, AMD Vulkan) only and this is "
                       + "; ".join(problems) + ". MOE_CACHE_LOOP_COMPACT_FIT=1 uses the fit here anyway (not measured here)")
    return True, None


def loop_ub_step_on():
    """The graded -ub 256 step of the 128k looped-model switch: on unless MOE_CACHE_LOOP_UB_STEP=0/false/no/off."""
    return os.environ.get("MOE_CACHE_LOOP_UB_STEP", "").strip().lower() not in ("0", "false", "no", "off")


def _loop_case_why(t, cmd, model):
    """INKLING-1250 (12-11): why the check pass did not keep the switch, in words (the plan line names the failing check: never silent). (why, room) where room is True when
    only the GPU room failed in the 128k tier (the headroom bar, or more CPU layers than the measured layout): the case the -ub 256 step may fix."""
    wide = loop_wide_ctx(arg_after(cmd, "-c", "--ctx-size"))
    if not getattr(t, "loop_switched", False):
        # LAUNCHER-1303 (R22, misleading message): with --always-plugin / --fast / --hybrid the engine was asked for, loop_keeps_stock is never reached and the line said "outside its scope"
        asked = [f for f, on in (("--always-plugin", getattr(t, "always_plugin", False)), ((f"--approx {t.fast_from_approx}" if getattr(t, "fast_from_approx", None) else "--fast"), getattr(t, "fast", None)), ("--hybrid", getattr(t, "hybrid", False))) if on]
        return "the switch's conditions do not hold: " + (getattr(t, "loop_switch_why", None) or (
            f"you asked for the plugin ({' / '.join(asked)}), so plain llama-server was not considered; on this model the plugin was slower at short context: our test PC (RX 9070 XT 16 GB, Windows), "
            "Inkling 2 Mini UD-IQ4_XS, 16k, 6-turn replay, A B B A, n=2 each (forecast): prompt 384 tok/s on the plugin against 769 on plain llama-server (-ub 512, the launcher's own pick), "
            "decode 44.7 against 47.1; without that flag the launcher runs plain llama-server" if asked else "outside its scope (see loop_keeps_stock)")), False
    if wide and getattr(t, "loop_wide_n_fail", None):
        return t.loop_wide_n_fail, bool(getattr(t, "loop_wide_room_fail", False))
    if wide and getattr(t, "loop_wide_sums", None) and not getattr(t, "loop_wide_ok", False):
        return "the headroom check failed: " + t.loop_wide_sums, bool(getattr(t, "loop_wide_room_fail", False))
    if getattr(t, "loop_opo", None) is not True:
        return "op-offload is off in this plan (" + (getattr(t, "loop_opo_why", None) or "no reason recorded") + ")", False
    if (t.loop_cpu_loop != 2) if wide else (t.loop_cpu_loop != 0):
        return f"{t.loop_cpu_loop} loop layer(s) on the CPU, not the measured {2 if wide else 0}", False
    ub = arg_after(cmd, "-ub", "--ubatch-size")
    if ub is not None and str(ub) not in (str(LOOP_DEFAULT_UB), str(getattr(t, "loop_ub_step", None))):          # LAUNCHER-1303 (R22): a -ub other than the measured one (typed, or after --; the launcher itself only picks 512 or its step) moves the engine: say so
        return f"your -ub {ub} is not the measured -ub {LOOP_DEFAULT_UB} (a typed -ub keeps the plugin: the plain llama-server case was measured at -ub {LOOP_DEFAULT_UB} only)", False
    return (f"the final command left the measured case (-ub {ub}, op-offload {'off' if '--no-op-offload' in cmd else 'on'}, or the CPU layers changed by a later stage such "
            "as the commit check)"), False


def _loop_check_pass(a0, x0, argv, machine, notes, outer_quiet, mdl, step=None):
    """One quiet plan with the switch armed (and the -ub step when given); returns (ok, why, room_fail). Says nothing."""
    import copy
    t, tx = copy.deepcopy(a0), list(x0)
    t.loop_armed, t.loop_switched, t.loop_opo, t.loop_cpu_loop = True, False, None, None
    t.loop_ub_step = step
    t.autotune_probe = False                      # critic c6755b25 N1: the check pass must not measure
    _TL.quiet = outer_quiet + 1
    n0 = len(notes)
    try:
        tplan = _launch_plan(t, tx, argv, machine)
        cmd = getattr(tplan, "cmd", None) or []
        ok = _loop_case_ok(t, cmd, mdl)
        why, room = ("", False) if ok else _loop_case_why(t, cmd, mdl)
    except Exception as e:
        ok, why, room = False, f"the check plan failed ({type(e).__name__}: {e})", False      # the real plan below shows the error with the old engine choice
    finally:
        _TL.quiet = outer_quiet
        del notes[n0:]                            # the check pass says nothing; its verdict is said with the real plan
    return ok, why, room
