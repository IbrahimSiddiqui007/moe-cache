# mcinc_child: part of bin/moe_cache.py (start checks, run_child, busy apps, exit report, commit guard, RAM note; CLEANUP-1697 P3b), run into its globals
START_CHECK_DONE = threading.Event()      # ENGINE-1617 N1: set = no start check is pending; the slot restores (--project, --agent warm start) wait for it so the check never shares a slot with a restore
START_CHECK_DONE.set()


def start_check_wait(timeout=900):
    START_CHECK_DONE.wait(timeout)


def probe_check(probe, seen, p):
    """ENGINE-1617: the start check on a server that just answered /health. True = go on. False = it answered garbage: seen["probe_bad"] holds the reason and the server
    was asked to stop (terminate, kill after 20 s); the caller restarts or refuses. A check that cannot run never blocks (a note, True)."""
    t0 = time.monotonic()
    try:
        ok, why, cached = probe["run"]()
    except Exception as e:                      # the check is a safety net: its own failure is never a reason to stop a server
        say(f"moe-cache: start check could not run ({type(e).__name__}: {e}); the server starts without it", err=True)
        START_CHECK_DONE.set()
        return True
    if ok:
        if why:
            say(f"moe-cache: start check: {why}", err=True)
        elif not cached and probe.get("say_ok"):
            say(probe["say_ok"], err=True)
        elif not cached:
            say(f"moe-cache: start check passed ({time.monotonic() - t0:.1f} s, remembered for these settings; about half of it a first request would pay on a cold model anyway)", err=True)
        START_CHECK_DONE.set()
        return True
    seen["probe_bad"] = why
    try:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
    except OSError:
        pass
    return False


def run_child(cmd, env, port=None, expect_plugin=False, mem_limit=None, allow_sleep=False, oom_retry=None, kv_retry=None, tune_retry=None, mtp_added=None, probe=None, probe_retry=None):
    """run_child_once, and when llama-server stops before it is ready because the GPU ran out of memory at load (another program took the memory
    after the plan was made: desktop PC 2026-10-30, the control page planned with 13.4 GiB free), ask `oom_retry()` for a new command (it measures the
    free GPU memory again and plans again) and start once more. One retry only."""
    global STOP_ASKED
    STOP_ASKED = False        # DeepSeek c3fbbc69 F1: a stop from an earlier call in this process does not block this one's retries
    with OwnsPort(port):
        out = _run_child(cmd, env, port, expect_plugin, mem_limit, allow_sleep, oom_retry, kv_retry, tune_retry, mtp_added, probe, probe_retry)
    exit_keys_on()                     # LAUNCHER-1788: the last server has exited; the first stop key from here on is only counted, so the exit work runs whole
    return out


def _run_child(cmd, env, port, expect_plugin, mem_limit, allow_sleep, oom_retry, kv_retry=None, tune_retry=None, mtp_added=None, probe=None, probe_retry=None):
    pkw = {"probe": probe} if probe else {}
    rc, seen = run_child_once(cmd, env, port, expect_plugin, mem_limit, allow_sleep, mtp_added=mtp_added, **pkw)
    if seen.get("probe_bad") and not STOP_ASKED:
        # ENGINE-1617: the server answered the start check with garbage and was stopped. One restart at -ub 2048 when the long-prompt mode was the launcher's choice
        # (probe_retry gives the new command and says why); otherwise, or when the second start is garbage too, refuse with the fix to try.
        say(block_path_note(seen.get("blocklines")), err=True)       # ENGINE-1616 (issue 4): which long-prompt block path the failed start took, before any restart
        new = probe_retry(seen["probe_bad"]) if probe_retry else None
        if new:
            second = dict(probe, run=probe["run_again"], retry_done=True) if probe.get("run_again") else None
            rc2, seen2 = run_child_once(new[0], new[1], port, expect_plugin, mem_limit, allow_sleep, final=True, mtp_added=mtp_added, **({"probe": second} if second else {}))
            if seen2.get("probe_bad") and not STOP_ASKED:
                rc3 = _start_without_mtp(probe, new[0], new[1], seen2["probe_bad"], port, expect_plugin, mem_limit, allow_sleep)
                if rc3 is not None:
                    return rc3
                START_CHECK_DONE.set()
                say(probe_refusal(probe, seen2["probe_bad"], retried=True, blocks=seen2.get("blocklines")), err=True)
                return 3
            return rc2
        rc3 = _start_without_mtp(probe, cmd, env, seen["probe_bad"], port, expect_plugin, mem_limit, allow_sleep)
        if rc3 is not None:
            return rc3
        START_CHECK_DONE.set()
        say(probe_refusal(probe, seen["probe_bad"], retried=False, blocks=seen.get("blocklines")), err=True)
        return 3
    quiet = (rc & 0xFFFFFFFF) == 0xC000013A if WINDOWS else rc in (-signal.SIGINT, -signal.SIGTERM, 130, 143)
    quiet = quiet or bool(seen.get("user_stop"))       # audit 2026-12-06 row 9 (critic): a server the launcher ended after Ctrl-C (terminate / kill, exit -9 or 1) is a stop, never a failure to retry
    def stopped():
        """A stop came: this server's own (quiet), or a SIGTERM after it ended (STOP_ASKED). Read again at each retry gate and right before a retry starts
        (DeepSeek 62d202bd item 2, c3fbbc69 C3): a stop that lands while the retry is being planned still wins."""
        return quiet or STOP_ASKED
    if getattr(seen.get("guard"), "stopped", None):
        # LAUNCHER-1029: the commit guard ended llama-server because free commit ran out. TerminateProcess gives exit code 1 (not "quiet"), and a log with an out-of-memory
        # line would then start a second load from the same low commit: the thing the guard exists to prevent. No retry; the guard's reason is already said.
        say_exit(rc, seen, expect_plugin and port)
        return rc
    if rc not in (0, None) and not stopped() and tune_retry and not seen["ready"]:
        # LAUNCHER-1045: the server did not come up with a plan the auto-tune picked: the pick is marked bad and the plan as it is starts once. The other retries still apply to that
        # load (a start without the GPU cache keeps the out-of-memory and KV retries as before); a plan WITH the cache keeps only the out-of-memory retry, which is the cache fallback
        # (LAUNCHER-1200: so a cache plan can make three loads in the worst case: picked plan, plan as it is, no cache)
        new = tune_retry(rc, seen)
        if new and not stopped():
            return _run_child(new[0], new[1], port, expect_plugin, mem_limit, allow_sleep, oom_retry, None if "--moe-cache-mib" in new[0] else kv_retry, None, mtp_added)
    if rc not in (0, None) and not stopped() and kv_retry and seen.get("kvabort") and not seen["ready"]:
        # The known abort (Granite 1B, 63a07fa) prints only "ggml-impl.h:NNN: fatal error", nothing about the KV type, so the text cannot be narrowed further; the retry is
        # limited instead to: an abort before the server was ready, a q8_0 KV cache this launcher chose (kv_retry is None otherwise), and ONE retry. The matched line is logged.
        new = kv_retry()
        if new and not stopped():
            say(f"moe-cache: abort line that triggered the f16 KV retry: {seen['kvabort']}", err=True)
            return run_child_once(new, env, port, expect_plugin, mem_limit, allow_sleep, final=True, mtp_added=mtp_added)[0]
    if rc not in (0, None) and not stopped() and oom_retry and seen["oom"] and not seen["ready"]:
        new = oom_retry()
        if new and not stopped():
            return run_child_once(new, env, port, expect_plugin, mem_limit, allow_sleep, final=True, mtp_added=mtp_added)[0]
    if STOP_ASKED:
        seen = dict(seen, user_stop=True)       # DeepSeek c3fbbc69 F3: the exit line knows a stop came
    say_exit(rc, seen, expect_plugin and port)
    return rc


def _start_without_mtp(probe, cmd, env, why, port, expect_plugin, mem_limit, allow_sleep):
    """DEFAULTS-1613: the start check failed on a server with the MTP the launcher put on (the default): one more start without it (probe["mtp_retry"], set up by
    start_check_config). None when there is nothing to take off (your own --mtp or speculation, MTP off) or a stop came; else the exit code (3 = garbage without MTP too)."""
    m = probe.get("mtp_retry") if probe else None
    got = m(cmd, why) if m and not STOP_ASKED else None
    if not got:
        return None
    new_cmd, run3 = got
    third = dict(probe, run=run3, retry_done=True, say_ok=probe.get("say_ok_mtp"))
    rc3, seen3 = run_child_once(new_cmd, env, port, expect_plugin, mem_limit, allow_sleep, final=True, mtp_added=False, probe=third)
    if seen3.get("probe_bad") and not STOP_ASKED:
        START_CHECK_DONE.set()
        say(probe_refusal(probe, seen3["probe_bad"], retried=True, without_mtp=True, blocks=seen3.get("blocklines")), err=True)
        return 3
    return rc3


def block_path_note(blocks):
    """ENGINE-1616 (issue 4): one line naming the plugin's long-prompt block lines of a start whose start check failed, so a report shows which path ran."""
    if blocks:
        return "moe-cache: the plugin's long-prompt block lines in that start: " + " | ".join(b.replace("moe-cache: ", "", 1) for b in blocks)
    return ("moe-cache: the plugin printed no long-prompt block line in that start (no prompt block of the check uploaded experts to the GPU, "
            "or the plugin was not loaded)")


def probe_refusal(probe, why, retried, without_mtp=False, blocks=None):
    """The text of a refused start (ENGINE-1617): what happened, with which settings, what to try; with the last start's block lines (ENGINE-1616)."""
    first = f"moe-cache: start check FAILED: llama-server answered a plain 8-token request with {why}" + (" again, after the restart without MTP" if without_mtp else " again, after the restart at -ub 2048" if retried else "") + \
            f" (settings: {probe.get('settings', 'as planned')}). Its answers would be garbage, so it was stopped. "
    tries = ("Try: --exact (plain llama.cpp settings), a smaller --ub, --no-long-prompt, -- -fa off, or a different --n-cpu-moe; if --exact fails too the cause is the model file or "
             "this llama.cpp build: report it with the model name, the build and the first lines above (the project's GitHub issues). --no-start-check (or MOE_CACHE_START_CHECK=0) starts without the check.")
    return first + block_path_note(blocks).replace("moe-cache: ", "", 1).rstrip(".") + ". " + tries


# Game launchers that keep an embedded browser running. Only the EA app is measured (2026-11-01, paired, Flash-Next 34k: prompts 249 -> 192 tok/s, decode 28 -> 24);
# the others are the same kind of program and are named as untested.
HEAVY_BACKGROUND = {"eadesktop.exe": "EA app", "epicgameslauncher.exe": "Epic Games Launcher", "battle.net.exe": "Battle.net", "upc.exe": "Ubisoft Connect"}


def heavy_background_apps(csv_text):
    """Names of the programs in HEAVY_BACKGROUND found in `tasklist /FO CSV /NH` output."""
    found = {row.split('","')[0].strip('"').lower() for row in csv_text.splitlines()}
    return [name for exe, name in HEAVY_BACKGROUND.items() if exe in found]


# What is using the GPU and the CPU right now (Windows). The numbers are what Windows' own counters say over a few seconds; nothing here claims a
# program slows moe-cache down except the EA app, which was measured (paired, 2026-11-01; with it open the GPU's graphics engine was 27-29 % busy
# with it and 10 % with the desktop compositor, prompts ran 23 % slower, decode 14 % slower; quiet PC 2026-11-02: prompts the same, decode 8-9 % slower. It depends on how much it draws).
BUSY_SCRIPT = r"""
$ErrorActionPreference = 'SilentlyContinue'
$n = @{}; Get-Process | ForEach-Object { $n[[string]$_.Id] = $_.ProcessName }
$c1 = @{}; Get-Process | ForEach-Object { $c1[[string]$_.Id] = $_.TotalProcessorTime.TotalSeconds }
$g = (Get-Counter '\GPU Engine(*)\Utilization Percentage' -SampleInterval 1 -MaxSamples 3).CounterSamples
$e = @{}
foreach ($s in $g) { if ($s.InstanceName -match 'pid_(\d+)_.*engtype_(\w+?)(?:_\d+)?$' -or $s.InstanceName -match 'pid_(\d+)_.*engtype_(\w+)') { $k = $Matches[1] + '|' + $Matches[2]; $e[$k] += $s.CookedValue / 3 } }
foreach ($k in $e.Keys) { $p = $k.Split('|'); if ($e[$k] -ge 0.5) { "gpu`t$($n[$p[0]])`t$($p[1])`t$([math]::Round($e[$k],1))" } }
(Get-Counter '\GPU Process Memory(*)\Dedicated Usage').CounterSamples | ForEach-Object { if ($_.CookedValue -ge 100MB -and $_.InstanceName -match 'pid_(\d+)_') { "mem`t$($n[$Matches[1]])`t$([int]($_.CookedValue/1MB))" } }
Get-Process | ForEach-Object { $d = $_.TotalProcessorTime.TotalSeconds - $c1[[string]$_.Id]; if ($c1.ContainsKey([string]$_.Id) -and $d -ge 0.3) { "cpu`t$($_.ProcessName)`t$([math]::Round($d / 3 * 100))" } }
"""
STOP_REPEAT_S = 2.0          # DeepSeek 73a87bcd item 2: a second SIGTERM this long after the one passed on kills a server that did not exit (sooner ones are repeats)
STOP_TERM_S, STOP_KILL_S = 30.0, 45.0          # row 9: seconds after the first Ctrl-C before the launcher terminates / kills a server that did not exit
BUSY_SKIP = {"idle", "system", "dwm", "csrss", "llama-server", "python", "pythonw", "powershell", "pwsh", "conhost", "moe-cache", "memory compression", "registry"}
BUSY_LIMITS = {"gpu": 5.0, "mem": 1000.0, "cpu": 50.0}     # % of the engine, MB of GPU memory, % of one core: below these nothing is said


def parse_busy(text):
    """Programs above the limits, from the tab-separated lines of BUSY_SCRIPT, busiest first: [{"name", "kind", "value", "what"}]."""
    sums = {}
    for line in text.splitlines():
        f = line.rstrip("\r").split("\t")
        if len(f) < 3 or f[0] not in BUSY_LIMITS or f[1].lower() in BUSY_SKIP or not f[1]:
            continue
        try:
            val = float(f[-1])
        except ValueError:
            continue
        key = (f[0], f[1])
        if f[0] == "gpu" and f[2].lower() not in ("3d", "compute", "computeengine"):
            continue                   # copy and video engines do not compete with the expert uploads and compute
        sums[key] = sums.get(key, 0.0) + val
    out = []
    for (kind, name), val in sums.items():
        if val >= BUSY_LIMITS[kind]:
            what = {"gpu": f"{val:.0f} % of the GPU's graphics and compute engines", "mem": f"{val / 1024:.1f} GB of GPU memory", "cpu": f"{val / 100:.1f} CPU cores"}[kind]
            out.append({"name": name, "kind": kind, "value": val, "what": what})
    return sorted(out, key=lambda r: (r["kind"] != "gpu", -r["value"]))


def busy_programs(timeout=30):
    """Windows only: what is using the GPU and CPU for about 3 seconds. [] elsewhere or when PowerShell fails."""
    if not WINDOWS:
        return []
    try:
        r = subprocess.run([win_tool("powershell"), "-NoProfile", "-NonInteractive", "-Command", BUSY_SCRIPT], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except Exception:
        return []
    return parse_busy(r.stdout)


def busy_note(item):
    """One sentence for a program from busy_programs(): what Windows measured, and what closing it is worth (measured only for the EA app)."""
    base = f"{item['name']} is using {item['what']} right now."
    if item["name"].lower().startswith(("eacef", "eadesktop", "eabackground", "ealocal")):
        return base + " Closing it: on our test PC decode and long prompts were faster, depending on how much it draws; your machine can differ."
    return base + " Closing it: not measured for this program."


def warn_heavy_background():
    """Windows only; a failed tasklist or PowerShell says nothing."""
    try:
        r = subprocess.run([win_tool("tasklist"), "/FO", "CSV", "/NH"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
    except Exception:
        return
    named = heavy_background_apps(r.stdout)
    for name in named:
        if name == "EA app":
            say("moe-cache: the EA app is open: close it for full speed (on our test PC with it open decode and long prompts were slower, depending on how much it draws; your machine can differ)", err=True)
        else:
            say(f"moe-cache: {name} is open: if speed is low, close it (not measured for this program; on our test PC the EA app cost up to 23 %)", err=True)
    if "EA app" in named:
        return
    # audit 2026-12-06 row 8: the busy-programs sample takes 3 s or more (PowerShell start + a 3 s counter); it ran in line before every real Windows start. Now a daemon thread
    # says its lines when the sample is done (a hint while the model loads); the start does not wait for it.
    def _busy_hint():
        try:
            for item in busy_programs()[:3]:       # not the EA app (already named): programs busy on the GPU or CPU in the last seconds
                say("moe-cache: " + busy_note(item), err=True)
        except Exception:
            pass
    if not getattr(_TL, "quiet", 0):          # a caller that wants the plan as data (--plan-json, a re-plan) gets no thread that prints on its own
        threading.Thread(target=_busy_hint, daemon=True, name="busy-hint").start()


EXIT_CRASH_RCS = (-signal.SIGSEGV, -signal.SIGABRT, -signal.SIGBUS, 139, 134, 135) if hasattr(signal, "SIGBUS") else (-signal.SIGSEGV, -signal.SIGABRT, 139, 134)


def file_mtime(path):
    """The modification time of a file, or None (no path, no file)."""
    try:
        return os.stat(path).st_mtime_ns if path else None
    except OSError:
        return None


def say_exit(rc, seen, with_ready):
    g = seen.get("guard")
    if g is not None and g.min_free is not None and g.min_free < g.soft:
        say(f"moe-cache: memory guard: the lowest {g.label} seen while llama-server ran was {g.min_free / 1e9:.1f} GB (warning line {g.soft / 1e9:.1f} GB)", err=True)
    if g is not None and g.stopped:
        say("moe-cache: llama-server was stopped by the memory guard (see the WARNING above); it did not crash", err=True)
        return
    quiet = (rc & 0xFFFFFFFF) == 0xC000013A if WINDOWS else rc in (-signal.SIGINT, -signal.SIGTERM, 130, 143)   # Ctrl-C / terminate
    if seen.get("user_escalated") and not quiet:
        say("moe-cache: llama-server was stopped by the launcher after Ctrl-C or SIGTERM (it did not exit by itself" + (f": killed, {seen['stop_why']})" if seen.get("stop_why") else ")"), err=True)
        return
    if seen.get("user_stop") and not WINDOWS and rc in EXIT_CRASH_RCS:       # LAUNCHER-1630: a crash AFTER the stop we asked for, on a machine with the NVIDIA Linux driver
        ln = nvidia_exit_crash_line(seen, nvidia_driver_version())
        if ln:
            say(ln, err=True)
            return
    quiet = quiet or (bool(seen.get("user_stop")) and rc == 1)       # LAUNCHER-1623: llama-server's own exit code 1 after a SIGTERM / Ctrl-C we asked for is a clean stop; a signal death (SIGKILL, SIGSEGV) after the stop is still said (tests/launcher_audit_fixes_test.py)
    if rc not in (0, None) and not quiet:
        say("moe-cache: " + exit_reason(rc, seen["ready"] if with_ready else None, after_stop=bool(seen.get("user_stop"))) + (f"; last plugin line: {seen['last']}" if seen["last"] else ""), err=True)


def meminfo_available():
    """MemAvailable in bytes (Linux), None elsewhere or when unreadable."""
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024.0
    except (OSError, ValueError):
        pass
    return None


GUARD_SAVE_WAIT_S = 1.0      # seconds the guard's stop waits for a profile save (LAUNCHER-991 review: it used to wait up to 10 s while free commit was already under the hard floor)


def guard_stop(p, env, free, hard, request_save=None, windows=None):
    """The commit guard's stop of llama-server `p`: free commit is already under the hard floor, so every second counts. A profile save is tried first only on Windows with a
    profile, only while `free` is not under half the hard floor (then it terminates at once), and waits at most GUARD_SAVE_WAIT_S s; then the process is terminated whatever the save did."""
    save = request_save or win_request_save
    if (WINDOWS if windows is None else windows) and env.get("MOE_CACHE_PROFILE") and (free is None or free >= hard / 2):
        try:
            save(p.pid, env["MOE_CACHE_PROFILE"], timeout=GUARD_SAVE_WAIT_S, proc=p)      # TerminateProcess would lose what the cache learned
        except Exception:
            pass
    try:
        p.terminate()
    except OSError:
        pass


def start_commit_guard(p, env, say_fn=None, probe=None, loading=None):
    """LAUNCHER-991, run-time guard: while llama-server (process p) runs, poll free commit (Windows) or MemAvailable (Linux) every 2 s (every 0.25 s while `loading()` is true: a Vulkan load can take several GB in one call). Under the soft line (max(6 GB, 12.5 % of
    the commit limit) on Windows) a loud 'moe-cache: WARNING' line goes to the terminal, which the Monitor and the control page lift from the log; under the hard line (2 GB;
    Linux 1 GB) llama-server is stopped cleanly and the reason said, before the system starts killing programs. Windows stops by default; Linux only warns unless
    MOE_CACHE_COMMIT_GUARD=stop (the Linux line is not measured). =warn only warns, =off is off.
    Returns the guard (its .stopped holds the reason after a stop) or None."""
    planner_path()
    import commit_guard as cgd
    asked = env.get("MOE_CACHE_COMMIT_GUARD", os.environ.get("MOE_CACHE_COMMIT_GUARD"))
    mode = cgd.parse_mode(asked if asked else ("stop" if WINDOWS else "warn"))      # Linux warns only until the 1 GiB MemAvailable line is measured on real loads
    if mode == "off":
        return None
    say_fn = say_fn or (lambda m: say(m, err=True))
    if WINDOWS:
        limit = win_commit()[0]
        if not limit:
            say_fn("moe-cache: warning: Windows did not report the commit limit: the memory guard is off for this run")
            return None
        probe = probe or (lambda: win_commit()[1])
        soft, hard, label = cgd.soft_floor(limit), cgd.HARD_FLOOR, "free commit"
    else:
        tot = mem_total()
        if not tot:
            say_fn("moe-cache: warning: the machine's memory size is unknown: the memory guard is off for this run")
            return None
        probe = probe or meminfo_available
        (soft, hard), label = cgd.linux_floors(tot), "available memory"
    def stop(reason):
        guard_stop(p, env, g.last_free if g else None, hard)
    g = cgd.CommitGuard(probe, say_fn, stop, soft, hard, mode, label=label, loading=loading)
    g.start(lambda: p.poll() is None)
    return g


def proc_resident_bytes(pid):
    """Resident memory of one process in bytes (mapped model pages + private): Windows GetProcessMemoryInfo WorkingSetSize, Linux /proc/PID/status VmRSS; None when unreadable."""
    try:
        if WINDOWS:
            import ctypes
            from ctypes import wintypes
            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            k = ctypes.WinDLL("kernel32", use_last_error=True); ps = ctypes.WinDLL("psapi", use_last_error=True)      # own instances: the types set here do not touch ctypes.windll
            k.OpenProcess.restype, k.OpenProcess.argtypes = wintypes.HANDLE, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k.CloseHandle.restype, k.CloseHandle.argtypes = wintypes.BOOL, [wintypes.HANDLE]
            ps.GetProcessMemoryInfo.restype, ps.GetProcessMemoryInfo.argtypes = wintypes.BOOL, [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return None
            try:
                c = PMC(); c.cb = ctypes.sizeof(PMC)
                return float(c.WorkingSetSize) if ps.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb) else None
            finally:
                k.CloseHandle(h)
        for line in open(f"/proc/{int(pid)}/status", encoding="utf-8"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024.0
    except Exception:
        pass
    return None


def ram_note_probe(pid):
    """(server resident, available physical RAM, total RAM) in bytes for the RAM note; Windows: GetProcessMemoryInfo + GlobalMemoryStatusEx, Linux: /proc/PID/status + MemAvailable."""
    srv = proc_resident_bytes(pid)
    if WINDOWS:
        tot, av = win_memory()
    else:
        tot, av = mem_total(), meminfo_available()
    return None if srv is None or not tot or av is None else (srv, float(av), float(tot))


def start_ram_note(p, env, say_fn=None, probe=None):
    """LAUNCHER-1145: while llama-server (process p) runs, ONE plain line (planner/commit_guard.py RamNote) when it holds a big part of the RAM and what is left is low, so the owner knows
    why the desktop got slow (other programs paged out). Read-only, rate limited (30 min), MOE_CACHE_RAM_NOTE=0 turns it off. Returns the note or None."""
    if env.get("MOE_CACHE_RAM_NOTE", os.environ.get("MOE_CACHE_RAM_NOTE", "")) == "0":
        return None
    planner_path()
    import commit_guard as cgd
    n = cgd.RamNote(probe or (lambda: ram_note_probe(p.pid)), say_fn or (lambda m: say(m, err=True)))
    n.start(lambda: p.poll() is None)
    return n


