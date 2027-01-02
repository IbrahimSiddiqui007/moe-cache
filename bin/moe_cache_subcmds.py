"""Subcommands extracted from bin/moe_cache.py (CLEANUP-812): learn, project, check / doctor (and its arch / fit / port helpers), diffusion,
pack, update, key and room (`moe_cache.py <command> ...`). Every launcher name is read through `moe_cache` (`_mc.NAME`), so a test that
monkeypatches moe_cache.X (X moved here or not) still reaches this code; moe_cache re-exports these names lazily (PEP 562 __getattr__)."""

import importlib, math, os, re, signal, sys, time  # noqa: F401  (the plain imports of moe_cache; the rest is read through _mc)

import moe_cache as _mc


# ---- learn ----

def learn_default_ram():
    """LAUNCHER-005 (A3-25): --ram for `learn` when none is given: what this machine can give the server, at most 20 GB (before: always 20, even on a 16 GB machine)."""
    mem = _mc.mem_for_server(None)
    return f"{min(20.0, mem / 1e9):.1f}" if mem else "20"


def learn(argv):
    ap = _mc.argparse.ArgumentParser(prog="njae learn", description="build a warm-start profile by running a set of prompts through the model with the plugin; "
                                 "njae-server loads it automatically (same default path)")
    ap.add_argument("model"); ap.add_argument("--name", default=""); ap.add_argument("--ram", type=_mc.gb_arg, help="GB the server may use (default: what this machine can give, at most 20)"); ap.add_argument("--n-cpu-moe", default="999")
    ap.add_argument("--tokens", type=int, default=150); ap.add_argument("--prompts", default=os.path.join(_mc.HERE, "tools", "learn_prompts.txt"))
    ap.add_argument("--out"); ap.add_argument("--llama-server", default=_mc.default_llama_server()); ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--load-method", default="auto", choices=["auto", "preload", "path"])
    a = ap.parse_args(argv)
    if a.port is None:
        a.port = _mc.pick_free_port(_mc.LEARN_DEFAULT_PORT)         # TEST-1439: the default 8097 gives way to a free port when something else holds it; a port you pass is used as given
    if not _mc.WINDOWS:
        os.umask(0o077)
    if not os.path.isfile(a.model):
        raise SystemExit("usage: njae-learn MODEL.gguf [options]")
    a.ram = a.ram or _mc.learn_default_ram()
    lib = os.environ.get("MOE_CACHE_LIB") or _mc.pick_lib(a.llama_server)
    if not os.path.isfile(lib):
        raise SystemExit(f"plugin not built: run ./build.sh first (looked for {lib})")
    if a.name and not _mc.NAME_RE.fullmatch(a.name):
        raise SystemExit("--name may only contain letters, digits, _ and -")
    out = a.out or _mc.model_profile(a.model, a.name or "")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if _mc.port_busy(a.port):
        raise SystemExit(f"port {a.port} is already in use (another server?): stop it or pass --port, so the prompts go to the right server")
    prompts = [l.strip() for l in open(a.prompts, encoding="utf-8") if l.strip()]
    before = os.path.getmtime(out) if os.path.isfile(out) else None
    import tempfile
    _mc.refuse_cwd_backends(a.llama_server)        # before the log file is made: a refusal leaves nothing behind
    logf = tempfile.NamedTemporaryFile(prefix="moe-cache-learn.", suffix=".log", delete=False)
    _mc.say(f"learning from {len(prompts)} prompts, {a.tokens} tokens each; profile -> {out}")
    load, _ = _mc.plugin_load_env(a.llama_server, lib, a.load_method, a.model)      # ENGINE-1652 (B1): the expert-scale guard too
    env = dict(os.environ, **dict(load + [("MOE_CACHE_SIZE_GIB", "auto"), ("MOE_CACHE_RAM_GIB", _mc.ram_gib(a.ram)), ("MOE_CACHE_GGUF", a.model), ("MOE_CACHE_PROFILE", out)]))
    cmd = [a.llama_server, "-m", a.model, "-ngl", "99", "--n-cpu-moe", a.n_cpu_moe, "-c", "4096", "-fa", "on", "--load-mode", "mmap", "--no-warmup",
           "--port", str(a.port), "--seed", "42"]
    cmd += _mc.amd_windows_checkpoint_args(_mc.pick_gpu(_mc.list_devices(a.llama_server)) if _mc.WINDOWS else None, a.model, cmd)
    kw = {"preexec_fn": _mc._own_group_child} if sys.platform.startswith("linux") else {}      # SERVER-1465: own session; a SIGTERM / closed terminal must not leave llama-server behind
    _mc.refuse_cwd_backends(cmd[0])
    p = _mc.subprocess.Popen(cmd, env=env, stdout=logf, stderr=_mc.subprocess.STDOUT, **kw)
    if _mc.WINDOWS:
        try:
            _mc._kill_with_parent_windows(p)
        except Exception:
            pass
    try:
        for _ in range(300):
            if p.poll() is not None:
                raise SystemExit(f"llama-server stopped before it was ready (exit {p.returncode}); log: {logf.name}")
            if _mc.healthy(a.port):
                break
            time.sleep(2)
        else:
            raise SystemExit(f"llama-server did not become ready; log: {logf.name}")
        for i, q in enumerate(prompts, 1):
            if p.poll() is not None:
                raise SystemExit(f"llama-server stopped during prompt {i} (exit {p.returncode}); log: {logf.name}")
            st, body = _mc.http(f"http://127.0.0.1:{a.port}/completion", {"prompt": q, "n_predict": a.tokens, "temperature": 0, "seed": 42, "cache_prompt": False}, timeout=3000)
            if st != 200:
                raise SystemExit(f"prompt {i}: HTTP {st}: {body[:200]}; log: {logf.name}")
            _mc.say(f"  prompt {i}/{len(prompts)} done")
    finally:
        if p.poll() is None:
            if _mc.WINDOWS and not _mc.win_request_save(p.pid, out):     # terminate() is TerminateProcess there: the plugin's save at exit never runs
                _mc.say("njae: warning: the plugin did not confirm a profile save before the stop", err=True)
            p.terminate()
            try:
                p.wait(timeout=120)
            except _mc.subprocess.TimeoutExpired:
                p.kill()
    if not os.path.isfile(out) or (before is not None and os.path.getmtime(out) <= before):
        raise SystemExit(f"no new profile was written to {out} (server log: {logf.name})")
    logf.close()
    try:
        os.unlink(logf.name)          # LAUNCHER-005 (A3-25): kept only when something went wrong (the messages above name it)
    except OSError:
        pass
    _mc.say(f"done: njae-server will warm-start from {out} ({os.path.getsize(out)} bytes)")
    return 0


# ---- project ----

def server_model_differs(url, api_key, ident):
    """The model file name the server at `url` reports (/props model_path) when it clearly is not the one in the identity `ident` (slot_id: sanitised file name first);
    "" when it matches or the server does not say (then the identity is trusted as before)."""
    st, body = _mc.http(url.rstrip("/") + "/props", api_key=api_key, timeout=5)
    try:
        mp = _mc.json.loads(body).get("model_path") if st == 200 else None
    except (ValueError, AttributeError):
        mp = None
    if not isinstance(mp, str) or not mp:
        return ""
    base = os.path.basename(mp.replace("\\", "/"))
    return "" if re.sub(r"[^A-Za-z0-9_]", "_", base)[:40] == ident.split("-")[0] else base


def project(argv):
    ap = _mc.argparse.ArgumentParser(prog="njae project", description="save or restore the prompt state (KV cache of slot 0) of a server started with --project NAME. "
                                 "The state is only valid for the same model file and the same -c / cache type settings.")
    ap.add_argument("cmd", choices=["save", "restore", "list"]); ap.add_argument("name", nargs="?")
    ap.add_argument("--url", default="http://127.0.0.1:8080"); ap.add_argument("--api-key", default=os.environ.get("LLAMA_API_KEY"))
    a = ap.parse_args(argv)
    d = os.path.join(_mc.CACHE_DIR, "slots")
    if a.cmd == "list":
        files = sorted(_mc.glob.glob(os.path.join(_mc.glob.escape(d), "*", "*.bin")))
        for f in files:
            _mc.say(f"{os.path.getsize(f) / 1e6:10.1f} MB  {time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(f)))}  {f}")
        if not files:
            _mc.say("no saved projects")
        return 0
    if not a.name or not _mc.NAME_RE.fullmatch(a.name):
        raise SystemExit("usage: njae-project save|restore NAME [--url URL] [--api-key KEY]")
    sdir = os.path.join(d, a.name)
    if a.cmd == "restore" and os.path.isfile(os.path.join(sdir, a.name + ".bin")) and not _mc.project_id_ok(sdir, a.name):
        raise SystemExit(f"restore refused: {a.name}.bin has no record of the model it was saved with, or it differs from the server started with "
                         f"--project {a.name}; a state only fits the same model file. Save it again with `project save`.")
    st, body = _mc.http(f"{a.url}/slots/0?action={a.cmd}", {"filename": a.name + ".bin"}, _mc.key_for(a.url, a.api_key, _mc.launcher_owns(a.url)), timeout=600)
    if a.cmd == "save" and st == 200:
        try:
            ident = open(os.path.join(sdir, "server.id"), encoding="utf-8").read().strip()
            other = _mc.server_model_differs(a.url, _mc.key_for(a.url, a.api_key, _mc.launcher_owns(a.url)), ident)
            if other:
                _mc.say(f"njae: note: saved, but the server at {a.url} runs {other}, not the model the server started with --project {a.name} recorded; "
                    "the model identity was not recorded, so a restore will be refused", err=True)
            else:
                _mc.write_text_atomic(os.path.join(sdir, a.name + ".bin.id"), ident + "\n")
        except OSError:
            _mc.say("njae: note: saved, but the model identity could not be recorded (is the server started with --project " + a.name + "?); a restore will be refused", err=True)
    _mc.say(body.strip())
    if st != 200:
        raise SystemExit(f"{a.cmd} failed: HTTP {st}" if st else f"{a.cmd} failed: no server at {a.url}")
    return 0


# ---- check ----

def cpu_name():
    """The CPU's model name for the overview; "" when unknown."""
    try:
        if _mc.WINDOWS:
            return os.environ.get("PROCESSOR_IDENTIFIER", "")
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def meminfo_total_gb():
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemTotal"):
                return int(line.split()[1]) * 1024 / 1e9
    except OSError:
        pass
    return None


def gpu_driver(name):
    """Driver version of the GPU called `name`: Windows registry; Linux nvidia-smi for NVIDIA cards. "" when unknown."""
    try:
        if _mc.WINDOWS:
            return _mc.win_driver_version(name)
        if "NVIDIA" in name and _mc.shutil.which("nvidia-smi"):
            out = _mc.subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10).stdout
            return out.strip().splitlines()[0].strip() if out.strip() else ""
    except Exception:
        pass
    return ""


def gpu_summary(listing, ok, machine=None):
    """njae-check, MG3: when llama.cpp lists more than one device, say which ones it will use and which it leaves out (one line, nothing for one device)."""
    _mc.planner_path()
    import multigpu
    listed = multigpu.DEVICE_RE.findall(listing or "")
    if len(listed) < 2:
        return
    cards = multigpu.list_cards(listing, (machine or _mc.Machine()).win_dedicated_vram() if _mc.WINDOWS else None)
    left = multigpu.skipped_igpus(listing, cards)
    ok("gpus", ", ".join(f"{c['name']} ({c['free_mib'] / 1024:.1f} GiB free)" for c in cards) + (" (llama.cpp splits layers across them; `--multi-gpu` plans the split, prototype)" if len(cards) > 1 else "")
       + (f"; left out: {', '.join(left)}" if left else ""))


def check(argv, machine=None):
    """`check` / `doctor`. Every fact about the computer comes from `machine` and the plugin / llama-server choice from the functions the launch uses
    (plugin_lib_choice, api_fallback), so the two cannot answer differently (TOOLS-1419)."""
    machine = machine or _mc.Machine()
    ap = _mc.argparse.ArgumentParser(prog="njae check", description="check that this machine, your llama-server and your model are ready for njae. Changes nothing.")
    ap.add_argument("model", nargs="?"); ap.add_argument("--llama-server", default=_mc.default_llama_server()); ap.add_argument("--ram", type=_mc.gb_arg)
    ap.add_argument("--run", action="store_true", help="also start llama-server with the plugin and a small cache for one short request (about a minute): "
                    "proves the cache really computes on this machine")
    a = ap.parse_args(argv)
    run_load = None
    gpu_mib = None                   # TOOLS-1642 item 6: the detected GPU's memory (MiB), for the commit bar below
    n = {"fail": 0, "warn": 0}
    facts, todo = {}, []             # the overview table at the end (N34, "doctor") and the lines that need a fix
    def ok(k, m): _mc.say(f"  [ OK ] {k:<22} {m}")
    def warn(k, m): _mc.say(f"  [WARN] {k:<22} {m}"); n["warn"] += 1; todo.append(("WARN", k, m))
    def fail(k, m): _mc.say(f"  [FAIL] {k:<22} {m}"); n["fail"] += 1; todo.append(("FAIL", k, m))
    def info(k, m): _mc.say(f"  [INFO] {k:<22} {m}")          # AUDIT-PUBLIC 4: counts as neither a warning nor a failure
    dense_model, dense_gb = False, 0.0                     # a dense GGUF (no expert tensors): the plugin has nothing to do, so its absence is not a problem
    if a.model and os.access(a.model, os.R_OK):
        try:
            with open(a.model, "rb") as f_:
                if f_.read(4) == b"GGUF":
                    dense_model = _mc.is_dense_model(a.model) and not _mc.header_has_experts(a.model)
                    dense_gb = sum(os.path.getsize(p_) for p_ in _mc.model_parts(a.model)) / 1e9
        except OSError:
            pass
    _mc.say(f"njae {_mc.version_label()} check")
    import platform
    if sys.platform.startswith("linux"):
        ok("system", "Linux " + platform.release())
        try:
            _mc.path_first(os.path.join(_mc.HERE, "planner"))
            import amd_kfd as _kfd
            _kp = _kfd.amd_runtime_plan()
            if _kp["gpus"]:
                _desc = ", ".join(f"{g['target']} ({g['family'] or 'vulkan-only'})" for g in _kp["gpus"])
                if _kp["kfd_ok"]:
                    ok("amd kfd", _desc)
                else:                   # ENGINE-2062 critic F6: no /dev/kfd access is a warning, not an OK line
                    warn("amd kfd", f"{_desc} — {_kp['fallback_reason']}")
                facts["amd kfd"] = _desc
            for _kn in _kp["notes"]:
                warn("amd runtime", _kn)
        except Exception as _e:
            warn("amd kfd", f"detection skipped: {_e}")
    elif _mc.WINDOWS:
        warn("system", f"Windows {platform.release()}: identity-tested in CI on a Windows runner; use --run to try the cache here")
    else:
        fail("system", f"{platform.system()}: only Linux and Windows are supported")
    facts["system"] = ("Linux " if sys.platform.startswith("linux") else "Windows " if _mc.WINDOWS else platform.system() + " ") + platform.release()
    facts["cpu"] = _mc.cpu_name()
    if platform.machine().lower() in ("x86_64", "amd64"):
        ok("cpu", "x86-64")
    else:
        warn("cpu", f"{platform.machine()}: only x86-64 was tested")
    if os.access("/sys/devices/cpu_core/cpus", os.R_OK):
        ok("cpu pinning", f"hybrid Intel CPU (performance cores {open('/sys/devices/cpu_core/cpus', encoding='utf-8').read().strip()}): the launcher pins threads to the performance cores (not with --no-pin or --exact)")
    elif not _mc.WINDOWS:
        ok("cpu pinning", "not a hybrid Intel CPU: no pinning needed")
    else:
        try:
            hm = _mc.hybrid_masks(machine.win_cores())
        except Exception:
            hm = None
        if hm:
            ok("cpu pinning", "hybrid CPU: the launcher pins threads to the performance cores (not with --no-pin or --exact)")
        elif machine.win_core_groups() > 1:
            ok("cpu pinning", _mc.WIN_GROUPS_NOTE)
        else:
            ok("cpu pinning", "no hybrid cores: no pinning")
    lsp = machine.which(a.llama_server)
    fb = _mc.api_fallback(lsp, machine, argv) if lsp else None
    if fb and fb[4]:             # the launch moves to another installed llama-server: check that one
        warn("llama-server", f"{lsp} uses ggml backend API {fb[0]}, which no plugin build here fits: a start uses {fb[3][0]} instead (--llama-server PATH chooses another)")
        lsp = fb[3][0]
    if not lsp:
        fail("llama-server", f"not found ('{a.llama_server}'); looked: {machine.ls_looked()}; pass --llama-server PATH" +
             (r' (or unpack the official llama.cpp release to C:\llama, or set it once: setx LLAMA_SERVER "D:\path\to\llama-server.exe" and open a new window)' if _mc.WINDOWS else " (or run ./install.sh, or put llama-server on the PATH)"))
    else:
        try:
            v = machine.run([lsp, "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            vtxt = v.stdout + v.stderr
            m = re.search(r"commit [0-9a-f]+", vtxt)
        except Exception:
            m = None; vtxt = ""
        ver = m.group(0) if m else ""
        ok("llama-server", f"{lsp} ({ver or 'version unknown'})")
        _pl = _mc.llama_patch_line(lsp)
        if _pl:
            ok("llama.cpp patches", _pl)
            facts["llama.cpp patches"] = _pl
        facts["llama-server"] = f"{ver or 'version unknown'} ({lsp})"
        if _mc.tested_commit(ver) or (_mc.WINDOWS and re.search(r"620d222|\b11669\b", vtxt)):
            ok("ggml version", f"matches a tested commit ({ver or 'b11669'})")
        else:
            warn("ggml version", "this llama.cpp build is not one we tested" + (f" ({ver})" if ver else "") + ": we tested " +
                 ("b11669, b11966, b12064, b12207, b12651, b12969 and b13565 on Windows" if _mc.WINDOWS else "four llama.cpp commits on Linux (998200491 = b12207, f5e6915c2 = b12651, 74e7f4465 = b12969 and 223a76a1f = b13565)") +
                 ". Other builds usually work; if the plugin does not load, the lines below say so (njae update --check shows the newest build)")
        if not _mc.WINDOWS:
            if "libggml-base" in machine.ldd(lsp):
                ok("shared ggml", "libggml-base is a shared library")
            else:
                fail("shared ggml", "this llama-server has ggml built in; the plugin cannot be loaded (use a build with BUILD_SHARED_LIBS=ON)")
    lib, replaced = _mc.plugin_lib_choice(lsp, machine) if lsp else (os.environ.get("MOE_CACHE_LIB") or _mc.default_lib(), None)
    if replaced:
        warn("MOE_CACHE_LIB", f"{replaced[0]} is plugin build api{replaced[1]}, this llama-server needs build api{replaced[2]}: a start uses {lib} instead")
    if not machine.lib_exists(lib):
        if dense_model:
            info("plugin", "not built, and not needed: this model is dense (no expert tensors), so llama-server runs it without the plugin")
        elif not lsp:
            warn("plugin", "not checked: which build fits depends on llama-server, which was not found (see above)")
        elif os.environ.get("MOE_CACHE_LIB"):
            fail("plugin", f"NJAE_LIB points to a file that does not exist: {lib}")
        elif _mc.WINDOWS and _mc.shipped_apis() and not machine.ls_api(lsp):
            fail("plugin", f"could not tell which plugin build {lsp} needs (no known version in its ggml-base.dll), so no plugin DLL was picked: "
                 f"set NJAE_LIB to the kit's ggml-moe-cache-api3.dll or -api4.dll (API {'/'.join(sorted(_mc.shipped_apis()))} ship here)")
        elif _mc.WINDOWS:
            fail("plugin", "ggml-moe-cache-api3.dll (or -api4.dll, -api2.dll) not found next to the launcher: unzip the whole kit and run from its folder")
        elif _mc.shutil.which("g++"):
            warn("plugin", "not built yet: run ./build.sh (g++ found)")
        else:
            fail("plugin", "not built and no g++ found; use the prebuilt release or install g++")
    else:
        ok("plugin", lib)
        facts["moe-cache"] = f"{_mc.VERSION}, plugin {os.path.basename(lib)}"
        want, have = (machine.ls_api(lsp), machine.lib_api(lib)) if lsp else (None, None)
        if want and have and want != have:      # the docs send tarball / kit users here to learn which build fits (audit 2026-10-29 V1)
            fail("plugin build", f"build api{have}, this llama-server needs build api{want}: {_mc.api_advice(want)}")
        elif want and have:
            ok("plugin build", f"build api{have}, the one this llama-server needs")
        if lsp:
            load, method = _mc.plugin_load_env(lsp, lib, "auto", a.model, machine=machine)      # ENGINE-1652 (B1, N7): run_check reuses this load; the line is said once here
            probe = ""
            try:
                out = machine.run([lsp, "--list-devices"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, env=dict(os.environ, **dict(load)))
                probe = out.stdout + out.stderr
            except Exception:
                pass
            listed = "MOE_CACHE" in probe
            if listed:
                run_load = load
                ok("plugin loads", f"yes, via {method}" + ("" if a.run else " (loaded and listed; the cache itself first runs with the first request: "
                   "add --run to try it)"))
            else:
                why = [l.strip() for l in probe.splitlines() if "load_backend" in l or "njae:" in l][:3]
                fail("plugin loads", f"llama-server did not list the MOE_CACHE device (method tried: {method})" + ("; llama-server said: " + " | ".join(why) if why else "")
                     + ("; on Windows an empty 'failed to load' reason usually means a missing DLL dependency or a DLL built for another ggml" if _mc.WINDOWS else ""))
            devlist = machine.list_devices(lsp)
            _mc.USER_DEVICE[0] = _mc.typed_device([]) if _mc.WINDOWS else None      # LAUNCHER-1935 (critic-2 N1): the doctor shows LLAMA_ARG_DEVICE's card, as a start would
            g = machine.pick_gpu(devlist)
            if g:
                gpu_mib = g[2] or None
                ok("gpu", f"{g[0]}: {g[1]}" + (f", {g[2]} MiB free" if g[2] else ""))
                g_full = machine.pick_gpu_full(devlist)
                vram_note = _mc.desktop_vram_warning(g_full[1], g_full[2], g_full[3]) if g_full else None
                if vram_note:
                    warn("gpu vram", vram_note)
                _mc.gpu_summary(devlist, ok, machine)
                drv = machine.gpu_driver(g[1])
                facts["gpu"] = f"{g[1]} ({g[0]})" + (f", {g[2]} MiB free" if g[2] else "") + (f", driver {drv}" if drv else "")
                if "AMD" in g[1] and _mc.WINDOWS and drv and _mc.driver_older(drv):
                    warn("gpu driver", f"AMD driver {drv} is older than 32.0.32015.7029: Flash-Next checkpoints crash it (the launcher turns them off); update Adrenalin")
            else:
                facts["gpu"] = "none usable by this llama-server (CPU only)"
                hip = _mc.hip_missing_hint(lsp, devlist)
                if hip:
                    warn("gpu (HIP)", hip)
                warn("gpu", "no GPU backend in this llama-server: CPU-only mode (works, slower). For a GPU: " +
                     ("the llama.cpp release zip ...-bin-win-vulkan-x64.zip" if _mc.WINDOWS else "./install.sh --vulkan, or a llama.cpp built with -DGGML_VULKAN=ON / -DGGML_CUDA=ON"))
    av = machine.mem_free()
    memav = av / 1e9 if av else None
    lim = machine.cgroup_limit()
    cg = lim / 1e9 if lim else None
    tot = machine.mem_total()
    tot = tot / 1e9 if tot else None
    facts["ram"] = (f"{tot:.0f} GB total, " if tot else "") + (f"{memav:.1f} GB available" if memav else "available unknown") + (f", cgroup limit {cg:.1f} GB" if cg else "")
    ok("memory", (f"--ram {a.ram} GB; " if a.ram else "") + (f"available {memav:.1f} GB" if memav else "available: unknown") + (f", cgroup limit {cg:.1f} GB" if cg else ""))
    ctot, cfree = machine.win_commit()
    if ctot and cfree is not None:      # XA-3: Windows refuses memory when commit (RAM + page file) is used up, even with RAM free; llama-server then stops
        facts["ram"] += f"; commit {cfree / 1e9:.1f} GB free of {ctot / 1e9:.1f} GB"
        try:        # TOOLS-1642 14.6: the same limit from Windows' own counter, so a figure that is off shows up in `check` output
            tp = _mc.subprocess.run([_mc.win_tool("typeperf"), "\\Memory\\Commit Limit", "-sc", "1"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20).stdout
            agree, line_ = _mc.commit_limit_crosscheck(ctot, tp)
            (ok if agree else warn if agree is False else info)("commit limit", line_)
        except Exception:
            pass
        bar, keep_b = _mc.commit_bar(ctot, gpu_mib)
        (ok if cfree >= bar else warn)("commit", f"{cfree / 1e9:.1f} GB free of {ctot / 1e9:.1f} GB (RAM + page file)" + ("" if cfree >= bar else
            f": tight: {_mc.commit_bar_words(bar, keep_b, gpu_mib)}; close big programs or let Windows manage the page file size (docs/guides/troubleshooting.md)"))
    try:
        sw = next(int(l.split()[1]) * 1024 / 1e9 for l in open("/proc/meminfo", encoding="utf-8") if l.startswith("SwapTotal"))
        if sw >= 1 and dense_model and not (memav and dense_gb > memav):
            info("swap", f"swap is on ({sw:.1f} GB); the dense model ({dense_gb:.1f} GB) fits in the available RAM, so it should not be needed")
        elif sw >= 1:
            warn("swap", f"swap is on ({sw:.1f} GB): if memory runs out the system may swap (very slow) instead of killing the server")
    except (OSError, StopIteration):
        pass
    try:
        import gguf  # noqa: F401
        ok("planner", "python gguf package found (the planner also has its own header reader)")
    except ImportError:
        ok("planner", "built-in GGUF header reader (the python gguf package is not needed)")
    d = _mc.CACHE_DIR
    while d and not os.path.exists(d) and os.path.dirname(d) != d:
        d = os.path.dirname(d)
    if os.access(d, os.W_OK):
        ok("profile dir", _mc.CACHE_DIR + ("" if os.path.isdir(_mc.CACHE_DIR) else " (will be created)"))
    else:
        warn("profile dir", "cache directory not writable: profiles will not be saved")
    if a.model:
        if not os.access(a.model, os.R_OK):
            fail("model", f"cannot read '{a.model}'")
        else:
            size = sum(os.path.getsize(p) for p in _mc.model_parts(a.model)) / 1e9
            head = open(a.model, "rb").read(4 << 20)
            if head[:4] == b"GGUF":
                ok("model", f"GGUF, {size:.1f} GB")
            else:
                fail("model", "not a GGUF file")
            facts["model"] = f"{os.path.basename(a.model)}, {size:.1f} GB"
            try:
                _mc.planner_path()
                from gguf_plan import sampling_meta
                march = (sampling_meta(a.model).get("arch") or "").lower()
            except Exception:
                march = ""
            if march in _mc.KNOWN_UNSUPPORTED_ARCH:
                fail("architecture", _mc.unsupported_arch_message(march, _mc.KNOWN_UNSUPPORTED_ARCH[march]))
            if b"expert_count" in head or _mc.header_has_experts(a.model):
                ok("MoE model", "has experts (expert_count found)")
            else:
                if dense_model:
                    info("dense model", "no expert tensors: njae has nothing to cache or tune here; the launcher runs plain llama-server and llama.cpp's --fit places the layers on the GPU")
                else:
                    warn("MoE model", "no expert_count in the header: this may not be a MoE model, njae will not help")
            if not _mc.WINDOWS:
                try:
                    os.close(os.open(a.model, os.O_RDONLY | getattr(os, "O_DIRECT", 0)))   # LAUNCHER-1234 row 25: no O_DIRECT on macOS
                    ok("direct reads", "O_DIRECT works on this file system")
                except OSError:
                    warn("direct reads", "O_DIRECT is not supported here (tmpfs/overlay/network disk?): the plugin reads through the page cache instead, which works but is slower; a normal local disk is faster")
            try:
                du = _mc.shutil.disk_usage(os.path.dirname(os.path.abspath(a.model)))
                facts["disk"] = f"{du.free / 1e9:.0f} GB free of {du.total / 1e9:.0f} GB where the model is"
            except OSError:
                pass
            _big = max(_mc.model_parts(a.model), key=os.path.getsize)
            _nd = _mc.drive_fs_problem(_big, remote=_mc._win_remote(_big))      # LAUNCHER-1758: a share or memory needs no 4 s read
            gbs = None if _nd else _mc.drive_read_speed(_big)
            _nd = _nd or _mc.drive_fs_problem(_big, gbs, remote=False)           # a figure above any drive: the file system answered from memory
            if _nd:
                gbs = None
            if gbs is not None:
                facts["disk"] = facts.get("disk", "the model's drive") + f"; reads {gbs:.1f} GB/s"
            if _nd:
                warn("drive speed", f"not measured: {_nd}")
            elif gbs is None:
                warn("drive speed", "not measured: reads that bypass the file cache are not possible on this file")
            elif gbs < _mc.SLOW_DRIVE_GBS:
                warn("drive speed", f"{gbs:.1f} GB/s (random 1 MiB reads, 4 s): a slow drive (SATA, hard disk or USB?); experts that miss the cache "
                     f"are read from it, so start-up, long prompts and models far bigger than RAM get slower. An NVMe drive reads 3 GB/s or more")
            else:
                ok("drive speed", f"{gbs:.1f} GB/s (random 1 MiB reads, 4 s)")
            # LAUNCHER-1234 row 9: the same memory and the same headroom as the launcher's stock-or-plugin decision (mem_for_server: --ram, the cgroup limit, the 7/8 cap; STOCK_HEADROOM)
            try:
                mfs = machine.mem_for_server(float(a.ram) if a.ram else None)
            except Exception:
                mfs = None
            lim = (mfs / 1e9) if mfs else (float(a.ram) if a.ram else (cg or memav))
            fit = _mc.fit_line(size, lim, dense=dense_model)
            if fit:
                (ok if fit[0] else warn)("fit", fit[1])
    else:
        _mc.say("  (give a model path to also check the model: njae-check MODEL.gguf)")
    if a.run:
        if not (a.model and run_load and lsp):
            fail("cache runs", "needs a model, a llama-server and a plugin that loads (see above)")
        else:
            r = _mc.run_check(lsp, a.model, run_load)
            (ok if r[0] else fail)("cache runs", r[1])
    _mc.say("")
    _mc.say("this machine at a glance")
    for k in ("system", "cpu", "ram", "gpu", "disk", "llama-server", "llama.cpp patches", "moe-cache", "model"):
        if k in facts:
            _mc.say(f"  {k:<13} {facts[k]}")
    if todo:
        _mc.say("what to fix (FAIL first)")
        for lvl, k, m in sorted(todo, key=lambda t: t[0] != "FAIL"):
            _mc.say(f"  [{lvl}] {k:<14} {m}")
    _mc.say(f"summary: {n['fail']} failed, {n['warn']} warnings")
    return 1 if n["fail"] else 0


def header_has_experts(path):
    """LAUNCHER-005 (A3-27): True when the GGUF header has an <arch>.expert_count key, read as keys and not as a text search in the first 4 MiB (a model with a big
    tokenizer written before the architecture keys pushed it out of the window)."""
    try:
        _mc.planner_path()
        from gguf_plan import read_meta, shards_found as shards      # a listing: a model with a part missing is still listed (LAUNCHER-1984)
        return any(k.endswith(".expert_count") and isinstance(v, int) and v > 0 for k, v in read_meta(shards(path)[0]).items())
    except Exception:
        return False


# LAUNCHER-006: architectures llama.cpp itself cannot load yet. A newer build does not help until upstream has merged support, so the doctor says that instead of
# only "exited before it was ready".
KNOWN_UNSUPPORTED_ARCH = {"clover": "upstream llama.cpp pull request 31306 is still open"}
UNKNOWN_ARCH_RE = re.compile(r"unknown model architecture:?\s*['\"]?([\w.+-]+)['\"]?", re.I)


def unsupported_arch_message(arch, why=None):
    """One plain sentence for an architecture this llama-server cannot load; `why` = what is known about it (None: only that this build refused it)."""
    return (f"llama.cpp does not support the model architecture '{arch}' yet" + (f" ({why})" if why else "") +
            ": no llama-server build loads this model until upstream adds it, and a newer build only helps once that has happened. Nothing is wrong with your setup")


def arch_in_log(lines):
    """The architecture llama-server named in 'unknown model architecture: X' in its output, or None."""
    for l in lines:
        m = _mc.UNKNOWN_ARCH_RE.search(l)
        if m:
            return m.group(1)
    return None


def fit_line(size_gb, lim_gb, dense=False):
    """check's "fit" line (LAUNCHER-1234 row 9): (True, text) when the model plus the launcher's stock headroom is over the memory the server may use (the cache helps), (False, text) when it fits; None without a limit.
    Same sum as the launcher's stock decision (size + STOCK_HEADROOM <= memory the server may use); the plugin can still be picked for a model that fits when experts stay on the CPU."""
    if not lim_gb:
        return None
    need = size_gb + _mc.STOCK_HEADROOM / 1e9
    if dense:      # AUDIT-PUBLIC 4: a dense model has no experts: the cache cannot help, a model over memory is only a layer placement question
        return (need <= lim_gb), (f"dense model ({size_gb:.1f} GB) {'fits in' if need <= lim_gb else 'is over'} the {lim_gb:.1f} GB the server may use (after the RAM cap): "
                                  + ("llama-server runs it as it is" if need <= lim_gb else "layers that do not fit stay on the CPU (llama.cpp's --fit); njae does not change this"))
    if need > lim_gb:
        return True, f"model {size_gb:.1f} GB + {_mc.STOCK_HEADROOM / 1e9:.1f} GB headroom = {need:.1f} GB is over the {lim_gb:.1f} GB the server may use (after the RAM cap): this is where njae helps most"
    return False, f"model ({size_gb:.1f} GB) fits in {lim_gb:.1f} GB (after the RAM cap): you get about stock speed unless layers stay on the CPU; the gain is when memory is short"


LEARN_DEFAULT_PORT = 8097


def pick_free_port(preferred):
    """TEST-1439: `preferred` when nothing listens there, else a free port the system hands out (bound on 127.0.0.1 and released at once: the usual small window before
    the server binds it, which the caller's own busy check and the server's start error cover). Never raises."""
    try:
        if not _mc.port_busy(preferred):
            return preferred
        with _mc.socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            return sk.getsockname()[1]
    except Exception:
        return preferred


def run_check(lsp, model, load, port=None):
    """Start llama-server with the plugin in cache mode (0.25 GiB cache, experts on the CPU, the rest on the CPU too, small context) for one 8-token
    request (idea I26: the Claw's check said "plugin loads: yes" while cache mode crashed at the first request). (passed, message).
    TEST-1439: without a port the check takes 8097 when it is free, else a free one; a port passed in is used as given."""
    if port is None:
        port = _mc.pick_free_port(_mc.LEARN_DEFAULT_PORT)
    if _mc.port_busy(port):
        return False, f"port {port} is in use: stop what runs there and try again"
    env = dict(os.environ, **dict(load), MOE_CACHE_SIZE_GIB="0.25", MOE_CACHE_GGUF=model, MOE_CACHE_STATS="1")
    env.pop("MOE_CACHE_PROFILE", None)
    cmd = [lsp, "-m", model, "-ngl", "0", "--n-cpu-moe", "999", "-c", "512", "--no-warmup", "--port", str(port), "-np", "1"]
    kw = {"env": env, "stdout": _mc.subprocess.DEVNULL, "stderr": _mc.subprocess.PIPE}
    if sys.platform.startswith("linux"):
        kw["preexec_fn"] = _mc._own_group_child          # SERVER-1465
    _mc.refuse_cwd_backends(cmd[0])
    p = _mc.subprocess.Popen(cmd, **kw)
    if _mc.WINDOWS:
        try:
            _mc._kill_with_parent_windows(p)
        except Exception:
            pass
    lines = []
    _mc.threading.Thread(target=lambda: [lines.append(l.decode(errors="replace").rstrip()) for l in iter(p.stderr.readline, b"")], daemon=True).start()
    try:
        ready = False
        for _ in range(600):
            if p.poll() is not None:
                break
            if _mc.healthy(port):
                ready = True
                break
            time.sleep(1)
        st, body = (_mc.http(f"http://127.0.0.1:{port}/completion", {"prompt": "The capital of France is", "n_predict": 8, "temperature": 0}, timeout=600)
                    if ready else (0, ""))
        time.sleep(1)
        mc = [l for l in lines if "njae:" in l]
        if p.poll() is not None:
            arch = _mc.arch_in_log(lines)
            if arch and not ready:
                return False, _mc.unsupported_arch_message(arch, _mc.KNOWN_UNSUPPORTED_ARCH.get(arch.lower())) + "; " + _mc.exit_reason(p.returncode, ready)
            return False, _mc.exit_reason(p.returncode, ready) + (f"; last plugin line: {mc[-1]}" if mc else "")
        if not any("cache mode" in l for l in mc):
            return False, "the server ran but the plugin's cache was not on (no 'njae: cache mode' line): " + (mc[-1] if mc else "no plugin lines at all")
        if st != 200:
            return False, f"the request failed (HTTP {st})"
        try:
            text = _mc.json.loads(body).get("content", "")
        except ValueError:
            text = ""
        return True, f"yes: one request in cache mode with a 0.25 GiB cache, answer {text.strip()[:40]!r}"
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=20)
            except _mc.subprocess.TimeoutExpired:
                p.kill()


def default_diffusion_cli():
    """llama-diffusion-cli when --cli is not given: LLAMA_DIFFUSION_CLI, else the one on the PATH, else next to llama-server."""
    if os.environ.get("LLAMA_DIFFUSION_CLI"):
        return os.environ["LLAMA_DIFFUSION_CLI"]
    if _mc.shutil.which("llama-diffusion-cli"):
        return "llama-diffusion-cli"
    d = os.path.dirname(_mc.shutil.which(_mc.default_llama_server()) or "")
    for n in ("llama-diffusion-cli", "llama-diffusion-cli.exe"):
        if d and os.path.isfile(os.path.join(d, n)):
            return os.path.join(d, n)
    return "llama-diffusion-cli"


def run_plain_child(cmd, env):
    """Run a command to the end like subprocess.call, but tied to the launcher (LAUNCHER-1234 row 15): the child gets SIGTERM when the launcher dies (also on SIGKILL, Linux), is tied
    to a kill-on-close job object on Windows, and a SIGTERM / SIGINT / SIGHUP sent to the launcher is passed on, so a killed `diffusion` run leaves no llama-diffusion-cli behind. Returns the exit code."""
    kw = {"preexec_fn": _mc._own_group_child} if sys.platform.startswith("linux") else {}       # SERVER-1465: the forward below is its only signal
    _mc.refuse_cwd_backends(cmd[0])
    p = _mc.subprocess.Popen(cmd, env=env, **kw)
    if _mc.WINDOWS:
        try:
            _mc._kill_with_parent_windows(p)
        except Exception as e:
            _mc.say(f"njae: warning: could not tie the child to the launcher ({e})", err=True)
    def forward(signum, frame):
        try:
            p.send_signal(signum)
        except Exception:
            pass
    old = {}
    for name in ("SIGTERM", "SIGINT", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                old[sig] = signal.signal(sig, forward)
            except (ValueError, OSError):
                pass
    try:
        return p.wait()
    finally:
        for sig, h in old.items():
            try:
                signal.signal(sig, h)
            except (ValueError, OSError):
                pass


def diffusion_plan(a, extra, cli, lib, stock, size, avail, machine=None):
    """Command, environment and notes for one llama-diffusion-cli run (no side effects, so tests can call it). A diffusion step is a prefill of
    the whole canvas with no KV cache (every expert of a layer is used in every step: cache hit rate ~0 %, RESULTS 70); what the plugin still
    gives is merged expert reads and the GPU block that computes a layer's experts after one upload. llama-diffusion-cli ignores --n-cpu-moe
    (examples/diffusion/diffusion-cli.cpp fills only n_gpu_layers), so experts are kept on the CPU side with -ngl 0 (default; --ngl N changes it)."""
    notes = []
    if not a.eps:       # block schedule (LLaDA): llama.cpp asserts both
        if a.canvas % a.block:
            raise SystemExit(f"njae: --canvas {a.canvas} must be a multiple of --block {a.block} (llama.cpp asserts it)")
        if a.steps % (a.canvas // a.block):
            raise SystemExit(f"njae: --steps {a.steps} must be a multiple of the number of blocks ({a.canvas // a.block} = canvas / block; llama.cpp asserts it)")
    if any(x in ("--n-cpu-moe", "-ncmoe", "--cpu-moe", "--override-tensor", "-ot") for x in extra):
        notes.append("njae: WARNING: llama-diffusion-cli ignores --n-cpu-moe / --override-tensor; use --ngl 0 (the default) to keep the experts on the CPU side")
    env = []
    method = "none (stock)"
    if not stock:
        load, method = _mc.plugin_load_env(cli, lib, a.load_method, a.model, notes=notes)      # ENGINE-1652 (B1, N6): the expert-scale guard too; its line in notes
        env = load + [("MOE_CACHE_SIZE_GIB", "auto"), ("MOE_CACHE_GGUF", a.model)]
        if a.ram:
            env.append(("MOE_CACHE_RAM_GIB", _mc.ram_gib(a.ram)))
        if a.max_ram:
            env.append(("MOE_CACHE_MAX_RAM_GB", a.max_ram))
        elif not a.ram and not os.environ.get("MOE_CACHE_MAX_RAM_GB"):
            # LAUNCHER-1249 (follow-up, R22): the diffusion run gets the same whole-server limit as a server start (available RAM now minus the reserve, never under 4 GiB), so the
            # plugin's own cap (physical RAM - 12.5 %) cannot exceed it on a busy machine; the user's --ram / --max-ram / MOE_CACHE_MAX_RAM_GB win
            try:
                m = machine or _mc.Machine()
                ar = _mc.avail_reserve_gib(a, m, stock, a.model)
                lim = _mc.avail_limit_gb(ar[3], m.mem_cap()) if ar else None
            except Exception:
                lim = None
            if lim is not None:
                env.append(("MOE_CACHE_MAX_RAM_GB", f"{lim:.3f}"))
                notes.append(f"njae: memory: the plugin may use at most {lim:.1f} GB of the whole process (available RAM now minus the reserve kept for your programs; --max-ram GB sets it by hand)")
    cmd = [cli, "-m", a.model, "-ngl", str(a.ngl), "-ub", str(a.canvas), "-b", str(a.canvas), "-c", str(a.canvas), "-fa", "on", "-lm", "mmap",
           "-s", str(a.seed), "--temp", str(a.temp), "--diffusion-steps", str(a.steps),
           "--diffusion-algorithm", str(a.algorithm)] + (["--diffusion-eps", str(a.eps)] if a.eps else ["--diffusion-block-length", str(a.block)])
    if a.prompt is not None:
        cmd += ["-p", a.prompt]
    cmd += extra
    sched = ("timestep schedule eps " + str(a.eps)) if a.eps else ("blocks of " + str(a.block))
    notes.insert(0, f"njae: diffusion: canvas {a.canvas} tokens (-ub; prompt + answer must fit), {a.steps} steps, {sched}; each step is a prefill of the "
                    f"whole canvas, so every expert of every layer is read each step (the model is {size / 1e9:.1f} GB, memory it may use {avail / 1e9:.1f} GB)"
                    if size and avail else f"njae: diffusion: canvas {a.canvas} tokens, {a.steps} steps")
    notes.append("njae: " + ("running stock llama-diffusion-cli (the model fits in the memory it may use; --always-plugin to use the plugin anyway)" if stock and not a.stock
                                  else "--stock: running without the plugin, as asked" if stock else f"plugin loaded by {method}"))
    return cmd, env, notes, method


def diffusion(argv):
    ap = _mc.argparse.ArgumentParser(prog="njae diffusion", description="run llama-diffusion-cli (diffusion language models: LLaDA-MoE, RND1) with the expert-cache plugin")
    ap.add_argument("model"); ap.add_argument("-p", "--prompt"); ap.add_argument("--canvas", type=int, default=256, help="tokens per step (prompt + answer), default 256")
    ap.add_argument("--steps", type=int, default=64); ap.add_argument("--block", type=int, default=32, help="block length of the LLaDA schedule (default 32)")
    ap.add_argument("--eps", type=float, default=0.0, help="timestep schedule instead of blocks (RND1, Dream: 0.001)")
    ap.add_argument("--algorithm", type=int, default=4, help="0 origin, 1 entropy (RND1), 2 margin, 3 random, 4 confidence (default)")
    ap.add_argument("--temp", type=float, default=0.0); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ngl", type=int, default=0, help="GPU layers; default 0: experts stay on the CPU side (llama-diffusion-cli ignores --n-cpu-moe)")
    ap.add_argument("--ram", type=_mc.gb_arg); ap.add_argument("--max-ram", type=lambda v: "0" if v.strip() in ("0", "0.0") else _mc.gb_arg(v))
    ap.add_argument("--cli", default=_mc.default_diffusion_cli()); ap.add_argument("--load-method", default="auto", choices=["auto", "preload", "path"])
    ap.add_argument("--stock", action="store_true"); ap.add_argument("--always-plugin", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    extra = []
    if "--" in argv:
        i = argv.index("--"); argv, extra = argv[:i], argv[i + 1:]
    a, unknown = ap.parse_known_args(argv)
    if unknown:       # rule 8 (prefill-1 12-24): llama-diffusion-cli flags before -- get the hint, not argparse's bare error
        ap.error(_mc.unknown_args_message(unknown, usage="njae diffusion MODEL.gguf -p PROMPT [options]", tool="llama-diffusion-cli",
                                          own="options of this command such as --canvas, --steps, --ngl", options=ap._option_string_actions,
                                          tool_flags=_mc.binary_flags(a.cli) if any(str(x).startswith("-") for x in unknown) else None))
    if not os.path.isfile(a.model):
        raise SystemExit(f"usage: njae-diffusion MODEL.gguf -p PROMPT [options]  (model file not found: '{a.model}')")
    if a.stock and a.always_plugin:
        raise SystemExit("--stock runs without the plugin: it cannot go with --always-plugin")
    if a.canvas < 8 or a.block < 1 or a.steps < 1:
        raise SystemExit("--canvas, --block and --steps must be positive (canvas at least 8)")
    if a.max_ram:
        os.environ["MOE_CACHE_MAX_RAM_GB"] = a.max_ram
    stock, size, avail = _mc.decide(a.model, a.ram, plugin_wanted=a.always_plugin, stock_wanted=a.stock)
    lib = os.environ.get("MOE_CACHE_LIB") or _mc.pick_lib(a.cli)
    if not a.dry_run and not (os.path.isfile(a.cli) or _mc.shutil.which(a.cli)):
        raise SystemExit(f"njae: llama-diffusion-cli not found: {a.cli}. Pass --cli PATH or set LLAMA_DIFFUSION_CLI "
                         "(official llama.cpp Windows zips do not contain it: build the diffusion example, or use a Linux package that does)")
    if not stock and not a.dry_run:
        want, have = _mc.ls_api(a.cli), _mc.lib_api(lib)
        if want and have and want != have:
            _mc.say(f"njae: WARNING: {lib} is plugin build api{have} but {a.cli} needs build api{want}: the plugin will refuse to load; " + _mc.api_advice(want), err=True)
        if not os.path.isfile(lib):
            raise SystemExit(f"plugin not built: run ./build.sh first (looked for {lib})")
    cmd, env, notes, method = _mc.diffusion_plan(a, extra, a.cli, lib, stock, size, avail)
    for n in notes:
        _mc.say(n)
    if a.dry_run:
        shown = " ".join(f'"{c}"' if " " in c else c for c in cmd)
        _mc.say(("".join(f'$env:{k}="{v}"; ' for k, v in env) + "& " + shown) if _mc.WINDOWS else (("env " + " ".join(f"{k}={v}" for k, v in env) + " ") if env else "") + shown)
        return 0
    return _mc.run_plain_child(cmd, dict(os.environ, **dict(env)))


def pack_cmd(argv):
    """njae pack MODEL.gguf: write MODEL.njaepack (one block per expert; the plugin reads a missing expert with one large unbuffered read)."""
    _mc.path_first(os.path.join(_mc.HERE, "bin"))      # LAUNCHER-1906
    from moe_cache_pack import pack_main
    return pack_main(argv)


REPO_API = "https://api.github.com/repos/IbrahimSiddiqui007/moe-cache/releases?per_page=10"     # list: /latest skips pre-releases and drafts
LLAMA_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"     # newest bNNNNN build tag (the /latest one is an old v0.x tag)


def version_tuple(v):
    """'v0.3.2' / '0.3.2-beta' -> (0, 3, 2); unknown parts -> 0."""
    nums = re.findall(r"\d+", str(v).split("-")[0])
    return tuple(int(x) for x in nums[:4]) or (0,)


def update_advice(mine, latest_tag, ls_b, llama_tag):
    """Lines for `update --check` (pure, tested): is a newer njae out, and how far behind is this llama-server."""
    out = []
    if latest_tag:
        if _mc.version_tuple(latest_tag) > _mc.version_tuple(mine):
            out.append(f"njae {latest_tag.lstrip('v')} is out (you have {mine}): https://github.com/IbrahimSiddiqui007/moe-cache/releases/latest")
        elif _mc.version_tuple(latest_tag) == _mc.version_tuple(mine):
            out.append(f"njae {mine} is the newest release")
        else:
            out.append(f"njae {mine} is newer than the newest release ({latest_tag.lstrip('v')}): a development copy")
    else:
        out.append("njae: could not read the newest release (offline?)")
    m = re.fullmatch(r"b(\d+)", llama_tag or "")
    if ls_b and m:
        behind = int(m.group(1)) - ls_b
        out.append(f"llama.cpp: your llama-server is build {ls_b}, the newest release is {llama_tag}" +
                   (f" ({behind} builds newer; newer builds are supported: the plugin checks ggml's layout at start)" if behind > 0 else " (up to date)"))
    elif ls_b:
        out.append(f"llama.cpp: your llama-server is build {ls_b}; the newest release could not be read")
    return out


def update_cmd(argv):
    """njae update --check: tells whether a newer njae or llama.cpp release exists. Downloads and installs nothing; asks GitHub only now. --apply: bin/moe_cache_update.py."""
    ap = _mc.argparse.ArgumentParser(prog="njae update", description="check for a newer njae and llama.cpp release (nothing is downloaded or installed)")
    ap.add_argument("--check", action="store_true", help="the only mode: ask GitHub's release API once and print what is newer")
    ap.add_argument("--llama-server", default=_mc.default_llama_server())
    ap.add_argument("--apply", action="store_true", help="install the newest release with the release's own installer (only for a copy the installer put there; see bin/moe_cache_update.py)")
    ap.add_argument("--tag", help="with --apply: a release tag (vX.Y.Z) instead of the newest stable one")
    ap.add_argument("--yes", action="store_true", help="with --apply: do not ask")
    ap.add_argument("--allow-downgrade", action="store_true", help="with --apply: install a release older than the running one (refused without this)")
    ap.add_argument("--require-attestation", action="store_true", help="with --apply: refuse unless gh verified the build attestation (the strict mode; without it a missing gh does not stop the update: the sha256 of the installer script and of the package are checked, the build is not). Add it to unattended update --apply --yes runs")
    ap.add_argument("--yes-unverified", action="store_true", help="kept for old command lines: a check that could not run no longer needs it, it only changes the wording to a warning (--require-attestation is the strict mode); sha256 is always checked")
    ap.add_argument("--dry-run", action="store_true", help="with --apply: say what would happen, download nothing")
    a = ap.parse_args(argv)
    if a.apply:
        from moe_cache_update import apply as apply_update
        return apply_update(_mc.VERSION, _mc.HERE, tag=a.tag, yes=a.yes, dry=a.dry_run, allow_downgrade=a.allow_downgrade, unverified=a.yes_unverified, require_attestation=a.require_attestation)
    def tag(url):
        try:
            req = _mc.urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": f"moe-cache/{_mc.VERSION}"})
            with _mc.urllib.request.urlopen(req, timeout=10) as r:
                j = _mc.json.loads(r.read().decode())
            if isinstance(j, list):         # newest published release, pre-releases included; llama.cpp: its bNNNNN build tags
                j = next((x for x in j if not x.get("draft") and ("llama.cpp" not in url or re.fullmatch(r"b\d+", x.get("tag_name", "")))), {})
            return j.get("tag_name")
        except Exception:
            return None
    lsp = _mc.shutil.which(a.llama_server)
    for line in _mc.update_advice(_mc.VERSION, tag(_mc.REPO_API), _mc.ls_build(lsp) if lsp else None, tag(_mc.LLAMA_API)):
        _mc.say(line)
    note = _mc.ls_build_note(lsp) if lsp else ""
    if note:            # critic b0985538 L4: the advice above read this build number; say where it came from
        _mc.say(f"njae: your llama-server's build number{note}")
    _mc.say("nothing was downloaded or installed")
    return 0


def key_cmd(argv):
    """njae key: print the stable API key of agent / project servers (made on first use); the file is KEY_FILE."""
    ap = _mc.argparse.ArgumentParser(prog="njae key", description="print the API key that agent mode and --project servers use")
    ap.add_argument("--path", action="store_true", help="print where the key is stored instead of the key")
    a = ap.parse_args(argv)
    print(_mc.KEY_FILE if a.path else _mc.stored_key(create=True))
    return 0


def room_cmd(argv):
    """njae room [--reset]: what this PC has learned about the GPU's real room (planner/real_room.py): the planning ceiling after the card paged and the stored load measurements."""
    ap = _mc.argparse.ArgumentParser(prog="njae room", description="show (or with --reset forget) what njae learned about this GPU's real memory room; NJAE_LEARN_ROOM=0 turns the learning off")
    ap.add_argument("--reset", action="store_true", help="delete the learned ceilings and the stored load measurements")
    a = ap.parse_args(argv)
    _mc.path_first(os.path.join(_mc.HERE, "planner"))      # LAUNCHER-1906
    import real_room as rr
    if a.reset:
        print(f"forgot {rr.reset_learned(_mc.CACHE_DIR)} file(s) in {_mc.CACHE_DIR}")
        return 0
    print("learning is OFF (opt-in: NJAE_REAL_ROOM=1 turns it on; NJAE_LEARN_ROOM=0 turns it off again)" if not rr.enabled() else "learning is on (opt-in NJAE_REAL_ROOM=1; NJAE_LEARN_ROOM=0 turns it off)")
    print("\n".join(rr.learned_text(_mc.CACHE_DIR)))
    try:
        lines = rr.now_text()           # LAUNCHER-1725: the DXGI budget beside the counters' room (Windows only)
    except Exception:
        lines = []
    if lines:
        print("\n".join(lines))
    return 0
