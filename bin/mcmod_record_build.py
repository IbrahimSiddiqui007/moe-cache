# mcmod_record_build: part of bin/moe_cache_record.py (env lines, sampler, hashes, record assembly, report text, schema check, monitor and assemble commands, main; CLEANUP-1709 P1), run into its globals
def env_from_lines(lines, start=None, end=None, launch=None):
    """The block from the lines of a chain .gtm.jsonl (text lines). start / end: 'YYYY-MM-DDTHH:MM:SS' bounds of one run (inclusive); None = all lines.
    launch (default: start): our server's launch time; the idle shared figure is the last line BEFORE it (TOOLS-2041, critic 45ee6d86 1a). Neither launch nor start given = no idle figure."""
    tr = EnvTrack()
    launch = launch or start
    if launch:
        for ln in lines:
            try:
                d = json.loads(ln)
            except ValueError:
                continue
            if str(d.get("t") or "") < launch and isinstance(d.get("gputaskman"), dict) and isinstance(d["gputaskman"].get("shared_used"), (int, float)):
                tr.set_idle(round(d["gputaskman"]["shared_used"] / GIB, 2))
    for ln in lines:
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        t = str(d.get("t") or "")
        if (start and t < start) or (end and t > end):
            continue
        tr.add(snapshot_from_gtm_line(d))
    return tr.block()


def env_line(env, label="working desktop", server="njae"):
    """One compact line for a published number, or None when the block is missing:
    'working desktop (at peak): 31 GB RAM, njae 9.0 GB, other programs 8.4 GB (Claude 0.8, Dia 0.4...), GPU: njae 10.9 GB, desktop 1.8 GB'."""
    if not isinstance(env, dict) or not isinstance(env.get("ram_total_gb"), (int, float)):
        return None
    f = lambda x: f"{x:.1f} GB" if isinstance(x, (int, float)) else NR
    parts = [f"{env['ram_total_gb']:.0f} GB RAM"]
    tag = " (all llama-server processes)" if env.get("server_pids_basis") == "all llama-server processes" else ""     # TOOLS-2041 critic 004a60b9 a
    if isinstance(env.get("ram_moe_cache_gb"), (int, float)):
        parts.append(f"{server}{tag} {f(env['ram_moe_cache_gb'])}")
    if isinstance(env.get("ram_rest_of_system_gb"), (int, float)):
        t = env.get("top_programs")
        names = ""
        if isinstance(t, list) and t:
            shown = ", ".join(f"{n} {v:.1f}" if isinstance(v, (int, float)) else f"{n}" for n, v in t[:3])
            names = f" ({shown}{'...' if len(t) > 3 or env['ram_rest_of_system_gb'] > sum(v for _, v in t[:3] if isinstance(v, (int, float))) + 0.05 else ''})"
        parts.append(f"other programs {f(env['ram_rest_of_system_gb'])}{names}")
    v = env.get("vram_per_process")
    if isinstance(v, list) and v:
        mc = next((x for x in v if x[0] == "moe-cache"), None)
        rest = sum(x[1] for x in v if x[0] != "moe-cache" and isinstance(x[1], (int, float)))
        g = []
        if mc and isinstance(mc[1], (int, float)):
            sp, scope = env.get("gpu_shared_over_gb"), env.get("gpu_shared_over_scope")      # TOOLS-2041: the line says whose memory the figure is; never "spilled"
            shr = mc[2] if len(mc) > 2 and isinstance(mc[2], (int, float)) and mc[2] >= 0.05 else None
            num = isinstance(sp, (int, float)) and sp >= 0.05
            g.append(f"{server}{tag} {f(mc[1])}" + (f" ({sp:.1f} GB own shared GPU memory, includes pinned buffers)" if num and scope == "own" else
                                               f" ({sp:.1f} GB card-wide shared above idle, other programs included)" if num and scope == "card" else
                                               f" ({shr:.1f} GB shared, no idle figure)" if shr is not None and not isinstance(sp, (int, float)) else ""))
        if len(v) > (1 if mc else 0):
            g.append(f"desktop {f(rest)}")
        if g:
            parts.append("GPU: " + ", ".join(g))
    return f"{label} (at peak): " + ", ".join(parts)


def env_of(rec, arm=None):
    """(block, number of runs that have one) for an arm of a record: the run with the most RAM in use at its peak, because a number is only as clean as its worst run."""
    best, n = None, 0
    for r in rec.get("runs", []):
        e = r.get("environment")
        if (arm is None or r.get("arm") == arm) and r.get("ok", True) and isinstance(e, dict):
            n += 1
            if best is None or (e.get("ram_used_total_gb") or 0) > (best.get("ram_used_total_gb") or 0):
                best = e
    return best, n


def env_line_for(rec, arm=None):
    """The line for one arm: the stock arm's server is plain llama-server, so the line says that instead of 'njae'."""
    e, n = env_of(rec, arm)
    op = str((rec.get("conditions") or {}).get("other_programs", "")) if isinstance(rec, dict) else ""
    label = "desktop with apps closed" if op.lower().startswith("clean: yes") else "working desktop"      # the harness's clean check said no other programs: the line must not say "working desktop"
    line = env_line(e, label=label, server="stock llama-server" if str(arm or "").lower().startswith("stock") else "njae")
    return line + (f" [the busiest of {n} runs]" if line and n > 1 else "") if line else None


# ---------------------------------------------------------------- Sampler

class Sampler(threading.Thread):
    """Polls a process tree while a run goes on. Peaks: process RAM (working set / RSS, which includes the mapped model file) and private RAM (anonymous
    memory / private bytes), the lowest free system RAM, VRAM (process share when the OS tells it, else the whole card), CPU % of all logical CPUs as
    an average over the run and as the highest interval, for the process tree and for the whole system. stop() returns the metrics dict."""

    def __init__(self, pid, pr=None, interval=0.5, vram_interval=2.0, log_lines=None, env_every=ENV_EVERY_S, gtm=None):
        super().__init__(daemon=True)
        self.pid, self.pr, self.interval, self.vram_interval = pid, pr or probe(), interval, vram_interval
        self.log_lines = log_lines if log_lines is not None else []
        self._stop_ev = threading.Event()
        self.rss_peak = self.priv_peak = 0
        self.free_min = None
        self.vram_proc_peak = self.vram_sys_peak = None
        self.vram_source = None
        self.proc_cpu, self.sys_cpu = [], []
        self.samples = 0
        self.t0 = self.t1 = None
        self.cpu_total_s = None
        self.vram_before = None
        self.env_every = env_every                       # BENCH-1150: the environment block (RAM and VRAM of the whole machine) at start, peak and end; None = off
        self.gtm = gtm if gtm is not None else (find_gtm() if env_every else None)
        self.env = EnvTrack()

    def _env_loop(self):
        # its own thread too: a gputaskman call (or the typeperf fallback) takes 0.1-2 s
        while not self._stop_ev.is_set():
            self.env_sample()
            self._stop_ev.wait(self.env_every)

    def env_sample(self):
        try:
            self.env.add(env_snapshot(self.pr, set(self.pr.tree(self.pid)), read_gtm(self.gtm) if self.gtm else None, time.time() - (self.t0 or time.time())))
        except Exception:
            pass                                          # a failed read leaves a gap, never ends the run

    def _vram_loop(self):
        # its own thread: on Windows a typeperf call takes 1-2 s and stalled the RAM and CPU samples (one sample in 2 s on the CI runner, 2026-11-03)
        while not self._stop_ev.is_set():
            try:
                self.sample_vram(set(self.pr.tree(self.pid)))
            except Exception:
                pass
            self._stop_ev.wait(self.vram_interval)

    def run(self):
        box = [None]                                    # (time, proc cpu s, sys busy s, sys total s) of the previous sample
        self.t0 = time.time()
        vt = threading.Thread(target=self._vram_loop, daemon=True)
        vt.start()
        et = threading.Thread(target=self._env_loop, daemon=True) if self.env_every else None
        if et:
            et.start()
        while not self._stop_ev.is_set():
            try:
                self.sample_once(box, False)
            except Exception:                           # one unreadable sample must not end the sampling (a process may exit between two reads)
                pass
            self._stop_ev.wait(self.interval)
        vt.join(timeout=25)
        if et:
            et.join(timeout=25)
            self.env_sample()                              # the END sample, after the run's last request
        self.t1 = time.time()

    def sample_once(self, last_box, do_vram=True):
        pr = self.pr
        now = time.time()
        pids = pr.tree(self.pid)
        p = pr.proc(pids)
        if p:
            self.samples += 1
            self.rss_peak = max(self.rss_peak, p["rss"], p.get("hwm") or 0)
            self.priv_peak = max(self.priv_peak, p["private"])
        av = pr.mem()["available"]
        if av is not None:
            self.free_min = av if self.free_min is None else min(self.free_min, av)
        s = pr.sys_cpu()
        last = last_box[0]
        if last and p and s:
            dt = now - last[0]
            if dt > 0:
                self.proc_cpu.append(max(0.0, 100.0 * (p["cpu_s"] - last[1]) / dt / pr.ncpu))
                db = s[1] - last[3]
                if db > 0:
                    self.sys_cpu.append(max(0.0, min(100.0, 100.0 * (s[0] - last[2]) / db)))
        if p:
            self.cpu_total_s = p["cpu_s"]
        if p and s:
            last_box[0] = (now, p["cpu_s"], s[0], s[1])
        elif s:
            last_box[0] = (now, 0.0, s[0], s[1])
        if do_vram:
            self.sample_vram(set(pids))

    def sample_vram(self, pids):
        sysv, procv, src = self.pr.vram(pids)
        if sysv is not None:
            self.vram_sys_peak = max(self.vram_sys_peak or 0, sysv)
            self.vram_source = src
        if procv is not None:
            self.vram_proc_peak = max(self.vram_proc_peak or 0, procv)

    def stop(self):
        self._stop_ev.set()
        self.join(timeout=60 if self.env_every else 30)       # the end snapshot comes after the loops end: a slow gputaskman must not cut it off
        return self.result()

    def result(self):
        avg = lambda xs: round_half_up(sum(xs) / len(xs), 1) if xs else NR
        top = lambda xs: round(max(xs), 1) if xs else NR
        have_proc = self.vram_proc_peak is not None
        vram = self.vram_proc_peak if have_proc else self.vram_sys_peak
        src = (self.vram_source + (" (this server)" if have_proc else " (whole card, includes other programs)")) if self.vram_source and vram is not None else None
        if vram is None:
            lg = parse_llama_log(self.log_lines).get("vram_from_log_mib")
            vram, src = lg, ("llama-server log buffer sizes (model + KV + compute; not a measured peak)" if lg is not None else None)
        return {"vram_used_peak_mib": rnd(vram, 0), "vram_source": nr(src), "vram_system_peak_mib": rnd(self.vram_sys_peak, 0),
                "process_ram_peak_mib": rnd(self.rss_peak / MiB if self.samples else None, 0),
                "process_private_peak_mib": rnd(self.priv_peak / MiB if self.samples else None, 0),
                "system_ram_free_min_mib": rnd(self.free_min / MiB if self.free_min is not None else None, 0),
                "cpu_avg_pct": avg(self.proc_cpu), "cpu_peak_pct": top(self.proc_cpu), "system_cpu_avg_pct": avg(self.sys_cpu), "system_cpu_peak_pct": top(self.sys_cpu),
                "samples": self.samples, **({"environment": self.env.block()} if self.env.n else {})}


# ---------------------------------------------------------------- the record

def sha256_head(path, n=16 * MiB):
    """sha256 of the first n bytes (a model file is tens of GB: the prefix plus the size identifies it; --hash-model hashes the whole file)."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            h.update(f.read(n))
        return h.hexdigest()
    except OSError:
        return None


def sha256_file(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8 * MiB), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def git_commit(root):
    """Short commit of the checkout at `root`; in an unpacked kit (no .git) the kit's REVISION file, else the 'built from commit XXXX' line of README_WINDOWS.txt."""
    # Git otherwise walks into an unrelated checkout enclosing an unpacked kit.
    out = ""
    if os.path.exists(os.path.join(root, ".git")):
        out = RUN(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], timeout=10).strip()
    if out:
        return out
    for rel, rx in (("REVISION", r"^\s*([0-9a-f]{7,40})\s*$"), ("README_WINDOWS.txt", r"built from commit ([0-9a-f]{7,40})")):
        m = re.search(rx, READ(os.path.join(root, rel)) or "", re.M)
        if m:
            return m.group(1)
    return None


def llama_build(version_line):
    """(build number, commit) from `llama-server --version` text: 'version: 0.8.0-dev (build 12064, commit 51fe42c5d)' (b12000 and later) or the old
    'version: 11966 (ff0d396e3)'."""
    m = re.search(r"\(build\s+(\d+),\s*commit\s+([0-9a-f]{6,})\)", version_line or "") or re.search(r"version:\s*(\d+)\s*\(([0-9a-f]{6,})\)", version_line or "")
    return (int(m.group(1)), m.group(2)) if m else (None, None)


def collect_environment(model=None, llama_server=None, listing=None, version_line=None, backend=None, pr=None, lib=None, hash_model=False, model_url=None, root=None,
                        version=None, identity=None, device=None):
    """Hardware, Software and Model sections for this machine. `listing` / `version_line` / `backend` are llama-server's `--list-devices` and `--version` text and
    the backend name (bench-report already has them); when they are None and llama_server is given they are read here."""
    pr = pr or probe()
    root = root or os.path.abspath(os.path.join(HERE, ".."))
    if llama_server and listing is None:
        listing = RUN([llama_server, "--list-devices"], timeout=60) + ""
    if llama_server and version_line is None:
        out = RUN([llama_server, "--version"], timeout=60, both=True)
        version_line = next((l for l in out.splitlines() if "version" in l), "")
    hw = pr.hardware(model)
    hw.update(pr.gpu(listing, device))
    if version is None:
        m = re.search(r'^VERSION\s*=\s*"([^"]+)"', READ(os.path.join(HERE, "moe_cache.py")), re.M)
        version = m.group(1) if m else None
    if lib is None:
        for pat in (os.path.join(HERE, "build", "libggml-moe-cache.so"), os.path.join(HERE, "build", "win", "ggml-moe-cache.dll"),
                    os.path.join(HERE, "ggml-moe-cache*.dll"), os.path.join(HERE, "..", "ggml-moe-cache*.dll"), os.path.join(HERE, "build-*", "libggml-moe-cache.so")):
            hit = [p for p in GLOB(pat) if os.path.isfile(p)]
            if hit:
                lib = max(hit, key=os.path.getmtime)
                break
    lib_hash = sha256_file(lib) if lib else None
    build, commit = llama_build(version_line)
    sw = {"moe_cache_version": nr(version), "moe_cache_commit": nr(git_commit(root)), "plugin_file": os.path.basename(lib) if lib else NR,
          "plugin_sha256_prefix": lib_hash[:12] if lib_hash else NR, "llama_build": nr(build), "llama_commit": nr(commit),
          "llama_backend": nr(backend), "python": platform.python_version()}
    md = {"file": NR, "quant": NR, "size_gb": NR, "sha256_head16MiB": NR, "sha256_full": NR, "source_url": nr(model_url)}
    if model and os.path.isfile(model):
        parts = [model]
        try:
            planner_path()
            from gguf_plan import shards_found      # the one place that lists the parts of a split model (LAUNCHER-1984); a record shows the parts that are there
            parts = shards_found(model) or parts
        except Exception:
            pass
        head = sha256_head(model)
        md.update(file=os.path.basename(model), size_gb=round(sum(os.path.getsize(p) for p in parts) / 1e9, 2), sha256_head16MiB=nr(head and head[:16]),
                  quant=nr(identity.get("quant") if identity else _file_quant(model)))
        if hash_model:
            full = sha256_file(model)
            md["sha256_full"] = nr(full and full[:16])
        else:      # TOOLS-1642 item 13: said, not left as a gap that looks like a failure (a full hash reads the whole file: minutes for a big model)
            md["sha256_full"] = HEAD_ONLY
    return {"hardware": hw, "software": sw, "model": md}


HEAD_ONLY = "not computed (head 16 MiB hash only; bench-record --hash-model hashes the whole file)"


def _file_quant(model):
    """The quant of a GGUF: its general.file_type name, else the type holding most of the expert bytes (Q2_0 files carry no file_type name). None if unreadable."""
    try:
        path_first(HERE)      # LAUNCHER-1906
        import moe_cache_model as mm
        m = mm.identity(model)
        return m.file_quant or m.expert_quant or None
    except Exception:
        return None


_GGUF_ERR = [""]


def _gguf_layers(model):
    """Block count (n_layer) from the GGUF header of `model`, or None where the file is not here / not readable (the PC that ran the server has it)."""
    try:
        path_first(HERE)      # LAUNCHER-1906
        import moe_cache_model as mm
        _GGUF_ERR[0] = ""
        return mm.identity(model).n_layers or None
    except Exception as ex:      # critic 13f7421e L2: say why (an ImportError must not look like "model file not here")
        _GGUF_ERR[0] = "%s: %s" % (type(ex).__name__, str(ex)[:120])
        return None


KV_DEFAULT = "f16 (llama.cpp default: no -ctk/-ctv on the command line)"


def settings_from(cmdline, env=None, log_lines=None, extra=None, model=None):
    """The Settings section: the full launcher command line, every NJAE_* / GGML_* / LLAMA_* variable (from `env` and from an 'env A=1 ...' prefix of the
    line), ctx / ub / b / n-cpu-moe / GPU expert layers / KV type / flags, the server log's layer counts. Every value comes from a fact: the command line, the
    server log (stderr and stdout lines together), or the model's own GGUF header (`model`, default: the -m path of the command line). `fact_sources` says which.
    A value none of them gives stays "not recorded"."""
    cmdline = cmdline or ""
    p = parse_cmdline(cmdline)
    lg = parse_llama_log(log_lines or [])
    envs = {k: v for k, v in sorted((env or os.environ).items()) if re.match(r"(MOE_CACHE|GGML|LLAMA)_", k) and k != "LLAMA_API_KEY"}
    envs.update(env_in_line(cmdline))
    src = {}
    plugin_n_layer = False
    n_layer = lg["n_layer"]
    if n_layer:
        src["n_layer"] = "server log (n_layer)"
    elif lg["offload_total"]:
        n_layer, src["n_layer"] = lg["offload_total"] - 1, "server log (offloaded layers - 1)"
    else:
        mp = model or p["model"]
        n_layer = _gguf_layers(mp) if mp and os.path.isfile(mp) else None
        if n_layer:
            src["n_layer"] = "GGUF header block_count of " + os.path.basename(mp)
        elif lg["plugin_layers"]:      # TOOLS-1683: last resort only: the plugin's 'layers x experts' can be the CACHED layers (16 where the header says 40), so the header comes first
            n_layer, src["n_layer"] = lg["plugin_layers"], "plugin log line (layers x experts; may be the cached layers, not n_layer)" + (" [GGUF header not read: %s]" % _GGUF_ERR[0] if mp and os.path.isfile(mp) and _GGUF_ERR[0] else "")
            plugin_n_layer = True
    n_cpu_moe = p["n_cpu_moe"]
    if n_cpu_moe is None and lg["plugin_cpu_expert_layers"] is not None:
        n_cpu_moe, src["n_cpu_moe"] = lg["plugin_cpu_expert_layers"], "plugin log line (experts of N layers stay on the CPU)"
    if p["ot_cpu_layers"]:        # TOOLS-1642 14.2: the experts an -ot pattern puts on the CPU count too (the record said 24 GPU layers while 20 were on the CPU)
        base = n_cpu_moe if isinstance(n_cpu_moe, int) else 0
        n_cpu_moe = len(set(range(base)) | set(p["ot_cpu_layers"]))
        src["n_cpu_moe"] = "--n-cpu-moe and the -ot patterns of the command line (layers whose experts stay on the CPU)"
    gpu_exp = NR
    if isinstance(n_cpu_moe, int) and n_layer:
        gpu_exp = max(0, n_layer - n_cpu_moe) if not p["all_experts_on_cpu"] else 0
        src["gpu_expert_layers"] = "n_layer - n_cpu_moe" + (" (n_layer is from the plugin log line and may be the cached layers: this number may be wrong)" if plugin_n_layer else "")      # critic 13f7421e L1
    kv_k, kv_v = p["kv_k"], p["kv_v"]
    if cmdline.strip():                      # a real command line without -ctk / -ctv runs the environment's type (LLAMA_ARG_CACHE_TYPE_K / _V), else llama.cpp's default
        for key, n in (("kv_type_k", "LLAMA_ARG_CACHE_TYPE_K"), ("kv_type_v", "LLAMA_ARG_CACHE_TYPE_V")):
            if (kv_k if key == "kv_type_k" else kv_v) is not None:
                continue
            if envs.get(n):                  # DeepSeek e4692071 note 4: the record said f16 for a q4_0 run set by the environment
                val, src[key] = f"{envs[n]} (from the environment: {n})", f"environment variable {n} (not on the command line)"
            else:
                val, src[key] = KV_DEFAULT, "llama.cpp default (not on the command line)"
            if key == "kv_type_k":
                kv_k = val
            else:
                kv_v = val
    threads = p["threads"]
    if threads is None and lg["threads"]:
        threads, src["threads"] = lg["threads"], "server log (llama threadpool init, n_threads)"
    s = {"command_line": nr(cmdline), "environment": envs or {}, "ctx": nr(p["ctx"]), "ubatch": nr(p["ub"]), "batch": nr(p["b"]), "n_cpu_moe": nr(n_cpu_moe),
         "n_layer": nr(n_layer), "gpu_expert_layers": gpu_exp, "ngl": nr(p["ngl"]), "kv_type_k": nr(kv_k), "kv_type_v": nr(kv_v),
         "flash_attn": nr(p["flash_attn"]), "mtp": "yes" if p["mtp"] else "no", "fast_flag": "yes" if "--fast" in cmdline else "no", "threads": nr(threads)}
    if src:
        s["fact_sources"] = src
    s.update(extra or {})
    return s


def run_entry(arm, index, r, mon=None):
    """One run's Metrics: `r` is what a harness measured (bench-report's run_one keys or the schema's own names), `mon` the Sampler's result."""
    g = lambda *ks: next((r[k] for k in ks if r.get(k) is not None), None)
    e = {"arm": arm, "index": index, "ok": not r.get("error"),
         "prompt_tps": rnd(g("prompt_tps", "prefill"), 2), "decode_tps": rnd(g("decode_tps", "decode"), 2), "ttft_s": rnd(g("ttft_s"), 2),
         "wall_s": rnd(g("wall_s"), 1), "load_s": rnd(g("load_s"), 1), "prompt_tokens": nr(g("prompt_tokens")), "cache_hit_pct": rnd(g("cache_hit_pct", "hit_rate"), 1),
         "disk_read_gb": rnd(g("disk_read_gb"), 2), "logical_expert_gb": rnd(g("logical_expert_gb", "gb_read"), 2), "gpu_blocks": nr(g("gpu_blocks")), "error": r.get("error") or ""}
    for k in ("vram_used_peak_mib", "vram_source", "vram_system_peak_mib", "process_ram_peak_mib", "process_private_peak_mib", "system_ram_free_min_mib",
              "cpu_avg_pct", "cpu_peak_pct", "system_cpu_avg_pct", "system_cpu_peak_pct"):
        e[k] = (mon or r).get(k, NR) if (mon or r).get(k) is not None else NR
    env = (mon or r).get("environment")
    if isinstance(env, dict):
        e["environment"] = env                              # BENCH-1150: optional, additive (schema 1 stays valid)
    t = r.get("text")
    e["text_sha256"] = sha256_text(t)[:16] if isinstance(t, str) and t else nr(r.get("text_sha256"))
    return e


def summarize_runs(runs):
    """Mean per arm of the numeric metrics (runs that failed are left out)."""
    out = {}
    for arm in sorted({r["arm"] for r in runs}):
        rs = [r for r in runs if r["arm"] == arm and r["ok"]]
        d = {"runs": len(rs)}
        for k in ("prompt_tps", "decode_tps", "ttft_s", "vram_used_peak_mib", "process_ram_peak_mib", "system_ram_free_min_mib", "cpu_avg_pct", "cache_hit_pct"):
            xs = [r[k] for r in rs if isinstance(r[k], (int, float))]
            d[k] = round_half_up(sum(xs) / len(xs), 2) if xs else NR
        d["cpu_peak_pct"] = max([r["cpu_peak_pct"] for r in rs if isinstance(r["cpu_peak_pct"], (int, float))], default=NR)
        out[arm] = d
    return out


def outputs_from(runs, baseline_arm="stock"):
    """Text hash per arm, and whether every other arm's text is identical to the baseline's ('yes' / 'no' / 'not checked' / 'not recorded').
    A run that has no text hash (failed, or its answer text was not kept) makes the WHOLE set 'not recorded' (R22, critic 4082b866 F1: it used to be dropped, so a partial
    A B B A set could read 'yes'); the runs are listed under runs_without_text_hash and one line is printed."""
    per, missing = {}, []
    for i, r in enumerate(runs):
        if r["ok"] and r["text_sha256"] != NR:
            per.setdefault(r["arm"], set()).add(r["text_sha256"])
        else:
            missing.append(f"{r['arm']}#{i + 1}")
    ident = "not checked"
    if baseline_arm in per and len(per) > 1:
        ident = "yes" if all(v == per[baseline_arm] and len(v) == 1 for v in per.values()) else "no"
    out = {"text_sha256_by_arm": {a: sorted(v) for a, v in per.items()} or NR, "identical_to_baseline": ident, "baseline_arm": baseline_arm}
    if missing:
        out["runs_without_text_hash"] = missing
        if len({r["arm"] for r in runs}) > 1:
            out["identical_to_baseline"] = "not recorded"
        print(f"njae record: run(s) {', '.join(missing)} are failed or have no answer-text hash"
              + ("; identical_to_baseline is 'not recorded' (the set cannot be compared)" if out["identical_to_baseline"] == "not recorded" else ""), file=sys.stderr)
    return out


def assemble(env, settings, conditions, protocol, runs, reproduce=None, notes=None, now=None):
    benv = env_of({"runs": runs})[0]
    if benv and isinstance(conditions, dict):
        conditions = {**conditions, "environment": benv}   # the busiest run's block: what the number's "other programs" line is built from
    rec = {"record_schema": RECORD_SCHEMA, "created_utc": (now or datetime.datetime.now(datetime.timezone.utc)).strftime("%Y-%m-%d %H:%M"),
           "hardware": env["hardware"], "software": env["software"], "model": env["model"], "settings": settings, "conditions": conditions, "protocol": protocol,
           "runs": runs, "summary": summarize_runs(runs), "outputs": outputs_from(runs), "reproduce": reproduce or {}, "notes": notes or []}
    return rec


def conditions_now(pr=None, cold=None, baseline=None, other_programs=None, temps=True):
    """Conditions at the start: uptime, available RAM and VRAM in use, CPU busy over one second, temperatures. cold: True / False / None; baseline / other_programs: text the
    person or harness gives (a baseline guard result like 'PASS 49.4 tok/s')."""
    pr = pr or probe()
    c0 = pr.sys_cpu(); time.sleep(1.0); c1 = pr.sys_cpu()
    busy = round(100 * (c1[0] - c0[0]) / (c1[1] - c0[1]), 1) if c0 and c1 and c1[1] > c0[1] else NR
    up = pr.uptime_s()
    av = pr.mem()["available"]
    vsys, _, _ = pr.vram(set())
    t = pr.temperatures() if temps else {}
    return {"uptime_h": rnd(up / 3600 if up else None, 1), "baseline_check": nr(baseline), "other_programs": nr(other_programs),
            "system_cpu_busy_before_pct": busy, "system_ram_free_before_mib": rnd(av / MiB if av else None, 0), "vram_in_use_before_mib": rnd(vsys, 0),
            "file_cache": {True: "cold", False: "warm"}.get(cold, NR), "cpu_temp_c": t.get("cpu_c", NR), "gpu_temp_c": t.get("gpu_c", NR)}


# ---------------------------------------------------------------- renderers

def _gib(mib):
    return f"{mib / 1024:.1f} GiB" if isinstance(mib, (int, float)) else NR


def details_lines(rec, section=None, date=None, arm="moe-cache"):
    """The benchmark card's four detail lines (docs/results/benchmark-card.html, per-row `d`), from the record."""
    s, sw, p, c = rec["settings"], rec["software"], rec["protocol"], rec["conditions"]
    runs = [r for r in rec["runs"] if r["arm"] == arm and r["ok"]] or [r for r in rec["runs"] if r["ok"]]
    pick = lambda k: max([r[k] for r in runs if isinstance(r.get(k), (int, float))], default=NR)
    avg = lambda k: (lambda xs: round_half_up(sum(xs) / len(xs), 1) if xs else NR)([r[k] for r in runs if isinstance(r.get(k), (int, float))])
    n_runs = max([sum(1 for r in rec["runs"] if r["arm"] == a) for a in {r["arm"] for r in rec["runs"]}] or [0])
    pct = lambda x: f"{x} %" if isinstance(x, (int, float)) else NR
    plen = p.get("prompt_tokens", NR)
    d = rec["created_utc"][5:10]
    return [f"GPU expert layers: {s['gpu_expert_layers']} (n-cpu-moe {s['n_cpu_moe']}) · -ub {s['ubatch']}",
            f"ctx {s['ctx']} · prompt {plen} tokens · {n_runs} runs each, order {p.get('order', NR)} · {c['file_cache']} file cache",
            f"VRAM peak {_gib(pick('vram_used_peak_mib'))} · process RAM peak {_gib(pick('process_ram_peak_mib'))} (system available min {_gib(pick('system_ram_free_min_mib'))}) · "
            f"CPU {pct(avg('cpu_avg_pct'))} avg, {pct(pick('cpu_peak_pct'))} peak",
            f"launcher {sw['moe_cache_commit']}, DLL {sw['plugin_sha256_prefix'][:7] if sw['plugin_sha256_prefix'] != NR else NR} · llama.cpp {sw['llama_build']} "
            f"({sw['llama_commit']}, {sw['llama_backend']}) · {date or d}" + (f" · §{section}" if section else "")] + \
           ([env_line_for(rec, arm) or env_line_for(rec)] if env_line_for(rec, arm) or env_line_for(rec) else [])


def card_row(rec):
    """One markdown table row for a RESULTS section: model, arms' decode and prompt tok/s, ratio, identity."""
    m, sm = rec["model"], rec["summary"]
    arms = sorted(sm)
    cells = [f"{a}: {sm[a]['decode_tps']} / {sm[a]['prompt_tps']}" for a in arms]
    ratio = NR
    if "stock" in sm and "moe-cache" in sm and all(isinstance(sm[a]["decode_tps"], (int, float)) for a in ("stock", "moe-cache")) and sm["stock"]["decode_tps"]:
        ratio = f"{sm['moe-cache']['decode_tps'] / sm['stock']['decode_tps']:.2f}x"
    return f"| {m['file']} ({m['size_gb']} GB) | " + " | ".join(cells) + f" | {ratio} | {rec['outputs']['identical_to_baseline']} |"


RESULTS_TEMPLATE = """## Result N. TITLE

| Date | Machine | Model + quant | Kit / commit | llama.cpp build | Settings | Clean |
|---|---|---|---|---|---|---|
| {date} | {machine_short} | {model_short} | {kit} | {build} | {settings_short} | {clean} |

{machine}. Model: {model}. Order {order}, {runs} runs per arm, first / second shown. Baseline check: {baseline}. Up {uptime} h.

| Case | {arms} |
|---|---|
{rows}

Details (the benchmark card's lines): {details}

Settings: `{cmd}`. Environment: {env}.
Conditions: {cond}. Text identical to baseline: {ident}. Record: {record_file}.
{envline}"""


def results_section(rec, title="TITLE", number="N", record_file="records/NAME.json"):
    h, c, s, pr = rec["hardware"], rec["conditions"], rec["settings"], rec["protocol"]
    arms = sorted(rec["summary"])
    rows = "\n".join(f"| {a} | decode " + " / ".join(str(r["decode_tps"]) for r in rec["runs"] if r["arm"] == a) + "; prompt " +
                     " / ".join(str(r["prompt_tps"]) for r in rec["runs"] if r["arm"] == a) + " |" for a in arms)
    machine = f"{h['os']}, {h['cpu_model']}, {h['gpu_model']} {_gib(h['vram_mib'])}, {h['ram_gib']} GB {h['ram_type']}, model on {h['storage']['drive']} ({h['storage']['model']}, {h['storage']['interface']})"
    sw, st, md = rec["software"], rec["settings"], rec["model"]
    txt = RESULTS_TEMPLATE.format(date=str(rec["created_utc"])[:10], machine_short=f"{h['os']}, {h['cpu_model']}, {h['gpu_model']}".replace("|", "/"),
                                  model_short=f"{md['file']} ({md['quant']})", kit=f"{sw['moe_cache_version']} ({sw['moe_cache_commit']})",
                                  build=f"{sw['llama_build']} ({sw['llama_commit']})", settings_short=f"ctx {st['ctx']}, ub {st['ubatch']}, {pr.get('prompt_tokens', NR)}-token prompt",
                                  clean=f"other programs: {c['other_programs']}; baseline: {c['baseline_check']}", machine=machine, model=f"{rec['model']['file']} ({rec['model']['quant']}, {rec['model']['size_gb']} GB)", order=pr.get("order", NR),
                                  runs=pr.get("runs_per_arm", NR), baseline=c["baseline_check"], uptime=c["uptime_h"], arms="results", rows=rows,
                                  details=" | ".join(details_lines(rec)), cmd=s["command_line"], env=json.dumps(s["environment"]) if s["environment"] else "none",
                                  cond=f"other programs {c['other_programs']}, file cache {c['file_cache']}, CPU temp {c['cpu_temp_c']}, GPU temp {c['gpu_temp_c']}",
                                  ident=rec["outputs"]["identical_to_baseline"], record_file=record_file,
                                  envline=(lambda l: f"Environment: {l}.\n" if l else "")(env_line_for(rec)))
    return txt.replace("## Result N.", f"## Result {number}.").replace("TITLE", title, 1)


def issue_body(rec):
    """What a person pastes into the benchmark issue: the card lines, then the whole record in a collapsed block."""
    return "\n".join(["### Details", ""] + ["- " + l for l in details_lines(rec)] + ["", card_row(rec), "", "<details><summary>Record (JSON)</summary>", "", "```json",
                                                                                        json.dumps(rec, indent=1, ensure_ascii=False), "```", "", "</details>"]) + "\n"


# ---------------------------------------------------------------- validation (a small JSON-Schema subset: type, enum, const, required, properties, items, anyOf, $ref)

def load_schema(path=None):
    """The schema file (docs/reference/bench-record.schema.json), or None when this install has no docs folder."""
    try:
        with open(path or SCHEMA_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def validate(value, schema, root=None, path="$"):
    """List of error strings (empty = valid)."""
    root = root or schema
    if "$ref" in schema:
        node = root
        for part in schema["$ref"].lstrip("#/").split("/"):
            node = node[part]
        return validate(value, node, root, path)
    errs = []
    if "anyOf" in schema:
        if not any(not validate(value, s, root, path) for s in schema["anyOf"]):
            return [f"{path}: {json.dumps(value)[:60]} matches none of the allowed forms"]
        return []
    if "const" in schema and value != schema["const"]:
        return [f"{path}: expected {schema['const']!r}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{path}: {value!r} is not one of {schema['enum']}"]
    t = schema.get("type")
    if t:
        ok = {"string": isinstance(value, str), "number": isinstance(value, (int, float)) and not isinstance(value, bool), "integer": isinstance(value, int) and not isinstance(value, bool),
              "boolean": isinstance(value, bool), "object": isinstance(value, dict), "array": isinstance(value, list), "null": value is None}
        if not any(ok[x] for x in (t if isinstance(t, list) else [t])):
            return [f"{path}: expected {t}, got {type(value).__name__}"]
    if isinstance(value, dict):
        for k in schema.get("required", []):
            if k not in value:
                errs.append(f"{path}.{k}: required field missing (write \"{NR}\" if it was not recorded)")
        for k, sub in schema.get("properties", {}).items():
            if k in value:
                errs += validate(value[k], sub, root, f"{path}.{k}")
        ap = schema.get("additionalProperties")
        if isinstance(ap, dict):
            for k, v in value.items():
                if k not in schema.get("properties", {}):
                    errs += validate(v, ap, root, f"{path}.{k}")
    if isinstance(value, list) and "items" in schema:
        for i, v in enumerate(value):
            errs += validate(v, schema["items"], root, f"{path}[{i}]")
    return errs


def not_recorded_fields(rec, path="$"):
    """Paths of the fields that say "not recorded" (the report lists them so a reader sees the gaps)."""
    out = []
    if isinstance(rec, dict):
        for k, v in rec.items():
            out += not_recorded_fields(v, f"{path}.{k}")
    elif isinstance(rec, list):
        for i, v in enumerate(rec):
            out += not_recorded_fields(v, f"{path}[{i}]")
    elif rec == NR:
        out.append(path)
    return out


# ---------------------------------------------------------------- command line

def _log_tail(proc, lines):
    for l in iter(proc.stdout.readline, b""):
        lines.append(l.decode(errors="replace").rstrip())


def cmd_monitor(a):
    lines = []
    child = None
    if a.command:
        child = subprocess.Popen(a.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        threading.Thread(target=_log_tail, args=(child, lines), daemon=True).start()
        pid = child.pid
    else:
        pid = a.pid
    smp = Sampler(pid, interval=a.interval, log_lines=lines)
    smp.start()
    t0 = time.time()
    try:
        while True:
            if child is not None and child.poll() is not None:
                break
            if child is None and not smp.pr.proc([pid]):
                break
            if a.seconds and time.time() - t0 >= a.seconds:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    res = smp.stop()
    res["wall_s"] = round(time.time() - t0, 1)
    res["log"] = parse_llama_log(lines)
    if child is not None and child.poll() is None:
        child.terminate()
    out = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(out)
    print(out)
    return 0


def cmd_assemble(a):
    env = json.load(open(a.env, encoding="utf-8-sig")) if a.env else collect_environment(a.model, a.llama_server, backend=a.backend, model_url=a.model_url, hash_model=a.hash_model)
    raw = json.load(open(a.runs, encoding="utf-8-sig"))
    runs = []
    counts = {}
    for r in raw:
        arm = r.get("arm", "moe-cache")
        counts[arm] = counts.get(arm, 0) + 1
        mon = r.get("monitor")
        if isinstance(mon, str):
            mon = json.load(open(mon, encoding="utf-8-sig"))
        runs.append(run_entry(arm, r.get("index", counts[arm]), r, mon))
    prompt = open(a.prompt_file, encoding="utf-8-sig").read() if a.prompt_file else None
    proto = {"arms": sorted(counts), "order": a.order, "runs_per_arm": max(counts.values()) if counts else NR, "prompt_set": nr(a.prompt_set),
             "prompt_sha256": sha256_text(prompt)[:16] if prompt else NR, "prompt_tokens": nr(a.prompt_tokens), "n_predict": nr(a.n_predict), "temperature": a.temperature,
             "seed": a.seed, "sampler": nr(a.sampler)}
    st = settings_from(a.command_line, log_lines=None)
    cond = conditions_now(cold={"cold": True, "warm": False}.get(a.cache), baseline=a.baseline, other_programs=a.other_programs)
    rec = assemble(env, st, cond, proto, runs, reproduce={"commands": [a.command_line] if a.command_line else [], "kit": nr(a.kit_url), "model_url": nr(a.model_url)})
    sch = load_schema()
    errs = validate(rec, sch) if sch else []
    for e in errs:
        print("record: " + e, file=sys.stderr)
    text = json.dumps(rec, indent=1, ensure_ascii=False)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
    else:
        print(text)
    return 1 if errs else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] and (argv[0] in ("ingest", "ingest-issue", "claim", "board", "lint", "replay") or argv[0] == "--dir"):          # benchmarks/: runs, claims, board
        import moe_cache_claims
        return moe_cache_claims.main(argv)
    ap = argparse.ArgumentParser(prog="moe_cache_record.py", description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="machine, software and model facts as JSON")
    c.add_argument("--model"); c.add_argument("--llama-server"); c.add_argument("--backend"); c.add_argument("--model-url"); c.add_argument("--hash-model", action="store_true"); c.add_argument("--out")
    m = sub.add_parser("monitor", help="sample a running llama-server (--pid) or a command (-- CMD)")
    m.add_argument("--pid", type=int); m.add_argument("--seconds", type=float, default=0); m.add_argument("--interval", type=float, default=0.5); m.add_argument("--out")
    m.add_argument("command", nargs=argparse.REMAINDER)
    s = sub.add_parser("assemble", help="build the record from runs a harness measured")
    s.add_argument("--runs", required=True, help="JSON list of runs: arm, decode_tps, prompt_tps, ttft_s, text or text_sha256, monitor (file or dict) ...")
    s.add_argument("--env", help="a `collect` file (default: collect now)"); s.add_argument("--model"); s.add_argument("--llama-server"); s.add_argument("--backend")
    s.add_argument("--model-url"); s.add_argument("--hash-model", action="store_true"); s.add_argument("--command-line", default="", help="the FULL launcher command line, with its env prefix")
    s.add_argument("--order", default="ABBA", help="ABBA or single"); s.add_argument("--prompt-set"); s.add_argument("--prompt-file"); s.add_argument("--prompt-tokens", type=int)
    s.add_argument("--n-predict", type=int); s.add_argument("--temperature", type=float, default=0.0); s.add_argument("--seed", type=int, default=42); s.add_argument("--sampler")
    s.add_argument("--cache", choices=["cold", "warm"]); s.add_argument("--baseline"); s.add_argument("--other-programs"); s.add_argument("--kit-url"); s.add_argument("--out")
    v = sub.add_parser("validate", help="check a record against docs/reference/bench-record.schema.json"); v.add_argument("record")
    r = sub.add_parser("card", help="print a record as card lines / row / RESULTS section / issue body"); r.add_argument("record")
    r.add_argument("--as", dest="fmt", choices=["details", "row", "results", "issue", "gaps", "env"], default="details"); r.add_argument("--section"); r.add_argument("--title", default="TITLE")
    e = sub.add_parser("env-from-gtm", help="the environment block from a bench run's .gtm.jsonl lines, optionally one run's time window")
    e.add_argument("file"); e.add_argument("--start"); e.add_argument("--end"); e.add_argument("--launch", help="our server's launch time (default --start): the idle figure is the last line before it"); e.add_argument("--line", action="store_true", help="print the one-line text instead of the JSON")
    a = ap.parse_args(argv)
    if a.cmd == "env-from-gtm":
        blk = env_from_lines(READ(a.file).splitlines(), a.start, a.end, a.launch)
        print((env_line(blk) or NR) if a.line else json.dumps(blk, indent=1, ensure_ascii=False))
        return 0 if blk != NR else 1
    if a.cmd == "collect":
        env = collect_environment(a.model, a.llama_server, backend=a.backend, model_url=a.model_url, hash_model=a.hash_model)
        text = json.dumps(env, indent=1, ensure_ascii=False)
        (open(a.out, "w", encoding="utf-8").write(text) if a.out else print(text))
        return 0
    if a.cmd == "monitor":
        if a.command and a.command[0] == "--":
            a.command = a.command[1:]
        if not a.command and not a.pid:
            ap.error("monitor needs --pid N or a command after --")
        return cmd_monitor(a)
    if a.cmd == "assemble":
        return cmd_assemble(a)
    rec = json.load(open(a.record, encoding="utf-8-sig"))
    if a.cmd == "validate":
        sch = load_schema()
        if not sch:
            print("validate: docs/reference/bench-record.schema.json not found next to this install"); return 2
        errs = validate(rec, sch)
        for e in errs:
            print("FAIL " + e)
        gaps = not_recorded_fields(rec)
        print(f"{'valid' if not errs else 'INVALID'}: {len(errs)} problems, {len(gaps)} fields say \"{NR}\"")
        return 1 if errs else 0
    if a.fmt == "gaps":
        print("\n".join(not_recorded_fields(rec)))
    elif a.fmt == "env":
        print(env_line_for(rec) or NR)
    elif a.fmt == "row":
        print(card_row(rec))
    elif a.fmt == "results":
        print(results_section(rec, a.title, a.section or "N"))
    elif a.fmt == "issue":
        print(issue_body(rec))
    else:
        print("\n".join(details_lines(rec, a.section)))
    return 0
