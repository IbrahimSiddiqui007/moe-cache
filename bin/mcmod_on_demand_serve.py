# mcmod_on_demand_serve: part of bin/moe_cache_on_demand.py (server, autostart units, running check, stop and status; CLEANUP-1709 P1), run into its globals
class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = not WINDOWS          # on Windows SO_REUSEADDR would let two listeners share the port
    request_queue_size = 64                    # agents that connect while the listener still starts wait in the backlog

    parse_limit = 32 << 20  # bound transient JSON expansion when routing or rewriting requests
    body_limit = 512 << 20  # aggregate wire bytes across startup, queueing and proxying

    def __init__(self, *args, **kwargs):
        # the defaults, and the variables that change them (0 = no limit; docs/reference/configuration.md)
        conns = _od_limit("MOE_CACHE_OD_CONNECTIONS", 64)
        slots = _od_limit("MOE_CACHE_OD_IN_FLIGHT", 32)
        self.conn_timeout = _od_limit("MOE_CACHE_OD_TIMEOUT_S", 60)
        budget = _od_limit("MOE_CACHE_OD_BODY_BUDGET_MIB", 512)
        parse = _od_limit("MOE_CACHE_OD_PARSE_MIB", 32)
        self.body_limit = (budget << 20) if budget else float("inf")
        self.parse_limit = (parse << 20) if parse else float("inf")
        self.connections = threading.BoundedSemaphore(conns or _NO_LIMIT)
        self.slots = threading.BoundedSemaphore(slots or _NO_LIMIT)
        self.budget_lock = threading.Lock()
        self.body_bytes = 0
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        # Limit slow headers and idle keep-alives before ThreadingMixIn starts a thread.
        if not self.connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            request.settimeout(self.conn_timeout)          # None (MOE_CACHE_OD_TIMEOUT_S=0): no timeout
            super().process_request(request, client_address)
        except BaseException:
            self.connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):   # an agent that hung up
            super().handle_error(request, client_address)


def serve(backend, port, host="127.0.0.1", srv=None):
    """Listen until interrupted; returns the server (tests run it in a thread and call shutdown()). backend: a Backend or a Pool of them.
    srv: a Server bound earlier (on_demand binds before it checks the options, so the port opens at once)."""
    srv = srv or Server((host, port), Handler)
    srv.pool = backend if isinstance(backend, Pool) else Pool([backend])
    srv.b = srv.pool.bs[0]
    for b in srv.pool.bs:
        threading.Thread(target=b.watch, daemon=True).start()
    return srv


# ---- start at login ----

def unit_path():
    return os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"), "systemd", "user", UNIT)


def startup_link():
    return os.path.join(os.environ.get("APPDATA", ""), "Microsoft", "Windows", "Start Menu", "Programs", "Startup", LINK)


def installed_kit_python(here=None):
    """PACKAGING-1753: the kit's own Python as install.ps1 copied it (<root>\\python\\<VERSION>\\, outside kit\\, marked complete), or None.
    The autostart link must name that copy, not kit\\python\\ (an update swaps kit\\, which Windows refuses while a process runs from it)."""
    here = here or mc.HERE
    try:
        v = open(os.path.join(here, "python", "VERSION"), encoding="utf-8").read().strip()
    except OSError:
        return None
    if not re.fullmatch(r"3\.[0-9]+\.[0-9]+", v):     # the same check install.ps1 makes (critic 9435bc08 note): VERSION never names a path
        return None
    d = os.path.join(os.path.dirname(here), "python", v)
    return d if os.path.isfile(os.path.join(d, ".moe-cache-complete")) and os.path.isfile(os.path.join(d, "pythonw.exe")) else None


def pythonw():
    k = installed_kit_python()
    if k:
        return os.path.join(k, "pythonw.exe")
    w = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    return w if os.path.isfile(w) else sys.executable


def outside_kit():
    """The folder a Windows autostart runs in: the user's home, not the kit (PACKAGING-1753: a cwd inside kit\\ blocks the update's swap)."""
    return os.path.expanduser("~")


def unit_text():
    # systemd quoting, for paths with spaces; % is a specifier and $ a variable in ExecStart= / Environment=, so both are doubled (AUD-039)
    q = lambda s: '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$") + '"'
    env = "".join(f"Environment={q(k + '=' + os.environ[k])}\n" for k in ("XDG_CACHE_HOME",) if os.environ.get(k))
    return ("[Unit]\nDescription=moe-cache on-demand endpoint for coding agents (starts the model on the first request, stops it when idle)\n"
            "StartLimitIntervalSec=120\nStartLimitBurst=5\n\n"
            f"[Service]\nExecStart={q(sys.executable)} {q(os.path.join(mc.HERE, 'bin', 'moe_cache.py'))} on-demand\n{env}"
            "KillMode=mixed\nRestart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n")


def install_autostart(dry=False):
    if WINDOWS:
        link = startup_link()
        ps = ("$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:MC_LINK); $s.TargetPath = $env:MC_PY; "
              "$s.Arguments = '\"' + $env:MC_SCRIPT + '\" on-demand'; $s.WorkingDirectory = $env:MC_CWD; $s.WindowStyle = 7; "
              "$s.Description = 'moe-cache on-demand endpoint for coding agents'; $s.Save()")
        env = dict(os.environ, MC_LINK=link, MC_PY=pythonw(), MC_SCRIPT=os.path.join(mc.HERE, "bin", "moe_cache.py"), MC_HERE=mc.HERE, MC_CWD=outside_kit())
        if dry:
            print(f"{link} -> {env['MC_PY']} \"{env['MC_SCRIPT']}\" on-demand"); return 0
        os.makedirs(os.path.dirname(link), exist_ok=True)
        r = subprocess.run([win_tool("powershell"), "-NoProfile", "-NonInteractive", "-Command", ps], env=env, capture_output=True, text=True, timeout=60)
        if r.returncode or not os.path.isfile(link):
            raise SystemExit(f"could not create the Startup shortcut {link}: {(r.stderr or r.stdout).strip()[-300:]}")
        say(f"autostart: {link} (runs at every login, no admin rights needed)")
        if not running_pid():
            os.makedirs(mc.CACHE_DIR, exist_ok=True)
            with open(LISTENER_LOG, "a", encoding="utf-8") as lf:      # the same file the login start (no console) writes to
                subprocess.Popen([pythonw(), os.path.join(mc.HERE, "bin", "moe_cache.py"), "on-demand"], cwd=outside_kit(), stdin=subprocess.DEVNULL,
                                 stdout=lf, stderr=lf, creationflags=0x00000008 | 0x00000200 | 0x08000000)
            say("autostart: started it now too")      # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
        return 0
    path = unit_path()
    if dry:
        print(path); print(unit_text()); return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(unit_text())
    say(f"autostart: {path}")
    sc = shutil.which("systemctl")   # not mc.which(): that returns the bare name when missing, so "not found" never showed
    if not sc:
        say("autostart: systemctl not found: start `moe_cache.py on-demand` from your desktop's autostart settings instead"); return 0
    for args in (["daemon-reload"], ["enable", "--now", UNIT]):
        r = subprocess.run([sc, "--user"] + args, capture_output=True, text=True, timeout=60)
        if r.returncode:
            raise SystemExit(f"systemctl --user {' '.join(args)} failed: {(r.stderr or r.stdout).strip()[-300:]}")
    say(f"autostart: enabled and started (systemctl --user status {UNIT}; log: journalctl --user -u {UNIT})")
    return 0


def remove_autostart():
    if WINDOWS:
        link = startup_link()
        if os.path.isfile(link):
            os.remove(link)
            say(f"autostart: removed {link}")
        else:
            say("autostart: there was no Startup shortcut")
        stop_running()
        return 0
    path = unit_path()
    sc = shutil.which("systemctl")   # not mc.which(): that returns the bare name when missing, so "not found" never showed
    if sc:
        subprocess.run([sc, "--user", "disable", "--now", UNIT], capture_output=True, text=True, timeout=60)
    if os.path.isfile(path):
        os.remove(path)
        if sc:
            subprocess.run([sc, "--user", "daemon-reload"], capture_output=True, timeout=60)
        say(f"autostart: removed {path}")
    else:
        say("autostart: there was no systemd unit")
    stop_running()
    return 0


# ---- the running listener ----

def running_pid():
    """PID of a listener that is still running (from its PID file), else None."""
    try:
        pid, port = (int(x) for x in open(PID_FILE, encoding="utf-8").read().split()[:2])
    except (OSError, ValueError):
        return None
    if mc.http(f"http://127.0.0.1:{port}/health", timeout=2)[1].find('"on_demand"') < 0:
        return None
    if not _is_listener(pid):          # SERVER-836: a stale PID file whose number now belongs to another program is not ours to kill
        return None
    return pid


def _is_listener(pid):
    """True when process `pid` is an on-demand listener (its command line says so). Where the command line cannot be read (Windows, no /proc) the PID file and the
    health answer stand as before."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return not os.path.isdir("/proc")       # no /proc at all (Windows, macOS): unknown, trust; /proc exists but not this pid: it is gone
    return "on-demand" in cmd or "moe_cache_on_demand" in cmd


def stop_running():
    pid = running_pid()
    if not pid:
        return False
    if WINDOWS:
        subprocess.run([win_tool("taskkill"), "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        os.kill(pid, signal.SIGTERM)
    say(f"on-demand: stopped the listener (PID {pid})")
    return True


def say(msg):
    mc.say(msg)


def status(c):
    """--status: the remembered choice, whether the listener runs and the model server's state."""
    pid = running_pid()
    if not c:      # no model chosen yet: say so and exit 0 (it used to end in a traceback, exit 1)
        say("on-demand: no model chosen yet (moe_cache.py on-demand MODEL.gguf [launcher options])")
        say(f"on-demand: listener {'running, PID ' + str(pid) if pid else 'not running'}")
        return 0
    say(f"on-demand: model {c['model']}  options {' '.join(masked_args(c.get('args', []))) or '-'}  port {c.get('port', 8080)}  the model {idle_stops(c.get('idle', 15) * 60.0)}")
    for e in c.get("extra") or []:
        say(f"on-demand: also {model_alias(e['model'], e.get('args', []))}: {e['model']}  options {' '.join(masked_args(e.get('args', []))) or '-'}")
    say(f"on-demand: listener {'running, PID ' + str(pid) if pid else 'not running'}; autostart "
        + ("on" if os.path.isfile(startup_link() if WINDOWS else unit_path()) else "off"))
    st, body = mc.http(f"http://127.0.0.1:{c.get('port', 8080)}/health", timeout=2)
    if st == 200 and '"on_demand"' in body:
        say(f"on-demand: model server {json.loads(body)['on_demand']}")
    return 0


def on_demand_usage_hint(text):
    """Rule 8 (prefill-1 12-24): llama-server flags given before -- reach `moe_cache.py server`, whose refusal shows its own usage as the example
    (mc.unknown_args_message). The user typed on-demand, so the example says on-demand."""
    if mc.SERVER_USAGE in text:       # only then: the cut-off server usage block above the error says nothing to an on-demand user
        text = "\n".join(x for x in text.splitlines() if "error: unrecognized arguments" in x) or text
    return text.replace(mc.SERVER_USAGE, "moe_cache.py on-demand MODEL.gguf [options]")
