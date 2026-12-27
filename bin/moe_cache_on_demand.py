#!/usr/bin/env python3
"""moe_cache.py on-demand: an always-on agent endpoint that starts the model only when an agent asks for it (the way Ollama works).

A small listener (standard library, a few MB of RAM) holds the agent port (default 8080). The first request that needs the model starts the
launcher in agent mode (`moe_cache.py server MODEL --agent ...`) on a private port, waits until it is ready and passes requests through, streaming
included. After --idle minutes (default 15) without a request the server is stopped and the RAM is free again; the next request starts it again.
The API key check (the stable per-user key, `moe_cache.py key`) and the localhost-only CORS rule sit in front, so a web page cannot wake the model.
Model listing (/v1/models, /props) is answered without starting the model, so agents can probe the endpoint for free.

  moe_cache.py on-demand MODEL.gguf [launcher options] [-- llama-server args]   remember this model and its options, then listen
  moe_cache.py on-demand                                                         listen with the remembered choice
  moe_cache.py on-demand MODEL2.gguf [launcher options] --add                    a second model (Ollama-style: the request's "model" picks
                                                                                 it; one runs at a time, the other is stopped first)
  moe_cache.py on-demand --remove NAME                                           forget an added model (NAME as /v1/models lists it)
  moe_cache.py on-demand [MODEL ...] --install-autostart                         start it at login (systemd --user unit / Windows Startup folder)
  moe_cache.py on-demand --remove-autostart | --stop | --status
"""
import argparse, hmac, ipaddress, http.client, json, os, re, shutil, signal, socket, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_cache as mc  # noqa: E402
mc.preload_lazy()      # this command's threads call mc.http(): the HTTP openers (SSL context) are built here, in the main thread, never first in a thread at exit (critic eb637984)
from moe_cache_wintool import win_tool  # noqa: E402
import moe_cache_stopevent as stopevent  # noqa: E402  (LAUNCHER-1765: graceful stop of the launcher on Windows)

WINDOWS = mc.WINDOWS


try:
    time.clock_gettime(time.CLOCK_BOOTTIME)           # decided ONCE: a clock that fails later must not swap to another clock in the middle of an interval
    _USE_BOOTTIME = True
except (AttributeError, OSError):                     # no such clock (macOS, Windows) or a kernel / container that refuses the id
    _USE_BOOTTIME = False


def _clock():
    """LAUNCHER-1829: the ONE clock of every interval in this file (idle stop, idle release, start timeout, drain). Never time.time(): the wall clock
    steps (NTP, a manual change, and WSL2 steps it back by seconds), which unloaded the model early or kept it loaded. It also keeps counting while
    the computer sleeps where the system has such a clock (Linux CLOCK_BOOTTIME), as the old wall-clock timer did, so a model idle across a sleep
    still unloads on wake. Elsewhere, or where CLOCK_BOOTTIME is refused, it is time.monotonic()."""
    return time.clock_gettime(time.CLOCK_BOOTTIME) if _USE_BOOTTIME else time.monotonic()
# server-type probes that llama-server answers with 404: answered the same while the model is stopped, so a probe does not load it
NOT_FOUND_PROBES = ("/api/v1/models", "/api/tags", "/v1/props", "/version")
CHOICE_FILE = os.path.join(mc.CACHE_DIR, "on-demand.json")
LOG_FILE = os.path.join(mc.CACHE_DIR, "on-demand.log")       # the launcher's and llama-server's output
PID_FILE = os.path.join(mc.CACHE_DIR, "on-demand.pid")
STOP_WORST_S = 60 + (30 if WINDOWS else 0) + 5      # the longest a normal stop holds the server lock: p.wait(60), plus the 30 s usage-profile save on Windows, plus a beat
LOAD_STOP_GRACE = 15         # SERVER-836: seconds a stop() during a model load waits after SIGTERM before it kills the launcher (not on macOS)
CUSTOM_KEY_FILE = os.path.join(mc.CACHE_DIR, "on-demand.key")      # the --api-key given with the default model (mode 0600)
LISTENER_LOG = os.path.join(mc.CACHE_DIR, "on-demand-listener.log")   # the listener's own lines when it has no console (Windows)
LAUNCHER = [mc.python_cmd(), os.path.join(mc.HERE, "bin", "moe_cache.py"), "server"]     # tests replace it with a fake server
UNIT = "moe-cache-on-demand.service"
LINK = "moe-cache on-demand.lnk"
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade", "host",
       "content-length"}
OWN = ("--port", "--agent", "--dry-run", "--plan-json", "--open")      # options the listener sets itself


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S") + " moe-cache on-demand: " + msg, flush=True)


def load_choice():
    try:
        return json.load(open(CHOICE_FILE, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def private_dir():
    """The cache folder, mode 0700 (makedirs' mode does not tighten a folder that already exists; AUD-029)."""
    os.makedirs(mc.CACHE_DIR, mode=0o700, exist_ok=True)
    if not WINDOWS:
        try:
            os.chmod(mc.CACHE_DIR, 0o700)
        except OSError:
            pass


def write_private(path, text):
    """Write `text` to `path` with mode 0600 from the first byte: a per-process temp name created with O_EXCL (never a fixed name another
    process or a planted link could use; AUD-029, AUD-045), then an atomic replace."""
    private_dir()
    tmp = "%s.%d.tmp" % (path, os.getpid())
    try:
        os.unlink(tmp)               # a leftover of a crashed run with the same pid
    except OSError:
        pass
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_choice(c):
    write_private(CHOICE_FILE, json.dumps(c, indent=2))


def write_pid_file(port):
    """The listener's PID, port and start token in PID_FILE, content `PID PORT START\\n`: through a private (0600 from the first byte) per-process
    temp file in the same folder and an atomic os.replace, so a reader never sees a half-written file and no fixed .tmp name is followed (AUD-045)."""
    text = f"{os.getpid()} {port} {mc.pid_start(os.getpid())}\n".replace("  ", " ")
    tmp = "%s.%d.tmp" % (PID_FILE, os.getpid())
    try:
        os.unlink(tmp)               # a leftover of a crashed run with the same pid
    except OSError:
        pass
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, PID_FILE)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_custom_key(k):
    """A user-given --api-key is kept here (mode 0600), not in on-demand.json and not in any argument list (AUD-029)."""
    write_private(CUSTOM_KEY_FILE, k + "\n")


def custom_key():
    try:
        return open(CUSTOM_KEY_FILE, encoding="utf-8").read().strip()
    except OSError:
        return ""


def last_llama_server_arg(args):
    """The value of the last --llama-server (either spelling) in args, or None: the launcher uses the last one."""
    v = None
    for i, x in enumerate(args):
        if x == "--llama-server" and i + 1 < len(args):
            v = args[i + 1]
        elif x.startswith("--llama-server="):
            v = x.split("=", 1)[1]
    return v


def absolute_llama_server(args, found):
    """args with the LAST --llama-server (either spelling) given as the absolute path of the program found, so what is saved works from any folder; earlier ones are left as typed (the launcher ignores them)."""
    out = list(args)
    for i in range(len(out) - 1, -1, -1):
        if out[i] == "--llama-server" and i + 1 < len(out):
            out[i + 1] = os.path.abspath(found)
            break
        if out[i].startswith("--llama-server="):
            out[i] = "--llama-server=" + os.path.abspath(found)
            break
    return out


def model_alias(model, args):
    """The model name the launcher gives llama-server in agent mode (its --alias, else the file name without .gguf and the shard suffix)."""
    extra = mc.split_equals_flags(args[args.index("--") + 1:]) if "--" in args else []          # `--alias=x` too (the launcher gives llama-server the split form)
    return mc.arg_after(extra, "-a", "--alias") or mc.default_alias(model)


def model_ctx(args):
    v = mc.arg_after(args[:args.index("--")] if "--" in args else args, "--ctx")
    try:
        return int(v)
    except (TypeError, ValueError):
        return 65536            # the launcher's agent-mode default


def local_origin(origin):
    """True for pages served from this machine (http(s)://localhost, 127.x, [::1]): the same rule as llama-server's `--cors-origins localhost`."""
    m = re.match(r"^https?://(\[[^\]]+\]|[^:/]+)(:\d+)?/?$", origin or "")
    if not m:
        return False
    h = m.group(1)
    if h == "localhost" or h == "[::1]":
        return True
    try:                                  # an exact 127.0.0.0/8 address, not any name that merely starts with "127." (127.attacker.example)
        return ipaddress.IPv4Address(h).is_loopback
    except ValueError:
        return False


def model_facts(b):
    """What the memory split needs to know about a backend's model: file size, MoE or dense, its fixed part, the projector next to it."""
    mc.planner_path()
    from gguf_plan import model_layout, _kv_or_flat
    size = sum(os.path.getsize(p) for p in mc.model_parts(b.c["model"]))
    lay = model_layout(b.c["model"])
    moe = bool(lay["n_layers"] and lay["expert_bytes_per_layer"])
    f = {"name": b.alias, "size": size, "kind": "moe" if moe else "dense"}
    if moe:
        f["floor"] = lay["other_bytes"] + _kv_or_flat(b.c["model"], b.ctx)
    return f


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class PortTaken(RuntimeError):
    """The port picked for the model server was taken by another program before the launcher bound it (A3-13)."""


PROGRESS_PATHS = ("/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions", "/completion")


def with_prompt_progress(path, data, enabled, parsed=None):
    """AGENTS-061 (MOE_CACHE_PROMPT_PROGRESS=1, default off): a streaming request that does not say otherwise gets "return_progress": true, so llama-server sends a
    small event after every batch of the prompt (an empty delta and a prompt_progress object) while it reads a long prompt. Without it the stream is silent until
    the first answer token and a client with a read timeout gives up on a long prompt. llama-server ignores the field when it does not know it. Returns the body."""
    if not enabled or not data or path.split("?")[0].rstrip("/") not in PROGRESS_PATHS:
        return data
    try:
        req = parsed if parsed is not None else json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return data
    if not isinstance(req, dict) or req.get("stream") is not True or "return_progress" in req:
        return data
    req["return_progress"] = True
    return json.dumps(req, ensure_ascii=False, separators=(",", ":")).encode()


def model_first(argv):
    """LAUNCHER-005 (A3-16): `on-demand --ram 20 MODEL.gguf` took 20 for the model. The first word that is not an option and not the value of a launcher option
    that takes one becomes the model and moves to the front; argv is returned as it was when there is no such word."""
    takes_value = {"--ram", "--vram", "--max-ram", "--ctx", "--n-cpu-moe", "--llama-server", "--load-method", "--gpu-cache", "--gpu-margin", "--ub",
                   "--project", "--profile", "--mmproj", "--api-key", "--port", "--idle", "--idle-release", "--start-timeout", "--remove"}
    i = 0
    while i < len(argv):
        t = argv[i]
        if t == "--":
            break
        if t.startswith("-"):
            level = t == "--fast" and i + 1 < len(argv) and argv[i + 1] in ("1", "2", "kv", "fewer")      # --fast takes a level only when one follows
            i += 1 if "=" in t or not (t in takes_value or level) else 2
            continue
        return [t] + argv[:i] + argv[i + 1:]
    return argv


class Backend:
    """The real server: started on demand, stopped when idle. One at a time; requests that come while it starts wait for it."""

    def __init__(self, choice, launcher=None, idle_min=15.0, start_timeout=900, log=log, release_min=5.0):
        self.c, self.launcher, self.idle, self.start_timeout, self.log = choice, launcher or LAUNCHER, idle_min * 60, start_timeout, log
        self.release, self.released = release_min * 60, False      # N3: earlier idle stage, the cache's RAM goes back but the server stays
        self.args = list(choice.get("args", []))
        self.share_args, self.llama_args = [], []        # set by Pool.go_concurrent (MM1)
        self.key = mc.take_api_key_from_args(self.args) or custom_key() or mc.stored_key(create=True)       # a configured custom key is THE key (listener and backend)
        self.lock = threading.Lock()             # held while starting / stopping
        self.count = threading.Lock()
        self.p, self.port, self.state, self.active, self.last, self.t0 = None, None, "idle", 0, _clock(), 0.0
        self.profile = None
        self.stop_asked = False                  # SERVER-836: set by stop() when it ended a model load
        self.alias = model_alias(choice["model"], choice.get("args", []))
        self.ctx = model_ctx(choice.get("args", []))
        self.seen = choice.get("seen") or {}     # the real /v1/models and /props answers, kept from the last start

    def cmd(self, port):
        # concurrent mode (MM1): the share goes in front of the user's options (the launcher's last --ram wins, so the user's own stays), the core slice after --
        args = list(self.args)
        if self.llama_args and not any(x in ("-C", "--cpu-mask", "-Cr", "--cpu-range", "-t", "--threads") for x in args):
            args = args + ([] if "--" in args else ["--"]) + self.llama_args
        return self.launcher + [self.c["model"], "--agent", "--port", str(port)] + self.share_args + args

    def busy(self, delta):
        with self.count:
            self.active += delta
            self.last = _clock()
            self.released = False

    def running(self):
        return self.p is not None and self.p.poll() is None

    def ensure(self, why):
        """The port of a ready server; starts one first when needed. RuntimeError when it cannot start."""
        with self.lock:
            if self.running() and self.state == "ready":
                return self.port
            if self.running():                   # starting (another request is not possible here: the lock) or stopping
                self._stop_locked("restart")
            try:
                self._start_locked(why)
            except PortTaken:
                self.log("the port picked for the model server was taken by another program before it started; trying another one")
                self._start_locked(why)
            return self.port

    def _start_locked(self, why):
        port = free_port()
        self.stop_asked = False
        self.state, self.t0, self.port, self.profile = "starting", _clock(), port, None
        self.log(f"starting {os.path.basename(self.c['model'])} (first request: {why}; idle stop after {self.idle / 60:g} min)")
        got, ready = {}, threading.Event()
        # Linux sends the parent-death signal when the THREAD that started the child ends: a thread that lives as long as the server starts it
        threading.Thread(target=self._life, args=(port, got, ready), daemon=True).start()
        ready.wait(60)
        p = got.get("p")
        if p is None:
            self.state = "idle"
            raise RuntimeError(f"could not start the launcher: {got.get('error', 'timeout')}")
        while _clock() - self.t0 < self.start_timeout:
            if p.poll() is not None:
                self.state = "idle"
                if self.stop_asked:          # SERVER-836: stop() ended the load: no second try
                    raise RuntimeError("the model server was stopped while it was loading")
                self.log(f"the server did not start (exit code {p.returncode}); its output is in {LOG_FILE}")
                if self._log_tail_has("is already in use"):
                    raise PortTaken(f"port {port} was taken before the launcher bound it")
                raise RuntimeError(f"the model server did not start (exit code {p.returncode}); see {LOG_FILE}")
            if mc.healthy(port, self.key):
                break
            time.sleep(0.5)
        else:
            self._stop_locked("start timeout")
            raise RuntimeError(f"the model server was not ready after {self.start_timeout} s; see {LOG_FILE}")
        self.state = "ready"
        self.busy(0)
        self.log(f"ready on 127.0.0.1:{port} after {_clock() - self.t0:.0f} s")
        self._remember(port)

    def _log_tail_has(self, text, n=4096):
        try:
            with open(LOG_FILE, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - n))
                return text in f.read().decode(errors="replace")
        except OSError:
            return False

    def _remember(self, port):
        """Keep the real model list and context, so the endpoint answers them exactly while the model is stopped."""
        seen = {}
        for path in ("/v1/models", "/props"):
            st, body = mc.http(f"http://127.0.0.1:{port}{path}", api_key=self.key, timeout=5)
            if st == 200:
                try:
                    seen[path] = json.loads(body)
                except ValueError:
                    pass
        if seen and seen != self.seen:
            self.seen = self.c["seen"] = seen
            try:
                c = load_choice()
                for e in ([c] + list(c.get("extra") or [])) if c else []:
                    if e.get("model") == self.c["model"] and e.get("args") == self.c.get("args"):
                        e["seen"] = seen
                        save_choice(c)
                        break
            except OSError:
                pass

    def _life(self, port, got, ready):
        env = dict(os.environ)
        env.update(self.c.get("env") or {})
        env["LLAMA_API_KEY"] = self.key          # the same key the listener checks
        kw = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "env": env, "stdin": subprocess.DEVNULL}
        if sys.platform.startswith("linux"):
            kw["preexec_fn"] = mc._die_with_parent_linux
        if WINDOWS:
            kw["creationflags"] = 0x08000000     # CREATE_NO_WINDOW: no console window pops up when started from pythonw at login
        try:
            p = got["p"] = subprocess.Popen(self.cmd(port), **kw)
        except Exception as e:
            got["error"] = str(e)
            ready.set()
            return
        self.p = p
        if WINDOWS:
            try:
                mc._kill_with_parent_windows(p)  # the listener ends -> the launcher and llama-server end
            except Exception:
                pass
        ready.set()
        try:
            if os.path.getsize(LOG_FILE) > 20 * 2**20:
                os.replace(LOG_FILE, LOG_FILE + ".1")
        except OSError:
            pass
        with open(LOG_FILE, "ab") as f:
            f.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(self.cmd(port)[2:])}\n".encode())
            for raw in iter(p.stdout.readline, b""):
                line = raw.replace(self.key.encode(), b"KEY")
                f.write(line); f.flush()
                m = re.search(rb"profile (\S+\.usage)", line)
                if m:
                    self.profile = m.group(1).rstrip(b";").decode(errors="replace")
        rc = p.wait()
        if p is self.p and self.state == "ready":       # it ended by itself (crash, out of memory): the next request starts it again
            self.state = "idle"
            self.log(f"the server ended by itself (exit code {rc}); the next request starts it again. Output: {LOG_FILE}")

    def _stop_locked(self, reason):
        p = self.p
        if p is None or p.poll() is not None:
            self.state = "idle"
            return
        self.state = "stopping"
        if WINDOWS and stopevent.request_stop(p.pid, timeout=45, proc=p):
            pass                                 # LAUNCHER-1765: the launcher stopped itself (save request, server stop, its exit work)
        elif WINDOWS:
            # an older launcher (no stop event) or one that did not end in 45 s: ask for the usage profile, then TerminateProcess as before
            try:
                from moe_cache_ui import child_pid
                kid = child_pid(p.pid)
                if kid and self.profile:
                    mc.win_request_save(kid, self.profile, timeout=30)
            except Exception:
                pass
            p.terminate()
        else:
            p.send_signal(signal.SIGTERM)        # the launcher passes it on and waits for llama-server
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
        self.state = "idle"
        self.log(f"stopped ({reason}) after {(_clock() - self.t0) / 60:.1f} min; the memory is free until the next request")

    def stop(self, reason):
        if not self.lock.acquire(timeout=5):
            # SERVER-836: a model load holds the lock for up to start_timeout (minutes): end the loading process instead of waiting for it; the start loop sees it end
            p = self.p
            if self.state == "starting" and p is not None and p.poll() is None:      # only a load: a stop already in progress (graceful, may save the usage profile) is left to finish
                self.stop_asked = True
                try:
                    # SIGTERM first (the launcher passes it on to llama-server, as in the normal stop); SIGKILL only if it is still there after the grace, and never on macOS:
                    # there is no parent-death signal there, so a killed launcher would leave llama-server running (Linux has PR_SET_PDEATHSIG, Windows the job object)
                    p.terminate()
                    try:
                        p.wait(timeout=LOAD_STOP_GRACE)
                    except subprocess.TimeoutExpired:
                        if sys.platform != "darwin" and p.poll() is None:
                            p.kill()
                except OSError:
                    pass
                self.log(f"stopped while the model was loading ({reason})")
                return
            # a hung holder must not block the handler thread forever: raise, so the HTTP caller answers 503 and the swap can start again. The wait is the
            # worst case of a normal stop (STOP_WORST_S), so a stop that is merely slow is waited for, not reported as hung
            if not self.lock.acquire(timeout=STOP_WORST_S):
                raise RuntimeError(f"could not stop ({reason}): the server lock is held (a stop or swap in progress)")
        try:
            self._stop_locked(reason)
        finally:
            self.lock.release()

    def watch(self, every=5):
        """Stop the server after `idle` seconds without a request (a request that streams for an hour counts as busy all along)."""
        while True:
            time.sleep(every)
            if self.state == "ready" and self.active == 0 and _clock() - self.last > self.idle and self.lock.acquire(blocking=False):
                try:
                    if self.state == "ready" and self.active == 0 and _clock() - self.last > self.idle:
                        self._stop_locked(f"{self.idle / 60:g} min without a request")
                finally:
                    self.lock.release()
            elif (self.release and self.release < self.idle and not self.released and self.state == "ready" and self.active == 0
                  and _clock() - self.last > self.release):
                self.released = True
                self.idle_release()

    def idle_release(self):
        """N3: ask the plugin to give the cache's RAM back while the server idles; the next request needs no restart (PC: +0.5 s, not 34 s)."""
        import moe_cache_ui as ui
        pid = ui.child_pid(self.p.pid) if self.running() else None
        if pid and ui.ask_idle_release(pid):
            self.log(f"{self.release / 60:g} min without a request: the expert cache's RAM goes back to the system; the server keeps running "
                     f"(it stops after {self.idle / 60:g} min)")

    def models(self):
        return self.seen.get("/v1/models") or {"object": "list", "data": [{"id": self.alias, "object": "model", "created": 0, "owned_by": "moe-cache"}]}

    def props(self):
        p = dict(self.seen.get("/props") or {"default_generation_settings": {"n_ctx": self.ctx}, "model_alias": self.alias})
        p["on_demand"] = self.state
        return p


class Pool:
    """The models on-demand serves (N9; the first is the default). One runs at a time: a request for another model waits until the running one
    has no request in flight, stops it, then starts the one asked for. The request's "model" field picks; a name it does not know goes to the
    running model, else the default (as with one model: llama-server itself ignores the field)."""

    def __init__(self, backends, drain_timeout=600, concurrent=False, peers=False):
        self.bs, self.drain, self.concurrent, self.peers = list(backends), drain_timeout, False, peers
        self.key = self.bs[0].key
        for b in self.bs:
            b.key = self.key                       # one key for the listener and every backend behind it
        self.lock = threading.Lock()
        if concurrent:
            self.go_concurrent()

    def go_concurrent(self, cap=None, vram=None, cores=None, sizes=None):
        """MM1 (PROTOTYPE): several servers alive at once, each with a fixed share of the ONE memory cap, of the VRAM and its own CPU cores. Falls back to
        one at a time (swap) when the floors do not fit. The arguments are for tests; by default the machine's cap, free VRAM and cores are read."""
        import moe_cache_concurrent as cc
        log("on-demand --concurrent is a PROTOTYPE: static split, not speed-tested with two models at once (docs/reference/platforms.md)")
        try:
            if cap is None:
                cap = mc.mem_cap() or mc.mem_for_server(None)
            if vram is None:
                mc.planner_path()
                from gguf_plan import free_vram_bytes
                vram = free_vram_bytes()
            cores = cores if cores is not None else cc.physical_core_ids()
            models = sizes or [model_facts(b) for b in self.bs]
            g = cc.group_plan(models, cap, vram, cores)
        except Exception as e:
            log(f"--concurrent: could not plan ({e}): one model at a time")
            return False
        for w in g["why"]:
            log("--concurrent: " + w)
        if not g["ok"]:
            return False
        for b in self.bs:
            p = g["models"][b.alias]
            b.share_args, b.llama_args = p["launcher"], p["llama"]
            if self.peers and p["engine"] == "plugin":
                b.share_args = b.share_args + ["--peers"]      # N2: the share above is the start size; the servers then trade memory through the peer folder
            b.release = min(b.release, 30.0) if b.release else 30.0        # a quiet model gives its cache back after 30 s so a busy one can use it
            log(f"--concurrent: {b.alias}: {' '.join(p['launcher'])} {' '.join(p['llama'])} ({p['engine']})")
        self.concurrent = True
        return True

    @property
    def state(self):
        if self.concurrent:
            for want in ("ready", "starting"):
                if any(b.state == want and b.running() for b in self.bs):
                    return want
            return "idle"
        r = self.running()
        return r.state if r else "idle"

    def running(self):
        return next((b for b in self.bs if b.running()), None)

    def pick(self, name):
        if name:
            n = re.sub(r"\.gguf$", "", str(name))
            for b in self.bs:
                ids = [m.get("id") for m in (b.seen.get("/v1/models") or {}).get("data", []) if isinstance(m, dict)]
                if n == b.alias or n in ids:
                    return b
        return self.running() or self.bs[0]

    def ensure(self, b, why):
        """The port of b, ready; another running model is stopped first (after its requests end). Counts the request as busy on b (the caller
        ends it with b.busy(-1)), inside the lock, so a swap waiting for b to drain sees it."""
        with self.lock:
            for o in ([] if self.concurrent else self.bs):
                if o is not b and o.running():
                    t = _clock()
                    while o.active > 0 and _clock() - t < self.drain:
                        time.sleep(0.2)
                    if o.active > 0:
                        raise RuntimeError(f"{o.alias} is still answering another request; try again when it is done")
                    o.log(f"switching from {o.alias} to {b.alias}")
                    o.stop(f"switching to {b.alias}")
            b.busy(+1)
            try:
                return b.ensure(why)
            except Exception:
                b.busy(-1)
                raise

    def models(self):
        if len(self.bs) == 1:
            return self.bs[0].models()
        data, seen = [], set()
        for b in self.bs:
            for m in b.models().get("data", []):
                if m.get("id") not in seen:
                    seen.add(m.get("id")); data.append(m)
        return {"object": "list", "data": data}

    def stop(self, reason):
        first = None
        for b in self.bs:              # one backend that cannot stop must not leave the others running: try all, then report the first failure
            try:
                b.stop(reason)
            except Exception as e:
                first = first or e
        if first:
            raise first


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "moe-cache-on-demand"
    timeout = 300            # an idle or stalled client does not hold a thread for ever (the UI's handler has 30 s)
    MAX_BODY = 512 << 20     # requests with attached images stay far below; read only once the key matched

    def log_message(self, *a):
        pass

    def cors(self):
        o = self.headers.get("Origin")
        if o and local_origin(o):
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Vary", "Origin")

    def reply(self, code, obj, ctype="application/json"):
        body = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.cors()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def authed(self):
        h = self.headers.get("Authorization") or ""
        got = h[7:].strip() if h[:7].lower() == "bearer " else (self.headers.get("X-Api-Key") or "")
        return hmac.compare_digest(got.encode(), self.server.pool.key.encode())

    def reserve(self, count):
        with self.server.budget_lock:
            if self.server.body_bytes + count > self.server.body_limit:
                raise BufferError("concurrent request body budget exhausted")
            self.server.body_bytes += count
            self.charged += count

    def body(self):
        """The request body; ValueError on a bad or too large length (the caller answers 400 / 413 and closes)."""
        n = self.headers.get("Content-Length")
        if n is not None:
            if not n.strip().isdigit():
                raise ValueError("bad Content-Length")
            if int(n) > self.MAX_BODY:
                raise OverflowError("request body too large")
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("ambiguous body length")
            self.reserve(int(n))
            data = self.rfile.read(int(n))
            if len(data) != int(n):
                raise ValueError("incomplete request body")
            return data
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            out = bytearray()
            while True:
                size = int(self.rfile.readline(64).split(b";")[0].strip() or b"0", 16)
                if size < 0:
                    raise ValueError("bad chunk size")
                if size == 0:
                    while self.rfile.readline(65537) not in (b"\r\n", b"\n", b""):
                        pass
                    return out
                if len(out) + size > self.MAX_BODY:
                    raise OverflowError("request body too large")
                self.reserve(size)
                out += self.rfile.read(size)
                if self.rfile.readline(64) != b"\r\n":
                    raise ValueError("incomplete chunk")
        return None

    def local_host(self):
        h = (self.headers.get("Host") or "").lower()
        return h.rsplit(":", 1)[0] in ("127.0.0.1", "localhost", "[::1]")

    def do_OPTIONS(self):
        self.send_response(204)
        o = self.headers.get("Origin")
        if o and local_origin(o):
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", self.headers.get("Access-Control-Request-Headers") or "Authorization, Content-Type")
            self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def handle_any(self):
        pool = self.server.pool
        path = self.path.split("?")[0]
        if path in ("/health", "/v1/health") or not self.authed():
            # the body is never read before the key matched: a page or local process cannot make this listener hold a large body
            if self.headers.get("Content-Length") not in (None, "0") or self.headers.get("Transfer-Encoding"):
                self.close_connection = True
        if path in ("/health", "/v1/health"):        # public, as in llama-server; never starts the model
            if not self.local_host():                # Host check: a DNS-rebinding page cannot read even the health answer
                return self.reply(403, {"error": "forbidden host"})
            r = pool.running()
            return self.reply(200, dict({"status": "ok", "on_demand": pool.state}, **({"model": r.alias} if r and len(pool.bs) > 1 else {})))
        if not self.authed():
            if path == "/" and self.command == "GET" and self.local_host():   # Host check: a DNS-rebinding page cannot read the model list
                return self.reply(200, f"moe-cache on-demand: {', '.join(b.alias for b in pool.bs)}, {pool.state}. Agents: base URL "
                                       f"http://{self.headers.get('Host')}/v1 with the API key from `moe_cache.py key`.\n", "text/plain; charset=utf-8")
            return self.reply(401, {"error": {"message": "Invalid API Key", "type": "authentication_error", "code": 401}})
        self.charged = 0
        if not self.server.slots.acquire(blocking=False):
            self.close_connection = True
            return self.reply(503, {"error": {"message": "too many concurrent requests"}})
        try:
            return self.forward(pool, path)
        finally:
            with self.server.budget_lock:
                self.server.body_bytes -= self.charged
            self.server.slots.release()

    def forward(self, pool, path):
        try:
            data = self.body()
        except BufferError as e:
            self.close_connection = True
            return self.reply(503, {"error": {"message": str(e)}})
        except (ValueError, OverflowError) as e:
            self.close_connection = True
            return self.reply(413 if isinstance(e, OverflowError) else 400, {"error": {"message": str(e), "type": "invalid_request_error", "code": 400}})
        name = None
        parsed = None
        progress = self.command == "POST" and os.environ.get("MOE_CACHE_PROMPT_PROGRESS") == "1"
        if data and self.command == "POST" and (len(pool.bs) > 1 or progress) and len(data) > self.server.parse_limit:
            self.close_connection = True
            return self.reply(413, {"error": {"message": "request too large for JSON routing or progress"}})
        if data and self.command == "POST" and len(pool.bs) > 1:
            try:
                parsed = json.loads(data)
                name = parsed.get("model")
            except (ValueError, AttributeError, UnicodeDecodeError):
                pass
        if progress:
            data = with_prompt_progress(path, data, True, parsed)
        del parsed
        if data and len(data) > self.charged:
            try:
                self.reserve(len(data) - self.charged)
            except BufferError as e:
                return self.reply(503, {"error": {"message": str(e)}})
        b = pool.pick(name)
        if self.command == "GET" and (pool.state != "ready" or len(pool.bs) > 1):
            if path in ("/v1/models", "/models"):        # with several models: always all of them, not only the running one
                return self.reply(200, pool.models())
            if pool.state != "ready":
                if path == "/props":
                    return self.reply(200, b.props())
                if path in NOT_FOUND_PROBES:     # Hermes asks these once to tell LM Studio / Ollama / llama.cpp apart; llama-server's own answer is 404
                    return self.reply(404, {"error": {"message": "File Not Found", "type": "not_found_error", "code": 404}})
        try:
            port = pool.ensure(b, f"{self.command} {path}")
        except RuntimeError as e:
            return self.reply(503, {"error": {"message": str(e), "type": "unavailable_error", "code": 503}})
        try:
            self.proxy(port, data)
        finally:
            b.busy(-1)

    def proxy(self, port, data):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        if data is not None:
            hdrs["Content-Length"] = str(len(data))
        try:
            conn.request(self.command, self.path, body=data, headers=hdrs)
            r = conn.getresponse()
        except OSError as e:
            conn.close()
            return self.reply(502, {"error": {"message": f"the model server did not answer: {e}", "type": "unavailable_error", "code": 502}})
        try:
            self.send_response_only(r.status, r.reason)
            for k, v in r.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            n = r.getheader("Content-Length")
            nobody = self.command == "HEAD" or r.status in (204, 304) or 100 <= r.status < 200
            if nobody or n is not None:
                self.send_header("Content-Length", "0" if nobody and n is None else n)
                self.end_headers()
                while not nobody:
                    chunk = r.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            else:                                       # streaming (SSE): pass each piece on as it comes
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except OSError:                                 # BrokenPipe / ConnectionReset / (Windows) ConnectionAborted
            self.close_connection = True                # the agent hung up: closing ours makes llama-server stop generating
        finally:
            conn.close()

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = handle_any


def _od_limit(name, default):
    """CLEANUP-1736 critic F10 (main 12-25, rule 6): every listener limit has an override. Unset or not a whole number: the default;
    0 or less: no limit (None)."""
    v = os.environ.get(name, "").strip()
    if not v:
        return default
    try:
        n = int(v)
    except ValueError:
        print(f"moe-cache on-demand: {name}={v!r} is not a whole number: the default {default} is used", file=sys.stderr)
        return default
    return n if n > 0 else None


_NO_LIMIT = 1 << 30      # a semaphore that never runs out, for a limit set to 0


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
    say(f"on-demand: model {c['model']}  options {' '.join(c.get('args', [])) or '-'}  port {c.get('port', 8080)}  idle stop {c.get('idle', 15):g} min")
    for e in c.get("extra") or []:
        say(f"on-demand: also {model_alias(e['model'], e.get('args', []))}: {e['model']}  options {' '.join(e.get('args', [])) or '-'}")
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


def on_demand(argv):
    ap = argparse.ArgumentParser(prog="moe_cache.py on-demand", allow_abbrev=False, description=__doc__.split("\n\n")[0],
                                 epilog="Any other option goes to `moe_cache.py server` (for example --ram 20, --mtp, --fast, --llama-server PATH); "
                                        "--agent is always on. The choice is kept in " + CHOICE_FILE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="model to serve (remembered; leave out to use the remembered one)")
    ap.add_argument("--port", type=int, help="the agents' port (default 8080; remembered)")
    ap.add_argument("--idle", type=float, help="stop the model after this many minutes without a request (default 15; remembered)")
    ap.add_argument("--idle-release", type=float, help="before that, give the expert cache's RAM back after this many minutes without a request "
                                                      "(the server keeps running, the next request needs no restart; default 5, 0 = off; remembered)")
    ap.add_argument("--concurrent", action="store_true", help="PROTOTYPE: keep all added models running at once, each with a fixed share of the memory cap, "
                                                            "the VRAM and its own CPU cores (default off: one at a time; not speed-tested; remembered)")
    ap.add_argument("--peers", action="store_true", help="PROTOTYPE, with --concurrent: the servers also trade memory at run time (a quiet one gives to a busy one) "
                                                       "through a folder of small status files; their share above is the start size (default off; remembered)")
    ap.add_argument("--start-timeout", type=int, default=900, help="seconds to wait for the model to load")
    ap.add_argument("--install-autostart", action="store_true", help="start the listener at login (systemd --user unit / Windows Startup folder)")
    ap.add_argument("--remove-autostart", action="store_true", help="undo --install-autostart and stop the listener")
    ap.add_argument("--remember-only", action="store_true", help="check and remember MODEL and its options, then return (no listener is started; the control page uses this, then runs the listener itself)")
    ap.add_argument("--stop", action="store_true", help="stop a running listener (and its model)")
    ap.add_argument("--status", action="store_true", help="print the remembered choice and whether the listener runs")
    ap.add_argument("--forget-key", action="store_true", help="remembering a default without --api-key keeps the custom key of an earlier one (a port or idle change "
                                                             "must not lock the agents out); this forgets it, and the launcher's own agent key applies again")
    ap.add_argument("--add", action="store_true", help="add MODEL as another model (the default stays); a request's \"model\" picks it")
    ap.add_argument("--remove", metavar="NAME", help="forget an added model (its name as /v1/models lists it)")
    extra = []
    if "--" in argv:
        i = argv.index("--"); argv, extra = argv[:i], argv[i:]
    a, rest = ap.parse_known_args(model_first(argv))
    srv = None
    if a.remove_autostart:
        return remove_autostart()
    if a.stop:
        return 0 if stop_running() else (say("on-demand: no listener is running") or 1)
    c = load_choice()
    if not c and not a.model and not (a.remove or a.add or a.status or rest or extra):
        from moe_cache_pick import picked           # the model `moe_cache.py pick --apply` chose (bin/moe_cache_pick.py)
        p = picked()
        if p:
            a.model, rest = p[0], ["--ctx", str(p[1])]
            say(f"on-demand: no model given: using the picked one, {os.path.basename(p[0])} (context {p[1]}; moe_cache.py pick)")
    if a.remove:
        if not c:
            raise SystemExit("no model chosen yet: moe_cache.py on-demand MODEL.gguf [launcher options]")
        keep = [e for e in c.get("extra") or [] if model_alias(e["model"], e.get("args", [])) != a.remove]
        if len(keep) == len(c.get("extra") or []):
            raise SystemExit(f"no added model named {a.remove} (the default {model_alias(c['model'], c.get('args', []))} is replaced, not removed: "
                             "on-demand MODEL.gguf)")
        c["extra"] = keep
        save_choice(c)
        say(f"on-demand: forgot {a.remove}; restart the listener to use the change")
        return 0
    if not (a.add or a.status or a.install_autostart):
        # bind before the option check below (a launcher dry run: 16 s on a Windows PC): the OS accepts connections into the backlog from
        # now on, so an agent that connects meanwhile is not refused; its request is answered once serve_forever runs
        port = a.port or (c or {}).get("port") or 8080
        if mc.port_busy(port):
            raise SystemExit(f"port {port} is already in use (another server, or on-demand already runs: moe_cache.py on-demand --status)")
        if not a.remember_only:
            srv = Server(("127.0.0.1", port), Handler)
    if a.remember_only and not a.model:
        raise SystemExit("--remember-only needs the model: moe_cache.py on-demand MODEL.gguf [options] --remember-only")
    if a.add and not a.model:
        raise SystemExit("give the model to add: moe_cache.py on-demand MODEL.gguf [options] --add")
    if a.add and not c:
        raise SystemExit("choose the default model first: moe_cache.py on-demand MODEL.gguf [options]; then add others with --add")
    if a.model or rest or extra:
        if not a.model:
            raise SystemExit("give the model first: moe_cache.py on-demand MODEL.gguf [options]")
        bad = [x for x in rest if x.split("=")[0] in OWN]
        if bad:
            raise SystemExit(f"on-demand sets {', '.join(sorted(set(bad)))} itself (the agents' port is on-demand's --port)")
        model = os.path.abspath(a.model)
        if not os.path.isfile(model):
            raise SystemExit(f"model file not found: {a.model}")
        args = rest + extra
        ukey = mc.take_api_key_from_args(args)       # AUD-029: the key goes to a 0600 file and the environment, never into on-demand.json or an argument list
        env = {k: os.environ[k] for k in ("LLAMA_SERVER", "MOE_CACHE_LIB") if os.environ.get(k)}   # autostart has no shell environment
        # check the options now (the launcher's plan, --plan-json, reads the model's header and refuses what it would refuse at start) rather than on the first agent request
        r = subprocess.run(LAUNCHER + [model, "--agent", "--plan-json", "--port", "1"] + args, capture_output=True, text=True,
                           env=dict(os.environ, **dict(env, **({"LLAMA_API_KEY": ukey} if ukey else {}))), timeout=600)
        if r.returncode:
            raise SystemExit("the launcher refused these options:\n" + on_demand_usage_hint((r.stderr or r.stdout).strip()[-1500:]))
        # the dry run does not start llama-server: check it exists now, not at the first agent request (a 503 then; audit 2026-10-29 A1), and
        # keep its full path, since autostart has no shell PATH
        ls = last_llama_server_arg(args) or env.get("LLAMA_SERVER") or mc.default_llama_server()      # the LAST --llama-server wins, as in the launcher
        found = ls if os.path.isfile(ls) else mc.shutil.which(ls)
        if not found:
            raise SystemExit(f"llama-server not found: {ls} (looked: {mc.ls_looked()}). Pass --llama-server PATH (after the model)" +
                             (r' or set it once: setx LLAMA_SERVER "C:\path\to\llama-server.exe" and open a new window' if mc.WINDOWS else " or set LLAMA_SERVER"))
        if "--llama-server" not in " ".join(args):
            env["LLAMA_SERVER"] = os.path.abspath(found)
        else:
            args = absolute_llama_server(args, found)       # the login autostart has another working folder: a relative path typed here would not be found there
        if a.add:
            alias = model_alias(model, args)
            if alias == model_alias(c["model"], c.get("args", [])):
                raise SystemExit(f"{alias} is already the default model (give the second one another file or -- --alias NAME)")
            c["extra"] = [e for e in c.get("extra") or [] if model_alias(e["model"], e.get("args", [])) != alias] + [{"model": model, "args": args, "env": env}]
            c.update({k: v for k, v in (("port", a.port), ("idle", a.idle)) if v})
            if a.idle_release is not None:
                c["idle_release"] = a.idle_release
            save_choice(c)
            say(f"on-demand: added {alias} ({os.path.basename(model)}) with {' '.join(args) or 'the default options'}; the default stays "
                f"{model_alias(c['model'], c.get('args', []))}. One model runs at a time; restart the listener to use the change")
            return 0
        else:
            old = c or {}
            if ukey:
                save_custom_key(ukey)
            elif a.forget_key:
                try:
                    os.unlink(CUSTOM_KEY_FILE)       # SERVER-624: only when asked; a new start without --api-key keeps the earlier custom key
                except OSError:
                    pass
            c = {"model": model, "args": args, "env": env, "port": a.port or old.get("port", 8080), "idle": a.idle or old.get("idle", 15),
                 "idle_release": old.get("idle_release", 5) if a.idle_release is None else a.idle_release}
            save_choice(c)
            say(f"on-demand: remembered {os.path.basename(model)} with {' '.join(args) or 'the default options'} ({CHOICE_FILE})"
                + (f"; the added models ({', '.join(model_alias(e['model'], e.get('args', [])) for e in old.get('extra') or [])}) are forgotten"
                   if old.get("extra") else ""))
        if a.remember_only:
            return 0
    elif not c and a.status:
        return status(None)          # --status with nothing chosen is an answer, not an error
    elif not c:
        from moe_cache_pick import pick_missing
        raise SystemExit("no model chosen yet: moe_cache.py on-demand MODEL.gguf [launcher options] (" +
                         (pick_missing() or "or let moe_cache.py pick choose one") + ")")
    elif a.port or a.idle or a.idle_release is not None:
        c.update({k: v for k, v in (("port", a.port), ("idle", a.idle)) if v})
        if a.idle_release is not None:
            c["idle_release"] = a.idle_release
        save_choice(c)
    if a.concurrent and c and not c.get("concurrent"):
        c["concurrent"] = True
        save_choice(c)
        say("on-demand: --concurrent (PROTOTYPE) remembered: the added models run at the same time, each with its own share of RAM, VRAM and CPU cores")
    if a.peers and c and not c.get("peers"):
        c["peers"] = True
        save_choice(c)
        say("on-demand: --peers (PROTOTYPE) remembered: with --concurrent the servers trade memory at run time")
    if a.status:
        return status(c)
    if a.install_autostart:
        return install_autostart()
    if sys.stdout is None:          # pythonw (Windows autostart) has no console: keep the start/stop lines in a file
        os.makedirs(mc.CACHE_DIR, exist_ok=True)
        sys.stdout = sys.stderr = open(LISTENER_LOG, "a", encoding="utf-8", buffering=1)
    port = c.get("port", 8080)
    if not WINDOWS:
        os.umask(0o077)
    b = Pool([Backend(e, idle_min=c.get("idle", 15), start_timeout=a.start_timeout, release_min=c.get("idle_release", 5)) for e in [c] + list(c.get("extra") or [])],
             concurrent=bool(c.get("concurrent")) and len(c.get("extra") or []) > 0, peers=bool(c.get("peers")))
    srv = serve(b, port, srv=srv)
    write_pid_file(port)
    d = b.bs[0]
    log(f"listening on http://127.0.0.1:{port}/v1 for {', '.join(x.alias for x in b.bs)} (context {d.ctx}); the model starts on the first request "
        f"and stops after {d.idle / 60:g} idle min" + (("; all models at once (--concurrent, prototype)" if b.concurrent else "; one model at a time") + ", the request's model name picks it" if len(b.bs) > 1 else "")
        + ". Connect agents: moe_cache.py connect hermes|opencode --write")
    def bye(sig, frame):
        raise KeyboardInterrupt
    if not WINDOWS:
        signal.signal(signal.SIGTERM, bye)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        try:
            b.stop("the listener was stopped")
        except RuntimeError:
            pass      # a stop/swap already in progress holds the server lock — its own thread finishes that stop
        try:
            if open(PID_FILE, encoding="utf-8").read().split()[0] == str(os.getpid()):
                os.remove(PID_FILE)
        except OSError:
            pass
    return 0
