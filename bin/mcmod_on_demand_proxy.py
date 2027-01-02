# mcmod_on_demand_proxy: part of bin/moe_cache_on_demand.py (clock, log, choice and key files, model facts, backend, pool and request handler; CLEANUP-1709 P1), run into its globals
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
STOP_WORST_S = 60 + ((30 + mc.ROOM_SETTLE_S) if WINDOWS else 0) + 5      # the longest a normal stop holds the server lock: p.wait(60), plus on Windows the 30 s usage-profile save and the ROOM_SETTLE_S wait for llama-server to end (LAUNCHER-1861 (b): _settle_child holds the lock while it waits, and it waits only on Windows), plus a beat
LOAD_STOP_GRACE = 15         # SERVER-836: seconds a stop() during a model load waits after SIGTERM before it kills the launcher (not on macOS)
CUSTOM_KEY_FILE = os.path.join(mc.CACHE_DIR, "on-demand.key")      # the --api-key given with the default model (mode 0600)
HF_TOKEN_FILE = os.path.join(mc.CACHE_DIR, "on-demand.hf")         # TOOLS-1901: the --hf-token given after `--` (mode 0600); the model server gets it as HF_TOKEN
SECRET_FLAGS = ("--api-key", "--hf-token")
LISTENER_LOG = os.path.join(mc.CACHE_DIR, "on-demand-listener.log")   # the listener's own lines when it has no console (Windows)
LAUNCHER = [mc.python_cmd(), os.path.join(mc.HERE, "bin", "moe_cache.py"), "server"]     # tests replace it with a fake server
UNIT = "moe-cache-on-demand.service"
LINK = "moe-cache on-demand.lnk"
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade", "host",
       "content-length"}
OWN = ("--port", "--agent", "--dry-run", "--plan-json", "--open")      # options the listener sets itself


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S") + " njae on-demand: " + msg, flush=True)


def load_choice():
    try:
        c = json.load(open(CHOICE_FILE, encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError) as e:
        log_once(f"{CHOICE_FILE} could not be read ({e.__class__.__name__}): ignored; the next save writes a new one")
        return None
    return migrate_choice(c)


_LOGGED_ONCE = set()


def log_once(msg):
    """One line per process for a message that would repeat at every load (the listener loads the choice at every model start)."""
    if msg not in _LOGGED_ONCE:
        _LOGGED_ONCE.add(msg)
        log(msg)


def idle_stops(seconds):
    """What the model does when idle, as a verb phrase: 'stops after 15 min idle', or 'never stops when idle' for the infinite idle time (--idle inf). -0 reads as 0."""
    return "never stops when idle" if math.isinf(seconds) else f"stops after {seconds / 60 + 0.0:g} min idle"


def _is_port(v):
    return isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 65535


def _is_minutes(v):
    """Minutes: a number >= 0; infinity means never stop (as in every earlier version). NaN, negatives, bools and an int too big for a float (it would overflow `idle / 60`) are not."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        f = float(v)
    except OverflowError:
        return False
    return f == f and f >= 0


def _mentions_key(v):
    return "--api" in str(v) or "API_KEY" in str(v)


def _clean_fields(e, where, problems, risk, converted):
    """A copy of the choice entry e with each field of the wrong type dropped (the entry needs a string "model": checked by the caller). args = a list of words: a number word is read
    as its text (a whole number without ".0"), any other word that is not text is dropped alone (and an --api-key left without its value with it), a value that is no list is dropped
    whole; env = an object of text; seen = an object of objects; port = a whole number 1-65535; idle and idle_release = minutes (>= 0, infinity = never stop); concurrent and peers =
    true or false. null means unset. Each drop adds a phrase to problems, each number read as text one to converted; when what was dropped mentions an API key, risk gets a mark."""
    out = dict(e)
    for k in [k for k in ("args", "env", "seen", "port", "idle", "idle_release", "concurrent", "peers") if k in out]:
        v = out[k]
        if v is None:
            del out[k]
        elif k == "args":
            if not isinstance(v, list):
                problems.append(f"{where}'args' is not a list of words")
                risk.append(_mentions_key(v))
                del out[k]
                continue
            words = []
            for i, w in enumerate(v, 1):
                if isinstance(w, str):
                    words.append(w)
                elif isinstance(w, (int, float)) and not isinstance(w, bool) and (isinstance(w, int) or math.isfinite(w)):
                    converted.append(f"{where}word {i} of 'args'")
                    words.append(str(int(w)) if isinstance(w, float) and w.is_integer() and abs(w) < 1e15 else str(w))
                else:
                    problems.append(f"{where}word {i} of 'args' is not text: dropped")
                    risk.append(_mentions_key(w))
                    if words and words[-1].startswith("--api") and "--api-key".startswith(words[-1]):
                        problems.append(f"{where}the {words.pop()} before it has no value: dropped")
                        risk.append(True)
            out[k] = words
        else:
            ok, what = {"env": (lambda v: isinstance(v, dict) and all(isinstance(a, str) and isinstance(b, str) for a, b in v.items()), "an object of text"),
                        "seen": (lambda v: isinstance(v, dict) and all(isinstance(b, dict) for b in v.values()), "an object of objects"),
                        "port": (_is_port, "a port number (1-65535)"), "idle": (_is_minutes, "a number of minutes (0 or more)"),
                        "idle_release": (_is_minutes, "a number of minutes (0 or more)"),
                        "concurrent": (lambda v: isinstance(v, bool), "true or false"), "peers": (lambda v: isinstance(v, bool), "true or false")}[k]
            if not ok(v):
                problems.append(f"{where}'{k}' is not {what}")
                risk.append(_mentions_key(v))
                del out[k]
            elif k in ("idle", "idle_release"):
                out[k] = float(v)               # never an int: nothing downstream (idle * 60, idle / 60) can overflow
    return out


def clean_choice(c):
    """The single validator of the saved choice file: what the listener and every command may use, or None. The file is hand-editable, so every field is checked (see
    _clean_fields): the choice and each added model need a non-empty string "model", extra is a list. Anything else is dropped (the entry, the field or the word), with ONE line
    saying what was dropped; it is left out of the file when the file is next saved (the key move, --add, --port, the first model start ...). A number among the options is read
    as text (the line says so). When what was dropped mentions an API key, the key is never used, and the cleaned file is written at once (the line says whether that worked)."""
    if not isinstance(c, dict) or not isinstance(c.get("model"), str) or not c.get("model"):
        why = "not a JSON object" if not isinstance(c, dict) else "no model file name"
        line = f"{CHOICE_FILE} does not hold a choice ({why}): ignored"
        if _mentions_key(c):
            kept = {k: v for k, v in c.items() if k not in ("args", "extra") and not _mentions_key((k, v))} if isinstance(c, dict) else {}
            try:
                save_choice(kept)
                line += "; a possible API key in it is not used and was removed from the file"
            except (OSError, RecursionError, ValueError):
                line += "; a possible API key in it is not used, but the file could not be rewritten: the key stays in it"
        log_once(line)
        return None
    problems, risk, converted = [], [], []
    out = _clean_fields(c, "", problems, risk, converted)
    if "extra" in out:
        raw = out["extra"]
        if raw is not None and not isinstance(raw, list):
            problems.append("'extra' is not a list")
            risk.append(_mentions_key(raw))
            raw = []
        good = []
        for n, e in enumerate(raw or [], 1):
            if not isinstance(e, dict) or not isinstance(e.get("model"), str) or not e.get("model"):
                problems.append(f"entry {n} of 'extra' is not an added model")
                risk.append(_mentions_key(e))
                continue
            good.append(_clean_fields(e, f"entry {n} of 'extra': ", problems, risk, converted))
        out["extra"] = good
    if problems or converted:
        line = ""
        if problems:
            line = f"{CHOICE_FILE} holds options on-demand cannot use: ignored, and left out of the file when it is next saved: " + "; ".join(problems)
        if converted:
            line += ("; and " if line else f"{CHOICE_FILE} holds ") + "numbers among its options, read as text and written as text when the file is next saved: " + "; ".join(converted)
        if any(risk):
            try:
                save_choice(out)
                line += " (a possible API key in what was dropped is not used; the file is rewritten now)"
            except (OSError, RecursionError, ValueError):
                line += " (a possible API key in what was dropped is not used, but the file could not be rewritten: it stays in it)"
        log_once(line)
    return out


def migrate_choice(c):
    """F4: a default choice saved before the key moved to its own file (or with a shortened --api KEY) holds the key in on-demand.json in plain text: move it to the 0600 key
    file and write the choice without it, once, saying so (never a key value in a line). A different key already in the key file is replaced, and the warning is printed straight
    after the key file is written (before the choice is): the key in the choice is the one given last, the one the model server was started with. An added model's key is dead
    data (every backend uses the default's key): it is dropped from the file. When the files cannot be written the key stays where it is, one line says so (once per process), and
    the next load tries again."""
    c = clean_choice(c)
    if c is None:
        return None
    try:
        args = saved_launcher_args(c.get("args") or [])      # shortened flags written out first: --api KEY is a key
        key = take_choice_key(args)
        token = take_choice_key(args, "--hf-token")
        extra, dead = [], False
        for e in c.get("extra") or []:
            eargs = saved_launcher_args(e.get("args") or [])
            dead = bool(take_choice_key(eargs)) or dead
            token = take_choice_key(eargs, "--hf-token") or token
            extra.append(dict(e, args=eargs))
        if not key and not dead and not token:
            return c
        if key:
            old = custom_key()
            save_custom_key(key)
            if old and old != key:
                log(f"WARNING: {CUSTOM_KEY_FILE} held a different API key; it is replaced by the key given last, the one the model server was started with")
        if token:
            save_hf_token(token)
        c = dict(c, args=args, **({"extra": extra} if "extra" in c else {}))
        save_choice(c)
        if token:
            log(f"moved the Hugging Face token saved in {CHOICE_FILE} to {HF_TOKEN_FILE}")
        if key:
            log(f"moved the API key saved in {CHOICE_FILE} to {CUSTOM_KEY_FILE}")
        if dead:
            log(f"removed the API key of an added model from {CHOICE_FILE} (the default model's key is used for every model)")
    except (OSError, RecursionError, ValueError) as e:
        log_once(f"could not rewrite {CHOICE_FILE} or {CUSTOM_KEY_FILE} to take an API key out of the saved options ({e.__class__.__name__}); it stays there and the move is tried again at the next load")
    return c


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


def save_hf_token(k):
    """TOOLS-1901: a user-given --hf-token is kept here (mode 0600), not in on-demand.json, not in any argument list and not in any printed line."""
    write_private(HF_TOKEN_FILE, k + "\n")


def hf_token():
    try:
        return open(HF_TOKEN_FILE, encoding="utf-8").read().strip()
    except OSError:
        return ""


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
    """AGENTS-061 (NJAE_PROMPT_PROGRESS=1, default off): a streaming request that does not say otherwise gets "return_progress": true, so llama-server sends a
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
        self.args = saved_launcher_args(choice.get("args", []))      # N2: a choice saved before shortened flags were expanded (--api KEY, --por N) is read as the launcher reads it
        self.share_args, self.llama_args = [], []        # set by Pool.go_concurrent (MM1)
        self.key = take_choice_key(self.args) or custom_key() or mc.stored_key(create=True)       # a configured custom key is THE key (listener and backend)
        self.hf_token = take_choice_key(self.args, "--hf-token") or hf_token()       # TOOLS-1901: never on the model server's command line
        self.lock = threading.Lock()             # held while starting / stopping
        self.count = threading.Lock()
        self.p, self.port, self.state, self.active, self.last, self.t0 = None, None, "idle", 0, _clock(), 0.0
        self.profile = None
        self.stop_asked = False                  # SERVER-836: set by stop() when it ended a model load
        self.alias = model_alias(choice["model"], self.args)      # F3: the expanded args (an old --ct 32768 is --ctx)
        self.ctx = model_ctx(self.args)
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
        self.log(f"starting {os.path.basename(self.c['model'])} (first request: {why}; the model {idle_stops(self.idle)})")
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
                    v = json.loads(body)
                except ValueError:
                    continue
                if isinstance(v, dict):              # TOOLS-1912 (N4): the next load drops anything but an object, so a list or a number is not kept
                    seen[path] = v
        if seen and seen != self.seen:
            self.seen = self.c["seen"] = seen
            try:
                c = load_choice()
                for e in ([c] + list(c.get("extra") or [])) if c else []:
                    if e.get("model") == self.c["model"] and e.get("args") == self.c.get("args"):
                        e["seen"] = seen
                        save_choice(c)
                        break
            except (OSError, RecursionError, ValueError):
                pass

    def _life(self, port, got, ready):
        env = dict(os.environ)
        env.update(self.c.get("env") or {})
        env["LLAMA_API_KEY"] = self.key          # the same key the listener checks
        if self.hf_token:                        # TOOLS-1901: the model server reads it from HF_TOKEN. The token the user gave wins, as in the dry run of the command
            if env.get("HF_TOKEN") and env["HF_TOKEN"] != self.hf_token:
                self.log("the Hugging Face token given with --hf-token replaces a different HF_TOKEN from the environment")
            env["HF_TOKEN"] = self.hf_token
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

    def _settle_child(self, kid):
        """LAUNCHER-1861 (b): after a stop, wait for the stopped llama-server child to end: the Windows job object kills it asynchronously when the launcher is
        terminated, so the launcher process having ended says nothing about it, and a start that follows within seconds would otherwise count the GPU memory
        it still holds among the other programs' and plan with far too little room. Windows only: on Linux and macOS pid_alive (os.kill(pid, 0)) answers true
        for an unreaped zombie, so a non-reaping init (a container, WSL) would make every stop wait the full limit, and there llama-server dies with its
        launcher (Linux PR_SET_PDEATHSIG) once the launcher has been waited for, so there is nothing left to wait for. -> the text for the stop log line
        ('' without a wait); a child still alive at the limit gets its own line."""
        if not kid or not WINDOWS or not (mc.ROOM_SETTLE_S > 0):
            return ""
        s = mc.wait_pid_gone(kid, mc.ROOM_SETTLE_S)
        if s is None:
            self.log(f"llama-server (pid {kid}) was still running {mc.ROOM_SETTLE_S:g} s after the stop; the next start may plan with less GPU memory")
            return ""
        return f"; waited {s:.1f} s for llama-server (pid {kid}) to end" if s > 0.5 else ""

    def _stop_locked(self, reason):
        p = self.p
        if p is None or p.poll() is not None:
            self.state = "idle"
            return
        try:
            from moe_cache_ui import child_pid       # LAUNCHER-1861 (b): read before the stop, while the launcher still runs (the child is found through its pid)
            kid = child_pid(p.pid)
        except Exception:
            kid = None
        self.state = "stopping"
        if WINDOWS and stopevent.request_stop(p.pid, timeout=45, proc=p):
            pass                                 # LAUNCHER-1765: the launcher stopped itself (save request, server stop, its exit work)
        elif WINDOWS:
            # an older launcher (no stop event) or one that did not end in 45 s: ask for the usage profile, then TerminateProcess as before
            try:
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
        extra = self._settle_child(kid)          # LAUNCHER-1861 (b): before "idle", so a start that follows at once plans against a card that is really free
        self.state = "idle"
        self.log(f"stopped ({reason}) after {(_clock() - self.t0) / 60:.1f} min; the memory is free until the next request" + extra)

    def stop(self, reason):
        if not self.lock.acquire(timeout=5):
            # SERVER-836: a model load holds the lock for up to start_timeout (minutes): end the loading process instead of waiting for it; the start loop sees it end
            p = self.p
            if self.state == "starting" and p is not None and p.poll() is None:      # only a load: a stop already in progress (graceful, may save the usage profile) is left to finish
                self.stop_asked = True
                try:
                    from moe_cache_ui import child_pid       # LAUNCHER-1861 (b): as in _stop_locked, read before the stop, while the launcher still runs
                    kid = child_pid(p.pid)
                except Exception:
                    kid = None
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
                self.log(f"stopped while the model was loading ({reason})" + self._settle_child(kid))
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
                     f"(the model {idle_stops(self.idle)})")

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
        if self.concurrent:
            with self.lock:
                b.busy(+1)
        else:
            with self.lock:
                for o in self.bs:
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
                return self.reply(200, f"njae on-demand: {', '.join(b.alias for b in pool.bs)}, {pool.state}. Agents: base URL "
                                       f"http://{self.headers.get('Host')}/v1 with the API key from `njae key`.\n", "text/plain; charset=utf-8")
            return self.reply(401, {"error": {"message": "Invalid API Key", "type": "authentication_error", "code": 401}})
        self.charged = 0
        if not self.server.slots.acquire(blocking=False):
            self.close_connection = True
            return self.reply(503, {"error": {"message": "too many concurrent requests"}})
        try:
            return self.forward(pool, path)
        finally:
            self.release_body()
            self.server.slots.release()

    def release_body(self):
        if self.charged:
            with self.server.budget_lock:
                self.server.body_bytes -= self.charged
            self.charged = 0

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
            body_box = [data]; del data
            self.proxy(port, body_box)
        finally:
            b.busy(-1)

    def proxy(self, port, body_box):
        data, body_box[0] = body_box[0], None
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        if data is not None:
            hdrs["Content-Length"] = str(len(data))
        try:
            conn.request(self.command, self.path, body=data, headers=hdrs)
            data = None; self.release_body()
            r = conn.getresponse()
        except OSError as e:
            data = None; self.release_body(); conn.close()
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
        print(f"njae on-demand: {name}={v!r} is not a whole number: the default {default} is used", file=sys.stderr)
        return default
    return n if n > 0 else None


_NO_LIMIT = 1 << 30      # a semaphore that never runs out, for a limit set to 0
