# mcinc_net: part of bin/moe_cache.py (memory for the server, MTP wrappers, HTTP, key, pid ownership, ports, jobs, parent death; CLEANUP-1697 P4), run into its globals
def mem_for_server(ram_gb):
    """Bytes the server may use: --ram (GB), else the cgroup limit, else available RAM; never above mem_cap(); None when unknown."""
    cap = mem_cap()
    v = _mem_for_server(ram_gb)
    return min(v, cap) if v and cap else (v or cap)


def mem_available_now():
    """Bytes of RAM the system has free now (Windows: ullAvailPhys; Linux: MemAvailable), never the cgroup limit; None when unknown."""
    if WINDOWS:
        return win_memory()[1]
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024.0
    except (OSError, ValueError):
        pass
    return None


def cgroup_mem_limit(proc_cgroup="/proc/self/cgroup", root="/sys/fs/cgroup"):
    """Smallest memory limit in bytes of this process's cgroup AND its parents (a limit set on a systemd slice or a docker parent applies to a leaf that
    says "max"), cgroup v2 memory.max and memory.high (systemd's MemoryMax and MemoryHigh; SERVER-005: the cache is sized to stay below the soft limit too, or
    the kernel starts reclaiming it), cgroup v1 memory.limit_in_bytes; None when nothing limits it. The paths are arguments for tests/cgroup_test.py."""
    try:
        lines = open(proc_cgroup, encoding="utf-8").read().strip().splitlines()
    except OSError:
        return None
    best = None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) < 3:
            continue
        hier, ctrl, rel = parts
        if hier == "0" and ctrl == "":
            base, names = root, ("memory.max", "memory.high")
        elif "memory" in ctrl.split(","):
            base, names = os.path.join(root, "memory"), ("memory.limit_in_bytes",)
        else:
            continue
        d = rel or "/"
        while True:
            for name in names:
                try:
                    v = open(os.path.join(base, d.lstrip("/"), name), encoding="utf-8").read().strip()
                except OSError:
                    v = ""
                if v.isdigit() and int(v) < 2**60:            # v1 says 9223372036854771712 for "no limit"; "max" is not a number
                    best = int(v) if best is None else min(best, int(v))
            if d in ("/", ""):
                break
            d = os.path.dirname(d.rstrip("/")) or "/"
    return best


def _mem_for_server(ram_gb):
    if ram_gb:
        return float(ram_gb) * 1e9
    if WINDOWS:
        return win_memory()[1]      # found on the MSI Claw: /proc does not exist there, so stock-vs-plugin could not be decided without --ram
    lim = cgroup_mem_limit()
    if lim:
        return float(lim)
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024.0
    except (OSError, ValueError):
        pass
    return None


def parse_cpus(text):
    out = []
    for part in text.strip().split(","):
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return out


def split_equals_flags(extra):
    """Review finding 1/2: the checks on the flags after `--` (arg_after, -ngl, --cache-ram, --host ...) compare whole tokens, so `--host=0.0.0.0` was invisible to them
    (the bind gate and the forced API key were skipped). Splits `--name=value` (long flags only) into `--name value`, once, where the arguments after `--` are read;
    every later check and the command llama-server gets then see one form. Short flags (-c=1) are left alone. Known limit: a VALUE that itself looks like `--name=text` (e.g. `-r "--stop=1"`) would be split too; llama.cpp takes such a value only after its flag, which is rare. Same for a bare VALUE token like `--alias --my_model`: its `_` is also rewritten to `-` here, which llama.cpp never does to values (critic N1)."""
    out = []
    for x in extra:
        m = re.match(r"^(--[A-Za-z][A-Za-z0-9_-]*)=(.*)$", x, re.S)
        if m:
            out += [m.group(1).replace("_", "-"), m.group(2)]
        elif re.match(r"^--[A-Za-z][A-Za-z0-9_-]*$", x):
            out.append(x.replace("_", "-"))      # LAUNCHER-1692 (outside review): llama.cpp's arg parser turns every "_" of a "--" argument into "-" (common/arg.cpp, std::replace), so --override_tensor IS --override-tensor: every check here must see the one spelling
        else:
            out.append(x)
    return out


def flag_positions(args):
    """The indexes of args that are flags or words, not the value of a llama-server flag before them (LAUNCHER-1464 follow-up, R22): in
    `--alias -c 8192` the -c is --alias's value. A flag of LLAMA_VALUE_FLAGS takes the next token whatever it looks like, as llama.cpp does."""
    out, skip = set(), False
    for i, a in enumerate(args):
        if skip:
            skip = False
            continue
        out.add(i)
        skip = a in LLAMA_VALUE_FLAGS
    return out


def arg_after(args, *names):
    """The value of the last of these flags in args: `-ub 512`, or for a long name also `--ubatch-size=512` (llama.cpp takes both; DeepSeek ab0493e3 item 5)."""
    v = None
    pos = flag_positions(args)
    for i, a in enumerate(args):
        if a in names and i + 1 < len(args) and i in pos:
            v = args[i + 1]
        elif isinstance(a, str) and a.startswith("--") and "=" in a and a.split("=", 1)[0] in names:
            v = a.split("=", 1)[1]
    return v


# ---- MTP decisions: bin/moe_cache_draft.py (CLEANUP-812 part 2); the moved functions this file calls keep a thin wrapper here ----

def draft_memory_line(tuned):
    return _draft_mod().draft_memory_line(tuned)


def draft_ub_of(args, ls=None):
    return _draft_mod().draft_ub_of(args, ls)


def draft_ub_zero_source(extra=()):
    return _draft_mod().draft_ub_zero_source(extra)


def mtp_args(want, agent, ls, model, extra, exact=False, dense=None, tier=False, stock=False):
    return _draft_mod().mtp_args(want, agent, ls, model, extra, exact, dense, tier, stock)


def mtp_forecast(ctx, dense=False, layers_lost=0, ram_gib_off=0.0, ram_gib_on=0.0, weights_gib=0.0):
    return _draft_mod().mtp_forecast(ctx, dense, layers_lost, ram_gib_off, ram_gib_on, weights_gib)


def mtp_forecast_line(fc, ctx, dense):
    return _draft_mod().mtp_forecast_line(fc, ctx, dense)


def mtp_forecast_moe(ctx, t_on, t_off):
    return _draft_mod().mtp_forecast_moe(ctx, t_on, t_off)


def mtp_off_advice(cmd, env=None, launcher_added=False):
    return _draft_mod().mtp_off_advice(cmd, env, launcher_added)


def mtp_sidecar(model):
    return _draft_mod().mtp_sidecar(model)


def mtp_sidecar_planned(want, model, extra, exact):
    return _draft_mod().mtp_sidecar_planned(want, model, extra, exact)


def mtp_will_run(a, ls, model, extra, dense=False):
    return _draft_mod().mtp_will_run(a, ls, model, extra, dense)


def server_has_draft_ub(ls):
    return _draft_mod().server_has_draft_ub(ls)


def user_draft_spec(a, extra, model, ls=None):
    return _draft_mod().user_draft_spec(a, extra, model, ls)


def bind_host(extra):
    """SECURITY-1231: the address llama-server will listen on: --host after `--` (the command line wins in llama-server), else LLAMA_ARG_HOST from the environment, else "" (its own default 127.0.0.1)."""
    return arg_after(extra, "--host") or os.environ.get("LLAMA_ARG_HOST", "").strip()


def bind_host_source(extra):
    """Where bind_host() took its value from, for the messages (R19: say the source)."""
    return "--host" if arg_after(extra, "--host") else "LLAMA_ARG_HOST"


def adopt_user_flags(extra):
    """Flags the launcher also sets, when the user gives them after `--`: llama-server takes the user's (the last one wins), so the plan, the health
    checks and the VRAM maths must use the same value. -> ({"port": int, "ctx": int, "ncmoe": str} for the ones found as plain numbers, extra without
    them: the launcher puts the value back itself). A value that is not a plain positive number (-c 0 = the model's own length) is left alone."""
    found, keep, i = {}, [], 0
    names = {"--port": "port", "-c": "ctx", "--ctx-size": "ctx", "--n-cpu-moe": "ncmoe", "-ncmoe": "ncmoe"}
    pos = flag_positions(extra)             # a -c that is another flag's value (--alias -c) is not adopted (LAUNCHER-1464 follow-up)
    while i < len(extra):
        key = names.get(extra[i]) if i in pos else None
        if key and i + 1 < len(extra) and re.fullmatch(r"[0-9]+", extra[i + 1]) and (int(extra[i + 1]) > 0 or key == "ncmoe"):
            found[key] = int(extra[i + 1]) if key != "ncmoe" else str(int(extra[i + 1]))
            i += 2
            continue
        keep.append(extra[i])
        i += 1
    return found, keep


_HTTP_OPENERS = None
_HTTP_OPENERS_LOCK = _thread.allocate_lock()      # _thread is built in: no import cost at start


def _http_opener(direct):
    """Build the no-redirect urllib openers lazily on first HTTP call so cold startup skips importing urllib.request/ssl/email. Built once, under a lock (threads
    call http() at the same time); the launcher builds them in the main thread first (preload_lazy) so no thread is inside OpenSSL at exit."""
    global _HTTP_OPENERS
    if _HTTP_OPENERS is not None:
        return _HTTP_OPENERS[1 if direct else 0]
    with _HTTP_OPENERS_LOCK:
        if _HTTP_OPENERS is not None:
            return _HTTP_OPENERS[1 if direct else 0]
        class _NoRedirect(urllib.request.HTTPRedirectHandler):
            """urllib copies the Authorization header (our API key) onto a redirect to another host; a redirect is returned as the answer instead."""
            def redirect_request(self, *a, **k):
                return None
        # A request to this machine never goes through a proxy (http_proxy / the Windows registry proxy would send /health and the API key to it; 127.0.0.1 is
        # not bypassed unless no_proxy says so). Remote URLs keep the system proxy settings.
        _HTTP_OPENERS = (
            urllib.request.build_opener(_NoRedirect),
            urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect),
        )
    return _HTTP_OPENERS[1 if direct else 0]


def http(url, body=None, api_key=None, timeout=10):
    """(status, text) of a request; status 0 when the server cannot be reached. Redirects are not followed (they would carry the API key along)."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None, headers)
    try:
        with _http_opener(loopback_url(url)).open(req, timeout=timeout) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except Exception:
        return 0, ""


KEY_FILE = os.path.join(CACHE_DIR, "api.key")


def model_identity(model, ctx=None, ctk=None, ctv=None):
    """The key of a saved prompt state (warm sessions, --project slots): bin/moe_cache_model.py slot_id, the one place that says what a model is (XA-1). The string is
    the same as before that module existed, so states saved earlier are still found. "" when the file cannot be read."""
    path_first(os.path.join(HERE, "bin"))      # LAUNCHER-1906
    from moe_cache_model import slot_id
    return slot_id(model, ctx, ctk, ctv)


def legacy_model_identity(model, ctx=None, ctk=None, ctv=None):
    """model_identity as it was for a SPLIT model before the later shards counted (first shard only); "" for a single file or an unreadable one (LAUNCHER-1981)."""
    path_first(os.path.join(HERE, "bin"))
    from moe_cache_model import legacy_slot_id
    return legacy_slot_id(model, ctx, ctk, ctv)


def write_server_id(slotdir, model, ctx, cmd):
    """who runs on this project folder now: `project save` stamps the saved file with server.id, a restore requires the same. Written from the FINAL command line (after
    the long-prompt stage may have undone the q8_0 KV cache) and again when the f16 KV retry changes it; a KV type that differs from the saved state's gives another id."""
    try:
        write_text_atomic(os.path.join(slotdir, "server.id"),
                          model_identity(model, ctx, *kv_given(cmd)) + "\n")
    except OSError:
        pass


def model_profile(model, name, dry=False):
    """The usage profile file of this model (bin/moe_cache_model.py profile_path): the old <file>.usage unless the profile there was learned on another file."""
    path_first(os.path.join(HERE, "bin"))      # LAUNCHER-1906
    from moe_cache_model import profile_path
    return profile_path(model, name, CACHE_DIR, dry=dry, say=say)


def project_id_ok(slotdir, name):
    """True when the saved project file `name`.bin was written by a server with the model identity now recorded in server.id; files without an identity are not trusted."""
    try:
        want = open(os.path.join(slotdir, "server.id"), encoding="utf-8").read().strip()
        have = open(os.path.join(slotdir, name + ".bin.id"), encoding="utf-8").read().strip()
    except OSError:
        return False
    return bool(want) and want == have


def _read_key(wait=0.0):
    """The stored key, "" when there is none; waits up to `wait` seconds for a writer that has created the file but not finished it."""
    end = time.time() + wait
    while True:
        try:
            k = open(KEY_FILE, encoding="utf-8").read().strip()
            if k:
                return k
        except OSError:
            pass
        if time.time() >= end:
            return ""
        time.sleep(0.02)


def harden_key_dir(d):
    """Windows only, best effort: replace the ACL a just-created folder inherits from its parent (when it is outside the user profile the key could
    end up readable by others) with one that gives only this user full control. Any failure is ignored (the key file itself is still 0600).
    POSIX gets the same from os.makedirs(mode=0o700); there this does nothing."""
    if not WINDOWS:
        return
    user = os.environ.get("USERNAME")
    if not user:
        return                      # no name to grant: removing the inherited entries would leave nobody with access
    try:
        # grant FIRST, then drop the inherited entries: if the grant fails, nothing was removed (the other order can leave an empty ACL and lock the user out)
        g = subprocess.run([win_tool("icacls"), d, "/grant:r", f"{user}:(OI)(CI)F"], capture_output=True, timeout=15)
        if g.returncode == 0:
            subprocess.run([win_tool("icacls"), d, "/inheritance:r"], capture_output=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        pass


def stored_key(create=False):
    """The stable per-user API key kept in the cache folder (mode 0600 on Linux; on Windows the user profile is private); "" when there is none yet.
    create=True makes one on first use (secrets.token_urlsafe(24)). Agent mode and --project servers use it, so a web page in the browser cannot
    use or read the server's slots and conversations (RESULTS/SECURITY: DECISION_LLAMA_SERVER_KEY, option C).
    The key is written completely to a private temp file and then published under its final name with os.link, which fails if the name exists:
    exactly one launcher wins, every other one reads the winner's key, and nobody ever sees a half-written file."""
    k = _read_key()
    if k or not create:
        return k
    import secrets, tempfile
    k = secrets.token_urlsafe(24)
    while k.startswith("-"):              # a key starting with "-" breaks `connect --api-key KEY` (argparse reads it as an option)
        k = secrets.token_urlsafe(24)
    kd = os.path.dirname(KEY_FILE)
    kd_new = not os.path.isdir(kd)
    os.makedirs(kd, mode=0o700, exist_ok=True)
    if kd_new:
        harden_key_dir(kd)          # Windows: a folder created outside the user profile inherits the parent's ACL — strip it (best effort)
    fd, tmp = tempfile.mkstemp(prefix="api.key.", suffix=".tmp", dir=os.path.dirname(KEY_FILE))      # mkstemp: mode 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(k + "\n")
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, KEY_FILE)
            return k
        except FileExistsError:
            w = _read_key(5.0)
            if w:
                return w
            os.replace(tmp, KEY_FILE)         # an empty leftover (a launcher that died between creating and writing): replace it with the complete file
            return k
        except OSError:                   # a file system without hard links: create the final name exclusively; readers wait for the content
            try:
                fd2 = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                return _read_key(5.0) or k
            with os.fdopen(fd2, "w", encoding="utf-8") as f:
                f.write(k + "\n")
            return k
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def loopback_url(url):
    """True when the URL's host is localhost or a loopback address (127.0.0.0/8, ::1, ::ffff:127.x), compared exactly."""
    try:
        h = (urllib.parse.urlsplit(url if "://" in url else "http://" + url).hostname or "").lower()
    except ValueError:
        return False
    if h == "localhost":
        return True
    import moe_cache_lan      # critic 79b901ca N2: the launcher's own rules, so ::ffff:127.0.0.1 gives the same answer on every Python
    return h == h.strip() and moe_cache_lan.classify(h) == "loopback"      # critic 3365c4be N3: classify strips whitespace; a URL host never has it


SERVER_DIR = os.path.join(CACHE_DIR, "servers")


def pid_alive(pid):
    if not pid or pid < 1:
        return False
    if WINDOWS:
        try:
            import ctypes
            k = ctypes.windll.kernel32
            h = k.OpenProcess(0x1000, False, pid)
            if not h:
                return False
            code = ctypes.c_ulong()
            ok = k.GetExitCodeProcess(h, ctypes.byref(code))
            k.CloseHandle(h)
            return bool(ok) and code.value == 259          # STILL_ACTIVE
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True            # EPERM: it exists
    return True


# LAUNCHER-1861 (b): how long a start may wait for a llama-server that was just stopped to end and free its GPU memory (Windows tears it down asynchronously:
# the job object kills it when the launcher process ends, so a stop that returns can leave the card held for seconds). MOE_CACHE_ROOM_SETTLE_S overrides it;
# 0 turns the wait off; a bad value keeps 20.
ROOM_SETTLE_S = 20
try:
    _room_settle = float(os.environ.get("MOE_CACHE_ROOM_SETTLE_S", "") or "")
    if _room_settle >= 0:
        ROOM_SETTLE_S = _room_settle
except ValueError:
    pass


def wait_pid_gone(pid, limit_s, alive=None, clock=time.monotonic, sleep=time.sleep):
    """LAUNCHER-1861 (b): wait for process `pid` to end, at most `limit_s` s (one 0.25 s sleep per poll): the seconds waited when it ended, None when it is
    still alive at the limit, 0.0 for a falsy pid (no wait, nothing polled). alive defaults to pid_alive; alive / clock / sleep are the parts tests replace."""
    if not pid:
        return 0.0
    alive = alive or pid_alive
    t0 = clock()
    while alive(pid):
        if clock() - t0 >= limit_s:
            return None
        sleep(0.25)
    return clock() - t0


def pid_start(pid):
    """An opaque token for when process `pid` started ('' when it cannot be read): a record that names a pid also names this token, so a pid the system
    handed to another program later (pid reuse) is not taken for the process that wrote the record."""
    try:
        if WINDOWS:
            import ctypes
            from ctypes import wintypes
            k = ctypes.windll.kernel32
            h = k.OpenProcess(0x1000, False, int(pid))
            if not h:
                return ""
            t = [wintypes.FILETIME() for _ in range(4)]
            ok = k.GetProcessTimes(h, *[ctypes.byref(x) for x in t])
            k.CloseHandle(h)
            return f"{t[0].dwHighDateTime}.{t[0].dwLowDateTime}" if ok else ""
        if sys.platform.startswith("linux"):
            return open(f"/proc/{int(pid)}/stat", encoding="utf-8").read().rsplit(")", 1)[1].split()[19]        # field 22: start time in clock ticks since boot
        return subprocess.run(["ps", "-o", "lstart=", "-p", str(int(pid))], capture_output=True, text=True, timeout=3).stdout.strip().replace(" ", "_")
    except Exception:
        return ""


def pid_is(pid, start):
    """Is `pid` alive and, when the record gave a start token, still the process that started then?"""
    if not pid_alive(pid):
        return False
    return not start or pid_start(pid) == start


def _url_port(url):
    try:
        return urllib.parse.urlsplit(url if "://" in url else "http://" + url).port
    except ValueError:
        return None


class OwnsPort:
    """While this launcher runs llama-server on `port`, a record in the cache folder says so (its own pid): launcher_owns() is how another njae command
    (connect, project save / restore, the launch ready check) knows a loopback port is the launcher's own server and may be sent the stored API key (SERVER-692)."""
    def __init__(self, port):
        self.path = os.path.join(SERVER_DIR, f"{int(port)}.pid") if port else None

    def __enter__(self):
        if self.path:
            try:
                os.makedirs(SERVER_DIR, mode=0o700, exist_ok=True)
                with open(self.path, "w", encoding="utf-8") as f:
                    f.write(f"{os.getpid()} {pid_start(os.getpid())}".strip())
            except OSError:
                self.path = None
        return self

    def __exit__(self, *a):
        if self.path:
            try:
                if open(self.path, encoding="utf-8").read().split()[0] == str(os.getpid()):
                    os.remove(self.path)
            except OSError:
                pass


def launcher_owns(url):
    """Is `url` a loopback port that a njae launcher of this user is running llama-server on right now (its record names a live pid), or this
    user's on-demand listener (its pid file)? Only then is the stored API key ours to send there."""
    if not loopback_url(url):
        return False
    port = _url_port(url)
    if not port:
        return False
    try:
        rec = open(os.path.join(SERVER_DIR, f"{port}.pid"), encoding="utf-8").read().split()
        if pid_is(int(rec[0]), rec[1] if len(rec) > 1 else ""):
            return True
    except (OSError, ValueError, IndexError):
        pass
    try:
        rec = open(os.path.join(CACHE_DIR, "on-demand.pid"), encoding="utf-8").read().split()
        return int(rec[1]) == port and pid_is(int(rec[0]), rec[2] if len(rec) > 2 else "")
    except (OSError, ValueError, IndexError):
        return False


def key_for(url, given=None, trusted=False):
    """The key to send to the server at `url`: the given one, else the stored one only when `trusted` (the server is one this launcher started itself:
    launcher_owns(url)) and it answers 401/403 without a key. Any other server, however it answers, never gets the stored key: any local program can
    listen on a free port, answer 200 and then 401, and collect it (SERVER-692). A remote URL never does either."""
    if given:
        return given
    if not trusted or not loopback_url(url):
        return None
    st = http(url.rstrip("/") + "/v1/models", timeout=3)[0]
    return stored_key() if st in (401, 403) else None


def gb_arg(s):
    """argparse check for --ram / --vram: a positive finite number (kept as the text given, which the rest of the launcher passes on)."""
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {s!r}")
    if not (0 < v < 1e6):
        raise argparse.ArgumentTypeError(f"out of range: {s!r}")
    return s


def max_ram_arg(s):
    """--max-ram: 0 (any spelling: 0, 0.0, 0.00) = no cap, else the same check as --ram (review finding 21)."""
    try:
        if float(s) == 0:
            return "0"
    except ValueError:
        pass
    return gb_arg(s)


def port_arg(s):
    """argparse check for --port: 1-65535 (review finding 22: 0 and 70000 reached llama-server and died with a raw bind error)."""
    try:
        v = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a port number: {s!r}")
    if not 1 <= v <= 65535:
        raise argparse.ArgumentTypeError(f"a port is 1-65535: {s!r}")
    return v


def take_api_key_from_args(extra, launcher_words=False):
    return take_secret_flag_from_args(extra, "--api-key", launcher_words)


def take_secret_flag_from_args(extra, flag, launcher_words=False):
    """Remove every user-given `FLAG VALUE` / `FLAG=VALUE` (--api-key, --hf-token: a secret that would show in the process list) from llama-server's arguments and return the
    LAST VALUE (the launcher uses the last one), else None. A shortened flag (--api) must be expanded by the caller first.
    extra = the words after `--` (llama-server's own parser: it always takes the next word as the key, and so do we). launcher_words=True is for words the LAUNCHER reads
    (argparse): a next word that starts with -- is the next option, not a key (N1), so both stay for the launcher's dry run to refuse; a single-dash word (-x) is still taken
    as the key here, where argparse would refuse it (harmless: nothing is left on the command line)."""
    key = None
    i = 0
    while i < len(extra):
        x = extra[i]
        if x == flag and i + 1 < len(extra) and not (launcher_words and extra[i + 1].startswith("--")):
            key = extra[i + 1]
            del extra[i:i + 2]
        elif x.startswith(flag + "="):
            key = x.split("=", 1)[1]
            del extra[i]
        else:
            i += 1
    return key


def healthy(port, api_key=None):
    return http(f"http://127.0.0.1:{port}/health", api_key=api_key, timeout=2)[0] == 200


def port_busy(port):
    # a listening local port answers in well under 1 ms; a free one is refused at once on Linux, but Windows retries the refused connect until the
    # timeout (1 s with timeout 1, which was most of the on-demand listener's start on the PC)
    with socket.socket() as s:
        s.settimeout(0.25)
        return s.connect_ex(("127.0.0.1", port)) == 0


def python_cmd():
    return os.environ.get("MOE_CACHE_PYTHON", "").strip().strip('"') or sys.executable or "python3"     # quotes typed into the value are not part of the path


_JOB = None   # Windows job object: kept open for the launcher's lifetime; closing it (the launcher exits or is killed) kills llama-server
_JOBS = []    # [(job handle, child)] of every job made, so the handle of a job whose child has ended can be closed (A3-20: one leaked per model start)


def prune_jobs(jobs, close):
    """Closes the handles of jobs whose child has ended (the job is empty, closing it kills nothing) and drops them from `jobs`; returns how many."""
    n = 0
    for item in list(jobs):
        job, child = item
        if child.poll() is not None:
            try:
                close(job)
            except Exception:
                pass
            jobs.remove(item)
            n += 1
    return n


_QE_UNDO = []


def win_console_no_quickedit(k=None):
    """WINDOWS-023: switch off the console's QuickEdit mode: a stray click (or a select) in the launcher's window pauses the process writing to it, so the server pipe
    stalls until a key is pressed. True when the mode was changed; False when there is nothing to change (not a console, already off, no Windows)."""
    if os.environ.get("MOE_CACHE_QUICKEDIT", "").strip().lower() in ("1", "on", "true", "yes"):
        return False                                   # the owner of the console wants QuickEdit (mouse selection of log lines) left on
    if k is None:
        if not WINDOWS:
            return False
        import ctypes
        k = ctypes.windll.kernel32
    import ctypes
    try:
        h = k.GetStdHandle(-10)                        # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if not h or not k.GetConsoleMode(h, ctypes.byref(mode)):
            return False                               # input is not a console (redirected, service): nothing to do
        if not mode.value & 0x0040:                    # ENABLE_QUICK_EDIT_MODE
            return False
        old = mode.value
        if not k.SetConsoleMode(h, (old & ~0x0040) | 0x0080):      # 0x0080 = ENABLE_EXTENDED_FLAGS: without it the clear is ignored
            return False
        import atexit
        atexit.register(lambda: k.SetConsoleMode(h, old))          # the user's own shell keeps QuickEdit when moe-cache ends
        _QE_UNDO.append(lambda: k.SetConsoleMode(h, old))
        return True
    except Exception:
        return False


def _kill_with_parent_windows(p, mem_limit=None):
    """Put the child in a job object that kills it when the launcher's handle closes (the launcher exits, is closed or killed).
    Found on the MSI Claw (2026-10-15): without it a killed launcher left llama-server running on its port.
    mem_limit (bytes, task WP3): also cap the job's committed memory, the Windows counterpart of the cgroup limit used on Linux. It counts the plugin's
    cache and llama-server's own allocations; it does not count the file cache behind a memory-mapped model, so stock llama-server is never limited
    by it (compare stock and the plugin on Windows with a model bigger than the real RAM instead). Returns the limit read back, or None."""
    global _JOB
    import ctypes
    from ctypes import wintypes
    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
    class IOC(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes", "OtherBytes")]
    class EXT(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", IOC), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    prune_jobs(_JOBS, k32.CloseHandle)
    job = k32.CreateJobObjectW(None, None)
    info = EXT()
    info.Basic.LimitFlags = 0x2000           # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if mem_limit:
        info.Basic.LimitFlags |= 0x200       # JOB_OBJECT_LIMIT_JOB_MEMORY
        info.JobMemoryLimit = int(mem_limit)
    ok = job and k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)) and \
        k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(p._handle)))
    if ok:
        _JOB = job
        _JOBS.append((job, p))
    else:
        say("njae: warning: could not tie llama-server to the launcher (closing this window may leave it running)", err=True)
        return None
    if mem_limit:
        back = EXT()
        if k32.QueryInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(back), ctypes.sizeof(back), None) and back.Basic.LimitFlags & 0x200:
            say(f"njae: Windows job memory limit {back.JobMemoryLimit / 1e9:.1f} GB on llama-server (--ram; the model's file cache is not counted)", err=True)
            return back.JobMemoryLimit
        say("njae: warning: the Windows job memory limit could not be set; the cache still sizes itself to --ram", err=True)
    return None


_PRCTL = None
if sys.platform.startswith("linux"):
    try:                       # looked up here, not in the forked child: imports and dlopen after fork() can deadlock in a threaded parent (the UI)
        import ctypes
        _PRCTL = ctypes.CDLL("libc.so.6", use_errno=True).prctl
    except Exception:
        _PRCTL = None


def _child_low_linux():
    """preexec_fn for --leave-room: as _die_with_parent_linux, at nice 10."""
    _die_with_parent_linux()
    try:
        os.nice(10)
    except OSError:
        pass


def _own_group_linux(low):
    """preexec_fn for the server run by run_child_once (SERVER-1375): as _die_with_parent_linux (or _child_low_linux), in a session of its own, so a
    SIGTERM / SIGINT sent to the launcher's whole process group (a service stop, kill -- -PGID, Ctrl-C) reaches the server once, through the launcher,
    and never twice (the server exits with code 1 on a second interrupt). The server's stdin is not the terminal any more (a new session has no
    controlling terminal); llama-server does not read it. Known limits: Ctrl-Z and Ctrl-\\ reach only the launcher; a Ctrl-C before the wait loop
    starts is not passed on (the server then ends through PR_SET_PDEATHSIG when the launcher exits). The other children (autotune probe, check, measure,
    run_plain_child, the bench's servers) use it too, through _own_group_child (SERVER-1465)."""
    try:
        os.setsid()
    except OSError:
        pass
    (_child_low_linux if low else _die_with_parent_linux)()


def _systemd_unit(cgroup_text):
    """(unit, user) of the cgroup this process sits in: its own leaf only when that leaf is a .service (a .scope, such as a terminal or an app, is not a
    service; the user@1000.service higher up is the user manager, not ours)."""
    for ln in cgroup_text.splitlines():
        path = ln.split(":", 2)[-1].strip()
        leaf = path.rsplit("/", 1)[-1]
        if leaf.endswith(".service"):
            return leaf, "/user@" in path
    return None, False


def _ancestors(pid=None, limit=64):
    """This process and its parents up to pid 1, read from /proc/<pid>/stat (Linux)."""
    out, pid = [], pid or os.getpid()
    while pid and pid not in out and len(out) < limit:
        out.append(pid)
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def systemd_stopping(unit):
    """True when systemd is stopping this unit (ActiveState=deactivating: `systemctl stop`, shutdown), False when it is not (a manual kill <pid>, the
    on-demand listener's idle stop), None when that could not be read. unit = (name, user) from systemd_kills_group."""
    try:
        r = subprocess.run(["systemctl", "--user" if unit[1] else "--system", "show", "-p", "ActiveState", "--value", unit[0]],
                           capture_output=True, text=True, timeout=3)
        st = r.stdout.strip()
        return None if r.returncode or not st else st == "deactivating"
    except Exception:
        return None


def systemd_kills_group():
    """SERVER-1375 / DeepSeek ab0493e3 item 2: (unit, user) when this launcher runs as a systemd service whose unit still has the default
    KillMode=control-group (installed before KillMode=mixed): a `systemctl stop` then sends SIGTERM to every process of the unit itself, llama-server
    included, so the launcher must not pass that one on (systemd_stopping tells it apart from other SIGTERMs). Else False. Read from INVOCATION_ID (set by
    systemd), /proc/self/cgroup (the unit's name) and `systemctl show -p KillMode -p MainPID`."""
    if not sys.platform.startswith("linux") or not os.environ.get("INVOCATION_ID"):
        return False
    try:
        cg = open("/proc/self/cgroup", encoding="utf-8", errors="replace").read()
        unit, user = _systemd_unit(cg)
        if not unit:
            return False
        r = subprocess.run(["systemctl", "--user" if user else "--system", "show", "-p", "KillMode", "-p", "MainPID", unit],
                           capture_output=True, text=True, timeout=3)
        props = dict(l.split("=", 1) for l in r.stdout.splitlines() if "=" in l)
        # only when the unit's main process is this launcher or one of its ancestors (the on-demand listener, a Type=simple wrapper script): a terminal or
        # an app started as a service passes INVOCATION_ID on to everything run inside it, and a stop sent there does not come from systemd
        main = int(props.get("MainPID") or 0)
        return (unit, user) if props.get("KillMode") == "control-group" and main > 1 and main in _ancestors() else False
    except Exception:
        return False


def _own_group_child():
    """SERVER-1465: preexec_fn of every other server or tool the launcher starts (autotune probe, check, measure, run_plain_child): its own session, so a
    group signal reaches it once, from the launcher (its finally / forward), and PR_SET_PDEATHSIG as before."""
    _own_group_linux(False)


def _die_with_parent_linux():
    """preexec_fn: the child gets SIGTERM when the launcher dies, even if the launcher is killed with SIGKILL."""
    if _PRCTL is not None:
        try:
            _PRCTL(1, signal.SIGTERM)    # PR_SET_PDEATHSIG
        except Exception:
            pass


def _deep_sample(path, points=32, block=64 << 10):
    """LAUNCHER-1986: sha256 (12 hex) of POINTS spread-out BLOCKs of a file, on top of content_id's 8 samples, for a file too big to hash whole (a finetune that agrees on
    those 8 spots and the size is told apart here; still a sample, not a full hash). "" for a small file (content_id hashed it whole)."""
    import hashlib
    from load_record import FULL_HASH_MAX
    size = os.path.getsize(path)
    if size <= FULL_HASH_MAX:
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for i in range(points):
            f.seek(max(0, (size - block) * i // max(points - 1, 1)))
            h.update(f.read(block))
    return h.hexdigest()[:12]


def autotune_id_is_sample(model):
    """LAUNCHER-1986: True when some part of the model is above the full-hash limit, so the id of its stored auto-tune pick is a sample of the file, not a full hash."""
    try:
        planner_path()
        from load_record import FULL_HASH_MAX
        return any(os.path.getsize(q) > FULL_HASH_MAX for q in (model_parts(model) or [model]))
    except Exception:
        return False


def autotune_model_id(model):
    """Name, size and a content sample (LAUNCHER-1251: a model copied again, e.g. to another drive or over the network, keeps its stored pick). LAUNCHER-1986: of a split
    model every part counts (the number of parts, the sum of the sizes, a fingerprint of each part), not the first part alone, and a file too big to hash whole gets
    a deeper sample on top of content_id's."""
    try:
        planner_path()
        from load_record import content_id
        parts = model_parts(model) or [model]
        total = sum(os.path.getsize(q) for q in parts)
        cid = content_id(parts[0]) + _deep_sample(parts[0])
        if len(parts) > 1:
            import hashlib
            cid += "+" + hashlib.sha256("|".join(f"{os.path.getsize(q)}:{content_id(q)}{_deep_sample(q)}" for q in parts[1:]).encode()).hexdigest()[:12] + f"x{len(parts)}"
        return f"{os.path.basename(model)}:{total}:{cid}"
    except Exception:
        return os.path.basename(model)
