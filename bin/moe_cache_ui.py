#!/usr/bin/env python3
"""njae control page (GUI1 step 1; Linux and Windows; Python 3.8+, standard library only).

  njae-server --ui [--ui-port 8070] [--llama-server PATH] [--no-browser]
  python bin/moe_cache.py ui [same options]                     (Windows: the same, with python.exe)

Serves one local page at http://127.0.0.1:8070 (this machine only) that lists the GGUF models in the model folders with the planner's verdict
and its reasons (fits in RAM / does not fit / experts on the GPU), starts and stops one server through the launcher (`njae server`),
and shows live speed, cache hit rate, expert reads, RAM and VRAM, llama-server's own chat page and the log.
Live numbers: the plugin's stats snapshot (NJAE_STATS_SIGNAL: SIGUSR1 on Linux, a named event on Windows), llama-server's /slots and
its timing lines. The plugin and llama.cpp are not changed.
"""
import moe_cache_cwdguard as _cwdguard
import argparse, atexit, collections, csv, ctypes, glob, http.client, json, math, secrets, os, re, shutil, signal, socket, subprocess, sys, threading, time, urllib.parse, tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe_cache as mc  # noqa: E402
mc.preload_lazy()      # this command's threads call mc.http(): the HTTP openers (SSL context) are built here, in the main thread, never first in a thread at exit (critic eb637984)
import moe_cache_pick as picker  # noqa: E402
import moe_cache_catalogue as catalogue  # noqa: E402
import moe_cache_download as dl  # noqa: E402
import moe_cache_lan as lan  # noqa: E402
import moe_cache_concurrent as cc  # noqa: E402
import moe_cache_stopevent as stopevent  # noqa: E402  (LAUNCHER-1765: graceful stop of the launcher on Windows)
import moe_cache_monitor as monitor  # noqa: E402
import moe_cache_logclass as logs  # noqa: E402
from moe_cache_logclass import is_warning  # noqa: E402,F401
import moe_cache_hw as hw  # noqa: E402
from moe_cache_wintool import win_tool  # noqa: E402

HERE = mc.HERE
WINDOWS = mc.WINDOWS
PAGE = os.path.join(HERE, "ui", "index.html")
MINI_PAGE = os.path.join(HERE, "ui", "mini.html")
SETTINGS_FILE = os.path.join(mc.CACHE_DIR, "ui.json")
LAUNCHER = [mc.python_cmd(), os.path.join(HERE, "bin", "moe_cache.py"), "server"]     # tests replace it with a fake server
HEADROOM = mc.STOCK_HEADROOM   # shown in the reasons; the rule itself is mc.decide()
GIB = 2**30


# ---- model folders ----

default_folders = picker.default_folders      # one implementation for the page and the picker: ~/models and <drive>:\\models on every fixed drive (GUI-1052)


ollama_roots = picker.ollama_roots      # one implementation for the page and the picker (bin/moe_cache_pick.py)


QUANT_RE = re.compile(r"(?i)(?:^|[-_.])((?:UD-)?I?Q\d(?:_[0-9A-Z]+)*|MXFP4(?:_MOE)?|BF16|F16|F32)(?=[-_.]|$)")


def quant_of(name):
    m = QUANT_RE.findall(name)
    return m[-1].upper() if m else ""


import moe_cache_model as mm      # noqa: E402  (bin/: the one model identity)
FILE_TYPES = mm.FILE_TYPES


def header_quant(path):
    """The quant named in the GGUF header (general.file_type), for files whose name says nothing (Ollama's blobs); "" when unknown."""
    return mm.file_quant(path)


def size_of(path):
    try:
        return sum(os.path.getsize(p) for p in mc.model_parts(path))
    except OSError:
        return 0


_MTP_INFO = {}


def mtp_info(path):
    """GUI-011: does this model have an MTP head? {"head": layers with blk.N.nextn.* tensors in the model's own files, "declared": the header's
    nextn_predict_layers, "beside": the name of a separate head file the launcher would take (moe_cache.mtp_sidecar: name, architecture and shape match) or
    None}. The launcher loads a separate head file only with MTP switched on (--mtp); a head inside the model file is used by default (DEFAULTS-1613). Kept per file, size and time (reads the GGUF header); None when unreadable."""
    try:
        st = os.stat(path)
        k = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
        if k not in _MTP_INFO:
            mc.planner_path()
            from gguf_plan import mtp_layers
            head, declared = mtp_layers(path)
            side = None if head else mc.mtp_sidecar(path)
            _MTP_INFO[k] = {"head": head, "declared": declared, "beside": os.path.basename(side[0]) if side else None,
                            "held": bool(mc.mtp_held(path))}
        return _MTP_INFO[k]
    except Exception:
        return None


def scan_folder(folder, depth=4):
    """GGUF models below `folder`: split models once (their first part), projector files (mmproj) and MTP / draft heads (not models) left out."""
    out = []
    folder = os.path.abspath(os.path.expanduser(folder))
    if not os.path.isdir(folder):
        return out
    base = folder.rstrip(os.sep).count(os.sep)
    seen = set()       # real paths already walked: linked folders are followed (models on another drive, /var/home), a link loop is walked once
    for root, dirs, files in os.walk(folder, followlinks=True):
        real = os.path.realpath(root)
        if real in seen:
            dirs[:] = []
            continue
        seen.add(real)
        if root.count(os.sep) - base >= depth:
            dirs[:] = []
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in sorted(files):
            if not f.lower().endswith(".gguf") or "mmproj" in f.lower():
                continue
            m = re.search(r"-(\d{5})-of-\d{5}\.gguf$", f)
            if m and m.group(1) != "00001":
                continue
            p = os.path.join(root, f)
            if picker.is_draft_head(p):
                continue
            out.append({"path": p, "name": re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", f), "size": size_of(p), "quant": quant_of(f), "source": folder, "mtp": mtp_info(p)})
    return out


def scan_ollama(root):
    out = []
    for name, p in picker.ollama_manifests(root):
        out.append({"path": p, "name": name.replace("library/", "", 1) if name.startswith("library/") else name, "size": os.path.getsize(p),
                    "quant": header_quant(p), "source": "Ollama (" + root + ")", "mtp": mtp_info(p)})
    return out


def find_models(folders):
    seen, out = set(), []
    for f in folders:
        for m in scan_folder(f):
            if m["path"] not in seen:
                seen.add(m["path"]); out.append(m)
    for r in ollama_roots():
        for m in scan_ollama(r):
            if m["path"] not in seen:
                seen.add(m["path"]); out.append(m)
    return sorted(out, key=lambda m: m["name"].lower())


# ---- what this machine has ----

def ram_now():
    """(total, available) bytes."""
    if WINDOWS:
        return mc.win_memory()
    tot = avail = None
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemTotal:"):
                tot = int(line.split()[1]) * 1024.0
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024.0
    except OSError:
        pass
    return tot, avail


_VRAM_CACHE_LOCK = threading.Lock()
_VRAM_CACHE = {"ts": 0.0, "val": None, "has_smi": None, "smi_miss": 0.0}
_SMI_RETRY_S = 60.0       # ENGINE-2062 critic F4: a missing nvidia-smi is looked for again after this long (a driver installed while the page is open)


def vram_now(ttl=2.0):
    """{name, used, total} bytes of the GPU (NVIDIA: nvidia-smi; AMD on Linux: sysfs); None when neither answers.
    Codex #36: shares one timestamped sample across status/monitor endpoints (default 2s TTL: the page shows a reading at most 2 s old) and skips a missing
    nvidia-smi for _SMI_RETRY_S, then looks again."""
    now = time.monotonic()
    with _VRAM_CACHE_LOCK:
        if ttl > 0 and _VRAM_CACHE["ts"] > 0.0 and (now - _VRAM_CACHE["ts"]) < ttl:
            return dict(_VRAM_CACHE["val"]) if _VRAM_CACHE["val"] is not None else None
        has_smi = _VRAM_CACHE["has_smi"]
        if has_smi is False and now - _VRAM_CACHE["smi_miss"] >= _SMI_RETRY_S:
            has_smi = None
    val = None
    if has_smi is not False:
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                name, used, tot = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
                val = {"name": name, "used": float(used) * 2**20, "total": float(tot) * 2**20}
                has_smi = True
        except FileNotFoundError:
            has_smi = False
            with _VRAM_CACHE_LOCK:
                _VRAM_CACHE["smi_miss"] = now
        except Exception:
            pass
    if val is None:
        best = None
        for d in glob.glob("/sys/class/drm/card[0-9]*/device"):
            try:
                if open(d + "/vendor", encoding="utf-8").read().strip() != "0x1002":
                    continue
                tot = int(open(d + "/mem_info_vram_total", encoding="utf-8").read()); used = int(open(d + "/mem_info_vram_used", encoding="utf-8").read())
            except Exception:
                continue
            if tot >= GIB and (best is None or tot > best["total"]):
                best = {"name": "AMD GPU", "used": float(used), "total": float(tot)}
        val = best
    with _VRAM_CACHE_LOCK:
        _VRAM_CACHE["ts"] = time.monotonic()
        _VRAM_CACHE["val"] = dict(val) if val is not None else None
        _VRAM_CACHE["has_smi"] = has_smi
    return val


_GPU = {"done": False, "gpu": None, "watched": 0.0}


def windows_gpu_once(ls):
    """Windows without nvidia-smi (AMD, Intel): the GPU the launcher picks (llama-server --list-devices, discrete before integrated) with its
    free memory, and its total dedicated VRAM from the registry. {name, free, total, integrated} or None."""
    g = mc.pick_gpu(mc.list_devices(ls, ttl=0), want=mc.typed_device([]) or "")      # LAUNCHER-1935 (critic-2 N2): LLAMA_ARG_DEVICE's card, never the last plan's; ttl=0: the control page shows free memory, so it must not be answered from the launcher's 60 s memo
    if not g:
        return None
    ded = mc.dedicated_vram_of(g[1], mc.win_dedicated_vram())
    integrated = ded is not None and ded < GIB       # the launcher plans without VRAM there: Vulkan's "free" is shared system RAM
    return {"name": g[1] + (" (integrated: shares RAM)" if integrated else ""), "free": g[2] * 2**20 if g[2] else None,
            "total": float(ded) if ded and not integrated else None, "integrated": integrated, "device": g[0], "adapter": g[1]}


def watch_windows_gpu(ls, every=10.0):
    """Keeps _GPU current on Windows without nvidia-smi. Asking llama-server --list-devices takes a second or two, so: every 10 s, and only
    while the page is open (a status request in the last 30 s)."""
    if not WINDOWS or mc.nvidia_reports():
        _GPU["done"] = True
        return
    while True:
        try:
            _GPU["gpu"] = windows_gpu_once(ls)
        except Exception:
            pass
        _GPU["done"] = True
        time.sleep(every)
        while time.time() - _GPU["watched"] > 30:
            time.sleep(1)


_BUSY = {"t": 0.0, "items": [], "running": False, "done": False}
BUSY_MAX_AGE = 15      # seconds; the page asks about every 15 s, the measurement takes about 4 s and runs on its own thread


def busy_snapshot():
    """The last answer of mc.busy_programs() (Windows) with its age; starts a new measurement in the background when it is older than BUSY_MAX_AGE.
    Elsewhere: available false. The caller never waits."""
    if not WINDOWS:
        return {"available": False, "programs": [], "age": None}
    if not _BUSY["running"] and time.time() - _BUSY["t"] > BUSY_MAX_AGE:
        _BUSY["running"] = True

        def measure():
            try:
                items = mc.busy_programs()
                _BUSY.update(items=items, t=time.time(), done=True)
            finally:
                _BUSY["running"] = False
        threading.Thread(target=measure, daemon=True).start()
    return {"available": True, "measuring": _BUSY["running"] and not _BUSY["done"], "age": round(time.time() - _BUSY["t"]) if _BUSY["done"] else None,
            "programs": [dict(i, note=mc.busy_note(i)) for i in _BUSY["items"]]}


def system_info():
    tot, avail = ram_now()
    v = vram_now()
    w = _GPU["gpu"] if not v else None
    if v:
        free_vram, total = v["total"] - v["used"], v["total"]
    elif w:
        free_vram, total = w["free"], w["total"]
    else:
        free_vram = total = None
    return {"os": "Windows" if WINDOWS else sys.platform, "ram_total": tot, "ram_avail": avail, "server_may_use": mc.mem_for_server(None),
            "gpu": (v or w or {}).get("name"), "vram_total": total, "vram_free": free_vram, "gpu_integrated": bool(w and w.get("integrated")),
            "gpu_detecting": WINDOWS and not _GPU["done"],
            "version": mc.version_label()}          # same text as `moe-cache --version` (LAUNCHER-1281): shown in the header also when no server runs


# ---- the Results view: the records this machine has (the reports' .record.json / .json, the repository's benchmarks/runs) ----

RESULT_ID = re.compile(r"^[rb]:[A-Za-z0-9._-]{1,120}\.json$")
MAX_RESULT = 30_000_000


def result_roots():
    return {"r": REPORT_DIR, "b": os.path.join(os.path.dirname(HERE), "benchmarks", "runs")}


def result_files():
    """[{id, name, source, mtime, size}] newest first. The id is the kind and the file name only: a path from the page never reaches the disk."""
    out = []
    for k, root in result_roots().items():
        try:
            names = os.listdir(root)
        except OSError:
            continue
        for n in names:
            if not n.endswith(".json") or n.startswith(".") or (n.endswith(".record.json") and n[:-12] + ".json" in names):      # the report's .json holds the same record
                continue
            try:
                st = os.stat(os.path.join(root, n))
            except OSError:
                continue
            if os.path.isfile(os.path.join(root, n)) and st.st_size <= MAX_RESULT:
                out.append({"id": f"{k}:{n}", "name": n[:-5], "source": "your reports" if k == "r" else "benchmarks/runs (the board)", "mtime": st.st_mtime, "size": st.st_size})
    return sorted(out, key=lambda x: -x["mtime"])


def read_result(rid):
    """The benchmark record behind an id from result_files() (a bench-report .json holds it under "record"); ValueError when there is none."""
    if not isinstance(rid, str) or not RESULT_ID.match(rid) or rid not in {x["id"] for x in result_files()}:
        raise ValueError("unknown result (refresh the list)")
    with open(os.path.join(result_roots()[rid[0]], rid[2:]), encoding="utf-8") as f:
        d = json.load(f)
    rec = d.get("record") if isinstance(d, dict) and isinstance(d.get("record"), dict) else d
    if not isinstance(rec, dict) or "record_schema" not in rec:
        raise ValueError("this file holds no benchmark record (a report written without one)")
    return rec


# ---- the plan and why (I33): the same rules and tools as the launcher ----

LLAMA_EXTRA_ROOTS = []        # folders the page may take a llama-server from besides the usual ones (the tests add their own)


def llama_path_refusal(path):
    """GUI-697: why a file the page was given must not be run as llama-server (None when it may be). It has to be a compiled program (ELF, PE or
    Mach-O header, not a script), sit under the user's home, a program folder or a folder the launcher searches itself, and on Linux not be
    writable by other users."""
    try:
        with open(path, "rb") as f:
            head = f.read(4)
    except OSError as e:
        return f"cannot be read ({e})"
    if not (head[:4] == b"\x7fELF" or head[:2] == b"MZ" or head in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe")):
        return "it is not a compiled program (a script or another file named llama-server)"
    real = os.path.normcase(os.path.realpath(path))
    roots = [os.path.expanduser("~"), "/usr", "/opt", "/snap", "/nix", os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"),
             os.environ.get("LOCALAPPDATA"), os.environ.get("SystemDrive") and os.environ["SystemDrive"] + "\\llama"] + list(mc.llama_search_dirs()) + LLAMA_EXTRA_ROOTS
    ok = False
    for root in roots:
        if root:
            root = os.path.normcase(os.path.realpath(root))
            if real == root or real.startswith(root.rstrip(os.sep) + os.sep):
                ok = True
                break
    if not ok:
        return "it is outside the home folder, the program folders and the kit folders; copy it into one of them first"
    if os.name == "posix":
        st = os.stat(real)
        if st.st_mode & 0o022:
            return "other users can write to it"
        if st.st_uid not in (0, os.getuid()):
            return "it belongs to another user"
    return None


PAGE_RUNNER = [None]        # the page's main server (Start restarts it): its llama-server is left out of the other-server check of a plan preview


def restart_skip_pids():
    """MULTIMODEL-003 (critic N4 12-23): the llama-server the page's Start stops before it starts again, so a plan preview does not count it as "another" server
    and cut the budget the real restart will not cut. Extra servers of a group start keep counting (they keep running)."""
    r = PAGE_RUNNER[0]
    pid = getattr(r, "pid", None) if r is not None else None
    return {pid} if pid and alive(pid) else set()


class PagePlanMachine(mc.Machine):
    """The machine for plans built inside the page: the plugin build need not exist yet (the page only describes what a start would do) and
    `llama-server --list-devices` is asked once per llama-server for 30 s, not once per model of the list."""
    _devices = {}

    def lib_exists(self, lib):
        return True

    def other_llama_servers(self):
        skip = restart_skip_pids()
        return [(p, b) for p, b in mc.other_llama_servers() if p not in skip]

    def list_devices(self, ls):
        t, text = self._devices.get(ls, (0.0, ""))
        if time.time() - t > 30:
            text = mc.list_devices(ls, ttl=0)      # this class keeps its own 30 s memo; the launcher's 60 s one on top would make the free-VRAM figure up to 90 s old
            self._devices[ls] = (time.time(), text)
        return text


def launcher_view(path, ram, vram, ctx, mode, agent, engine, mtp, ls, leave_room=False, no_long_prompt=False):
    """The launcher's own plan for these settings (XA-2): the same arguments the Start button passes, planned quietly in this process with
    mc.launch_plan; nothing is started or written. Raises RuntimeError with the planner's own words when the model cannot be planned."""
    s = {"model": path, "ctx": ctx, "ram": ram, "vram": vram, "mode": mode, "agent": agent, "engine": engine, "mtp": mtp, "llama_server": ls, "leave_room": leave_room, "no_long_prompt": no_long_prompt}
    args = server_args(s)
    i = args.index("--")
    a, extra, argv = mc.parse_server(args[:i] + ["--plan-json"] + args[i:])
    try:
        plan = mc.launch_plan(a, extra, argv, machine=PagePlanMachine(), quiet=True)
    except SystemExit as e:
        raise RuntimeError(str(e.code))
    if plan.planner_error or not plan.planner_info:
        raise RuntimeError(plan.planner_error or "planner failed")
    return plan


_MTP_SERVER = {}


def server_has_mtp(ls):
    """True when this llama-server offers MTP speculative decoding (draft-mtp in its --help), as the launcher checks (moe_cache.mtp_args);
    asked once per llama-server."""
    if ls not in _MTP_SERVER:
        try:
            _MTP_SERVER[ls] = "draft-mtp" in subprocess.run([_cwdguard.probe_prog(ls), "--help"], capture_output=True, text=True, timeout=30, cwd=_cwdguard.tool_dir(ls)).stdout
        except Exception:
            _MTP_SERVER[ls] = False
    return _MTP_SERVER[ls]


def mtp_reason(path, want, agent, ls, approx="", engine="auto"):
    """The launcher's MTP line for this model and setting (its own mtp_choice(): the head in the file, or a separate one), without the prefix; None
    when the launcher would say nothing. want: None (auto), True (--mtp), False (--no-mtp). approx: the page's --approx tier; a tier with the model's own
    drafting turns MTP on as the launcher does (mtp_choice tier=)."""
    try:
        mc.planner_path()
        from gguf_plan import mtp_layers
        head, declared = mtp_layers(path)
    except Exception:
        return None
    if engine == "stock" and want is None and head:
        return "MTP off: --stock is the plain llama.cpp comparison (On turns it on)"          # DEFAULTS-1613: Start passes --stock, and the launcher keeps the default off there (mtp_args stock=)
    try:
        import moe_cache_approx as ax
        tier = "spec-exact" in (ax.TIERS.get(approx or "") or {}).get("modes", []) and engine != "stock"      # Start refuses --approx with --stock (approx_stage)
        why = mc.mtp_choice(want, agent, path, head, declared, lambda: bool(ls and server_has_mtp(ls)), False, mc.is_dense_model(path), tier=tier)[1]
    except SystemExit as e:                     # --mtp the launcher would refuse: say so before Start
        return f"MTP: Start would stop with: {e}"
    return why.replace("njae: ", "", 1) if why else None


# ---- servers started elsewhere (GUI1 step 4 #6, status only): a llama-server on this machine that the page did not start ----
PEEK_PORTS = range(8080, 8090)


def on_demand_port():
    """The port of this user's on-demand listener (from its pid file in the private cache folder) while that process lives, else None."""
    try:
        rec = open(os.path.join(mc.CACHE_DIR, "on-demand.pid"), encoding="utf-8").read().split()
        pid, port = int(rec[0]), int(rec[1])
    except (OSError, ValueError, IndexError):
        return None
    return port if alive(pid) and mc.pid_is(pid, rec[2] if len(rec) > 2 else "") else None


def peek_server(port, api_key=None, trusted=False):
    """What a llama-server on 127.0.0.1:port says about itself: {port, up, health, model, ctx, slots, busy, key}. Only this machine (no other host:
    the page must not become a way to probe the network); the key itself is never returned. key: "needed" (the server wants one; the stored key
    or `api_key` was used only when `trusted`; an untrusted port never gets the stored key, even if it answered 200 first and 401 after), "rejected" (401 even with it), or null. The stored key goes only to a `trusted` port (the page's own
    server, this user's on-demand listener): any local user can listen on a free port of 8080-8089 and answer 401 to collect it (audit 2026-10-29 U1)."""
    url = f"http://127.0.0.1:{int(port)}"
    st = mc.http(url + "/health", timeout=1)[0]          # llama-server answers /health without a key; 503 while it loads the model
    if st not in (200, 503):
        return {"port": port, "up": False}
    if not trusted and not api_key:
        if mc.http(url + "/v1/models", timeout=2)[0] in (401, 403):
            return {"port": port, "up": True, "health": "ready" if st == 200 else "loading", "model": None, "ctx": None, "slots": None, "busy": None,
                    "key": "needed"}
    # SERVER-692: key_for() asks /v1/models a second time and sends the stored key on a 401, so a listener that answers 200 and then 401 would collect it.
    # Only a trusted port goes through it; any other port gets the key the caller gave, or none.
    key = mc.key_for(url, api_key, trusted=True) if trusted else (api_key or None)
    name, ctx = mc.server_info(url, key)
    wants = not name and mc.http(url + "/v1/models", api_key=key, timeout=2)[0] in (401, 403)
    out = {"port": port, "up": True, "health": "ready" if st == 200 else "loading", "model": name, "ctx": ctx, "slots": None, "busy": None,
           "key": ("rejected" if wants else "needed") if key else ("needed" if wants else None)}
    sst, body = mc.http(url + "/slots", api_key=key, timeout=2)
    if sst == 200:
        try:
            sl = json.loads(body)
            out.update(slots=len(sl), busy=sum(1 for x in sl if x.get("is_processing")))
        except (ValueError, AttributeError, TypeError):
            pass
    return out


def server_rows(main, extra, od_port=None):
    """LAUNCHER-1217: every server this launcher tracks, one row each, for the Agents card: [{role, model, port, url, state, status}]. `main` = the main Runner,
    `extra` = {port: Runner} (second and third servers, group starts), `od_port` = the on-demand listener's port when it is not the main server already.
    status: running (ready / waiting for the first request) | starting | stopped (anything else: idle, stopping, exited, failed). The main server is listed once
    it has had a model; the extra ones until the launcher drops them."""
    def row(role, r, port):
        st = r.state
        mf = os.path.basename(str((r.settings or {}).get("model") or "").replace("\\", "/"))
        return {"role": role, "model": mf, "port": port, "url": f"http://127.0.0.1:{port}", "state": st,
                "status": "running" if st in ("ready", "waiting") else "starting" if st == "starting" else "stopped"}
    rows = []
    if main.state != "idle" or (main.settings or {}).get("model"):
        rows.append(row("main", main, int((main.settings or {}).get("port") or 8080)))
    ords = ("second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")
    for i, port in enumerate(sorted(extra)):
        rows.append(row((ords[i] if i < len(ords) else f"server {i + 2}") + (" server" if i < len(ords) else ""), extra[port], int(port)))
    if od_port and od_port not in {r["port"] for r in rows}:
        rows.append({"role": "on-demand listener", "model": "", "port": od_port, "url": f"http://127.0.0.1:{od_port}", "state": "waiting", "status": "running"})
    return rows


def peek_servers(ports=None, own=None, extra=()):
    """peek_server() for the usual ports at once (closed ports answer at once); `own` = the port of the server this page started, `extra` = the ports of the
    further servers it started (GUI-013)."""
    res, ports = {}, list(ports or PEEK_PORTS)
    mine = {own, on_demand_port(), *extra} - {None}
    ts = [threading.Thread(target=lambda p=p: res.__setitem__(p, peek_server(p, trusted=p in mine)), daemon=True) for p in ports]
    for t in ts:
        t.start()
    for t in ts:
        t.join(15)
    return [dict(res[p], started_here=p == own or p in extra) for p in ports if p in res and res[p].get("up")]


# Measured decode speeds from README "Results" / the old Windows results diary (docs/results/archive/results-windows-desktop.md, in git history at 2ebe88b5), by model family (gguf_plan.model_key) and file size (GB, so each quant has its own
# row): (machine, RAM GB, setting, stock tok/s or None, moe-cache tok/s, where). Machines: laptop = i7-13620H, 31 GB RAM, RTX 4060 8 GB, Linux;
# PC = Ryzen 9 7950X, 32 GB RAM, RX 9070 XT 16 GB, Windows (cold, ABBA, launcher defaults, RESULTS 59-60).
LAPTOP, PC = "laptop", "PC"
# README "Where it does not help", first bullet (v0.3.8): the evidence for running the plugin on a model that fits in RAM with some expert layers on the CPU
PARTIAL_FIT_EVIDENCE = ("Evidence: our test laptop (8 GB card, one model) was faster with the plugin in early paired runs, but a later re-run on the release code did not reproduce that; "
                        "our test PC (16 GB), Qwen3.6-35B in a 65k conversation, was about the same as stock with the plugin forced on (dated: v0.3.8 with llama.cpp b12064; not measured again on this release); a later one-run forecast was slower, with arms that also differed in -ub, KV type and CPU expert layers. So on your machine it can be slower. --stock or NJAE_STOCK_WHEN_FITS=1 runs plain llama-server instead.")
MEASURED = {
    ("qwen35moe-41x256", 21.7): [(LAPTOP, 24, "fits in RAM (warm)", 42.9, 36.6, "RESULTS 44 (plugin forced); the launcher now runs the plugin when expert layers stay on the CPU"),
                                 (LAPTOP, 12, "8 GB GPU", 6.9, 22.6, "RESULTS 44"), (LAPTOP, 12, "no GPU", 3.1, 9.9, "RESULTS 5"),
                                 (PC, 32, "fits in RAM, agent context", 43.6, 43.1, "RESULTS 60; about 72 with --mtp (plugin forced); the launcher now runs the plugin when expert layers stay on the CPU")],
    ("qwen4exp-48x512", 68.0): [(LAPTOP, 24, "8 GB GPU", 5.2, 12.5, "RESULTS 44; 17.6 with --hybrid (approximate), RESULTS 31"),
                                (PC, 32, "16 GB GPU", 14.89, 21.94, "RESULTS 59; agent sessions 2.0-2.4x faster, RESULTS 60"),
                                (PC, 16, "16 GB GPU, --ram 16", None, 20.03, "RESULTS 60: 92 % of the 24 GB speed")],
    ("qwen4exp-48x512", 66.4): [(PC, 32, "16 GB GPU", 18.41, 22.16, "RESULTS 63 (Q2_0, the faster file; IQ3_XXS is the default): prompts 2.33x stock")],
    ("qwen4exp-48x512", 58.4): [(PC, 32, "16 GB GPU, coding agent", None, 21.24, "RESULTS 63 (Coder IQ1_M): agent session 24 % shorter than IQ2_XS")],
    ("qwen4exp-48x512", 76.0): [(PC, 32, "16 GB GPU", 15.14, 19.86, "RESULTS 59")],
    ("qwen4exp-48x512", 83.6): [(PC, 32, "16 GB GPU", 12.92, 17.28, "RESULTS 59")],
    ("qwen35moe-48x256", 36.6): [(LAPTOP, 24, "8 GB GPU", 1.89, 7.7, "RESULTS 45; 9.0 with --fast"),
                                 (PC, 32, "16 GB GPU", 15.95, 19.73, "RESULTS 61 (re-measured; RESULTS 59 had 13.88 / 16.13)")],
    ("qwen35moe-48x256", 44.7): [(LAPTOP, 24, "8 GB GPU", 1.10, 5.7, "RESULTS 45; 6.8 with --fast")],
    ("qwen35moe-48x256", 60.2): [(LAPTOP, 24, "8 GB GPU", 0.91, 3.7, "RESULTS 45; 4.5 with --fast")],
    ("glm5-next-46x288", 101.8): [(LAPTOP, 24, "8 GB GPU", 0.32, 1.75, "RESULTS 26; 2.1 with --fast"),
                                  (PC, 32, "16 GB GPU", 2.21, 4.44, "RESULTS 59; 6.92 with --mtp, same text, RESULTS 60")],
}


def measured(path, size):
    """Lines like 'laptop, 12 GB RAM, 8 GB GPU: stock 6.9, njae 22.6 tok/s (RESULTS 44)' for a model measured before; [] otherwise."""
    if not catalogue.SHOW_MEASURED_SPEED:       # v0.3.9 ships no speed figures (the table above stays as a record for v0.3.9.1)
        return []
    try:
        mc.planner_path()
        from gguf_plan import model_key
        key = model_key(path)
    except Exception:
        return []
    # the closest size within 3 % (Flash-Next Q2_0 66.4 GB and IQ2_XS 68.0 GB are both within 3 % of each other)
    near = [(abs(size / 1e9 - gbs), rows) for (k, gbs), rows in MEASURED.items() if k == key and abs(size / 1e9 - gbs) <= 0.03 * gbs]
    if not near:
        return []
    rows = min(near, key=lambda x: x[0])[1]
    return [f"{where}, {ram} GB RAM, {what}: " + (f"stock {st} tok/s, " if st is not None else "") + f"njae {mc_} tok/s ({src})"
            for where, ram, what, st, mc_, src in rows]


def summary(out, mode="default", engine="auto"):
    """One plain sentence: why this mode (I33). Built from the verdict and the numbers plan_model() already has."""
    kind, size, avail, n = out.get("kind"), out.get("size") or 0, out.get("avail"), out.get("numbers") or {}
    room = f"the {gb(avail)} this server may use" if avail else "the memory this server may use"
    if kind == "error":
        return "The planner could not read this model, so the page cannot say how it would run."
    if kind == "gpu":
        return "Every layer of experts fits in the graphics card's memory, so the cache has nothing to do."
    if kind == "stock" and engine == "stock" and avail and size + HEADROOM > avail:
        return (f"Stock llama-server because you chose Run as Stock: the model ({gb(size)}) is bigger than {room}, "
                "so njae is usually faster here. Use it to compare.")
    if kind == "stock" and n.get("n_cpu_moe") == 0:
        return (f"Stock llama-server: the model ({gb(size)}) fits in {room} and every layer of experts fits in the graphics card, "
                "so the plain llama-server is the right choice.")
    if kind == "stock":
        return (f"Stock llama-server: the model ({gb(size)}) fits in {room} and the launcher keeps stock here (--stock, NJAE_STOCK_WHEN_FITS=1, "
                "or no plugin build that loads with this llama-server).")
    if kind == "cache" and avail and size + HEADROOM <= avail and mode in ("default", "exact") and engine != "plugin":
        return (f"njae: the model ({gb(size)}) fits in {room}, but some layers keep their experts on the CPU, and there the plugin's expert executor runs by default. "
                + PARTIAL_FIT_EVIDENCE)
    if kind == "cache":
        x = f"{size / avail:.1f}x" if avail and size > avail else "more than"
        cpu, cache = n.get("cpu_experts_GiB"), n.get("cache_GiB")
        held = f" keeps {min(100, 100 * cache / cpu):.0f} % of the experts that run on the CPU in RAM and" if cpu and cache is not None else ""
        if avail and size + HEADROOM <= avail:
            return f"njae, as you chose: the model ({gb(size)}) fits in {room}, so stock would likely be faster."
        tail = {"fast": " --fast skips a few rarely used experts that are not in RAM (some tokens differ; faster only in a laptop test, no win on the PC).",
                "hybrid": " --hybrid also runs the most used experts on the GPU (experimental, answers differ).",
                "max": " --preset max turns on every speed-up that passed its quality gate for this model (answers are NOT identical to stock's; the start lines say what was left out)."}.get(mode, " The answers are the same as stock's (Exact)." if mode == "exact" else " Default settings: answers are not byte-identical to plain llama.cpp's (Exact keeps them identical).")
        return (f"njae: the model ({gb(size)}) is {x} {room}. Stock llama-server would keep re-reading it from the disk; "
                f"the cache{held} reads the rest only when needed." + tail)
    return ""


def measured_here(path, rows=None):
    """The Quick benchmark's stock vs njae pairs for this model file on this computer (bench.csv, newest first, at most 3), as lines."""
    name = os.path.basename(path)
    rows = bench_compare(read_bench_rows(500) if rows is None else rows)
    out = []
    for r in sorted(rows, key=lambda r: r.get("moe_time") or "", reverse=True):
        if r["model"] != name:
            continue
        x = f" ({r['decode_x']:.2f}x)" if r.get("decode_x") else ""
        out.append(f"{r['moe_time'] or '?'}, RAM {r['ram_gb']}, {r['start']} start: stock {r['stock_decode']} tok/s, {r['mode']} {r['moe_decode']} tok/s{x}")
    return out[:3]


def gb(x):
    return f"{x / 1e9:.1f} GB"


def windows_amd_rules(gpu, path, agent=False, windows=WINDOWS):
    """The launcher's Windows + AMD rules that apply to this model, as [reasons in the launcher's words] (today: context checkpoints off for some
    models; the old "all experts on the CPU when the model is bigger than RAM" rule was dropped, PC test 2026-10-27: GPU expert layers are faster).
    gpu: {device, adapter} as windows_gpu_once finds it. Same conditions as moe_cache.server(); the checkpoint rule is the launcher's own function."""
    if not (windows and gpu and str(gpu.get("device", "")).startswith("Vulkan") and re.search(r"AMD|Radeon", gpu.get("adapter", ""))):
        return []
    reasons = []
    import contextlib, io
    buf, was = io.StringIO(), mc.WINDOWS
    try:
        mc.WINDOWS = True                        # the function checks it; here the caller already decided this is Windows
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            args = mc.amd_windows_checkpoint_args((gpu["device"], gpu["adapter"], 0), path, [], agent=agent)
    except Exception:
        args = []
    finally:
        mc.WINDOWS = was
    if args:
        reasons.append("Windows + AMD: " + buf.getvalue().strip().replace("njae: ", "", 1))
    return reasons


def dense_verdict(out, path, size, avail, stock_fits, vram, ctx, ram):
    """AUDIT-PUBLIC 2 / critic M2: the page's verdict for a dense GGUF (no expert tensors). The launcher runs it as plain llama-server: it fits the GPU or the memory the server
    may use, or llama.cpp's --fit puts the layers that do not fit on the CPU (no plugin: nothing to cache). vram: GiB text from the page, or None (the free VRAM read now).
    Never "cannot plan this model"."""
    R = out["reasons"]
    try:
        vb = float(vram) * GIB if vram else system_info().get("vram_free")      # None = no GPU / unknown, 0 = a GPU with nothing free (critic m-g)
    except (TypeError, ValueError):
        vb = None
    try:
        mc.planner_path()
        from gguf_plan import kv_bytes, shards_found as shards      # a listing line (LAUNCHER-1984)
        kvb = kv_bytes(shards(path)[0], int(ctx))
    except Exception:
        kvb = None
    key, words = picker.dense_fit_words(size, avail, vb, kvb, vram_free=True) if avail else ("unknown", "")
    if key == "gpu":
        out.update(kind="dense", verdict="dense model: plain llama-server (fits in GPU memory)" if kvb else "dense model: plain llama-server (weights fit in GPU memory)")
    elif key == "spill":
        out.update(kind="dense", verdict=("dense model: plain llama-server (fits in RAM, no free GPU memory right now: llama.cpp's --fit places the layers, likely few on the GPU, so slower: a forecast, not measured)" if vb == 0
                                          else "dense model: plain llama-server (fits in RAM, not in GPU memory: part of the layers run on the CPU, slower)"))
    elif key == "ram" or (key == "unknown" and stock_fits):
        out.update(kind="dense", verdict="dense model: plain llama-server (fits in RAM)")
    elif key == "split":
        out.update(kind="dense", verdict="dense model: bigger than RAM alone, part of the layers run on the CPU")
    elif key == "drive":
        out.update(kind="dense", verdict="dense model: bigger than free RAM and GPU, layers run from the drive")
    else:
        out.update(kind="dense", verdict="dense model: plain llama-server")
    R.append("a dense model has no experts, so the expert cache has nothing to manage: the launcher starts plain llama-server and llama.cpp's --fit places the layers by free GPU memory"
             + (f" ({words})" if words else ""))
    if key in ("spill", "split", "drive"):
        R.append("a dense model runs every layer for every token: layers on the CPU (or read from the drive) make it slow, and njae cannot change that; a smaller quant or more memory can")
    R.append("the launcher keeps the FFN weights of the last layers in RAM instead of a plain layer split when the model is bigger than the GPU and this helps (its start lines say which); "
             "--approx, --fast and --hybrid do not apply to it")
    if not words:       # critic m6: say what is not known instead of ending the sentence there
        words = "the memory this server may use is not known here, so whether it fits is not judged" if key == "unknown" and not stock_fits else "fits in RAM"
    out["summary"] = ("Dense model: no expert layers, so the cache has nothing to do. " + (words[0].upper() + words[1:] + "." if words else "")
                      + (" The launcher still starts it (llama.cpp's --fit)." if key in ("spill", "split", "drive") else ""))
    return out


def running_model_kind(args, s):
    """"dense" / "moe" / "" for the model of the server these arguments start (its -m, else the first plain argument, else the page's model); "" when no file is known."""
    mp = next((args[i + 1] for i, x in enumerate(args) if x in ("-m", "--model") and i + 1 < len(args)), None)
    if not mp:
        mp = next((x for x in args if x.lower().endswith(".gguf")), None) or (s or {}).get("model")
    try:
        return model_kind(mp) if mp and os.path.isfile(mp) else ""
    except Exception:
        return ""


def plan_model(path, ram=None, vram=None, ctx=8192, mode="default", agent=False, engine="auto", mtp=None, ls=None, leave_room=False, no_long_prompt=False, approx=""):
    """Verdict, mode and the reasons for one model under these settings. ram in GB, vram in GiB (the launcher's units).
    engine: auto (the launcher decides), plugin (--always-plugin) or stock (--stock). mtp: None (auto), True, False; ls: llama-server for its MTP check."""
    if engine == "stock":
        mode = "exact"                             # --fast, --hybrid and --preset max need the plugin; the page forces Exact with --stock
    if leave_room and not ram:
        ram = mc.leave_room_ram_gb(mc.Machine())    # the launcher's --leave-room budget, so the fit decision below is the one the start makes
    stock_fits, size, avail = mc.decide(path, ram)     # the launcher's own stock-or-plugin rule: does it fit?
    size = size or 0
    gpu = _GPU["gpu"] if WINDOWS else None
    if vram is None and gpu and gpu.get("free") and not gpu.get("integrated"):
        vram = f"{gpu['free'] / GIB:.2f}"          # as the launcher: on Windows without nvidia-smi it passes the free VRAM it found to the planner
    amd_reasons = windows_amd_rules(gpu, path, agent, windows=WINDOWS)
    out = {"path": path, "size": size, "avail": avail, "reasons": [], "numbers": {}, "measured": measured(path, size), "here": measured_here(path)}
    try:
        out["identity"] = mm.identity(path).to_dict(paths=False)        # the same facts bench-report and the saved sessions use: arch, experts, quant, header hash
    except Exception:
        out["identity"] = None
    R = out["reasons"]
    try:
        mc.planner_path()
        from gguf_plan import missing_parts, split_refusal, refused_text
        bad = split_refusal(path)
        gone = [] if bad else missing_parts(path)
    except Exception:
        bad, gone = None, []
    if bad:          # LAUNCHER-2023 N1: a split-model name that is not a real part set: its own advice (rename), not "put every part in the same folder"
        R.append(refused_text(os.path.basename(path), bad))
        out.update(kind="error", verdict="not a real split-model name", summary=f"{os.path.basename(path)}: {bad}; rename the file, so it cannot start.")
        return out
    if gone:          # LAUNCHER-1984: a split model with a part missing is shown as incomplete, never as a smaller model
        R.append(f"incomplete: {', '.join(gone)} missing next to {os.path.basename(path)} (put every part in the same folder)")
        out.update(kind="error", verdict=f"incomplete model: {len(gone)} part(s) missing", summary=f"Incomplete split model: {', '.join(gone)} not found next to it, so it cannot start.")
        return out
    if avail:
        R.append(f"model {gb(size)} {'+' if stock_fits else 'plus'} {HEADROOM / 1e9:.1f} GB headroom "
                 f"{'fits in' if stock_fits else 'is more than'} the {gb(avail)} the server may use"
                 + (" (--ram)" if ram else " (available RAM now)"))
    else:
        R.append("free RAM unknown: set a RAM budget")
    try:
        lp = launcher_view(path, ram, vram, ctx, mode, agent, engine, mtp, ls, leave_room, no_long_prompt)     # engine, GPU layers, micro-batch, KV: what the launcher would start with
        plan, tuned, stock = lp.planner_info, lp.tuned, lp.engine == "stock"
    except Exception as e:
        if model_kind(path) == "dense":
            return dense_verdict(out, path, size, avail, stock_fits, vram, ctx, ram)         # AUDIT-PUBLIC 2: the launcher plans a dense model by --fit; the page says so
        stock = mc.decide(path, ram, plugin_wanted=engine == "plugin" or mode in ("fast", "hybrid", "max"), stock_wanted=engine == "stock")[0]
        out.update(kind="stock" if stock else "error", verdict=("stock llama-server" + ("" if stock_fits else ", as asked (--stock)")) if stock else "cannot plan this model")
        R.append(f"planner: {e}" + (" (not a MoE model: njae has nothing to manage; llama-server runs it stock)" if "MoE" in str(e) else ""))
        out["summary"] = ("Stock llama-server: this is not a MoE model, so njae has nothing to manage." if "MoE" in str(e) and stock
                          else summary(out, mode, engine))
        return out
    no_vram = bool(tuned) and any("no GPU memory information" in w for w in tuned.get("why", []))
    out["numbers"] = lp.numbers()                      # ENGINE-029: the launch plan's own figures (placement, micro-batch, KV, model sizes)
    ncmoe, layers, gpu_layers = out["numbers"]["n_cpu_moe"], out["numbers"]["layers"], out["numbers"]["gpu_expert_layers"]
    if stock and not stock_fits:
        out.update(kind="stock", verdict="runs stock llama-server, as asked (bigger than free RAM; to compare)")
        R.append("--stock: no plugin; experts that are not in the file cache are read from the SSD by the OS (usually much slower than njae "
                 "when the model is bigger than RAM; run the Quick benchmark in both to see it)")
    elif stock:
        # the launcher's own decision (lp.engine, which includes plugin_for_partial_offload) says stock for a model that fits in RAM
        if ncmoe == 0:
            out.update(kind="stock", verdict="fits in RAM and every expert fits the GPU: stock llama-server")
            R.append("every layer of experts fits in VRAM next to the rest of the model: the launcher runs plain llama-server, the plugin has nothing to do")
        else:
            out.update(kind="stock", verdict="fits in RAM: stock llama-server (the launcher keeps stock here)")
            R.append("the launcher keeps stock llama-server for a model that fits in RAM when --stock or NJAE_STOCK_WHEN_FITS=1 is set or no plugin build "
                     "loads with this llama-server; otherwise it runs the plugin while some expert layers stay on the CPU")
    elif ncmoe == 0:
        out.update(kind="gpu", verdict="all experts fit on the GPU")
        R.append("every layer of experts fits in VRAM next to the rest of the model: the cache has nothing to manage")
    elif stock_fits and mode in ("default", "exact") and engine != "plugin":
        # the launcher's plugin_for_partial_offload (v0.3.8): fits in RAM, some expert layers on the CPU -> the plugin runs by default
        out.update(kind="cache", verdict="runs with njae (fits in RAM, some expert layers stay on the CPU)")
        R.append(PARTIAL_FIT_EVIDENCE)
    else:
        name = {"fast": "njae --fast", "hybrid": "njae --hybrid", "max": "njae --preset max"}.get(mode, "njae")
        why = "you chose --always-plugin" if mode in ("default", "exact") else mode + " needs the plugin"
        out.update(kind="cache", verdict=f"runs with {name} (fits in RAM, but {why})" if stock_fits else f"runs with {name} (bigger than free RAM)")
        if mode == "fast":
            R.append("--fast skips low-ranked experts that are not in RAM: about 1 token in 40-50 differs from stock; faster only in a laptop test with memory far below the model, no win on the PC")
        elif mode == "hybrid":
            R.append("--hybrid computes the most used experts on the GPU from a bank, the rest on the CPU (output differs from stock)")
        elif mode == "max":
            R.append("--preset max turns on the strongest speed-up per class that has a passing quality-gate record for this model (answers are NOT identical to plain llama.cpp's); the start lines say which ones were left out and why")
        elif mode == "exact":
            R.append("exact (--exact): same output as plain llama.cpp, so no long-prompt mode and no MTP unless you set it (the KV cache is f16 anyway); experts that are not in RAM are read from the SSD")
        else:
            lp_text = ("long-prompt mode off: the model fits in RAM; --long-prompt asks for it" if stock_fits else          # LAUNCHER-1382: as the launcher, also with --always-plugin
                       "long-prompt mode from 32k to 128k context when the card has room: -ub 4096 with the f16 KV cache, quality not measured")
            R.append(f"default: the launcher's own settings ({lp_text}; the KV cache is f16, q8_0 only when f16 cannot fit the GPU at all (the 4-bit steps are off: --kv-4bit); MTP drafting where the model has the head, prompt n-gram drafting for any dense, non-recurrent model: both on by default; MTP Off turns MTP off); answers can differ slightly from plain llama.cpp; experts that are not in RAM are read from the SSD")
    shown_free = out["numbers"].get("free_vram_GiB", plan["free_vram_GiB"])        # LAUNCHER-1152: the figure the placement planned with (the room), not the driver's
    if gpu_layers:
        R.append(f"{gpu_layers} of {layers} layers keep their experts on the GPU ({shown_free:.1f} GiB free VRAM)")
    elif out["kind"] != "stock" or plan["free_vram_GiB"] == 0:
        R.append("no layer of experts fits on the GPU" if plan["free_vram_GiB"] else "no GPU with its own memory found: all experts on the CPU")
    if out["kind"] == "cache":
        cpu = plan["cpu_experts_GiB"]
        pct = min(100, 100 * plan["cache_GiB"] / cpu) if cpu else 100
        R.append(f"expert cache {plan['cache_GiB']:.1f} GiB holds {pct:.0f} % of the {cpu:.1f} GiB of CPU experts"
                 + ("" if pct >= 100 else "; the rest are read from the SSD when needed"))
        lim = float(ram) * 1e9 if ram else mc.mem_total()
        if mode in ("default", "exact") and lim and size > 2 * lim:
            R.append(f"the model is {size / lim:.1f}x the memory: --fast skips rarely needed experts (changes some tokens; faster only in a laptop test with memory far below the model, no win on the PC; off by default)")
    R.extend(amd_reasons)
    for w in (tuned or {}).get("why", []):
        if not no_vram:
            R.append("tuner: " + w)
    if plan.get("note"):
        R.append("planner: " + plan["note"])
    m = mtp_reason(path, mtp, agent, ls, approx, engine)
    if m:
        R.append(m)
    out["summary"] = summary(out, mode, engine)
    return out


def server_args(s):
    """njae server arguments for the page's settings."""
    a = [s["model"], "--port", str(int(s.get("port") or 8080)), "--ctx", str(int(s.get("ctx") or (65536 if s.get("agent") else 8192)))]
    if s.get("ram"):
        a += ["--ram", str(float(s["ram"]))]
    if s.get("vram"):
        a += ["--vram", str(float(s["vram"]))]
    if s.get("engine") == "stock":
        a.append("--stock")                # to compare: no plugin whatever the size (the mode is exact then)
    elif s.get("mode") == "fast":
        a.append("--fast")
    elif s.get("mode") == "hybrid":
        a.append("--hybrid")
    elif s.get("mode") == "max":
        a += ["--preset", "max"]
    elif s.get("engine") == "plugin":
        a.append("--always-plugin")
    if s.get("approx") in ("safe", "careful", "aggressive") and s.get("mode") != "max":   # LAUNCHER-1770: the launcher refuses --preset max with --approx, and the preset sets the tier itself
        a += ["--approx", s["approx"]]       # QUALITY-970: opt-in tiers that change answers; the launcher refuses a model without a gate record
    elif s.get("engine") != "stock" and s.get("mode") == "exact":
        a.append("--exact")                # Exact = same output as plain llama.cpp (also turns the long-prompt mode and the MTP default off); Default passes no flag (OWNER 2026-11-09)
    if s.get("mtp") in (True, False):
        a.append("--mtp" if s["mtp"] else "--no-mtp")
    if s.get("agent"):
        a.append("--agent")
        if s.get("no_warm"):
            a.append("--no-warm")          # neither restores nor saves agent conversations
    if s.get("leave_room"):
        a.append("--leave-room")
    if s.get("no_long_prompt"):
        a.append("--no-long-prompt")       # the long-prompt mode (-ub 4096 with the f16 KV cache when the memory plan allows; quality not measured) is the default since 2026-11-08; unticking it opts out
    if s.get("peers"):
        a.append("--peers")                # MULTIMODEL-010: plugin servers of one group trade memory at run time (the maintainers' private note TWO_MODELS_DESIGN)
    if s.get("share_ram"):
        a.append("--share-ram")            # a second server next to a running one: count the RAM the other llama-servers hold
    if s.get("llama_server"):
        a += ["--llama-server", s["llama_server"]]
    return a + ["--"] + list(s.get("llama_extra") or []) + ["--metrics"]          # the API key goes to the launcher in LLAMA_API_KEY (child_env), never on a command line


def on_demand_args(s):
    """GUI-022: `njae on-demand` arguments that remember the page's settings (the listener adds --agent itself and takes --port as its own option)."""
    a = server_args(s)
    i = a.index("--")
    # --remember-only: without it `on-demand MODEL ...` goes on as the listener and never returns, so this step hung for good (GUI-776) and the page
    # held no process to stop (GUI-777); the page starts the listener itself below
    return [x for x in a[:i] if x != "--agent"] + ["--remember-only"] + a[i:]


def masked_words(words):
    """TOOLS-1902: the words as the page's log shows them: the value of an --api-key or --hf-token (also the --flag=value form) is replaced, so a later route that lets model-server
    words reach the on-demand step cannot print a secret in a log line. The next word is always taken as the value, as llama-server does."""
    out, hide = [], False
    for w in words:
        if hide:
            out.append("(hidden)")
            hide = False
        elif w in ("--api-key", "--hf-token"):
            out.append(w)
            hide = True
        elif w.startswith(("--api-key=", "--hf-token=")):
            out.append(w.split("=", 1)[0] + "=(hidden)")
        else:
            out.append(w)
    return out


def shown_command(s, windows=None):
    """The command as the page shows it, in a form the user's shell can run. Windows (PowerShell, which runs it as shown): an argument with a space or any
    of & ( ) ^ | < > % " ' ; , $ ` { } is put in single quotes (' doubled), and the key is `$env:LLAMA_API_KEY = 'KEY'; ` (the NAME=value prefix is
    not valid in cmd.exe or PowerShell). Elsewhere: double quotes around an argument with a space, `LLAMA_API_KEY=KEY ` in front."""
    win = (os.name == "nt") if windows is None else windows
    args = ["njae-server"] + server_args(s)
    if win:
        def q(x):
            return x if x and re.fullmatch(r"[A-Za-z0-9_@+=:./\\-]+", x) else "'" + x.replace("'", "''") + "'"
        return ("$env:LLAMA_API_KEY = 'KEY'; " if s.get("api_key") else "") + " ".join(q(x) for x in args)
    return ("LLAMA_API_KEY=KEY " if s.get("api_key") else "") + " ".join(('"' + x + '"') if " " in x else x for x in args)


def dry_run(s):
    """The launcher's decision for these settings, as the lines the page shows: the launch plan (--plan-json: the reasons, the command, the warnings);
    a launcher from before --plan-json is asked with --dry-run and its text is shown as it comes."""
    a = server_args(s)
    key = s.get("api_key")
    def run(flag):
        b = list(a)
        b.insert(b.index("--"), flag)          # a launcher option: after the -- it would go to llama-server
        env = child_env(key)
        skip = restart_skip_pids()
        if skip:      # the preview plans a restart of the page's server: the server it stops first is not "another" one (critic N4)
            env["MOE_CACHE_SHARE_RAM_SKIP"] = ",".join(str(p) for p in sorted(skip | mc.share_ram_skip()))
        return subprocess.run(LAUNCHER + b, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, env=env)
    r = run("--plan-json")
    try:
        lines = json.loads(r.stdout)["dry_run_lines"]
    except Exception:
        r = run("--dry-run")
        lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
    return [l.replace(key, "KEY") if key else l for l in lines]


# ---- the running server ----

# Decision C (private notes, 2026-10-26): agent servers get a stable per-user random key from the launcher.
# The page asks the launcher for it (stdout: the key alone, exit 0), keeps it in memory, sends it in headers and to `connect` through the
# environment; never in a URL, a log line or the status JSON (the page fetches it from /api/key only for the Copy button).
KEY_CMD = [mc.python_cmd(), os.path.join(HERE, "bin", "moe_cache.py"), "key"]
ON_DEMAND_CMD = [mc.python_cmd(), os.path.join(HERE, "bin", "moe_cache.py"), "on-demand"]     # tests replace it with a fake listener
SHARE_CMD = [mc.python_cmd(), os.path.join(HERE, "bin", "moe_cache.py"), "bench-report"]    # "Share my numbers"; tests replace it with a fake
REPORT_DIR = os.path.join(mc.CACHE_DIR, "reports")
ISSUE_URL = "https://github.com/IbrahimSiddiqui007/moe-cache/issues/new?template=benchmark_report.yml"
MAX_REPORT = 200000


def launcher_key():
    """The launcher's key for agent servers; None when this launcher has none (before option C) or the command fails."""
    try:
        r = subprocess.run(KEY_CMD, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    except Exception:
        return None
    k = r.stdout.strip()
    return k if r.returncode == 0 and re.fullmatch(r"[\x21-\x7e]{8,200}", k) else None


def child_env(api_key=None):
    """The launcher's environment: stats on request, unbuffered UTF-8 output, and the API key (the launcher's --api-key default is LLAMA_API_KEY)."""
    env = dict(os.environ, MOE_CACHE_STATS_SIGNAL="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    env.pop("LLAMA_API_KEY", None)
    if api_key:
        env["LLAMA_API_KEY"] = api_key
    return env


def pick_descendant(procs, pid, prefix="llama"):
    """TOOLS-1642 item 2: the server process under `pid` from a process list [(pid, parent pid, exe name)], at any DEPTH below pid, not only a direct child. On Windows a
    venv python.exe is a redirector that starts the real python.exe, so the launcher's server is a grandchild and a direct-child match found nothing (the cache counters
    were then skipped without a word). The nearest match wins; breadth first; a process is never visited twice (a recycled parent id cannot loop it)."""
    kids = {}
    for p, pp, exe in procs:
        kids.setdefault(pp, []).append((p, exe))
    seen, level = {pid}, [pid]
    while level:
        nxt = []
        for parent in level:
            for p, exe in kids.get(parent, []):
                if p in seen:
                    continue
                if str(exe).lower().startswith(prefix):
                    return p
                seen.add(p)
                nxt.append(p)
        level = nxt
    return None


def win_procs():
    """Windows: every process as (pid, parent pid, exe name), from one Toolhelp snapshot; [] when the snapshot fails or off Windows."""
    if not WINDOWS:
        return []
    try:
        from ctypes import wintypes
        class PE(ctypes.Structure):
            _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                        ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                        ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                        ("szExeFile", ctypes.c_wchar * 260)]
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        snap = k.CreateToolhelp32Snapshot(2, 0)
        e = PE(); e.dwSize = ctypes.sizeof(PE)
        procs = []
        ok = k.Process32FirstW(wintypes.HANDLE(snap), ctypes.byref(e))
        while ok:
            procs.append((e.th32ProcessID, e.th32ParentProcessID, e.szExeFile))
            ok = k.Process32NextW(wintypes.HANDLE(snap), ctypes.byref(e))
        k.CloseHandle(wintypes.HANDLE(snap))
        return procs
    except Exception:
        return []


def server_running(pid):
    """LAUNCHER-2066: True while `pid` is a running llama-server (Windows: the pid is in the process list with a llama* image, so a reused pid of another
    program is not counted; elsewhere alive(pid))."""
    if not pid:
        return False
    if WINDOWS:
        return any(p == pid and str(exe).lower().startswith("llama") for p, _, exe in win_procs())
    return alive(pid)


def child_pid(pid):
    """The launcher's child (the server); None when there is none yet. Windows: found at any depth below pid (pick_descendant)."""
    if WINDOWS:
        procs = win_procs()
        return pick_descendant(procs, pid) if procs else None
    # the launcher also runs short helpers first (planner/plan.py, `llama-server --help`): take the child that serves (--port on its command line)
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            for k in open(f"/proc/{pid}/task/{t}/children", encoding="utf-8").read().split():
                try:
                    if b"\0--port\0" in open(f"/proc/{k}/cmdline", "rb").read():
                        return int(k)
                except OSError:
                    pass
    except (OSError, ValueError):
        pass
    return None


def alive(pid):
    if not pid:
        return False
    if WINDOWS:
        try:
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
    return os.path.isdir(f"/proc/{pid}") or _kill0(pid)


def _kill0(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def catches_usr1(pid, sig=None):
    """Linux: True when the process handles SIGUSR1 (or sig; the plugin installs the handler; stock llama-server would die of it)."""
    try:
        for line in open(f"/proc/{pid}/status", encoding="utf-8"):
            if line.startswith("SigCgt:"):
                return bool(int(line.split()[1], 16) >> ((sig or signal.SIGUSR1) - 1) & 1)
    except (OSError, ValueError, AttributeError):
        pass
    return False


def ask_idle_release(pid):
    """Ask the plugin in llama-server `pid` to give its cache's RAM back while the server idles (N3); False when it cannot be asked (stock)."""
    if WINDOWS:
        try:
            k = ctypes.windll.kernel32
            h = k.OpenEventW(0x0002, False, f"Local\\moe-cache-idle-{pid}")
            if not h:
                return False
            k.SetEvent(h); k.CloseHandle(h)
            return True
        except Exception:
            return False
    if catches_usr1(pid, signal.SIGUSR2):
        try:
            os.kill(pid, signal.SIGUSR2)
            return True
        except OSError:
            pass
    return False


def ask_snapshot(pid):
    """Ask the plugin in llama-server `pid` for one 'moe-cache-stats {json}' line; False when it cannot be asked."""
    if WINDOWS:
        try:
            k = ctypes.windll.kernel32
            h = k.OpenEventW(0x0002, False, f"Local\\moe-cache-stats-{pid}")
            if not h:
                return False
            k.SetEvent(h); k.CloseHandle(h)
            return True
        except Exception:
            return False
    if catches_usr1(pid):
        try:
            os.kill(pid, signal.SIGUSR1)
            return True
        except OSError:
            pass
    return False


_ARGS_CACHE = {}


def token_mode_status(plan, mtp_on, s):
    """TOKEN_MODES rows (bin/moe_cache_approx.py) with whether each is in use in this run: True / False, None when this run cannot tell (no environment on Windows)."""
    import moe_cache_approx as ap
    env = plan.get("env") or {}
    known = bool(env)
    kv = (plan.get("kv_k") or "").startswith("q8")
    user_kv = kv and (s.get("mode") in ("fast", "max") or bool(s.get("approx")))     # the 8-bit cache the user asked for (--fast / --preset max / --approx) is kv8; otherwise the launcher chose it because f16 does not fit (kv-fit)
    on = {"kv8": user_kv, "kv-fit": kv and not user_kv, "long-prompt": str(plan.get("ub")) == "4096", "mtp": mtp_on,
          "fast1": env.get("MOE_CACHE_ROUTE") == "skip" if known else None, "fast2": (env.get("MOE_CACHE_ROUTE_DROP") == "4") if known else None,
          "fewer": (int(env.get("MOE_CACHE_FEWER") or 0) > 0) if known else None, "approx-tiers": bool(s.get("approx"))}
    return [{"id": m["id"], "what": m["what"], "switch": m["switch"], "status": m["status"], "active": on.get(m["id"])} for m in ap.TOKEN_MODES]


def process_args(pid):
    """(argv, NJAE_* environment) of llama-server `pid`, read once per pid: the plan as it really runs (-ub, KV type, layers), not as asked.
    Linux: /proc. Windows: one CIM query for the command line (no admin; the environment is not readable there). ([], {}) when unknown."""
    hit = _ARGS_CACHE.get(pid)
    if hit and (hit[0] or time.time() - hit[2] < 30):          # an empty answer (not readable yet) is kept for 30 s: the page must not start PowerShell every 2 s
        return hit[0], hit[1]
    argv, env = [], {}
    try:
        if WINDOWS:
            r = subprocess.run([win_tool("powershell"), "-NoProfile", "-NonInteractive", "-Command",
                                f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
            argv = monitor.split_command(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else []
        else:
            with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
                argv = [x.decode("utf-8", "replace") for x in f.read().split(b"\0") if x]
            try:
                with open(f"/proc/{int(pid)}/environ", "rb") as f:
                    for kv in f.read().split(b"\0"):
                        k, _, v = kv.decode("utf-8", "replace").partition("=")
                        if k.startswith("MOE_CACHE_") and k not in ("MOE_CACHE_API_KEY",) and "KEY" not in k:
                            env[k] = v[:200]
                        elif k in ("LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V"):      # the plan's KV type (monitor.plan_from_args)
                            env[k] = v[:40]
                env["_environ_read"] = "1"
            except OSError:
                pass
    except Exception:
        argv = []
    if len(_ARGS_CACHE) > 50:
        _ARGS_CACHE.clear()
    _ARGS_CACHE[pid] = (argv, env, time.time())
    return argv, env


def proc_rss(pid):
    if WINDOWS:
        try:
            from ctypes import wintypes
            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
            k = ctypes.windll.kernel32
            k.OpenProcess.restype = wintypes.HANDLE
            h = k.OpenProcess(0x1000, False, pid)
            if not h:
                return None
            c = PMC(); c.cb = ctypes.sizeof(PMC)
            ok = k.K32GetProcessMemoryInfo(wintypes.HANDLE(h), ctypes.byref(c), c.cb)
            k.CloseHandle(wintypes.HANDLE(h))
            return float(c.WorkingSetSize) if ok else None
        except Exception:
            return None
    try:
        for line in open(f"/proc/{pid}/status", encoding="utf-8"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024.0
    except OSError:
        pass
    return None


# ---- agent sessions: the conversations the launcher's warm keeper saved (moe_cache.warm_keeper) ----
# One file per slot: slots/agent/<model alias>-c<ctx>[-<K type>-<V type>]-s<slot>.bin, written by llama-server's slot save (state file: 'ggsq' magic,
# version, token count, tokens, KV state) with the context checkpoints appended to the same file. The launcher restores the two largest files of
# the same model and settings at start; a half-written save is <name>.new.bin.
SESSION_RE = re.compile(r"^(?P<tag>.+)-s(?P<slot>\d+)\.bin$")
TAG_RE = re.compile(r"^(?P<model>.+?)(?:-[A-Za-z0-9_]+-\d+-[0-9a-f]{16})?-c(?P<ctx>\d+)(?:-(?P<kv>.+))?$")      # alias[-file-size-fingerprint]-c<ctx>[-K-V]
AGENT_WORDS = [("opencode", "OpenCode"), ("hermes", "Hermes"), ("claude code", "Claude Code"), ("aider", "Aider"), ("cline", "Cline"),
               ("continue.dev", "Continue"), ("roo code", "Roo Code"), ("goose", "Goose")]


def slot_dir():
    return os.path.join(mc.CACHE_DIR, "slots", "agent")


def session_tag(s):
    """The start of the tag the launcher gives this server's saved conversations (moe_cache.server: alias, then the model identity - file name, size,
    content fingerprint - then -c<context>, then the KV types, which the page does not know: a --fast or 128k-context server and an f16 one both match).
    Files of this server: tag_is_ours(file tag, session_tag(settings))."""
    model = s.get("model") or ""
    alias = mc.default_alias(model)
    ctx = int(s.get("ctx") or (65536 if s.get("agent") else 8192))
    ident = mc.model_identity(model, ctx).rsplit("-", 2)[0] if model else ""       # "<file>-<size>-<fp>-c<ctx>" (the two KV types dropped)
    if not ident:
        return re.sub(r"[^A-Za-z0-9_-]", "_", f"{alias}-c{ctx}").rstrip("-_")        # an unreadable model: nothing of it was saved under an identity
    return re.sub(r"[^A-Za-z0-9_-]", "_", f"{alias}-{ident}")


def tag_is_ours(file_tag, tag):
    return bool(tag) and (file_tag == tag or file_tag.startswith(tag + "-"))


def session_tokens(path, n_ids=0):
    """(token count, the first n_ids token ids) from a slot file's header; (None, []) when it is not one."""
    import struct
    try:
        with open(path, "rb") as f:
            magic, _, n = struct.unpack("<III", f.read(12))
            if magic != 0x67677371:                    # 'ggsq' (LLAMA_FILE_MAGIC_GGSQ)
                return None, []
            data = f.read(4 * min(n, n_ids))
            k = len(data) // 4                      # a truncated file gives what it has
            ids = list(struct.unpack(f"<{k}i", data[:4 * k])) if k else []
            return n, ids
    except (OSError, struct.error):
        return None, []


def guess_agent(text):
    """The agent whose name comes first in the conversation's start. First, not first in the list: Hermes' own prompt also names OpenCode and Claude Code
    (real prompts, tests/agent_sessions/real_prompts.json), and a longer start of it would have been called OpenCode."""
    t = (text or "").lower()
    hits = [(t.find(w), name) for w, name in AGENT_WORDS if w in t]
    return min(hits)[1] if hits else None


def warm_files():
    """Saved agent conversations (newest first), with what the file names and headers say."""
    out = []
    for f in glob.glob(os.path.join(glob.escape(slot_dir()), "*-s*.bin")):
        name = os.path.basename(f)
        m = SESSION_RE.match(name)
        if not m or name.endswith(".new.bin"):
            continue
        t = TAG_RE.match(m.group("tag"))
        try:
            st = os.stat(f)
        except OSError:
            continue
        out.append({"name": name, "size": st.st_size, "t": st.st_mtime, "slot": int(m.group("slot")), "tag": m.group("tag"),
                    "model": t.group("model") if t else m.group("tag"), "ctx": int(t.group("ctx")) if t else None,
                    "kv": (lambda kv: kv.split("-")[0] if len(set(kv.split("-"))) == 1 else kv)(t.group("kv")) if t and t.group("kv") else "f16", "tokens": session_tokens(f)[0]})
    return sorted(out, key=lambda x: -x["t"])


def move_to_trash(path):
    """Move a file to the platform's Trash / Recycle Bin and return where it went; raises when that is not possible (never a hard delete)."""
    path = os.path.abspath(path)
    if WINDOWS:
        from ctypes import wintypes
        class SHFILEOPSTRUCTW(ctypes.Structure):
            _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR), ("pTo", wintypes.LPCWSTR),
                        ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL), ("hNameMappings", ctypes.c_void_p),
                        ("lpszProgressTitle", wintypes.LPCWSTR)]
        # FO_DELETE with FOF_ALLOWUNDO = Recycle Bin; FOF_WANTNUKEWARNING asks the user before Windows would delete for good (e.g. bin too small)
        buf = ctypes.create_unicode_buffer(path + "\0")           # a list of paths ends with two NULs
        op = SHFILEOPSTRUCTW(None, 3, ctypes.cast(buf, wintypes.LPCWSTR), None, 0x40 | 0x10 | 0x4 | 0x400 | 0x4000, False, None, None)
        rc = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
        if rc != 0 or op.fAnyOperationsAborted or os.path.exists(path):
            raise OSError(f"the Recycle Bin did not take it (code {rc})")
        return "the Recycle Bin"
    gio = shutil_which("gio")
    if gio:
        r = subprocess.run([gio, "trash", path], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        if r.returncode == 0 and not os.path.exists(path):
            return "the Trash"
    # the freedesktop.org Trash in the user's home (same file system as ~/.cache in the usual set-up): info file first, then a rename
    if sys.platform == "darwin":
        raise OSError("moving to the Trash is not supported on this system yet")
    import datetime, errno
    trash = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share"), "Trash")
    os.makedirs(os.path.join(trash, "files"), exist_ok=True); os.makedirs(os.path.join(trash, "info"), exist_ok=True)
    base, n = os.path.basename(path), 0
    while True:
        name = base if n == 0 else f"{base}.{n}"
        info = os.path.join(trash, "info", name + ".trashinfo")
        try:
            fd = os.open(info, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            break
        except FileExistsError:
            n += 1
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(f"[Trash Info]\nPath={urllib.parse.quote(path)}\nDeletionDate={datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}\n")
    try:
        os.rename(path, os.path.join(trash, "files", name))
    except OSError as e:
        os.unlink(info)
        if e.errno == errno.EXDEV:
            raise OSError("the Trash is on another drive: move or delete the file yourself") from e
        raise
    return "the Trash"


def shutil_which(prog):
    import shutil
    return shutil.which(prog)


# ---- quick benchmark: the method of windows-kit/pc_speed.ps1 (RESULTS 54/55), for the running server ----
BENCH_CSV = os.path.join(mc.CACHE_DIR, "bench.csv")
BENCH_PROMPTS = ["Write a short story about a lighthouse keeper who finds a message in a bottle.",
                 "Explain how a CPU cache works, with an example of a cache miss.",
                 "Describe the water cycle step by step for a ten-year-old."]
BENCH_PARA = ("The history of computing spans centuries, from mechanical calculators and punched cards to vacuum tubes, transistors, integrated "
              "circuits and the microprocessors in every phone. ")
BENCH_LONG = "Summarise the following text in five bullet points.\n" + BENCH_PARA * 95          # about 3.5k tokens
BENCH_FIELDS = ["time", "model", "size_gb", "mode", "ram_gb", "vram_gib", "ctx", "gpu", "os", "decode_1", "decode_2", "decode_mean", "decode_tokens",
                "prefill_tokens", "prefill", "hit_rate", "warmup_s", "command", "start", "load_s", "flush"]


def read_bench_rows(limit=20):
    try:
        with open(BENCH_CSV, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))[-limit:]
    except OSError:
        return []


def bench_compare(rows):
    """Stock and njae runs of the same model side by side: for each (model, RAM, context, warm/cold, GPU, OS) with both kinds, the newest
    stock run and the newest run of each njae mode, and how many times faster njae was (decode and prefill)."""
    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
    groups = {}
    for r in rows:
        mode = str(r.get("mode", ""))
        kind = "stock" if mode.startswith("stock") else mode if mode.startswith(("moe-cache", "njae")) else None
        if kind and num(r.get("decode_mean")):
            key = tuple(r.get(k) or "" for k in ("model", "ram_gb", "ctx", "start", "gpu", "os")) + (mode.endswith("+ MTP"),)   # MTP runs pair with MTP runs
            groups.setdefault(key, {})[kind] = r                 # rows come oldest first: the newest of each kind wins
    out = []
    for key, g in groups.items():
        st = g.pop("stock", None)
        for mode, r in sorted(g.items()):
            if not st:
                continue
            ratio = lambda k: round(num(r.get(k)) / num(st.get(k)), 2) if num(r.get(k)) and num(st.get(k)) else None
            out.append({"model": key[0], "ram_gb": key[1], "ctx": key[2], "start": key[3] or "warm", "gpu": key[4], "mode": mode,
                        "stock_decode": st.get("decode_mean"), "moe_decode": r.get("decode_mean"), "decode_x": ratio("decode_mean"),
                        "stock_prefill": st.get("prefill"), "moe_prefill": r.get("prefill"), "prefill_x": ratio("prefill"),
                        "hit_rate": r.get("hit_rate"), "stock_time": st.get("time"), "moe_time": r.get("time")})
    return out


def append_bench_row(row):
    os.makedirs(os.path.dirname(BENCH_CSV), exist_ok=True)
    migrate_bench_csv()
    new = not os.path.isfile(BENCH_CSV)
    with open(BENCH_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BENCH_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: csv_safe(v) for k, v in row.items()})


def migrate_bench_csv():
    """An older bench.csv (fewer columns) gets the current header; its rows are kept (old file saved as bench.csv.bak first)."""
    try:
        with open(BENCH_CSV, newline="", encoding="utf-8") as f:
            rd = csv.reader(f)
            head = next(rd, None)
    except OSError:
        return
    if head is None or head == BENCH_FIELDS:
        return
    import shutil
    shutil.copy2(BENCH_CSV, BENCH_CSV + ".bak")
    with open(BENCH_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(BENCH_CSV + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BENCH_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(dict({k: "" for k in BENCH_FIELDS}, **{k: v for k, v in r.items() if k in BENCH_FIELDS}, start=r.get("start") or "warm"))
    os.replace(BENCH_CSV + ".tmp", BENCH_CSV)


# ---- cold start for a fair benchmark: the model out of the OS file cache before the server starts again ----
# Stock llama-server reads the model through the file cache (a warm cache from an earlier run makes it look faster than a first start); the
# plugin reads experts unbuffered. Linux: posix_fadvise(DONTNEED) drops a file's clean cached pages without root (pages another process maps
# stay, so it refuses then). Windows: tools/win_flush_cache.ps1 only READS other big files until the cache no longer holds the model.
WIN_FLUSH = os.path.join(HERE, "tools", "win_flush_cache.ps1")


def cold_start_support():
    if WINDOWS:
        ps = win_tool("powershell", windows=True)
        ok = os.path.isfile(WIN_FLUSH) and os.path.isabs(ps) and os.path.isfile(ps)     # the bare-name fallback is not "found" here
        return {"available": ok, "method": "reads other big files (tools\\win_flush_cache.ps1) so Windows' file cache drops the model; nothing is written",
                "needs_other": True, "why": "" if ok else "tools\\win_flush_cache.ps1 or PowerShell not found"}
    if hasattr(os, "posix_fadvise") and sys.platform.startswith("linux"):
        return {"available": True, "method": "drops the model's pages from the page cache (posix_fadvise, no root needed)", "needs_other": False, "why": ""}
    return {"available": False, "method": "", "needs_other": False, "why": "not available on this system"}


def mapped_by(path):
    """PIDs (of this user's processes) that map this file now; Linux only, [] elsewhere."""
    out, real = [], os.path.realpath(path)
    for d in glob.glob("/proc/[0-9]*/maps"):
        try:
            with open(d, encoding="utf-8", errors="replace") as f:
                if any(line.rstrip("\n").endswith(" " + real) or line.rstrip("\n").endswith("\t" + real) for line in f):
                    out.append(int(d.split("/")[2]))
        except OSError:
            pass
    return out


def cached_fraction(path):
    """Share of the file's pages in the page cache (Linux mincore); None when it cannot be measured."""
    try:
        import mmap
        libc = ctypes.CDLL(None, use_errno=True)
        size = os.path.getsize(path)
        if not size:
            return 0.0
        page = mmap.PAGESIZE
        with open(path, "rb") as f:
            m = mmap.mmap(f.fileno(), size, access=mmap.ACCESS_COPY)       # private: nothing can reach the file
            try:
                addr = ctypes.addressof(ctypes.c_char.from_buffer(m))
                n = (size + page - 1) // page
                vec = (ctypes.c_ubyte * n)()
                if libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec) != 0:
                    return None
                return sum(v & 1 for v in vec) / n
            finally:
                del addr
                m.close()
    except Exception:
        return None


def flush_model_cache(model, other):
    """Push the model (all its parts) out of the OS file cache. Returns (ok, one line on what happened)."""
    parts = mc.model_parts(model)
    if WINDOWS:
        ps = win_tool("powershell", windows=True)
        folders = [o for o in other if o and os.path.exists(o)]
        if not folders:
            return False, "no folder with other big files to read (set one under Cold start)"
        r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", WIN_FLUSH, "-Target", "|".join(parts), "-Other", "|".join(folders)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
        out = " ".join(l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip())
        return r.returncode == 0, out or f"win_flush_cache.ps1 exit code {r.returncode}"
    users = sorted({pid for p in parts for pid in mapped_by(p)})
    if users:
        return False, f"another program uses this model file right now (PID {', '.join(map(str, users))}): not flushed, so it is not slowed down"
    before = [cached_fraction(p) for p in parts]
    for p in parts:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    after = [cached_fraction(p) for p in parts]
    def pct(xs):
        xs = [x for x in xs if x is not None]
        return f"{100 * sum(xs) / len(xs):.0f} %" if xs else "?"
    left = [x for x in after if x is not None]
    if left and sum(left) / len(left) > 0.5:      # e.g. a file on tmpfs, which lives in the cache
        return False, f"the file system kept the model in memory (cached before {pct(before)}, after {pct(after)})"
    return True, f"dropped the model from the page cache (cached before {pct(before)}, after {pct(after)})"


def csv_safe(v):
    """A cell a spreadsheet would run as a formula (=, +, -, @, tab, CR first; e.g. from a model file name) gets a leading apostrophe."""
    v = "" if v is None else str(v)
    return "'" + v if v[:1] in ("=", "+", "-", "@", "\t", "\r", "\uff20", "\uff1d", "\uff0b", "\uff0d") else v


TIMING_RE = re.compile(r"(prompt eval|eval) time =\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second")


class Runner:
    """One server started through the launcher; its log, live numbers and a 2-minute history."""

    def __init__(self):
        self.lock = threading.Lock()
        self.p = None
        self.share = {"state": "idle"}      # "Share my numbers": bench-report as a child process (survives a server Start / Stop)
        self.share_p = None
        self.pending = False                # in the page's server list but start() has not returned: not a finished server
        self.reset({})

    def reset(self, s):
        self.settings = s
        self.state, self.rc, self.started = "idle", None, None
        self.stop_requested = False
        self.log = collections.deque(maxlen=500)
        self.meter = None                  # hw.HostMeter of the llama-server process (made when the Monitor is first looked at)
        self.mon = monitor.Monitor()       # GUI-041: the Monitor view's samples, layer columns, requests and the long log (this run only)
        self.seq = 0
        self.mode = ""; self.fit_partial = False
        self.mtp = False                   # the launcher said "MTP on:"
        self.last = {}                     # last finished request: prefill / decode tok/s
        self.live_tps = None
        self.snap = None; self.prev_snap = None
        self.cache = {}
        self.hist = collections.deque(maxlen=120)
        self.pid = None
        self.rss = None
        self.profile = None
        self.warnings = []                 # [{"line", "count", "t"}]
        self.warm = []                     # the launcher's "warm session:" lines (agent mode: saved / restored conversations)
        self.decisions = []                # what the launcher decided before starting llama-server (its "moe-cache: ..." lines up to the URL line)
        self.deciding = True
        if (getattr(self, "bench", None) or {}).get("state") != "running":      # a benchmark that restarts the server (cold start, compare) goes on: the page must not see it idle meanwhile
            self.bench = {"state": "idle"}
        self.auto_key = None               # the launcher's key (agent mode, no key typed on the page)
        self.agent_guess = {}              # (file, mtime) -> agent name guessed from the conversation's start
        self.vision, self.vision_at = None, 0     # does the running llama-server take images (/props modalities.vision); asked once it is ready

    # -- control --
    def start(self, s, on_demand=False):
        with self.lock:
            if self.share.get("state") == "running":
                raise ValueError("\"Share my numbers\" is measuring: wait for it to finish or cancel it first")
            if self.p and self.p.poll() is None:
                raise ValueError("a server is already running: stop it first")
            port = int(s.get("port") or 8080)
            if mc.port_busy(port):
                raise ValueError(f"port {port} is already in use (another server?): pick another port")
            self.reset(s)
            # Linux sends the parent-death signal when the THREAD that started the child ends: started from a request thread, the launcher was
            # killed as soon as the reply went out. So a thread that lives as long as the server starts it (and then polls it)
            got = {}
            ready = threading.Event()
            threading.Thread(target=self.life_on_demand if on_demand else self.life, args=(s, got, ready), daemon=True).start()
            ready.wait(30)
            if "error" in got or "p" not in got:
                self.state = "exited"
                raise ValueError(f"could not start the launcher: {got.get('error', 'timeout')}")

    def life(self, s, got, ready):
        try:
            kw = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "env": child_env(s.get("api_key"))}
            if sys.platform.startswith("linux"):
                kw["preexec_fn"] = mc._die_with_parent_linux
            p = self.p = got["p"] = subprocess.Popen(LAUNCHER + server_args(s), **kw)
        except Exception as e:
            got["error"] = str(e)
            ready.set()
            return
        if WINDOWS:
            try:
                mc._kill_with_parent_windows(p)          # closing the page server also ends the launcher and so llama-server
            except Exception:
                pass
        self.state, self.started = "starting", time.time()
        ready.set()                 # the launcher runs: start() may answer now (the key lookup below can take as long as start() waits)
        if s.get("agent") and not s.get("api_key"):
            self.auto_key = launcher_key()
        self.add_line("ui: " + shown_command(s) + (" (API key: the launcher's agent key)" if self.auto_key else ""))
        threading.Thread(target=self.read, args=(p,), daemon=True).start()
        self.poll(p)
        p.wait()

    def life_on_demand(self, s, got, ready):
        """GUI-022 "Start on first request": remember the settings with `njae on-demand MODEL ...` (it checks them with the launcher's plan), then run the
        listener as the child: it holds the port, starts llama-server on the first request and stops it when idle. State: starting -> waiting (model not
        loaded) -> ready (model loaded, until its idle stop)."""
        got["p"] = None                    # start() may answer now; the plan check below can take a while
        self.state, self.started = "starting", time.time()
        ready.set()
        self.add_line("ui: " + " ".join(["njae on-demand"] + masked_words(on_demand_args(s))))
        try:
            r = subprocess.run(ON_DEMAND_CMD + on_demand_args(s), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900, env=child_env())
            out, rc = (r.stdout + r.stderr).strip(), r.returncode
        except Exception as e:
            out, rc = f"{type(e).__name__}: {e}", 1
        for line in out.splitlines():
            self.add_line(line)
        if rc:
            self.rc, self.state = rc, "exited"
            self.add_line(f"ui: Start on first request was refused (exit code {rc})")
            return
        if self.stop_requested:            # Stop was pressed while the settings were being checked: no listener
            self.state = "stopped"
            return
        self.auto_key = launcher_key()
        try:
            kw = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "env": child_env()}
            if sys.platform.startswith("linux"):
                kw["preexec_fn"] = mc._die_with_parent_linux
            p = self.p = subprocess.Popen(ON_DEMAND_CMD, **kw)
        except Exception as e:
            self.rc, self.state = 1, "exited"
            self.add_line(f"ui: could not start the listener: {e}")
            return
        if WINDOWS:
            try:
                mc._kill_with_parent_windows(p)
            except Exception:
                pass
        threading.Thread(target=self.read, args=(p,), daemon=True).start()
        self.poll_on_demand(p)
        p.wait()
        if self.p is p:                   # not when another server has been started meanwhile
            if self.state == "stopping":      # GUI-777: Stop ended it; the state says so (the listener's own end stops the model it started)
                self.state = "stopped"
            elif self.state in ("starting", "waiting", "ready"):
                self.rc, self.state = p.returncode, "exited"

    def poll_on_demand(self, p):
        port = int(self.settings.get("port") or 8080)
        while p.poll() is None:
            if self.state != "stopping":
                body = mc.http(f"http://127.0.0.1:{port}/health", timeout=2)[1] or ""
                try:
                    od = json.loads(body).get("on_demand")
                except (ValueError, AttributeError):
                    od = None
                st = {"idle": "waiting", "ready": "ready", "starting": "starting"}.get(od)
                if st and self.state in ("starting", "waiting", "ready"):
                    self.state = st
            self.hist.append([round(time.time(), 1), None, None])
            time.sleep(1)

    def sessions(self):
        """The saved agent conversations, which of them this server restored at start, a guess of the agent, and the server's live slots."""
        files = warm_files()
        s = self.settings
        running = self.state == "ready" and s.get("agent")
        tag = session_tag(s) if s.get("model") else None
        restored_slots = {int(m.group(1)) for e in self.warm for m in [re.search(r"restored .* into slot (\d+)", e["line"])] if m}
        failed = {m.group(1) for e in self.warm for m in [re.search(r"could not restore (\S+)", e["line"])] if m}
        port = int(s.get("port") or 8080)
        for f in files:
            f["this_server"] = tag_is_ours(f["tag"], tag)
            f["restored"] = f["this_server"] and self.state in ("starting", "ready") and f["slot"] in restored_slots
            f["restore_failed"] = f["name"] in failed
            f["agent"] = None
            if running and f["this_server"]:
                ck = (f["name"], f["t"])
                if ck not in self.agent_guess:
                    _, ids = session_tokens(os.path.join(slot_dir(), f["name"]), 600)
                    st, body = mc.http(f"http://127.0.0.1:{port}/detokenize", {"tokens": ids}, api_key=self.key(), timeout=10) if ids else (0, "")
                    try:
                        self.agent_guess[ck] = guess_agent(json.loads(body).get("content")) if st == 200 else None
                    except ValueError:
                        self.agent_guess[ck] = None
                f["agent"] = self.agent_guess[ck]
        live = None
        if self.state == "ready":
            st, body = mc.http(f"http://127.0.0.1:{port}/slots", api_key=self.key(), timeout=3)
            if st == 200:
                try:
                    live = [{"id": x.get("id"), "tokens": x.get("n_prompt_tokens"), "processing": bool(x.get("is_processing")), "n_ctx": x.get("n_ctx")}
                            for x in json.loads(body)]
                except (ValueError, AttributeError):
                    live = None
            elif st in (401, 403):
                live = "no access (API key)"
        return {"dir": slot_dir(), "files": files, "live": live, "tag": tag, "agent_mode": bool(s.get("agent")), "no_warm": bool(s.get("no_warm")),
                "running": self.state in ("starting", "ready")}

    def key(self):
        """The key llama-server needs: the one typed on the page, else the launcher's agent key, else None. The launcher's stored key goes only to a port this
        launcher (or this user's on-demand listener) really holds right now (mc.launcher_owns): if our server died and another program took the port, it
        gets nothing (SERVER-692)."""
        if self.settings.get("api_key"):
            return self.settings["api_key"]
        if self.auto_key and mc.launcher_owns(f"http://127.0.0.1:{int(self.settings.get('port') or 8080)}"):
            return self.auto_key
        return None

    def key_info(self):
        k = self.key()
        if not k:
            return {"in_use": False}
        return {"in_use": True, "source": "typed on this page" if self.settings.get("api_key") else "the launcher's agent key (stable for your user)",
                "ends": k[-4:]}

    stop_requested = False

    def stop(self):
        p = self.p
        if self.state == "starting" and (not p or p.poll() is not None):
            self.stop_requested = True       # on-demand: the settings are still being checked, the listener is not started yet (life_on_demand looks)
        if not p or p.poll() is not None:
            return
        self.state = "stopping"
        if WINDOWS and stopevent.request_stop(p.pid, timeout=45, proc=p):
            pass                             # LAUNCHER-1765: the launcher stopped itself (save request, server stop, its exit work)
        elif WINDOWS:
            # an older launcher (no stop event) or one that did not end in 45 s: ask for the usage profile, then TerminateProcess as before
            kid = child_pid(p.pid)
            if kid and self.profile:
                mc.win_request_save(kid, self.profile, timeout=30)
            p.terminate()
        else:
            p.send_signal(signal.SIGTERM)      # the launcher passes it on and waits for llama-server
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
        # Windows: llama-server ends a moment after the launcher (when its job closes); a Start or the cold-start bench right after found the
        # port still in use
        port = int(self.settings.get("port") or 8080)
        for _ in range(40):
            if not mc.port_busy(port):
                break
            time.sleep(0.25)

    # -- input --
    def add_line(self, line):
        self.seq += 1
        self.log.append((self.seq, line))
        self.mon.add_line(self.seq, time.time(), line)

    def read(self, p):
        for raw in iter(p.stdout.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip()
            k = self.key()
            if k and k in line:
                line = line.replace(k, "KEY")                  # e.g. the launcher's agent snippets print it
            if line.startswith(logs.STATS_PREFIX):
                try:
                    self.take_snapshot(json.loads(line[len(logs.STATS_PREFIX):]))
                except ValueError:
                    pass
                continue
            self.add_line(line)
            if self.deciding and line.startswith("njae: "):
                if logs.PHRASE_READY_URL in line:
                    self.deciding = False
                elif not logs.PAGE_WARN_RE.search(line):
                    self.decisions.append(line[len("njae: "):])
            if logs.PHRASE_WARM in line:
                self.warm = (self.warm + [{"t": time.time(), "line": line.split("warm session:", 1)[1].strip()}])[-8:]
            if is_warning(line):
                self.add_warning(line)
            m = TIMING_RE.search(line)
            if m:
                key = "prefill" if m.group(1) == "prompt eval" else "decode"
                self.last[key + "_tps"] = float(m.group(4)); self.last[key + "_tokens"] = int(m.group(3))
            if logs.PHRASE_STOCK_ASKED in line:
                self.mode = "stock llama-server (--stock, to compare)"
            elif logs.PHRASE_STOCK in line:
                self.mode = "stock llama-server (the model fits in RAM)"
            elif logs.PHRASE_FITS_PARTIAL in line:
                self.fit_partial = True                  # the launcher's plugin_for_partial_offload line
            elif logs.PHRASE_CACHED_LAYERS in line or logs.PHRASE_PLACED_CPU in line:
                self.mode = "njae " + {"fast": "--fast", "hybrid": "--hybrid", "max": "--preset max"}.get(self.settings.get("mode"), "exact" if self.settings.get("mode") == "exact" else "default") \
                    + (" (the experts an -ot rule placed on the CPU)" if logs.PHRASE_PLACED_CPU in line
                       else " (the model fits in RAM, some experts on the CPU)" if getattr(self, "fit_partial", False) else "")
            elif logs.PHRASE_ALL_GPU in line:
                self.mode = "all experts on the GPU"
            if line.startswith(logs.PHRASE_MTP):
                self.mtp = True
            m = re.search(r"profile (\S+\.usage)", line)
            if m:
                self.profile = m.group(1).rstrip(";")
        rc = p.wait()
        if p is self.p:
            self.rc = rc
            self.state = "stopped" if self.state == "stopping" or rc in (0, -signal.SIGTERM, 143) else "exited"
            self.add_line(f"ui: the server ended (exit code {rc})")

    def add_warning(self, line):
        text = re.sub(r"^[\d.]+ [A-Z] ", "", line).strip()          # llama-server's time and level prefix
        for w in self.warnings:
            if w["line"] == text:
                w["count"] += 1; w["t"] = time.time()
                return
        self.warnings = (self.warnings + [{"line": text, "count": 1, "t": time.time()}])[-10:]

    def take_snapshot(self, s):
        now = time.time()
        prev, self.prev_snap = self.snap, self.snap
        self.snap = (now, s)
        self.mon.add_snapshot(now, s)
        c = {"resident": s.get("resident_bytes"), "budget": s.get("budget")}
        if isinstance(s.get("l3"), dict):       # ENGINE-1873 P9b: the L3 hot set (opt-in); bytes_* only with MOE_CACHE_STATS
            l3 = s["l3"]
            rb = (l3.get("bytes_resident") or 0) + (l3.get("bytes_mapped") or 0)
            c["l3"] = {"hot": bool(l3.get("hot")), "experts": l3.get("hot_experts"), "hot_bytes": l3.get("hot_bytes"), "budget": l3.get("budget"),
                       "share": (l3.get("bytes_hot") or 0) / rb if rb else None, "nta": bool(l3.get("nta")), "cat": bool(l3.get("cat"))}
        h, m = s.get("hits", 0), s.get("misses", 0)
        c["hit_rate_total"] = h / (h + m) if h + m else None
        if prev:
            t0, p0 = prev
            dh, dm = h - p0.get("hits", 0), m - p0.get("misses", 0)
            c["hit_rate"] = dh / (dh + dm) if dh + dm > 0 else self.cache.get("hit_rate")
            c["read_mbs"] = max(0, s.get("read_bytes", 0) - p0.get("read_bytes", 0)) / max(now - t0, 1e-3) / 1e6
        self.cache = c

    def monitor_tick(self, port, api_key, busy):
        """One Monitor row every 2 s: llama-server's /metrics (loopback, answered between batches), this machine's memory and the newest plugin snapshot."""
        try:
            st, body = mc.http(f"http://127.0.0.1:{port}/metrics", api_key=api_key, timeout=2)
            if st == 200:
                self.mon.add_metrics(time.time(), body.decode("utf-8", "replace") if isinstance(body, bytes) else str(body))
            tot, avail = ram_now()
            ctot, cfree = mc.win_commit() if WINDOWS else (None, None)
            readings = None
            if self.mon.watched():                  # the hardware readings (nvidia-smi is a subprocess) only while a page or `top` is looking
                t0, g = self.mon.vram_cache
                if time.time() - t0 > 4:
                    g = hw.gpu_stats()
                    self.mon.vram_cache = (time.time(), g)
                if self.meter is None or self.meter.pid != self.pid:
                    self.meter = hw.HostMeter(self.pid)
                readings = dict(self.meter.sample())
                if g:
                    readings.update(gpu_util=g.get("util"), gpu_temp=g.get("temp"), gpu_power=g.get("power"), gpu_plimit=g.get("power_limit"), pcie_gen=g.get("pcie_gen"), pcie_w=g.get("pcie_width"))
                    self.mon.hw = {"gpu": g.get("name"), "vram_total": g.get("mem_total"), "cards": g.get("cards")}
                    v = {"used": g["mem_used"], "total": g["mem_total"]} if g.get("mem_used") is not None else None
                else:
                    v = vram_now()
                    self.mon.hw = {}
            else:
                v = None
            self.mon.tick(time.time(), self.live_tps, self.rss, (tot - avail, tot) if tot and avail is not None else None,
                          (ctot - cfree, ctot) if ctot and cfree is not None else None, (v["used"], v["total"]) if v else None, busy, hw=readings)
        except Exception:
            pass                                   # the monitor must never end the poll loop

    def monitor_payload(self, since, log_seq, tail=None, req_after=None, layers=True):
        s = self.settings
        args, env = process_args(self.pid) if self.pid else ([], {})
        if not args:                            # the process is not there (yet): the launcher's own arguments
            try:
                args = monitor.split_command(shown_command(s)) if s.get("model") else []
            except Exception:
                args = []
        kv_env = env if env.get("_environ_read") else (dict(os.environ) if not self.pid else None)      # no process: the launcher's own command runs with this environment
        env = {k: v for k, v in env.items() if k != "_environ_read"}
        plan = monitor.plan_from_args(args, kv_env=kv_env)
        if env:
            plan["env"] = env
        plan["model_kind"] = running_model_kind(args, s)          # critic M3: the Monitor hides expert views from the RUNNING server's model, not from the page's selection
        asked = s.get("approx") or ""
        applied = "" if plan.get("model_kind") == "dense" else asked          # critic mi4: the launcher does not apply a tier to a dense model
        plan.update({"mode": self.mode, "mtp": bool(self.mtp), "agent": bool(s.get("agent")), "approx": applied or (f"{asked} (not applied: dense model)" if asked else ""), "decisions": list(self.decisions)})
        sysi = system_info()
        cap = sysi.get("server_may_use")          # the whole-server memory cap: the launcher's own line says it ("memory cap 27.0 GiB ..."), else the rule's value
        for line in self.decisions:
            m = re.search(r"memory cap ([\d.]+) GiB", line)
            if m:
                cap = float(m.group(1)) * GIB
                break
        totals = {"ram_total": sysi.get("ram_total"), "vram_total": self.mon.hw.get("vram_total") or sysi.get("vram_total"), "gpu": self.mon.hw.get("gpu") or sysi.get("gpu"),
                  "threads": hw.logical_cpus(), "cores": hw.physical_cores(), "state": self.state, "port": s.get("port"), "model": os.path.basename(str(s.get("model") or "")),
                  "uptime": time.time() - self.started if self.started and self.state in ("starting", "ready") else None, "hits_total": self.cache.get("hit_rate_total"),
                  "resident": self.cache.get("resident"), "budget": self.cache.get("budget")}
        try:
            ctx_max = int(s.get("ctx")) if s.get("ctx") else None
        except (TypeError, ValueError):
            ctx_max = None
        return self.mon.payload(since, log_seq, ctx_max=ctx_max, plan=plan, cap=cap, totals=totals, tail=tail, modes=token_mode_status(plan, bool(self.mtp), dict(s, approx=applied)), req_after=req_after, layers=layers)

    def poll(self, p):
        api_key = self.key()
        port = int(self.settings.get("port") or 8080)
        n_prev, t_prev, tick = None, None, 0
        while p.poll() is None:
            tick += 1
            if self.state == "starting" and mc.healthy(port, api_key):
                self.state = "ready"
                if not self.mode:
                    self.mode = "llama-server"
            if self.state == "ready" and not alive(self.pid):     # found once it serves, so not one of the launcher's short helpers
                self.pid = child_pid(p.pid)
            self.rss = proc_rss(self.pid) if self.pid else None
            if self.state == "ready":
                st, body = mc.http(f"http://127.0.0.1:{port}/slots", api_key=api_key, timeout=2)
                n = busy = None
                if st == 200:
                    try:
                        slots = json.loads(body)
                        busy = any(x.get("is_processing") for x in slots)
                        n = sum(int((x.get("next_token") or [{}])[0].get("n_decoded", 0) if isinstance(x.get("next_token"), list)
                                    else x.get("n_decoded", 0)) for x in slots)
                    except (ValueError, TypeError, AttributeError):
                        n = None
                now = time.time()
                if busy and n is not None and n_prev is not None and n > n_prev:
                    self.live_tps = (n - n_prev) / (now - t_prev)
                elif not busy:
                    self.live_tps = None
                n_prev, t_prev = n, now
                if tick % 2 == 0 and self.pid:
                    ask_snapshot(self.pid)
                if tick % 2 == 0 and self.mon.enabled:
                    self.monitor_tick(port, api_key, busy)
            self.hist.append([round(time.time(), 1), self.live_tps, self.cache.get("hit_rate")])
            time.sleep(1)

    # -- "Share my numbers": `moe_cache.py bench-report MODEL` as a child process, its lines in the log, its markdown for the page --
    def start_share(self, model, other=(), agent=False, force=False, pairs=1, chat=False, limit_gb=None):
        if self.share.get("state") == "running":
            raise ValueError("a report is already being made")
        if self.bench.get("state") == "running":
            raise ValueError("the quick benchmark is running: wait for it")
        magic = b""
        if isinstance(model, str) and os.path.isfile(model):
            try:
                with open(model, "rb") as f:
                    magic = f.read(4)
            except OSError:
                pass
        if magic != b"GGUF":
            raise ValueError("pick a model file (.gguf) in the list first")
        self.share_p = None                 # a finished child of an earlier report must not answer for this one
        self.share = {"state": "running", "started": time.time(), "model": os.path.basename(model), "step": "starting", "lines": [], "agent": bool(agent),
                      "force": bool(force), "pairs": int(pairs), "chat": bool(chat), "limit_gb": limit_gb}
        threading.Thread(target=self.run_share, args=(model, list(other), bool(agent), bool(force), self.share), daemon=True).start()

    def run_share(self, model, other, agent, force, sh):
        cmd = SHARE_CMD + [model, "--out", REPORT_DIR]
        if other:
            cmd += ["--flush-from", ",".join(other)]
        if agent and not sh.get("chat"):          # the long chat is its own test (bench-report refuses both)
            cmd += ["--scenario", "agent"]
        if force:
            cmd += ["--force-plugin"]
        if sh.get("pairs", 1) > 1:
            cmd += ["--pairs", str(sh["pairs"])]
        if sh.get("chat"):
            cmd += ["--chat"]
        if sh.get("limit_gb"):
            cmd += ["--limit-gb", f"{sh['limit_gb']:g}"]
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        env.pop("LLAMA_API_KEY", None)
        lines, p = [], None
        try:
            if self.state in ("starting", "ready", "stopping"):       # bench-report starts its own servers; the page's server would hold the memory
                sh["step"] = "stopping the server"
                self.stop()
                for _ in range(240):
                    if self.state not in ("starting", "ready", "stopping"):
                        break
                    time.sleep(0.25)
            kw = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL, "env": env}
            if sys.platform.startswith("linux"):
                kw["preexec_fn"] = mc._die_with_parent_linux
            elif not WINDOWS:
                kw["start_new_session"] = True
            p = self.share_p = subprocess.Popen(cmd, **kw)
            if sh.get("state") == "cancelled":     # Cancel came while the child was starting
                self._kill_share(p)
            if WINDOWS:
                try:
                    mc._kill_with_parent_windows(p)
                except Exception:
                    pass
            self.add_line("ui: share my numbers: bench-report " + os.path.basename(model) + (" (agent scenario)" if agent else "") + (" (measure anyway)" if force else "") + (f" (fair comparison: {sh['pairs']} pairs)" if sh.get("pairs", 1) > 1 else "") + (" (long chat)" if sh.get("chat") else "") + (f" (EMULATED {sh['limit_gb']:g} GB limit)" if sh.get("limit_gb") else ""))
            for raw in iter(p.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip()
                lines.append(line)
                self.add_line("share: " + line)
                if line.startswith("bench-report:"):
                    sh["step"] = line[len("bench-report:"):].strip()[:200]
            rc = p.wait()
        except Exception as e:
            sh.update(state="failed", error=f"could not run bench-report: {e}", step="")
            return
        if sh.get("state") == "cancelled":
            return
        sh["lines"] = lines[-60:]
        sh["rc"] = rc
        err = [l[len("bench-report:"):].strip() for l in lines if l.startswith("bench-report:") and ("fits" in l or "problem" in l or "not found" in l or "port" in l or "failed" in l or "[FAIL]" in l or "other llama-server" in l)]
        if rc == 0:
            base = None
            for l in reversed(lines):
                m = re.match(r"bench-report: written (.+?)\.md and \.json", l)
                if m:
                    base = m.group(1)
                    break
            path = (base + ".md") if base else None
            if not path or not os.path.isfile(path):
                try:
                    cand = sorted(glob.glob(os.path.join(glob.escape(REPORT_DIR), "moe-cache-report-*.md")), key=os.path.getmtime)
                    path = cand[-1] if cand and os.path.getmtime(cand[-1]) >= sh["started"] - 2 else None
                except OSError:
                    path = None
            if not path:
                return sh.update(state="failed", error="bench-report finished but the report file was not found", step="")
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    md = f.read(MAX_REPORT)
            except OSError as e:
                return sh.update(state="failed", error=f"could not read the report: {e}", step="")
            removed = {}
            try:
                with open(os.path.splitext(path)[0] + ".json", encoding="utf-8") as f:
                    removed = json.load(f).get("scrubbed") or {}
            except (OSError, ValueError, AttributeError):
                pass
            return sh.update(state="done", path=path, markdown=md, removed=removed if isinstance(removed, dict) else {}, step="")
        if rc == 3:
            return sh.update(state="fits", error="This model fits in your RAM, so njae would not be used (the launcher runs stock llama.cpp). Pick a bigger model in the list (Settings > Which model?) or tick \"Measure anyway\".", step="")
        err += [l.strip() for l in lines if "[FAIL]" in l]                  # the doctor's lines that say what to fix
        why = " ".join(err[-4:]) if err else " ".join(l for l in lines[-3:] if l)
        sh.update(state="failed", error=f"bench-report stopped (exit code {rc}): {why}".strip()[:600], step="")

    def cancel_share(self):
        sh, p = self.share, self.share_p
        if sh.get("state") != "running":
            return False
        if not p:                                  # the worker has not started the child yet: it sees this right after it does
            sh.update(state="cancelled", step="")
            return True
        if p.poll() is not None:
            return False
        sh.update(state="cancelled", step="")
        self._kill_share(p)
        return True

    def _kill_share(self, p):
        try:
            if WINDOWS:
                subprocess.run([win_tool("taskkill"), "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=30)
            elif sys.platform.startswith("linux"):
                p.send_signal(signal.SIGTERM)
            else:
                os.killpg(p.pid, signal.SIGTERM)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass

    def share_public(self):
        sh = dict(self.share)
        sh["has_markdown"] = "markdown" in sh
        sh.pop("markdown", None)
        sh["lines"] = sh.get("lines", [])[-6:]
        return sh

    # -- quick benchmark --
    def start_bench(self, cold=False, other=None, compare=False):
        if self.state != "ready":
            raise ValueError("start a model first")
        if self.bench.get("state") == "running" or self.share.get("state") == "running":
            raise ValueError("a benchmark is already running")
        if cold and not cold_start_support()["available"]:
            raise ValueError("cold start: " + cold_start_support()["why"])
        self.bench = {"state": "running", "step": "warm-up", "started": time.time(), "cold": bool(cold), "compare": bool(compare)}
        threading.Thread(target=self.run_bench, args=(self.p, cold, list(other or []), compare), daemon=True).start()

    def restart(self, b, s, flush, other, what=""):
        """Stop the server, (flush=True) push the model out of the file cache, start it again with settings s; returns (seconds to ready, flush
        line or "")."""
        b["step"] = what + "stopping the server"
        self.stop()
        ok, line = True, ""
        if flush:
            b["step"] = what + "pushing the model out of the file cache"
            ok, line = flush_model_cache(s["model"], other)
            b["flush"] = line
        b["step"] = what + "starting the server again"
        t0 = time.time()
        self.start(s)
        self.bench = b                          # start() resets the runner; the benchmark goes on
        while self.state == "starting" and time.time() - t0 < 1800:
            time.sleep(0.5)
        if self.state != "ready":
            raise RuntimeError(f"the server did not come back ({self.state})")
        return time.time() - t0, ("" if ok else "partial: ") + line

    def cold_restart(self, b, other):
        """Stop the server, push the model out of the file cache, start it again with the same settings; returns (seconds to ready, flush line)."""
        return self.restart(b, dict(self.settings), True, other, "cold start: ")

    def complete(self, prompt, n, ignore_eos=False):
        """One /completion as pc_speed.ps1 asks it: greedy, fixed seed, no prompt reuse, so stock and njae runs compare. The decode runs also
        set ignore_eos: a model that finishes its answer early would otherwise time fewer tokens (Granite in CI stopped at 149 of 256)."""
        port = int(self.settings.get("port") or 8080)
        st, body = mc.http(f"http://127.0.0.1:{port}/completion", dict({"prompt": prompt, "n_predict": n, "temperature": 0, "seed": 42, "cache_prompt": False}, **({"ignore_eos": True} if ignore_eos else {})),
                           api_key=self.key(), timeout=1800)
        if st != 200:
            raise RuntimeError(f"HTTP {st}: {body[:200]}" if st else "the server did not answer")
        return json.loads(body)["timings"]

    def cache_counts(self):
        """(hits, misses) right now: asks the plugin for a fresh snapshot; None in stock mode."""
        if not self.pid or not ask_snapshot(self.pid):
            return None
        before = self.snap
        for _ in range(20):
            time.sleep(0.1)
            if self.snap is not before:
                break
        return (self.snap[1].get("hits", 0), self.snap[1].get("misses", 0)) if self.snap else None

    def measure(self, b, what=""):
        """One run of the method (warm-up, 2 x 256 decode, one ~3.5k-token prefill) on the running server; returns the CSV row."""
        b["step"] = what + "warm-up"
        t0 = time.time()
        self.complete(BENCH_PROMPTS[0], 32)
        warm = time.time() - t0
        c0 = self.cache_counts()
        dec, ntok = [], []
        for i, q in enumerate(BENCH_PROMPTS[1:3]):
            b["step"] = what + f"decode {i + 1} of 2 (256 tokens)"
            t = self.complete(q, 256, ignore_eos=True)
            dec.append(t["predicted_per_second"]); ntok.append(t.get("predicted_n"))
        c1 = self.cache_counts()
        b["step"] = what + "prefill (about 3.5k tokens)"
        pf = self.complete(BENCH_LONG, 16)
        hr = None
        if c0 and c1 and (c1[0] - c0[0]) + (c1[1] - c0[1]) > 0:
            hr = (c1[0] - c0[0]) / ((c1[0] - c0[0]) + (c1[1] - c0[1]))
        s, sy = self.settings, system_info()
        return {"time": time.strftime("%Y-%m-%d %H:%M"), "model": os.path.basename(s.get("model", "")), "size_gb": f"{size_of(s.get('model', '')) / 1e9:.1f}",
                "mode": (self.mode or "?") + (" + MTP" if self.mtp else ""), "ram_gb": s.get("ram") or "auto", "vram_gib": s.get("vram") or "auto", "ctx": s.get("ctx") or 8192,
                "gpu": sy.get("gpu") or "none", "os": sy.get("os"), "decode_1": f"{dec[0]:.2f}", "decode_2": f"{dec[1]:.2f}",
                "decode_mean": f"{sum(dec) / len(dec):.2f}", "decode_tokens": "/".join(str(n) for n in ntok), "prefill_tokens": pf.get("prompt_n"),
                "prefill": f"{pf['prompt_per_second']:.1f}", "hit_rate": f"{hr:.3f}" if hr is not None else "", "warmup_s": f"{warm:.1f}",
                "command": shown_command(s), "start": "warm", "load_s": "", "flush": ""}

    def save_row(self, b, row):
        try:
            append_bench_row(row)
            b["csv"] = BENCH_CSV
        except OSError as e:
            b["csv_error"] = str(e)
        self.add_line(f"ui: quick benchmark ({row['mode']}): decode {row['decode_1']} / {row['decode_2']} tok/s, prefill {row['prefill_tokens']} tokens at {row['prefill']} tok/s")

    def run_bench(self, p, cold=False, other=(), compare=False):
        """The benchmark on the running server. cold: stop, flush, start again first. compare (I42): then the same with Run as flipped (stock <->
        njae, cold again if cold), and at the end the server is started again with the settings it had, so the user is back where they were."""
        b = self.bench
        orig = dict(self.settings)
        try:
            rows = []
            kinds = [orig]
            if compare:
                was_stock = (self.mode or "").startswith("stock")
                kinds.append(dict(orig, engine="plugin" if was_stock else "stock"))
            for i, s in enumerate(kinds):
                what = f"run {i + 1} of {len(kinds)}: " if compare else ""
                load_s, flush = None, ""
                if cold:
                    load_s, flush = self.restart(b, s, True, other, what + "cold start: ")
                elif i:
                    load_s, flush = self.restart(b, s, False, other, what)
                p = self.p
                row = self.measure(b, what + ("stock: " if (self.mode or "").startswith("stock") else ""))
                row.update(start="cold" if cold else "warm", load_s=f"{load_s:.0f}" if load_s is not None else "", flush=flush)
                self.save_row(b, row)
                rows.append(row)
                b["results"] = list(rows)
            if compare:
                self.restart(b, orig, False, other, "back to your settings: ")
                p = self.p
            b.update(state="done", result=rows[-1], step="")
        except Exception as e:
            err = str(e) if p is None or p.poll() is None else "the server stopped during the benchmark"
            if compare and self.settings != orig:          # never leave the user on the flipped side
                try:
                    self.restart(b, orig, False, other, "back to your settings: ")
                except Exception:
                    err += "; your settings could not be started again: press Start"
            b.update(state="failed", error=err, step="")

    def vision_now(self):
        """GUI-009: True when the running llama-server has an image encoder (its /props says modalities.vision), False when it has none, None while unknown."""
        if self.state != "ready":
            return None
        if self.vision is None and time.time() - self.vision_at > 5:
            self.vision_at = time.time()
            st, body = mc.http(f"http://127.0.0.1:{int(self.settings.get('port') or 8080)}/props", api_key=self.key(), timeout=3)
            if st == 200:
                try:
                    self.vision = bool(((json.loads(body) or {}).get("modalities") or {}).get("vision"))
                except (ValueError, AttributeError):
                    pass
        return self.vision

    def status(self):
        s = self.settings
        port = int(s.get("port") or 8080)
        return {"vision": self.vision_now(), "state": self.state, "rc": self.rc, "model": s.get("model"), "port": port, "url": f"http://127.0.0.1:{port}",
                "uptime": time.time() - self.started if self.started and self.state in ("starting", "ready") else None,
                "mode": self.mode + (" + MTP" if self.mode and self.mtp else ""), "command": shown_command(s) if s.get("model") else "", "agent": bool(s.get("agent")), "ctx": s.get("ctx"),
                "live_tps": self.live_tps, "last": self.last, "cache": self.cache, "server_rss": self.rss, "log_seq": self.seq,
                "history": list(self.hist), "warnings": self.warnings, "decisions": self.decisions, "bench": self.bench, "share": self.share_public(), "api_key": self.key_info(), "warm": {"events": self.warm},
                "system": system_info()}


# ---- the audit (GUI-043): re-score an answer in exact mode ----

AUDIT_MAX_TOKENS = 16384        # R15-01: was 4096; the audit module has the same default (moe_cache_audit.MAX_TOKENS); a request may ask for less or up to AUDIT_MAX_TOKENS_LIMIT
AUDIT_MAX_TOKENS_LIMIT = 65536


def audit_need(model_size, model_path=None, ctx=None):
    """GUI-1156 (Fable audit item 7): bytes a second, exact-mode server needs next to the running one. Was model x 1.10 + 1.5 GiB for every model and context. Now, when the
    model's header is readable: the file + the KV cache llama-server sizes for this context (gguf_plan.kv_bytes: attention layers only on hybrid models, f16 as exact mode
    runs it) + the compute buffer the planner has measured for the context (compute_buffer_guess_mib at -ub 512) + 1 GiB for the process. The old rule stays as the floor (the audit server runs at max(setting, conversation) context, not known here). Unreadable header (or no path): the old rule."""
    if not model_size:
        return None
    old = int(model_size * 1.10 + 1.5 * GIB)
    try:
        mc.planner_path()      # planner/ FIRST on sys.path (LAUNCHER-1903)
        import gguf_plan as gp
        c = max(512, int(ctx or 8192))
        kv = gp.kv_bytes(model_path, c, kv_q8=False)
        mib = gp.compute_buffer_guess_mib(c, 512)
        if kv is None or not mib:
            return old
        return max(old, int(model_size + kv + mib * 1048576 + 1.0 * GIB))      # never below the old rule: the audit server may run at a longer context than the setting
    except Exception:
        return old


def audit_plan(runner, model_size):
    """How an audit would run for the server this page runs: {ok, mode: beside | pause, why, free, need}. `beside`: a second, exact-mode server next to the running
    one when the RAM allows it; `pause`: the running server is stopped for the audit and started again with its own settings."""
    if runner.state != "ready":
        return {"ok": False, "why": "start the model first: the audit asks an exact-mode server about the answer, which needs the same model"}
    tot, avail = ram_now()
    need = audit_need(model_size, runner.settings.get("model"), runner.settings.get("ctx"))
    if need and avail and avail >= need:
        return {"ok": True, "mode": "beside", "free": avail, "need": need, "why": f"a second, exact-mode server starts next to the running one ({avail / GIB:.1f} GiB free, about {need / GIB:.1f} GiB needed)"}
    return {"ok": True, "mode": "pause", "free": avail, "need": need,
            "why": "the model does not fit in memory twice" + (f" ({avail / GIB:.1f} GiB free, about {need / GIB:.1f} GiB needed)" if need and avail else "") +
                   ": the running server is stopped for the audit and started again afterwards (the model loads twice, so allow a few minutes on a big one); chats that are open on it are interrupted"}


class AuditJob:
    """One audit at a time: state idle | planning | starting | scoring | restoring | done | error | cancelled; progress [done, total]; result (the summary for the page)."""
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.state, self.progress, self.message, self.result, self.mode, self.started = "idle", [0, 0], "", None, None, None
        self.notes, self.max_tokens = [], AUDIT_MAX_TOKENS
        self.cancel_flag = threading.Event()
        self.thread = None

    def status(self):
        return {"state": self.state, "progress": self.progress, "message": self.message, "mode": self.mode, "result": self.result,
                "elapsed": round(time.time() - self.started, 1) if self.started else None}

    def start(self, runner, model_size, messages, answer, mode="auto", reasoning="", max_tokens=None):
        with self.lock:
            if self.state in ("planning", "starting", "scoring", "restoring"):
                raise ValueError("an audit is already running")
            plan = audit_plan(runner, model_size)
            if not plan["ok"]:
                raise ValueError(plan["why"])
            import moe_cache_audit as au
            messages, n_images = au.with_image_placeholders(messages)          # R15-01: images are shown to the exact server as '[image WxH]', not refused
            self.reset()
            self.notes = ([f"{n_images} image{'s' if n_images != 1 else ''} in the conversation {'were' if n_images != 1 else 'was'} shown to the exact server as [image WxH] placeholders: "
                           "the answer is scored given those words, not given the pictures"] if n_images else [])
            self.max_tokens = max(64, min(int(max_tokens or AUDIT_MAX_TOKENS), AUDIT_MAX_TOKENS_LIMIT))
            self.mode = plan["mode"] if mode == "auto" else mode
            if self.mode == "beside" and plan["mode"] == "pause":
                raise ValueError("the model does not fit in memory twice: use the pause-and-audit way, or stop other programs first")
            self.started, self.state = time.time(), "planning"
            s = dict(runner.settings)
            self.thread = threading.Thread(target=self.run, args=(runner, s, messages, answer, reasoning), daemon=True)
            self.thread.start()

    def cancel(self):
        self.cancel_flag.set()

    def free_port(self, near):
        for p in range(8190, 8200):
            if not mc.port_busy(p):
                return p
        return mc.pick_free_port(near + 10)         # TEST-1439: all of 8190-8199 busy: near + 10 when free, else a port the system hands out (no error for a busy range)

    def run(self, runner, s, messages, answer, reasoning=""):
        import moe_cache_audit as au
        ex, paused = Runner(), False
        try:
            if self.mode == "pause":
                self.message = "stopping the running server"
                runner.stop()
                paused = True
            port = self.free_port(int(s.get("port") or 8080))
            need_ctx = int((sum(len(str(m.get("content") or "")) for m in messages) + len(answer) + len(reasoning or "")) / 2.5) + 512
            s2 = dict(s, mode="exact", mtp=False, agent=False, approx="", no_warm=True, port=port, api_key="", no_long_prompt=True,
                      ctx=min(1048576, max(int(s.get("ctx") or 8192), (need_ctx // 512 + 1) * 512)))
            if self.mode == "beside":
                s2.pop("ram", None); s2["share_ram"] = True
            self.state, self.message = "starting", "starting an exact-mode server (answers the same as plain llama.cpp)"
            ex.start(s2)
            t0 = time.time()
            while ex.state == "starting" and not self.cancel_flag.is_set() and time.time() - t0 < 3600:
                time.sleep(1)
            if self.cancel_flag.is_set():
                raise au.AuditError("cancelled")
            if ex.state != "ready":
                raise au.AuditError("the exact-mode server did not start (see the Log for the launcher's lines)")
            url = f"http://127.0.0.1:{port}"
            self.state, self.message = "scoring", "re-scoring the answer position by position"
            prompt = au.render_prompt(url, messages)
            scored, how = au.answer_with_reasoning(url, messages, prompt, answer, reasoning)          # R15-01: the thinking part is scored too, as the model's own template writes it
            res = au.score(url, prompt, scored, top=20, max_tokens=self.max_tokens, progress=lambda d, n: setattr(self, "progress", [d, n]), cancel=self.cancel_flag.is_set,
                           parse_special=True if reasoning else None)
            self.result = audit_summary(res, scored, content_offset=len(scored) - len(answer) if reasoning and scored.endswith(answer) else 0)
            if reasoning:
                self.result["reasoning"] = {"scored": True, "how": how}
            if self.notes:
                self.result["notes"] = list(self.notes)
            self.state, self.message = "done", ""
        except Exception as e:
            self.state = "cancelled" if isinstance(e, au.AuditError) and "cancelled" in str(e) else "error"
            self.message = "cancelled" if self.state == "cancelled" else f"{type(e).__name__}: {e}"
            if self.state == "error" and ex.log:
                self.message += " (the exact-mode server said: " + " / ".join(l for _, l in list(ex.log)[-3:])[:300] + ")"
        finally:
            try:
                ex.stop()
            except Exception:
                pass
            if paused:
                prev = self.state
                self.state, self.message = "restoring", "starting your server again"
                try:
                    runner.start(s)
                except Exception as e:
                    self.message = f"could not start your server again: {e}"
                if prev in ("done", "error", "cancelled"):
                    self.state = prev
                    if prev == "done":
                        self.message = "your server is starting again"


def audit_summary(res, answer, content_offset=0):
    """What the page gets: the totals, the changed positions with both tokens, and the character ranges of the changed words. `answer` is the text that was scored; when it starts
    with a thinking part, `content_offset` is where the visible answer begins: "ranges" are then the ones inside the answer (shifted to start at 0, the page marks them in
    the answer) and "think_ranges" the ones in the thinking part."""
    import moe_cache_audit as au
    ranges = au.char_ranges(res["tokens"], answer)
    think_ranges = [r for r in ranges if r[1] <= content_offset] if content_offset else []
    if content_offset:
        ranges = [[x - content_offset, y - content_offset, k] for x, y, k in ranges if x >= content_offset]
    detail = {r["i"]: {"piece": r["piece"], "exact": r["exact_piece"], "exact_p": r["exact_p"], "p": r["p"], "p_below": r["p_below"]} for r in res["tokens"] if not r["same"]}
    return {"n": res["n"], "same": res["same"], "same_pct": round(res["same_pct"], 2), "mean_logloss": res["mean_logloss"], "unknown_p": res["unknown_p"], "truncated": res["truncated"],
            "prompt_tokens": res["prompt_tokens"], "seconds": res["seconds"], "mismatches": res["mismatches"][:300], "n_mismatches": len(res["mismatches"]),
            "detail": {str(k): v for k, v in list(detail.items())[:300]}, "ranges": ranges[:600], "think_ranges": think_ranges[:600], "content_offset": content_offset,
            "flags": "".join("0" if r["same"] else "1" for r in res["tokens"])}


# ---- the page's own chat: chats kept as JSON files, answers streamed from llama-server through the page server ----
# The page talks only to its own server (CSP connect-src 'self', the page token); this server adds llama-server's API key, so the key never reaches
# the browser. Chats are files and not browser storage because browser storage is per port, and the app (APP2) picks a free port each run.

CHAT_DIR = os.path.join(mc.CACHE_DIR, "ui-chats")
CHAT_ID = re.compile(r"[a-z0-9-]{1,40}")
MAX_CHAT_BODY = 24 * 1024 * 1024       # a chat with a few attached text files and a few images (the page shrinks images to about 0.5 MB each)
IMAGE_URL = re.compile(r"data:image/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/=]+")
MAX_IMAGES = 8                          # per request
MAX_IMAGE_CHARS = 6 * 1024 * 1024       # one image as a data URL


def good_images(v):
    """The images of a message: a short list of base64 data URLs (png, jpeg, webp, gif) and nothing else (no http(s) URL: the page server must never be made to fetch one)."""
    return isinstance(v, list) and len(v) <= MAX_IMAGES and all(isinstance(u, str) and len(u) <= MAX_IMAGE_CHARS and IMAGE_URL.fullmatch(u) for u in v)

ON_DEMAND = True                        # the page can start the on-demand listener (Runner.life_on_demand)


def chat_path(cid):
    if not isinstance(cid, str) or not CHAT_ID.fullmatch(cid):
        raise ValueError("bad chat id")
    return os.path.join(CHAT_DIR, cid + ".json")


_CHAT_SUMMARIES = {}
_CHAT_SUMMARY_LOCK = threading.Lock()


def _chat_summary(c, mtime):
    return {"id": c["id"], "title": c.get("title") or "", "model": c.get("model") or "",
            "t": c.get("t") or mtime, "n": len(c.get("messages") or []), "tokens": c.get("tokens")}


def list_chats():
    out = []
    current = {}
    with _CHAT_SUMMARY_LOCK:
        previous = _CHAT_SUMMARIES.copy()
    for f in glob.glob(os.path.join(glob.escape(CHAT_DIR), "*.json")):
        try:
            st = os.stat(f)
            key = (f, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            summary = previous.get(key)
            if summary is None:
                with open(f, encoding="utf-8") as fh:
                    summary = _chat_summary(json.load(fh), st.st_mtime)
            current[key] = summary
            out.append(summary.copy())
        except (OSError, ValueError, KeyError, TypeError):
            continue
    with _CHAT_SUMMARY_LOCK:
        _CHAT_SUMMARIES.clear()
        _CHAT_SUMMARIES.update(current)
    return sorted(out, key=lambda c: -c["t"])


_CHAT_LOCKS, _CHAT_LOCKS_GUARD = {}, threading.Lock()
_CHAT_LOCKS_MAX = 256      # a deleted chat used to leave its lock here forever: a long-lived page server leaked one lock per chat path


def _chat_lock(path):
    with _CHAT_LOCKS_GUARD:
        if path not in _CHAT_LOCKS and len(_CHAT_LOCKS) >= _CHAT_LOCKS_MAX:
            # drop the oldest entries (insertion order), but only locks nobody holds right now; if every one is held the table grows past the cap until they are released
            over = len(_CHAT_LOCKS) - _CHAT_LOCKS_MAX + 1
            for old in [k for k, lk in _CHAT_LOCKS.items() if not lk.locked()][:over]:
                _CHAT_LOCKS.pop(old, None)
        return _CHAT_LOCKS.setdefault(path, threading.Lock())


def save_chat(c):
    path = chat_path(c.get("id"))
    msgs = c.get("messages")
    if not isinstance(msgs, list) or not all(isinstance(m, dict) and m.get("role") in ("system", "user", "assistant") and isinstance(m.get("content"), str) for m in msgs):
        raise ValueError("messages: a list of {role, content}")
    if not all(good_images(m["images"]) for m in msgs if m.get("images")):
        raise ValueError("images: base64 data URLs only")
    keep = {k: c.get(k) for k in ("id", "title", "model", "system", "tokens", "files")}
    keep.update(messages=msgs, t=time.time())
    os.makedirs(CHAT_DIR, mode=0o700, exist_ok=True)
    if not WINDOWS:
        os.chmod(CHAT_DIR, 0o700)       # a folder made 0755 by an older version: the chats inside become private too
    with _chat_lock(path):             # one save of a conversation at a time; each write has its own temp file in the same folder
        fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=CHAT_DIR)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(keep, fh)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    return _chat_summary(keep, keep["t"])


def chat_request(body):
    """The /v1/chat/completions body the page may send: messages and a few sampling settings, nothing else."""
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) and m.get("role") in ("system", "user", "assistant")
                                                         and isinstance(m.get("content"), str) for m in msgs):
        raise ValueError("messages: a non-empty list of {role, content}")
    out, n_img = [], 0
    for m in msgs:
        imgs = m.get("images")
        if imgs:                                   # GUI-009: a user message with images goes out as OpenAI content parts (text, then one image_url each)
            if m["role"] != "user" or not good_images(imgs):
                raise ValueError(f"images: at most {MAX_IMAGES} base64 data URLs (png, jpeg, webp, gif) on a user message")
            n_img += len(imgs)
            out.append({"role": "user", "content": ([{"type": "text", "text": m["content"]}] if m["content"] else []) + [{"type": "image_url", "image_url": {"url": u}} for u in imgs]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    if n_img > MAX_IMAGES:
        raise ValueError(f"images: at most {MAX_IMAGES} in one request")
    r = {"messages": out, "stream": True, "timings_per_token": False}
    t = number(body.get("temperature"), 0, 5, float, "temperature")
    if t is not None:
        r["temperature"] = t
    n = number(body.get("max_tokens"), 1, 1048576, int, "max_tokens")
    if n is not None:
        r["max_tokens"] = n
    return r


# ---- the page server ----

MODE_REV = 2          # settings saved with mode_rev 2 or more were written by a page where Exact is a deliberate choice


def migrate_mode(saved):
    """Before the page had a real Default mode, "exact" was what every page launch used (and saved). Such a saved 'exact' without mode_rev was never a choice, and kept
    page launches without the long-prompt mode and MTP defaults: it becomes Default once; a later Exact (saved with mode_rev) stays. Returns True when it changed
    `saved["last"]` in place."""
    last = saved.get("last") if isinstance(saved, dict) else None
    if isinstance(last, dict) and last.get("mode") == "exact" and (last.get("mode_rev") or 0) < MODE_REV:
        last["mode"], last["mode_rev"] = "default", MODE_REV
        return True
    return False


class Store:
    def __init__(self, ls):
        self.ls = ls
        try:
            self.saved = json.load(open(SETTINGS_FILE, encoding="utf-8"))
            if not isinstance(self.saved, dict):
                self.saved = {}
        except Exception:
            self.saved = {}
        if migrate_mode(self.saved):
            self.save("last")
        self.models, self.models_at = [], 0
        self.plans = {}

    def fresh(self):
        """The settings, read again when ui.json changed on disk (`pick --apply` while the page is open)."""
        try:
            m = os.path.getmtime(SETTINGS_FILE)
        except OSError:
            return self.saved
        if m != getattr(self, "_mtime", None):
            self._mtime = m
            self.saved = picker.load_settings() or self.saved
            if migrate_mode(self.saved):
                self.save("last")
        return self.saved

    def folders(self):
        return list(dict.fromkeys(default_folders() + self.saved.get("folders", [])))

    def llama_found(self):
        return bool(mc.resolve_llama_server(self.ls) or shutil.which(self.ls))

    def set_llama(self, path):
        """The dialog's path: a llama-server (or the folder that holds it) that answers --version; kept in ui.json (key llama_server), where the
        launcher's search reads it too, so every later start uses it without setx. Returns (path, version text)."""
        r = mc.resolve_llama_server(str(path or "")) or (shutil.which(str(path)) if path else None)
        if not r:
            raise ValueError(f"no llama-server at '{path}': give the full path of {mc.llama_exe()} (or the folder that holds it)")
        if os.path.basename(r).lower() not in ("llama-server", "llama-server.exe"):
            raise ValueError(f"'{r}' is not named {mc.llama_exe()}")
        bad = llama_path_refusal(r)               # GUI-697: nothing is run until the file looks like a real program in a normal place
        if bad:
            raise ValueError(f"'{r}' is not used: {bad}")
        try:
            o = subprocess.run([_cwdguard.probe_prog(r), "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, cwd=_cwdguard.tool_dir(r))
            text = (o.stdout + o.stderr).strip()
        except (OSError, subprocess.SubprocessError) as e:
            raise ValueError(f"'{r}' could not be run: {e}")
        if not re.search(r"version|build", text, re.I):
            raise ValueError(f"'{r}' did not answer --version like llama-server does" + (f": {text[:200]}" if text else ""))
        self.saved["llama_server"] = r
        self.save("llama_server")
        self.ls = r
        self._spec = None
        self.plans.clear()
        mc.default_llama_server(refresh=True)
        return r, next((l for l in text.splitlines() if re.search(r"version|build", l, re.I)), "")

    def pick_specs(self, fresh=False):
        """The picker's view of this machine (kept 5 minutes: it asks nvidia-smi, PowerShell and llama-server --version)."""
        if fresh or not getattr(self, "_spec", None) or time.time() - self._spec[0] > 300:
            self._spec = (time.time(), picker.machine_specs(self.folders(), self.ls))
        return self._spec[1]

    def save(self, *keys):
        """Write these keys of the page's settings into ui.json, keeping what others wrote meanwhile (`pick --apply`), and take the file's
        other keys back in (picker.update_settings: locked, atomic, 0600)."""
        try:
            self.saved = picker.update_settings(lambda d: d.update({k: self.saved[k] for k in keys if k in self.saved}))
        except OSError:
            pass

    def list_models(self, fresh=False):
        if fresh or time.time() - self.models_at > 30:
            self.models, self.models_at = find_models(self.folders()), time.time()
        return self.models


# what the page may do: its own scripts and requests (the chat goes through /api/chat), no frames, never be framed itself (clickjacking)
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; "
       "frame-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'")
MAX_BODY = 64 * 1024
# GUI-012 (--ui-lan, docs/guides/lan-access.md): what a request from another computer may do. An ALLOW-LIST, checked for GET and POST: a route not named here is
# 403 for a non-loopback peer, so a new route is closed to the network until someone decides. Allowed: reading the page, status, log, lists and plans, and
# the chat itself (talks only to a model server on this PC, with the key kept server-side). Everything that starts, stops, benchmarks or configures, anything
# that reads a secret (/api/key) or reaches other ports (/api/peek), downloads, Trash moves and share reports stay on the PC itself.
REMOTE_GET = ("/", "/index.html", "/api/system", "/api/busy", "/api/pick", "/api/downloads", "/api/download", "/api/models", "/api/plan", "/api/status",
              "/api/bench", "/api/servers", "/api/chats", "/api/log")
REMOTE_POST = ("/api/chat", "/api/chats/save")
REMOTE_REFUSED = "this action is not offered to other computers (it starts or changes things on this PC, or reads a secret): do it on the PC itself (docs/guides/lan-access.md)"
TOKEN_FAILS, TOKEN_WINDOW = 20, 60.0          # wrong tokens from one remote address before it is answered 429 for a minute
GROUP_ERROR_SHOWN = 30      # seconds a failed group start is still reported after the page first got the reason
MAX_EXTRA = 2              # servers the page may start besides the main one (GUI-013)
CHAT_TIMEOUT = 3600         # seconds llama-server may stay silent in the chat (a long prefill of a big context on a slow machine); a module constant so a test can shorten it


def token_eq(given, token):
    """Constant-time token check that also takes odd input (compare_digest raises TypeError on non-ASCII str: a dropped connection)."""
    return bool(given) and bool(token) and secrets.compare_digest(str(given).encode("utf-8", "replace"), str(token).encode("utf-8"))


_LAUNCH_FILES = []          # the launcher pages (they hold the page token) still in the temp folder


def remove_launch_files():
    """Delete the launcher pages now: after a minute (timer), when the UI exits (atexit and the end of ui()), so none is left in the temp folder
    with the token inside when the UI is stopped within that minute (the token is dead by then, but the file need not stay)."""
    while _LAUNCH_FILES:
        try:
            os.unlink(_LAUNCH_FILES.pop())
        except (OSError, IndexError):
            pass


atexit.register(remove_launch_files)


def open_page(url):
    """Open the page without putting its token on the browser's command line, which other users of a Linux machine can read in /proc:
    the browser gets a private (0600) file that forwards to the address; the file is removed after a minute."""
    import tempfile
    import webbrowser
    fd, path = tempfile.mkstemp(prefix="moe-cache-ui-", suffix=".html")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(f"<!doctype html><meta charset=utf-8><meta http-equiv=refresh content='0;url={url}'><title>moe-cache</title>"
                f"<p style='font:15px system-ui;margin:2em'><a href='{url}'>Open the njae control page</a></p>")
    import pathlib
    _LAUNCH_FILES.append(path)
    webbrowser.open(pathlib.Path(path).as_uri())

    def gone():
        try:
            _LAUNCH_FILES.remove(path)
        except ValueError:
            pass
        try:
            os.unlink(path)
        except OSError:
            pass
    t = threading.Timer(60, gone)
    t.daemon = True             # Ctrl-C right after the start does not keep the process (and the Windows window) for a minute (audit U3)
    t.start()


# ---- MULTIMODEL-010: two models at once, one memory cap (the maintainers' private note TWO_MODELS_DESIGN) ----
_KIND = {}


def shortname(path):
    return re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", os.path.basename(path))


def model_kind(path):
    """"moe" when the GGUF holds expert tensors (the plugin has something to cache), else "dense" (it needs its whole file in memory). Read from the header."""
    try:
        st = os.stat(path)
        k = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
        if k not in _KIND:
            mc.planner_path()
            from gguf_plan import read_tensors, shards_found as shards      # a listing line (LAUNCHER-1984)
            _KIND[k] = "moe" if any("_exps" in n for sp in shards(path) for n, _ in read_tensors(sp)) else "dense"      # LAUNCHER-1984: every shard (a dense first shard hid the experts of a later one)
        return _KIND[k]
    except Exception:
        return "moe"                      # unreadable: the planner's usual assumption


def group_inputs():
    """What the split needs from this machine: the one memory cap (bytes), free VRAM (bytes or None) and one CPU id per physical core. Tests replace it."""
    cap = mc.mem_cap() or (system_info()["ram_total"] or 0)
    return {"cap": cap, "vram_free": system_info()["vram_free"], "cores": cc.physical_core_ids()}


def group_plan_view(items, inputs=None):
    """items: [{"name", "path", "size", "weight"}] (two or three models). -> {"ok", "rows": [{name, ram_gb, engine, kind, launcher, llama}], "why", "cap", "vram_free", "cores"}.
    ok False: the floors do not fit under the cap, nothing should be started together (swap with `njae on-demand` instead)."""
    inp = inputs or group_inputs()
    models = [{"name": f"m{i}", "size": it["size"], "kind": model_kind(it["path"]), "weight": it.get("weight") or 1.0} for i, it in enumerate(items)]
    plan = cc.group_plan(models, inp["cap"], inp.get("vram_free"), inp.get("cores"))
    rows = []
    for i, it in enumerate(items):
        p = plan["models"].get(f"m{i}")
        rows.append({"name": it["name"], "path": it["path"], "size": it["size"], "kind": models[i]["kind"],
                     "ram_gb": float(p["launcher"][1]) if p else None, "engine": p["engine"] if p else "swap",
                     "launcher": p["launcher"] if p else [], "llama": p["llama"] if p else []})
    return {"ok": plan["ok"], "rows": rows, "why": plan["why"], "cap": inp["cap"], "vram_free": inp.get("vram_free"), "cores": len(inp.get("cores") or [])}


class Foreign:
    """The part of Runner that chat() needs, for a llama-server started elsewhere (no key, no plugin counters)."""
    state = "ready"
    def __init__(self, port):
        self.settings = {"port": port}
    def key(self):
        return None
    def cache_counts(self):
        return None


class Handler(BaseHTTPRequestHandler):
    store = None
    runner = None
    downloads = None
    lan_hosts = ()              # GUI-012: the exact "ip:port" names this page answers to besides 127.0.0.1 and localhost (only with --ui-lan)
    fails = {}                  # remote address -> times of wrong tokens
    fails_lock = threading.Lock()          # TOOLS-1419: requests run in threads; `fails` and `extra` are only changed or walked under their lock
    extra_lock = threading.RLock()
    start_lock = threading.Lock()          # one "start another server" at a time checks port and count and reserves; not held while it starts
    extra = None                # GUI-013: {port: Runner} of the further servers this page started (the main one is `runner`)
    token = ""                  # random per run: the URL the launcher opens carries it once, the page keeps it in memory
    server_version = "moe-cache-ui"
    timeout = 30                # a client that sends nothing does not hold a thread forever

    def log_message(self, *a):
        pass

    def allowed(self, navigation=False, cross_site=False):
        """Only pages from this server: the Host must be ours (no DNS rebinding), a foreign Origin is refused and the browser must say the request
        comes from this page (Sec-Fetch-Site same-origin, or 'none' for opening the page itself from the address bar or the launcher)."""
        port = self.server.server_address[1]
        ok = {f"127.0.0.1:{port}", f"localhost:{port}"} | set(self.lan_hosts)
        if self.headers.get("Host") not in ok:
            return False
        o = self.headers.get("Origin")
        if o is not None and o not in {"http://" + h for h in ok}:
            return False
        site = self.headers.get("Sec-Fetch-Site")
        return site is None or site == "same-origin" or (navigation and (site == "none" or (cross_site and site == "cross-site")))

    def remote(self):
        """True when the request comes from another computer (only possible with --ui-lan)."""
        return lan.classify(self.client_address[0]) != "loopback"

    def token_ok(self):
        """has_token() plus the lock-out for remote guessers: 20 wrong tokens from one address in a minute and that address gets 429."""
        if self.has_token():
            return True
        if self.remote():
            now = time.time()
            with Handler.fails_lock:
                fails = Handler.fails.setdefault(self.client_address[0], [])
                fails[:] = [t for t in fails if now - t < TOKEN_WINDOW] + [now]
        return False

    def locked_out(self):
        if not self.remote():
            return False
        now = time.time()
        with Handler.fails_lock:
            return len([t for t in Handler.fails.get(self.client_address[0], []) if now - t < TOKEN_WINDOW]) >= TOKEN_FAILS

    def has_token(self):
        """The per-run token, from the X-MoeCache-Token header only (the page sends it from memory on every request, scripts and tests too; there is
        no cookie): other users of a shared machine can reach 127.0.0.1 too, but not this token (it is printed for and opened by the user who started
        the page)."""
        return token_eq(self.headers.get("X-MoeCache-Token"), self.token)

    def end_headers(self):
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def send(self, code, body, ctype="application/json"):
        if not isinstance(body, (bytes, str)):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith(("text", "application/json")) else ""))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True        # the browser went away (tab closed, page reloaded) before the answer: nothing to tell it, and no traceback (Windows: WinError 10053)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = {k: v[-1] for k, v in urllib.parse.parse_qs(u.query).items()}
        link = u.path in ("/", "/index.html") and token_eq(q.get("t"), self.token)
        # the launcher opens the link from a private file:// page (cross-site), so the token never shows in the browser's command line
        if not self.allowed(navigation=u.path in ("/", "/index.html")) and not (link and self.allowed(navigation=True, cross_site=True)):
            return self.send(403, {"error": "forbidden"})
        if u.path in ("/", "/index.html"):
            if self.locked_out():
                return self.send(429, {"error": "too many wrong tokens from this address: wait a minute"})
            if not link and not self.token_ok():
                return self.send(403, "<!doctype html><meta charset=utf-8><title>njae</title><p style='font:15px system-ui;margin:2em'>Open the "
                                 "address the launcher printed (it ends in <code>?t=…</code>): this page only answers the user who started it. "
                                 "(The page keeps its token in memory only: reloading it needs that address again.)</p>", "text/html")
            # the token travels once, in the page itself (no cookie): the page keeps it in memory, sends it in a header with every request and
            # replaces the address (?t=...) at once, so it stays out of the history and, with no-referrer, out of every Referer
            page = open(PAGE, "rb").read().replace(b'<meta charset="utf-8">', b'<meta charset="utf-8">\n<meta name="moe-token" content="' + self.token.encode("ascii", "replace") + b'">', 1)
            return self.send(200, page, "text/html")
        if self.locked_out():
            return self.send(429, {"error": "too many wrong tokens from this address: wait a minute"})
        if not self.token_ok():
            return self.send(403, {"error": "forbidden: no or wrong page token (open the address the launcher printed)"})
        if self.remote() and u.path not in REMOTE_GET:
            return self.send(403, {"error": REMOTE_REFUSED})
        try:
            if u.path == "/api/system":
                self.store.fresh()                         # `pick --apply` may have changed ui.json while the page is open
                return self.send(200, dict(system_info(), folders=self.store.folders(), cold_start=cold_start_support(), last=self.store.saved.get("last", {}), pick=self.store.saved.get("pick"),
                                           llama_server=self.store.ls, llama_found=self.store.llama_found(),
                                           llama_looked=mc.ls_looked(), llama_releases=mc.RELEASES_URL, on_demand=ON_DEMAND, plugin=os.environ.get("MOE_CACHE_LIB") or "found by the launcher (build folder or kit)"))
            if u.path == "/api/busy":                      # what uses the GPU and CPU right now (Windows counters); never waits: the last measurement, refreshed in the background
                return self.send(200, busy_snapshot())
            if u.path == "/api/pick":                      # "Which model?": this machine and one recommendation per use (bin/moe_cache_pick.py)
                spec = self.store.pick_specs(q.get("fresh") == "1")
                uses = [q["use"]] if q.get("use") in picker.USES else list(picker.USES)
                return self.send(200, {"machine": spec, "lines": picker.spec_lines(spec), "uses": picker.USES,
                                       "recommendations": [picker.recommend(spec, x, q.get("model") or None) for x in uses], "pick": self.store.saved.get("pick")})
            if u.path == "/api/downloads":                 # GUI-008: the catalogue with what is on disk, free disk and the running / last download
                folder = self.download_folder(q.get("folder"))
                return self.send(200, {"folders": self.store.folders(), "folder": folder, "job": self.downloads.status(),
                                       "models": [dl.describe(k, e, folder) for k, e in dl.catalogue().items()]})
            if u.path == "/api/download":
                return self.send(200, self.downloads.status())
            if u.path == "/api/models":
                return self.send(200, {"folders": self.store.folders(), "models": self.store.list_models(q.get("fresh") == "1")})
            if u.path == "/api/plan":
                m = self.known(q.get("model"))
                ps = self.settings(dict(q, model=m))             # the same checks as Start (numbers in range, no nan / inf)
                q = {"ram": str(ps["ram"]) if "ram" in ps else "", "vram": str(ps["vram"]) if "vram" in ps else "", "ctx": str(ps.get("ctx", 8192)),
                     "mode": ps["mode"], "agent": "1" if ps["agent"] else "", "engine": ps["engine"], "mtp": ps["mtp"], "leave_room": ps["leave_room"], "no_long_prompt": ps["no_long_prompt"], "approx": ps.get("approx") or ""}
                key = (m, q.get("ram"), q.get("vram"), q.get("ctx"), q.get("mode"), q.get("agent"), q["engine"], q["mtp"], q["leave_room"], q["no_long_prompt"], q["approx"])
                hit = self.store.plans.get(key)
                if not hit or time.time() - hit[0] > 60:          # free RAM and VRAM change: a plan is kept for a minute
                    hit = self.store.plans[key] = (time.time(), plan_model(m, q.get("ram") or None, q.get("vram") or None, int(q.get("ctx") or 8192), q.get("mode") or "default",
                                                                             q.get("agent") in ("1", "true"), q["engine"], q["mtp"], self.store.ls, q["leave_room"], q["no_long_prompt"], q["approx"]))
                return self.send(200, dict(hit[1], here=measured_here(m)))       # the benchmark lines are fresh even when the plan is cached
            if u.path == "/api/agents":                     # GUI-025: the agents' config files, read back
                return self.send(200, agents_state(self.runner.status()["url"] if self.runner.state in ("ready", "waiting") else None))
            if u.path == "/api/status":
                _GPU["watched"] = time.time()
                return self.send(200, dict(self.runner.status(), servers=server_rows(self.runner, self.extra_copy(), on_demand_port())))     # LAUNCHER-1217: "servers" is new; the main server's own fields stay
            if u.path == "/api/results":                    # the Results view: which records exist, and one of them
                if q.get("id"):
                    return self.send(200, {"id": q["id"], "record": read_result(q["id"])})
                return self.send(200, {"results": result_files()[:200]})
            if u.path == "/api/ready":                      # the ready-to-measure panel: what could make a report unusable, with the fix, and the time to expect
                import moe_cache_bench as mb
                return self.send(200, mb.readiness(self.known(q.get("model")), pairs=number(q.get("pairs") or 2, 1, 4, int, "pairs"), chat=q.get("chat") == "1",
                                                   limit_gb=number(q.get("limit") or None, 4, 4096, float, "limit")))
            if u.path == "/api/share":                      # the finished report (markdown) for the box on the page
                return self.send(200, dict(self.runner.share, issue_url=ISSUE_URL, report_dir=REPORT_DIR))
            if u.path == "/api/bench":
                rows = read_bench_rows(500)
                return self.send(200, {"csv": BENCH_CSV, "rows": rows[-20:], "compare": bench_compare(rows)})
            if u.path == "/api/sessions":
                return self.send(200, self.runner.sessions())
            if u.path == "/api/servers":                   # llama-servers on this machine (ports 8080-8089), started here or elsewhere
                own = int(self.runner.settings.get("port") or 8080) if self.runner.state in ("starting", "ready", "waiting") else None
                return self.send(200, {"servers": peek_servers(own=own, extra=self.live_extra()), "managed": self.managed(), "max_extra": MAX_EXTRA, "group_error": self.get_group_error()})
            if u.path == "/api/peek":                      # one port on 127.0.0.1 (a server started elsewhere, e.g. by a script or the on-demand server)
                port = number(q.get("port"), 1, 65535, int, "port")
                if port is None:
                    raise ValueError("port: a number")
                return self.send(200, peek_server(port, trusted=port == on_demand_port()))
            if u.path == "/api/key":                       # for the Copy button only (token-protected, not cached)
                if self.runner.state not in ("starting", "ready") or not self.runner.key():
                    raise ValueError("no API key in use")
                return self.send(200, {"key": self.runner.key()})
            if u.path == "/api/chats":
                if q.get("id"):
                    with open(chat_path(q["id"]), encoding="utf-8") as fh:
                        return self.send(200, json.load(fh))
                return self.send(200, {"dir": CHAT_DIR, "chats": list_chats()})
            if u.path == "/api/monitor":                   # GUI-041: the Monitor view (this machine only: it carries the whole log)
                # R15-01: req=<id> only the requests after that id; layers=0 without the per-layer columns (a client that polls every second wants the small payload)
                return self.send(200, self.runner.monitor_payload(float(q.get("since") or 0), int(q.get("log") or 0), tail=min(int(q.get("tail") or 0), 200) or None,
                                                                  req_after=int(q["req"]) if str(q.get("req") or "").lstrip("-").isdigit() else None, layers=str(q.get("layers", "1")) not in ("0", "false")))
            if u.path == "/api/risk":                      # GUI-043: the decode steps in a time window and how many picks the routing change touched in each (the chat's "at risk" marks)
                try:
                    t0, t1 = float(q["t0"]), float(q["t1"])
                except (KeyError, ValueError):
                    raise ValueError("t0 and t1: seconds since the epoch")
                if not (math.isfinite(t0) and math.isfinite(t1) and 0 <= t1 - t0 <= 3600):
                    raise ValueError("t0 and t1: a window of at most an hour")
                return self.send(200, self.runner.mon.risk(t0, t1))
            if u.path == "/api/audit":                     # GUI-043: the audit's state, progress and result
                return self.send(200, self.audit.status())
            if u.path == "/api/audit/plan":                # how an audit would run now (beside the running server, or pausing it)
                return self.send(200, audit_plan(self.runner, self.model_size(self.runner.settings.get("model"))))
            if u.path == "/api/mini":                      # GUI-044: the small pop-out window (the page writes it into a same-origin popup, so the token never shows in a URL)
                with open(MINI_PAGE, "rb") as fh:
                    return self.send(200, fh.read(), "text/html")
            if u.path == "/api/log":
                since = int(q.get("since") or 0)
                return self.send(200, {"lines": [[n, l] for n, l in list(self.runner.log) if n > since]})
        except FileNotFoundError:
            return self.send(404, {"error": "no such chat"})
        except ValueError as e:
            return self.send(400, {"error": str(e)})
        except Exception as e:
            return self.send(500, {"error": f"{type(e).__name__}: {e}"})
        self.send(404, {"error": "not found"})

    def refuse_post(self, code, body):
        """TOOLS-1913: answer a POST that is refused before its body is read. A server that answers and closes with the body still unread makes Windows
        reset the connection, and the client sees a connection abort (WinError 10053) instead of the 403 (flaky ui_test). So the body is read first (the
        handler's timeout bounds a client that sends less), when it is small; a larger or unreadable one closes the connection after the answer."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if 0 < n <= MAX_BODY:
            try:
                self.rfile.read(n)
            except OSError:
                self.close_connection = True
        elif n != 0:
            self.close_connection = True
        return self.send(code, body)

    def do_POST(self):
        if self.locked_out():
            return self.refuse_post(429, {"error": "too many wrong tokens from this address: wait a minute"})
        if not self.allowed() or not (self.headers.get("Content-Type") or "").startswith("application/json") or not self.token_ok():
            return self.refuse_post(403, {"error": "forbidden"})
        if self.remote() and self.path not in REMOTE_POST:
            return self.refuse_post(403, {"error": REMOTE_REFUSED})
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if not 0 <= n <= (MAX_CHAT_BODY if self.path in ("/api/chat", "/api/chats/save") else MAX_BODY):
            self.close_connection = True
            return self.send(413, {"error": "request too large"})
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("a JSON object is expected")
            if self.path == "/api/chat":
                return self.chat(body)
            if self.path == "/api/chats/save":
                return self.send(200, save_chat(body))
            if self.path == "/api/chats/trash":
                return self.send(200, {"ok": True, "where": move_to_trash(chat_path(body.get("id")))})
            if self.path == "/api/folders":
                f = os.path.abspath(os.path.expanduser(str(body.get("add") or body.get("remove") or "")))
                lst = self.store.saved.setdefault("folders", [])
                if body.get("add"):
                    if not os.path.isdir(f):
                        raise ValueError(f"no such folder: {f}")
                    if f not in lst:
                        lst.append(f)
                elif f in lst:
                    lst.remove(f)
                self.store.save("folders")
                return self.send(200, {"folders": self.store.folders(), "models": self.store.list_models(True)})
            if self.path == "/api/download/start":           # GUI-008: only the files the owner ticked (they must be exactly the missing ones)
                return self.send(200, self.downloads.start(str(body.get("id") or ""), self.download_folder(body.get("folder")), body.get("files")))
            if self.path == "/api/download/cancel":
                return self.send(200, self.downloads.cancel())
            if self.path == "/api/servers/start":            # GUI-013: one more server on another port, with the page's settings (the same checks as Start)
                return self.send(200, self.start_extra(body))
            if self.path == "/api/servers/plan":              # MULTIMODEL-010: the split for two or three models, nothing started
                return self.send(200, self.plan_group(body))
            if self.path == "/api/servers/group":
                return self.send(200, self.start_group(body))
            if self.path == "/api/servers/stop":
                return self.send(200, self.stop_extra(body.get("port")))
            if self.path == "/api/llama":                    # "llama.cpp not found": the path the user typed (checked with --version) is remembered
                r, v = self.store.set_llama(body.get("path"))
                return self.send(200, {"path": r, "version": v, "llama_found": True})
            if self.path == "/api/start":
                if body.get("on_demand") and not ON_DEMAND:
                    raise ValueError("Start on first request is not in this version yet")
                s = self.settings(body)
                if body.get("on_demand"):
                    if s.get("api_key"):
                        raise ValueError("Start on first request uses the launcher's own agent key: leave the API key field empty")
                    s["agent"] = True            # the listener is for agents: --agent is always on
                self.store.saved["last"] = {k: v for k, v in s.items() if k != "api_key"}
                self.store.save("last")
                if self.live_extra() and not body.get("on_demand"):        # the further servers keep running: count what they hold, do not run the same model twice
                    self.refuse_same_model(s["model"])
                    self.fits_next_to_running(s)
                    if not s.get("ram"):
                        s["share_ram"] = True
                self.runner.start(s, on_demand=bool(body.get("on_demand")))
                return self.send(200, self.runner.status())
            if self.path == "/api/audit/start":            # GUI-043: re-score an answer in exact mode: {messages, answer, mode: auto | beside | pause}
                msgs, ans, think = body.get("messages"), body.get("answer"), body.get("reasoning") or ""
                if not isinstance(msgs, list) or not all(isinstance(m, dict) and isinstance(m.get("content"), (str, type(None))) for m in msgs) or not isinstance(ans, str) or not ans.strip() or not isinstance(think, str):
                    raise ValueError("messages: the conversation before the answer; answer: its text; reasoning: its thinking part (optional)")
                if len(ans) + len(think) > 400_000 or len(json.dumps([{k: v for k, v in m.items() if k != "images"} for m in msgs])) > 4_000_000:
                    raise ValueError("this conversation is too long to audit")
                if any(m.get("images") and not good_images(m["images"]) for m in msgs):
                    raise ValueError("images: base64 data URLs only")
                self.audit.start(self.runner, self.model_size(self.runner.settings.get("model")),
                                 [dict({"role": str(m.get("role") or "user"), "content": m.get("content") or ""}, **({"images": m["images"]} if m.get("images") else {})) for m in msgs], ans,
                                 body.get("mode") if body.get("mode") in ("auto", "beside", "pause") else "auto", reasoning=think,
                                 max_tokens=body.get("max_tokens") if isinstance(body.get("max_tokens"), int) and not isinstance(body.get("max_tokens"), bool) else None)
                return self.send(200, self.audit.status())
            if self.path == "/api/audit/cancel":
                self.audit.cancel()
                return self.send(200, self.audit.status())
            if self.path == "/api/pick/use":               # "Use it": the same settings `moe_cache.py pick --apply` writes (no download here)
                if body.get("use") not in picker.USES:
                    raise ValueError("use: " + ", ".join(picker.USES))
                rec = picker.recommend(self.store.pick_specs(True), body["use"], body.get("model") or None)
                picker.apply(rec, self.store.saved)
                self.store.save("pick", "last")
                self.store.models_at = 0                   # the list shows the file at once
                return self.send(200, {"recommendation": rec, "last": self.store.saved.get("last", {}), "pick": self.store.saved.get("pick")})
            if self.path == "/api/command":
                s = self.settings(body)
                return self.send(200, {"launcher": shown_command(s), "lines": dry_run(s)})
            if self.path == "/api/sessions/trash":
                name = str(body.get("name") or "")
                f = next((x for x in warm_files() if x["name"] == name), None)
                if not f:
                    raise ValueError("no such saved session (refresh)")
                where = move_to_trash(os.path.join(slot_dir(), name))
                self.runner.add_line(f"ui: moved the saved agent session {name} to {where}")
                return self.send(200, {"ok": True, "where": where, "running_note": "the running server keeps it in memory and may save it again"
                                       if self.runner.state == "ready" and tag_is_ours(f.get("tag") or "", session_tag(self.runner.settings)) else ""})
            if self.path == "/api/bench":
                other = body.get("other") or []
                if not isinstance(other, list) or len(other) > 20 or not all(isinstance(x, str) and len(x) < 1000 for x in other):
                    raise ValueError("other: a list of folders")
                other = [os.path.abspath(os.path.expanduser(x)) for x in other if x.strip()]
                for x in other:
                    if not os.path.exists(x):
                        raise ValueError(f"no such folder or file: {x}")
                self.runner.start_bench(cold=bool(body.get("cold")), other=other or self.store.folders(), compare=bool(body.get("compare")))
                return self.send(200, self.runner.bench)
            if self.path == "/api/share":
                other = body.get("other") or []
                if not isinstance(other, list) or len(other) > 20 or not all(isinstance(x, str) and len(x) < 1000 for x in other):
                    raise ValueError("other: a list of folders")
                other = [os.path.abspath(os.path.expanduser(x)) for x in other if x.strip()] or self.store.folders()
                other = [x for x in other if os.path.exists(x)]
                self.runner.start_share(str(body.get("model") or ""), other=other, agent=bool(body.get("agent")), force=bool(body.get("force")),
                                         pairs=number(body.get("pairs") or 1, 1, 4, int, "pairs"), chat=bool(body.get("chat")),
                                         limit_gb=number(body.get("limit_gb") or None, 4, 4096, float, "limit_gb"))
                return self.send(200, self.runner.share_public())
            if self.path == "/api/share/cancel":
                return self.send(200, {"ok": self.runner.cancel_share()})
            if self.path == "/api/stop":
                threading.Thread(target=self.runner.stop, daemon=True).start()
                return self.send(200, {"ok": True})
            if self.path == "/api/connect":
                agent = body.get("agent")
                if agent not in ("opencode", "hermes"):
                    raise ValueError("agents: opencode, hermes")
                r = self.runner if body.get("port") in (None, "") else self.extra_get(number(body.get("port"), 1, 65535, int, "port"))
                if r is None:
                    raise ValueError("port: a server this page started")
                if r.state not in ("ready", "waiting"):
                    raise ValueError("start a server first (with Agent mode on)")
                return self.send(200, connect_agent(agent, r.status()["url"], r.key() or "", bool(body.get("write"))))
        except ValueError as e:
            return self.send(400, {"error": str(e)})
        except Exception as e:
            return self.send(500, {"error": f"{type(e).__name__}: {e}"})
        self.send(404, {"error": "not found"})

    def chat(self, body):
        """Stream one answer: llama-server's server-sent events passed through line by line, plus one {"moe": ...} event before [DONE] with this
        answer's expert-cache hits and misses (plugin only). The page stops an answer by closing the request; llama-server then stops too."""
        r = self.chat_target(body.get("port"))
        if r.state not in ("ready", "waiting"):          # "waiting": Start on first request; this request loads the model
            raise ValueError("no model is running: start one first")
        req = chat_request(body)
        before = r.cache_counts()
        port = int(r.settings.get("port") or 8080)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=CHAT_TIMEOUT)
        hdr = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if r.key():
            hdr["Authorization"] = "Bearer " + r.key()
        streaming = False
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(req), hdr)
            up = conn.getresponse()
            if up.status != 200:
                text = up.read().decode(errors="replace")
                try:
                    text = json.loads(text)["error"]["message"]
                except (ValueError, KeyError, TypeError):
                    pass
                return self.send(502, {"error": f"llama-server answered {up.status}: {str(text)[:500]}"})
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            streaming = True
            while True:
                line = up.readline()
                if not line:
                    break
                if line.strip() == b"data: [DONE]":
                    after = r.cache_counts() if before else None
                    if before and after:
                        h, m = after[0] - before[0], after[1] - before[1]
                        self.wfile.write(b"data: " + json.dumps({"moe": {"hits": h, "misses": m, "hit_rate": h / (h + m) if h + m else None}}).encode() + b"\n\n")
                self.wfile.write(line)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass                                  # the page pressed Stop: closing our side makes llama-server stop generating
        except socket.timeout:
            # llama-server was silent for CHAT_TIMEOUT: say so in the stream (the page shows an "error" event as the answer's error line), not an empty answer
            msg = f"llama-server sent nothing for {f'{CHAT_TIMEOUT // 60} minutes' if CHAT_TIMEOUT >= 120 else f'{CHAT_TIMEOUT} s'}, so the page gave up waiting (it may still be working: see the Log, or press Stop and try again)"
            if streaming:
                try:
                    self.wfile.write(b"data: " + json.dumps({"error": {"message": msg}}).encode() + b"\n\n")
                    self.wfile.flush()
                except OSError:
                    pass
            else:
                self.send(502, {"error": msg})
        except OSError as e:
            if not streaming:
                self.send(502, {"error": f"llama-server did not answer: {e}"})
        finally:
            conn.close()

    def chat_target(self, port):
        """The server a chat message goes to: the main one (no port, or its port), one of the further servers of this page, or a llama-server started elsewhere on
        127.0.0.1:8080-8089 that wants no key (GUI-013). Nothing else: the page must not become a way to reach other ports or hosts."""
        if port in (None, ""):
            return self.runner
        port = number(port, 1, 65535, int, "port")
        if port == int(self.runner.settings.get("port") or 8080) and self.runner.state in ("ready", "waiting"):
            return self.runner
        r = self.extra_get(port)
        if r is not None:
            return r
        if port not in PEEK_PORTS:
            raise ValueError(f"port {port}: only servers on 127.0.0.1 ports {PEEK_PORTS[0]}-{PEEK_PORTS[-1]} can be chatted with")
        info = peek_server(port)
        if not info.get("up") or info.get("health") != "ready":
            raise ValueError(f"nothing ready is listening on port {port}")
        if info.get("key"):
            raise ValueError(f"the server on port {port} wants an API key: the page does not send its key to servers it did not start")
        return Foreign(port)

    def extra_copy(self):
        """{port: Runner} as it is now, to walk without the lock."""
        with self.extra_lock:
            return dict(self.extra)

    def extra_get(self, port):
        with self.extra_lock:
            return self.extra.get(port)

    def reserve_extra(self, port, s, r):
        """Puts a server that is about to start into the list, so its port and model count as taken and no status poll drops it. start_reserved() must follow."""
        r.settings, r.pending = s, True
        with self.extra_lock:
            self.extra[port] = r

    def start_reserved(self, r, s):
        try:
            r.start(s)
        finally:
            r.pending = False

    def live_pairs(self):
        """(port, Runner) of the further servers that are starting or running; finished ones are dropped."""
        with self.extra_lock:
            for port, r in list(self.extra.items()):
                if r.state in ("exited", "stopped", "idle", "failed") and not r.pending and not (r.p and r.p.poll() is None):
                    del self.extra[port]
            return [(p, r) for p, r in self.extra.items() if r.pending or r.state in ("starting", "ready", "waiting", "stopping")]

    def live_extra(self):
        """Ports of the further servers that are starting or running."""
        return [p for p, _ in self.live_pairs()]

    def managed(self):
        """The servers this page started, main one first: [{port, main, state, model, mode, live_tps, agent, uptime}]."""
        out = []
        for port, r in [(int(self.runner.settings.get("port") or 8080), self.runner)] + self.live_pairs():
            if r.state in ("starting", "ready", "waiting", "stopping"):
                st = r.status()
                out.append({"port": port, "main": r is self.runner, "state": st["state"], "model": st["model"], "mode": st["mode"], "live_tps": st["live_tps"],
                            "agent": st["agent"], "uptime": st["uptime"], "vision": st["vision"], "url": st["url"]})
        return out

    def start_extra(self, body):
        with self.start_lock:                  # the checks and the reservation belong together; the start itself runs without the lock
            port, s, r = self._reserve_new(body)
        try:
            self.start_reserved(r, s)
        except BaseException:
            with self.extra_lock:
                if self.extra.get(port) is r:
                    del self.extra[port]
            raise
        return {"port": port, "managed": self.managed(), "share_ram": bool(s.get("share_ram"))}

    def _reserve_new(self, body):
        """GUI-013: checks and reserves one more server (start_extra starts it): (port, settings, Runner). The port must be free and differ from every server of this page; at most MAX_EXTRA more run at once
        (each model takes its own RAM: the planner's numbers are for one model alone, the page says so)."""
        s = self.settings(body)
        port = int(s.get("port") or 8080)
        used = {int(self.runner.settings.get("port") or 8080)} if self.runner.state in ("starting", "ready", "waiting", "stopping") else set()
        used |= set(self.live_extra())
        if port in used:
            raise ValueError(f"port {port} is used by another server of this page: pick another port")
        if len(self.live_extra()) >= MAX_EXTRA:
            raise ValueError(f"at most {MAX_EXTRA} more servers at once")
        self.refuse_same_model(s["model"])
        self.fits_next_to_running(s)
        if used and not s.get("ram"):
            s["share_ram"] = True                  # next to a running server: count the RAM it holds before sizing this one (the running one keeps its plan)
        r = Runner()
        self.reserve_extra(port, s, r)
        return port, s, r

    def running(self):
        """Runners of this page that are starting or running: the main one and the further ones."""
        out = [self.runner] if self.runner.state in ("starting", "ready", "waiting", "stopping") else []
        return out + [r for _, r in self.live_pairs()]

    def model_size(self, path):
        """Bytes of the model files behind `path` (all parts), or None."""
        for m in self.store.list_models():
            if m["path"] == path:
                return m.get("size")
        return None

    def refuse_same_model(self, model):
        """Two servers on one model would save and restore the same warm conversation files (the slot files are named after the model) and overwrite each other."""
        real = os.path.realpath(model)
        for r in self.running():
            if r.settings.get("model") and os.path.realpath(r.settings["model"]) == real:
                raise ValueError(f"{shortname(model)} is already running on port {int(r.settings.get('port') or 8080)}: two servers on one model would overwrite each other's saved conversations")

    def held_bytes(self):
        """Resident memory of the servers of this page (what the page reads from the system about once a second)."""
        return sum(r.rss or 0 for r in self.running())

    def fits_next_to_running(self, s):
        """Does this model's minimum fit in what the running servers leave of the one memory cap? Uses what they hold now (their resident memory), so it is a
        plain refusal with numbers instead of a start that ends in an out-of-memory. Skipped when the user typed --ram or nothing is measured yet."""
        held = self.held_bytes()
        if not held or s.get("ram"):
            return
        listed = {m["path"]: m for m in self.store.list_models()}
        m = listed[s["model"]]
        inp = group_inputs()
        view = group_plan_view([{"name": m["name"], "path": m["path"], "size": m["size"], "weight": 1.0}], dict(inp, cap=max(inp["cap"] - held, 0), cores=[]))
        if not view["ok"]:
            raise ValueError(f"not enough memory next to the running servers: they hold {held / 1e9:.1f} GB of the {inp['cap'] / 1e9:.1f} GB cap; " + "; ".join(view["why"]) +
                             ". Stop one of them first, or pick a smaller model.")

    # why the last group start stopped half way: on the server object (a handler is made per request, so `self.x = ...` on it is lost with the request), under a lock
    def get_group_error(self):
        """The reason, or None. It stays for GROUP_ERROR_SHOWN seconds after the page first got it (the page polls: one read would lose it at the next poll), then goes."""
        with self.server.group_lock:
            if self.server.group_error is None:
                return None
            now = time.time()
            if self.server.group_error_seen is None:
                self.server.group_error_seen = now
            elif now - self.server.group_error_seen > GROUP_ERROR_SHOWN:
                self.server.group_error = self.server.group_error_seen = None
            return self.server.group_error

    def set_group_error(self, v):
        with self.server.group_lock:
            self.server.group_error, self.server.group_error_seen = v, None

    def group_items(self, body):
        """The models of a group request, checked like Start: [(settings, list entry)]. Two or three, each a listed model, distinct ports."""
        ms = body.get("models")
        if not isinstance(ms, list) or not 2 <= len(ms) <= 1 + MAX_EXTRA:
            raise ValueError(f"models: a list of 2 to {1 + MAX_EXTRA} models")
        listed = {m["path"]: m for m in self.store.list_models()}
        out, ports = [], set()
        for i, d in enumerate(ms):
            if not isinstance(d, dict):
                raise ValueError("models: a list of objects")
            d = dict(d)
            d.setdefault("port", 8080 + i)
            s = self.settings(d)
            if s["port"] in ports:
                raise ValueError(f"port {s['port']} is given twice")
            ports.add(s["port"])
            if any(os.path.realpath(s["model"]) == os.path.realpath(o["model"]) for o, _ in out):
                raise ValueError(f"{shortname(s['model'])} twice: two servers on one model would overwrite each other's saved conversations")
            w = number(d.get("weight"), 0.1, 100, float, "weight")
            out.append((s, dict(listed[s["model"]], weight=w or 1.0)))
        return out

    def plan_group(self, body):
        items = self.group_items(body)
        view = group_plan_view([{"name": m["name"], "path": m["path"], "size": m["size"], "weight": m["weight"]} for _, m in items])
        view["ports"] = [s["port"] for s, _ in items]
        return view

    def start_group(self, body):
        """Starts the models of a group one after the other with the split: --ram, --vram and a core slice from ONE cap, --peers so the plugin servers trade
        memory later. Only from idle (no server of this page running); the split must fit (else nothing starts and the answer says why)."""
        if self.runner.state in ("starting", "ready", "waiting", "stopping") or self.live_extra():
            raise ValueError("a server of this page is running: stop it first, or use \"Start another server\" next to it")
        items = self.group_items(body)
        view = group_plan_view([{"name": m["name"], "path": m["path"], "size": m["size"], "weight": m["weight"]} for _, m in items])
        if not view["ok"]:
            raise ValueError("these models do not fit together under one memory cap: " + "; ".join(view["why"]) + ". Run them one at a time (njae on-demand swaps).")
        for port, _ in [(s["port"], m) for s, m in items]:
            if mc.port_busy(port):
                raise ValueError(f"port {port} is already in use: pick another port")
        self.set_group_error(None)
        runs = []
        for (s, _), row in zip(items, view["rows"]):
            s["ram"] = row["ram_gb"]
            s["peers"] = True
            s["llama_extra"] = row["llama"]
            it = iter(row["launcher"])
            for flag in it:
                if flag == "--vram":
                    s["vram"] = float(next(it))
            runs.append(s)

        def go():
            for i, s in enumerate(runs):
                r = self.runner if i == 0 else Runner()
                if i:
                    self.reserve_extra(s["port"], s, r)
                try:
                    self.start_reserved(r, s)
                except ValueError as e:
                    r.add_line("ui: could not start: " + str(e))
                    self.set_group_error(f"{shortname(s['model'])} on port {s['port']} could not start: {e}" + (" (the servers started before it keep running)" if i else ""))
                    return
                end = time.time() + 600
                while time.time() < end and r.state == "starting":      # one after the other: the next plan reads the VRAM the first one took
                    time.sleep(0.5)
        threading.Thread(target=go, daemon=True).start()
        return {"ok": True, "plan": view, "ports": [s["port"] for s in runs]}

    def stop_extra(self, port):
        r = self.extra_get(port) if isinstance(port, int) else None
        if r is None:
            raise ValueError("no such server of this page (the main server has its own Stop button)")
        threading.Thread(target=r.stop, daemon=True).start()
        return {"ok": True, "port": port}

    def download_folder(self, f):
        """The folder a download goes to: one of the page's model folders (the first, ~/models, by default); never a path the request makes up."""
        folders = self.store.folders()
        if f:
            f = os.path.abspath(os.path.expanduser(str(f)))
            if f not in [os.path.abspath(x) for x in folders]:
                raise ValueError("folder: one of the model folders of this page")
            return f
        return os.path.abspath(folders[0])

    def known(self, path):
        """Only models the page listed can be planned or started."""
        for m in self.store.list_models():
            if m["path"] == path:
                return path
        raise ValueError("unknown model (refresh the list)")

    def settings(self, d):
        s = {"model": self.known(d.get("model")), "mode": d.get("mode") if d.get("mode") in ("default", "exact", "fast", "hybrid", "max") else "default",   # a saved "exact" stays Exact
             "engine": d.get("engine") if d.get("engine") in ("auto", "plugin", "stock") else "auto",
             "mtp": {"on": True, "off": False}.get(str(d.get("mtp")).lower()),
             "agent": str(d.get("agent")).lower() in ("1", "true", "on"), "no_warm": str(d.get("no_warm")).lower() in ("1", "true", "on"),
             "leave_room": str(d.get("leave_room")).lower() in ("1", "true", "on"), "no_long_prompt": str(d.get("no_long_prompt")).lower() in ("1", "true", "on"), "approx": d.get("approx") if d.get("approx") in ("safe", "careful", "aggressive") else "", "llama_server": self.store.ls, "api_key": d.get("api_key") or ""}
        s["mode_rev"] = MODE_REV                  # saved with the page's settings: this mode was chosen, not left over from the time Exact was the only launch mode
        if s["engine"] == "stock":
            s["mode"] = "exact"                   # --fast, --hybrid and --preset max need the plugin
        for k, lo, hi, conv, what in (("ram", 0.1, 65536, float, "RAM budget (GB)"), ("vram", 0.1, 4096, float, "VRAM (GiB)"),
                                      ("ctx", 512, 1048576, int, "context"), ("port", 1, 65535, int, "port")):
            x = number(d.get(k), lo, hi, conv, what)
            if x is not None:
                s[k] = x
        if s.get("api_key") and not re.fullmatch(r"[\x21-\x7e]{1,200}", s["api_key"]):
            raise ValueError("the API key may only contain visible ASCII characters")
        return s


def number(v, lo, hi, conv=float, what="value"):
    """A finite number in [lo, hi] (no nan / inf), or None for empty."""
    if v in (None, ""):
        return None
    try:
        x = conv(float(v)) if conv is int else conv(v)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{what}: not a number")
    if not (isinstance(x, (int, float)) and math.isfinite(x) and lo <= x <= hi):
        raise ValueError(f"{what} must be between {lo} and {hi}")
    return x


def connect_agent(agent, url, api_key, write):
    """`njae connect AGENT --url URL [--write]` for the running server. The key goes in the environment (LLAMA_API_KEY), never on a
    command line. Returns {rc, output, file, written}: for OpenCode with write, the config file and the provider block now in it."""
    cmd = [mc.python_cmd(), os.path.join(HERE, "bin", "moe_cache.py"), "connect", agent, "--url", url] + (["--write"] if write else [])
    env = dict(os.environ, LLAMA_API_KEY=api_key, PYTHONIOENCODING="utf-8")
    if not api_key:
        env.pop("LLAMA_API_KEY", None)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=env)
    out = {"rc": r.returncode, "output": (r.stdout + r.stderr).strip(), "file": None, "written": None}
    m = re.search(r"; config (.+?\.jsonc?)(?: \(old file|$)", out["output"], re.M)       # opencode.jsonc too (OpenCode Desktop creates it)
    if write and r.returncode == 0 and m:
        out["file"] = m.group(1)
        try:
            data = json.load(open(m.group(1), encoding="utf-8"))
            block = {"model": data.get("model"), "provider": {"moe-cache": data.get("provider", {}).get("moe-cache")}}
            if api_key and block["provider"]["moe-cache"]:
                block["provider"]["moe-cache"].get("options", {})["apiKey"] = "(your key)"
            out["written"] = json.dumps(block, indent=2)
        except Exception as e:
            out["written"] = f"(could not read it back: {e})"
    if api_key:
        out["output"] = out["output"].replace(api_key, "(your key)")
    return out


# ---- GUI-025: what the agents' own config files say (not only "Connect was pressed in this run") ----

def strip_jsonc(text):
    """JSON with // and /* */ comments and trailing commas (OpenCode's opencode.jsonc) as plain JSON text; strings are left alone."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1]); i = j + 1
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            out.append(c); i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def same_server(a, b):
    """True when two base URLs name the same host and port (127.0.0.1 and localhost are the same machine; a trailing /v1 or / does not matter)."""
    def norm(u):
        p = urllib.parse.urlsplit(str(u or "").strip())
        host = "127.0.0.1" if (p.hostname or "") in ("localhost", "::1", "0.0.0.0") else (p.hostname or "")
        return host, p.port or (443 if p.scheme == "https" else 80)
    x, y = norm(a), norm(b)
    return bool(x[0]) and x == y


def opencode_config_files():
    d = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"), "opencode")
    return [os.path.join(d, f) for f in ("config.json", "opencode.json", "opencode.jsonc")]          # merged in this order, later wins


def opencode_state(url):
    """{agent, found, connected, url, model, file}: OpenCode's merged global config has the njae provider (found), and it points at `url` with
    the default model moe-cache/... (connected). Unreadable files are skipped."""
    provider, model, where = None, None, None
    for f in opencode_config_files():
        try:
            d = json.loads(strip_jsonc(open(f, encoding="utf-8").read()))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        pv = d.get("provider")
        if isinstance(pv, dict) and isinstance(pv.get("moe-cache"), dict):
            provider, where = pv["moe-cache"], f
        if isinstance(d.get("model"), str):
            model = d["model"]
    opts = (provider or {}).get("options")
    base = opts.get("baseURL") if isinstance(opts, dict) else None
    return {"agent": "opencode", "found": provider is not None, "url": base, "model": model, "file": where,
            "connected": bool(provider is not None and url and same_server(base, url) and str(model or "").startswith("moe-cache/"))}


def hermes_config_file():
    home = os.environ.get("HERMES_HOME")
    if not home:
        home = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "hermes") if WINDOWS else os.path.join(os.path.expanduser("~"), ".hermes")
    return os.path.join(home, "config.yaml")


def yaml_model_block(text):
    """The scalar keys of the top-level `model:` mapping of a config.yaml (provider, base_url, default, ...), read without a YAML library; {} when `model` is
    not a mapping. Quotes and trailing comments are dropped."""
    out, inside, ind = {}, False, None          # ind: the indent of the mapping's own keys (deeper lines belong to a nested mapping)
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace():
            if inside:
                break
            inside = re.match(r"model\s*:\s*(#.*)?$", line) is not None
            continue
        m = re.match(r"\s+([A-Za-z_][\w-]*)\s*:\s*(.*)$", line) if inside else None
        if m and ind is None:
            ind = len(line) - len(line.lstrip())
        if m and len(line) - len(line.lstrip()) == ind:
            v = m.group(2).strip()
            q = re.match(r"\"([^\"]*)\"|'([^']*)'", v)
            v = (q.group(1) if q.group(1) is not None else q.group(2)) if q else re.sub(r"\s+#.*$", "", v)
            out[m.group(1)] = v
    return out


def hermes_state(url):
    """{agent, found, connected, url, model, file}: Hermes' main model is a custom provider (found) at `url` (connected)."""
    f = hermes_config_file()
    try:
        m = yaml_model_block(open(f, encoding="utf-8", errors="replace").read())
    except OSError:
        m = {}
    base = m.get("base_url")
    custom = m.get("provider") == "custom" and bool(base)
    return {"agent": "hermes", "found": custom, "url": base if custom else None, "model": m.get("default") if custom else None, "file": f if m else None,
            "connected": bool(custom and url and same_server(base, url))}


def agents_state(url):
    return {"url": url, "agents": [opencode_state(url), hermes_state(url)]}


def make_server(port=8070, ls=None, token=None, host="127.0.0.1", lan_hosts=()):
    store = Store(ls or mc.default_llama_server())
    if not ls and (line := mc.ls_found_line(store.ls)):
        mc.say(line)
    downloads = dl.Downloads()
    downloads.on_change = lambda j: setattr(store, "models_at", 0)          # a finished download shows in the model list at once
    PAGE_RUNNER[0] = Runner()
    h = type("H", (Handler,), {"store": store, "runner": PAGE_RUNNER[0], "downloads": downloads, "audit": AuditJob(), "extra": {}, "lan_hosts": tuple(lan_hosts), "token": token or secrets.token_urlsafe(24)})
    class _Srv(ThreadingHTTPServer):
        # http.server sets SO_REUSEADDR; on Windows that lets a second instance bind the same port (a double-clicked moe-cache.bat twice gave two competing
        # managers on 8070 and "forbidden" pages from the wrong token). Linux needs it to restart on a port in TIME_WAIT, Windows does not.
        allow_reuse_address = os.name != "nt"

        def handle_error(self, request, client_address):
            """A browser that goes away (tab closed, page reloaded) resets or aborts its connection, on Windows as WinError 10053 / 10054, also while the request is
            still being read: there is nobody to answer, so no traceback. Every other error is still reported the usual way."""
            if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
                return
            super().handle_error(request, client_address)
    srv = _Srv((host, port), h)
    srv.daemon_threads = True
    srv.group_error, srv.group_error_seen, srv.group_lock = None, None, threading.Lock()          # see Handler.set_group_error
    return srv


def ui(argv):
    ap = argparse.ArgumentParser(prog="njae-server --ui", description="local control page for njae (this machine only)")
    ap.add_argument("--ui-port", type=int, default=8070)
    ap.add_argument("--llama-server", default=mc.default_llama_server())
    ap.add_argument("--no-browser", action="store_true", help="do not open the page in the browser")
    ap.add_argument("--ui-lan", action="store_true", help="also answer on this PC's home-network address (the page token is still required; some actions stay local). docs/guides/lan-access.md")
    ap.add_argument("--lan-address", default=None, help="with --ui-lan: which private address of this PC to tell you (default: the first found)")
    ap.add_argument("--allow-public", action="store_true", help="let --ui-lan listen although this PC has a public address (not recommended)")
    a = ap.parse_args(argv)
    if not WINDOWS:
        os.umask(0o077)         # chats (whole conversations, attached files), ui.json and bench.csv private to this user, as the launcher's files (audit U2)
    host, lan_hosts, lan_addr = "127.0.0.1", (), None
    if a.ui_lan:
        addrs = lan.local_addresses()
        lan_addr, err = lan.pick_address(addrs, a.lan_address)
        err = err or lan.check_bind("0.0.0.0", addrs, a.allow_public)
        if err:
            raise SystemExit(f"njae: --ui-lan: {err}")
        host = "0.0.0.0"            # the page and the launcher reach the servers through 127.0.0.1; the Host check below lets in only this PC's own private addresses
        lan_hosts = tuple(f"{x}:{a.ui_port}" for x in addrs if lan.classify(x) == "private")
    try:
        srv = make_server(a.ui_port, a.llama_server, host=host, lan_hosts=lan_hosts)
    except OSError as e:
        raise SystemExit(f"njae: cannot listen on 127.0.0.1:{a.ui_port} ({e}): --ui-port N to pick another port")
    if WINDOWS:
        threading.Thread(target=watch_windows_gpu, args=(a.llama_server,), daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/?t={srv.RequestHandlerClass.token}"
    mc.say(f"njae: control page at {url} (this machine and this user only; Ctrl-C stops it and any server it started)")
    if a.ui_lan:
        mc.say(f"njae: LAN: the control page also answers at http://{lan_addr}:{srv.server_address[1]}/?t={srv.RequestHandlerClass.token} (open exactly this address on the other computer)")
        for line in lan.risk_lines(f"http://{lan_addr}:{srv.server_address[1]}")[1:]:
            mc.say(line.replace("the API key is stored", "the page token is the part after ?t= above; the model server's API key is stored"))
        mc.say("njae: LAN: from another computer the page cannot set the llama-server path, add model folders, write agent configs, download models or share reports: do those on this PC")
    if not a.no_browser:
        t = threading.Timer(0.5, open_page, args=(url,))
        t.daemon = True
        t.start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        remove_launch_files()
        with Handler.extra_lock:
            further = list(srv.RequestHandlerClass.extra.values())
        for r in further:
            r.stop()
        srv.RequestHandlerClass.runner.stop()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(ui(sys.argv[1:]))
