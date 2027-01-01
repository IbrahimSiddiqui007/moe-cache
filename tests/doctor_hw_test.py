#!/usr/bin/env python3
"""doctor_hw_test suite (18 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/doctor_hw_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: doctor_arch_test ====
#!/usr/bin/env python3
"""LAUNCHER-006: the doctor says that llama.cpp does not support a model architecture yet, not only that llama-server exited. No model, no real llama-server.
   python3 tests/doctor_arch_test.py"""
import contextlib, io, os, socket, stat, struct, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

TMP = tempfile.mkdtemp(prefix="moe-doctor-arch-")

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p
PORT = free_port()

# the log parser
check(mc.arch_in_log(["x", "llama_model_load: error loading model architecture: unknown model architecture: 'clover'"]) == "clover", "log line with quotes: clover")
check(mc.arch_in_log(["unknown model architecture: qwen99moe"]) == "qwen99moe", "log line without quotes")
check(mc.arch_in_log(["load_backend: loaded CPU", "model loaded"]) is None, "no such line: None")
msg = mc.unsupported_arch_message("clover", mc.KNOWN_UNSUPPORTED_ARCH["clover"])
check("does not support the model architecture 'clover' yet" in msg and "31306" in msg and "newer build only helps once" in msg, "the sentence names the architecture and the open upstream pull request")
check("newer llama.cpp" not in msg and "Nothing is wrong with your setup" in msg, "it does not ask for a newer build")

def gguf_with_arch(path, arch):
    def s(x): return struct.pack("<Q", len(x)) + x.encode()
    kv = s("general.architecture") + struct.pack("<I", 8) + s(arch)
    open(path, "wb").write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, 1) + kv + b"\0" * 64)

# the doctor on a model of a known unsupported architecture
m = os.path.join(TMP, "clover.gguf"); gguf_with_arch(m, "clover")
buf = io.StringIO()
with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
    rc = mc.check([m, "--llama-server", os.path.join(TMP, "none")])
out = buf.getvalue()
check(rc == 1 and any("[FAIL]" in l and "architecture" in l and "does not support the model architecture 'clover'" in l for l in out.splitlines()), "doctor: a clover model gets a FAIL line saying llama.cpp does not support it yet")
m2 = os.path.join(TMP, "ok.gguf"); gguf_with_arch(m2, "qwen3moe")
buf = io.StringIO()
with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
    mc.check([m2, "--llama-server", os.path.join(TMP, "none")])
check("does not support the model architecture" not in buf.getvalue(), "doctor: a supported architecture gets no such line")

# run_check with a stand-in llama-server that refuses the model the way llama.cpp does
if os.name != "nt":
    ls = os.path.join(TMP, "fake-llama-server")
    open(ls, "w").write("#!/bin/sh\necho \"llama_model_load: error loading model architecture: unknown model architecture: 'newarch'\" >&2\nexit 1\n")
    os.chmod(ls, os.stat(ls).st_mode | stat.S_IEXEC)
    ok_, text = mc.run_check(ls, m2, [], port=PORT)
    check(not ok_ and "does not support the model architecture 'newarch' yet" in text and "exited before it was ready" in text, f"cache run: an unknown architecture in llama-server's output is named ({text[:100]})")
    open(ls, "w").write("#!/bin/sh\necho 'something else broke' >&2\nexit 1\n")
    ok_, text = mc.run_check(ls, m2, [], port=PORT)
    check(not ok_ and "does not support" not in text, "cache run: another failure keeps the old wording")

# WINDOWS-061: the llama.cpp version line is plain words (no API numbers, no commit lists)
if os.name != "nt":
    vls = os.path.join(TMP, "ver-llama-server")
    open(vls, "w").write("#!/bin/sh\necho 'version: 12345 (abcdef1)'\nexit 0\n")
    os.chmod(vls, os.stat(vls).st_mode | stat.S_IEXEC)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        mc.check(["--llama-server", vls])
    line = next((l for l in buf.getvalue().splitlines() if "ggml version" in l), "")
    check("this llama.cpp build is not one we tested" in line and "API 2" not in line and "API 3" not in line and "ggml 0.27" not in line, f"doctor: an untested llama.cpp gets a plain sentence ({line[:120]})")
    open(vls, "w").write("#!/bin/sh\necho 'version: 12207 (commit 998200491)'\nexit 0\n")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        mc.check(["--llama-server", vls])
    line = next((l for l in buf.getvalue().splitlines() if "ggml version" in l), "")
    check("not one we tested" not in line, f"LAUNCHER-674: doctor: a tested commit (b12207) gets no warning ({line[:100]})")
    for ver_, tag_ in (("version: 13565 (commit 223a76a1f)", "b13565, the v0.4.0 kit"), ("version: 12969 (commit 74e7f4465)", "b12969")):
        open(vls, "w").write("#!/bin/sh\necho '" + ver_ + "'\nexit 0\n")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            mc.check(["--llama-server", vls])
        line = next((l for l in buf.getvalue().splitlines() if "ggml version" in l), "")
        check("not one we tested" not in line and "matches a tested commit" in line, f"doctor: a tested commit ({tag_}) gets no warning ({line[:100]})")
    open(vls, "w").write("#!/bin/sh\necho 'version: 12345 (abcdef1)'\nexit 0\n")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        mc.check(["--llama-server", vls])
    line = next((l for l in buf.getvalue().splitlines() if "ggml version" in l), "")
    check("b12969 and b13565" in line or "74e7f4465 = b12969 and 223a76a1f = b13565" in line, f"doctor: the warning for an untested build lists b13565 among the tested ones ({line[:200]})")
sys.exit(1 if fails else 0)
# ==== end: doctor_arch_test ====
# ==== case: doctor_machine_test ====
#!/usr/bin/env python3
"""TOOLS-1419 c: `check` / `doctor` asks the Machine object and chooses the llama-server and plugin build with the launch's own functions, so it cannot say FAIL
where a start works, or name another build than the start loads. A fake machine, no model, no llama-server.   python3 tests/doctor_machine_test.py"""
import contextlib, inspect, io, os, re, sys, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

SYS, KIT = os.path.abspath("/fake/system/llama-server"), os.path.abspath("/fake/kit/llama-server")
LIB2, LIB3, OLD = os.path.abspath("/fake/build/api2.so"), os.path.abspath("/fake/build/api3.so"), os.path.abspath("/fake/old/api2.so")

class Fake(mc.Machine):
    windows = False
    def __init__(self, servers, libs, picks):
        self.servers, self.libs, self.picks = servers, libs, picks      # {server: api}, {library: api}, {server: the library pick_lib finds}
    def which(self, prog): return prog if prog in self.servers else None
    def ls_api(self, ls): return self.servers.get(ls)
    def lib_api(self, lib): return self.libs.get(lib)
    def lib_exists(self, lib): return lib in self.libs
    def pick_lib(self, ls): return self.picks.get(ls, "/fake/none.so")
    def llama_candidates(self): return list(self.servers)
    def run(self, cmd, **kw): return types.SimpleNamespace(stdout="version: 1 (commit abc1234)\n  MOE_CACHE: x\n", stderr="", returncode=0)
    def ldd(self, path): return "libggml-base.so => /fake/libggml-base.so"
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"
    def list_devices(self, ls): return ""
    def pick_gpu(self, listing): return None
    def mem_total(self): return 64 * 2**30
    def mem_free(self): return 40e9
    def mem_for_server(self, ram_gb): return 40e9
    def cgroup_limit(self): return None
    def win_commit(self): return (None, None)
    def ls_looked(self): return "nowhere (fake)"
    def ls_found_line(self, ls): return None

def doctor(machine, argv=(), env_lib=None):
    old = os.environ.pop("MOE_CACHE_LIB", None)
    if env_lib:
        os.environ["MOE_CACHE_LIB"] = env_lib
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = mc.check(list(argv), machine=machine)
    finally:
        os.environ.pop("MOE_CACHE_LIB", None)
        if old is not None:
            os.environ["MOE_CACHE_LIB"] = old
    return rc, buf.getvalue()

def start(machine, ls, argv=(), env_lib=None):
    """The two launch stages that choose: (llama-server, library, stock)."""
    old = os.environ.pop("MOE_CACHE_LIB", None)
    if env_lib:
        os.environ["MOE_CACHE_LIB"] = env_lib
    a = types.SimpleNamespace(llama_server=ls, fast=False, hybrid=False, always_plugin=False)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            stock = mc.api_mismatch_stage(a, ls, machine, argv)
            lib = mc.plugin_lib_stage(a.llama_server, True, stock, False, machine)
    finally:
        os.environ.pop("MOE_CACHE_LIB", None)
        if old is not None:
            os.environ["MOE_CACHE_LIB"] = old
    return a.llama_server, lib, stock

def line(out, key, level=None):
    return next((l for l in out.splitlines() if re.match(r"\s+\[" + (level or r"[ A-Z]+") + r"\] " + re.escape(key) + r"\s", l)), "")

real_default, real_ls = mc.default_llama_server, dict(mc._LS)
mc.default_llama_server = lambda refresh=False: SYS
mc._LS.clear(); mc._LS.update(source="PATH", path=SYS, done=True)

# D10: MOE_CACHE_LIB built for the other API while a matching build is here
m = Fake({SYS: "3"}, {OLD: "2", LIB3: "3"}, {SYS: LIB3})
rc, out = doctor(m, env_lib=OLD)
ls, lib, stock = start(m, SYS, env_lib=OLD)
check(lib == LIB3 and not stock, "launch: the matching build replaces NJAE_LIB")
check(rc == 0 and "[FAIL]" not in out, f"doctor: no FAIL where the start works (rc {rc})")
check(OLD in line(out, "MOE_CACHE_LIB", "WARN") and lib in line(out, "MOE_CACHE_LIB", "WARN") and line(out, "plugin", " OK ").endswith(lib), "doctor: warns and names the build the start loads")

# D11: no build fits the found llama-server, another installed one pairs with a build
m = Fake({SYS: "2", KIT: "3"}, {LIB3: "3"}, {SYS: LIB3, KIT: LIB3})
rc, out = doctor(m)
ls, lib, stock = start(m, SYS)
check(ls == KIT and lib == LIB3 and not stock, "launch: moves to the llama-server a build fits")
check(rc == 0 and "[FAIL]" not in out and KIT in line(out, "llama-server", "WARN"), "doctor: warns and names the same llama-server")
check(KIT in line(out, "llama-server", " OK ") and line(out, "plugin", " OK ").endswith(lib), "doctor: checks that server and that build")
# ... but not when the user named the llama-server: the start stays on it (stock), the doctor fails as before
rc, out = doctor(m, ["--llama-server", SYS])
ls, lib, stock = start(m, SYS, ["--llama-server", SYS])
check(ls == SYS and stock, "launch: a named llama-server is kept, without the cache")
check(rc == 1 and "build api3" in line(out, "plugin build", "FAIL") and KIT not in out, "doctor: FAIL on the named server, as before")

# a MOE_CACHE_LIB that is not there: both say that
m = Fake({SYS: "3"}, {LIB3: "3"}, {SYS: LIB3})
rc, out = doctor(m, env_lib=OLD)
try:
    old = os.environ.get("MOE_CACHE_LIB"); os.environ["MOE_CACHE_LIB"] = OLD
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mc.plugin_lib_stage(SYS, True, False, False, m)
    said = ""
except SystemExit as e:
    said = str(e)
finally:
    os.environ.pop("MOE_CACHE_LIB", None)
    if old is not None:
        os.environ["MOE_CACHE_LIB"] = old
check(said and rc == 1 and said in line(out, "plugin", "FAIL"), "a missing NJAE_LIB file: doctor and launch say the same sentence")

# a plain good machine, and the facts come from the Machine
m = Fake({SYS: "3"}, {LIB3: "3"}, {SYS: LIB3})
rc, out = doctor(m)
check(rc == 0 and "69 GB total, 40.0 GB available" in out and "MOE_CACHE_LIB" not in out and "NJAE_LIB" not in out, "RAM figures are the Machine's")
mc.default_llama_server = real_default
mc._LS.clear(); mc._LS.update(real_ls)

# guard: check() does not go around the Machine again
# check() moved to bin/moe_cache_subcmds.py (CLEANUP-812): read the real body, not the 2-line wrapper, and count `_mc.NAME(` as a direct call too (critic N9 12-23)
body = inspect.getsource(mc._subcmds_mod().check) + inspect.getsource(mc.gpu_summary)
check("def check(" in body and len(body.splitlines()) > 20, "the guard reads the real check() body, not the wrapper")
direct = sorted(set(re.findall(r"(?:(?<=\b_mc\.)|(?<![.\w]))(win_memory|win_commit|win_cores|win_dedicated_vram|mem_total|mem_for_server|cgroup_mem_limit|ls_api|lib_api|pick_lib|load_env|list_devices|pick_gpu|gpu_driver|ls_looked|ldd)\(", body)))
check(not direct, f"check() asks the Machine, not the probes themselves ({direct})")
check(not re.search(r"/proc/meminfo\"\):\s*\n\s*if line.startswith\(\"MemAvailable", body), "check() does not read MemAvailable itself")
sys.exit(1 if fails else 0)
# ==== end: doctor_machine_test ====
# ==== case: drive_check_test ====
#!/usr/bin/env python3
"""LAUNCHER-1758 (critic F5): the wiring of the `check` "drive speed" line: a normal figure, a slow one, a figure above any drive, a network share (no 4 s read at all).
Stub drive_read_speed; no real drive, model or llama-server.   python3 tests/drive_check_test.py"""
import contextlib, io, os, struct, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

TMP = tempfile.mkdtemp(prefix="moe-drive-check-")
def s(x): return struct.pack("<Q", len(x)) + x.encode()
m = os.path.join(TMP, "m.gguf")
open(m, "wb").write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, 1) + s("general.architecture") + struct.pack("<I", 8) + s("qwen3moe") + b"\0" * 64)

calls, seen = [], []
def run(speed, mounts=None, remote=None):
    calls.clear(); seen.clear()
    mc.drive_read_speed = lambda path, **k: calls.append(path) or speed
    real = mc.__dict__["_real_fs_problem"]
    mc.drive_fs_problem = lambda path, gbs=None, mounts_text=None, remote=None: seen.append(remote) or real(path, gbs, mounts_text=mounts, remote=remote)
    mc._win_remote = lambda path: remote
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        mc.check([m, "--llama-server", os.path.join(TMP, "none")])
    return [l for l in buf.getvalue().splitlines() if "drive speed" in l][:1]      # the summary at the end repeats every WARN; the first line is the check itself

mc._real_fs_problem = mc.drive_fs_problem
here = "/dev/nvme0n1p2 / ext4 rw 0 0\n"
l = run(3.2, here)
check(len(l) == 1 and "[ OK ]" in l[0] and "3.2 GB/s" in l[0] and len(calls) == 1, f"check: a normal figure is an OK line, one read ({l})")
l = run(0.4, here)
check(len(l) == 1 and "[WARN]" in l[0] and "slow drive" in l[0], f"check: under 1 GB/s is the slow-drive warning ({l})")
l = run(40.0, here)
check(len(l) == 1 and "[WARN]" in l[0] and "not measured" in l[0] and "memory" in l[0] and "assumed" in l[0] and "40.0 GB/s" not in l[0], f"check: 40 GB/s is not shown as a drive speed ({l})")
l = run(3.2, "server:/m / nfs4 rw 0 0\n") if os.name != "nt" else run(3.2, None, "a network share")
check(len(l) == 1 and "[WARN]" in l[0] and "network share" in l[0] and calls == [], f"check: a network share gives no figure and no read ({l}, reads: {calls})")
l = run(None, here)
check(len(l) == 1 and "[WARN]" in l[0] and "not measured" in l[0] and "bypass" in l[0], f"check: unbuffered reads impossible keeps its own line ({l})")
l = run(3.2, here, "a network share")
check(len(l) == 1 and "network share" in l[0] and calls == [] and seen[0] == "a network share", f"check: the remote value _win_remote gives reaches drive_fs_problem ({seen})")
check("slower than a local drive" in (run(3.2, "server:/m / nfs4 rw 0 0\n")[0] if os.name != "nt" else run(3.2, None, "a network share")[0]), "check: a share's line says its misses are read over the network (also on Windows)")
sys.exit(1 if fails else 0)
# ==== end: drive_check_test ====
# ==== case: probe_cache_test ====
#!/usr/bin/env python3
"""PACKAGING-027: `llama-server --help` and `ldd` are not asked again on every launch. No llama-server is started: a fake runner counts the calls.
   python3 tests/probe_cache_test.py"""
import os, sys, tempfile, time, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-probe-test-")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

mc.CACHE_DIR = os.path.join(TMP, "cache")
# critic fda6e34e L5: hermetic. The launcher reads llama-server's config.ini, the HF cache and the LLAMA_ARG_* variables: none of the real ones may reach this test, on Linux or on Windows
for _k in [k for k in os.environ if k.startswith(("LLAMA_ARG_", "LLAMA_"))] + ["HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"]:
    os.environ.pop(_k, None)
for _k in ("HOME", "USERPROFILE", "APPDATA", "XDG_CONFIG_HOME", "PROGRAMDATA"):
    os.environ[_k] = os.path.join(TMP, "home-" + _k.lower())
mc.LLAMA_SYSTEM_CONFIG = os.path.join(TMP, "no-system-config.ini")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

calls = []
def runner(text):
    def run(cmd, **kw):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout=text, stderr="")
    return run

HELP_PAD = "usage: llama-server [options]\n  -c, --ctx-size N  size of the prompt context\n" + ("  --flag-pad " + "x" * 160 + "\n")
ls = os.path.join(TMP, "llama-server")
open(ls, "w").write("x")
h1 = HELP_PAD + "--cache-ram N\n"
a = mc.ls_help(ls, runner(h1))
b = mc.ls_help(ls, runner("SHOULD NOT RUN"))
check(a == b == h1 and len(calls) == 1, "the second ask is answered from the cache file; llama-server ran once")
check(os.path.isfile(os.path.join(mc.CACHE_DIR, mc.PROBE_CACHE_NAME)), "the answer is in probe-cache.json")

# the binary changes: asked again
os.utime(ls, ns=(time.time_ns(), time.time_ns() + 5_000_000_000))
c = mc.ls_help(ls, runner(HELP_PAD + "--cache-ram N\n--spec-type draft-mtp\n"))
check("draft-mtp" in c and len(calls) == 2, "a new build of llama-server (changed file time) is asked again")

# a ggml library next to it changes: asked again
lib = os.path.join(TMP, "libggml-base.so")
open(lib, "w").write("1")
mc.ls_help(ls, runner(HELP_PAD + "v1"))            # fingerprint now includes the library
n = len(calls)
mc.ls_help(ls, runner("ignored"))
check(len(calls) == n, "with the library present the answer is cached again")
os.utime(lib, ns=(time.time_ns(), time.time_ns() + 9_000_000_000))
mc.ls_help(ls, runner(HELP_PAD + "v2"))
check(len(calls) == n + 1, "a changed ggml library next to llama-server invalidates the answer")

# a fake path is never cached
mc.ls_help(os.path.join(TMP, "nothing-here"), runner("fake"))
mc.ls_help(os.path.join(TMP, "nothing-here"), runner("fake"))
check(calls[-1] == [os.path.join(TMP, "nothing-here"), "--help"] and sum(1 for c in calls if c[0].endswith("nothing-here")) == 2, "a llama-server that does not exist is not cached")

# a broken or unwritable cache file does not stop a launch
open(os.path.join(mc.CACHE_DIR, mc.PROBE_CACHE_NAME), "w").write("{not json")
n = len(calls)
check(mc.ls_help(ls, runner("fresh")) in ("fresh", "v2") and len(calls) == n + 1, "a damaged cache file is ignored and rewritten")
mc.CACHE_DIR = os.path.join(TMP, "file-not-folder"); open(mc.CACHE_DIR, "w").write("x")
try:
    mc.ls_help(ls, runner("fresh2")); ok = True
except Exception as e:
    ok = False
check(ok, "a cache folder that cannot be created does not raise")

# the cache keeps at most PROBE_CACHE_KEEP binaries
mc.CACHE_DIR = os.path.join(TMP, "cache2")
for i in range(mc.PROBE_CACHE_KEEP + 3):
    p = os.path.join(TMP, f"ls{i}"); open(p, "w").write(str(i))
    mc.ls_help(p, runner(HELP_PAD + f"h{i}"))
import json
check(len(json.load(open(os.path.join(mc.CACHE_DIR, mc.PROBE_CACHE_NAME)))) == mc.PROBE_CACHE_KEEP, f"the file keeps the newest {mc.PROBE_CACHE_KEEP} binaries only")
# LAUNCHER-1615: tiny stub strings (e.g. '--fit-target ') are never cached or trusted from disk, and a stub run= never writes DEFAULT_CACHE_DIR
ls_stub = os.path.join(TMP, "llama-server-stub"); open(ls_stub, "w").write("stub")
n_stub = len(calls)
mc.ls_help(ls_stub, runner("--fit-target "))
mc.ls_help(ls_stub, runner("--fit-target "))
check(len(calls) - n_stub == 2, "LAUNCHER-1615: tiny stub help ('--fit-target ') is never cached on disk")
saved_def = mc.DEFAULT_CACHE_DIR
try:
    def_dir = os.path.join(TMP, "default-cache")
    mc.CACHE_DIR = mc.DEFAULT_CACHE_DIR = def_dir
    mc.ls_help(ls_stub, runner(HELP_PAD + "--fit-target N\n"))
    check(not os.path.exists(os.path.join(def_dir, mc.PROBE_CACHE_NAME)), "LAUNCHER-1615: a stub run= never writes into DEFAULT_CACHE_DIR")
finally:
    mc.DEFAULT_CACHE_DIR = saved_def
    mc.CACHE_DIR = os.path.join(TMP, "cache2")

# critic F1 on 0fec64fd: the launcher's own calls pass Machine().run; with the default cache folder they must use the file (one --help start for two asks)
saved_def, saved_sub = mc.DEFAULT_CACHE_DIR, mc.subprocess.run
try:
    def_dir = os.path.join(TMP, "default-cache-machine")
    mc.CACHE_DIR = mc.DEFAULT_CACHE_DIR = def_dir
    starts = []
    mc.subprocess.run = lambda cmd, **kw: (starts.append(cmd), types.SimpleNamespace(returncode=0, stdout=HELP_PAD + "--cache-ram N\n", stderr=""))[1]
    ls_m = os.path.join(TMP, "llama-server-machine"); open(ls_m, "w").write("m")
    mach = mc.Machine()
    h_a = mc.ls_help(ls_m, mach.run)
    h_b = mc.ls_help(ls_m, mach.run)
    n_help = sum(1 for c in starts if c[-1:] == ["--help"])
    check(h_a == h_b and "--cache-ram" in h_a and n_help == 1 and os.path.isfile(os.path.join(def_dir, mc.PROBE_CACHE_NAME)),
          f"critic F1: two asks with Machine().run and the default cache folder start llama-server --help once ({n_help}) and write probe-cache.json")
finally:
    mc.subprocess.run = saved_sub
    mc.DEFAULT_CACHE_DIR = saved_def
    mc.CACHE_DIR = os.path.join(TMP, "cache2")

# ldd: one call for several asks inside the memo time (Linux only: Windows has no ldd)
if os.name != "nt":
    import subprocess
    seen = []
    real = subprocess.run
    subprocess.run = lambda cmd, **kw: (seen.append(cmd), types.SimpleNamespace(stdout="libggml-base.so => /x/libggml-base.so.0.27.0 (0x1)\n"))[1]
    try:
        mc._LDD_MEMO.clear()
        outs = [mc.ldd(ls) for _ in range(3)]
        check(len(seen) == 1 and outs[0] == outs[2], "ldd runs once for three asks")
        mc._LDD_MEMO[mc.which(ls)] = (time.time() - mc.LDD_MEMO_SECONDS - 1, "old")
        mc.ldd(ls)
        check(len(seen) == 2, "after the memo time ldd runs again (a long-lived control page)")
    finally:
        subprocess.run = real
# critic 0c0c8e32: a failed `--help` (non-zero exit, partial output) is used now but never remembered
ls2 = os.path.join(TMP, "llama-server-bad")
open(ls2, "w").write("y")
n0 = len(calls)
def bad_run(cmd, **kw):
    calls.append(cmd)
    return types.SimpleNamespace(returncode=139, stdout="--cache-ram N\n(partial", stderr="crash")
x1 = mc.ls_help(ls2, bad_run)
x2 = mc.ls_help(ls2, bad_run)
check(x1 == "--cache-ram N\n(partial" and len(calls) - n0 == 2, "a failed help is not cached: the second ask runs llama-server again")
# critic 86226883 L1: the partial output of a failed help carries no decision: not even "draft-mtp" in its text
bad_run2 = lambda cmd, **kw: types.SimpleNamespace(returncode=139, stdout="--spec-type draft-mtp\n", stderr="")
h = mc.ls_help(ls2, bad_run2)
class _M: run = staticmethod(bad_run2)
check("draft-mtp" not in h and mc.mtp_head_always_loaded(ls2, _M) is True and mc.mtp_layer_skipped(ls2, [], _M) is False, "a failed help: head counted as loaded (safe side), layer not claimed skipped")
good = lambda cmd, **kw: types.SimpleNamespace(returncode=0, stdout="--spec-type draft-mtp\n", stderr="")
ls3 = os.path.join(TMP, "llama-server-good"); open(ls3, "w").write("z")
class _G: run = staticmethod(good)
check(mc.mtp_head_always_loaded(ls3, _G) is False and mc.mtp_layer_skipped(ls3, [], _G) is True, "a good help: unchanged answers")
# critic 86226883 L2: env-only MTP is MTP for the dense-fit guard, and the env + flag warning says they add up
os.environ["LLAMA_ARG_SPEC_TYPE"] = "draft-mtp"
try:
    check(mc.mtp_layer_skipped(ls3, [], _G) is False, "env-only draft-mtp: the dense fit does not skip the layer")
    ln = mc.llama_arg_env_lines(["llama-server", "--spec-type", "ngram-simple"])
    check(ln and "adds the two lists together" in ln[0] and "NOT used" not in ln[0], "the env + flag line says both are used")
finally:
    del os.environ["LLAMA_ARG_SPEC_TYPE"]
sys.exit(1 if fails else 0)
# ==== end: probe_cache_test ====
# ==== case: probe_util_test ====
#!/usr/bin/env python3
"""Tests for bin/moe_cache_probe_util.py:
- MULTIGPU-1120 desktop VRAM occupancy warning
- LAUNCHER-1618 server architecture / pre-tokenizer compatibility check & auto-switch
- Re-export parity in bin/moe_cache.py
Run: python3 tests/probe_util_test.py"""

import os
import struct
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402
import moe_cache_probe_util as pu  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


# 1. Re-export parity
for sym in ("PROBE_CACHE_NAME", "PROBE_CACHE_KEEP", "PROBE_HELP_MIN_LEN", "help_cacheable", "FailedHelp",
            "server_ggml_dir", "VK_DEVICE_RE", "note_backend_line", "_selected_vk_devs",
            "nvidia_exit_crash_line", "nvidia_driver_version", "desktop_vram_warning",
            "server_missing_model_features"):
    check(getattr(mc, sym) is getattr(pu, sym), f"moe_cache re-exports {sym} from moe_cache_probe_util")

# 2. MULTIGPU-1120 desktop_vram_warning
check(pu.desktop_vram_warning("RTX 4060", 7800, 8188) is None, "desktop_vram_warning: 388 MiB used -> None")
check(pu.desktop_vram_warning("RTX 4060", 7421, 8188) is None, "desktop_vram_warning: 767 MiB used -> None")
w = pu.desktop_vram_warning("RX 9070 XT", 14200, 16304)
check(w is not None and "2.05 GiB" in w and "RX 9070 XT" in w and "iGPU" in w,
      f"desktop_vram_warning: 2104 MiB used -> actionable notice ({w})")
check(pu.desktop_vram_warning("RX 9070 XT", 0, 16304) is None, "desktop_vram_warning: 0 free -> None (handled elsewhere)")
check(pu.desktop_vram_warning("RX 9070 XT", 17000, 16304) is None, "desktop_vram_warning: free > total -> None")
check(pu.desktop_vram_warning("", 14000, 16304) is None, "desktop_vram_warning: empty name -> None")

# 3. LAUNCHER-1618 server_missing_model_features
def write_minimal_gguf(path, kvs):
    """Write a valid GGUF v3 header with string metadata entries."""
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, len(kvs)))
        for k, v in kvs.items():
            kb, vb = k.encode("utf-8"), v.encode("utf-8")
            f.write(struct.pack("<Q", len(kb)) + kb)
            f.write(struct.pack("<I", 8))  # string
            f.write(struct.pack("<Q", len(vb)) + vb)


with tempfile.TemporaryDirectory(prefix="mc-probe-util-") as td:
    # Fake shell script llama-server -> returns None (never false-positive on test stubs)
    stub = os.path.join(td, "stub-server")
    open(stub, "w").write("#!/bin/sh\necho ok\n")
    os.chmod(stub, 0o755)
    check(pu.server_missing_model_features(stub, "qwen4exp", "qwen4") is None,
          "shell script stub -> None (never false-positive)")

    # Old compiled ELF + libllama.so: has llama, deepseek-r1-qwen2 (tail-merged qwen2!), qwen4exp, lacks qwen4
    old_dir = os.path.join(td, "old")
    os.makedirs(old_dir)
    old_ls = os.path.join(old_dir, "llama-server")
    old_lib = os.path.join(old_dir, "libllama.so.0")
    open(old_ls, "wb").write(b"\x7fELF" + b"\x00" * 64)
    open(old_lib, "wb").write(b"\x7fELF\x00llama\x00deepseek-r1-qwen2\x00qwen4exp\x00")

    # New compiled ELF + libllama.so: has qwen4exp AND qwen4
    new_dir = os.path.join(td, "new")
    os.makedirs(new_dir)
    new_ls = os.path.join(new_dir, "llama-server")
    new_lib = os.path.join(new_dir, "libllama.so.1.2.0")
    open(new_ls, "wb").write(b"\x7fELF" + b"\x00" * 64)
    open(new_lib, "wb").write(b"\x7fELF\x00llama\x00deepseek-r1-qwen2\x00qwen4exp\x00qwen4\x00")

    # Packed/obfuscated binary without "llama\0" anchor -> None
    pack_dir = os.path.join(td, "packed")
    os.makedirs(pack_dir)
    pack_ls = os.path.join(pack_dir, "llama-server")
    pack_lib = os.path.join(pack_dir, "libllama.so")
    open(pack_ls, "wb").write(b"\x7fELF" + b"\x00" * 64)
    open(pack_lib, "wb").write(b"\x7fELF\x00UPX!compressed\x00")

    check(pu.server_missing_model_features(old_ls, "qwen4exp", "qwen2") == [],
          "tail-merged qwen2 inside deepseek-r1-qwen2 -> supported ([])")
    check(pu.server_missing_model_features(old_ls, "qwen4exp", "qwen4") == ["pre-tokenizer 'qwen4'"],
          "old libllama missing qwen4 pre-tokenizer -> reported")
    check(pu.server_missing_model_features(old_ls, "futurearch", "qwen4") == ["architecture 'futurearch'", "pre-tokenizer 'qwen4'"],
          "old libllama missing both arch and pretok -> both reported")
    check(pu.server_missing_model_features(old_ls, "qwen4exp", "default") == [],
          "'default' pre-tokenizer ignored -> supported ([])")
    check(pu.server_missing_model_features(new_ls, "qwen4exp", "qwen4") == [],
          "new libllama with qwen4exp + qwen4 -> supported ([])")
    check(pu.server_missing_model_features(pack_ls, "qwen4exp", "qwen4") is None,
          "binary without llama anchor -> None (no false positive)")

    original = open(old_lib, "rb").read()
    with open(old_lib, "wb") as f:
        f.write(original.ljust(256 * 1024 - 2, b"\0") + b"qwen4\0")
    check(pu.server_missing_model_features(old_ls, "qwen4exp", "qwen4") == [],
          "a library-only upgrade invalidates the result and a marker may cross a read boundary")
    open(old_lib, "wb").write(original)

    # 4. model_compat_stage auto-switch (auto-found old PATH server -> switches to compatible candidate)
    gguf = os.path.join(td, "qwen4-test.gguf")
    write_minimal_gguf(gguf, {"general.architecture": "qwen4exp", "tokenizer.ggml.pre": "qwen4"})

    notes = []
    orig_say, orig_cands, orig_apis, orig_ls_api, orig_ls_build = (
        mc.say, mc.llama_candidates, mc.shipped_apis, mc.ls_api, mc.ls_build
    )
    orig_LS = dict(mc._LS)
    try:
        mc.say = lambda msg, err=False: notes.append((err, msg))
        mc.llama_candidates = lambda: [old_ls, new_ls]
        mc.shipped_apis = lambda: {"4"}
        mc.ls_api = lambda p: "4"
        mc.ls_build = lambda p, **kw: 13565 if p == new_ls else None
        mc._LS.clear()
        mc._LS.update({"path": old_ls, "source": "PATH", "done": True})

        a = types.SimpleNamespace(llama_server=old_ls)
        picked = mc.model_compat_stage(a, old_ls, gguf, argv=[gguf])
        check(picked == new_ls and a.llama_server == new_ls,
              f"model_compat_stage: auto-found old server switches to compatible candidate ({picked})")
        check(any("pre-tokenizer 'qwen4'" in m and new_ls in m for _, m in notes),
              f"model_compat_stage: explains the switch ({notes})")

        # Explicit --llama-server is NOT overridden, prints WARNING to stderr
        notes.clear()
        a2 = types.SimpleNamespace(llama_server=old_ls)
        picked2 = mc.model_compat_stage(a2, old_ls, gguf, argv=[gguf, "--llama-server", old_ls])
        check(picked2 == old_ls and a2.llama_server == old_ls,
              "model_compat_stage: explicit --llama-server is respected (not overridden)")
        check(any(err and "WARNING:" in m and "pre-tokenizer 'qwen4'" in m for err, m in notes),
              f"model_compat_stage: explicit old server emits stderr WARNING ({notes})")

        # Auto-found old server with NO compatible candidate -> keeps old_ls, emits WARNING
        notes.clear()
        mc.llama_candidates = lambda: [old_ls]
        a3 = types.SimpleNamespace(llama_server=old_ls)
        picked3 = mc.model_compat_stage(a3, old_ls, gguf, argv=[gguf])
        check(picked3 == old_ls and any(err and "WARNING:" in m for err, m in notes),
              "model_compat_stage: no compatible candidate emits stderr WARNING")
    finally:
        mc.say, mc.llama_candidates, mc.shipped_apis, mc.ls_api, mc.ls_build = (
            orig_say, orig_cands, orig_apis, orig_ls_api, orig_ls_build
        )
        mc._LS.clear()
        mc._LS.update(orig_LS)

print("FAILED: " + "; ".join(fails) if fails else "probe_util_test: all passed")
sys.exit(1 if fails else 0)
# ==== end: probe_util_test ====
# ==== case: update_check_test ====
#!/usr/bin/env python3
"""`njae update --check` (AUD-092): the fetch and parse of GitHub's release lists, on FAKE JSON (urllib's urlopen is replaced; no network).
update_advice's pure wording is covered elsewhere; this drives update_cmd end to end: request headers, pre-releases taken, drafts skipped, llama.cpp's
non-bNNNN tags skipped, an offline / garbled / rate-limited answer degrading to a message, and nothing written or downloaded."""
import contextlib, io, json, os, sys, tempfile, urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="update-test-")
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

class Resp:
    def __init__(self, body): self.body = body if isinstance(body, bytes) else json.dumps(body).encode()
    def read(self): return self.body
    def __enter__(self): return self
    def __exit__(self, *a): return False

def run(mine, repo, llama, ls_b=None):
    """repo / llama: JSON to answer with, or an Exception to raise, or bytes. Returns (output, requests)."""
    seen = []
    def urlopen(req, timeout=None):
        seen.append((req.full_url, dict(req.header_items()), timeout))
        ans = llama if "llama.cpp" in req.full_url else repo
        if isinstance(ans, Exception):
            raise ans
        return Resp(ans)
    old = (mc.urllib.request.urlopen, mc.VERSION, mc.ls_build, mc.say)
    out = []
    mc.urllib.request.urlopen, mc.VERSION = urlopen, mine
    mc.ls_build = lambda p, **kw: ls_b
    mc.say = lambda m="": out.append(str(m))
    try:
        rc = mc.update_cmd(["--check", "--llama-server", sys.executable])       # an existing executable: shutil.which finds it
    finally:
        mc.urllib.request.urlopen, mc.VERSION, mc.ls_build, mc.say = old
    return rc, "\n".join(out), seen

REL = [{"tag_name": "v0.9.9-draft", "draft": True}, {"tag_name": "v0.4.0-beta", "draft": False, "prerelease": True}, {"tag_name": "v0.3.5"}]
LL = [{"tag_name": "v0.1.0"}, {"tag_name": "b12100"}, {"tag_name": "b12000"}]

rc, out, seen = run("0.3.5", REL, LL, ls_b=11966)
check(rc == 0 and "njae 0.4.0-beta is out (you have 0.3.5)" in out, "a newer pre-release is reported, the newer DRAFT is skipped")
check("your llama-server is build 11966, the newest release is b12100 (134 builds newer" in out, "llama.cpp: the first bNNNN tag is used, the old v0.1.0 tag is skipped; builds behind counted")
check("nothing was downloaded or installed" in out, "ends by saying nothing was downloaded")
urls = [s[0] for s in seen]
check(len(seen) == 2 and urls[0] == mc.REPO_API and urls[1] == mc.LLAMA_API, "exactly two requests: the njae list and the llama.cpp list")
h = {k.lower(): v for k, v in seen[0][1].items()}
check(h.get("accept") == "application/vnd.github+json" and h.get("user-agent", "").startswith("moe-cache/") and "authorization" not in h and seen[0][2] == 10,
      "request: GitHub accept header, njae user agent, no credentials, 10 s timeout")

rc, out, seen = run("0.3.5", [{"tag_name": "v0.3.5"}], [{"tag_name": "b11966"}], ls_b=11966)
check("njae 0.3.5 is the newest release" in out and "(up to date)" in out, "equal versions: newest release / up to date")

rc, out, seen = run("0.5.0", [{"tag_name": "v0.3.5"}], [{"tag_name": "b11966"}], ls_b=None)
check("is newer than the newest release (0.3.5): a development copy" in out and "llama.cpp" not in out, "a newer local version: development copy; no llama-server found: no llama line")

rc, out, seen = run("0.3.5", urllib.error.URLError("offline"), OSError("offline"), ls_b=11966)
check(rc == 0 and "could not read the newest release (offline?)" in out and "newest release could not be read" in out, "offline: both lines degrade to a message, exit 0")

err403 = urllib.error.HTTPError(mc.REPO_API, 403, "rate limit exceeded", {}, None)
rc, out, seen = run("0.3.5", err403, [{"tag_name": "b11966"}], ls_b=11966)
check(rc == 0 and "could not read the newest release" in out and "(up to date)" in out, "GitHub rate limit (403) on one list does not hide the other")

rc, out, seen = run("0.3.5", b"<html>not json</html>", b'{"message": "x"}', ls_b=11966)
check(rc == 0 and "could not read the newest release" in out, "garbled / unexpected JSON: a message, no traceback")

rc, out, seen = run("0.3.5", {"tag_name": "v0.3.6"}, [{"tag_name": "b11966"}], ls_b=11966)
check("njae 0.3.6 is out" in out, "a single release object (not a list) is read too")

rc, out, seen = run("0.3.5", [], [], ls_b=11966)
check(rc == 0 and "could not read the newest release" in out, "empty release lists: a message")

print("update_check_test: " + ("PASS" if not fails else "FAILED: " + "; ".join(fails)))
sys.exit(1 if fails else 0)
# ==== end: update_check_test ====
# ==== case: wintool_test ====
"""AUD-034: Windows helper programs are started by their System32 path, never by a bare name (the current folder is searched first)."""
import glob, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0
# the files we know run powershell / tasklist / taskkill from a list; moe_cache_record.py and moe_cache_check.py are owned by other changes and listed apart
BARE = re.compile(r'\[\s*"(powershell|tasklist|taskkill)"\s*,')
for f in sorted(glob.glob(os.path.join(ROOT, "bin", "*.py")) + glob.glob(os.path.join(ROOT, "planner", "*.py"))):
    for n, line in enumerate(open(f, encoding="utf-8"), 1):
        if BARE.search(line) and "moe_cache_record" not in f and "mcmod_record_" not in f:      # CLEANUP-1709: the record tool's include files share its exemption
            print("FAIL bare Windows tool in %s:%d: %s" % (os.path.relpath(f, ROOT), n, line.strip())); fails += 1
sys.path.insert(0, os.path.join(ROOT, "bin")); sys.path.insert(0, os.path.join(ROOT, "planner"))
import gguf_plan
os.environ["SystemRoot"] = os.path.join(ROOT, "nonexistent")
if gguf_plan._win_ps() != "powershell":        # no such file: falls back to the bare name instead of failing
    print("FAIL _win_ps without the file"); fails += 1
print("wintool_test:", "FAIL" if fails else "ok"); sys.exit(1 if fails else 0)
# ==== end: wintool_test ====
# ==== case: download_test ====
#!/usr/bin/env python3
"""Model downloads in the control page (GUI-008, bin/moe_cache_download.py) and the MTP label (GUI-011), without a model: a local fake HTTP
server plays Hugging Face and serves small files (a few hundred KB). Nothing real is ever fetched.
   python3 tests/download_test.py"""
import hashlib, http.server, json, os, shutil, struct, sys, tempfile, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-dl-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["XDG_CONFIG_HOME"] = os.path.join(TMP, "config")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_ui as ui  # noqa: E402
import moe_cache_download as dl  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# ---- the fake Hugging Face ----
DATA = {"fake/repo/resolve/rev1/sub/A.gguf": os.urandom(700_000), "fake/repo/resolve/rev1/B.gguf": os.urandom(300_000)}
MODE = {"cut_first": False, "ignore_range": False, "status": None, "slow": 0.0, "content_range": "ok"}      # content_range: ok | missing | wrong
LOG = []

class Fake(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        body = DATA.get(self.path.lstrip("/"))
        LOG.append((self.path, self.headers.get("Range")))
        if MODE["status"]:
            self.send_response(MODE["status"]); self.send_header("Content-Length", "0"); self.end_headers(); return
        if body is None:
            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
        start, code = 0, 200
        rg = self.headers.get("Range")
        if rg and not MODE["ignore_range"]:
            start, code = int(rg.split("=")[1].rstrip("-")), 206
        chunk = body[start:]
        self.send_response(code)
        self.send_header("Content-Length", str(len(chunk)))
        if code == 206 and MODE["content_range"] == "ok":
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        elif code == 206 and MODE["content_range"] == "wrong":
            self.send_header("Content-Range", f"bytes 0-{len(body) - 1}/{len(body)}")             # a proxy answering from 0
        self.end_headers()
        if MODE["cut_first"] and start == 0:
            MODE["cut_first"] = False
            self.wfile.write(chunk[:200_000]); self.wfile.flush(); self.close_connection = True; return      # the connection drops half way
        for i in range(0, len(chunk), 50_000):
            try:
                self.wfile.write(chunk[i:i + 50_000]); self.wfile.flush()
            except OSError:
                return
            if MODE["slow"]:
                time.sleep(MODE["slow"])

fake = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
fake.daemon_threads = True
threading.Thread(target=fake.serve_forever, daemon=True).start()
dl.BASE = f"http://127.0.0.1:{fake.server_address[1]}"
dl.BACKOFF = 0.1
dl.SPARE = 1000                  # the real spare is 2 GB; the temp disk is not asked for that much

def sha(b): return hashlib.sha256(b).hexdigest()
A, B = DATA["fake/repo/resolve/rev1/sub/A.gguf"], DATA["fake/repo/resolve/rev1/B.gguf"]
ENTRY = {"name": "Fake model", "license": "mit", "mtp": "in-file", "hf": {"repo": "fake/repo", "revision": "rev1"},
         "files": [{"name": "A.gguf", "path": "sub/A.gguf", "bytes": len(A), "sha256": sha(A)}, {"name": "B.gguf", "path": "B.gguf", "bytes": len(B), "sha256": sha(B)}]}
BAD = json.loads(json.dumps(ENTRY)); BAD["files"][1]["sha256"] = "0" * 64
_real = dict(dl.catalogue())
dl.catalogue = lambda: dict(_real, fake=ENTRY, badsum=BAD)
ui.picker.CAT = dict(ui.picker.CAT, fake=ENTRY, badsum=BAD)       # verify_download only reads files= here, but keep the lookups honest

def wait(d, states=("done", "failed", "cancelled"), t=30):
    end = time.time() + t
    while time.time() < end:
        s = d.status()
        if s["status"] in states:
            return s
        time.sleep(0.05)
    return d.status()

def fresh(name):
    p = os.path.join(TMP, name); shutil.rmtree(p, ignore_errors=True); os.makedirs(p); return p

# ---- module: state, confirm rule, disk check ----
f1 = fresh("m1")
st = dl.state_of(ENTRY, f1)
check(st["bytes"] == 1_000_000 and st["missing"] == 1_000_000 and not st["complete"], "state: nothing here, 1,000,000 bytes to fetch")
d = dl.Downloads()
for bad, what in (([], "no file ticked"), (["B.gguf"], "only one of two files ticked"), (["B.gguf", "sub/A.gguf", "x"], "a file the page did not show")):
    try:
        d.start("fake", f1, bad); check(False, "owner OK: refused when " + what)
    except ValueError as e:
        check("not the files still to fetch" in str(e), "owner OK: refused when " + what)
try:
    d.start("nope", f1, []); check(False, "unknown model refused")
except ValueError as e:
    check("unknown model" in str(e), "unknown model refused")
real_free = dl.free_disk
dl.free_disk = lambda folder: 500_000
try:
    d.start("fake", f1, ["sub/A.gguf", "B.gguf"]); check(False, "disk check refuses")
except ValueError as e:
    check("not enough free disk" in str(e) and "500.0 KB" not in str(e) and "free disk" in str(e) and not LOG, f"disk check: refused before any request ({e})")
dl.free_disk = real_free
check(not os.listdir(f1), "nothing was written by a refused start")
for evil in ("../x.gguf", "/etc/x", "a/../../x", "C:/x"):
    try:
        dl.safe_rel(evil); check(False, "path refused: " + evil)
    except ValueError:
        check(True, "path refused: " + evil)

# ---- a clean download, with sha256 ----
d.start("fake", f1, ["sub/A.gguf", "B.gguf"])
s = wait(d)
check(s["status"] == "done" and s["done"] == 1_000_000 and "2 file(s) checked" in s["message"], f"download: done, both files checked ({s['status']}: {s['message']})")
check(open(os.path.join(f1, "sub", "A.gguf"), "rb").read() == A and open(os.path.join(f1, "B.gguf"), "rb").read() == B, "download: the files are byte-identical")
check(not [x for r, _, fs in os.walk(f1) for x in fs if x.endswith(".part")], "download: no .part left")
check(dl.state_of(ENTRY, f1)["complete"], "state: complete afterwards")
try:
    d.start("fake", f1, []); check(False, "nothing to fetch refused")
except ValueError as e:
    check("already here" in str(e), "a second start for a complete model is refused")

prior = fresh("wrong-prefix")
os.makedirs(os.path.join(prior, "sub"))
first = os.path.join(prior, "sub", "A.gguf")
open(first, "wb").write(b"x" * len(A))
d.start("fake", prior, ["B.gguf"])
bad = wait(d)
check(bad["status"] == "failed" and "sha256" in bad["message"] and open(first, "rb").read() == b"x" * len(A),
      "a wrong existing shard blocks completion without overwriting it")

# ---- resume after cancel ----
f2 = fresh("m2"); LOG.clear(); MODE["slow"] = 0.1
d = dl.Downloads()
d.start("fake", f2, ["sub/A.gguf", "B.gguf"])
end = time.time() + 20
while time.time() < end and d.status()["done"] < 100_000:
    time.sleep(0.02)
d.cancel()
s = wait(d)
check(s["status"] == "cancelled", f"cancel: status cancelled ({s['status']})")
part = os.path.getsize(os.path.join(f2, "sub", "A.gguf.part"))
check(0 < part < len(A), f"cancel: the part is kept ({part} bytes)")
check(dl.state_of(ENTRY, f2)["have"] == part, "state: the partial bytes count as already here")
MODE["slow"] = 0; LOG.clear()
d.start("fake", f2, ["sub/A.gguf", "B.gguf"])
s = wait(d)
check(s["status"] == "done", f"resume: finished and verified ({s['status']}: {s['message']})")
check(LOG[0][1] == f"bytes={part}-", f"resume: the request asked for bytes={part}- ({LOG[0]})")
a_reqs = [r for p_, r in LOG if p_.endswith("A.gguf")]
check(a_reqs == [f"bytes={part}-"], f"resume: exactly one request for A.gguf, and it was ranged ({a_reqs})")
check(open(os.path.join(f2, "sub", "A.gguf"), "rb").read() == A, "resume: the joined file is byte-identical")

# ---- lost connection: retried from the bytes on disk ----
f3 = fresh("m3"); LOG.clear(); MODE["cut_first"] = True
d = dl.Downloads(); d.start("fake", f3, ["sub/A.gguf", "B.gguf"]); s = wait(d)
check(s["status"] == "done" and any(r == "bytes=200000-" for _, r in LOG), f"connection cut at 200,000 bytes: retried with Range and finished ({s['status']}, {[r for _, r in LOG][:3]})")

# ---- a server that ignores Range: the file starts again, result still right ----
f4 = fresh("m4"); os.makedirs(os.path.join(f4, "sub")); open(os.path.join(f4, "sub", "A.gguf.part"), "wb").write(A[:1000]); MODE["ignore_range"] = True
d = dl.Downloads(); d.start("fake", f4, ["sub/A.gguf", "B.gguf"]); s = wait(d); MODE["ignore_range"] = False
check(s["status"] == "done" and open(os.path.join(f4, "sub", "A.gguf"), "rb").read() == A, f"no Range support: restarts that file, right bytes ({s['status']})")

# ---- a 206 that does not confirm where it starts: never appended, the file restarts from 0 ----
for cr, what in (("missing", "no Content-Range"), ("wrong", "a Content-Range starting at 0, not at the resume point")):
    fx = fresh("m4" + cr); os.makedirs(os.path.join(fx, "sub")); open(os.path.join(fx, "sub", "A.gguf.part"), "wb").write(A[:1000])
    MODE["content_range"] = cr; LOG.clear()
    d = dl.Downloads(); d.start("fake", fx, ["sub/A.gguf", "B.gguf"]); s = wait(d); MODE["content_range"] = "ok"
    a_reqs = [r for p_, r in LOG if p_.endswith("A.gguf")]
    check(a_reqs == ["bytes=1000-", None], f"206 with {what}: the ranged request is followed by a restart from 0 ({a_reqs})")
    check(s["status"] == "done" and open(os.path.join(fx, "sub", "A.gguf"), "rb").read() == A, f"206 with {what}: done, file byte-identical ({s['status']}: {s['message'][:60]})")

# ---- wrong checksum: failed, bad file set aside ----
f5 = fresh("m5"); d = dl.Downloads(); d.start("badsum", f5, ["sub/A.gguf", "B.gguf"]); s = wait(d)
check(s["status"] == "failed" and "sha256" in s["message"] and "B.gguf" in s["message"], f"sha256 mismatch: failed with a plain sentence ({s['message'][:90]})")
check(os.path.isfile(os.path.join(f5, "B.gguf.bad")) and not os.path.exists(os.path.join(f5, "B.gguf")) and os.path.isfile(os.path.join(f5, "sub", "A.gguf")),
      "sha256 mismatch: the bad file is kept as .bad, the good one stays")

# ---- server errors ----
f6 = fresh("m6"); MODE["status"] = 404
d = dl.Downloads(); d.start("fake", f6, ["sub/A.gguf", "B.gguf"]); s = wait(d); MODE["status"] = None
check(s["status"] == "failed" and "404" in s["message"], f"HTTP 404: failed at once ({s['message'][:70]})")
f7 = fresh("m7"); MODE["status"] = 503; dl.RETRIES = 2
d = dl.Downloads(); d.start("fake", f7, ["sub/A.gguf", "B.gguf"]); s = wait(d); MODE["status"] = None; dl.RETRIES = 5
check(s["status"] == "failed" and "kept failing" in s["message"], f"HTTP 503: retried, then failed with advice ({s['message'][:70]})")

# ---- one at a time ----
f8 = fresh("m8"); MODE["slow"] = 0.05
d = dl.Downloads(); d.start("fake", f8, ["sub/A.gguf", "B.gguf"])
try:
    d.start("fake", fresh("m8b"), ["sub/A.gguf", "B.gguf"]); check(False, "second download refused")
except ValueError as e:
    check("already running" in str(e), "a second download while one runs is refused")
d.cancel(); wait(d); MODE["slow"] = 0

# ---- through the page's server ----
folder = fresh("folder")
ui.default_folders = lambda: [folder]
ui.ollama_roots = lambda: []
TOKEN = "dl-token"
srv = ui.make_server(0, "llama-server", token=TOKEN)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"
def req(path, body=None, token=TOKEN):
    h = {"X-MoeCache-Token": token} if token else {}
    if body is not None:
        h["Content-Type"] = "application/json"
    r = urllib.request.Request(base + path, json.dumps(body).encode() if body is not None else None, h)
    try:
        with urllib.request.urlopen(r, timeout=30) as x:
            return x.status, json.loads(x.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")
check(req("/api/downloads", token=None)[0] == 403 and req("/api/download/start", {}, token=None)[0] == 403, "page: downloads need the page token")
st, j = req("/api/downloads")
fk = next((m for m in j["models"] if m["id"] == "fake"), None)
check(st == 200 and fk and fk["missing"] == 1_000_000 and fk["fits_disk"] and fk["free"] > 0 and fk["folder"] == os.path.abspath(folder) and fk["has_checksums"],
      "page: /api/downloads lists size, bytes missing, free disk, folder, checksums")
check(len(j["models"]) >= 9 and any(m["id"] == "bolt" for m in j["models"]), "page: the real catalogue entries are listed too (not fetched)")
check(req("/api/download/start", {"id": "fake", "files": ["B.gguf"]})[0] == 400, "page: start without every file ticked: 400")
check(req("/api/download/start", {"id": "fake", "folder": "/etc", "files": ["sub/A.gguf", "B.gguf"]})[0] == 400, "page: a folder that is not a model folder: 400")
check(req("/api/download/cancel", {})[0] == 400, "page: cancel with nothing running: 400")
MODE["slow"] = 0.1
st, j = req("/api/download/start", {"id": "fake", "files": ["sub/A.gguf", "B.gguf"]})
check(st == 200 and j["running"], "page: start with every file ticked: running")
time.sleep(0.5)
st, j = req("/api/download")
check(st == 200 and 0 < j["done"] < j["total"] == 1_000_000 and j["status"] == "downloading", f"page: progress while running ({j['done']} of {j['total']})")
for _ in range(200):
    st, j = req("/api/download")
    if not j["running"]:
        break
    time.sleep(0.1)
check(j["status"] == "done", f"page: finished ({j['status']}: {j.get('message')})")
check(os.path.isfile(os.path.join(folder, "B.gguf")), "page: the file is in the model folder")
MODE["slow"] = 0

# ---- MTP label (GUI-011) ----
def gguf(path, names, kv=()):
    """A tiny GGUF: header, string metadata, and tensor names (no tensor data)."""
    b = b"GGUF" + struct.pack("<IQQ", 3, len(names), len(kv))
    for k, v in kv:
        b += struct.pack("<Q", len(k)) + k.encode() + (struct.pack("<IQ", 8, len(v)) + v.encode() if isinstance(v, str) else struct.pack("<II", 4, v))
    for n in names:
        b += struct.pack("<Q", len(n)) + n.encode() + struct.pack("<I", 1) + struct.pack("<Q", 8) + struct.pack("<IQ", 0, 0)
    open(path, "wb").write(b + b"\0" * 64)
mt = fresh("mtp")
gguf(os.path.join(mt, "With-Head-Q4.gguf"), ["blk.0.attn_q.weight", "blk.1.attn_q.weight", "blk.2.nextn.eh_proj.weight"], [("x.nextn_predict_layers", 1)])
gguf(os.path.join(mt, "Plain-Q4.gguf"), ["blk.0.attn_q.weight", "blk.1.attn_q.weight"])
_x = [("general.architecture", "x"), ("x.embedding_length", 8)]
os.makedirs(os.path.join(mt, "other")); gguf(os.path.join(mt, "other", "Beside-Q4.gguf"), ["blk.0.attn_q.weight"], _x); gguf(os.path.join(mt, "other", "mtp-Beside.gguf"), ["blk.1.nextn.eh_proj.weight"], _x)
os.makedirs(os.path.join(mt, "odd")); gguf(os.path.join(mt, "odd", "Odd-Q4.gguf"), ["blk.0.attn_q.weight"], _x)
gguf(os.path.join(mt, "odd", "mtp-Odd.gguf"), ["blk.1.nextn.eh_proj.weight"], [("general.architecture", "x"), ("x.embedding_length", 16)])      # same name, another width
ms = {m["name"]: m for m in ui.find_models([mt])}
check(ms["With-Head-Q4"]["mtp"] and ms["With-Head-Q4"]["mtp"]["head"] == 1 and ms["With-Head-Q4"]["mtp"]["declared"] == 1, f"MTP: a head inside the file is found ({ms['With-Head-Q4']['mtp']})")
check(ms["Plain-Q4"]["mtp"] and ms["Plain-Q4"]["mtp"]["head"] == 0 and ms["Plain-Q4"]["mtp"]["beside"] is None, "MTP: a plain model has none")
check(ms["Odd-Q4"]["mtp"]["beside"] is None, "MTP: a head file that does not fit the model is not reported")
check(ms["Beside-Q4"]["mtp"]["head"] == 0 and ms["Beside-Q4"]["mtp"]["beside"] == "mtp-Beside.gguf" and "mtp-Beside" not in ms, "MTP: a separate mtp-*.gguf beside is reported, and is not listed as a model")

_b, _has = os.path.join(mt, "other", "Beside-Q4.gguf"), ui.server_has_mtp
ui.server_has_mtp = lambda ls: True
_on, _ag, _odd = ui.mtp_reason(_b, True, False, "ls"), ui.mtp_reason(_b, None, True, "ls"), ui.mtp_reason(os.path.join(mt, "odd", "Odd-Q4.gguf"), True, False, "ls")
ui.server_has_mtp = _has
check(_on and _on.startswith("MTP on") and "separate file mtp-Beside.gguf, loaded with -md" in _on, f"MTP: the page's plan line with MTP on takes the separate head, as the launcher does ({_on})")
check(_ag and _ag.startswith("MTP off") and "--mtp uses it" in _ag, f"MTP: the page's agent line says the separate head is there ({_ag})")
check(_odd and "Start would stop" in _odd, f"MTP: a head of another width is not taken by the page either ({_odd})")

page = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check("MTP head: off by default" in page, "MTP: the page labels a held-back head")
check("function mtpChip" in page and "mtpChip(m.mtp)" in page and "MTP head" in page and "separate MTP head: off by default" in page, "MTP: the page labels the models in its list")

shutil.rmtree(TMP, ignore_errors=True)
print("\nFAILED: " + "; ".join(fails) if fails else "\nall download tests passed")
sys.exit(1 if fails else 0)
# ==== end: download_test ====
# ==== case: lazy_table_test ====
#!/usr/bin/env python3
"""LAUNCHER-1010: a big sparse embedding table (Flash-Next's 28.8 GB per_layer_token_embd n-gram table) is never read into RAM at start. Model-free.
   python3 tests/lazy_table_test.py
llama.cpp b13565 reads such a table lazily (above 4 GiB in --lazy-mode auto) and leaves it out of its whole-file prefetch, with or without patch 0097
(src/llama-mmap.cpp: WILLNEED / PrefetchVirtualMemory cover only the other ranges, no MAP_POPULATE). Lazy reads are off only with --lazy-mode off, or with a
load that has no mmap (none, mlock, auto) when the GPU is integrated (no mmap support). The launcher keeps mmap where its own rule would pick none there, and
says so; a user's choice is kept with a note. Pure rules + the launcher path on fake machines (sparse GGUF headers, nothing downloaded)."""
import os, struct, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests"))
import launch_plan_test as lp         # noqa: E402
import moe_cache as mc                # noqa: E402
import sparsefile                     # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

T = 28_800_138_240          # Flash-Next Q2_0 shard 2: per_layer_token_embd.weight, IQ4_NL [160, 320001536]

# --- the pure rule ---
check(mc.lazy_table_plan(0, "none", True, True, None) == (None, None), "no table: nothing to do, no line")
new, line = mc.lazy_table_plan(T, "mmap", False, True, None)
check(new is None and "stays in the file" in line and "28.8 GB" in line, "mmap (the launcher's default): lazy, one line naming the size")
new, line = mc.lazy_table_plan(T, "none", True, False, None)
check(new is None and "stays in the file" in line, "--load-mode none on a discrete GPU: llama.cpp still maps the table lazily, nothing changed")
new, line = mc.lazy_table_plan(T, "none", True, True, None)
check(new == "mmap" and "kept" in line, "the launcher's own none on an integrated GPU: back to mmap, and it says why")
new, line = mc.lazy_table_plan(T, "none", False, True, None)
check(new is None and line.startswith("njae: note:") and "read into RAM" in line, "your own --load-mode none on an integrated GPU: kept, with a note")
new, line = mc.lazy_table_plan(T, "auto", False, True, None)
check(new is None and "read into RAM" in line, "--load-mode auto on an integrated GPU (llama.cpp drops mmap there): a note")
new, line = mc.lazy_table_plan(T, "mmap", False, False, "off")
check(new is None and "--lazy-mode off" in line, "your --lazy-mode off: a note that the table is read into RAM")

# --- the header reader and the launcher path ---
with tempfile.TemporaryDirectory() as tmp:
    d = os.path.join(tmp, "m"); os.makedirs(d)
    a1 = os.path.join(d, "fn-00001-of-00002.gguf")
    lp.make_synthetic_model(a1)
    # shard 2: only the table (F32 [160, rows] so the size is exact from the header: 160 * rows * 4 bytes)
    rows = 45_000_000                               # 160 * 45e6 * 4 = 28.8 GB
    def string(x):
        b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [("general.architecture", 8, string("qwen35moe"))]
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv))
    for k, t, v in kv:
        head += string(k) + struct.pack("<I", t) + v
    head += string("per_layer_token_embd.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 160, rows) + struct.pack("<IQ", 0, 0)
    head += b"\0" * ((-len(head)) % 32)
    a2 = os.path.join(d, "fn-00002-of-00002.gguf")
    with open(a2, "wb") as f:
        f.write(head); sparsefile.truncate(f, len(head) + 160 * rows * 4)
    got = mc.lazy_table_bytes(a1)
    check(got == 160 * rows * 4, f"lazy_table_bytes reads the table from the other shard ({got} bytes)")
    plain = os.path.join(tmp, "plain.gguf"); lp.make_synthetic_model(plain)
    check(mc.lazy_table_bytes(plain) == 0, "a model with no table: 0")

    r = lp.run_case("linux", ["--ram", "24"], [], a1, tmp)
    check("per-layer embedding table stays in the file" in r["stdout"], "launcher, split model with the table: the start line says the table stays in the file")
    check(" --lazy-mode" not in r["stdout"], "the launcher passes no --lazy-mode of its own (llama.cpp's auto is the lazy one)")
    r = lp.run_case("linux", ["--ram", "24"], [], plain, tmp)
    check("per-layer embedding table" not in r["stdout"], "a model with no table: no line (the goldens are unchanged)")

    # the launcher path on an integrated GPU, and the user's own none
    said = []
    real_say = mc.say
    mc.say = lambda m, err=False: said.append(m)
    try:
        class M:
            def __init__(self, listing): self.listing = listing
            def list_devices(self, ls): return self.listing
        igpu = "Available devices:\n  Vulkan0: AMD Radeon(TM) 8060S Graphics (RADV STRIX_HALO) (98304 MiB, 96000 MiB free)\n"
        card = "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (RADV GFX1201) (16304 MiB, 15000 MiB free)\n"
        cmd = ["llama-server", "-m", a1, "--load-mode", "none"]
        mc.lazy_table_stage(cmd, [], a1, M(igpu), "llama-server", by_rule=True)
        check(cmd[cmd.index("--load-mode") + 1] == "mmap" and any("kept" in s for s in said), "the launcher's none on an integrated GPU (Strix Halo): mmap again, one line")
        said.clear(); cmd = ["llama-server", "-m", a1, "--load-mode", "none"]
        mc.lazy_table_stage(cmd, [], a1, M(card), "llama-server", by_rule=True)
        check(cmd[cmd.index("--load-mode") + 1] == "none", "the launcher's none on a discrete card: unchanged (the table is lazy there anyway)")
        said.clear(); cmd = ["llama-server", "-m", a1, "--load-mode", "mmap"]
        mc.lazy_table_stage(cmd, ["--load-mode", "none"], a1, M(igpu), "llama-server", by_rule=False)
        check(cmd[cmd.index("--load-mode") + 1] == "mmap" and any(s.startswith("njae: note:") for s in said), "your -- --load-mode none on an integrated GPU: yours stays (it comes last), a note")
    finally:
        mc.say = real_say

print("FAILED: " + "; ".join(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
# ==== end: lazy_table_test ====
# ==== case: ls_version_cache_test ====
#!/usr/bin/env python3
"""LAUNCHER-1752: `llama-server --version` is kept on disk per (path, size, mtime_ns) (bin/moe_cache.py ls_version_text), so a launch does not spawn
llama-server for it when the binary has not changed. Checks: the second ask reads the file (no spawn); a changed binary (size or mtime) is asked
again; a failed or empty run is not kept; NJAE_LS_VERSION_CACHE=0 always asks; a broken cache file is ignored; ls_build gives the same answer
from the cache as from the spawn. No llama-server needed.   python3 tests/ls_version_cache_test.py"""
import os, sys, tempfile, types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402

fails = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


VER = "version: 1.1.0-dev (build 13565, commit 223a76a1f)\nbuilt with cc\n"
calls = []
state = {"rc": 0, "out": VER}


def fake_run(cmd, *a, **k):
    calls.append(list(cmd))
    return types.SimpleNamespace(returncode=state["rc"], stdout=state["out"], stderr="")


real_run, real_cache = mc.subprocess.run, mc.CACHE_DIR
saved_env = os.environ.get("MOE_CACHE_LS_VERSION_CACHE")
os.environ.pop("MOE_CACHE_LS_VERSION_CACHE", None)
with tempfile.TemporaryDirectory() as d:
    mc.CACHE_DIR = os.path.join(d, "cache")
    mc.subprocess.run = fake_run
    ls = os.path.join(d, "llama-server")
    open(ls, "w").write("x")
    try:
        t1 = mc.ls_version_text(ls)
        t2 = mc.ls_version_text(ls)
        check(t1 == VER and t2 == VER and len(calls) == 1, f"the second ask reads the cache file (spawns: {len(calls)})")
        b_cached = mc.ls_build(ls)
        os.environ["MOE_CACHE_LS_VERSION_CACHE"] = "0"
        n = len(calls)
        b_spawn = mc.ls_build(ls)
        check(len(calls) == n + 1 and b_cached == b_spawn == 13565, f"ls_build from the cache = from a spawn ({b_cached} / {b_spawn})")
        mc.ls_version_text(ls)
        check(len(calls) == n + 2, "NJAE_LS_VERSION_CACHE=0 asks every time")
        del os.environ["MOE_CACHE_LS_VERSION_CACHE"]
        open(ls, "a").write("y")                      # rebuilt: new size
        n = len(calls)
        mc.ls_version_text(ls)
        check(len(calls) == n + 1, "a changed size asks again")
        st = os.stat(ls)
        os.utime(ls, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))      # replaced with the same size: new mtime
        mc.ls_version_text(ls)
        check(len(calls) == n + 2, "a changed mtime asks again")
        st = os.stat(ls)
        open(ls, "a").write("w")                      # critic 76048f4a N1: a bigger file with its old mtime put back is still a new binary
        os.utime(ls, ns=(st.st_atime_ns, st.st_mtime_ns))
        mc.ls_version_text(ls)
        check(len(calls) == n + 3, "a changed size with the same mtime asks again")
        ls2 = os.path.join(d, "llama-server-2")
        open(ls2, "w").write("z")
        state.update(rc=1, out="error: boom\n")
        n = len(calls)
        mc.ls_version_text(ls2)
        mc.ls_version_text(ls2)
        check(len(calls) == n + 2, "a failed run is not kept")
        state.update(rc=0, out="")
        mc.ls_version_text(ls2)
        mc.ls_version_text(ls2)
        check(len(calls) == n + 4, "an empty run is not kept")
        state.update(rc=0, out=VER)
        open(os.path.join(mc.CACHE_DIR, "ls_version_v1.json"), "w").write("{not json")
        n = len(calls)
        t = mc.ls_version_text(ls)
        check(t == VER and len(calls) == n + 1, "a broken cache file is ignored and rewritten")
        check(mc.ls_version_text(ls) == VER and len(calls) == n + 1, "the rewritten file is read")
        for i in range(mc.LS_VERSION_CACHE_MAX + 5):
            p = os.path.join(d, f"ls{i}")
            open(p, "w").write("q")
            mc.ls_version_text(p)
        import json
        check(len(json.load(open(os.path.join(mc.CACHE_DIR, "ls_version_v1.json")))) == mc.LS_VERSION_CACHE_MAX, "the file keeps at most LS_VERSION_CACHE_MAX entries")
        check(not [f for f in os.listdir(mc.CACHE_DIR) if f.endswith(".tmp")], "no temp file left behind")
    finally:
        mc.subprocess.run, mc.CACHE_DIR = real_run, real_cache
        if saved_env is None:
            os.environ.pop("MOE_CACHE_LS_VERSION_CACHE", None)
        else:
            os.environ["MOE_CACHE_LS_VERSION_CACHE"] = saved_env
print(f"{'FAIL' if fails else 'PASS'}: ls_version_cache_test ({len(fails)} failed)")
sys.exit(1 if fails else 0)
# ==== end: ls_version_cache_test ====
# ==== case: llama_path_test ====
#!/usr/bin/env python3
"""GUI-697: the page's "llama.cpp not found" box must not run any file named llama-server. A script, a file outside the usual folders and a
file other users can write to are refused before --version is run. Fake files only.
   python3 tests/llama_path_test.py"""
import os, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_ui as ui  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

home = os.path.realpath(os.path.expanduser("~"))
d = tempfile.mkdtemp(prefix="moe-llpath-", dir=home)
def make(name, data, mode=0o755):
    p = os.path.join(d, name); open(p, "wb").write(data); os.chmod(p, mode); return p

check(ui.llama_path_refusal(make("elf", b"\x7fELF" + b"\0" * 16)) is None, "an ELF program under the home folder is allowed")
check(ui.llama_path_refusal(make("pe.exe", b"MZ" + b"\0" * 16)) is None, "a PE program is allowed")
check("compiled" in (ui.llama_path_refusal(make("script", b"#!/bin/sh\necho llama version\n")) or ""), "a shell script named llama-server is refused")
if os.name == "posix":
    check("write" in (ui.llama_path_refusal(make("wide", b"\x7fELF" + b"\0" * 16, 0o777)) or ""), "a program other users can write to is refused")
    out = tempfile.mkdtemp(prefix="moe-llpath-out-")
    p = os.path.join(out, "llama-server"); open(p, "wb").write(b"\x7fELF" + b"\0" * 16); os.chmod(p, 0o755)
    if not os.path.realpath(out).startswith(home + os.sep):
        # TMPDIR can itself be under the checkout. Give this fixture a separate kit root.
        original = ui.mc.HERE
        ui.mc.HERE = d
        try:
            check("outside" in (ui.llama_path_refusal(p) or ""), "a program outside home, program and kit folders is refused")
        finally:
            ui.mc.HERE = original
    os.remove(p); os.rmdir(out)
check("cannot be read" in (ui.llama_path_refusal(os.path.join(d, "missing")) or ""), "a missing file is refused, not a crash")

for f in os.listdir(d):
    os.remove(os.path.join(d, f))
os.rmdir(d)
print("FAILED: " + "; ".join(fails) if fails else "llama_path_test: all passed")
sys.exit(1 if fails else 0)
# ==== end: llama_path_test ====
# ==== case: linux_bundle_test ====
#!/usr/bin/env python3
"""The Linux tarball's bundled official llama.cpp (tools/bundle_llama_linux.sh, launcher search dirs, install.sh): a fake llama.cpp tarball, no network,
no model, no compiler. Linux only (the bundle script is bash).
   python3 tests/linux_bundle_test.py"""
import functools, hashlib, http.server, io, os, re, shutil, socket, subprocess, sys, tarfile, tempfile, threading, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-linbundle-")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

if not sys.platform.startswith("linux"):
    print("::warning::linux bundle test SKIPPED (Linux only): nothing was checked"); sys.exit(0)

# ---- a fake "official" tarball: llama-b99999/ with llama-server, a versioned library and its symlinks, no licence (the script fetches / copies it) ----
def make_tgz(path, with_server=True):
    with tarfile.open(path, "w:gz") as t:
        def add(name, data=b"", mode=0o644, link=None):
            ti = tarfile.TarInfo(name)
            if link:
                ti.type, ti.linkname = tarfile.SYMTYPE, link
                t.addfile(ti)
            else:
                ti.size, ti.mode = len(data), mode
                t.addfile(ti, io.BytesIO(data))
        if with_server:
            add("llama-b99999/llama-server", b"#!/bin/sh\necho 'version: 99999 (abc1234)'\n", 0o755)
        add("llama-b99999/libggml-base.so.0.28.0", b"\0ggml\0")
        add("llama-b99999/libggml-base.so.0", link="libggml-base.so.0.28.0")
        add("llama-b99999/libggml-base.so", link="libggml-base.so.0")
        add("llama-b99999/libggml-cpu-x64.so", b"\0cpu\0")
cache = os.path.join(TMP, "cache"); os.makedirs(cache)
asset = "llama-b99999-bin-ubuntu-vulkan-x64.tar.gz"
tgz = os.path.join(cache, asset); make_tgz(tgz)
sha = hashlib.sha256(open(tgz, "rb").read()).hexdigest()
script = os.path.join(HERE, "tools", "bundle_llama_linux.sh")
lic = os.path.join(HERE, "LICENSE")
# offline (TOOLS-1653): downloads go to a loopback port nothing listens on, so the wrong-sha case fails at once instead of fetching from GitHub (it hit the 120 s timeout on CI)
_s = socket.socket(); _s.bind(("127.0.0.1", 0)); CLOSED = _s.getsockname()[1]; _s.close()
# a proxy from the caller's environment would get the loopback request (critic 13627834 #3): the proxy variables are dropped and loopback is never proxied
env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")}
env.update(LLAMA_LICENSE_FILE=lic, CI_FETCH_TRIES="1", CI_FETCH_WAIT="0", LLAMA_RELEASE_BASE=f"http://127.0.0.1:{CLOSED}/releases", NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")

def run(dest, tag, name, digest, cache_dir=cache):
    return subprocess.run(["bash", script, dest, tag, name, digest, cache_dir], capture_output=True, text=True, env=env, timeout=120)

dest = os.path.join(TMP, "dest-ok")
r = run(dest, "b99999", asset, sha)
llama = os.path.join(dest, "llama")
check(r.returncode == 0 and os.access(os.path.join(llama, "llama-server"), os.X_OK), f"bundle: llama-server lands in DEST/llama and is executable ({r.stderr.strip()[:80]})")
check(os.path.islink(os.path.join(llama, "libggml-base.so")) and os.path.isfile(os.path.join(llama, "libggml-base.so.0.28.0")), "bundle: the libraries and their symlinks are kept")
check(os.path.isfile(os.path.join(llama, "LICENSE-llama.cpp.txt")), "bundle: llama.cpp's licence file is copied")
note = open(os.path.join(llama, "README-moe-cache.txt")).read()
check("b99999" in note and sha in note and "unmodified" in note and "libvulkan1" in note, "bundle: README-moe-cache.txt names the tag, the digest and the Vulkan loader")
check(subprocess.run([os.path.join(llama, "llama-server"), "--version"], capture_output=True, text=True).stdout.startswith("version: 99999"), "the bundled llama-server runs from there")

dest2 = os.path.join(TMP, "dest-badsha")
t0 = time.monotonic(); r = run(dest2, "b99999", asset, "0" * 64); took = time.monotonic() - t0
hosts = re.findall(r"\(host ([^)\s]+)\)", r.stdout)       # fetch.sh names the host of every failed try
check(took < 30 and set(hosts) == {f"127.0.0.1:{CLOSED}"} and "github" not in r.stdout.lower(),
      f"the wrong-sha case stays offline: one try, at the local closed port only ({hosts}), {took:.1f} s")
check(r.returncode != 0 and "sha256 does not match" in r.stdout and not os.path.exists(os.path.join(dest2, "llama")),
      "a cached asset that does not match the pinned sha256, with no download to replace it, is refused, nothing is copied")

# a download that completes but is not the pinned file (fetch.sh's sha256-mismatch branch; critic 13627834 #1): a local server hands out a wrong tarball
srv_root = os.path.join(TMP, "srv"); os.makedirs(os.path.join(srv_root, "releases", "b99999"))
make_tgz(os.path.join(srv_root, "releases", "b99999", asset), with_server=False)          # not the pinned bytes
class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=srv_root))
threading.Thread(target=srv.serve_forever, daemon=True).start()
cache3 = os.path.join(TMP, "cache-empty"); os.makedirs(cache3)
env_saved = env["LLAMA_RELEASE_BASE"]; env["LLAMA_RELEASE_BASE"] = f"http://127.0.0.1:{srv.server_address[1]}/releases"
dest3 = os.path.join(TMP, "dest-wrongfile")
r = run(dest3, "b99999", asset, sha, cache3)
env["LLAMA_RELEASE_BASE"] = env_saved; srv.shutdown(); srv.server_close()
check(r.returncode != 0 and "not the pinned one" in r.stdout and not os.path.exists(os.path.join(dest3, "llama")) and not os.path.exists(os.path.join(cache3, asset)),
      "a download that completes but does not match the pinned sha256 is refused: nothing is copied or kept in the cache")
bad = os.path.join(cache, "llama-b99999-bin-ubuntu-x64.tar.gz"); make_tgz(bad, with_server=False)
r = run(os.path.join(TMP, "dest-noserver"), "b99999", os.path.basename(bad), hashlib.sha256(open(bad, "rb").read()).hexdigest())
check(r.returncode != 0 and "no llama-server" in r.stdout, "a tarball without llama-server is refused")
check(subprocess.run(["bash", script], capture_output=True, text=True).returncode == 1, "no arguments: usage and exit 1")
# AUD-064: a cache folder that is a symlink (planted in a shared folder) is refused; the default folder is under the user's cache, not /tmp
lnk = os.path.join(TMP, "cache-link"); os.symlink(cache, lnk)
r = run(os.path.join(TMP, "dest-link"), "b99999", asset, sha, lnk)
check(r.returncode != 0 and "not a folder you own" in r.stdout and not os.path.exists(os.path.join(TMP, "dest-link", "llama")), "a cache folder that is a symlink is refused")
check("/tmp/moe-cache-llama-cache" not in open(os.path.join(HERE, "tools", "make_release.sh")).read() and "moe-cache-llama" in open(script).read().split("set -e")[1].split("\n")[1],
      "the default asset cache is not a fixed name in /tmp")

# ---- the launcher finds <root>/llama: a copy of bin/ + planner/ with the bundle next to it ----
root = os.path.join(TMP, "root")
shutil.copytree(os.path.join(HERE, "bin"), os.path.join(root, "bin"), ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree(os.path.join(HERE, "planner"), os.path.join(root, "planner"), ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree(llama, os.path.join(root, "llama"), symlinks=True)
probe = r"""
import os, sys
sys.path.insert(0, os.path.join(%r, "bin"))
import moe_cache as mc
mc.shutil.which = lambda *a, **k: None          # a llama-server on this machine's PATH would win over the folders
mc.saved_llama_server = lambda: None
dirs = mc.llama_search_dirs()
r = mc.find_llama_server()
print(os.path.join(%r, "llama") in dirs)
print(r["path"])
print(r["source"])
""" % (root, root)
env2 = dict(os.environ, XDG_CACHE_HOME=os.path.join(TMP, "xdg"), HOME=os.path.join(TMP, "home"))
for k in ("LLAMA_SERVER",):
    env2.pop(k, None)
o = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, env=env2, timeout=60)
lines = o.stdout.split("\n")
check(lines[0] == "True", f"launcher: llama_search_dirs lists <root>/llama on Linux ({o.stderr.strip()[:100]})")
check(lines[1] == os.path.join(root, "llama", "llama-server") and lines[2] == "a default folder", f"launcher: find_llama_server picks the bundled llama-server ({lines[1:3]})")
# the real tree (no llama/ in the checkout) still lists the folder: nothing breaks when it is absent
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc
check(os.path.join(HERE, "llama") in mc.llama_search_dirs(), "the checkout's search dirs include <root>/llama too (absent folder is skipped)")

# the Windows kit uses the same rule (the folder is <kit>/llama, not the kit's parent: a mistake in the first version of the kit commit)
_w, _up = mc.WINDOWS, os.environ.get("USERPROFILE")
mc.WINDOWS = True; os.environ["USERPROFILE"] = os.path.join(TMP, "nouser")
try:
    wd = mc.llama_search_dirs()
finally:
    mc.WINDOWS = _w
    if _up is None: os.environ.pop("USERPROFILE", None)
    else: os.environ["USERPROFILE"] = _up
check(os.path.join(HERE, "llama") in wd and os.path.join(os.path.dirname(HERE), "llama") not in wd, "Windows search dirs: the kit's own llama folder (<kit>/llama), not its parent's")

# ---- install.sh: bundled mode prints its plan; LLAMA_SHA and --own-llama build instead ----
inst = os.path.join(root, "install.sh"); shutil.copy(os.path.join(HERE, "install.sh"), inst)
def plan(*args, **envx):
    return subprocess.run(["bash", inst, "--dry-run", *args], capture_output=True, text=True, env=dict(os.environ, **envx), timeout=30).stdout.strip()
check("bundled llama.cpp" in plan() and "no build" in plan(), f"install.sh: uses the bundled llama.cpp ({plan()[:70]})")
check("would build llama.cpp" in plan("--own-llama"), "install.sh --own-llama: builds")
check("would build llama.cpp 23b0202a1" in plan(LLAMA_SHA="23b0202a1abc"), "install.sh LLAMA_SHA=...: builds that commit")
check("would build llama.cpp 223a76a1f" in plan("--own-llama"), "install.sh --own-llama: builds the default pin (223a76a1f)")
check("would build llama.cpp 7fe450e19" in plan(LLAMA_SHA="7fe450e19abc"), "install.sh LLAMA_SHA=7fe450e19...: builds that commit")
check("would build llama.cpp" in subprocess.run(["bash", os.path.join(HERE, "install.sh"), "--dry-run"], capture_output=True, text=True).stdout, "install.sh in a checkout without llama/: builds, as before")
check(subprocess.run(["bash", "-n", os.path.join(HERE, "install.sh")]).returncode == 0 and subprocess.run(["bash", "-n", script]).returncode == 0, "the scripts parse")

shutil.rmtree(TMP, ignore_errors=True)
print("linux bundle test:", "PASS" if not fails else f"FAIL ({len(fails)})")
sys.exit(1 if fails else 0)
# ==== end: linux_bundle_test ====
# ==== case: llama_patched_bundle_test ====
#!/usr/bin/env python3
"""The kits' PATCHED llama.cpp (tools/bundle_llama_patched.sh, the PATCHES-moe-cache.txt note, the launcher's start-up line): fake CI builds, no network, no model,
no compiler. Linux only (the bundle script is bash).
   python3 tests/llama_patched_bundle_test.py"""
import glob, os, re, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-patchbundle-")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

if not sys.platform.startswith("linux"):
    print("::warning::patched bundle test SKIPPED (Linux only): nothing was checked"); sys.exit(0)

script = os.path.join(HERE, "tools", "bundle_llama_patched.sh")
lic = os.path.join(HERE, "LICENSE")
env = dict(os.environ, LLAMA_LICENSE_FILE=lic)
nums = ",".join(re.match(r"\d+", os.path.basename(p)).group(0) for p in sorted(glob.glob(os.path.join(HERE, "patches", "llama.cpp", "[0-9]*.patch"))))
want = f"llama.cpp b13565 + moe-cache patches {nums} built in, switches off except 0108,0111,0117,0118,0119,0131 (on by default)"      # PREFILL-093 critic N3: the default-on patches are named
check(nums == "0004,0020,0030,0040,0091,0092,0093,0097,0098,0099,0101,0106,0107,0108,0109,0110,0111,0112,0113,0114,0115,0116,0117,0118,0119,0120,0126,0127,0128,0131,0132,0133,0134,0135", f"the patch set is 0004,0020,0030,0040,0091,0092,0093,0097,0098,0099,0101,0106,0107,0108,0109,0110,0111,0112,0113,0114,0115,0116,0117,0118,0119,0120,0126,0127,0128,0131,0132,0133,0134,0135 (got {nums}); update the docs and this test when it changes")

for patch in sorted(glob.glob(os.path.join(HERE, "patches", "*", "*.patch"))):
    subprocess.run(["git", "apply", "--numstat", patch], cwd=HERE, check=True, stdout=subprocess.DEVNULL)

def write(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(data)

# ---- Linux: llama-server + a versioned library with its symlinks ----
src = os.path.join(TMP, "lin_src")
write(os.path.join(src, "llama-server"), b"#!/bin/sh\necho 'version: 12064 (51fe42c5d)'\n"); os.chmod(os.path.join(src, "llama-server"), 0o644)
write(os.path.join(src, "llama-fit-params"), b"#!/bin/sh\nexit 0\n"); os.chmod(os.path.join(src, "llama-fit-params"), 0o644)
write(os.path.join(src, "libggml-base.so.0.28.0"))
import hashlib
_z = glob.glob(os.path.join(HERE, "patches", "llama.cpp", "0108-*.patch"))
D0108 = hashlib.sha256(open(_z[0], "rb").read()).hexdigest()[:16] if _z else ""
L3 = ("patch 0108 content " + D0108 + "\n") if D0108 else ""
_ho = [glob.glob(os.path.join(HERE, "patches", "llama.cpp", n + "-*.patch")) for n in ("0099", "0101", "0107")]
DHO = hashlib.sha256(b"".join(open(f[0], "rb").read() for f in _ho)).hexdigest()[:16] if all(_ho) else ""      # the hand-over default's digest of the three patches (same recipe as the scripts)
L3 += ("patch handover content " + DHO + "\n") if DHO else ""
CONT = hashlib.sha256(b"".join(open(f, "rb").read() for f in sorted(glob.glob(os.path.join(HERE, "patches", "llama.cpp", "[0-9]*.patch"))) if not os.path.basename(f).startswith("0108-"))).hexdigest()[:16]
write(os.path.join(src, "PATCHES-applied.txt"), (nums + "\npatch content " + CONT + "\n" + L3).encode())      # LAUNCHER-1608: what the CI build applied, beside the server
SHADERC = True   # llama.cpp (the pin b13565) links Shaderc statically into the Vulkan backend: a build without its licence is refused
if SHADERC:
    r0 = subprocess.run(["bash", script, os.path.join(TMP, "nolic_dest"), src, "linux"], capture_output=True, text=True, env=env)
    check(r0.returncode != 0 and "LICENSE-shaderc.txt" in r0.stdout, "linux bundle without LICENSE-shaderc.txt is refused (statically linked Shaderc)")
    write(os.path.join(src, "LICENSE-shaderc.txt"), b"Shaderc and SPIRV-Tools\n")
os.symlink("libggml-base.so.0.28.0", os.path.join(src, "libggml-base.so.0"))
dest = os.path.join(TMP, "lin_dest")
r = subprocess.run(["bash", script, dest, src, "linux"], capture_output=True, text=True, env=env)
check(r.returncode == 0, "linux bundle succeeds: " + (r.stderr or r.stdout)[-200:])
L = os.path.join(dest, "llama")
check(os.access(os.path.join(L, "llama-server"), os.X_OK), "llama-server is executable")
check(os.path.isfile(os.path.join(L, "llama-fit-params")) and os.access(os.path.join(L, "llama-fit-params"), os.X_OK), "llama-fit-params is next to the server and executable")
check(os.path.islink(os.path.join(L, "libggml-base.so.0")), "library symlinks are kept")
check(open(os.path.join(L, "PATCHES-moe-cache.txt")).read() == want + "\npatch content " + CONT + "\n" + L3, "PATCHES-moe-cache.txt holds the note, the content line and the 0108 digest line")
readme = open(os.path.join(L, "README-moe-cache.txt")).read()
check("OFF" in readme and "LLAMA_SERVER" in readme and "official" in readme.lower(), "README says patches are off and how to use the official build")
check(os.path.isfile(os.path.join(L, "LICENSE-llama.cpp.txt")), "licence is next to the server")
if SHADERC:
    check(os.path.isfile(os.path.join(L, "LICENSE-shaderc.txt")), "linux: the shaderc licence ships next to the server (statically linked Shaderc)")
    check("LICENSE-shaderc.txt" in readme and "statically" in readme, "README names the statically linked Shaderc / glslang / SPIRV-Tools and their licence file")

# ---- Windows: needs ggml-vulkan.dll ----
wsrc = os.path.join(TMP, "win_src"); write(os.path.join(wsrc, "llama-server.exe")); write(os.path.join(wsrc, "llama-fit-params.exe")); write(os.path.join(wsrc, "llama-perplexity.exe")); write(os.path.join(wsrc, "ggml-base.dll"))
r = subprocess.run(["bash", script, os.path.join(TMP, "win_dest"), wsrc, "win"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "ggml-vulkan.dll" in r.stdout, "windows bundle without ggml-vulkan.dll is refused")
write(os.path.join(wsrc, "ggml-vulkan.dll"))
if SHADERC:
    r0 = subprocess.run(["bash", script, os.path.join(TMP, "win_nolic_dest"), wsrc, "win"], capture_output=True, text=True, env=env)
    check(r0.returncode != 0 and "LICENSE-shaderc.txt" in r0.stdout, "windows bundle without LICENSE-shaderc.txt is refused (statically linked Shaderc)")
    write(os.path.join(wsrc, "LICENSE-shaderc.txt"), b"Shaderc and SPIRV-Tools\r\n")
write(os.path.join(wsrc, "PATCHES-applied.txt"), (nums + "\r\npatch content " + CONT + "\r\n" + L3.replace("\n", "\r\n")).encode())      # LAUNCHER-1608 (the Windows CI writes LF; a CRLF copy must pass too)
wman = open(os.path.join(wsrc, "PATCHES-applied.txt"), "rb").read()
r = subprocess.run(["bash", script, os.path.join(TMP, "win_novk_dest"), wsrc, "win"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "PATCHES-applied-vulkan.txt" in r.stdout, "windows bundle without the Vulkan artifact's own manifest and DLL digest is refused (Codex ac112b91 (5))")
write(os.path.join(wsrc, "PATCHES-applied-vulkan.txt"), wman)
write(os.path.join(wsrc, "ggml-vulkan.dll.sha256"), (hashlib.sha256(open(os.path.join(wsrc, "ggml-vulkan.dll"), "rb").read()).hexdigest() + "\n").encode())
mixed = os.path.join(TMP, "win_mixed_src"); shutil.copytree(wsrc, mixed)
write(os.path.join(mixed, "PATCHES-applied-vulkan.txt"), wman.replace(b"patch content ", b"patch content 0"))
r = subprocess.run(["bash", script, os.path.join(TMP, "win_mixed_dest"), mixed, "win"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "mixed artifacts" in r.stdout, "a Vulkan DLL built from another manifest (mixed artifacts) is refused")
altdll = os.path.join(TMP, "win_altdll_src"); shutil.copytree(wsrc, altdll); write(os.path.join(altdll, "ggml-vulkan.dll"), b"other dll")
r = subprocess.run(["bash", script, os.path.join(TMP, "win_altdll_dest"), altdll, "win"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "does not match the sha256" in r.stdout, "an altered ggml-vulkan.dll (digest differs from its build job's) is refused")
wdest = os.path.join(TMP, "win_dest")
r = subprocess.run(["bash", script, wdest, wsrc, "win"], capture_output=True, text=True, env=env)
check(r.returncode == 0, "windows bundle succeeds: " + (r.stderr or r.stdout)[-200:])
check(open(os.path.join(wdest, "llama", "PATCHES-moe-cache.txt"), "rb").read() == (want + "\r\npatch content " + CONT + "\r\n" + L3.replace("\n", "\r\n")).encode(), "windows note ends in CRLF")
check(os.path.isfile(os.path.join(wdest, "llama", "ggml-vulkan.dll")), "ggml-vulkan.dll is in llama\\")
check(os.path.isfile(os.path.join(wdest, "llama", "llama-fit-params.exe")), "llama-fit-params.exe is in llama\\")
if SHADERC:
    check(os.path.isfile(os.path.join(wdest, "llama", "LICENSE-shaderc.txt")), "windows: the shaderc licence ships in llama\\ (statically linked Shaderc)")

# ---- a src without llama-fit-params is refused (the planner measures the compute buffer with it; LAUNCHER-1236) ----
for p in ("linux", "win"):
    nosrc = os.path.join(TMP, f"no_fit_{p}_src"); shutil.copytree(src if p == "linux" else wsrc, nosrc)
    os.remove(os.path.join(nosrc, "llama-fit-params" if p == "linux" else "llama-fit-params.exe"))
    r = subprocess.run(["bash", script, os.path.join(TMP, f"no_fit_{p}_dest"), nosrc, p], capture_output=True, text=True, env=env)
    check(r.returncode != 0 and "llama-fit-params" in r.stdout, f"{p} bundle without llama-fit-params is refused: " + (r.stderr or r.stdout)[-200:])
# ---- TOOLS-1504: a Windows src without llama-perplexity.exe is refused (the quality gate and the --approx canary need the kit's own build) ----
nosrc = os.path.join(TMP, "no_ppl_win_src"); shutil.copytree(wsrc, nosrc); os.remove(os.path.join(nosrc, "llama-perplexity.exe"))
r = subprocess.run(["bash", script, os.path.join(TMP, "no_ppl_win_dest"), nosrc, "win"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "llama-perplexity.exe" in r.stdout, "win bundle without llama-perplexity.exe is refused (TOOLS-1504)")
check(os.path.isfile(os.path.join(wdest, "llama", "llama-perplexity.exe")), "llama-perplexity.exe is in llama\\ of the Windows bundle")
r = subprocess.run(["bash", script, os.path.join(TMP, "x"), os.path.join(TMP, "nothing"), "linux"], capture_output=True, text=True, env=env)
check(r.returncode != 0, "a missing source folder is refused")

# ---- LAUNCHER-1608: the kit's patch list is bound to the build's own manifest ----
chg = os.path.join(TMP, "man_content_src"); shutil.copytree(src, chg, symlinks=True)
write(os.path.join(chg, "PATCHES-applied.txt"), (nums + "\npatch content 0123456789abcdef\n" + L3).encode())
r = subprocess.run(["bash", script, os.path.join(TMP, "man_content_dest"), chg, "linux"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "patch content" in r.stdout and "differs" in r.stdout, "same numbers, changed patch content: refused")
if D0108:
    alt = os.path.join(TMP, "man_0108_src"); shutil.copytree(src, alt, symlinks=True)
    write(os.path.join(alt, "PATCHES-applied.txt"), (nums + "\npatch content " + CONT + "\npatch 0108 content 0123456789abcdef\n").encode())
    r = subprocess.run(["bash", script, os.path.join(TMP, "man_0108_dest"), alt, "linux"], capture_output=True, text=True, env=env)
    check(r.returncode != 0 and "0108" in r.stdout and "differs" in r.stdout, "an altered 0108 (digest differs from the checkout's): refused")
if DHO:
    hoalt = os.path.join(TMP, "man_ho_src"); shutil.copytree(src, hoalt, symlinks=True)
    write(os.path.join(hoalt, "PATCHES-applied.txt"), (nums + "\npatch content " + CONT + "\n" + L3.replace(DHO, "0123456789abcdef")).encode())
    r = subprocess.run(["bash", script, os.path.join(TMP, "man_ho_dest"), hoalt, "linux"], capture_output=True, text=True, env=env)
    check(r.returncode != 0 and "hand-over" in r.stdout and "differs" in r.stdout, "an altered hand-over digest line in the build's manifest: refused")
    hono = os.path.join(TMP, "man_ho_none_src"); shutil.copytree(src, hono, symlinks=True)
    write(os.path.join(hono, "PATCHES-applied.txt"), (nums + "\npatch content " + CONT + "\n" + (("patch 0108 content " + D0108 + "\n") if D0108 else "")).encode())
    r = subprocess.run(["bash", script, os.path.join(TMP, "man_ho_none_dest"), hono, "linux"], capture_output=True, text=True, env=env)
    check(r.returncode != 0 and "hand-over" in r.stdout, "a build manifest with no hand-over digest line (the checkout has the patches): refused")
mis = os.path.join(TMP, "man_mismatch_src"); shutil.copytree(src, mis, symlinks=True)
write(os.path.join(mis, "PATCHES-applied.txt"), (nums.rsplit(",", 1)[0] + "\npatch content " + CONT + "\n" + L3).encode())
r = subprocess.run(["bash", script, os.path.join(TMP, "man_mismatch_dest"), mis, "linux"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "differs from patches/llama.cpp" in r.stdout and not os.path.exists(os.path.join(TMP, "man_mismatch_dest", "llama", "PATCHES-moe-cache.txt")), "a build whose applied-patches manifest disagrees with the checkout is refused, no note written")
nom = os.path.join(TMP, "man_missing_src"); shutil.copytree(src, nom, symlinks=True); os.remove(os.path.join(nom, "PATCHES-applied.txt"))
r = subprocess.run(["bash", script, os.path.join(TMP, "man_missing_dest"), nom, "linux"], capture_output=True, text=True, env=env)
check(r.returncode != 0 and "no PATCHES-applied.txt" in r.stdout, "a build with no manifest is refused")
r = subprocess.run(["bash", script, os.path.join(TMP, "man_allow_dest"), nom, "linux"], capture_output=True, text=True, env=dict(env, LLAMA_BUNDLE_ALLOW_NO_MANIFEST="1"))
check(r.returncode == 0 and "WARNING: no PATCHES-applied.txt" in r.stderr, "LLAMA_BUNDLE_ALLOW_NO_MANIFEST=1 bundles an older build with a warning")
check(os.path.isfile(os.path.join(L, "PATCHES-applied.txt")), "the manifest ships in the kit's llama folder")
# apply_llama_patches.sh writes the manifest of what it applied (a throwaway git checkout, two tiny patches)
ap = os.path.join(TMP, "apply_co"); os.makedirs(ap)
def git(*a, cwd=ap): return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=cwd, capture_output=True, text=True)
git("init", "-q"); open(os.path.join(ap, "f.txt"), "w").write("a\n"); open(os.path.join(ap, "g.txt"), "w").write("b\n"); git("add", "."); git("commit", "-qm", "x")
base = git("rev-parse", "HEAD").stdout.strip()
pd = os.path.join(TMP, "apply_patches"); os.makedirs(pd)
for nm, fn, new_ in (("0001-first.patch", "f.txt", "A\n"), ("0002-second.patch", "g.txt", "B\n")):
    open(os.path.join(ap, fn), "w").write(new_); open(os.path.join(pd, nm), "w").write(git("diff").stdout); git("checkout", "--", fn)
r = subprocess.run(["bash", os.path.join(HERE, "tools", "apply_llama_patches.sh"), ap], capture_output=True, text=True, env=dict(env, LLAMA_PATCH_DIR=pd, LLAMA_BASE_COMMIT=base))
check(r.returncode == 0 and open(os.path.join(ap, "PATCHES-applied.txt")).read().startswith("0001,0002\npatch content ") and "built from " in open(os.path.join(ap, "PATCHES-applied.txt")).read(), "apply_llama_patches.sh writes the numbers of the patches it applied: " + (r.stdout + r.stderr)[-160:])

# ---- the launcher reads the note ----
sys.path.insert(0, os.path.join(HERE, "bin"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(TMP, "xdg"))
import moe_cache
check(moe_cache.llama_patch_line(os.path.join(L, "llama-server")) == want, "launcher: llama_patch_line reads the note")
off = os.path.join(TMP, "official"); write(os.path.join(off, "llama-server"))
check(moe_cache.llama_patch_line(os.path.join(off, "llama-server")) is None, "launcher: an official build (no note) prints nothing")
write(os.path.join(off, "PATCHES-moe-cache.txt"), b"not a note\n")
check(moe_cache.llama_patch_line(os.path.join(off, "llama-server")) is None, "launcher: a file that is not a note is ignored")

# ---- the release scripts use it, and keep the official path ----
mr = open(os.path.join(HERE, "tools", "make_release.sh")).read()
mk = open(os.path.join(HERE, "tools", "make_windows_kit.sh")).read()
check("LLAMA_PATCHED_LINUX_DIR" in mr and "bundle_llama_linux.sh" in mr, "make_release.sh: patched build when LLAMA_PATCHED_LINUX_DIR is set, official otherwise")
check("LLAMA_PATCHED_WIN_DIR" in mk and "llama-$LLAMA_TAG-bin-win-vulkan-x64.zip" in mk, "make_windows_kit.sh: patched build when LLAMA_PATCHED_WIN_DIR is set, official otherwise")
shutil.rmtree(TMP, ignore_errors=True)
print("llama_patched_bundle_test:", "FAIL" if fails else "PASS")
sys.exit(1 if fails else 0)
# ==== end: llama_patched_bundle_test ====
# ==== case: preload_ggml_dir_test ====
#!/usr/bin/env python3
"""preload_ggml_dir_test: LD_PRELOAD loads put the directory of the server's own libggml-base first on LD_LIBRARY_PATH, so the plugin's libggml-base resolves to the
server's copy, not /usr/lib's (two ggml versions in one process: SIGSEGV exit 139 with a distro llama-server in /usr/lib/llama.cpp-cuda, 2026-11-23). Fake ldd output, no model.
ENGINE-1863 round 3: exit_preload puts libmoe-cache-exit.so on LD_PRELOAD in both load modes (fake files, explicit environ dicts: no driver, no machine state)."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
FAILS = []


def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)


with tempfile.TemporaryDirectory() as t:
    real = os.path.join(t, "libggml-base.so.0.25.1")
    open(real, "w").close()
    link = os.path.join(t, "libggml-base.so.0")
    os.symlink(real, link)
    ldd = f"\tlibggml.so.0 => {t}/libggml.so.0 (0x1)\n\tlibggml-base.so.0 => {link} (0x2)\n\tlibc.so.6 => /usr/lib/libc.so.6 (0x3)\n"
    check(mc.server_ggml_dir(ldd) == os.path.realpath(t), "directory of the server's libggml-base (symlink resolved)")
    check(mc.server_ggml_dir("\tlibc.so.6 => /usr/lib/libc.so.6 (0x3)\n") is None, "no libggml-base in ldd: None")
    check(mc.server_ggml_dir("\tlibggml-base.so.0 => not found\n") is None, "'not found' gives None")
    if not mc.WINDOWS:
        mc.ldd = lambda p: ldd
        mc.which = lambda p: p
        old = os.environ.pop("LD_LIBRARY_PATH", None)
        env, method = mc.load_env("llama-server", "/x/lib.so", "preload")
        d = dict(env)
        check(method == "preload" and d.get("LD_PRELOAD") == "/x/lib.so", "preload keeps LD_PRELOAD")
        check(d.get("LD_LIBRARY_PATH") == os.path.realpath(t), "LD_LIBRARY_PATH = server's ggml dir")
        os.environ["LD_LIBRARY_PATH"] = "/opt/a"
        d = dict(mc.load_env("llama-server", "/x/lib.so", "preload")[0])
        check(d.get("LD_LIBRARY_PATH") == os.path.realpath(t) + ":/opt/a", "user's LD_LIBRARY_PATH kept after it")
        mc.ldd = lambda p: "\tlibggml-base.so.0 => /usr/lib/libggml-base.so.0 (0x2)\n"
        d = dict(mc.load_env("llama-server", "/x/lib.so", "preload")[0])
        check("LD_LIBRARY_PATH" not in d or "/usr/lib" not in d["LD_LIBRARY_PATH"].split(":")[:1], "server ggml in a system dir: no LD_LIBRARY_PATH added")
        if old is None:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = old
    # ENGINE-1863 round 3: the exit library (the __libc_start_main wrapper) on LD_PRELOAD, in both load modes
    plug = os.path.join(t, "libggml-moe-cache.so")
    open(plug, "w").close()
    ex = os.path.join(t, "libmoe-cache-exit.so")
    open(ex, "w").close()
    on = {"nvidia": True, "windows": False}
    l1, line1 = mc.exit_preload([("GGML_BACKEND_PATH", plug)], plug, environ={}, **on)
    d1 = dict(l1)
    check(line1 is None and d1.get("LD_PRELOAD") == ex and d1.get("GGML_BACKEND_PATH") == plug, "path mode: LD_PRELOAD = the exit library, GGML_BACKEND_PATH kept")
    l2, line2 = mc.exit_preload([("LD_PRELOAD", plug), ("MOE_CACHE_PRELOAD", "1")], plug, environ={}, **on)
    d2 = dict(l2)
    check(line2 is None and d2.get("LD_PRELOAD") == plug + ":" + ex and d2.get("MOE_CACHE_PRELOAD") == "1" and [k for k, _ in l2] == ["LD_PRELOAD", "MOE_CACHE_PRELOAD"],
          "preload mode: plugin first, then the exit library; the other pairs keep their order")
    # your own LD_PRELOAD is kept, not replaced, and ours comes last
    l3, _ = mc.exit_preload([("GGML_BACKEND_PATH", plug)], plug, environ={"LD_PRELOAD": "/opt/u.so"}, **on)
    check(dict(l3).get("LD_PRELOAD") == "/opt/u.so:" + ex, "path mode: your LD_PRELOAD kept, the exit library last")
    l4, _ = mc.exit_preload([("LD_PRELOAD", plug), ("MOE_CACHE_PRELOAD", "1")], plug, environ={"LD_PRELOAD": "/opt/u.so"}, **on)
    check(dict(l4).get("LD_PRELOAD") == plug + ":/opt/u.so:" + ex, "preload mode: plugin, your LD_PRELOAD, the exit library")
    # the off switches: nothing changes, no line
    base = [("LD_PRELOAD", plug), ("MOE_CACHE_PRELOAD", "1")]
    for name, kw, env in (("--exact", {"exact": True}, {}), ("MOE_CACHE_FAST_EXIT=0", {}, {"MOE_CACHE_FAST_EXIT": "0"}), ("MOE_CACHE_FAST_EXIT=no", {}, {"MOE_CACHE_FAST_EXIT": "no"}),
                          ("no NVIDIA driver", {"nvidia": False}, {}), ("Windows", {"windows": True}, {})):
        out, line = mc.exit_preload(base, plug, environ=env, **{"nvidia": True, "windows": False, **kw})
        check(out == base and line is None, f"{name}: load unchanged, no line")
    # critic de6b9feb N1: your LD_PRELOAD is kept in preload mode on every machine, also with no driver (no exit library then)
    l6, line6 = mc.exit_preload([("LD_PRELOAD", plug), ("MOE_CACHE_PRELOAD", "1")], plug, environ={"LD_PRELOAD": "/opt/u.so"}, nvidia=False, windows=False)
    check(line6 is None and dict(l6).get("LD_PRELOAD") == plug + ":/opt/u.so", "preload mode, no NVIDIA driver: plugin, then your LD_PRELOAD (no exit library)")
    l7, _ = mc.exit_preload([("GGML_BACKEND_PATH", plug)], plug, environ={"LD_PRELOAD": "/opt/u.so"}, nvidia=False, windows=False)
    check(l7 == [("GGML_BACKEND_PATH", plug)], "path mode, no NVIDIA driver: nothing added (your LD_PRELOAD is inherited as it is)")
    # the exit library is already in your LD_PRELOAD: not added twice
    l5, line5 = mc.exit_preload([("GGML_BACKEND_PATH", plug)], plug, environ={"LD_PRELOAD": "/opt/u.so:" + ex}, **on)
    check(line5 is None and dict(l5).get("LD_PRELOAD") == "/opt/u.so:" + ex, "the exit library already in your LD_PRELOAD: no duplicate")
    # the exit library missing next to the plugin: the load is unchanged and the line names it
    os.remove(ex)
    out, line = mc.exit_preload([("GGML_BACKEND_PATH", plug)], plug, environ={}, **on)
    check(out == [("GGML_BACKEND_PATH", plug)] and line is not None and "libmoe-cache-exit.so" in line, "no exit library next to the plugin: load unchanged, the line names it")
sys.exit(1 if FAILS else 0)
# ==== end: preload_ggml_dir_test ====
# ==== case: fill_manifests_test ====
#!/usr/bin/env python3
"""packaging/fill_manifests.py (AUD-092): on a tiny fake kit zip, the scoop and winget manifests come out filled (version, sha256, upper-case sha256 for
winget, date), the scoop JSON stays valid, no @PLACEHOLDER@ is left, and a wrongly named / wrongly laid out zip is refused. Also guards AUD-059: the
winget installer manifest must not pull in a second Python."""
import contextlib, hashlib, io, json, os, re, sys, tempfile, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "packaging"))
import fill_manifests as fm  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

T = tempfile.mkdtemp(prefix="fillm-test-")
def make_zip(name, files):
    p = os.path.join(T, name)
    with zipfile.ZipFile(p, "w") as z:
        for f in files:
            z.writestr(f, "x")
    return p
def run(argv):
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            fm.main(argv)
        return 0, out.getvalue()
    except SystemExit as e:
        return e.code, out.getvalue()

VER = "9.8.7"
top = f"moe-cache-v{VER}-windows-x64/"
good = make_zip(f"moe-cache-v{VER}-windows-x64.zip", [top + "moe-cache.bat", top + "moe-cache.exe", top + "bin/moe_cache.py"])
sha = hashlib.sha256(open(good, "rb").read()).hexdigest()
O = os.path.join(T, "out")
rc, out = run([good, "--out", O, "--date", "2026-11-03"])
check(rc == 0 and f"sha256 {sha}" in out, f"a good kit zip fills the manifests (rc {rc})")
j = json.load(open(os.path.join(O, "scoop", "moe-cache.json")))
check(j["version"] == VER and j["architecture"]["64bit"]["hash"] == sha and VER in j["architecture"]["64bit"]["url"], "scoop JSON: version, hash and url filled, valid JSON")
wdir = os.path.join(O, "winget", "manifests", "i", "IbrahimSiddiqui007", "MoeCache", VER)
files = sorted(os.listdir(wdir)) if os.path.isdir(wdir) else []
check(len(files) == 3, f"winget: three manifests in the winget-pkgs layout ({files})")
text = {n: open(os.path.join(wdir, n), encoding="utf-8").read() for n in files}
inst = next((t for n, t in text.items() if n.endswith(".installer.yaml")), "")
check(f'InstallerSha256: "{sha.upper()}"' in inst and f'PackageVersion: "{VER}"' in inst and 'ReleaseDate: "2026-11-03"' in inst, "winget installer: upper-case sha256, version, date")
check(f"moe-cache-v{VER}-windows-x64\\moe-cache.exe" in inst and f"download/v{VER}/moe-cache-v{VER}-windows-x64.zip" in inst, "winget installer: nested file path and url follow the version")
check(all(not re.search(r"@[A-Z_0-9]+@", t) for t in list(text.values()) + [open(os.path.join(O, "scoop", "moe-cache.json")).read()]), "no @PLACEHOLDER@ left in any output")
_code = "\n".join(l for l in inst.splitlines() if not l.lstrip().startswith("#"))
check("PackageDependencies" not in _code and "Python.Python" not in _code, "winget installer: no hard Python dependency (AUD-059)")
check(all(not t.endswith("\r\n") and "\r" not in t for t in text.values()), "outputs use LF line endings")
# the templates next to the script are not modified
check("@VERSION@" in open(os.path.join(ROOT, "packaging", "winget", "IbrahimSiddiqui007.MoeCache.installer.yaml")).read(), "the templates keep their placeholders")

rc, out = run([make_zip("kit.zip", [top + "moe-cache.bat"]), "--out", O])
check(isinstance(rc, str) and "not a kit zip name" in rc, "a zip with the wrong name is refused")
rc, out = run([make_zip(f"moe-cache-v1.0.0-windows-x64.zip", ["moe-cache-v1.0.0-windows-x64/moe-cache.bat"]), "--out", O])
check(isinstance(rc, str) and "expected every file under" in rc, "a kit without moe-cache.exe is refused")
rc, out = run([make_zip(f"moe-cache-v1.0.1-windows-x64.zip", ["moe-cache-v1.0.1-windows-x64/moe-cache.bat", "moe-cache-v1.0.1-windows-x64/moe-cache.exe", "stray.txt"]), "--out", O])
check(isinstance(rc, str) and "expected every file under" in rc, "a file outside the top folder is refused")

print("fill_manifests_test: " + ("PASS" if not fails else "FAILED: " + "; ".join(fails)))
sys.exit(1 if fails else 0)
# ==== end: fill_manifests_test ====
# ==== case: fetch_test ====
#!/usr/bin/env python3
"""LAUNCHER-007: resumable download and free-disk check (bin/moe_cache_fetch.py), model-free. A local HTTP server serves a 3 MB file; it can cut the
connection half way, ignore Range, or serve garbage. Deps.fetch_files is checked with a fake catalogue entry pointed at the same server (HF_ENDPOINT)."""
import hashlib, http.server, os, shutil, sys, tempfile, threading
os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="fetch_test_cache_")     # locks and the verified-hash record never touch the real cache
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bin"))
import moe_cache_fetch as fx
import moe_cache_launch as L

fails = 0
def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    fails += 0 if ok else 1

DATA = os.urandom(3 * 1024 * 1024 + 123)
SHA = hashlib.sha256(DATA).hexdigest()
S = {"cut_at": None, "ignore_range": False, "body": DATA, "ranges": [], "hits": 0}

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        S["hits"] += 1
        body, start = S["body"], 0
        rng = self.headers.get("Range")
        S["ranges"].append(rng)
        if rng and not S["ignore_range"]:
            start = int(rng.split("=")[1].split("-")[0])
            if start >= len(body):
                self.send_response(416); self.send_header("Content-Length", "0"); self.end_headers(); return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        else:
            self.send_response(200)
        out = body[start:]
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        if S["cut_at"] is not None:
            n, S["cut_at"] = S["cut_at"], None            # cut once, mid-body
            self.wfile.write(out[:n]); self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(out)

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{srv.server_address[1]}/m.gguf"
TMP = tempfile.mkdtemp(prefix="fetch_test_")
nosleep = lambda s: None
def lines():
    l = []
    return l, l.append

oversize = os.path.join(TMP, "oversize")
err = fx.fetch(URL, oversize, len(DATA) - 1, SHA, margin=0)
check(err and "more than" in err and os.path.getsize(oversize + ".part") < len(DATA)
      and not os.path.exists(oversize), "reject excess bytes before writing or publishing")
if os.name == "posix":
    protect = os.path.join(TMP, "keep")
    open(protect, "wb").write(b"unchanged")
    for link in (os.link, os.symlink):
        linked = os.path.join(TMP, link.__name__)
        link(protect, linked + ".part")
        check(fx.fetch(URL, linked, 1, margin=0) and open(protect, "rb").read() == b"unchanged",
              "linked partial refused without modifying the target")

# ---- publish on a file system without hard links (critic F2: exFAT / FAT32 / some network mounts refuse link()) ----
if os.name == "posix":
    import errno
    real_link = os.link
    def no_link(*a, **k):
        raise OSError(errno.EPERM, "Operation not permitted")
    nl_dest = os.path.join(TMP, "nolink.gguf"); nl_part = nl_dest + ".part"
    open(nl_part, "wb").write(b"payload")
    os.link = no_link
    try:
        fx.publish(nl_part, nl_dest, os.lstat(nl_part))
        ok = open(nl_dest, "rb").read() == b"payload" and not os.path.exists(nl_part)
    except OSError as e:
        ok = False; print("   ", e)
    finally:
        os.link = real_link
    check(ok, "publish without hard links falls back to rename: the file is in place and the .part is gone")
    taken = os.path.join(TMP, "taken.gguf"); taken_part = taken + ".part"
    open(taken, "wb").write(b"theirs"); open(taken_part, "wb").write(b"ours")
    os.link = no_link
    try:
        fx.publish(taken_part, taken, os.lstat(taken_part)); refused = False
    except FileExistsError:
        refused = True
    finally:
        os.link = real_link
    check(refused and open(taken, "rb").read() == b"theirs" and os.path.exists(taken_part),
          "publish without hard links still refuses a name another program took (the file there is untouched)")
    open(taken_part, "wb").write(b"ours")
    try:
        fx.publish(taken_part, taken, os.lstat(taken_part)); refused = False
    except FileExistsError:
        refused = True
    check(refused and open(taken, "rb").read() == b"theirs", "with hard links, an existing target is refused as before")

# ---- critic F11: no lock file beside the model; a complete file is not hashed again while its size and time are unchanged ----
lk_dest = os.path.join(TMP, "lockplace", "m.gguf")
os.makedirs(os.path.dirname(lk_dest), exist_ok=True)
check(fx.fetch(URL, lk_dest, len(DATA), SHA, sleep=nosleep, margin=0) is None, "a download for the lock and hash checks")
check(not os.path.exists(lk_dest + ".part.lock") and os.path.isfile(fx.lock_path(lk_dest))
      and os.path.commonpath([fx.cache_dir(), fx.lock_path(lk_dest)]) == fx.cache_dir(), "the download lock is in the cache folder, not beside the model")
check(fx.lock_path(lk_dest) == fx.lock_path(os.path.join(TMP, "lockplace", ".", "m.gguf")) and fx.lock_path(lk_dest) != fx.lock_path(lk_dest + "2"),
      "one lock per destination: the same file gives the same lock, another file another")
real_sha = fx.sha256_of
hashed = []
fx.sha256_of = lambda p, **k: (hashed.append(p), real_sha(p, **k))[1]
try:
    check(fx.fetch(URL, lk_dest, len(DATA), SHA, margin=0) is None and hashed == [], "a complete file checked at download is not hashed again")
    os.utime(lk_dest, ns=(os.stat(lk_dest).st_atime_ns, os.stat(lk_dest).st_mtime_ns + 10**9))
    check(fx.fetch(URL, lk_dest, len(DATA), SHA, margin=0) is None and hashed == [lk_dest], "a changed modification time hashes it again")
    check(fx.fetch(URL, lk_dest, len(DATA), SHA, margin=0) is None and hashed == [lk_dest], "... and then remembers it")
    with open(lk_dest, "r+b") as f:
        _b0 = f.read(1); f.seek(0); f.write(bytes([_b0[0] ^ 0xFF]))            # same size, other bytes, new time (flip the byte: a fixed b"\0" was no change 1 run in 256)
    os.utime(lk_dest, ns=(os.stat(lk_dest).st_atime_ns, os.stat(lk_dest).st_mtime_ns + 2 * 10**9))
    err = fx.fetch(URL, lk_dest, len(DATA), SHA, margin=0)
    check(err and "wrong sha256" in err, "a changed file with the same size is hashed and refused")
finally:
    fx.sha256_of = real_sha

# ---- plain download ----
d = os.path.join(TMP, "a", "b"); dest = os.path.join(d, "m.gguf")
l, say = lines()
check(fx.fetch(URL, dest, len(DATA), SHA, say, sleep=nosleep, margin=0) is None and open(dest, "rb").read() == DATA, "plain download: file equals the served bytes, creates the folder")
check(not os.path.exists(dest + ".part"), "no .part left after success")
S["hits"] = 0
check(fx.fetch(URL, dest, len(DATA), SHA, say, margin=0) is None and S["hits"] == 0, "a complete file is not downloaded again")

# ---- cut mid-way, resumed in the same call ----
os.remove(dest); S["cut_at"] = 1_000_000; S["ranges"].clear()
l, say = lines()
err = fx.fetch(URL, dest, len(DATA), SHA, say, sleep=nosleep, margin=0)
check(err is None and open(dest, "rb").read() == DATA, "cut connection: resumed and the final file is complete and equal")
check(S["ranges"][0] is None and S["ranges"][1] and S["ranges"][1].startswith("bytes=") and int(S["ranges"][1][6:-1]) > 0, f"second request is a Range request ({S['ranges']})")
check(any("resuming" in x or "connection lost" in x for x in l), "the user is told about the resume")

# ---- a .part from an earlier run (process killed) ----
os.remove(dest)
open(dest + ".part", "wb").write(DATA[:2_000_000]); S["ranges"].clear()
check(fx.fetch(URL, dest, len(DATA), SHA, lambda x: None, margin=0) is None and S["ranges"] == ["bytes=2000000-"] and open(dest, "rb").read() == DATA, "an old .part continues at its size")

# ---- server ignores Range (200): start over, still correct ----
os.remove(dest); open(dest + ".part", "wb").write(DATA[:500_000]); S["ignore_range"] = True
check(fx.fetch(URL, dest, len(DATA), SHA, lambda x: None, margin=0) is None and open(dest, "rb").read() == DATA, "server without Range support: restarts, file correct")
S["ignore_range"] = False

# ---- bad prefix in .part: the hash at the end catches it, .part is deleted ----
os.remove(dest); open(dest + ".part", "wb").write(b"\0" * 10_000)
err = fx.fetch(URL, dest, len(DATA), SHA, lambda x: None, margin=0)
check(err and "sha256" in err and not os.path.exists(dest) and not os.path.exists(dest + ".part"), "corrupt resumed download: hash error, the bad .part is removed, no final file")
check(fx.fetch(URL, dest, len(DATA), SHA, lambda x: None, margin=0) is None and open(dest, "rb").read() == DATA, "...and the next run downloads clean")

# ---- .part bigger than expected, 416 ----
os.remove(dest); open(dest + ".part", "wb").write(DATA + b"x")
check(fx.fetch(URL, dest, len(DATA), SHA, lambda x: None, margin=0) is None and open(dest, "rb").read() == DATA, ".part larger than the file: discarded")

# ---- gives up after the retries, keeps the .part ----
os.remove(dest)
class Cut(H):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "100"); self.end_headers(); self.wfile.write(b"x" * 10); self.wfile.flush(); self.connection.close()
s2 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Cut); threading.Thread(target=s2.serve_forever, daemon=True).start()
err = fx.fetch(f"http://127.0.0.1:{s2.server_address[1]}/x", dest, 100, None, lambda x: None, retries=2, sleep=nosleep, margin=0)
check(err and "cut" in err and os.path.getsize(dest + ".part") > 0 and not os.path.exists(dest), "a server that always cuts: clear error, .part kept for the next run")
os.remove(dest + ".part")


# ---- free disk (fake low disk) ----
real_du = shutil.disk_usage
shutil.disk_usage = lambda p: shutil._ntuple_diskusage(100 * 10**9, 99 * 10**9, 1 * 10**9)
try:
    S["hits"] = 0
    err = fx.fetch(URL, dest, 20 * 10**9, SHA, lambda x: None)          # 20 GB needed, 1 GB free
    check(err and "20.0 GB" in err and "22.0 GB" in err and "only 1.0 GB is free" in err, "low disk: message has the needed size, the margin total and the free size")
    check(S["hits"] == 0 and not os.path.exists(dest + ".part"), "low disk: not one byte requested, no .part created")
    check(fx.free_check(os.path.join(TMP, "not", "yet", "there"), 5 * 10**8, 0) is None, "free_check: enough room passes, missing folder is looked up at its parent")
    check(fx.free_check(TMP, 5 * 10**8, 1e9) is not None, "free_check: the margin counts")
    # the resumed rest is what counts, not the whole file
    open(dest + ".part", "wb").write(b"x" * 10)
finally:
    shutil.disk_usage = real_du
os.path.exists(dest + ".part") and os.remove(dest + ".part")

# ---- .part held by someone else (the lock; on Windows an open handle) ----
open(dest + ".part", "wb").write(DATA[:1000])
holder = open(dest + ".part", "ab")
check(fx._lock(holder), "lock: first holder gets it")
err = fx.fetch(URL, dest, len(DATA), SHA, lambda x: None, margin=0)
if os.name == "nt":                      # mandatory lock: open itself may fail or the lock does; either way a sentence, no traceback, no download
    check(err and ("in use" in err or "cannot open" in err or "writing" in err), "Windows: a .part held open gives a clear error")
else:
    check(err and "in use" in err, "a .part locked by another download gives a clear error")
fx._unlock(holder); holder.close()
check(fx.fetch(URL, dest, len(DATA), SHA, lambda x: None, margin=0) is None and open(dest, "rb").read() == DATA, "after the holder lets go, the download resumes and completes")

# ---- rename retried when the new file is held (Windows AV): PermissionError twice, then ok ----
calls = {"n": 0}
real_replace = os.replace
def flaky(a, b):
    calls["n"] += 1
    if calls["n"] < 3:
        raise PermissionError("held open")
    return real_replace(a, b)
os.replace = flaky
try:
    open(os.path.join(TMP, "r.part"), "wb").write(b"abc")
    check(fx._replace(os.path.join(TMP, "r.part"), os.path.join(TMP, "r"), sleep=nosleep) is None and os.path.exists(os.path.join(TMP, "r")), "rename retries a PermissionError")
    calls["n"] = -100
    open(os.path.join(TMP, "r2.part"), "wb").write(b"abc")
    e = fx._replace(os.path.join(TMP, "r2.part"), os.path.join(TMP, "r2"), tries=2, sleep=nosleep)
    check(e and "holding the file open" in e and os.path.exists(os.path.join(TMP, "r2.part")), "rename gives up with a sentence and keeps the .part")
finally:
    os.replace = real_replace

# ---- Deps.fetch_files / download through the launcher, with HF_ENDPOINT at the fake server ----
folder = os.path.join(TMP, "models")
orig_cat, orig_models = L.pk.CAT, L.pk.MODELS
L.pk.CAT = {"t": {"files": [{"name": "m.gguf", "path": "sub/m.gguf", "bytes": len(DATA), "sha256": SHA}], "hf": {"repo": "o/r", "revision": "abc"}}}
L.pk.MODELS = {"t": {"repo": "o/r", "size": len(DATA)}}
S["body"], S["ranges"] = DATA, []
class Q(H):
    pass
H_paths = []
orig_get = H.do_GET
def get(self):
    H_paths.append(self.path); orig_get(self)
H.do_GET = get
os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{srv.server_address[1]}"
rec = {"id": "t", "download": {"folder": folder}}
S["cut_at"] = 700_000
real = L.Deps()
# plenty of free disk for the happy path: the result must not depend on how full the machine's /tmp is (the 2 GB margin refuses a small tmpfs)
shutil.disk_usage = lambda p: shutil._ntuple_diskusage(100 * 10**9, 10 * 10**9, 90 * 10**9)
check(real.download(rec) == 0 and open(os.path.join(folder, "sub", "m.gguf"), "rb").read() == DATA, "Deps.download: cut + resume through the launcher, file in the catalogue path")
check(H_paths and H_paths[0] == "/o/r/resolve/abc/sub/m.gguf", f"the URL uses the pinned revision ({H_paths[:1]})")
check(real.verify(rec, lambda x: None) is None, "...and Deps.verify passes on it")
shutil.disk_usage = lambda p: shutil._ntuple_diskusage(100 * 10**9, 99 * 10**9, 10**6)
try:
    os.remove(os.path.join(folder, "sub", "m.gguf")); H_paths.clear()
    r = real.download(rec)
    check(isinstance(r, str) and "not enough free disk" in r and not H_paths, "Deps.download: low disk -> error text, no request made")
finally:
    shutil.disk_usage = real_du
L.pk.CAT, L.pk.MODELS = orig_cat, orig_models
srv.shutdown(); s2.shutdown()
shutil.rmtree(TMP, ignore_errors=True)
print("fetch_test:", "all passed" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
# ==== end: fetch_test ====
# ==== case: cgroup_test ====
"""Model-free test of the launcher's cgroup memory-limit reader (A3-06): a limit on a PARENT cgroup applies to a leaf that says "max".
Run: python3 tests/cgroup_test.py   (fake /proc/self/cgroup and /sys/fs/cgroup trees in a temp folder; no root, no model)"""
import os, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc

bad = 0
def check(cond, msg):
    global bad
    print(("  ok   " if cond else "  FAIL ") + msg)
    bad += 0 if cond else 1

def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(text)

with tempfile.TemporaryDirectory() as t:
    root = os.path.join(t, "cg"); proc = os.path.join(t, "proc")
    # v2: leaf says max, its parent slice has 8 GiB, a grandparent 20 GiB
    put(proc, "0::/user.slice/app.slice/run.scope\n")
    put(root + "/user.slice/app.slice/run.scope/memory.max", "max\n")
    put(root + "/user.slice/app.slice/memory.max", str(8 * 2**30) + "\n")
    put(root + "/user.slice/memory.max", str(20 * 2**30) + "\n")
    check(mc.cgroup_mem_limit(proc, root) == 8 * 2**30, "v2: the parent's 8 GiB limit applies to a leaf that says max")
    put(root + "/user.slice/app.slice/run.scope/memory.max", str(4 * 2**30) + "\n")
    check(mc.cgroup_mem_limit(proc, root) == 4 * 2**30, "v2: the leaf's own smaller limit wins")
    put(proc, "0::/\n")
    check(mc.cgroup_mem_limit(proc, root) is None, "v2: the root cgroup has no limit file: None")
    put(proc, "0::/nothing/here\n")
    check(mc.cgroup_mem_limit(proc, root) is None, "v2: a path with no files at all: None")
    # v1: "no limit" is a huge number
    put(proc, "4:memory:/docker/abc\n3:cpu,cpuacct:/docker/abc\n")
    put(root + "/memory/docker/abc/memory.limit_in_bytes", "9223372036854771712\n")
    put(root + "/memory/docker/memory.limit_in_bytes", str(6 * 2**30) + "\n")
    check(mc.cgroup_mem_limit(proc, root) == 6 * 2**30, "v1: the huge 'no limit' value is ignored, the parent's 6 GiB applies")
    check(mc.cgroup_mem_limit(os.path.join(t, "missing"), root) is None, "no /proc/self/cgroup (Windows, macOS): None")
# SERVER-005: systemd's MemoryHigh (memory.high) counts too: the smaller of high and max, on the leaf and on its parents
with tempfile.TemporaryDirectory() as t:
    root = os.path.join(t, "cg"); proc = os.path.join(t, "proc")
    put(proc, "0::/user.slice/moe.service\n")
    put(root + "/user.slice/moe.service/memory.max", str(26 * 2**30) + "\n")
    put(root + "/user.slice/moe.service/memory.high", str(24 * 2**30) + "\n")
    check(mc.cgroup_mem_limit(proc, root) == 24 * 2**30, "v2: MemoryHigh 24G below MemoryMax 26G: 24 GiB")
    put(root + "/user.slice/moe.service/memory.high", "max\n")
    check(mc.cgroup_mem_limit(proc, root) == 26 * 2**30, "v2: memory.high = max is ignored: memory.max applies")
    put(root + "/user.slice/moe.service/memory.max", "max\n")
    put(root + "/user.slice/memory.high", str(10 * 2**30) + "\n")
    check(mc.cgroup_mem_limit(proc, root) == 10 * 2**30, "v2: a parent's memory.high applies to a leaf that says max")
    put(root + "/user.slice/moe.service/memory.high", str(12 * 2**30) + "\n")
    check(mc.cgroup_mem_limit(proc, root) == 10 * 2**30, "v2: the smallest of leaf high and parent high")
print("cgroup_test: " + ("all checks passed" if not bad else f"{bad} FAILED"))
sys.exit(1 if bad else 0)
# ==== end: cgroup_test ====
# ==== case: long_prompt_ub_check_test ====
#!/usr/bin/env python3
"""TEST-1619: tools/long_prompt_ub_check.py with a fake llama-server (answers /health and /completion; its answer depends on its own -ub). No model, no GPU.
   python3 tests/long_prompt_ub_check_test.py"""
import json, os, stat, subprocess, sys, tempfile, shutil, atexit
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)
tmp = tempfile.mkdtemp(); atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))
fake = os.path.join(tmp, "fake-llama-server")
open(fake, "w").write('''#!/usr/bin/env python3
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
A = sys.argv; port = int(A[A.index("--port") + 1]); ub = int(A[A.index("-ub") + 1]); mode = os.environ["FAKE_MODE"]
if os.environ.get("FAKE_ENV_LOG"): open(os.environ["FAKE_ENV_LOG"], "a").write("%d %s\\n" % (ub, os.environ.get("MOE_CACHE_GPU_MIN_TOKENS", "-")))   # one line per server start
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        long_ = len(req["prompt"].split()) > 3000
        toks = [11, 12, 13, 14, 15, 16, 17, 18]
        text = " Paris. The capital of Germany"
        if mode == "garbage_4096" and ub == 4096: toks, text = [7] * 8, "......."
        if mode == "differs_4096" and ub == 4096 and long_: toks, text = [11, 12, 13, 14, 15, 16, 17, 99], " Paris. The capital of Spain"
        if mode == "count_2048_only" and long_: toks, text = ([31, 32, 33, 34, 35, 36, 37, 38], " 41, 42, 43, 44, 45, 46, 47, 48") if ub == 2048 else ([11, 12, 13, 14, 15, 16, 17, 18], " Paris. The capital of Germany")
        blk_off = os.environ.get("MOE_CACHE_GPU_MIN_TOKENS") == "0"
        if os.environ.get("FAKE_BISECT_BLOCKLINE") and not blk_off: print("moe-cache: long-prompt block for 7000 tokens: uploading whole expert tensors (shown once)", flush=True)
        if (mode == "bisect_block" and ub == 4096 and not blk_off) or (mode == "bisect_llama" and ub == 4096) or (mode == "bisect_c" and ub == 2048) or mode == "garbage_4096_2048" or (mode == "bisect_b" and blk_off): toks, text = [7] * 8, "......."
        if mode == "loop_4096" and ub == 4096 and long_: toks, text = [7, 8, 7, 8, 7, 8, 7, 8], " log log log log.: log log log log.:"
        if mode == "count_both_differ" and long_: toks, text = ([31, 32, 33, 34, 35, 36, 37, 38], " 41, 42, 43, 44, 45, 46, 47, 48") if ub == 2048 else ([31, 32, 33, 34, 35, 36, 37, 99], " 41, 42, 43, 44, 45, 46, 47, 49")
        n = 7000 if long_ else 5
        if os.environ.get("FAKE_BLOCKS"):
            nb = {"ok": 23 if not long_ else 23 * (-(-7000 // ub)), "probe_only": 23 if not long_ else 0, "short": 23 if not long_ else 23}[os.environ["FAKE_BLOCKS"]]
            print("moe-cache: VRAM: min free 100 MiB of 200 MiB; %d long-prompt blocks, compute median 1 ms" % nb, flush=True)
            if os.environ.get("FAKE_FALLBACK") and long_: print("moe-cache: long-prompt blocks run on the CPU instead of the GPU: 3 so far (latest reason: no memory)", flush=True)
        body = json.dumps({"content": text, "tokens": toks, "timings": {"prompt_n": n if mode != "short_prompt" else 100}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
HTTPServer(("127.0.0.1", port), H).serve_forever()
''')
os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
tool = os.path.join(HERE, "tools", "long_prompt_ub_check.py")
model = os.path.join(tmp, "m.gguf"); open(model, "w").write("x")
def run(mode, blocks=None, fallback=False, require=False):
    env = dict(os.environ, FAKE_MODE=mode)
    if blocks: env["FAKE_BLOCKS"] = blocks
    if fallback: env["FAKE_FALLBACK"] = "1"
    r = subprocess.run([sys.executable, tool, "--llama-server", fake, "--model", model, "--load-timeout", "30"] + (["--gpu", "--require-block"] if require else []), env=env, capture_output=True, text=True, timeout=240)
    return r.returncode, r.stdout + r.stderr
import importlib.util
_sp = importlib.util.spec_from_file_location("lpc", tool); lpc = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(lpc)
L_PROBE = "njae: VRAM: min free 1 MiB of 2 MiB; 23 long-prompt blocks, compute median 1 ms"
check(lpc.parse_blocks(L_PROBE + "\n" + L_PROBE.replace("23", "46")) == [23, 46], "parse_blocks: per-prompt counts in order")
check(lpc.block_problems(L_PROBE, 4351, 4096), "block_problems: the probe line alone fails (M1)")
check(lpc.block_problems(L_PROBE + "\n" + L_PROBE.replace("23", "46"), 4351, 4096) == [], "block_problems: 46 blocks for 4351 tokens at -ub 4096 (2 micro-batches x 23): pass")
check(lpc.block_problems(L_PROBE + "\n" + L_PROBE.replace("23", "23"), 4351, 4096), "block_problems: 23 blocks for a 2-micro-batch prompt: fail")
check(lpc.block_problems(L_PROBE + "\n" + L_PROBE.replace("23", "69") + "\nnjae: long-prompt blocks run on the CPU instead of the GPU: 3 so far", 4351, 2048), "block_problems: a fallback line fails even with enough blocks")
rc, out = run("good", blocks="ok", require=True); check(rc == 0 and "plugin exit summary" not in out and "(probe, long)" in out, f"--require-block: probe + long counts as expected: pass (rc {rc})")
rc, out = run("good", blocks="probe_only", require=True); check(rc == 1 and "GPU blocks, expected at least" in out, f"--require-block: only the probe ran blocks (long prompt on the CPU): FAIL (rc {rc})")
rc, out = run("good", blocks="ok", fallback=True, require=True); check(rc == 1 and "instead of the GPU" in out, f"--require-block: a fallback line: FAIL (rc {rc})")
rc, out = run("good"); check(rc == 0 and "long_prompt_ub_check: ok" in out and "-ub 4096" in out, f"readable answers at -ub 2048 and 4096: pass (rc {rc})")
rc, out = run("garbage_4096"); check(rc == 1 and "-ub 4096" in out and "FAILED" in out, f"garbage only at -ub 4096: fails (rc {rc})")
rc, out = run("differs_4096"); check(rc == 0 and "no -ub value continued the count" in out and "long_prompt_ub_check: ok" in out, f"another readable long-prompt answer only at -ub 4096, no count anywhere: a note, not a failure (owner 12-21 same meaning) (rc {rc})")
rc, out = run("count_2048_only"); check(rc == 1 and "continues the count at some -ub values and not at others" in out, f"M1: the count at -ub 2048 and a readable non-count at 4096 (another meaning): fails (rc {rc})")
rc, out = run("loop_4096"); check(rc == 1 and "a loop of" in out, f"M1: a two-word loop ('log log log log.:') at -ub 4096 fails (rc {rc})")
rc, out = run("count_both_differ"); check(rc == 0 and "all of them are readable and mean the same" in out, f"the count at both -ub values with a different tail: a note, passes (rc {rc})")
rc, out = run("good"); check(rc == 0 and "no -ub value continued the count" in out and "mean the same" not in out, f"no -ub continues the count: a note only, no 'mean the same' note (L2) (rc {rc})")
def run_rc(mode, extra):
    r = subprocess.run([sys.executable, tool, "--llama-server", fake, "--model", model, "--load-timeout", "30"] + extra, env=dict(os.environ, FAKE_MODE=mode), capture_output=True, text=True, timeout=240)
    return r.returncode, r.stdout + r.stderr
rc, out = run_rc("good", ["--require-count"]); check(rc == 1 and "--require-count" in out, f"L1: --require-count fails when no -ub continued the count (rc {rc})")
rc, out = run_rc("count_both_differ", ["--require-count"]); check(rc == 0, f"L1: --require-count passes when the count continues at both (rc {rc})")
rc, out = run("garbage_4096"); check("readable" not in out, f"L-a: no 'readable' note when an answer was garbage (rc {rc})")
rc, out = run("short_prompt"); check(rc == 1 and "did not exercise the path" in out, f"a prompt not longer than one chunk is reported, not passed (rc {rc})")
# TEST-1643: started from a background job (SIGINT ignored), the tool must still stop its server at once (it waited 60 s per start before)
import time as _t, signal as _sg
_t0 = _t.time()
r_ = subprocess.run([sys.executable, tool, "--llama-server", fake, "--model", model, "--load-timeout", "30"], env=dict(os.environ, FAKE_MODE="good"), capture_output=True, text=True, timeout=240,
                    preexec_fn=lambda: _sg.signal(_sg.SIGINT, _sg.SIG_IGN))
check(r_.returncode == 0 and _t.time() - _t0 < 40, f"TEST-1643: with SIGINT ignored in the parent the run ends in {_t.time() - _t0:.0f} s (under 40 s), rc {r_.returncode}")
# ENGINE-1616 (issue 4): --bisect-block, three arms and one reading (BISECT_TABLE)
def bisect(mode, extra=(), env_extra=None, block_line=True):
    envlog = os.path.join(tmp, "envlog_" + mode); open(envlog, "w").close()
    env = dict(os.environ, FAKE_MODE=mode, FAKE_ENV_LOG=envlog, **(env_extra or {}))
    if block_line: env["FAKE_BISECT_BLOCKLINE"] = "1"
    r = subprocess.run([sys.executable, tool, "--llama-server", fake, "--model", model, "--load-timeout", "30", "--gpu", "--bisect-block"] + list(extra), env=env, capture_output=True, text=True, timeout=240)
    return r.returncode, r.stdout + r.stderr, [l.split() for l in open(envlog).read().splitlines()]
rc, out, arms = bisect("bisect_block"); check(rc == 1 and "reading: the plugin's long-prompt GPU block at -ub 4096 gives garbage" in out, f"bisect: garbage only with the block on at 4096 -> the block (rc {rc})")
check(arms == [["4096", "-"], ["4096", "0"], ["2048", "-"]], f"bisect: arms a, b, c run in order: 4096 block on, 4096 NJAE_GPU_MIN_TOKENS=0, 2048 block on ({arms})")
rc, out, arms = bisect("bisect_llama"); check(rc == 1 and "with the plugin's long-prompt GPU block off too: not the block" in out and "llama.cpp itself" not in out, f"bisect: garbage at 4096 with and without the block -> llama.cpp at 4096 (rc {rc})")
rc, out, arms = bisect("good"); check(rc == 0 and "reading: not reproduced with these arms (all experts on the CPU" in out, f"bisect: all three clean -> not reproduced, exit 0 (rc {rc})")
rc, out, arms = bisect("bisect_c"); check(rc == 1 and "reading: -ub 2048 gives garbage and -ub 4096 does not: not the -ub 4096 effect" in out and "too" not in out.split("reading:")[-1], f"N2: garbage only at the lower -ub -> not the -ub 4096 effect, no 'too' (rc {rc})")
rc, out, arms = bisect("garbage_4096_2048"); check(rc == 1 and "reading: -ub 2048 gives garbage too: not a -ub effect" in out, f"N2: garbage at both -ub values -> not a -ub effect (rc {rc})")
rc, out, arms = bisect("good", block_line=False); check(rc == 2 and "arm a shows no sign that the plugin's long-prompt GPU block ran" in out and "-api4.dll" in out, f"F2: no plugin block line in arm a (plugin not loaded): no reading, exit 2 (rc {rc})")
rc, out, arms = bisect("bisect_block", block_line=False); check(rc == 2, f"F2: garbage but no block line in arm a: still no reading (rc {rc})")
rc, out, arms = bisect("bisect_b"); check(rc == 1 and "only the block-off arm failed: unexpected" in out, f"bisect: only the block-off arm garbage -> unexpected (rc {rc})")
rc, out, arms = bisect("bisect_block", ["--ubs", "4096,2048"]); check(arms == [["4096", "-"], ["4096", "0"], ["2048", "-"]] and rc == 1, f"bisect: --ubs 4096,2048 gives the same arm order ({arms})")
rc, out, arms = bisect("good", ["--env", "MOE_CACHE_GPU_MIN_TOKENS=64"]); check(arms == [["4096", "64"], ["4096", "0"], ["2048", "64"]], f"bisect: the user's NJAE_GPU_MIN_TOKENS=64 stays in arms a and c, arm b gets 0 ({arms})")
jpath = os.path.join(tmp, "bisect.json")
rc, out, arms = bisect("bisect_block", ["--json", jpath]); j = json.load(open(jpath))
check(j.get("mode") == "bisect-block" and sorted(j.get("arms", {})) == ["a", "b", "c"] and j.get("exit") == 1 and "the plugin's long-prompt GPU block" in j.get("reading", ""), "bisect: --json holds the mode, the three arms, the reading and the exit code")
r = subprocess.run([sys.executable, tool, "--llama-server", fake, "--model", model, "--bisect-block"], env=dict(os.environ, FAKE_MODE="good"), capture_output=True, text=True, timeout=60)
check(r.returncode == 2 and "needs --gpu" in r.stderr, f"bisect: without --gpu: exit 2 and says why (rc {r.returncode})")
r = subprocess.run([sys.executable, tool, "--llama-server", fake, "--model", model, "--gpu", "--bisect-block", "--ubs", "4096"], env=dict(os.environ, FAKE_MODE="good"), capture_output=True, text=True, timeout=60)
check(r.returncode == 2 and "two different -ub values" in r.stderr, f"bisect: one -ub value: exit 2 and says why (rc {r.returncode})")
_env0 = dict(os.environ)
class _A: pass
_a = _A(); _a.ubs = "2048,4096"; _a.gpu = True; _a.llama_server = "x"; _a.model = "m"; _a.ctx = 8192; _a.extra = []; _a.load_timeout = 1; _a.long_tokens = 10; _a.post_timeout = 1; _a.json = None
_seen = []
def _fake_run(server, model, ub, ctx, extra, lt, gpu, env, lng, pt):
    _seen.append((ub, dict(env)))
    return {"ub": ub, "start_check": (True, ""), "long": {"judge": (True, ""), "loop": False, "prompt_tokens": 7000, "text": "ok"}, "block_ran": True}
check(lpc.bisect_block(_a, {"K": "v"}, run=_fake_run) == 0 and dict(os.environ) == _env0 and _seen[1][1] == {"K": "v", "MOE_CACHE_GPU_MIN_TOKENS": "0"} and _seen[0][1] == {"K": "v"},
      "bisect: os.environ unchanged; each arm gets its own env dict (in process)")
_ok_r = {"start_check": (True, ""), "long": {"judge": (True, ""), "loop": False}, "block_ran": True}
def _raise_run(server, model, ub, *x):
    if ub == 2048: raise TimeoutError("timed out")
    return _fake_run(server, model, ub, *x)
_rc_ = lpc.bisect_block(_a, {}, run=_raise_run)
check(_rc_ == 2, f"F1: an arm that raises (a timeout) is no reading, exit 2, not 'garbage found' (rc {_rc_})")
check(lpc.bisect_reading({"a": {"error": "server exited with 1"}, "b": _ok_r, "c": _ok_r}, 4096, 2048) == ("arm a did not run (server exited with 1): no reading", 2), "bisect: an arm that did not run: no reading, exit 2")
r = subprocess.run([sys.executable, tool, "--llama-server", os.path.join(tmp, "nope"), "--model", model], capture_output=True, text=True)
check(r.returncode == 2, "missing server: exit 2")
print("\nlong prompt ub check tests: " + ("all passed" if not fails else f"{len(fails)} FAILED")); sys.exit(1 if fails else 0)
# ==== end: long_prompt_ub_check_test ====
