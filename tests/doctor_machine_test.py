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
