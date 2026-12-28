#!/usr/bin/env python3
"""MEM-1387: the launcher sets LLAMA_NO_MMAP_PREFETCH=1 for the server on Windows only; the user's own value (also 0) wins; --exact leaves it unset. Mocked machine, no model, no PC."""
import contextlib, io, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc   # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
GIB = 2 ** 30
FAILS = []
def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c: FAILS.append(w)
class M(mc.Machine):
    def __init__(self, windows): self._w = windows
    @property
    def windows(self): return self._w
    def mem_for_server(self, r): return 17 * GIB
    def mem_available(self): return 17 * GIB
    def mem_total(self): return 31 * GIB
    def mem_cap(self): return 27 * GIB
    def cgroup_limit(self): return None
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"
OUT = [""]
def get(args, win, stock=False, ls="llama-server"):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", stock, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "LLAMA_NO_MMAP_PREFETCH"]
os.environ.pop("LLAMA_NO_MMAP_PREFETCH", None)
T = tempfile.mkdtemp(); PL = os.path.join(T, "llama-server")
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097 built in, switches all off\n")
check(get([], True, ls=PL) == ["1"] and "no whole-file prefetch" in OUT[0], "Windows, server with patch 0097: set, and the plan line is shown")
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0096 built in, switches all off\n")
check(get([], True, ls=PL) == ["1"] and "no whole-file prefetch" not in OUT[0], "Windows, patched server without 0097: set (harmless), no plan line")
os.remove(os.path.join(T, "PATCHES-moe-cache.txt"))
check(get([], True, ls=PL) == ["1"] and "no whole-file prefetch" not in OUT[0], "Windows, official server (no note): set (harmless), no plan line")
check(get([], True) == ["1"], "Windows default: LLAMA_NO_MMAP_PREFETCH=1")
check(get([], True, stock=True) == ["1"], "Windows, stock engine: also set (the kit's llama.cpp has the patch)")
check(get([], False) == [], "Linux: unchanged (not set)")
check(get(["--exact"], True) == [], "Windows --exact: not set")
os.environ["LLAMA_NO_MMAP_PREFETCH"] = "0"
check(get([], True) == [], "Windows, user set 0: the launcher adds nothing (the 0 reaches the server from the environment)")
os.environ["LLAMA_NO_MMAP_PREFETCH"] = "1"
check(get([], True) == [], "Windows, user set 1: not added twice")

# LAUNCHER-1396: MOE_CACHE_PREFETCH_EXPERTS. --exact passes 0 explicitly (all platforms, plugin engines only), the user's own value wins, the plan line needs Windows + a profile file.
def get_pf(args, win, stock=False, profile="p", model="m.gguf"):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, "llama-server", "lib.so", model, profile, stock, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "MOE_CACHE_PREFETCH_EXPERTS"]
os.environ.pop("LLAMA_NO_MMAP_PREFETCH", None); os.environ.pop("MOE_CACHE_PREFETCH_EXPERTS", None)
PROF = os.path.join(T, "usage.xuse"); open(PROF, "wb").write(b"XUSE")
check(get_pf(["--exact"], True, profile=PROF) == ["0"] and "expert read-ahead" not in OUT[0], "Windows --exact: MOE_CACHE_PREFETCH_EXPERTS=0 passed, no plan line")
check(get_pf(["--exact"], False, profile=PROF) == ["0"], "Linux --exact: passed too (explicit, not left to the plugin default)")
check(get_pf(["--exact"], True, stock=True, profile=PROF) == [], "stock engine (no plugin): nothing passed")
check(get_pf([], True, profile=PROF) == [] and "expert read-ahead" in OUT[0] and PROF in OUT[0], "Windows default with a profile: the variable is left to the plugin's default (on), the plan line names the profile")
check(get_pf([], True, profile=os.path.join(T, "nope.xuse")) == [] and "expert read-ahead" not in OUT[0], "Windows, no profile yet: no plan line (nothing is planned)")
check(get_pf([], False, profile=PROF) == [] and "expert read-ahead" not in OUT[0], "Linux default: nothing passed, no plan line (off by default there)")
check(get_pf([], True, stock=True, profile=PROF) == [] and "expert read-ahead" not in OUT[0], "Windows stock engine: no plan line")
os.environ["MOE_CACHE_PREFETCH_EXPERTS"] = "0"
check(get_pf([], True, profile=PROF) == [] and "expert read-ahead" not in OUT[0], "Windows, user set 0: no plan line")
check(get_pf(["--exact"], True, profile=PROF) == [], "--exact, user set the variable: not added twice (the user's value reaches the server)")
os.environ["MOE_CACHE_PREFETCH_EXPERTS"] = "1"
check(get_pf(["--exact"], True, profile=PROF) == [], "--exact, user set 1: the user's word wins")
os.environ.pop("MOE_CACHE_PREFETCH_EXPERTS", None)
# owner 2026-12-06 "only when the file fits RAM": the plugin decides, the launcher does not predict (critic 2026-12-06): the same one line for a small and a huge model file, no "off" line
def sparse(name, gib):
    pth = os.path.join(T, name)
    with open(pth, "wb") as f: f.truncate(int(gib * GIB))
    return pth
M35 = sparse("m35.gguf", 20.2); M47 = sparse("m47.gguf", 47)
for nm, mdl, extra in (("35B-like file", M35, ["--max-ram", "29"]), ("47 GiB file", M47, ["--max-ram", "29"]), ("47 GiB file, --max-ram 0", M47, ["--max-ram", "0"]), ("47 GiB file, --max-ram 100", M47, ["--max-ram", "100"])):
    get_pf(extra, True, profile=PROF, model=mdl)
    check("when the model file fits the RAM limit" in OUT[0] and "plugin prints its decision" in OUT[0] and "read-ahead: off" not in OUT[0] and "does not wait" not in OUT[0], nm + ": one line, no prediction")
for val, on in (("0", False), ("00", False), ("-1", False), (" OFF ", False), ("No", False), ("false", False), ("1", True), ("2", True), ("on", True), ("TRUE", True), ("junk", True), ("", True)):
    os.environ["MOE_CACHE_PREFETCH_EXPERTS"] = val
    get_pf([], True, profile=PROF)
    check(("expert read-ahead" in OUT[0]) == on, "launcher line for MOE_CACHE_PREFETCH_EXPERTS=%r is %s (as the plugin reads it)" % (val, "shown" if on else "not shown"))
os.environ.pop("MOE_CACHE_PREFETCH_EXPERTS", None)
# ENGINE-1569 (owner 2026-12-19 "Turn AVX512 by default"): patch 0108 is on by default inside llama.cpp; --exact passes GGML_IQ_AVX512=0 (all platforms, both engines),
# the user's own value wins, the plan line only where the server carries 0108.
def get_iq(args, win, stock=False, ls="llama-server"):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", stock, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "GGML_IQ_AVX512"]
os.environ.pop("GGML_IQ_AVX512", None)
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097,0108 built in\n")
check(get_iq([], True, ls=PL) == [] and "AVX-512 IQ" not in OUT[0], "default (Windows): GGML_IQ_AVX512 not passed (llama.cpp's own default, on), no launcher line")
check(get_iq([], False, ls=PL) == [], "default (Linux): not passed")
check(get_iq(["--exact"], True, ls=PL) == ["0"] and "AVX-512 IQ kernels off" in OUT[0], "--exact, server with 0108: GGML_IQ_AVX512=0 and the plan line")
check(get_iq(["--exact"], False, ls=PL, stock=True) == ["0"], "--exact, Linux stock engine: also 0 (the kernels are in llama.cpp, not the plugin)")
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097 built in\n")
check(get_iq(["--exact"], True, ls=PL) == ["0"] and "AVX-512 IQ" not in OUT[0], "--exact, server without 0108: 0 passed (harmless), no plan line")
os.environ["GGML_IQ_AVX512"] = "1"
check(get_iq(["--exact"], True, ls=PL) == [], "--exact, user set 1, server without 0108: the user's word wins (nothing added)")
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097,0108 built in\n")
check(get_iq(["--exact"], True, ls=PL) == [] and "your GGML_IQ_AVX512='1' is kept" in OUT[0], "--exact, user set 1, server with 0108: nothing added and the plan line says the user's value is kept (R22)")
check(get_iq([], True, ls=PL) == [] and "AVX-512 IQ" not in OUT[0], "no --exact, user set 1: nothing added, no launcher line (llama.cpp prints its own)")
os.environ.pop("GGML_IQ_AVX512", None)
# PREFILL-1786: --exact passes MOE_CACHE_TOKEN_SLICE=0 (plugin engines only); the user's own value wins; the default leaves it to the plugin (on)
def get_ts(args, stock=False):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", stock, "off", M(False))[3]
    return [v for k, v in e if k == "MOE_CACHE_TOKEN_SLICE"]
os.environ.pop("MOE_CACHE_TOKEN_SLICE", None)
check(get_ts(["--exact"]) == ["0"], "--exact: MOE_CACHE_TOKEN_SLICE=0 passed")
check(get_ts([]) == [], "default: token slices left to the plugin (on)")
check(get_ts(["--exact"], stock=True) == [], "--exact, stock engine (no plugin): nothing passed")
os.environ["MOE_CACHE_TOKEN_SLICE"] = "1"
check(get_ts(["--exact"]) == [], "--exact, user set 1: the user's word wins")
os.environ.pop("MOE_CACHE_TOKEN_SLICE", None)
# ENGINE-1757 (patch 0118): --exact passes GGML_K_AVX512=0 the same way (all platforms, both engines), the user's own value wins, the plan line only with 0118.
def get_k(args, win, stock=False, ls="llama-server"):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", stock, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "GGML_K_AVX512"]
os.environ.pop("GGML_K_AVX512", None)
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097,0108,0118 built in\n")
check(get_k([], True, ls=PL) == [] and "Q4_K/Q6_K" not in OUT[0], "K: default: GGML_K_AVX512 not passed (llama.cpp's own start pick), no launcher line")
check(get_k(["--exact"], True, ls=PL) == ["0"] and "AVX-512 Q4_K/Q6_K/IQ4_XS/MXFP4 kernels off" in OUT[0], "K: --exact, server with 0118: GGML_K_AVX512=0 and the plan line")
check(get_k(["--exact"], False, ls=PL, stock=True) == ["0"], "K: --exact, Linux stock engine: also 0")
check(get_iq(["--exact"], True, ls=PL) == ["0"] and "AVX-512 IQ kernels off" in OUT[0], "K: with 0118 too, GGML_IQ_AVX512 still gets 0 and its own line")
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097,0108 built in\n")
check(get_k(["--exact"], True, ls=PL) == ["0"] and "Q4_K/Q6_K" not in OUT[0], "K: --exact, server without 0118: 0 passed (harmless), no plan line")
os.environ["GGML_K_AVX512"] = "1"
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b12969 + moe-cache patches 0004,0097,0108,0118 built in\n")
check(get_k(["--exact"], True, ls=PL) == [] and "your GGML_K_AVX512='1' is kept" in OUT[0], "K: --exact, user set 1, server with 0118: nothing added and the line says the user's value is kept")
check(get_k([], True, ls=PL) == [] and "Q4_K/Q6_K" not in OUT[0], "K: no --exact, user set 1: nothing added, no launcher line")
os.environ.pop("GGML_K_AVX512", None)
# SERVER-1743 (patch 0119): checkpoints at tool turns: a start line by default, --exact passes LLAMA_CKPT_TOOL_TURNS=0, the user's value wins, nothing without 0119
def get_ct(args, win, ls=PL):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", False, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "LLAMA_CKPT_TOOL_TURNS"]
os.environ.pop("LLAMA_CKPT_TOOL_TURNS", None)
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b13565 + moe-cache patches 0004,0108,0111,0119 built in\n")
check(get_ct([], True) == [] and "checkpoints at tool turns: an agent conversation" in OUT[0], "CT: default with 0119: nothing passed, the start line")
check(get_ct([], False) == [] and "patch 0119, default on" in OUT[0], "CT: default on Linux too")
check(get_ct(["--exact"], True) == ["0"] and "--exact: checkpoints as in llama.cpp" in OUT[0], "CT: --exact: LLAMA_CKPT_TOOL_TURNS=0 and its line")
os.environ["LLAMA_CKPT_TOOL_TURNS"] = "1"
check(get_ct(["--exact"], True) == [] and "your LLAMA_CKPT_TOOL_TURNS='1' is kept" in OUT[0], "CT: --exact, user set 1: kept, and the line says so")
os.environ.pop("LLAMA_CKPT_TOOL_TURNS", None)
open(os.path.join(T, "PATCHES-moe-cache.txt"), "w").write("llama.cpp b13565 + moe-cache patches 0004,0108,0111 built in\n")
check(get_ct(["--exact"], True) == [] and "tool turns" not in OUT[0], "CT: server without 0119: nothing passed, no line")
# ENGINE-1767 (main's ruling 12-27): --exact passes MOE_CACHE_CCD_SPLIT=0 (the plugin's CCD split, default pinned on 2+ L3 groups), the user's value wins; no patch-line condition
def get_ccd(args, win, stock=False, ls="llama-server"):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", stock, "off", M(win))[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "MOE_CACHE_CCD_SPLIT"]
os.environ.pop("MOE_CACHE_CCD_SPLIT", None)
check(get_ccd([], True, ls=PL) == [] and "CCD split" not in OUT[0], "CCD: default: MOE_CACHE_CCD_SPLIT not passed (the plugin's own default), no launcher line")
check(get_ccd(["--exact"], True, ls=PL) == ["0"] and "the expert executor's CCD split off (MOE_CACHE_CCD_SPLIT=0" in OUT[0], "CCD: --exact: MOE_CACHE_CCD_SPLIT=0 and the plan line")
check(get_ccd(["--exact"], False, ls=PL) == ["0"], "CCD: --exact on Linux too")
check(get_ccd(["--exact"], False, ls=PL, stock=True) == ["0"] and "CCD split" not in OUT[0], "CCD: --exact, stock engine: 0 passed (harmless, no plugin), no line about an executor that does not run")
os.environ["MOE_CACHE_CCD_SPLIT"] = "pinned"
check(get_ccd(["--exact"], True, ls=PL) == [] and "your MOE_CACHE_CCD_SPLIT='pinned' is kept" in OUT[0], "CCD: --exact, user set pinned: nothing added and the line says the user's value is kept")
check(get_ccd([], True, ls=PL) == [] and "CCD split" not in OUT[0], "CCD: no --exact, user set it: nothing added, no launcher line")
os.environ.pop("MOE_CACHE_CCD_SPLIT", None)
print("no_mmap_prefetch_env_test: " + ("FAIL" if FAILS else "PASS")); sys.exit(1 if FAILS else 0)
