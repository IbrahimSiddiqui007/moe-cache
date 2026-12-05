#!/usr/bin/env python3
"""MEM-1387: the launcher sets LLAMA_NO_MMAP_PREFETCH=1 for the server on Windows only; the user's own value (also 0) wins; --exact leaves it unset. Mocked machine, no model, no PC."""
import contextlib, io, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc   # noqa: E402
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
print("no_mmap_prefetch_env_test: " + ("FAIL" if FAILS else "PASS")); sys.exit(1 if FAILS else 0)
