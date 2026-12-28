#!/usr/bin/env python3
"""PREFILL-093 (patch 0111): the launcher's start line for llama.cpp's idle-slot keep (on by default in the kit), and --exact sets LLAMA_IDLE_KEEP_UNCACHED=0
(stock) unless the user set it. Only where the server carries patch 0111. Mocked machine, no model, no PC.
   python3 tests/idle_keep_env_test.py"""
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
    @property
    def windows(self): return False
    def mem_for_server(self, r): return 17 * GIB
    def mem_available(self): return 17 * GIB
    def mem_total(self): return 31 * GIB
    def mem_cap(self): return 27 * GIB
    def cgroup_limit(self): return None
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"
OUT = [""]
def get(args, ls, stock=False):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, ls, "lib.so", "m.gguf", "p", stock, "off", M())[3]
    OUT[0] = buf.getvalue()
    return [v for k, v in e if k == "LLAMA_IDLE_KEEP_UNCACHED"]
os.environ.pop("LLAMA_IDLE_KEEP_UNCACHED", None)
T = tempfile.mkdtemp(); PL = os.path.join(T, "llama-server")
NOTE = os.path.join(T, "PATCHES-moe-cache.txt")
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0108,0111 built in, switches all off\n")
check(get([], PL) == [] and "idle slots: a conversation too big for --cache-ram stays in the KV cache" in OUT[0] and "--exact" in OUT[0],
      "default, server with 0111: nothing set (on in the build), one start line naming the off switch and --exact")
check(get([], PL, stock=True) == [] and "idle slots:" in OUT[0], "stock engine with the kit's llama.cpp: the same line (the patch is in the server, not the plugin)")
check(get(["--exact"], PL) == ["0"] and "--exact: idle slots as in llama.cpp (LLAMA_IDLE_KEEP_UNCACHED=0)" in OUT[0], "--exact: LLAMA_IDLE_KEEP_UNCACHED=0 and its line")
os.environ["LLAMA_IDLE_KEEP_UNCACHED"] = "0"
check(get([], PL) == [] and "your LLAMA_IDLE_KEEP_UNCACHED='0' is kept" in OUT[0], "user set 0: not added again, the line says it is kept")
check(get(["--exact"], PL) == [] and "is kept" in OUT[0], "--exact, user set it: the user's value wins, not added twice")
os.environ.pop("LLAMA_IDLE_KEEP_UNCACHED", None)
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0108 built in, switches all off\n")
check(get([], PL) == [] and "idle slots" not in OUT[0], "patched server without 0111: no line")
check(get(["--exact"], PL) == [] and "idle slots" not in OUT[0], "patched server without 0111, --exact: nothing set, no line")
os.remove(NOTE)
check(get([], PL) == [] and "idle slots" not in OUT[0], "official server (no note): no line")

# critic N3 12-23: the kit line names the default-on patches; the launcher reads the new and the old form
import types
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0108,0111 built in, switches off except 0108,0111 (on by default)\n")
check(mc.llama_patch_codes(PL) == ["0004", "0108", "0111"], f"new kit line: the patch numbers are read ({mc.llama_patch_codes(PL)})")
check(get([], PL) == [] and "idle slots: a conversation too big" in OUT[0], "new kit line: the 0111 start line is shown")
A = types.SimpleNamespace(exact=False)
check(mc.idle_keep_on(A, PL), "idle_keep_on: kit with 0111, default")
check(not mc.idle_keep_on(types.SimpleNamespace(exact=True), PL), "idle_keep_on: --exact turns it off")
os.environ["LLAMA_IDLE_KEEP_UNCACHED"] = "00"
check(not mc.idle_keep_on(A, PL), "idle_keep_on: a value starting with 0 is off (as llama.cpp reads it)")
os.environ.pop("LLAMA_IDLE_KEEP_UNCACHED")
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004,0108 built in, switches all off\n")
check(mc.llama_patch_codes(PL) == ["0004", "0108"] and not mc.idle_keep_on(A, PL), "old kit line still read; no 0111: off")
open(NOTE, "w").write("llama.cpp b13565 + moe-cache patches 0004 built in, switches off except 0108 (on by default) and more\n")
check(mc.llama_patch_codes(PL) is None, "a kit line with extra text is still refused (strict parse)")
os.remove(NOTE)
parts = (62.8, (389.4 - 62.8) / 31477)
rl, rk = mc.cache_reach_line("2048", parts, 208896), mc.cache_reach_line("2048", parts, 208896, keep_idle=True)
check("processed again when they come back" in rl and "0111" not in rl, "prompt-cache line without 0111: as before")
check("with patch 0111 one stays in the KV cache while its slot is idle" in rk, f"prompt-cache line with 0111: says the long one stays in the KV cache while idle ({rk[-160:]})")
print("all ok" if not FAILS else f"{len(FAILS)} failed")
sys.exit(1 if FAILS else 0)
