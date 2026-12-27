#!/usr/bin/env python3
"""ENGINE-1873 P9a: the L3 engine launcher flags (--l3-hot, --l3-nta, --l3-cat, --large-pages, --ccd-wa) set their plugin variables, opt-in only; --exact refuses
them and keeps a value you set; --l3-nta needs --l3-hot; nothing changes without a flag (the plan goldens stay byte-identical); the flags are hidden from usage.
Mocked machine, no model, no PC."""
import contextlib, io, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc   # noqa: E402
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
VARS = [v for _, _, v, _ in mc.L3_FLAGS]
OUT = [""]
def get(args, stock=False):
    a, _, _ = mc.parse_server(["m.gguf", "--no-pin"] + args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        e = mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", stock, "off", M())[3]
    OUT[0] = buf.getvalue()
    return {k: v for k, v in e if k in VARS}
for v in VARS:
    os.environ.pop(v, None)
base = get([])
check(base == {} and "MOE_CACHE_L3" not in OUT[0] and "--l3-" not in OUT[0], "no flag: no variable and no line (default plan unchanged)")
check(get(["--l3-hot"]) == {"MOE_CACHE_L3_HOT": "1"} and "--l3-hot: MOE_CACHE_L3_HOT=1" in OUT[0] and "not measured" in OUT[0], "--l3-hot sets MOE_CACHE_L3_HOT=1 with a line")
check(get(["--l3-hot", "--l3-nta", "--l3-cat", "--large-pages", "--ccd-wa"]) == {v: "1" for v in VARS}, "every flag sets its variable")
check(get(["--l3-nta"]) == {} and "needs --l3-hot" in OUT[0], "--l3-nta alone is refused (needs the hot set)")
os.environ["MOE_CACHE_L3_HOT"] = "1"
check(get(["--l3-nta"]) == {"MOE_CACHE_L3_NTA": "1"}, "--l3-nta with your MOE_CACHE_L3_HOT=1: set")
check(get(["--l3-hot"]) == {} and "MOE_CACHE_L3_HOT=1 (" in OUT[0], "--l3-hot with your MOE_CACHE_L3_HOT=1: not added twice, said")
os.environ.pop("MOE_CACHE_L3_HOT")
check(get(["--exact", "--l3-hot", "--l3-cat"]) == {} and "--exact: --l3-hot not used" in OUT[0] and "--exact: --l3-cat not used" in OUT[0], "--exact refuses the flags, with a line each")
check(get(["--exact"]) == {} and "MOE_CACHE_L3" not in OUT[0], "--exact with nothing set: nothing")
os.environ["MOE_CACHE_LARGE_PAGES"] = "1"
check(get(["--exact"]) == {} and "your MOE_CACHE_LARGE_PAGES='1' is kept" in OUT[0], "--exact keeps a value you set, and says so")
os.environ["MOE_CACHE_LARGE_PAGES"] = "0"
check(get(["--large-pages"]) == {} and "MOE_CACHE_LARGE_PAGES='0' is kept" in OUT[0], "your 0 wins over the flag, and is said")
os.environ.pop("MOE_CACHE_LARGE_PAGES")
check(get(["--l3-hot"], stock=True) == {}, "stock engine (no plugin): nothing")
u = io.StringIO()
with contextlib.redirect_stdout(u), contextlib.redirect_stderr(u):
    try:
        mc.parse_server(["--help"])
    except SystemExit:
        pass
check("--l3-hot" not in u.getvalue() and "--large-pages" not in u.getvalue(), "hidden from the usage / help text (plan goldens unchanged)")
print("l3_flags_test: " + ("FAIL %d" % len(FAILS) if FAILS else "OK"))
sys.exit(1 if FAILS else 0)
