#!/usr/bin/env python3
"""ENGINE-1873 P9a: the L3 engine launcher flags (--l3-hot, --l3-nta, --l3-cat, --large-pages, --ccd-wa) set their plugin variables, opt-in only; --exact refuses
them and keeps a value you set; --l3-nta needs --l3-hot; nothing changes without a flag (the plan goldens stay byte-identical); the flags are hidden from usage.
Mocked machine, no model, no PC."""
import contextlib, io, os, sys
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
check(base == {} and "MOE_CACHE_L3" not in OUT[0] and "NJAE_L3" not in OUT[0] and "--l3-" not in OUT[0], "no flag: no variable and no line (default plan unchanged)")
check(get(["--l3-hot"]) == {"MOE_CACHE_L3_HOT": "1"} and "--l3-hot: NJAE_L3_HOT=1" in OUT[0] and "not measured" in OUT[0], "--l3-hot sets NJAE_L3_HOT=1 with a line")
check(get(["--l3-hot", "--l3-nta", "--l3-pf", "--l3-cat", "--large-pages", "--ccd-wa"]) == {v: "1" for v in VARS}, "every flag sets its variable")
check(get(["--l3-nta"]) == {} and "needs --l3-hot" in OUT[0], "--l3-nta alone is refused (needs the hot set)")
check(get(["--l3-pf"]) == {} and "--l3-pf not used: it needs --l3-hot" in OUT[0], "--l3-pf alone is refused (needs the hot set)")
check(get(["--l3-hot", "--l3-pf"]) == {"MOE_CACHE_L3_HOT": "1", "MOE_CACHE_L3_PF": "1"}, "--l3-hot --l3-pf: both set")
os.environ["MOE_CACHE_L3_HOT"] = "1"
check(get(["--l3-nta"]) == {"MOE_CACHE_L3_NTA": "1"}, "--l3-nta with your NJAE_L3_HOT=1: set")
check(get(["--l3-hot"]) == {} and "NJAE_L3_HOT=1 (" in OUT[0], "--l3-hot with your NJAE_L3_HOT=1: not added twice, said")
os.environ.pop("MOE_CACHE_L3_HOT")
check(get(["--exact", "--l3-hot", "--l3-cat"]) == {} and "--exact: --l3-hot not used" in OUT[0] and "--exact: --l3-cat not used" in OUT[0], "--exact refuses the flags, with a line each")
check(get(["--exact"]) == {} and "MOE_CACHE_L3" not in OUT[0] and "NJAE_L3" not in OUT[0], "--exact with nothing set: nothing")
os.environ["MOE_CACHE_LARGE_PAGES"] = "1"
check(get(["--exact"]) == {} and "your NJAE_LARGE_PAGES='1' is kept" in OUT[0], "--exact keeps a value you set, and says so")
os.environ["MOE_CACHE_LARGE_PAGES"] = "0"
check(get(["--large-pages"]) == {} and "NJAE_LARGE_PAGES='0' is kept" in OUT[0], "your 0 wins over the flag, and is said")
os.environ.pop("MOE_CACHE_LARGE_PAGES")
check(get(["--l3-hot"], stock=True) == {} and "--l3-hot not used: the stock engine" in OUT[0], "stock engine (no plugin): nothing set, and said")
u = io.StringIO()
with contextlib.redirect_stdout(u), contextlib.redirect_stderr(u):
    try:
        mc.parse_server(["--help"])
    except SystemExit:
        pass
check("--l3-hot" not in u.getvalue() and "--large-pages" not in u.getvalue(), "hidden from the usage / help text (plan goldens unchanged)")

# ENGINE-1873 P9b: the control page's L3 tile reads the plugin snapshot's "l3" object (no object = no tile)
import types  # noqa: E402
import moe_cache_ui as ui  # noqa: E402
r = types.SimpleNamespace(snap=None, prev_snap=None, cache={}, mon=types.SimpleNamespace(add_snapshot=lambda t, s: None))
ui.Runner.take_snapshot(r, {"hits": 1, "misses": 1})
check("l3" not in r.cache, "control page: no l3 object in the snapshot, no l3 entry")
ui.Runner.take_snapshot(r, {"hits": 2, "misses": 2, "l3": {"hot": 1, "nta": 0, "cat": 1, "hot_experts": 40, "hot_bytes": 50 << 20, "budget": 52 << 20,
                                                          "bytes_resident": 750, "bytes_mapped": 250, "bytes_hot": 300}})
l3 = r.cache.get("l3") or {}
check(l3.get("hot") is True and l3.get("experts") == 40 and abs((l3.get("share") or 0) - 0.3) < 1e-9 and l3.get("cat") is True and l3.get("nta") is False,
      f"control page: hot set size, share of expert bytes 300 / 1000, way split ({l3})")
ui.Runner.take_snapshot(r, {"hits": 3, "misses": 3, "l3": {"hot": 1, "hot_experts": 5, "hot_bytes": 1}})
check(r.cache["l3"]["share"] is None, "control page: no byte counts (NJAE_STATS off): share not recorded, not 0")
html = open(os.path.join(HERE, "..", "ui", "index.html"), encoding="utf-8").read()
check('id="s-l3-box" hidden' in html and "c.l3.share" in html, "control page: the L3 tile exists, hidden unless the hot set is on")
print("l3_flags_test: " + ("FAIL %d" % len(FAILS) if FAILS else "OK"))
sys.exit(1 if FAILS else 0)
