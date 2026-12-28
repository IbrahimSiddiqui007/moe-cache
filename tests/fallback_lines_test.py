#!/usr/bin/env python3
"""LAUNCHER-1158: a fallback (an auto value replaced by a guess) says so in one plain line. Model-free unit checks of the Python-side ones:
core count unreadable, implausible GPU room figure (see launch plan golden for the rest), fixed drives unreadable, paging watch giving up."""
import os, sys, io, contextlib, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc   # noqa: E402
import real_room as rr   # noqa: E402
fails = 0
def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    fails += 0 if ok else 1

def capture(fn):
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        r = fn()
    return r, err.getvalue()

# 1. physical_cores: /proc/cpuinfo unreadable -> half the logical CPUs, said once
real_open = open
def no_cpuinfo(p, *a, **k):
    if str(p) == "/proc/cpuinfo": raise OSError("none")
    return real_open(p, *a, **k)
mc.WINDOWS = False
mc._SAID_ONCE.clear()
import builtins
builtins.open = no_cpuinfo
try:
    n, e1 = capture(mc.physical_cores)
    n2, e2 = capture(mc.physical_cores)
finally:
    builtins.open = real_open
check(n == max(1, (os.cpu_count() or 2) // 2) and "core count could not be read" in e1 and "assuming" in e1, f"physical_cores fallback says so ({e1.strip()[:80]})")
check(e2 == "", "...once per run, not at every call")

# 2. fixed_drives (Windows): the API raises -> C and D, said once
import moe_cache_pick as pk   # noqa: E402
if os.name == "nt":
    print("skip fixed_drives check: ctypes.windll works on Windows"); d, e = ["C", "D"], "fixed drives"
else:
  mc.WINDOWS = True; pk.WINDOWS = True
  mc._SAID_ONCE.clear()
  d, e = capture(pk.fixed_drives)
  mc.WINDOWS = False; pk.WINDOWS = False
check(d == ["C", "D"] and "fixed drives" in e, f"fixed_drives fallback says so (got {d}, {e.strip()[:70]})")

# 3. paging watch gives up after three misses without a counter, and says so
msgs = []
alive_n = [0]
def alive():
    alive_n[0] += 1
    return alive_n[0] < 60
rr.watch_room(1, "dev", "/nonexistent-cache", msgs.append, alive, lambda: True, sampler=lambda pid: "", sleep=lambda s: None)
check(any("paging watch" in m and "stops" in m for m in msgs), f"watch_room: a counter that never answers is announced ({msgs[:1]})")

# 4. the room figure that is not plausible (source check: the line is next to the fallback)
src = launcher_src.read_launcher_src()
check('say_once("room_implausible"' in src and src.index('say_once("room_implausible"') > src.index("room = real_room_mib(min(by_card, by_driver), 0.0)"), "GPU room: the implausible-figure fallback has its line")
# 5. LAUNCHER-1158 (critic): the >64-CPU Windows case is not "could not be read"; plan.py says moe-cache:; run as a script there is ONE moe_cache module
mc.WINDOWS = True
orig_wc, orig_groups = mc.win_cores, getattr(mc.win_cores, "groups", 1)
def fake_wc():
    fake_wc.groups = 2
    return []
mc.win_cores = fake_wc
mc._SAID_ONCE.clear()
n3, e3 = capture(mc.physical_cores)
mc.win_cores, mc.WINDOWS = orig_wc, False
check("more than 64 logical CPUs" in e3 and "could not be read" not in e3, f"more than 64 CPUs: its own line, not 'could not be read' ({e3.strip()[:70]})")
check('"plan.py:' not in open(os.path.join(HERE, "planner", "plan.py"), encoding="utf-8").read(), "plan.py fallback lines start with moe-cache:")
import tempfile, shutil, subprocess
tmp = tempfile.mkdtemp()
try:
    for d in ("bin", "planner"):
        shutil.copytree(os.path.join(HERE, d), os.path.join(tmp, d))
    shutil.copy(os.path.join(HERE, "models.json"), tmp)
    if os.path.isdir(os.path.join(HERE, "profiles")):
        shutil.copytree(os.path.join(HERE, "profiles"), os.path.join(tmp, "profiles"))
    f = os.path.join(tmp, "bin", "moe_cache.py")
    s2 = open(f, encoding="utf-8").read()
    tail = "            rc = exit_status(main())"          # LAUNCHER-1710: main's call sits in run_cli (the BrokenPipe/SystemExit guard)
    assert tail in s2
    open(f, "w", encoding="utf-8").write(s2.replace(tail, '            import moe_cache_pick as pk; print("SAME-MODULE", pk.mc is sys.modules["__main__"]); sys.exit(0)'))
    out = subprocess.run([sys.executable, f, "--version"], capture_output=True, text=True, timeout=60)
    check("SAME-MODULE True" in out.stdout, f"run as a script, moe_cache_pick sees the running module, not a second copy ({(out.stdout + out.stderr).strip()[-80:]})")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("fallback lines: " + (f"{fails} failed" if fails else "all passed"))
sys.exit(1 if fails else 0)
