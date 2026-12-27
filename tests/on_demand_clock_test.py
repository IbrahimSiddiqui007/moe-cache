#!/usr/bin/env python3
"""LAUNCHER-1829: every interval in the on-demand listener (idle stop, idle release, start timeout, drain of a swap) runs on a clock that wall-clock
steps cannot move. On WSL2 the wall clock steps back (about 2.5 s in some 10 s windows, measured on our test PC 12-27), and NTP or a manual change can step
it either way: a wall-clock timer then unloads the model early (step forward) or late (step back). Here the wall clock (time.time) is faked to jump an hour
each way while each timer runs: it must still fire after its configured seconds of real time, and not before. No model, no server.

   python3 tests/on_demand_clock_test.py
"""
import ast, atexit, os, shutil, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="od-clock-test-")
atexit.register(lambda: shutil.rmtree(TMP, ignore_errors=True))
os.environ["XDG_CACHE_HOME"] = TMP
os.environ["XDG_CONFIG_HOME"] = TMP
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache_on_demand as od  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "tests"))
import launcher_src as _LS  # noqa: E402  (CLEANUP-1709)

fails = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({info})" if info and not ok else ""), flush=True)
    if not ok:
        fails.append(name)


real_time = time.time
MODEL = os.path.join(TMP, "M.gguf")
CHOICE = {"model": MODEL, "args": [], "env": {}}


def stepped(step_s, fn, delay=0.0):
    """Runs fn() with every wall-clock reader (time.time) seeing a jump of step_s seconds, applied `delay` s after fn starts (the step must land INSIDE
    a timer's interval: a step that is already in place when the timer starts cancels out of a wall-clock difference and proves nothing)."""
    def jump():
        time.time = lambda: real_time() + step_s
    tm = threading.Timer(delay, jump) if delay else None
    if tm:
        tm.start()
    else:
        jump()
    try:
        return fn()
    finally:
        if tm:
            tm.cancel()
        time.time = real_time


def idle_case(step_s, idle_s=1.0):
    """Seconds until the idle stop fires, or None (not within 4 x idle_s)."""
    b = od.Backend(CHOICE, launcher=[sys.executable, "-c", "pass"], idle_min=idle_s / 60, release_min=0, log=lambda m: None)
    stopped = []
    b._stop_locked = lambda reason: (stopped.append(time.monotonic()), setattr(b, "state", "idle"))
    b.state, b.active = "ready", 0                           # b.last was set by Backend() itself, in whatever clock the code under test uses
    t0 = time.monotonic()
    def go():
        threading.Thread(target=b.watch, args=(0.05,), daemon=True).start()
        while not stopped and time.monotonic() - t0 < 4 * idle_s:
            time.sleep(0.05)
    stepped(step_s, go)
    b.state = "done"
    return (stopped[0] - t0) if stopped else None


def release_case(step_s, release_s=1.0):
    """Seconds until the earlier idle stage (the cache's RAM goes back) fires, with a long idle stop that must not fire."""
    b = od.Backend(CHOICE, launcher=[sys.executable, "-c", "pass"], idle_min=10, release_min=release_s / 60, log=lambda m: None)
    fired, stopped = [], []
    b.idle_release = lambda: fired.append(time.monotonic())
    b._stop_locked = lambda reason: (stopped.append(reason), setattr(b, "state", "idle"))
    b.state, b.active = "ready", 0
    t0 = time.monotonic()
    def go():
        threading.Thread(target=b.watch, args=(0.05,), daemon=True).start()
        while not fired and time.monotonic() - t0 < 4 * release_s:
            time.sleep(0.05)
    stepped(step_s, go)
    b.state = "done"
    return ((fired[0] - t0) if fired else None), stopped


def start_timeout_case(step_s, timeout_s=2):
    """Seconds until a server that never answers is given up (RuntimeError 'not ready after'), or None (still waiting after 4 x timeout_s)."""
    b = od.Backend(CHOICE, launcher=[sys.executable, "-c", "import time; time.sleep(60)"], idle_min=10, start_timeout=timeout_s, log=lambda m: None)
    res = {}
    def attempt():
        try:
            b.ensure("test")
            res["err"] = "started?"
        except RuntimeError as e:
            res["err"] = str(e)
    t0 = time.monotonic()
    th = threading.Thread(target=attempt, daemon=True)
    def go():
        th.start(); th.join(4 * timeout_s + 10)
    stepped(step_s, go, delay=0.5)
    took = (time.monotonic() - t0) if not th.is_alive() else None
    try:
        if b.p is not None and b.p.poll() is None:
            b.p.kill()                                    # the fake launcher of a case that never timed out
    except OSError:
        pass
    return took, res.get("err", "")


def drain_case(step_s, drain_s=1.0):
    """Seconds until a swap gives up on a running model that stays busy (RuntimeError 'still answering'), or None."""
    import subprocess
    a = od.Backend(CHOICE, launcher=[sys.executable, "-c", "pass"], idle_min=10, log=lambda m: None)
    c = od.Backend(dict(CHOICE, model=os.path.join(TMP, "N.gguf")), launcher=[sys.executable, "-c", "pass"], idle_min=10, log=lambda m: None)
    a.p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    a.active = 1
    pool = od.Pool([a, c], drain_timeout=drain_s)
    res = {}
    def attempt():
        try:
            pool.ensure(c, "test"); res["err"] = "swapped?"
        except RuntimeError as e:
            res["err"] = str(e)
    t0 = time.monotonic()
    th = threading.Thread(target=attempt, daemon=True)
    def go():
        th.start(); th.join(4 * drain_s + 5)
    stepped(step_s, go, delay=0.5)
    took = (time.monotonic() - t0) if not th.is_alive() else None
    a.active = 0
    a.p.kill(); a.p.wait()
    return took, res.get("err", "")


for label, step in (("+1 h", +3600), ("-1 h", -3600)):
    r = idle_case(step)
    check(f"idle stop, wall clock {label}: fires after the idle time, not before and not never", r is not None and 0.9 <= r < 2.5, r)
    r, stopped = release_case(step)
    check(f"idle release, wall clock {label}: fires after the release time, not before and not never; the idle stop does not fire", r is not None and 0.9 <= r < 2.5 and not stopped, (r, stopped))
    took, err = start_timeout_case(step)
    check(f"start timeout, wall clock {label}: gives up after the start timeout, not before and not never", took is not None and 1.9 <= took < 6 and "not ready after" in err, (took, err))
    took, err = drain_case(step)
    check(f"swap drain, wall clock {label}: gives up after the drain time, not before and not never", took is not None and 0.9 <= took < 4 and "still answering" in err, (took, err))

# the clock helper: where the system has a clock that counts the computer's sleep (Linux CLOCK_BOOTTIME) it is used, so a model idle across a sleep
# still unloads on wake (the old wall-clock timer did that; plain time.monotonic would not); elsewhere, or where the system refuses that clock, time.monotonic
if hasattr(time, "CLOCK_BOOTTIME"):
    check("_clock() counts sleep where the system can: it follows CLOCK_BOOTTIME", od._USE_BOOTTIME and abs(od._clock() - time.clock_gettime(time.CLOCK_BOOTTIME)) < 0.5)
else:
    check("_clock() is time.monotonic() where there is no CLOCK_BOOTTIME", not od._USE_BOOTTIME and abs(od._clock() - time.monotonic()) < 0.5)
import importlib  # noqa: E402
_real_cg = time.clock_gettime
def _refuse(clock_id):
    if hasattr(time, "CLOCK_BOOTTIME") and clock_id == time.CLOCK_BOOTTIME:
        raise OSError(22, "Invalid argument")
    return _real_cg(clock_id)
time.clock_gettime = _refuse
try:
    importlib.reload(od)
    check("a system that refuses CLOCK_BOOTTIME (OSError): _clock() falls back to time.monotonic()", not od._USE_BOOTTIME and abs(od._clock() - time.monotonic()) < 0.5)
finally:
    time.clock_gettime = _real_cg
    importlib.reload(od)

# source guard, on the syntax tree (a docstring may SAY time.time): no wall-clock read may creep back into the listener. A future wall-clock read that
# is really wanted (a stamp saved to disk or shown to a person) belongs in another module or needs this test's list to change on purpose.
WALL = {("time", "time"), ("time", "time_ns"), ("datetime", "now"), ("datetime", "utcnow"), ("datetime", "today"), ("date", "today")}
def wall_clock_reads(src):
    bad = []
    tree = ast.parse(src)
    alias = {}        # local name -> what it stands for: "import time as t" -> t = module time; "from time import time as now" -> now = time.time; "from datetime import datetime as dt" -> dt = datetime
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                alias[n.asname or n.name] = ("module", n.name)
        elif isinstance(node, ast.ImportFrom) and node.module in ("time", "datetime"):
            for n in node.names:
                alias[n.asname or n.name] = ("from", node.module, n.name)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute):                                    # time.time(), t.time(), datetime.now(), dt.now(), datetime.datetime.now()
            base = f.value
            name = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else None)
            a_ = alias.get(name)
            canon = a_[1] if a_ and a_[0] == "module" else (a_[2] if a_ and a_[0] == "from" else name)
            if (canon, f.attr) in WALL:
                bad.append(f"line {node.lineno}: {name}.{f.attr}()")
        elif isinstance(f, ast.Name):                                       # a bare time() after "from time import time"
            a_ = alias.get(f.id)
            if a_ and a_[0] == "from" and (a_[1], a_[2]) in WALL:
                bad.append(f"line {node.lineno}: {f.id}() (from {a_[1]} import {a_[2]})")
    return bad


for label, snippet in (("time.time()", "import time\nx = time.time()"), ("a bare time() after from time import time", "from time import time\nx = time()"),
                       ("from time import time as now", "from time import time as now\nx = now()"), ("import time as t", "import time as t\nx = t.time()"),
                       ("datetime.now()", "from datetime import datetime\nx = datetime.now()"), ("import datetime; datetime.datetime.now()", "import datetime\nx = datetime.datetime.now()"),
                       ("from datetime import datetime as dt", "from datetime import datetime as dt\nx = dt.utcnow()")):
    check(f"the source guard catches {label}", len(wall_clock_reads(snippet)) == 1, wall_clock_reads(snippet))
check("the source guard leaves time.monotonic() and a docstring that says time.time() alone", wall_clock_reads('import time\n"""time.time()"""\nx = time.monotonic()\ny = time.sleep(1)') == [])
bad = wall_clock_reads(_LS.read_bin("moe_cache_on_demand.py"))      # CLEANUP-1709: with its include files
check("moe_cache_on_demand.py reads no wall clock (time.time, datetime.now ...): its timers must survive a clock step (LAUNCHER-1829; see this file's top)", not bad, bad)
print("on-demand clock test:", "FAIL" if fails else "PASS")
sys.exit(1 if fails else 0)
