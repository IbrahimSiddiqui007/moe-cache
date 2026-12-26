#!/usr/bin/env python3
"""LAUNCHER-1829: the on-demand idle and release timers run on the monotonic clock, not the wall clock.
On WSL2 the wall clock steps back (about 2.5 s in some 10 s windows, measured 12-27) and NTP or a manual change can step it either way: a wall-clock
idle timer then unloads the model early (step forward) or late (step back). Here the wall clock (time.time) is faked to jump an hour each way while
Backend.watch runs; the model must still stop after `idle` real seconds and not before. No model, no server.

   python3 tests/on_demand_clock_test.py
"""
import atexit, os, shutil, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="od-clock-test-")
atexit.register(lambda: shutil.rmtree(TMP, ignore_errors=True))
os.environ["XDG_CACHE_HOME"] = TMP
os.environ["XDG_CONFIG_HOME"] = TMP
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache_on_demand as od  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({info})" if info and not ok else ""), flush=True)
    if not ok:
        fails.append(name)


real_time = time.time


def run_case(step_s, idle_s=1.0):
    """A ready backend with `idle_s` idle seconds and no request; the wall clock is stepped by step_s right after the watcher starts.
    Returns (seconds until the stop, or None when it did not stop within 4 x idle)."""
    b = od.Backend({"model": os.path.join(TMP, "M.gguf"), "args": [], "env": {}}, launcher=[sys.executable, "-c", "pass"], idle_min=idle_s / 60, release_min=0, log=lambda m: None)
    stopped = []
    b._stop_locked = lambda reason: (stopped.append(time.monotonic()), setattr(b, "state", "idle"))
    b.state, b.active = "ready", 0                          # b.last was set by Backend() itself, in whatever clock the code under test uses
    t0 = time.monotonic()
    time.time = lambda: real_time() + step_s            # the fake step: every wall-clock reader sees the jump from here on
    threading.Thread(target=b.watch, args=(0.05,), daemon=True).start()
    while not stopped and time.monotonic() - t0 < 4 * idle_s:
        time.sleep(0.05)
    time.time = real_time
    b.state = "stopping-test"                            # ends the watcher's work
    return (stopped[0] - t0) if stopped else None


early = run_case(+3600)       # wall clock jumps an hour FORWARD: a wall-clock timer would stop at once
late = run_case(-3600)        # wall clock jumps an hour BACK: a wall-clock timer would never stop
check("wall clock +1 h: the model is NOT stopped early (not before the idle time)", early is not None and early >= 0.9, early)
check("wall clock +1 h: it is stopped after the idle time", early is not None and early < 2.5, early)
check("wall clock -1 h: the model is still stopped after the idle time", late is not None and 0.9 <= late < 2.5, late)
check("no wall-clock reads left in the idle/release/start timers", "time.time()" not in open(os.path.join(ROOT, "bin", "moe_cache_on_demand.py")).read())
print("on-demand clock test:", "FAIL" if fails else "PASS")
sys.exit(1 if fails else 0)
