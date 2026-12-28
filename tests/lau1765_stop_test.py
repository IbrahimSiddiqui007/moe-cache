#!/usr/bin/env python3
"""LAUNCHER-1765: the Windows stop event is a no-op elsewhere, and a plan file whose launcher died (SIGKILL, TerminateProcess) is swept at the next
start. Linux / macOS half; the Windows event path itself runs in the Windows CI job. Run: python3 tests/lau1765_stop_test.py"""
import json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_planfile as pf  # noqa: E402
import moe_cache_stopevent as se  # noqa: E402

fails = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        fails.append(what)


def dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid                        # reaped: no such process any more (pid reuse within this test is not expected)


if os.name != "nt":
    check(se.listen(lambda: fails.append("on_stop called")) is False, "listen() is a no-op off Windows (returns False, starts nothing)")
    check(se.request_stop(os.getpid(), timeout=0.1) is False, "request_stop() is a no-op off Windows (returns False: the caller stops as before)")
check(se.event_name(1234) == "Local\\moe-cache-stop-1234", "event name is Local\\moe-cache-stop-<launcher pid>")

# critic compact-1 F2 on ac873b82: one waiter per process, the current run's handler takes the stop, a stop between runs waits for the next run
import threading, time  # noqa: E402
class _FakeK32:
    def __init__(self):
        self.ev = threading.Event()
    def CreateEventW(self, *a):
        return 1
    def WaitForSingleObject(self, h, ms):
        self.ev.wait(); self.ev.clear(); return 0
fk = _FakeK32()
se.WINDOWS, se._k32 = True, (lambda: fk)
got = []
def h1(): got.append("run1")
def h2(): got.append("run2")
def h3(): got.append("run3")
def settle(n):
    t = time.time()
    while len(got) < n and time.time() - t < 3:
        time.sleep(0.01)
check(se.listen(h1) is True, "slot: run 1 listens")
se.release(h1)                                     # run 1 ended (a retry follows)
check(se.listen(h2) is True and threading.active_count() >= 2, "slot: run 2 listens (no second waiter needed)")
fk.ev.set(); settle(1)
check(got == ["run2"], "slot: the stop goes to the live run 2, not to the ended run 1 (got %s)" % got)
se.release(h2)
fk.ev.set(); time.sleep(0.2)
check(got == ["run2"] and se._SLOT["pending"] is True, "slot: a stop between runs is kept pending, no ended run takes it")
se.listen(h3); settle(2)
check(got == ["run2", "run3"] and se._SLOT["pending"] is False, "slot: the next run gets the pending stop at once (got %s)" % got)
se.release(h1)                                     # releasing a handler that no longer holds the slot changes nothing
check(se._SLOT["handler"] is h3, "slot: release of an old handler leaves the current one")
se.WINDOWS = os.name == "nt"

check(pf.pid_alive(os.getpid()) is True, "pid_alive: this process runs")
d = dead_pid()
check(pf.pid_alive(d) is False, "pid_alive: an ended child does not")
check(pf.pid_alive(None) is True and pf.pid_alive("x") is True and pf.pid_alive(0) is True, "pid_alive: an unreadable pid counts as alive (the file is kept)")

# LAUNCHER-1861 (b): wait_pid_gone, and the ROOM_SETTLE_S limit it is called with (MOE_CACHE_ROOM_SETTLE_S, parsed once at import)
os.environ["XDG_CACHE_HOME"] = os.path.join(tempfile.mkdtemp(prefix="moe-1861-"), "cache")      # the import below must not touch the user's cache
import moe_cache as mc  # noqa: E402


class _FT:
    def __init__(self): self.t = 0.0
    def monotonic(self): return self.t
    def sleep(self, s): self.t += s          # the fake clock advances by the slept amount: no test really sleeps


ft = _FT()
check(mc.wait_pid_gone(0, 20, alive=lambda p: 1 / 0, clock=ft.monotonic, sleep=ft.sleep) == 0.0 and ft.t == 0.0,
      "wait_pid_gone: a falsy pid returns 0.0 at once (nothing polled, nothing slept)")
polls = [0]


def _dies_on_poll_9(pid):
    polls[0] += 1
    return polls[0] < 9          # alive for 8 polls, gone on the 9th


check(abs(mc.wait_pid_gone(4242, 20, alive=_dies_on_poll_9, clock=ft.monotonic, sleep=ft.sleep) - 2.0) < 1e-9,
      "wait_pid_gone: one 0.25 s sleep per poll, the seconds waited when it ends")
check(mc.wait_pid_gone(4242, 1, alive=lambda pid: True, clock=ft.monotonic, sleep=ft.sleep) is None and ft.t == 3.0,
      "wait_pid_gone: still alive at the limit -> None")


def _room_settle_s_of(val):
    e = dict(os.environ)
    if val is None:
        e.pop("MOE_CACHE_ROOM_SETTLE_S", None)
    else:
        e["MOE_CACHE_ROOM_SETTLE_S"] = val
    r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r); import moe_cache as mc; print(mc.ROOM_SETTLE_S)" % os.path.join(HERE, "bin")],
                       capture_output=True, text=True, env=e)
    return r.stdout.strip()


check(_room_settle_s_of(None) == "20" and _room_settle_s_of("0") == "0.0" and _room_settle_s_of("7.5") == "7.5" and _room_settle_s_of("junk") == "20",
      "ROOM_SETTLE_S: 20 by default, MOE_CACHE_ROOM_SETTLE_S overrides it (0 turns the wait off), a bad value keeps 20")

with tempfile.TemporaryDirectory() as t:
    def put(name, rec):
        with open(os.path.join(t, name), "w", encoding="utf-8") as f:
            json.dump(rec, f)
    put("port-8001.json", {"schema": 1, "launcher_pid": d})                 # its launcher died: stale
    put("port-8002.json", {"schema": 1, "launcher_pid": os.getpid()})       # live
    put("port-8003.json", {"schema": 1})                                    # older launcher: no pid, left alone
    put("port-8004.json", {"schema": 1, "launcher_pid": d})                 # stale, but the one being written now
    put("other.json", {"launcher_pid": d})                                  # not a plan file
    with open(os.path.join(t, "port-8005.json"), "w") as f:
        f.write("{not json")                                                # unreadable: left alone
    gone = pf.sweep_dead(t, skip=os.path.join(t, "port-8004.json"))
    left = sorted(os.listdir(t))
    check([os.path.basename(g) for g in gone] == ["port-8001.json"], "sweep_dead removes only the dead launcher's plan file (got %s)" % gone)
    check(left == ["other.json", "port-8002.json", "port-8003.json", "port-8004.json", "port-8005.json"], "sweep_dead keeps live, pid-less, skipped, foreign and unreadable files (%s)" % left)
check(pf.sweep_dead(os.path.join(HERE, "no-such-dir-1765")) == [], "sweep_dead on a missing folder returns [] (first start)")
with tempfile.TemporaryDirectory() as t:           # Windows CI 51860053148: the plan file stayed after a graceful stop (content compare); now by launcher_pid
    pth = os.path.join(t, "port-8600.json")
    rec = {"schema": 1, "launcher_pid": os.getpid(), "x": float("nan")}        # NaN never equals itself: the old content compare kept such a file
    pf.write(pth, rec); rec["later"] = 1                                        # and a rec changed after the write
    pf.remove(pth, rec)
    check(not os.path.exists(pth), "remove: this launcher's own file (its launcher_pid) goes, whatever the content")
    dp = pf._diff_paths({"x": float("nan"), "s": [{"v": 1}]}, {"x": float("nan"), "s": [{"v": 2}], "later": 1})
    check(dp == [".later (added after the write)", ".s[0].v", ".x (NaN)"], "remove names where the record no longer matches: NaN, a changed value, a key added after the write (%s)" % dp)
    import io, contextlib
    pf.write(pth, {"schema": 1, "launcher_pid": os.getpid()}); buf = io.StringIO()
    os.environ.pop("MOE_CACHE_DEBUG", None)
    with contextlib.redirect_stderr(buf):
        pf.remove(pth, {"schema": 1, "launcher_pid": os.getpid()})
    check(not os.path.exists(pth) and buf.getvalue() == "", "remove: a normal exit with a matching record prints nothing (main 12-26)")
    pf.write(pth, {"schema": 1, "launcher_pid": d})
    pf.remove(pth, {"schema": 1, "launcher_pid": os.getpid()})
    check(os.path.exists(pth), "remove: a file of another launcher (other launcher_pid) stays")
    import unittest.mock as um
    pf.write(pth, {"schema": 1, "launcher_pid": os.getpid()}); buf = io.StringIO()
    with um.patch.object(pf.os, "unlink", side_effect=PermissionError(13, "in use")), um.patch.object(pf.time, "sleep"), contextlib.redirect_stderr(buf):
        pf.remove(pth, {"schema": 1, "launcher_pid": os.getpid()})
    check("plan file NOT removed" in buf.getvalue() and "PermissionError" in buf.getvalue(), "remove: a delete that keeps failing is said in one line, never swallowed (%r)" % buf.getvalue())
    calls = []
    def flaky(x, _u=os.unlink):
        calls.append(x)
        if len(calls) < 3:
            raise PermissionError(13, "in use")
        _u(x)
    buf = io.StringIO()
    with um.patch.object(pf.os, "unlink", side_effect=flaky), um.patch.object(pf.time, "sleep"), contextlib.redirect_stderr(buf):
        pf.remove(pth, {"schema": 1, "launcher_pid": os.getpid()})
    check(not os.path.exists(pth) and buf.getvalue() == "" and len(calls) == 3, "remove: a delete that fails twice (a scanner holds the file) is tried again and succeeds quietly")
    pf.write(pth, {"schema": 1, "launcher_pid": os.getpid()}); once = []
    def fail_once(x, _u=os.unlink):
        if not once:
            once.append(x)
            raise PermissionError(13, "in use")
        _u(x)
    def restart(_s):                                   # a launcher restarted on the port during the retry writes its own file
        pf.write(pth, {"schema": 1, "launcher_pid": os.getpid() + 1})
    with um.patch.object(pf.os, "unlink", side_effect=fail_once), um.patch.object(pf.time, "sleep", side_effect=restart):
        pf.remove(pth, {"schema": 1, "launcher_pid": os.getpid()})
    check(os.path.exists(pth), "remove: a file another launcher wrote during the retries stays (critic 63983b8f F1)")
    os.unlink(pth)
    with um.patch.object(pf.sys, "stderr", None):
        pf.write(pth, {"schema": 1, "launcher_pid": os.getpid(), "y": float("nan")}); pf.remove(pth, {"schema": 1, "launcher_pid": os.getpid(), "y": float("nan")})
    check(not os.path.exists(pth), "remove: no stderr at exit does not stop the removal (critic N1)")
    pf.write(pth, {"schema": 1}); pf.remove(pth, {"schema": 1})
    check(not os.path.exists(pth), "remove: a file without launcher_pid is still compared by content")

sys.path.insert(0, os.path.join(HERE, "tests"))
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, every include file spliced in)
src = launcher_src.read_launcher_src()
check('rec["launcher_pid"] = os.getpid()' in src and "pf.sweep_dead(os.path.dirname(path), skip=path)" in src,
      "plan_file_stage writes launcher_pid and sweeps before its own write")
check("moe_cache_stopevent.listen(win_stop)" in src and "moe_cache_stopevent.release(win_stop)" in src, "the launcher listens for the stop event and releases its handler when the run ends (Windows branch)")
for name in ("moe_cache_ui.py", "moe_cache_on_demand.py"):
    s = launcher_src.read_bin(name)      # CLEANUP-1709: a split module with its include files
    check("stopevent.request_stop(p.pid, timeout=45, proc=p)" in s, name + ": the Windows stop asks the launcher first, terminate stays the fallback")

print("lau1765_stop_test: %s" % ("PASS" if not fails else "FAIL (%d)" % len(fails)))
sys.exit(1 if fails else 0)
