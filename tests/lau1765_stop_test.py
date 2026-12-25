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

check(pf.pid_alive(os.getpid()) is True, "pid_alive: this process runs")
d = dead_pid()
check(pf.pid_alive(d) is False, "pid_alive: an ended child does not")
check(pf.pid_alive(None) is True and pf.pid_alive("x") is True and pf.pid_alive(0) is True, "pid_alive: an unreadable pid counts as alive (the file is kept)")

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

src = "".join(open(os.path.join(HERE, "bin", n), encoding="utf-8").read() for n in ("moe_cache.py", "mcinc_loadrec.py"))
check('rec["launcher_pid"] = os.getpid()' in src and "pf.sweep_dead(os.path.dirname(path), skip=path)" in src,
      "plan_file_stage writes launcher_pid and sweeps before its own write")
check("moe_cache_stopevent.listen(win_stop)" in src, "the launcher listens for the stop event (Windows branch)")
for name in ("moe_cache_ui.py", "moe_cache_on_demand.py"):
    s = open(os.path.join(HERE, "bin", name), encoding="utf-8").read()
    check("stopevent.request_stop(p.pid, timeout=45, proc=p)" in s, name + ": the Windows stop asks the launcher first, terminate stays the fallback")

print("lau1765_stop_test: %s" % ("PASS" if not fails else "FAIL (%d)" % len(fails)))
sys.exit(1 if fails else 0)
