#!/usr/bin/env python3
"""SERVER-1375 Windows half: install_setup_sigterm() on Windows ties the launcher to its probe children with a KILL_ON_JOB_CLOSE job (the mechanism itself runs in
setup_job_win_test.sh under wine). Here: on a faked Windows the helper is called and its answer returned, no SIGTERM handler is installed, Linux keeps its handler,
and the helper uses the same job calls and flag as the C test."""
import importlib.util, os, re, signal, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sp = importlib.util.spec_from_file_location("mc", os.path.join(R, "bin", "moe_cache.py")); mc = importlib.util.module_from_spec(sp); sp.loader.exec_module(mc)
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
calls = []
mc.tie_setup_children_to_launcher_windows = lambda: calls.append(1) or True
before = signal.getsignal(signal.SIGTERM)
mc.WINDOWS = True
check(mc.install_setup_sigterm() is True and calls == [1], "Windows: the job helper is called and its answer returned")
check(signal.getsignal(signal.SIGTERM) == before, "Windows: no SIGTERM handler installed")
mc.tie_setup_children_to_launcher_windows = lambda: calls.append(2) or False
check(mc.install_setup_sigterm() is False, "Windows: a refusal is returned as False")
mc.WINDOWS = False
calls.clear()
try:
    check(mc.install_setup_sigterm() is True and signal.getsignal(signal.SIGTERM) is not before and not calls, "Linux: handler installed, job helper not called")
finally:
    signal.signal(signal.SIGTERM, before)
src = open(os.path.join(R, "bin", "moe_cache.py")).read()
body = src[src.index("def tie_setup_children_to_launcher_windows"):src.index("def install_setup_sigterm")]
for need in ("CreateJobObjectW", "SetInformationJobObject", "AssignProcessToJobObject", "GetCurrentProcess", "0x2000"):
    check(need in body, f"helper uses {need}")
check("_SETUP_JOB = job" in body and body.count("CloseHandle") == 1 and body.index("CloseHandle") > body.index("_SETUP_JOB = job"), "the job handle is kept open for the launcher's life")
c = open(os.path.join(R, "tests", "setup_job_win_test.c")).read()
check(all(x in c for x in ("JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE", "AssignProcessToJobObject(job, GetCurrentProcess())")), "the C test uses the same flag and call")
# failure path: a parent job that forbids nesting / breakaway makes AssignProcessToJobObject fail: ONE printed line, False, no exception, the launch goes on
import importlib
sp2 = importlib.util.spec_from_file_location("mc2", os.path.join(R, "bin", "moe_cache.py")); m2 = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(m2)
class FakeK32:
    def __init__(self, assign_ok, set_ok=1): self.assign_ok, self.set_ok, self.closed, self.n = assign_ok, set_ok, [], 0
    class _F:
        restype = None
    CreateJobObjectW = _F(); GetCurrentProcess = _F()
    def __getattribute__(self, k):
        if k == "CreateJobObjectW": return lambda *a: 1234
        if k == "GetCurrentProcess": return lambda *a: -1
        return object.__getattribute__(self, k)
    def SetInformationJobObject(self, *a): return self.set_ok
    def AssignProcessToJobObject(self, *a): return self.assign_ok
    def CloseHandle(self, h): self.closed.append(1); return 1
lines = []
m2.say = lambda msg, err=False: lines.append(msg)
k = FakeK32(assign_ok=0)
check(m2.tie_setup_children_to_launcher_windows(k) is False, "refused assign: returns False and does not raise")
check(len(lines) == 1 and "could not tie" in lines[0] and "\n" not in lines[0], "refused assign: exactly one printed line")
check(k.closed == [1] and m2._SETUP_JOB is None, "refused assign: the job handle is closed, none kept")
lines.clear(); k2 = FakeK32(assign_ok=1)
check(m2.tie_setup_children_to_launcher_windows(k2) is True and not lines and m2._SETUP_JOB == 1234, "accepted: True, nothing printed, handle kept")
m2._SETUP_JOB = None; lines.clear()
check(m2.tie_setup_children_to_launcher_windows() is False and len(lines) == 1, "no Windows API (an exception inside): one line, False")
m2.WINDOWS = True; lines.clear()
check(m2.install_setup_sigterm() is False and len(lines) == 1, "install_setup_sigterm on a refusing Windows: False, one line, the launch continues")
print("FAIL" if bad else "ok"); sys.exit(1 if bad else 0)
