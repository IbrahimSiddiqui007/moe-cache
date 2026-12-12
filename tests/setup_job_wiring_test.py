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
check("_SETUP_JOB = job" in body and "CloseHandle" not in body, "the job handle is kept open for the launcher's life")
c = open(os.path.join(R, "tests", "setup_job_win_test.c")).read()
check(all(x in c for x in ("JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE", "AssignProcessToJobObject(job, GetCurrentProcess())")), "the C test uses the same flag and call")
print("FAIL" if bad else "ok"); sys.exit(1 if bad else 0)
