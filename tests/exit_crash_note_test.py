#!/usr/bin/env python3
"""LAUNCHER-1630: llama-server that crashes at exit after OUR stop, on a machine with the NVIDIA Linux driver (heap-use-after-free inside the driver,
620.85.02, also with stock llama.cpp): the launcher says once, plainly, that it is a known driver crash at shutdown and the answers were not affected.
A crash with no stop, a crash on a machine with no NVIDIA driver, and a normal stop stay as they were. The exit code comes from a real fake server
(a script that dies with SIGSEGV or SIGABRT when it gets SIGTERM); no model, no GPU.
   python3 tests/exit_crash_note_test.py"""
import contextlib, io, os, signal, subprocess, sys, tempfile, time, atexit, shutil
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(); atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))
FAKE = os.path.join(tmp, "fake-server.py")
open(FAKE, "w").write("import os, signal, sys, time\nsig = getattr(signal, sys.argv[1])\n"
                      "signal.signal(signal.SIGTERM, lambda *a: (signal.signal(sig, signal.SIG_DFL), os.kill(os.getpid(), sig)))\n"
                      "print('ready', flush=True)\ntime.sleep(30)\n")

def server_rc(how):
    """Start the fake server, wait for its 'ready', send SIGTERM (our stop), return its real exit code."""
    p = subprocess.Popen([sys.executable, FAKE, how], stdout=subprocess.PIPE)
    p.stdout.readline()
    p.terminate()
    return p.wait(timeout=10)

def said(rc, user_stop, driver, ready=True):
    saved = mc.nvidia_driver_version
    mc.nvidia_driver_version = lambda path=None: driver
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            mc.say_exit(rc, {"ready": ready, "last": "", "user_stop": user_stop, "guard": None}, 1)
    finally:
        mc.nvidia_driver_version = saved
    return err.getvalue()

if os.name != "nt":
    for how in ("SIGSEGV", "SIGABRT"):
        rc = server_rc(how)
        check(rc == -getattr(signal, how), f"the fake server dies with {how} after our SIGTERM (rc {rc})")
        out = said(rc, True, "620.85.02")
        check(out.count("known crash of the NVIDIA Linux driver at exit") == 1 and "answers were not affected" in out and "exited after it was ready" not in out and "was stopped" not in out,
              f"{how} after our stop with the NVIDIA driver: one plain line, no 'exited' line")
        check("not in moe-cache or llama.cpp" in out and "620.85.02" in out, "the line says whose fault it is and names the driver version")
        check("known crash" not in said(rc, False, "620.85.02") and "was stopped" in said(rc, False, "620.85.02"), f"{how} with NO stop asked is still reported as a crash")
        check("known crash" not in said(rc, True, None) and "was stopped" in said(rc, True, None), f"{how} after a stop on a machine with no NVIDIA driver is still reported")
    check(said(0, True, "620.85.02") == "" and said(-signal.SIGTERM, True, "620.85.02") == "" and said(1, True, "620.85.02") == "", "a normal stop (rc 0, SIGTERM, exit 1: LAUNCHER-1623) says nothing")
    check("known crash" not in said(-signal.SIGKILL, True, "620.85.02"), "SIGKILL after the stop is not called a driver crash")
    import tempfile as _t
    with _t.NamedTemporaryFile("w", suffix=".txt", delete=False, dir=tmp) as f:
        f.write("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  620.85.02  Release Build  (notroot@)  Mon Dec  7 10:33:24 UTC 2026\nGCC version:  x\n")
    check(mc.nvidia_driver_version(f.name) == "620.85.02", "nvidia_driver_version reads /proc/driver/nvidia/version")
    check(mc.nvidia_driver_version(os.path.join(tmp, "missing")) is None, "no such file: None")
print("\nexit crash note tests: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
