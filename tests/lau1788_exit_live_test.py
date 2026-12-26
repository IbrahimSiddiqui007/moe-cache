#!/usr/bin/env python3
"""LAUNCHER-1788 live half (critic 29da7553 F1, F2), Linux/macOS: a real run_child (guard_child, run_child_once, OwnsPort) on a fake server (a script that
exits at its first SIGINT), driven in a separate Python process that sends itself real SIGINTs:
  1. the first Ctrl-C stops the server (the launcher passes it on);
  2. after run_child has returned, the handler is still EXIT_KEYS (guard_child's finally no longer puts the default one back: F1);
  3. one more Ctrl-C is absorbed and the exit work after it (here an atexit callback, as the plan file's removal is) runs whole;
  4. the next one forces the process out (KeyboardInterrupt, exit code 1).
No model, no GPU.   python3 tests/lau1788_exit_live_test.py"""
import os, subprocess, sys, tempfile, textwrap
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILS = []
def check(c, w):
    print(("ok   " if c else "FAIL ") + w)
    if not c: FAILS.append(w)
if os.name == "nt":
    print("PASS lau1788_exit_live_test (POSIX only; Windows: tests/lau1787_win_break_live.py)"); sys.exit(0)
d = tempfile.mkdtemp(prefix="lau1788_")
ready, work, after = (os.path.join(d, n) for n in ("ready", "work", "after"))
fake = os.path.join(d, "fake_server.py")
open(fake, "w").write(textwrap.dedent(f"""
    import signal, sys, time
    signal.signal(signal.SIGINT, lambda n, f: sys.exit(0))
    open({ready!r}, "w").close()
    while True:
        time.sleep(0.05)
"""))
drv = os.path.join(d, "driver.py")
open(drv, "w").write(textwrap.dedent(f"""
    import atexit, os, signal, sys, threading, time
    sys.path.insert(0, {os.path.join(HERE, "bin")!r})
    import moe_cache as mc
    signal.signal(signal.SIGINT, signal.default_int_handler)
    def exit_work():
        time.sleep(0.3)                                  # the exit work takes a moment; the absorbed key landed before it
        open({work!r}, "w").write("done")
    atexit.register(exit_work)
    def stopper():
        for _ in range(400):
            if os.path.exists({ready!r}):
                break
            time.sleep(0.025)
        time.sleep(0.2)
        os.kill(os.getpid(), signal.SIGINT)              # 1: the stop
    threading.Thread(target=stopper, daemon=True).start()
    rc = mc.run_child([sys.executable, {fake!r}], dict(os.environ), port=None)
    h = signal.getsignal(signal.SIGINT)
    print("after-run-child handler", "EXIT_KEYS" if h is mc.EXIT_KEYS else repr(h), flush=True)
    os.kill(os.getpid(), signal.SIGINT); time.sleep(0.05)     # 3: one more key, absorbed
    open({after!r}, "w").write(str(mc.EXIT_KEYS.n))
    if len(sys.argv) > 1:
        os.kill(os.getpid(), signal.SIGINT); time.sleep(0.5)  # 4: the next one forces the process out
        print("not forced", flush=True)
"""))
r = subprocess.run([sys.executable, drv], capture_output=True, text=True, timeout=120)
out = r.stdout + r.stderr
check("after-run-child handler EXIT_KEYS" in out, "after run_child returns the exit-key handler is still set (guard_child does not undo it)")
check(os.path.exists(after) and open(after).read() == "1", "one more Ctrl-C after the stop is absorbed (counted, nothing raised)")
check(r.returncode == 0 and os.path.exists(work) and open(work).read() == "done", "the exit work after it runs whole (rc %s)" % r.returncode)
for f in (ready, work, after):
    if os.path.exists(f): os.remove(f)
r = subprocess.run([sys.executable, drv, "force"], capture_output=True, text=True, timeout=120)
out2 = r.stdout + r.stderr
check(r.returncode != 0 and "not forced" not in out2 and "KeyboardInterrupt" in out2, "the next Ctrl-C forces the process out (rc %s)" % r.returncode)
if FAILS:
    print(out[-3000:]); print(out2[-3000:])
print("FAIL lau1788_exit_live_test" if FAILS else "PASS lau1788_exit_live_test"); sys.exit(1 if FAILS else 0)
