#!/usr/bin/env python3
"""TEST-1439 / SERVER-1375 (R22): SIGTERM while the launcher is still in its setup (it asks llama-server for its version and device list, here a stand-in that hangs on every
call) ends it at once, by the signal, with no traceback. Linux only (skips elsewhere). The probe it was waiting on keeps its own time limit; this test pins that the launcher
itself does not hang or print a traceback."""
import os, signal, subprocess, sys, tempfile, time
if not sys.platform.startswith("linux"):
    print("skip: Linux only"); sys.exit(0)
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = tempfile.mkdtemp()
pidfile = os.path.join(T, "probe.pid")
fake = os.path.join(T, "llama-server"); open(fake, "w").write("#!/bin/bash\necho $$ > " + pidfile + "\nexec sleep 25\n"); os.chmod(fake, 0o755)
gg = os.path.join(T, "m.gguf"); open(gg, "wb").write(b"GGUF" + b"\0" * 64)
env = dict(os.environ, HOME=T, XDG_CACHE_HOME=os.path.join(T, "c"), XDG_CONFIG_HOME=os.path.join(T, "cfg"))
p = subprocess.Popen([sys.executable, os.path.join(R, "bin", "moe_cache.py"), "server", gg, "--llama-server", fake, "--port", "8497"], stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, env=env, text=True, start_new_session=True)
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
time.sleep(3)
alive = p.poll() is None
if not alive:
    out = p.communicate()[0]
    print("skip: the launcher ended by itself before the signal (no setup to interrupt here):", out[-200:].replace("\n", " | ")); sys.exit(0)
t = time.time(); os.kill(p.pid, signal.SIGTERM)
try:
    out, _ = p.communicate(timeout=20)
    check(time.time() - t < 15, f"ended {time.time() - t:.1f} s after SIGTERM")
    check(p.returncode in (-signal.SIGTERM, 128 + signal.SIGTERM, 143), f"ended by the signal (return code {p.returncode})")
    check("Traceback" not in out, "no traceback in the output")
except subprocess.TimeoutExpired:
    p.kill(); p.communicate(); check(False, "still running 20 s after SIGTERM")
time.sleep(0.5)
try:
    ppid = int(open(pidfile).read().strip())
except (OSError, ValueError):
    ppid = None
def alive(pid):
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"           # a zombie is dead
    except (OSError, ProcessLookupError):
        return False
check(ppid is not None, "the stand-in probe really started (its pid file exists)")
check(ppid is not None and not alive(ppid), "the probe child did not outlive the launcher (SIGTERM kills the launcher's own children)")
if ppid and alive(ppid):
    os.kill(ppid, signal.SIGKILL)
print(f"launcher sigterm in setup: {bad} problem(s)"); sys.exit(1 if bad else 0)
