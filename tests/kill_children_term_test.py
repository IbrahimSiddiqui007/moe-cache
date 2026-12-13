#!/usr/bin/env python3
"""critic 644ebfd7 L4: kill_my_children sends SIGTERM first (a child that traps it gets to finish: it writes a marker) and SIGKILL only after the grace time to a child
that ignores TERM. Linux only."""
import importlib.util, os, subprocess, sys, tempfile, time
import atexit as _ae, shutil as _sh, tempfile as _tf
_mk, _made = _tf.mkdtemp, []
_tf.mkdtemp = lambda *a, **k: (_made.append(_mk(*a, **k)) or _made[-1])      # every temp folder this test makes is removed when it ends
_ae.register(lambda: [_sh.rmtree(d, ignore_errors=True) for d in _made])
if not sys.platform.startswith("linux"):
    print("skip: Linux only"); sys.exit(0)
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sp = importlib.util.spec_from_file_location("mc", os.path.join(R, "bin", "moe_cache.py")); mc = importlib.util.module_from_spec(sp); sp.loader.exec_module(mc)
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
T = tempfile.mkdtemp(); mark = os.path.join(T, "got_term"); ready = [os.path.join(T, "r1"), os.path.join(T, "r2")]
polite = subprocess.Popen(["bash", "-c", f"trap 'echo x > {mark}; exit 0' TERM; touch {ready[0]}; while true; do sleep 0.1; done"], start_new_session=True)
stubborn = subprocess.Popen(["bash", "-c", f"trap '' TERM; touch {ready[1]}; while true; do sleep 0.1; done"], start_new_session=True)
for _ in range(100):
    if all(os.path.exists(r) for r in ready): break
    time.sleep(0.1)
t0 = time.time(); pids = mc.kill_my_children(grace=1.0); dt = time.time() - t0
check({polite.pid, stubborn.pid} <= set(pids), "both children found")
check(os.path.exists(mark), "the child that traps TERM got it first and finished (marker written)")
check(0.8 <= dt < 5, f"the child that ignores TERM was waited for about the grace time, then killed ({dt:.1f} s)")
try: rc = stubborn.wait(timeout=3)
except subprocess.TimeoutExpired: rc = None
check(rc == -9, f"the child that ignores TERM ended by SIGKILL (return code {rc})")
try: polite.wait(timeout=3); alive = False
except subprocess.TimeoutExpired: alive = True
check(not alive, "the polite child is gone")
# L-e: the group leader exits on TERM, a member of its group ignores TERM: it is still killed
mark2 = os.path.join(T, "member.pid")
leader = subprocess.Popen(["bash", "-c", f"(trap '' TERM; echo $BASHPID > {mark2}; while true; do sleep 0.1; done) & trap 'exit 0' TERM; wait"], start_new_session=True)
for _ in range(100):
    if os.path.exists(mark2) and open(mark2).read().strip(): break
    time.sleep(0.1)
member = int(open(mark2).read().strip())
mc.kill_my_children(grace=1.0)
time.sleep(0.3)
try: os.kill(member, 0); alive = True
except OSError: alive = False
try: leader.wait(timeout=2)
except subprocess.TimeoutExpired: pass
# a killed member is a zombie of init/the subreaper at worst: check its state instead of kill(0)
try: st = open(f"/proc/{member}/stat").read().rsplit(")", 1)[1].split()[0]
except OSError: st = "gone"
check(st in ("Z", "gone", "X"), f"L-e: a group member that ignored TERM is killed after its leader left (state {st})")
print("FAIL" if bad else "ok"); sys.exit(1 if bad else 0)
