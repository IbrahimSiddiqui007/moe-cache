#!/usr/bin/env python3
"""launcher_audit_fixes_test: the launcher audit of 2026-12-06 (LAUNCHER-1408, LAUNCHER-1409, rows 6, 8, 9, 10). Model-free: fake files, fake plan, a child that ignores signals."""
import contextlib, io, os, signal, subprocess, sys, tempfile, threading, time, types
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin"))
sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)
from no_core_dump import PRELUDE  # noqa: E402  (fakes that kill themselves write no core dump: tests/no_core_dump.py)
FAILS = []
def check(c, w):
    print(("  ok   " if c else "  FAIL ") + w)
    if not c:
        FAILS.append(w)

# row 6: integrated-GPU names
for n, want in (("AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", True), ("AMD Radeon RX 9070 XT (RADV GFX1201)", False), ("Intel(R) Arc(TM) A770 Graphics", False),
                ("Intel(R) Arc(TM) B580 Graphics", False), ("Intel(R) Arc(TM) Graphics", True), ("Intel(R) Arc(TM) Pro A60 Graphics", False), ("AMD Radeon(TM) Graphics", True), ("AMD Radeon 780M Graphics (RADV PHOENIX)", True), ("Intel(R) UHD Graphics 770", True),
                ("NVIDIA GeForce RTX 4060 Laptop GPU", False)):
    check(mc.is_igpu_name(n) is want, f"is_igpu_name({n!r}) is {want}")
listing = ("ggml_vulkan: Found 2 Vulkan devices:\n  Vulkan0: AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO) (30000 MiB, 29000 MiB free)\n"
           "  Vulkan1: AMD Radeon RX 9070 XT (RADV GFX1201) (16304 MiB, 15000 MiB free)\n")
ag = mc.auto_gpu_device([], listing)
check(ag is not None and ag[0] == "Vulkan1", f"Ryzen iGPU with more free MiB than the card: the card is used ({ag and ag[0]})")
pick = mc.pick_gpu_full(listing)
check(pick is not None and pick[0] == "Vulkan1", f"pick_gpu_full takes the discrete card ({pick and pick[:2]})")
arc = "  Vulkan0: Intel(R) Arc(TM) A770 Graphics (16000 MiB, 15000 MiB free)\n"
check(mc.auto_gpu_device([], arc) is None, "an Intel Arc alone is not 'integrated' (nothing is left out)")

# 1408: split GGUF sized by every shard
with tempfile.TemporaryDirectory() as d:
    for i in (1, 2):
        with open(os.path.join(d, f"m-0000{i}-of-00002.gguf"), "wb") as f:
            f.truncate(1000 * i)
    check(mc.model_file_bytes(os.path.join(d, "m-00001-of-00002.gguf")) == 3000, "model_file_bytes sums every shard")
    src = launcher_src.read_launcher_src()
    body = src[src.index("def load_mode_cache_none"):src.index("def load_mode_fit_none")]
    with open(os.path.join(d, "m-00001-of-00003.gguf"), "wb") as f:
        f.truncate(1000)
    try:
        mc.model_file_bytes(os.path.join(d, "m-00001-of-00003.gguf"), strict=True); strict_ok = False
    except OSError:
        strict_ok = True
    check(strict_ok, "strict: a split model with a missing shard is an error, not the first shard's size")
    check(mc.model_file_bytes(os.path.join(d, "m-00001-of-00003.gguf")) == 1000, "non-strict keeps the old fallback for the other callers")
    for nm in ("m-00002-copy-of-00003.gguf",):
        with open(os.path.join(d, nm), "wb") as f:
            f.truncate(1000)
    try:
        mc.model_file_bytes(os.path.join(d, "m-00001-of-00003.gguf"), strict=True); strict2 = False
    except OSError:
        strict2 = True
    check(strict2, "strict: a stray `-copy-of-` file does not stand in for a missing shard")
    check("os.path.getsize(model)" not in body and "model_file_bytes(model, strict=True)" in body, "load_mode_cache_none sizes the model with model_file_bytes")

# LAUNCHER-1431: strict sizing counts regular files only
with tempfile.TemporaryDirectory() as d:
    with open(os.path.join(d, "m-00001-of-00002.gguf"), "wb") as f:
        f.truncate(1000)
    os.mkdir(os.path.join(d, "m-00002-of-00002.gguf"))
    for name, what in (("m-00001-of-00002.gguf", "a folder with a shard's name"), ("m-00001-of-00000.gguf", "a shard count of zero")):
        try:
            mc.model_file_bytes(os.path.join(d, name), strict=True); refused = False
        except OSError:
            refused = True
        check(refused, f"strict: {what} is an error, not a size")

# 1409: --dry-run with a refusal exits non-zero and prints the plan and the refusal
class P:
    def __init__(s, refusal):
        s.a = types.SimpleNamespace(dry_run=True); s.extra = []; s.machine = None
        s.model = "m.gguf"; s.ls = "ls"; s.port = 1; s.ctx = 1; s.host = "h"; s.cmd = ["x"]; s.env = []; s.key_env = None; s.method = "m"; s.win_limit = None
        s.api_key = None; s.alias = None; s.slotdir = None; s.kv_q8 = False; s.ncmoe_user = None; s.commit_refusal = refusal
    def job_limit_note(s): return None
    def command_line(s): return "CMD-LINE"
for refusal, want in (("not enough commit", 1), (None, 0)):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = mc.run_launch_plan(P(refusal))
    check(rc == want and "CMD-LINE" in out.getvalue(), f"dry run, refusal={refusal!r}: exit {rc} (want {want}), plan printed")
    if refusal:
        check("REFUSE" in err.getvalue(), "the dry run says on stderr that a real start would refuse (the reason itself is printed once, by the plan)")

# row 8: the busy-programs sample does not block warn_heavy_background
mc_busy, mc_tool, mc_run = mc.busy_programs, mc.win_tool, mc.subprocess.run
try:
    started = threading.Event()
    def slow_busy(timeout=30):
        started.set(); time.sleep(3); return []
    mc.busy_programs = slow_busy
    mc.win_tool = lambda n: n
    mc.subprocess.run = lambda *a, **k: types.SimpleNamespace(stdout="", returncode=0)
    t0 = time.monotonic()
    with contextlib.redirect_stderr(io.StringIO()):
        mc.warn_heavy_background()
    dt = time.monotonic() - t0
    check(dt < 1.0, f"warn_heavy_background returns at once while the sample runs ({dt:.2f} s)")
    check(started.wait(2), "the busy sample still runs (in its own thread)")
finally:
    mc.busy_programs, mc.win_tool, mc.subprocess.run = mc_busy, mc_tool, mc_run

# row 9: a server that ignores signals can be stopped
if sys.platform.startswith("linux"):
    child = "import signal,time; signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN); import os; print('PID', os.getpid(), flush=True); time.sleep(120)"
    drv = ("import sys,os,signal,importlib.util as u; signal.signal(signal.SIGINT, signal.default_int_handler);  s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); "
           "m.STOP_TERM_S, m.STOP_KILL_S = float(os.environ['T1']), float(os.environ['T2']); "
           "m.run_child_once([sys.executable,'-c',%r], dict(os.environ)); print('LAUNCHER-DONE', flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), child)
    def launch(env_extra):
        l = subprocess.Popen([sys.executable, "-c", drv], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=dict(os.environ, **env_extra))
        l.lines = []
        def pump(l=l):
            for ln in l.stdout:                # a thread reads every line (no select on a buffered stream); the test only looks at the list
                l.lines.append(ln)
        threading.Thread(target=pump, daemon=True).start()
        end = time.monotonic() + 15
        ln = ""
        while time.monotonic() < end and not ln.startswith("PID "):
            ln = next((x for x in list(l.lines) if x.startswith("PID ")), "")
            if not ln:
                time.sleep(0.05)
        if not ln.startswith("PID "):
            l.kill()
            raise SystemExit("launcher_audit_fixes_test: the hung-server child never reported its pid")
        l.child = int(ln.split()[1])          # the hung server's own pid: the assertions and the cleanup name it, nothing else
        return l
    def alive(pid):
        try:
            return open(f"/proc/{pid}/stat").read().split()[2] != "Z"
        except OSError:
            return False
    def stopped(l, label):
        t0 = time.monotonic()
        try:
            l.wait(timeout=8); ok = True
        except subprocess.TimeoutExpired:
            ok = False
        time.sleep(0.5)
        gone = not alive(l.child)
        if alive(l.child):
            os.kill(l.child, 9)
        if l.poll() is None:
            l.kill()
        check(ok and gone, f"{label}: the launcher exits and the hung server (pid {l.child}) is gone ({time.monotonic() - t0:.1f} s)")
    # three Ctrl-C: terminate (ignored), then kill
    l = launch({"T1": "100", "T2": "200"}); time.sleep(0.5)
    for _ in range(3):
        l.send_signal(signal.SIGINT); time.sleep(0.4)
    stopped(l, "three Ctrl-C")
    time.sleep(0.3)
    check(any("LAUNCHER-DONE" in x for x in l.lines), "the launcher itself ran to its end (not a crash)")
    # one Ctrl-C: the time limits act
    l = launch({"T1": "1", "T2": "2"}); time.sleep(0.5)
    l.send_signal(signal.SIGINT)
    stopped(l, "one Ctrl-C, then the 1 s / 2 s limits")
    # LAUNCHER-1431: a Ctrl-C after the spawn but before the wait loop (here: inside the RAM note's setup) is held, not lost with the server left running
    slow = "m.start_ram_note = lambda p, env: (time.sleep(1), print('IN-SETUP', flush=True), time.sleep(1.5)); "
    plain_drv, drv = drv, drv.replace("m.run_child_once(", slow.replace("%", "%%") + "m.run_child_once(").replace("import sys,os,signal,", "import sys,os,signal,time,")
    for presses, label in ((1, "one Ctrl-C during startup"), (3, "three Ctrl-C during startup")):
        l = launch({"T1": "1", "T2": "2"})
        end = time.monotonic() + 10
        while time.monotonic() < end and not any("IN-SETUP" in x for x in list(l.lines)):
            time.sleep(0.05)
        seen = any("IN-SETUP" in x for x in list(l.lines))
        check(seen, f"{label}: the IN-SETUP marker appeared (the Ctrl-C lands inside the setup, not in the normal wait loop)")   # Codex critic 12-15 fix 3
        if seen:
            for _ in range(presses):
                l.send_signal(signal.SIGINT); time.sleep(0.2)
        stopped(l, label)
        time.sleep(0.3)
        check(any("LAUNCHER-DONE" in x for x in l.lines), f"{label}: the launcher ran to its end (no traceback)")
    drv = plain_drv

# SERVER-1375: a signal sent to the launcher's whole process group reaches the server exactly once (a second one makes llama-server exit with code 1)
if sys.platform.startswith("linux"):
    child2 = ("import signal,time,os,sys; n=[0]\n"
              "def h(sig, f):\n n[0]+=1; print('GOT', signal.Signals(sig).name, n[0], flush=True)\n"
              "signal.signal(signal.SIGTERM, h); signal.signal(signal.SIGINT, h); print('PID', os.getpid(), flush=True)\n"
              "t=time.monotonic()\n"
              "while time.monotonic()-t < 20 and n[0] == 0: time.sleep(0.05)\n"
              "time.sleep(1.0)\n"
              "sys.exit(1 if n[0] > 1 else 0)")
    drv2 = ("import sys,os,signal,importlib.util as u; signal.signal(signal.SIGINT, signal.default_int_handler); s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); "
            "rc,_=m.run_child_once([sys.executable,'-c',%r], dict(os.environ)); print('LAUNCHER-RC', rc, flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), child2)
    for sig, label in ((signal.SIGTERM, "a group SIGTERM (service stop, kill -- -PGID)"), (signal.SIGINT, "a group Ctrl-C")):
        l = subprocess.Popen([sys.executable, "-c", drv2], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
        lines = []
        threading.Thread(target=lambda l=l, lines=lines: [lines.append(x) for x in l.stdout], daemon=True).start()
        end = time.monotonic() + 15
        while time.monotonic() < end and not any(x.startswith("PID ") for x in lines):
            time.sleep(0.05)
        time.sleep(0.3)
        os.killpg(l.pid, sig)              # the whole group, as systemd or a terminal does
        try:
            l.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(l.pid, 9)
        time.sleep(0.2)
        got = [x for x in lines if x.startswith("GOT ")]
        check(len(got) == 1 and any(x.strip() == "LAUNCHER-RC 0" for x in lines),
              f"SERVER-1375: after {label} the server got the signal once and ended with code 0 ({[x.strip() for x in got]}, {[x.strip() for x in lines if x.startswith('LAUNCHER-RC')]})")

# DeepSeek ab0493e3 item 2: a unit with KillMode=control-group is detected only under systemd; then the launcher does not pass the stop on
_ii = os.environ.pop("INVOCATION_ID", None)
check(mc.systemd_kills_group() is False, "not under systemd (no INVOCATION_ID): the launcher passes the stop on")
if _ii is not None:
    os.environ["INVOCATION_ID"] = _ii
for _st, _label in ((True, "systemd's own stop (unit deactivating)"), (False, "a manual kill <pid> or the idle stop (unit active)"), (None, "unit state unreadable")) if sys.platform.startswith("linux") else ():
    child3 = ("import signal,time,os,sys; n=[0]\n"
              "def h(sig, f):\n n[0]+=1; print('GOT', n[0], flush=True)\n"
              "signal.signal(signal.SIGTERM, h); print('PID', os.getpid(), flush=True)\n"
              "t=time.monotonic()\n"
              "while time.monotonic()-t < 4: time.sleep(0.05)\n"
              "sys.exit(0)")
    drv3 = ("import sys,os,signal,importlib.util as u; s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); "
            "m.systemd_kills_group=lambda: ('moe-cache-server.service', True); m.systemd_stopping=lambda unit: %r; m.SYSD_GRACE_S=1.0; "
            "rc,_=m.run_child_once([sys.executable,'-c',%r], dict(os.environ)); print('LAUNCHER-RC', rc, flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), _st, child3)
    l3 = subprocess.Popen([sys.executable, "-c", drv3], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    lines3 = []
    threading.Thread(target=lambda: [lines3.append(x) for x in l3.stdout], daemon=True).start()
    end = time.monotonic() + 15
    while time.monotonic() < end and not any(x.startswith("PID ") for x in lines3):
        time.sleep(0.05)
    time.sleep(0.3)
    os.kill(l3.pid, signal.SIGTERM); time.sleep(0.2); os.kill(l3.pid, signal.SIGTERM)          # twice (one forward per stop); only the launcher, as systemd with KillMode=control-group also signals the server itself (not simulated here)
    try:
        l3.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(l3.pid, 9)
    err3 = l3.stderr.read()
    got3 = [x.strip() for x in lines3 if x.startswith("GOT")]
    paths3 = [x for x in err3.splitlines() if "moe-cache: SIGTERM:" in x]
    check(len(paths3) == 1, f"control-group unit, {_label}: the path taken is said once, though two SIGTERMs came ({paths3})")
    if _st is True:
        check(not got3 and "KillMode=control-group" in err3, f"control-group unit, {_label}: the launcher does not pass a second SIGTERM on and says why ({got3})")
    else:
        check(len(got3) == 1 and any(x.strip() == "LAUNCHER-RC 0" for x in lines3),
              f"control-group unit, {_label}: two SIGTERMs, the server gets one and ends with code 0 ({got3}, {[x.strip() for x in lines3 if x.startswith('LAUNCHER-RC')]})")

# SERVER-1465: the other children (run_plain_child here; the autotune probe, check, measure and the bench use the same _own_group_child) get a group signal once
if sys.platform.startswith("linux"):
    child4 = ("import signal,time,os,sys; n=[0]\n"
              "def h(sig, f):\n n[0]+=1; print('GOT', n[0], flush=True)\n"
              "signal.signal(signal.SIGTERM, h); print('PID', os.getpid(), flush=True)\n"
              "t=time.monotonic()\n"
              "while time.monotonic()-t < 20 and n[0] == 0: time.sleep(0.05)\n"
              "time.sleep(1.0)\n"
              "sys.exit(1 if n[0] > 1 else 0)")
    drv4 = ("import sys,os,importlib.util as u; s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); "
            "rc=m.run_plain_child([sys.executable,'-c',%r], dict(os.environ)); print('PLAIN-RC', rc, flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), child4)
    l4 = subprocess.Popen([sys.executable, "-c", drv4], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
    lines4 = []
    threading.Thread(target=lambda: [lines4.append(x) for x in l4.stdout], daemon=True).start()
    end = time.monotonic() + 15
    while time.monotonic() < end and not any(x.startswith("PID ") for x in lines4):
        time.sleep(0.05)
    time.sleep(0.3)
    os.killpg(l4.pid, signal.SIGTERM)
    try:
        l4.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(l4.pid, 9)
    time.sleep(0.2)
    got4 = [x.strip() for x in lines4 if x.startswith("GOT")]
    check(len(got4) == 1 and any(x.strip() == "PLAIN-RC 0" for x in lines4), f"SERVER-1465: run_plain_child's child gets a group SIGTERM once ({got4}, {[x.strip() for x in lines4 if x.startswith('PLAIN-RC')]})")
check("_own_group_child" in launcher_src.read_launcher_src() and "_own_group_child" in open(os.path.join(HERE, "..", "bin", "moe_cache_bench.py")).read(), "SERVER-1465: the probe, check, measure and bench children use _own_group_child")

# DeepSeek 73a87bcd items 2-4: one forward per stop on the plain path too; a server that ignores the SIGTERM is killed (after STOP_KILL_S, or at once on a
# second SIGTERM that comes STOP_REPEAT_S or more after the first); the real systemd_stopping against a stub systemctl; the real 10 s grace
# TEST-1827: every interval in this file uses time.monotonic() (CLOCK_MONOTONIC is shared by the child process): the PC's WSL2 steps the WALL clock back (about 2.5 s in some 10 s windows, measured 12-27), which made the real 10 s grace read 8.2-8.5 s. The launcher's own grace is monotonic.
def term_run(setup, child_ignores, sends, child_s=20, extra_env=None):
    """Runs run_child_once in a driver with `setup` (python statements on m), sends SIGTERM to the launcher at the times in `sends` (s after the child is up).
    Returns (GOT lines with their time.monotonic(), LAUNCHER-RC lines, stderr, the time.monotonic() of the first send, seconds the launcher took)."""
    child = ("import signal,time,os,sys; n=[0]\n"
             "def h(sig, f):\n n[0]+=1; print('GOT', n[0], time.monotonic(), flush=True)\n"
             "signal.signal(signal.SIGTERM, h); print('PID', os.getpid(), flush=True)\n"
             "t=time.monotonic()\n"
             f"while time.monotonic()-t < {child_s} and (n[0] == 0 or {child_ignores!r}): time.sleep(0.05)\n"
             "sys.exit(0)")
    drv = ("import sys,os,signal,importlib.util as u; s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); %s; "
           "rc=m._run_child([sys.executable,'-c',%r], dict(os.environ), None, False, None, False, None); print('LAUNCHER-RC', rc, flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), setup, child)
    env = dict(os.environ, **(extra_env or {}))
    lp = subprocess.Popen([sys.executable, "-c", drv], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True, env=env)
    lines = []
    threading.Thread(target=lambda: [lines.append(x) for x in lp.stdout], daemon=True).start()
    end = time.monotonic() + 15
    while time.monotonic() < end and not any(x.startswith("PID ") for x in lines):
        time.sleep(0.05)
    time.sleep(0.3)
    t0 = time.monotonic(); m0 = time.monotonic(); first = None
    for at in sends:
        time.sleep(max(0, m0 + at - time.monotonic()))
        first = first or time.monotonic()
        os.kill(lp.pid, signal.SIGTERM)
    try:
        lp.wait(timeout=child_s + 15)
    except subprocess.TimeoutExpired:
        os.killpg(lp.pid, 9)
    took = time.monotonic() - t0
    time.sleep(0.2)
    err = lp.stderr.read()
    return ([x.split() for x in lines if x.startswith("GOT")], [x.strip() for x in lines if x.startswith("LAUNCHER-RC")], err, first, took)

if sys.platform.startswith("linux"):
    got, rcs, err, _, _ = term_run("m.systemd_kills_group=lambda: False", False, (0, 0.2))
    check(len(got) == 1 and rcs == ["LAUNCHER-RC 0"], f"plain path: two SIGTERMs, the server gets exactly one and ends with code 0 ({len(got)}, {rcs})")
    got, rcs, err, _, took = term_run("m.systemd_kills_group=lambda: False; m.STOP_KILL_S=2.0", True, (0,))
    check(len(got) == 1 and rcs == ["LAUNCHER-RC -9"] and "did not exit 2 s after the SIGTERM" in err and took < 8 and err.count("did not exit 2 s") == 1,
          f"a server that ignores the SIGTERM is killed STOP_KILL_S later and the launcher says so ({len(got)}, {rcs}, {took:.1f} s)")
    got, rcs, err, _, took = term_run("m.systemd_kills_group=lambda: False; m.STOP_KILL_S=60.0; m.STOP_REPEAT_S=1.0", True, (0, 1.5))
    check(len(got) == 1 and rcs == ["LAUNCHER-RC -9"] and "a second SIGTERM came" in err and took < 6,
          f"a second SIGTERM after STOP_REPEAT_S kills a server that ignored the first, and says so ({len(got)}, {rcs}, {took:.1f} s)")
    got, rcs, err, _, _ = term_run("m.systemd_kills_group=lambda: ('moe-cache-server.service', True); m.systemd_stopping=lambda u: False; m.STOP_KILL_S=2.0", True, (0,))
    check(len(got) == 1 and rcs == ["LAUNCHER-RC -9"], f"control-group unit, not a systemd stop: an ignored SIGTERM is killed too ({len(got)}, {rcs})")

    stubdir = tempfile.mkdtemp()
    with open(os.path.join(stubdir, "systemctl"), "w") as f:
        f.write('#!/bin/sh\ncase "$STUB_STATE" in fail) exit 1;; *) echo "$STUB_STATE";; esac\n')
    os.chmod(os.path.join(stubdir, "systemctl"), 0o755)
    _path, _ss = os.environ.get("PATH", ""), os.environ.get("STUB_STATE")
    res = []
    try:
        os.environ["PATH"] = stubdir + os.pathsep + _path
        for st in ("deactivating", "active", "fail"):
            os.environ["STUB_STATE"] = st
            res.append(mc.systemd_stopping(("moe-cache-server.service", True)))
    finally:
        os.environ["PATH"] = _path
        os.environ.pop("STUB_STATE", None) if _ss is None else os.environ.__setitem__("STUB_STATE", _ss)
    check(res == [True, False, None], f"the real systemd_stopping with a stub systemctl on PATH: deactivating / active / error ({res})")

    got, rcs, err, first, _ = term_run("m.systemd_kills_group=lambda: ('moe-cache-server.service', True)", False, (0,), child_s=25,
                                       extra_env={"PATH": stubdir + os.pathsep + _path, "STUB_STATE": "fail"})
    lag = float(got[0][2]) - first if got else None
    check(len(got) == 1 and rcs == ["LAUNCHER-RC 0"] and lag is not None and 9.5 <= lag <= 12.5 and "could not be read" in err,
          f"unit state unreadable (real systemctl call, stub fails): the SIGTERM is passed on after the real {mc.SYSD_GRACE_S:g} s grace ({lag})")

# DeepSeek aaef9082 item 1: a SIGTERM is a stop on every path: a not-ready server that printed an out-of-memory line and ignores the SIGTERM (killed, rc -9)
# starts nothing again
if sys.platform.startswith("linux"):
    child5 = ("import signal,time,os,sys\n"
              "signal.signal(signal.SIGTERM, lambda s, f: print('GOT', flush=True)); print('PID', os.getpid(), flush=True)\n"
              "print('ggml_vulkan: Device memory allocation of 1 bytes failed. ErrorOutOfDeviceMemory', file=sys.stderr, flush=True)\n"
              "t=time.monotonic()\n"
              "while time.monotonic()-t < 20: time.sleep(0.05)\n")
    for _sd, _lbl in (("lambda: False", "plain"), ("lambda: ('moe-cache-server.service', True)", "systemd's own stop")):
        drv5 = ("import sys,os,signal,importlib.util as u; s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); "
                "m.systemd_kills_group=%s; m.systemd_stopping=lambda u: True; m.STOP_KILL_S=2.0; "
                "again=lambda *a: (print('RETRY', flush=True), [sys.executable,'-c','print(\\'SECOND-START\\', flush=True)'])[1]; "
                "rc=m._run_child([sys.executable,'-c',%r], dict(os.environ), None, False, None, False, again, again, lambda rc, seen: (again(), dict(os.environ))); "
                "print('LAUNCHER-RC', rc, flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), _sd, child5)
        l5 = subprocess.Popen([sys.executable, "-c", drv5], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        lines5 = []
        threading.Thread(target=lambda: [lines5.append(x) for x in l5.stdout], daemon=True).start()
        end = time.monotonic() + 15
        while time.monotonic() < end and not any(x.startswith("PID ") for x in lines5):
            time.sleep(0.05)
        time.sleep(0.5)
        os.kill(l5.pid, signal.SIGTERM)
        if "systemd" in _lbl:
            time.sleep(3.0)
            os.killpg(os.getpgid(int([x for x in lines5 if x.startswith("PID ")][0].split()[1])), 9)    # systemd's own SIGTERM (ignored), then its SIGKILL
        try:
            l5.wait(timeout=25)
        except subprocess.TimeoutExpired:
            os.killpg(l5.pid, 9)
        time.sleep(0.2)
        o5 = [x.strip() for x in lines5]
        check(not any(x in ("RETRY", "SECOND-START") for x in o5) and sum(x.startswith("PID ") for x in o5) == 1 and any(x.startswith("LAUNCHER-RC") for x in o5),
              f"{_lbl}: a not-ready server with an out-of-memory line that ignores a SIGTERM is not started again ({[x for x in o5 if not x.startswith('GOT')]})")
        if "systemd" in _lbl:
            e5 = l5.stderr.read()
            check("out of memory?" not in e5 and "killed after the stop request" in e5,
                  f"systemd's own stop ended with SIGKILL: the exit line says killed after the stop, not 'out of memory?' ({[x for x in e5.splitlines() if 'stopped' in x]})")
    # DeepSeek 62d202bd item 2: the server crashes by itself (SIGSEGV) while it stops after a SIGTERM: no retry, and the crash is still said
    child6 = (PRELUDE + "import signal,time,os,sys\n"
              "def h(s, f):\n time.sleep(0.3); signal.signal(signal.SIGSEGV, signal.SIG_DFL); os.kill(os.getpid(), signal.SIGSEGV)\n"
              "signal.signal(signal.SIGTERM, h); print('PID', os.getpid(), flush=True)\n"
              "print('ggml_vulkan: Device memory allocation of 1 bytes failed. ErrorOutOfDeviceMemory', file=sys.stderr, flush=True)\n"
              "t=time.monotonic()\n"
              "while time.monotonic()-t < 20: time.sleep(0.05)\n")
    drv6 = ("import sys,os,signal,importlib.util as u; s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); "
            "m.systemd_kills_group=lambda: False; m.nvidia_driver_version=lambda path=None: None; "
            "again=lambda *a: (print('RETRY', flush=True), [sys.executable,'-c','print(\\'SECOND-START\\', flush=True)'])[1]; "
            "rc=m._run_child([sys.executable,'-c',%r], dict(os.environ), None, False, None, False, again, again, lambda rc, seen: (again(), dict(os.environ))); "
            "print('LAUNCHER-RC', rc, flush=True)") % (os.path.join(HERE, "..", "bin", "moe_cache.py"), child6)
    l6 = subprocess.Popen([sys.executable, "-c", drv6], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    lines6 = []
    threading.Thread(target=lambda: [lines6.append(x) for x in l6.stdout], daemon=True).start()
    end = time.monotonic() + 15
    while time.monotonic() < end and not any(x.startswith("PID ") for x in lines6):
        time.sleep(0.05)
    time.sleep(0.5)
    os.kill(l6.pid, signal.SIGTERM)
    try:
        l6.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(l6.pid, 9)
    time.sleep(0.2)
    e6 = l6.stderr.read()
    o6 = [x.strip() for x in lines6]
    check(not any(x in ("RETRY", "SECOND-START") for x in o6) and "LAUNCHER-RC -11" in o6 and "SIGSEGV" in e6,
          f"a server that crashes (SIGSEGV) while stopping after a SIGTERM, with an out-of-memory line: no retry, the crash is said ({o6[-1:]}, {[x for x in e6.splitlines() if 'SIGSEGV' in x]})")

# DeepSeek c3fbbc69: a SIGTERM while a retry is being planned stops it (read again right before the start); a stop from an earlier run_child call
# in the same process does not block a later call's retry; the exit line after such a stop is not "out of memory?"
_once2, _say2 = mc.run_child_once, mc.say
try:
    starts, said = [], []
    mc.say = lambda m, err=False: said.append(str(m))
    def once_oom(cmd, env, *a, **k):
        starts.append(cmd)
        return -9, {"ready": False, "oom": True, "kvabort": None, "user_stop": False, "guard": None, "last": ""}
    mc.run_child_once = once_oom
    def plan_then_stop():
        mc.STOP_ASKED = True               # as the SIGTERM handler does, while the retry is being planned
        return ["again"]
    mc.run_child(["first"], {}, None, False, None, False, plan_then_stop)
    check(starts == [["first"]] and not any("out of memory?" in x for x in said),
          f"a SIGTERM during the retry's planning: no retry starts, and the exit line does not say out of memory ({starts}, {said})")
    starts.clear()
    mc.run_child(["second"], {}, None, False, None, False, lambda: ["again"])
    check(starts == [["second"], ["again"]], f"a later run_child call in the same process (a real out-of-memory exit) still retries: the old stop is reset ({starts})")
finally:
    mc.run_child_once, mc.say = _once2, _say2
    mc.STOP_ASKED = False

# systemd_kills_group only for our own service: a terminal or app scope (INVOCATION_ID set) or the user manager above it is not one
check(mc._systemd_unit("0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-x-2470.scope") == (None, False)
      and mc._systemd_unit("0::/user.slice/user-1000.slice/user@1000.service/app.slice/moe-cache-server.service") == ("moe-cache-server.service", True)
      and mc._systemd_unit("0::/system.slice/moe-cache-server.service") == ("moe-cache-server.service", False),
      "systemd unit read from the cgroup leaf only (a scope or user@.service higher up is not our service)")
if sys.platform.startswith("linux"):
    _env, _run, _unit = os.environ.get("INVOCATION_ID"), mc.subprocess.run, mc._systemd_unit
    try:
        os.environ["INVOCATION_ID"] = "x"
        mc._systemd_unit = lambda t: ("moe-cache-server.service", True)
        res = []
        for mp in (os.getpid(), os.getppid(), mc._ancestors()[2] if len(mc._ancestors()) > 3 else os.getppid(), 1):
            mc.subprocess.run = lambda *a, mp=mp, **k: subprocess.CompletedProcess(a, 0, stdout=f"KillMode=control-group\nMainPID={mp}\n", stderr="")
            res.append(bool(mc.systemd_kills_group()))
        check(res == [True, True, True, False], f"control-group seen only when the unit's main process is the launcher or an ancestor (a wrapper's grandchild too), not pid 1 ({res})")
        mc.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="deactivating\n", stderr="")
        s1 = mc.systemd_stopping(("u.service", True))
        mc.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="active\n", stderr="")
        s2 = mc.systemd_stopping(("u.service", True))
        mc.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 1, stdout="", stderr="")
        s3 = mc.systemd_stopping(("u.service", True))
        check((s1, s2, s3) == (True, False, None), f"systemd_stopping: deactivating = systemd's stop, active = another SIGTERM, unreadable = None ({(s1, s2, s3)})")
    finally:
        mc.subprocess.run, mc._systemd_unit = _run, _unit
        if _env is None:
            os.environ.pop("INVOCATION_ID", None)
        else:
            os.environ["INVOCATION_ID"] = _env
# LAUNCHER-1431: an exception in the setup after the spawn (here: the log thread cannot start) stops the server and gives Ctrl-C back
real_start, real_popen, real_handler, spawned = threading.Thread.start, mc.subprocess.Popen, signal.getsignal(signal.SIGINT), []
def no_pump(self):
    if getattr(getattr(self, "_target", None), "__name__", "") == "pump":
        raise RuntimeError("can't start new thread")
    real_start(self)
def keep_popen(*a, **k):
    spawned.append(real_popen(*a, **k))
    return spawned[-1]
try:
    signal.signal(signal.SIGINT, signal.default_int_handler)
    threading.Thread.start, mc.subprocess.Popen = no_pump, keep_popen
    try:
        mc.run_child_once([sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ), allow_sleep=True)
        raised = False
    except RuntimeError:
        raised = True
    handler = signal.getsignal(signal.SIGINT)
finally:
    threading.Thread.start, mc.subprocess.Popen = real_start, real_popen
    signal.signal(signal.SIGINT, real_handler)
child_proc = spawned[-1]
try:
    child_proc.wait(timeout=5); gone = True
except subprocess.TimeoutExpired:
    gone = False
    child_proc.kill()
check(raised and gone, "a setup exception after the spawn: it reaches the caller and the server is stopped")
check(handler is signal.default_int_handler, "a setup exception after the spawn: Ctrl-C works again (the hold handler is not left installed)")

# Codex critic 12-15 fix 2: a SECOND Ctrl-C during that cleanup, with a server that ignores SIGTERM, still ends in the kill, reaps it and keeps the original error
stubborn = "import time; time.sleep(60)"        # SIGTERM is ignored from the start (preexec_fn below: SIG_IGN survives exec, no race with the child's own start-up)
spawned2, real_handler2 = [], signal.getsignal(signal.SIGINT)
def keep_popen2(*a, **k):
    pre = k.pop("preexec_fn", None)
    def both():
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if pre:
            pre()
    spawned2.append(real_popen(*a, preexec_fn=both, **k))
    return spawned2[-1]
def ctrl_c_later():
    time.sleep(0.6)
    os.kill(os.getpid(), signal.SIGINT)
try:
    signal.signal(signal.SIGINT, signal.default_int_handler)
    threading.Thread.start, mc.subprocess.Popen = no_pump, keep_popen2
    threading.Thread(target=ctrl_c_later, daemon=True).start()
    t0 = time.monotonic()
    try:
        mc.run_child_once([sys.executable, "-c", stubborn], dict(os.environ), allow_sleep=True)
        err2 = None
    except BaseException as e:
        err2 = e
    took = time.monotonic() - t0
finally:
    threading.Thread.start, mc.subprocess.Popen = real_start, real_popen
    signal.signal(signal.SIGINT, real_handler2)
c2 = spawned2[-1]
try:
    c2.wait(timeout=3); gone2 = True
except subprocess.TimeoutExpired:
    gone2 = False
    c2.kill()
check(isinstance(err2, RuntimeError) and "new thread" in str(err2), f"cleanup + second Ctrl-C: the ORIGINAL setup error reaches the caller ({err2!r})")
check(gone2 and c2.returncode == -9 and took < 5, f"cleanup + second Ctrl-C: the server that ignores SIGTERM is killed and reaped ({c2.returncode}, {took:.1f} s, not the 10 s grace)")

# row 9 (critic): a server ended after Ctrl-C is never retried
calls = []
_once, _sayexit = mc.run_child_once, mc.say_exit
try:
    def fake_once(cmd, env, *a, **k):
        calls.append(cmd)
        return -9, {"ready": False, "oom": True, "kvabort": "x", "user_stop": True, "guard": None}
    mc.run_child_once = fake_once
    mc.say_exit = lambda *a, **k: None
    with contextlib.redirect_stderr(io.StringIO()):
        mc._run_child(["x"], {}, None, False, None, False, lambda: ["again"], lambda: ["again"], lambda rc, seen: (["again"], {}))
    check(len(calls) == 1, f"a server killed after Ctrl-C starts nothing again ({len(calls)} start)")
finally:
    mc.run_child_once, mc.say_exit = _once, _sayexit
with tempfile.TemporaryDirectory() as d2:
    with open(os.path.join(d2, "m-00001-of-99999999.gguf"), "wb") as f:
        f.write(b"x")
    try:
        mc.model_file_bytes(os.path.join(d2, "m-00001-of-99999999.gguf"), strict=True); big = False
    except OSError:
        big = True
    check(big, "strict: a huge shard count in the name is refused at once (no huge set)")

# critic 4: a complete set plus a stray backup still sizes (canonical shards only); an exit after Ctrl-C is not called an out-of-memory kill; the busy thread honours quiet planning
with tempfile.TemporaryDirectory() as d3:
    for i in (1, 2):
        with open(os.path.join(d3, f"m-0000{i}-of-00002.gguf"), "wb") as f:
            f.truncate(1000)
    with open(os.path.join(d3, "m-00001-backup-of-00002.gguf"), "wb") as f:
        f.truncate(5000)
    check(mc.model_file_bytes(os.path.join(d3, "m-00001-of-00002.gguf"), strict=True) == 2000, "strict: a complete set plus a stray `-backup-of-` file is 2 canonical shards")
err = io.StringIO()
with contextlib.redirect_stderr(err):
    mc.say_exit(-9, {"user_stop": True, "user_escalated": True, "ready": False, "last": "", "guard": None}, False)
check("out of memory" not in err.getvalue() and "after Ctrl-C" in err.getvalue(), "an exit after Ctrl-C says the launcher stopped it, not 'out of memory'")
check("out of memory?" in mc.exit_reason(-9, False) and "out of memory" not in mc.exit_reason(-9, False, after_stop=True) and "SIGSEGV" in mc.exit_reason(-11, False, after_stop=True),
      "exit_reason: SIGKILL after a stop is not called out of memory; SIGSEGV is still named")
mc.busy_programs, mc.win_tool, mc.subprocess.run = (lambda timeout=30: [{"name": "x.exe", "kind": "gpu", "value": 9, "what": "9 %"}]), (lambda n: n), (lambda *a, **k: types.SimpleNamespace(stdout="", returncode=0))
try:
    mc._TL.quiet = 1
    e2 = io.StringIO()
    with contextlib.redirect_stderr(e2):
        mc.warn_heavy_background(); time.sleep(0.5)
    check("x.exe" not in e2.getvalue(), "quiet planning: the busy hint is not printed by a thread")
    mc._TL.quiet = 0
    e3 = io.StringIO()
    with contextlib.redirect_stderr(e3):
        mc.warn_heavy_background(); time.sleep(0.5)
    check("x.exe" in e3.getvalue(), "normal start: a qualifying busy program is still said")
finally:
    mc._TL.quiet = 0
    mc.busy_programs, mc.win_tool, mc.subprocess.run = mc_busy, mc_tool, mc_run

err = io.StringIO()
with contextlib.redirect_stderr(err):
    mc.say_exit(0, {"user_stop": True, "user_escalated": False, "ready": True, "last": "", "guard": None}, False)
check("did not exit by itself" not in err.getvalue(), "a graceful exit (rc 0) after Ctrl-C is not called a forced stop")
# critic 6: a model path with a doubled slash sizes like the normal one
with tempfile.TemporaryDirectory() as d4:
    for i in (1, 2):
        with open(os.path.join(d4, f"m-0000{i}-of-00002.gguf"), "wb") as f:
            f.truncate(1000)
    check(mc.model_file_bytes(d4 + "//m-00001-of-00002.gguf", strict=True) == 2000, "strict: `dir//m-00001-of-00002.gguf` sizes both shards")
mix = ("  Vulkan0: Intel(R) Arc(TM) Graphics (20000 MiB, 19000 MiB free)\n  Vulkan1: Intel(R) Arc(TM) A770 Graphics (16000 MiB, 15000 MiB free)\n")
agm = mc.auto_gpu_device([], mix)
check(agm is not None and agm[0] == "Vulkan1", "Core Ultra iGPU beside an Arc A770 card: the card is used")
# row 10: our-PC constants are labelled in the plan lines
M = types.SimpleNamespace
GIB = 2 ** 30
class Mach(mc.Machine):
    def __init__(self): self.total = 31.1 * GIB
    @property
    def windows(self): return True
    def load_env(self, ls, lib, method="auto"): return [("LD_PRELOAD", lib)], "preload"
    def mem_for_server(self, ram_gb): return 20 * GIB
    def mem_available(self): return 20 * GIB
    def mem_total(self): return self.total
    def mem_cap(self): return self.total - 4 * GIB
    def cgroup_limit(self): return None
a, _, _ = mc.parse_server(["m.gguf", "--no-pin"])
out = io.StringIO()
os.environ.pop("MOE_CACHE_RAM_GIB", None)
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
    mc.memory_env_stage(a, "llama-server", "lib.so", "m.gguf", "p", False, "off", Mach())
check("guesses from our test PC" in out.getvalue(), "the RAM line labels the 3.0 + 3.5 GiB constants as our test PC's")
src = launcher_src.read_launcher_src()
for key in ("our-PC rule, not measured: 0 when the server may use under 16 GB", "context checkpoints: 8 per conversation (our default", "our-PC rule, not measured: a fixed figure", "a value from our test PC, not measured on this machine"):
    check(key in src, f"label present: {key[:40]}")
# LAUNCHER-1431: regression tests for the earlier 1408 and 1409 fixes through the whole `server --dry-run` path (the fake machines of launch_plan_test). They add coverage, not a fix:
# they already pass on 43f6ad10 and fail only when those two fixes are taken out.
import struct  # noqa: E402
sys.path.insert(0, HERE)
import launch_plan_test as lp, sparsefile  # noqa: E402,E401
def stock_env():
    os.environ["MOE_CACHE_STOCK_WHEN_FITS"] = "1"
with tempfile.TemporaryDirectory() as d:
    first = os.path.join(d, "m-00001-of-00002.gguf")
    lp.make_synthetic_model(first, n_layers=40, ne1=256)          # about 8.7 GiB: alone it fits the RAM
    for gib, want in ((0.1, "none"), (10, "mmap")):          # 10 GiB more still fits the engine rule (stock), but not a private copy
        with open(os.path.join(d, "m-00002-of-00002.gguf"), "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 0)); sparsefile.truncate(f, int(gib * 2**30))
        r = lp.run_case("linux", ["--vram", "8", "--gpu-cache", "auto"], [], first, d, call=stock_env)
        line = next((x for x in r["stdout"].splitlines() if "llama-server" in x and " -m " in x), "")
        check(r["rc"] == 0 and "--moe-cache-mib" in line and "LD_PRELOAD" not in line and f"--load-mode {want}" in line, f"full dry run, second shard {gib} GiB: stock engine, --load-mode {want}")
    one = os.path.join(d, "one.gguf")
    lp.make_synthetic_model(one)
    lp.MACHINES["win_no_commit"] = dict(lp.MACHINES["win"], commit=(40e9, 0.0))
    for name, want in (("win_no_commit", 1), ("win", 0)):
        r = lp.run_case(name, ["--ctx", "131072"], [], one, d)
        n = r["stderr"].count("not starting: this model at this context needs")
        check(r["rc"] == want and n == want and r["stderr"].count("would REFUSE") == want and "llama-server" in r["stdout"],
              f"full dry run on {name}: exit {r['rc']} (want {want}), the reason printed {n} time(s), the plan printed")
print("launcher audit fixes test: " + ("PASS" if not FAILS else f"FAIL ({len(FAILS)})"))
sys.exit(1 if FAILS else 0)
