#!/usr/bin/env python3
"""LAUNCHER-1744 (rule 8, main 12-26): the GPU spill watch's exit summary line is said when the user stops the launcher. The PC chain ends its runs with
taskkill /F, so no PC run ever showed this line; this test drives the user's stop path instead.
A real run_child (guard_child, run_child_once, the reader thread, watches_start / watches_end) on tests/fake_llama_server.py, in a separate Python
process; the spill watch is started as on Windows with a fake counter sampler (the only test seam: watches_start's windows= and sampler= arguments).
  POSIX: the driver sends itself one real SIGINT (what Ctrl-C sends) once the watch has taken readings.
  Windows (windows.yml): this test starts the driver in its own console process group and sends it one real CTRL_BREAK_EVENT (what Ctrl+Break sends).
Asserts: the launcher ends by itself, and its output holds the watch's summary line ("njae: GPU spill watch: N readings; ...") after the stop.
No model, no GPU.   python3 tests/lau1744_exit_summary_live_test.py"""
import os, socket, subprocess, sys, tempfile, textwrap, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILS = []


def check(c, w):
    print(("ok   " if c else "FAIL ") + w)
    if not c:
        FAILS.append(w)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


WIN = os.name == "nt"
d = tempfile.mkdtemp(prefix="lau1744x_")
readings = os.path.join(d, "readings")
port = free_port()
drv = os.path.join(d, "driver.py")
open(drv, "w").write(textwrap.dedent(f"""
    import os, signal, sys, threading, time
    sys.path.insert(0, {os.path.join(HERE, "bin")!r}); sys.path.insert(0, {os.path.join(HERE, "planner")!r})
    import moe_cache as mc
    import vram_watch as vw
    vw.SETTLE_S = 0; vw.EVERY_S = 0.2
    n = [0]
    class Fake:
        def sample(self):
            n[0] += 1
            if n[0] == 8:
                open({readings!r}, "w").close()
            return (13000.0, 500.0) if n[0] <= 3 else (12700.0, 800.0)      # critic N1: dedicated down 300, shared up 300 = one (weak) warning
    orig = mc.watches_start
    def ws(*a, **k):
        k["windows"] = True; k["sampler"] = Fake()
        return orig(*a, **k)
    mc.watches_start = ws
    if {WIN!r}:
        mc.win_break_as_ctrl_c()                         # critic F1: as main() does first, so Ctrl+Break is a Ctrl-C for the whole run
    else:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        def stopper():
            for _ in range(1200):
                if os.path.exists({readings!r}):
                    break
                time.sleep(0.025)
            time.sleep(0.3)
            os.kill(os.getpid(), signal.SIGINT)          # one Ctrl-C, as the user gives it
        threading.Thread(target=stopper, daemon=True).start()
    rc = mc.run_child([sys.executable, {os.path.join(HERE, "tests", "fake_llama_server.py")!r}, "{port}"], dict(os.environ), port={port})
    print("run_child returned", rc, flush=True)
"""))
env = dict(os.environ, XDG_CACHE_HOME=os.path.join(d, "cache"), MOE_CACHE_NO_AUTOTUNE="1")
out = ""
if not WIN:
    r = subprocess.run([sys.executable, drv], capture_output=True, text=True, timeout=120, env=env)
    out, rc = r.stdout + r.stderr, r.returncode
else:
    import signal
    p = subprocess.Popen([sys.executable, drv], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=env,
                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    import threading
    buf = []
    rd = threading.Thread(target=lambda: [buf.append(l) for l in p.stdout], daemon=True)
    rd.start()
    t0 = time.time()
    while time.time() - t0 < 120 and p.poll() is None and not os.path.exists(readings):
        time.sleep(0.1)
    time.sleep(0.3)
    try:
        os.kill(p.pid, signal.CTRL_BREAK_EVENT)          # to the driver's own process group: the launcher and its fake server, never this test
    except OSError as e:
        check(False, "this runner cannot send CTRL_BREAK_EVENT (%r): not a launcher result" % (e,))
    t_brk = time.time()
    try:
        p.wait(timeout=90)      # TOOLS-2065: a break to the driver's group only reaches the server after the launcher's 30 s fallback (STOP_TERM_S)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)      # this test's own process, by PID
    print("  note group-only break: the driver ended %.1f s after it (the server is reached by the 30 s fallback, TOOLS-2065)" % (time.time() - t_brk))
    rd.join(timeout=30)                                   # critic N2: all output read (the pipe closes when the driver ends)
    out, rc = "".join(buf), p.returncode
check(os.path.exists(readings), "the spill watch took readings before the stop (fake counters)")
check(rc is not None and (rc & 0xFFFFFFFF) != 0xC000013A, "the stop ended the launcher by itself (rc %s)" % rc)
lines = [l for l in out.splitlines() if l.startswith("njae: GPU spill watch: ") and " readings; residual " in l]
check(len(lines) == 1, "the watch's exit summary line is said once after the stop (%d)" % len(lines))
warn = [l for l in out.splitlines() if l.startswith("njae: warning: GPU spill")]
check(bool(lines) and "1 warning(s)" in lines[0], "it counts the run's one warning (fake counters: dedicated down 300, shared up 300 MiB) (%s)" % (lines[0][:160] if lines else None))
check(len(warn) == 1, "the warning itself was said during the run (%d)" % len(warn))
if FAILS:
    print(out[-4000:])
print("FAIL lau1744_exit_summary_live_test" if FAILS else "PASS lau1744_exit_summary_live_test"); sys.exit(1 if FAILS else 0)
