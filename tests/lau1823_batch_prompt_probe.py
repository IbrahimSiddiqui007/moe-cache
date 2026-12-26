#!/usr/bin/env python3
"""LAUNCHER-1823 probe (windows.yml, temporary, always exits 0): which way of running the launcher's Python from a .bat avoids cmd.exe's
"Terminate batch job (Y/N)?" after one Ctrl+Break. Each variant: a .bat in a temp folder runs a tiny Python child that takes Ctrl+Break as Ctrl-C
(as moe_cache.py does, waiting in short steps: one long time.sleep would hold the handler back until it returns) and exits 0; cmd /d /c runs the .bat in its own process group; one CTRL_BREAK_EVENT; then it reports whether the prompt was
printed, whether cmd.exe ended by itself within 20 s (stdin an open, unanswered pipe unless the variant says otherwise) and cmd.exe's exit code."""
import os, signal, subprocess, sys, tempfile, threading, time

if os.name != "nt":
    print("skip: Windows only"); sys.exit(0)
d = tempfile.mkdtemp(prefix="lau1823_")
child = os.path.join(d, "child.py")
ready = os.path.join(d, "ready")
open(child, "w").write(
    "import os, signal, sys, time\n"
    "signal.signal(signal.SIGBREAK, signal.default_int_handler)\n"
    "open(%r, 'w').close()\n"
    "try:\n    for _ in range(1200):\n        time.sleep(0.1)\nexcept KeyboardInterrupt:\n    print('child: stopped', flush=True)\n    sys.exit(0)\n" % ready)
PY = sys.executable
V = {
    "plain": '@echo off\r\n"%s" "%s"\r\n' % (PY, child),
    "plain_exit_b": '@echo off\r\n"%s" "%s"\r\nexit /b %%errorlevel%%\r\n' % (PY, child),
    "child_stdin_nul": '@echo off\r\n"%s" "%s" < nul\r\n' % (PY, child),
    "nested_cmd": '@echo off\r\ncmd /d /c ""%s" "%s""\r\n' % (PY, child),
    "start_b_wait": '@echo off\r\nstart "" /b /wait "%s" "%s"\r\n' % (PY, child),
    "plain_cmd_stdin_nul": None,     # the plain .bat, cmd.exe's own stdin = NUL
}
rows = []
for name, body in V.items():
    bat = os.path.join(d, name + ".bat")
    open(bat, "w", newline="").write(body if body is not None else V["plain"])
    if os.path.exists(ready):
        os.remove(ready)
    stdin = subprocess.DEVNULL if name == "plain_cmd_stdin_nul" else subprocess.PIPE
    p = subprocess.Popen(["cmd.exe", "/d", "/c", bat], stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    buf = []
    def rd(p=p, buf=buf):
        while True:
            b = os.read(p.stdout.fileno(), 4096)
            if not b:
                return
            buf.append(b.decode("utf-8", "replace"))
    t = threading.Thread(target=rd, daemon=True); t.start()
    t0 = time.time()
    while time.time() - t0 < 30 and not os.path.exists(ready):
        time.sleep(0.1)
    time.sleep(0.5)
    os.kill(p.pid, signal.CTRL_BREAK_EVENT)          # this variant's own process group only
    try:
        p.wait(timeout=20); ended = True
    except subprocess.TimeoutExpired:
        ended = False
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)     # this probe's own process, by PID
    t.join(timeout=5)
    out = "".join(buf)
    rows.append((name, os.path.exists(ready), "(Y/N)" in out, ended, None if not ended else hex(p.returncode & 0xFFFFFFFF), "child: stopped" in out))
print("| variant | child started | prompt printed | cmd ended by itself in 20 s | cmd exit code | child stopped cleanly |")
for r in rows:
    print("| %s | %s | %s | %s | %s | %s |" % r)
print("PROBE DONE lau1823_batch_prompt_probe"); sys.exit(0)
