#!/usr/bin/env python3
"""LAUNCHER-1802, Windows live check (windows.yml): the kit's moe-cache.exe (winget's / scoop's command: tools/win_launcher.c runs moe-cache.bat, which runs
bin\\moe-cache-ui.bat, which runs `njae ui`) gets one real CTRL_BREAK_EVENT in its own console process group, as Ctrl+Break in its console sends.
The launcher's Python takes Ctrl+Break as Ctrl-C (LAUNCHER-1787); the question is the .exe and cmd.exe around it. Asserts:
  1. moe-cache.exe does not end with 0xC000013A (Windows' hard Ctrl+Break exit, no waiting for its child);
  2. it does not end while the launcher's Python still runs (the user's prompt would come back in the middle of the exit work);
  3. cmd.exe (running moe-cache.bat) asks Windows' "Terminate batch job (Y/N)?" (plain batch behaviour, as for Ctrl+C; main 12-27 option A, documented in
     README_WINDOWS.txt); the test answers Y on stdin and the exe then ends within 60 s;
  4. the exe passes cmd.exe's exit code on (read through a handle to cmd.exe opened before the Ctrl+Break);
  5. no launcher Python is left.
Env KIT (the unzipped kit folder). Skips off Windows."""
import os, socket, subprocess, sys, tempfile, threading, time

if os.name != "nt":
    print("skip: Windows only"); sys.exit(0)
KIT = os.environ["KIT"]
EXE = os.path.join(KIT, "moe-cache.exe")
bad = 0


def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def listening(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def procs():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process | ForEach-Object { '{0} {1} {2}' -f $_.ProcessId, $_.ParentProcessId, $_.Name }"],
                         capture_output=True, text=True).stdout
    rows = []
    for l in out.splitlines():
        p = l.split(None, 2)
        if len(p) == 3 and p[0].isdigit() and p[1].isdigit():
            rows.append((int(p[0]), int(p[1]), p[2].strip().lower()))
    return rows


def descendants(root):
    rows = procs(); found, todo = [], [root]
    while todo:
        r = todo.pop()
        for pid, ppid, name in rows:
            if ppid == r and pid not in [f[0] for f in found]:
                found.append((pid, name)); todo.append(pid)
    return found


def running(pid):
    return str(pid) in subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/NH"], capture_output=True, text=True).stdout


port = free_port()
env = dict(os.environ, XDG_CACHE_HOME=os.path.join(tempfile.mkdtemp(), "cache"))
env.pop("MOE_CACHE_LIB", None)
p = subprocess.Popen([EXE, "--no-browser", "--ui-port", str(port)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     env=env, cwd=KIT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
buf = []


def reader():                                            # critic 857cbfd0 F2: raw chunks, not lines: cmd.exe's batch prompt has no newline
    fd = p.stdout.fileno()
    while True:
        b = os.read(fd, 4096)
        if not b:
            return
        buf.append(b.decode("utf-8", "replace"))


rd = threading.Thread(target=reader, daemon=True)
rd.start()
pys = []
try:
    t0 = time.time()
    while time.time() - t0 < 120 and p.poll() is None and not listening(port):
        time.sleep(0.5)
    check(listening(port), "the control page came up through moe-cache.exe (%.0f s)" % (time.time() - t0))
    kids = descendants(p.pid)
    pys = [pid for pid, name in kids if name.startswith("python")]
    cmds = [pid for pid, name in kids if name == "cmd.exe"]
    import ctypes  # noqa: E402
    from ctypes import wintypes  # noqa: E402
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    hcmd = k32.OpenProcess(0x1000 | 0x00100000, False, cmds[0]) if cmds else None      # PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE: its exit code stays readable
    check(bool(hcmd), "cmd.exe runs moe-cache.bat under moe-cache.exe (%s)" % cmds)
    check(bool(pys), "the launcher's Python runs under moe-cache.exe (%s)" % pys)
    import signal  # noqa: E402
    try:
        os.kill(p.pid, signal.CTRL_BREAK_EVENT)          # to moe-cache.exe's own process group: the exe, cmd.exe and the launcher, never this test
    except OSError as e:
        check(False, "this runner cannot send CTRL_BREAK_EVENT (%r): not a launcher result" % (e,))
    exe_end = py_end = None
    py_alive_at_exe_end = []
    answered = False
    t1 = time.time()
    while time.time() - t1 < 90 and (exe_end is None or py_end is None):      # TOOLS-2065: a server under it is reached by the 30 s fallback
        if not answered and "(Y/N)" in "".join(buf):
            p.stdin.write(b"Y\r\n"); p.stdin.flush(); answered = True         # option A: the user answers the batch question
        if exe_end is None and p.poll() is not None:
            exe_end = time.time()
            py_alive_at_exe_end = [x for x in pys if running(x)]
        if py_end is None and not any(running(x) for x in pys):
            py_end = time.time()
        time.sleep(0.1)
    rc = p.returncode
    if exe_end is None:                                  # say what is still waiting (diagnosis: cmd.exe at its batch prompt, or the launcher)
        print("  still running 90 s after Ctrl+Break, under moe-cache.exe: %s" % descendants(p.pid))
    else:
        print("  note group-only break: moe-cache.exe ended %.1f s after it (a server under it is reached by the 30 s fallback, TOOLS-2065)" % (exe_end - t1))
    check(answered, "cmd.exe asked 'Terminate batch job (Y/N)?' and the test answered Y")
    check(exe_end is not None, "moe-cache.exe ended by itself within 90 s after Ctrl+Break and the answer (rc %s)" % rc)
    code = wintypes.DWORD(0)
    got = bool(hcmd) and k32.GetExitCodeProcess(hcmd, ctypes.byref(code))
    check(got and exe_end is not None and (rc & 0xFFFFFFFF) == code.value, "the exe passes cmd.exe's exit code on (exe %s, cmd.exe %s)" % (None if rc is None else hex(rc & 0xFFFFFFFF), hex(code.value) if got else None))
    check(rc is not None and (rc & 0xFFFFFFFF) != 0xC000013A, "not the hard Ctrl+Break exit 0xC000013A (rc %s): the exe waited for its child" % (None if rc is None else hex(rc & 0xFFFFFFFF)))
    check(exe_end is not None and not py_alive_at_exe_end, "moe-cache.exe did not end while the launcher's Python still ran (alive at its end: %s)" % (py_alive_at_exe_end if exe_end else "n/a"))
    if p.poll() is None:                                 # the stdout pipe stays open while the exe runs: stop this test's own exe (by PID) before reading
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    rd.join(timeout=10)
    out = "".join(buf)
    print("  output tail: %r" % out[-600:])
finally:
    left = [x for x in pys if running(x)]
    check(not left, "no launcher Python left (%s)" % left)
    if p.poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)     # this test's own processes only, by PID
    for x in left:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(x)], capture_output=True)
if bad:
    print("".join(buf)[-4000:])
print("FAIL lau1802_exe_break_live" if bad else "PASS lau1802_exe_break_live"); sys.exit(1 if bad else 0)
