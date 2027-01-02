#!/usr/bin/env python3
"""LAUNCHER-1787, Windows live check (windows.yml): a real launcher on the small model and the official llama-server, in its own console process group,
gets one real CTRL_BREAK_EVENT (what Ctrl+Break in its console sends; PC a8_stops 12-26 ended it with 0xC000013A and no exit work). Asserts: the launcher
ends by itself within 60 s with an exit code other than 0xC000013A, its plan file plans/port-PORT.json is gone (atexit ran), and its llama-server child is
gone. Env GGUF (model), LLAMA_SERVER (llama-server.exe). Skips off Windows.
TOOLS-2065 (critic c3f4f968): --console-parent is the key-press case. This file runs itself (--console) in a new console, so the runner's own console is
untouched, starts the launcher there and sends a console-wide CTRL_BREAK_EVENT (GenerateConsoleCtrlEvent group 0: every process on the console, as the key
does). llama-server is in its own process group, so this checks that the console still gives it the break: clean exit, one signal, well before the 30 s
fallback."""
import json, os, re, subprocess, sys, tempfile, threading, time, urllib.request

if os.name != "nt":
    print("skip: Windows only (the Linux half is tests/lau1765_stop_test.py)"); sys.exit(0)
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "bin"))

GGUF, SRV, PORT = os.environ["GGUF"], os.environ["LLAMA_SERVER"], 8512
CONSOLE = "--console" in sys.argv          # the key-press case (TOOLS-2065), run inside its own console
if "--console-parent" in sys.argv:         # start the key-press case in a console of its own, relay its output and result
    out = os.path.join(tempfile.mkdtemp(), "console.log")
    with open(out, "w") as f:
        c = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--console"], stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_CONSOLE)
        try:
            rc = c.wait(timeout=420)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(c.pid)], capture_output=True); rc = 1
    print(open(out, errors="replace").read()); sys.exit(rc)
T = tempfile.mkdtemp()
env = dict(os.environ, XDG_CACHE_HOME=os.path.join(T, "cache"), MOE_CACHE_NO_AUTOTUNE="1", MOE_CACHE_DEBUG="1")      # DEBUG: the removal line shows on every run (the diagnosis)
cmd = [sys.executable, os.path.join(R, "bin", "moe_cache.py"), "server", GGUF, "--llama-server", SRV, "--port", str(PORT), "--ctx", "2048", "--no-mtp", "--no-ngram"]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, errors="replace",
                     creationflags=0 if CONSOLE else subprocess.CREATE_NEW_PROCESS_GROUP)     # --console: the launcher shares this console and group, as in a terminal
lines = []
threading.Thread(target=lambda: [lines.append(l.rstrip()) for l in p.stdout], daemon=True).start()
bad = 0


def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)


def health():
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3) as r:
            return json.loads(r.read()).get("status") == "ok"
    except Exception:
        return False


import moe_cache_ui as ui      # noqa: E402  LAUNCHER-2066: the launcher's own server lookup (a llama* image below the launcher), and an image-checked alive test


def children(ppid):
    """The launcher's llama-server (LAUNCHER-2066: every child pid was counted before, so a helper child or a reused pid read as a server left)."""
    k = ui.child_pid(ppid)
    return [k] if k else []


def running(pid):
    if not ui.win_procs():      # critic 3365c4be N1: an empty process list (the snapshot failed) is a FAIL, never "no server left"; the launcher tree is then killed (taskkill /T), an unverified pid is not
        check(False, "the Windows process list is empty (Toolhelp snapshot failed): pid %s cannot be judged" % pid)
        return True
    return ui.server_running(pid)


kids = []
try:
    t0 = time.time()
    while time.time() - t0 < 240 and p.poll() is None and not health():
        time.sleep(1)
    check(health(), "the server came up (%.0f s)" % (time.time() - t0))
    plan = next((m.group(1).strip() for l in lines for m in [re.search(r"(?:moe-cache|njae): plan file: (.+)$", l)] if m), None)
    check(bool(plan) and os.path.isfile(plan), "the launcher wrote its plan file (%s)" % plan)
    kids = children(p.pid)
    check(bool(kids), "llama-server runs as the launcher's child (%s)" % kids)
    t1 = time.time()
    import signal  # noqa: E402
    try:
        if CONSOLE:
            import ctypes  # noqa: E402
            signal.signal(signal.SIGBREAK, lambda n, f: None)      # this runner stays up to check
            if not ctypes.windll.kernel32.GenerateConsoleCtrlEvent(signal.CTRL_BREAK_EVENT, 0):   # group 0: every process on this console, as the key does
                raise OSError(ctypes.GetLastError(), "GenerateConsoleCtrlEvent")
        else:
            os.kill(p.pid, signal.CTRL_BREAK_EVENT)      # to the launcher's own process group only (a script's break); the server has a group of its own
    except OSError as e:                             # critic c18560aa F2: said as the runner's, not the launcher's, and still a FAIL (no skip)
        check(False, "this runner cannot send CTRL_BREAK_EVENT (%r): not a launcher result" % (e,))
        print("\n".join(lines[-40:])); sys.exit(1)        # the finally below still stops this test's processes
    # critic 4c8d7bf3 F4: no second Ctrl+Break here. Granite's server stops in about 0.2 s, so a second one would land in the exit work (a coin flip,
    # proving nothing); a second Ctrl+Break or Ctrl-C during the exit work is LAUNCHER-1788. Escalation of a hung server: untested live, the
    # unit test shows the handler raises on every call (the second-Ctrl-C path gets it).
    try:
        p.wait(timeout=60 if CONSOLE else 90)      # group-only: the server is reached by the 30 s fallback (TOOLS-2065)
    except subprocess.TimeoutExpired:
        pass
    took = time.time() - t1
    check(p.poll() is not None, "Ctrl+Break ended the launcher by itself (%.1f s, rc %s; group-only: up to 90 s)" % (took, p.returncode))
    if CONSOLE:     # critic c3f4f968: the console gave the server the break itself, not the 30 s fallback (STOP_TERM_S, mcinc_child.py)
        check(took < 15, "key-press case: stopped in %.1f s, well before the 30 s fallback (the console gave the server the break)" % took)
    else:           # a break to the launcher's group only reaches the server by the fallback's Ctrl+Break: said, not judged
        print("  note group-only break: %.1f s (the server is reached by the 30 s fallback)" % took)
    check(p.returncode is not None and (p.returncode & 0xFFFFFFFF) != 0xC000013A, "not the hard Ctrl+Break exit 0xC000013A (rc %s): the launcher ran its exit work" % p.returncode)
    time.sleep(2)
    check(plan is not None and not os.path.exists(plan), "its plan file is gone (atexit ran)")
    check(any("cleaning up before exit" in l for l in lines), "llama-server ran its own exit path ('cleaning up before exit'): it got a Ctrl+Break, from the console or the launcher's fallback (TOOLS-2065)")
    check(not any("Received second interrupt" in l for l in lines), "llama-server got one stop signal, not two (a second one force-exits it; critic 270025aa)")
finally:                                         # cleanup of this test's own processes always runs (critic F2: port 8512, the next step)
    left = [k for k in kids if running(k)]
    check(not left, "no llama-server left (%s)" % left)
    if p.poll() is None or left:                 # cleanup of this test's own processes only, by PID
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        for k in left:
            if ui.server_running(k):             # LAUNCHER-2066 (Haiku note B): kill a pid only while it is still a llama* process, never a reused pid
                subprocess.run(["taskkill", "/F", "/PID", str(k)], capture_output=True)
if bad:
    print("\n".join(lines[-40:]))
print(f"lau1787 windows ctrl+break{' (key-press case)' if CONSOLE else ''}: {bad} problem(s)"); sys.exit(1 if bad else 0)
