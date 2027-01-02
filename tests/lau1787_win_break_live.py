#!/usr/bin/env python3
"""LAUNCHER-1787, Windows live check (windows.yml): a real launcher on the small model and the official llama-server, in its own console process group,
gets one real CTRL_BREAK_EVENT (what Ctrl+Break in its console sends; PC a8_stops 12-26 ended it with 0xC000013A and no exit work). Asserts: the launcher
ends by itself within 60 s with an exit code other than 0xC000013A, its plan file plans/port-PORT.json is gone (atexit ran), and its llama-server child is
gone. Env GGUF (model), LLAMA_SERVER (llama-server.exe). Skips off Windows."""
import json, os, re, subprocess, sys, tempfile, threading, time, urllib.request

if os.name != "nt":
    print("skip: Windows only (the Linux half is tests/lau1765_stop_test.py)"); sys.exit(0)
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "bin"))

GGUF, SRV, PORT = os.environ["GGUF"], os.environ["LLAMA_SERVER"], 8512
T = tempfile.mkdtemp()
env = dict(os.environ, XDG_CACHE_HOME=os.path.join(T, "cache"), MOE_CACHE_NO_AUTOTUNE="1", MOE_CACHE_DEBUG="1")      # DEBUG: the removal line shows on every run (the diagnosis)
cmd = [sys.executable, os.path.join(R, "bin", "moe_cache.py"), "server", GGUF, "--llama-server", SRV, "--port", str(PORT), "--ctx", "2048", "--no-mtp", "--no-ngram"]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, errors="replace", creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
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
        os.kill(p.pid, signal.CTRL_BREAK_EVENT)      # to the launcher's own process group: the launcher and its llama-server, never this test
    except OSError as e:                             # critic c18560aa F2: said as the runner's, not the launcher's, and still a FAIL (no skip)
        check(False, "this runner cannot send CTRL_BREAK_EVENT (%r): not a launcher result" % (e,))
        print("\n".join(lines[-40:])); sys.exit(1)        # the finally below still stops this test's processes
    # critic 4c8d7bf3 F4: no second Ctrl+Break here. Granite's server stops in about 0.2 s, so a second one would land in the exit work (a coin flip,
    # proving nothing); a second Ctrl+Break or Ctrl-C during the exit work is LAUNCHER-1788. Escalation of a hung server: untested live, the
    # unit test shows the handler raises on every call (the second-Ctrl-C path gets it).
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pass
    check(p.poll() is not None, "Ctrl+Break ended the launcher by itself (%.1f s, rc %s)" % (time.time() - t1, p.returncode))
    check(p.returncode is not None and (p.returncode & 0xFFFFFFFF) != 0xC000013A, "not the hard Ctrl+Break exit 0xC000013A (rc %s): the launcher ran its exit work" % p.returncode)
    time.sleep(2)
    check(plan is not None and not os.path.exists(plan), "its plan file is gone (atexit ran)")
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
print(f"lau1787 windows ctrl+break: {bad} problem(s)"); sys.exit(1 if bad else 0)
