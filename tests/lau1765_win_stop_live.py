#!/usr/bin/env python3
"""LAUNCHER-1765, Windows live half (windows.yml): a real launcher on the small model and the official llama-server, stopped through its named stop event
(what the control page and the on-demand listener now do first) instead of TerminateProcess. Asserts: the launcher ends by itself, says the stop line, its
plan file plans/port-PORT.json is gone, and its llama-server child is gone. Env GGUF (model), LLAMA_SERVER (llama-server.exe). Skips off Windows."""
import json, os, re, subprocess, sys, tempfile, threading, time, urllib.request

if os.name != "nt":
    print("skip: Windows only (the Linux half is tests/lau1765_stop_test.py)"); sys.exit(0)
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "bin"))
import moe_cache_stopevent as se  # noqa: E402

GGUF, SRV, PORT = os.environ["GGUF"], os.environ["LLAMA_SERVER"], 8511
T = tempfile.mkdtemp()
env = dict(os.environ, XDG_CACHE_HOME=os.path.join(T, "cache"), MOE_CACHE_NO_AUTOTUNE="1", MOE_CACHE_DEBUG="1")      # DEBUG: the removal line shows on every run (the diagnosis)
cmd = [sys.executable, os.path.join(R, "bin", "moe_cache.py"), "server", GGUF, "--llama-server", SRV, "--port", str(PORT), "--ctx", "2048", "--no-mtp", "--no-ngram"]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, errors="replace")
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
try:                                             # LAUNCHER-2066 (Haiku note A): an error before the end still cleans up this test's own processes
    t0 = time.time()
    while time.time() - t0 < 240 and p.poll() is None and not health():
        time.sleep(1)
    check(health(), "the server came up (%.0f s)" % (time.time() - t0))
    plan = next((m.group(1).strip() for l in lines for m in [re.search(r"(?:moe-cache|njae): plan file: (.+)$", l)] if m), None)
    check(bool(plan) and os.path.isfile(plan), "the launcher wrote its plan file (%s)" % plan)
    kids = children(p.pid)
    check(bool(kids), "llama-server runs as the launcher's child (%s)" % kids)
    t1 = time.time()
    ended = se.request_stop(p.pid, timeout=90, proc=p)
    check(ended, "the stop event ended the launcher by itself (%.1f s, rc %s)" % (time.time() - t1, p.returncode))
    time.sleep(2)
    text = "\n".join(lines)
    check("stop asked (control page or on-demand listener)" in text, "the launcher said the stop line")
    check("cleaning up before exit" in text, "llama-server ran its own exit path ('cleaning up before exit'): the stop reached it as Ctrl+Break, not TerminateProcess (TOOLS-2065)")
    check("Received second interrupt" not in text, "llama-server got one stop signal, not two (a second one force-exits it; critic 270025aa)")
    check(plan is not None and not os.path.exists(plan), "its plan file is gone (atexit ran)")
    rm = [l for l in lines if l.startswith("njae: plan file removed")]
    print("  diagnosis (every run, main 12-26): atexit removal line: %s" % (rm[0] if rm else "NONE (atexit did not run, or the file was not this launcher's)"))
    check(not rm or "no longer matched" not in rm[0], "the plan record still matched the file at exit (else a record bug: the line names the keys)")
    if plan and os.path.exists(plan):                  # diagnosis for the CI log: whose file is it, and was it rewritten after the start
        try:
            cur = json.load(open(plan, encoding="utf-8"))
            print("  plan file left: launcher_pid %s (launcher was %d), keys %s, mtime %.1f s after the start" % (cur.get("launcher_pid"), p.pid, sorted(cur)[:12], os.path.getmtime(plan) - t0))
        except Exception as e:
            print("  plan file left, unreadable: %r" % e)
finally:
    left = [k for k in kids if running(k)]
    check(not left, "no llama-server left (%s)" % left)
    if p.poll() is None or left:                 # cleanup of this test's own processes only, by PID
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        for k in left:
            if ui.server_running(k):             # LAUNCHER-2066 (Haiku note B): kill a pid only while it is still a llama* process, never a reused pid
                subprocess.run(["taskkill", "/F", "/PID", str(k)], capture_output=True)
if bad:
    print("\n".join(lines[-40:]))
print(f"lau1765 windows stop: {bad} problem(s)"); sys.exit(1 if bad else 0)
