#!/usr/bin/env python3
"""desktop_test suite (7 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/desktop_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: awake_test ====
#!/usr/bin/env python3
"""Keep-awake check (idea I47): while the server runs the machine must not sleep, and nothing else changes. No model, no llama-server.
   python3 tests/awake_test.py
Linux: `systemd-inhibit --what=sleep:idle` (skipped quietly when systemd-inhibit/logind is not there, e.g. a container),
a helper process holds the lock (shown in `systemd-inhibit --list`), llama-server itself is not wrapped, and the lock goes when the launcher releases it or is killed.
Windows: SetThreadExecutionState is set (the returned release call clears it). --allow-sleep and NJAE_ALLOW_SLEEP=1 change nothing."""
import os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

cmd = [sys.executable, "-c", "import time; time.sleep(4)"]
os.environ.pop("MOE_CACHE_ALLOW_SLEEP", None)

c, rel, note = mc.keep_awake(cmd, allow_sleep=True)
check(c == cmd and "may sleep" in note, f"--allow-sleep: command unchanged, one line says so ({note[:60]})")
os.environ["MOE_CACHE_ALLOW_SLEEP"] = "1"
c, rel, note = mc.keep_awake(cmd)
check(c == cmd and "may sleep" in note, "NJAE_ALLOW_SLEEP=1 does the same")
del os.environ["MOE_CACHE_ALLOW_SLEEP"]


def locks():
    try:
        return subprocess.run(["systemd-inhibit", "--list", "--no-pager"], capture_output=True, text=True).stdout
    except OSError:
        return ""


def lock_pids():
    """PIDs of the njae keep-awake locks listed now (the PID column is the systemd-inhibit process)."""
    pids = set()
    for line in locks().splitlines():
        if "llama-server is running" in line:
            m = re.match(r"\S+\s+\d+\s+\S+\s+(\d+)\s", line)
            if m:
                pids.add(int(m.group(1)))
    return pids


def ppid(pid):
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return int(fh.read().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return -1


def own_locks(root):
    """The locks whose helper is a child of `root`. A real launcher of another session (or another test run) on the same machine holds a lock with the
    same text and may start or stop it at any moment, so counting all of them made this test fail once (pc-ci-script session); only children of the
    process this test started count."""
    return {p for p in lock_pids() if ppid(p) == root}


def wait_for(cond, limit=20.0):
    """Poll until cond() is true (systemd-inhibit registers its lock, and drops it, a moment after the process starts or the pipe closes)."""
    end = time.time() + limit
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.1)
    return cond()


def diag(root):
    """What a failed lock wait shows (LAUNCHER-1967: the CI failure printed nothing but FAIL): the raw `--list` and the helpers of `root`."""
    try:
        r = subprocess.run(["systemd-inhibit", "--list", "--no-pager"], capture_output=True, text=True, timeout=10)
        lst = f"--list rc {r.returncode}: {r.stdout.strip()[-600:]!r} stderr {r.stderr.strip()[-200:]!r}"
    except Exception as e:
        lst = f"--list failed: {e!r}"
    kids = subprocess.run(["ps", "-o", "pid,ppid,stat,args", "--ppid", str(root)], capture_output=True, text=True).stdout.strip()
    print(f"  note: no lock of pid {root} listed; {lst}; children:\n{kids}")


def listed_or_diag(root, what):
    ok = wait_for(lambda: len(own_locks(root)) == 1)
    if not ok:
        diag(root)
    check(ok, what)


if sys.platform.startswith("linux"):
    # LAUNCHER-1967: a systemd-inhibit that stays alive past the first 0.3 s and then fails (or stalls) without taking the lock must not be reported
    # as "keeping the machine awake" (CI quick 52831029949 printed it and no lock was ever listed). Fakes on PATH stand in for it.
    import tempfile
    fk = tempfile.mkdtemp()
    old_path = os.environ["PATH"]
    for name, body in (("slow-refusal", "sleep 1; exit 1"), ("stalled", "exec cat")):
        d = os.path.join(fk, name)
        os.makedirs(d)
        with open(os.path.join(d, "systemd-inhibit"), "w") as fh:
            fh.write('#!/bin/sh\nif [ "$1" = "--list" ]; then echo "WHO UID USER PID COMM WHAT WHY MODE"; exit 0; fi\n' + body + "\n")
        os.chmod(os.path.join(d, "systemd-inhibit"), 0o755)
    for name in ("slow-refusal", "stalled"):
        os.environ["PATH"] = os.path.join(fk, name) + os.pathsep + old_path
        lines, t0 = [], time.time()
        c, rel, note = mc.keep_awake(cmd, say=lines.append)
        took = time.time() - t0
        check(c == cmd and note == "" and took < 1.0, f"a helper that never takes the lock ({name}): keep_awake returns at once, the server never waits for the check ({took:.2f} s)")
        check(rel.done.wait(10) and not rel.held["held"], f"...the check ends without a lock ({name})")
        want_warn = name == "stalled"
        check(not any("keeping the machine awake" in x for x in lines) and (any("not listed" in x for x in lines) == want_warn),
              f"...never says 'keeping awake'; a live helper whose lock is not listed says so once, a refusal is quiet ({name}: {lines})")
        rel()
    # F1: a fake that DOES take the lock (it writes its pid, which --list prints), to see which thread-local state the check thread's line meets
    d = os.path.join(fk, "works")
    os.makedirs(d)
    pidf = os.path.join(fk, "works.pid")
    with open(os.path.join(d, "systemd-inhibit"), "w") as fh:
        fh.write('#!/bin/sh\nif [ "$1" = "--list" ]; then echo "WHO UID USER PID COMM WHAT WHY MODE"; '
                 f'p=$(cat {pidf} 2>/dev/null); [ -n "$p" ] && echo "fakewho 0 u $p cat sleep:idle llama-server is running block"; exit 0; fi\n'
                 f'echo $$ > {pidf}\nexec cat\n')
    os.chmod(os.path.join(d, "systemd-inhibit"), 0o755)
    import contextlib, io
    os.environ["PATH"] = d + os.pathsep + old_path
    for what, quiet, notes in (("plain caller: the line is printed", 0, None), ("quiet caller: nothing printed, a notes recorder still gets it", 1, []),
                               ("quiet caller with no recorder: nothing printed", 1, None)):
        buf, rec = io.StringIO(), ([] if notes is not None else None)
        if os.path.exists(pidf):
            os.remove(pidf)
        mc._TL.quiet, mc._TL.notes = quiet, ([rec] if rec is not None else [])
        try:
            with contextlib.redirect_stdout(buf):
                c, rel, note = mc.keep_awake(cmd)
                held_ok = rel.done.wait(10) and rel.held["held"]
        finally:
            mc._TL.quiet, mc._TL.notes = 0, []
        printed = "keeping the machine awake" in buf.getvalue()
        got = rec is not None and any("keeping the machine awake" in t for t, _e in rec)
        check(held_ok and printed == (not quiet) and (got if quiet and notes is not None else True), f"keep-awake line, {what} (held {held_ok}, printed {printed}, recorded {got})")
        rel()
        check(rel.done.is_set() and not os.path.exists(f"/proc/{open(pidf).read().strip()}") if os.path.exists(pidf) and open(pidf).read().strip() else True,
              "...release() ends the helper")
    os.environ["PATH"] = old_path
    shutil.rmtree(fk, ignore_errors=True)

# F3: an exception out of the server run still stops the keep-awake helper (and its check thread)
_calls, _real_ka, _real_inner = [], mc.keep_awake, mc._run_child_once
mc.keep_awake = lambda c, allow_sleep=False, say=None: (c, (lambda: _calls.append("released")), "")
def _boom(*a, **k):
    raise RuntimeError("boom")
mc._run_child_once = _boom
try:
    mc.run_child_once(cmd, {})
    raised = False
except RuntimeError:
    raised = True
finally:
    mc.keep_awake, mc._run_child_once = _real_ka, _real_inner
check(raised and _calls == ["released"], f"an exception out of the server run still releases the keep-awake helper (raised {raised}, calls {_calls})")

if lock_pids():
    print(f"  note: {len(lock_pids())} njae keep-awake lock(s) of other launchers are held on this machine; counting only this test's own")
lines = []
c, rel, note = mc.keep_awake(cmd, say=lines.append)
done = getattr(rel, "done", None)
if done is not None:
    done.wait(10)                          # the check runs beside the server; here it is awaited to learn whether logind gave a lock
if mc.WINDOWS:
    check("keeping the PC awake" in note and c == cmd, f"Windows: power request set, command unchanged ({note[:50]})")
    rel()
    check(True, "release call runs")
elif done is not None and not rel.held["held"] and subprocess.run(["systemd-inhibit", "--what=sleep:idle", "--who=probe", "--why=awake_test probe", "--mode=block", "true"],
                                                                 capture_output=True).returncode == 0:
    # F2: a plain systemd-inhibit takes a lock on this machine (CI's logind lists locks but refuses ours at once, so a readable list alone is no proof),
    # so keep_awake must hold one too: a real-systemd regression must not pass as 'skipped quietly'
    diag(os.getpid())
    check(False, "systemd-inhibit can take a lock here, so keep_awake must hold one (F2)")
elif done is not None and rel.held["held"]:
    check(c == cmd and any("keeping the machine awake" in x for x in lines), "Linux: the command stays llama-server's own (not wrapped)")
    me = os.getpid()
    listed_or_diag(me, "the lock is listed while the server runs (one of ours)")
    mine = own_locks(me)
    rel()
    check(wait_for(lambda: not (mine & lock_pids())), "the lock is gone after release")
    # a launcher that dies without releasing (kill -9) must not leave the lock: run the keep-awake in a child process and kill it
    code = "import sys, time; sys.path.insert(0, %r); import moe_cache as mc; c, r, n = mc.keep_awake(['x']); print('up', flush=True); time.sleep(60)" % os.path.join(HERE, "bin")
    q = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    q.stdout.readline()
    listed_or_diag(q.pid, "a second launcher holds a lock")
    mine = own_locks(q.pid)
    q.kill(); q.wait()
    check(wait_for(lambda: not (mine & lock_pids())), "killed launcher (kill -9): the lock is released by the closing pipe")
else:
    check(c == cmd, "no systemd-inhibit / logind here: skipped quietly, command unchanged")

print("awake test: " + ("PASS" if not fails else "FAILED: " + "; ".join(fails)))
sys.exit(1 if fails else 0)
# ==== end: awake_test ====
# ==== case: doctor_test ====
#!/usr/bin/env python3
"""doctor / check preflight (N34): `doctor` is `check`, ends with an overview table of the machine and a list of what to fix. No model, no llama-server.
   python3 tests/doctor_test.py"""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAUNCH = os.path.join(HERE, "bin", "moe_cache.py")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def run(*args):
    env = dict(os.environ)
    env.pop("LLAMA_SERVER", None)
    env["XDG_CACHE_HOME"] = tempfile.mkdtemp()
    r = subprocess.run([sys.executable, LAUNCH, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, env=env)
    return r.returncode, r.stdout + r.stderr

missing = os.path.join(tempfile.mkdtemp(), "no-such-llama-server")
rc, out = run("doctor", "--llama-server", missing)
check(rc == 1, f"doctor with a missing llama-server exits 1 ({rc})")
check("this machine at a glance" in out and "what to fix" in out, "the overview table and the fix list are printed")
check("[FAIL] llama-server" in out and "not found" in out, "the missing llama-server is a FAIL line")
check(any(l.strip().startswith("[FAIL] llama-server") for l in out.split("what to fix")[1].splitlines()), "...and is repeated under 'what to fix' with its remedy")
check("system" in out.split("at a glance")[1] and "ram" in out.split("at a glance")[1], "system and RAM rows are filled")
rc2, out2 = run("check", "--llama-server", missing)
check(rc2 == rc and "this machine at a glance" in out2, "check prints the same (one command, doctor is its name)")
rc3, out3 = run("doctor", "--help")
check(rc3 == 0 and "--llama-server" in out3, "doctor --help works")
rc4, out4 = run("--help")
check("doctor" in out4, "the top help names doctor")
print("doctor test: " + ("PASS" if not fails else "FAILED: " + "; ".join(fails)))
sys.exit(1 if fails else 0)
# ==== end: doctor_test ====
# ==== case: diffusion_test ====
#!/usr/bin/env python3
"""`njae diffusion` (S3 of the diffusion plan): the command and environment it builds for llama-diffusion-cli. No model, no llama.cpp: a fake
   cli file and a small fake gguf are enough because --dry-run only prints. Same checks on Linux and Windows.
   python3 tests/diffusion_test.py"""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAUNCH = os.path.join(HERE, "bin", "moe_cache.py")
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp()
model = os.path.join(tmp, "m.gguf"); open(model, "wb").write(b"GGUF" + b"\0" * 4096)     # 4 KB: "fits" in any memory
cli = os.path.join(tmp, "llama-diffusion-cli" + (".exe" if os.name == "nt" else "")); open(cli, "w").write("x")
lib = os.path.join(tmp, "plugin.so"); open(lib, "wb").write(b"moe-cache-api=3\0")

def run(*args, env=None):
    e = dict(os.environ, XDG_CACHE_HOME=tmp, MOE_CACHE_LIB=lib)
    e.pop("MOE_CACHE_MAX_RAM_GB", None); e.update(env or {})
    r = subprocess.run([sys.executable, LAUNCH, "diffusion", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, env=e)
    return r.returncode, r.stdout + r.stderr

# a model that fits: stock, no plugin variables. --ram 8: "fits" must not follow this machine's memory (under a 1 GB cgroup, cool_run -B, the
# 4 KB model plus the 1.5 GB headroom did not fit and the plugin path ran)
rc, out = run(model, "-p", "hi", "--cli", cli, "--dry-run", "--ram", "8")
check(rc == 0 and "running stock llama-diffusion-cli" in out and "MOE_CACHE" not in out.split("njae: running")[-1], "model fits: stock run, no plugin environment")
# forced plugin: environment, memory settings, experts on the CPU side
rc, out = run(model, "-p", "hi", "--cli", cli, "--always-plugin", "--ram", "3", "--max-ram", "20", "--load-method", "path", "--dry-run")
last = [l for l in out.splitlines() if "-ngl" in l][-1] if "-ngl" in out else ""; last = last.replace(chr(34), "")      # PowerShell form: $env:X="v"
check(rc == 0 and "GGML_BACKEND_PATH=" in last and "MOE_CACHE_RAM_GIB=2.794" in last and "MOE_CACHE_MAX_RAM_GB=20" in last and "MOE_CACHE_GGUF=" in last, "plugin run: backend path, cache size (3 GB = 2.794 GiB), cap, gguf")
check(" -ngl 0 " in last and "-ub 256 -b 256 -c 256" in last and "--diffusion-steps 64" in last and "--diffusion-block-length 32" in last, "default command: -ngl 0, canvas 256, 64 steps, blocks of 32")
check("canvas 256 tokens" in out and "64 steps" in out and "blocks of 32" in out, "prints canvas and steps")
check("-p hi" in last and "-s 42" in last, "prompt and seed passed")
# RND1 style: timestep schedule, no block length
rc, out = run(model, "-p", "hi", "--cli", cli, "--stock", "--eps", "0.001", "--algorithm", "1", "--temp", "0.5", "--canvas", "512", "--steps", "100", "--dry-run")
last = [l for l in out.splitlines() if "-ngl" in l][-1] if "-ngl" in out else ""; last = last.replace(chr(34), "")      # PowerShell form: $env:X="v"
check(rc == 0 and "--diffusion-eps 0.001" in last and "--diffusion-block-length" not in last and "--diffusion-algorithm 1" in last and "-ub 512" in last, "eps schedule: no block length, algorithm 1, canvas 512")
# llama.cpp's own asserts, caught before the model loads
rc, out = run(model, "-p", "hi", "--cli", cli, "--canvas", "250", "--dry-run")
check(rc != 0 and "multiple of --block" in out, "canvas not a multiple of the block: refused")
rc, out = run(model, "-p", "hi", "--cli", cli, "--steps", "63", "--dry-run")
check(rc != 0 and "multiple of the number of blocks" in out, "steps not divisible by the blocks: refused")
# --n-cpu-moe is ignored by llama-diffusion-cli: say so
rc, out = run(model, "-p", "hi", "--cli", cli, "--stock", "--dry-run", "--", "--n-cpu-moe", "20")
check(rc == 0 and "ignores --n-cpu-moe" in out, "--n-cpu-moe after -- gets a warning")
rc, out = run(model, "-p", "hi", "--cli", os.path.join(tmp, "nope"), "--stock")
check(rc != 0 and "llama-diffusion-cli not found" in out, "missing llama-diffusion-cli: clear message")
rc, out = run(model, "--stock", "--always-plugin", "--cli", cli, "--dry-run")
check(rc != 0 and "cannot go with" in out, "--stock with --always-plugin refused")
print("FAIL: %d" % len(fails) if fails else "all ok")
sys.exit(1 if fails else 0)
# ==== end: diffusion_test ====
# ==== case: mini_hw_test ====
#!/usr/bin/env python3
"""GUI-044 / GUI-046: the control page's mini window (ui/mini.html, /api/mini, /api/monitor?tail) and the hardware readings (bin/moe_cache_hw.py) without a model: readings are parsed
from recorded tool output, the real control-page server answers over HTTP, the mini page's script runs under node against a stub DOM (a recorded payload: tests/data/top_payload.json).
(The terminal monitor that used to share this file was removed before v0.3.8.)
   python3 tests/mini_hw_test.py"""
import http.server, json, os, re, shutil, stat, subprocess, sys, tempfile, threading, time, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-mini-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["XDG_CONFIG_HOME"] = os.path.join(TMP, "config")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_hw as hw  # noqa: E402
import moe_cache_monitor as mm  # noqa: E402
import moe_cache_ui as ui  # noqa: E402


fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# ---- hardware readings from recorded output ----
nv = "NVIDIA GeForce RTX 4060 Laptop GPU, 96, 59, 116.42, 140.00, 7012, 8188, 4, 8\n"
g = hw.parse_nvidia(nv)
check(g["name"].endswith("4060 Laptop GPU") and g["util"] == 96 and g["temp"] == 59 and abs(g["power"] - 116.42) < 1e-9 and g["power_limit"] == 140 and g["mem_used"] == 7012 * 2**20 and g["pcie_gen"] == 4 and g["pcie_width"] == 8, f"nvidia-smi line parsed ({g})")
g2 = hw.parse_nvidia("Quadro, [N/A], 40, [N/A], [N/A], 100, 2000, [N/A], [N/A]\nBig, 90, 70, 200, 250, 1, 2, 5, 16\n")
check(g2["name"] == "Big" and g2["cards"] == 2 and hw.parse_nvidia("")["cards"] if hw.parse_nvidia("") else hw.parse_nvidia("") is None, "nvidia-smi: the busiest of two cards; [N/A] becomes None; no output is None")
g3 = hw.parse_nvidia("X, [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A]")
check(g3["util"] is None and g3["mem_used"] is None and g3["pcie_gen"] is None, "nvidia-smi: every field [N/A] gives Nones, not a crash")
root = os.path.join(TMP, "drm"); dev = os.path.join(root, "card1", "device")
os.makedirs(os.path.join(dev, "hwmon", "hwmon3"))
for fn, val in (("vendor", "0x1002"), ("mem_info_vram_total", str(16 * 2**30)), ("mem_info_vram_used", str(4 * 2**30)), ("gpu_busy_percent", "37"), ("current_link_speed", "16.0 GT/s PCIe"), ("current_link_width", "16"),
                ("hwmon/hwmon3/temp1_input", "61000"), ("hwmon/hwmon3/power1_average", "95000000"), ("hwmon/hwmon3/power1_cap", "304000000")):
    open(os.path.join(dev, fn), "w").write(val + "\n")
a = hw.amd_sysfs(root)
check(a and a["util"] == 37 and a["temp"] == 61 and a["power"] == 95 and a["power_limit"] == 304 and a["mem_total"] == 16 * 2**30 and a["pcie_gen"] == 4 and a["pcie_width"] == 16, f"AMD sysfs card read without admin ({a})")
check(hw.amd_sysfs(os.path.join(TMP, "nothing")) is None, "AMD sysfs: no card is None")
check(hw.parse_proc_stat_total("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 1 1 1") == (150, 1000), "/proc/stat: busy and total jiffies")
check(hw.parse_pid_stat("123 (llama (server) x) S 1 2 3 4 5 6 7 8 9 10 400 60 0 0 20") == 460, "/proc/PID/stat: utime + stime, even with ')' and spaces in the name")
check(hw.parse_pid_io("rchar: 5\nread_bytes: 4096\nwrite_bytes: 512\n") == (4096, 512), "/proc/PID/io: read and written bytes")
check(hw.parse_netstat("  TCP    0.0.0.0:8080     0.0.0.0:0     LISTENING       4242\n  TCP    127.0.0.1:8081   0.0.0.0:0   LISTENING   99\n  TCP 127.0.0.1:8080 1.2.3.4:5 ESTABLISHED 7", 8080) == 4242, "netstat: the pid listening on the port")
check(hw.parse_netstat("", 8080) is None and hw.pid_of_port(1) is None, "no listener: None")
if os.name != "nt":
    m = hw.HostMeter(os.getpid()); m.sample(); x = 0
    for _ in range(300000): x += 1
    time.sleep(0.1); r = m.sample()
    check(r["cpu_sys"] is not None and r["cpu_proc"] is not None and r["io_r"] is not None and r["cpu_proc"] >= 0, f"HostMeter on this process gives CPU and disk numbers ({r})")
    srv_sock = __import__("socket").socket(); srv_sock.bind(("127.0.0.1", 0)); srv_sock.listen(1)
    check(hw.pid_of_port(srv_sock.getsockname()[1]) == os.getpid(), "pid_of_port finds this process listening on a port (Linux /proc)")
    srv_sock.close()
else:       # Windows: the kernel32 calls (CI runs this on a real Windows machine)
    m = hw.HostMeter(os.getpid()); m.sample(); x = 0
    for _ in range(2000000): x += 1
    time.sleep(0.2); r = m.sample()
    check(r["cpu_sys"] is not None and r["cpu_proc"] is not None and r["cpu_proc"] > 0 and r["io_r"] is not None, f"HostMeter on this process gives CPU and disk numbers on Windows ({r})")
check(hw.logical_cpus() >= 1, "logical CPUs counted")

payload = json.load(open(os.path.join(HERE, "tests", "data", "top_payload.json")))
ui.LAUNCHER = [sys.executable, os.path.join(HERE, "bin", "moe_cache.py"), "server"]
# ---- the real control page: /api/mini, /api/monitor?tail, --url ----
TOKEN = "top-test-token"
srv = ui.make_server(0, "llama-server", token=TOKEN)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"
def get(path, tok=TOKEN):
    r = urllib.request.Request(base + path, headers={"X-MoeCache-Token": tok} if tok else {})
    try:
        with urllib.request.urlopen(r, timeout=20) as x:
            return x.status, x.read().decode(), x.headers.get("Content-Type")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), None
st, body, ct = get("/api/mini")
check(st == 200 and ct.startswith("text/html") and "__TOKEN__" in body and "/api/monitor" in body, "/api/mini serves the small window with a token placeholder")
check(get("/api/mini", None)[0] == 403 and get("/api/mini", "wrong")[0] == 403, "/api/mini needs the page token")
rn = srv.RequestHandlerClass.runner
for i in range(12):
    rn.add_line(f"line {i}")
j = json.loads(get("/api/monitor?since=0&log=0&tail=3")[1])
check([l[4] for l in j["log"]] == ["line 9", "line 10", "line 11"], f"/api/monitor?tail=3 returns the newest three lines ({[l[4] for l in j['log']]})")
check(len(json.loads(get("/api/monitor?since=0&log=0")[1])["log"]) == 12, "without tail, all of them")
jd = json.loads(get("/api/monitor?since=0&log=0&req=0&layers=0")[1])
check(jd["schema"] == 1 and jd["layers_included"] is False and jd["layer_cols"] == [] and jd["requests"] == [], f"/api/monitor?req=0&layers=0 over HTTP: schema {jd['schema']}, no layer columns, only newer requests")
check(json.loads(get("/api/monitor?req=abc&layers=1")[1])["layers_included"] is True, "a req that is not a number is ignored, layers=1 keeps the layers")

# ---- a browser that goes away before the answer (the user's WinError 10053 traceback) ----
import io, socket, contextlib
err = io.StringIO()
with contextlib.redirect_stderr(err):
    for i in range(40):
        c = socket.create_connection(("127.0.0.1", srv.server_address[1]))
        c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00" if os.name != "nt" else b"\x01\x00\x00\x00\x00\x00")
        c.sendall(f"GET /api/monitor?since=0&log=0 HTTP/1.1\r\nHost: 127.0.0.1\r\nX-MoeCache-Token: {TOKEN}\r\n\r\n".encode())
        c.close()                       # reset at once: the server's answer meets a dead connection
    time.sleep(1.0)
check("Traceback" not in err.getvalue(), "a connection dropped before the answer leaves no traceback on the console" + ("" if "Traceback" not in err.getvalue() else ": " + err.getvalue()[-200:]))

# ---- the main page and the mini page ----
page = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check('id="monpop"' in page and "/api/mini" in page and "popup=yes,width=360,height=480" in page, "the page has the Mini button and opens a 360 x 480 pop-up")
mini = open(os.path.join(HERE, "ui", "mini.html"), encoding="utf-8").read()
check("__TOKEN__" in mini and "http://" not in mini.replace("http://www.w3.org", "") and "https://" not in mini, "mini.html: token placeholder, no outside address")
node = shutil.which("node")
if node:
    js = re.search(r"<script>(.*)</script>", mini, re.S).group(1)
    pj = os.path.join(TMP, "mini.js"); open(pj, "w", encoding="utf-8").write(js)
    o = subprocess.run([node, "--check", pj], capture_output=True, text=True, timeout=60)
    check(o.returncode == 0, "mini.html's script parses (node --check)" + ("" if o.returncode == 0 else ": " + o.stderr[:300]))
    sample_payload = dict(payload, samples=[dict(s_, t=s_["t"]) for s_ in payload["samples"]])
    harness = ("const els = {}; const mk = id => els[id] || (els[id] = {textContent: '', innerHTML: '', className: '', style: {}, parentNode: {className: ''}});\n"
               "const document = {getElementById: mk, title: ''}; const setInterval = () => 1; let seen = null;\n"
               "const fetch = async (u, o) => { seen = [u, o.headers['X-MoeCache-Token']]; return {ok: true, json: async () => (" + json.dumps(sample_payload) + ")}; };\n"
               + js.replace('const TOKEN = "__TOKEN__";', 'const TOKEN = "tok-1";') + "\n"
               "setTimeout(() => console.log(JSON.stringify({seen, dec: els.dec.textContent, model: els.model.textContent, state: els.state.textContent, ctx: els['v-ctx'].textContent, hit: els['v-hit'].textContent, ram: els['v-ram'].textContent,\n"
               "  ssd: els['v-ssd'].textContent, vram: els['v-vram'].textContent, spark: els.spark.innerHTML.includes('polyline'), log: els.log.innerHTML, title: document.title, ramw: els['b-ram'].style.width})), 50);\n")
    hf = os.path.join(TMP, "minirun.js"); open(hf, "w", encoding="utf-8").write(harness)
    o = subprocess.run([node, hf], capture_output=True, text=True, encoding="utf-8", timeout=30)
    try:
        r_ = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        r_ = None; print(o.stdout[-300:], o.stderr[-600:])
    check(r_ is not None and r_["seen"][0].startswith("/api/monitor?since=0&log=0&tail=5") and r_["seen"][1] == "tok-1", "mini: polls /api/monitor with the token header and tail=5")
    check(r_ is not None and r_["model"] == payload["totals"]["model"] and r_["state"].startswith("ready") and r_["ctx"] == "9830 / 32768" and r_["hit"] == "82.0 %" and r_["ssd"] == "2.00 GB/s", f"mini: model, state, context, hit rate, SSD ({r_ and (r_['state'], r_['ctx'], r_['hit'], r_['ssd'])})")
    check(r_ is not None and r_["ram"] == "12.0 / 28.0 GiB" and r_["vram"] == "6.0 / 8.0 GiB" and r_["spark"] and 'class="warn"' in r_["log"] and 'class="error"' in r_["log"], "mini: RAM against the cap, VRAM, the sparkline and the warning line")
    check(r_ is not None and r_["dec"].replace(".", "").isdigit() and "tok/s" in r_["title"], f"mini: decode tok/s in the big number and the window title ({r_ and (r_['dec'], r_['title'])})")
else:
    print("  skip mini page checks: node not found")
sys.exit(1 if fails else 0)     # audit row 16: the test used to print FAIL lines and still exit 0
# ==== end: mini_hw_test ====
# ==== case: monitor_test ====
#!/usr/bin/env python3
"""GUI-041: the Monitor view without a model: bin/moe_cache_monitor.py on its own, the Runner's hooks (log line, plugin snapshot, /metrics, tick, payload),
and the page's chart and log-filter code under node. Linux and Windows; standard library only.
   python3 tests/monitor_test.py"""
import json, os, re, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-mon-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
os.environ["XDG_CONFIG_HOME"] = os.path.join(TMP, "config")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_monitor as mm  # noqa: E402
import moe_cache_ui as ui  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

# ---- /metrics text ----
prom = "# HELP llamacpp:prompt_tokens_total x\n# TYPE x counter\nllamacpp:prompt_tokens_total 120\nllamacpp:prompt_seconds_total 2.5\nllamacpp:tokens_predicted_total 40\nllamacpp:requests_processing 1\nother 5\n"
p = mm.parse_prom(prom)
check(p == {"prompt_tokens_total": 120.0, "prompt_seconds_total": 2.5, "tokens_predicted_total": 40.0, "requests_processing": 1.0}, f"parse_prom keeps the llamacpp: series ({p})")

# ---- log classification ----
c = mm.classify
check(c("njae: planning", True) == ("launcher", "info") and c("njae: cache 6 GB", False) == ("plugin", "info"), "classify: njae lines are launcher before the URL line, plugin after")
OLD = "moe-cache"
check(c(OLD + ": planning", True) == ("launcher", "info") and c(OLD + ": cache 6 GB", False) == ("plugin", "info") and c(OLD + ": warning: x", False)[1] == "warn",
      "classify: lines of an older kit (the old prefix) are classed as before")
check(c("ui: the server ended (exit code 1)", False)[0] == "ui" and c("srv  update_slots: all slots are idle", False)[0] == "llama", "classify: ui and llama-server lines")
check(c("njae: warning: low RAM", False)[1] == "warn" and c("llama_model_load: error: failed to load", False)[1] == "error", "classify: warning and error levels")
check(c("slot release: id 0 | task 0 | stop processing", False)[1] == "info", "classify: ordinary llama-server lines are info")

# ---- plan from the real llama-server arguments ----
plan = mm.plan_from_args("llama-server -m x.gguf -c 65536 -ngl 99 --n-cpu-moe 30 -ub 4096 -b 4096 -ctk q8_0 -ctv q8_0 -fa on -t 8 --parallel 1 --device CUDA0".split())
check(plan["ub"] == "4096" and plan["kv_k"] == "q8_0" and plan["cpu_moe_layers"] == "30" and plan["ngl"] == "99" and plan["device"] == "CUDA0" and plan["ctx"] == "65536", f"plan_from_args ({plan})")
check(mm.plan_from_args(["x", "--cpu-moe", "--ctx-size=8192"]) == {"cpu_moe_all": True, "ctx": "8192"}, "plan_from_args: --cpu-moe and --opt=value")
check(plan["kv_approx"].startswith("approximate: K and V q8_0"), f"q8_0 KV: marked approximate with its type ({plan.get('kv_approx')})")
p4 = mm.plan_from_args("llama-server -m x.gguf -ctk q4_0 -ctv q4_0".split()); p84 = mm.plan_from_args("llama-server -m x.gguf -ctk q8_0 -ctv q4_0".split())
check("q4_0" in p4["kv_approx"] and "K q8_0 / V q4_0" in p84["kv_approx"], f"q4_0 and the mixed K q8_0 / V q4_0 cache: marked approximate ({p4['kv_approx']}; {p84['kv_approx']})")
check("kv_approx" not in mm.plan_from_args("llama-server -m x.gguf".split()) and "kv_approx" not in mm.plan_from_args("llama-server -ctk f16 -ctv f16".split()), "f16 KV (given or default): no mark")
check(mm.split_command('a "b c" d') == ["a", "b c", "d"] or os.name == "nt", "split_command")

# ---- the Monitor: lines ----
m = mm.Monitor()
m.add_line(1, 100.0, "njae: MTP on: 3 drafts")
m.add_line(2, 101.0, "njae: web UI and API will be at http://127.0.0.1:8080")
m.add_line(3, 102.0, "slot update_slots: id 0 | task 5 | prompt processing done, n_tokens = 812, batch.n_tokens = 812")
m.add_line(4, 103.0, "prompt eval time =     400.00 ms /   812 tokens (    0.49 ms per token,  2030.00 tokens per second)")
m.add_line(5, 104.0, "slot print_timing: draft acceptance rate = 0.75000 (   30 accepted /    40 generated)")
m.add_line(6, 105.0, "       eval time =    2000.00 ms /    40 tokens (   50.00 ms per token,    20.00 tokens per second)")
m.add_line(7, 106.0, "njae: approximate routing (skip): 1000 low-ranked picks looked at, 300 given up")
check(m.starting is False and [x[2] for x in m.log][:2] == ["launcher", "launcher"], "lines up to the URL line are launcher")
m.add_line(8, 107.0, "njae: executor by type q4_k ops=5")
check(m.log[-1][2] == "plugin", "a njae line after the URL line is plugin")
check(m.ctx_depth == 812, "context depth from 'n_tokens ='")
check(len(m.requests) == 1 and m.requests[0]["prefill_tps"] == 2030.0 and m.requests[0]["decode_tps"] == 20.0 and m.requests[0]["decode_tokens"] == 40 and m.requests[0]["mtp"] == 0.75, f"one request row from the timing lines ({list(m.requests)})")
check(m.mtp["accepted"] == 30 and m.mtp["generated"] == 40, "MTP acceptance counted")
check(m.approx.get("mode") == "skip" and m.approx["given_up"] == 300, f"approximate-routing line parsed ({m.approx})")

# ---- per-request prompt length, reused tokens and duration (the Requests view) ----
m2 = mm.Monitor()
m2.add_line(1, 10.0, "slot update_slots: id 0 | task 7 | new prompt, n_ctx_slot = 4096, n_keep = 0, task.n_tokens = 1000")
m2.add_line(2, 11.0, "prompt eval time =     500.00 ms /   200 tokens (    2.50 ms per token,   400.00 tokens per second)")
m2.add_line(3, 12.0, "       eval time =    2000.00 ms /    40 tokens (   50.00 ms per token,    20.00 tokens per second)")
m2.add_line(4, 12.0, "      total time =    2500.00 ms /   240 tokens")
r2 = m2.requests[-1]
check(r2["prompt_total"] == 1000 and r2["prefill_tokens"] == 200 and r2["reused"] == 800 and r2["total_ms"] == 2500.0 and r2["decode_tokens"] == 40, f"request row: whole prompt, reused 800 of 1000, duration ({r2})")
m2.add_line(5, 13.0, "prompt eval time =     500.00 ms /   200 tokens (    2.50 ms per token,   400.00 tokens per second)")
m2.add_line(6, 14.0, "       eval time =    2000.00 ms /    40 tokens (   50.00 ms per token,    20.00 tokens per second)")
check("reused" not in m2.requests[-1], "a request whose prompt length was not logged has no reused figure (nothing invented)")
# the same from the lines this llama-server really prints (recorded on the laptop: no "new prompt" line; the slot choice and n_past say what was reused)
m3 = mm.Monitor()
REAL = ["0.01.987.913 I slot get_availabl: id  3 | task -1 | selected slot by LRU, t_last = -1",
        "0.14.827.333 I slot print_timing: id  3 | task 1 | prompt eval time =      586.50 ms /   115 tokens (    5.10 ms per token,   196.08 tokens per second)",
        "0.14.827.343 I slot print_timing: id  3 | task 1 |        eval time =   12252.30 ms /   150 tokens (   82.23 ms per token,    12.16 tokens per second)",
        "0.14.827.345 I slot print_timing: id  3 | task 1 |       total time =   12838.80 ms /   265 tokens",
        "0.14.827.432 I slot      release: id  3 | task 1 | stop processing: n_tokens = 264, truncated = 0",
        "0.14.837.617 I slot get_availabl: id  3 | task -1 | selected slot by LCP similarity, f_sim_best = 1.000 (> 0.100 thold), f_keep = 0.436",
        "0.14.837.928 W slot   operator(): id  3 | task 170 | need to evaluate at least 1 token for each active slot (n_past = 115, task.n_tokens() = 115)",
        "0.14.837.929 W slot   operator(): id  3 | task 170 | n_past was set to 114",
        "0.27.126.925 I slot print_timing: id  3 | task 170 | prompt eval time =      174.72 ms /     1 tokens (  174.72 ms per token,     5.72 tokens per second)",
        "0.27.126.930 I slot print_timing: id  3 | task 170 |        eval time =   12114.27 ms /   150 tokens (   81.30 ms per token,    12.30 tokens per second)",
        "0.27.126.930 I slot print_timing: id  3 | task 170 |       total time =   12288.99 ms /   151 tokens"]
for i, l in enumerate(REAL):
    m3.add_line(i + 1, 100.0 + i, l)
q1, q2 = m3.requests
check(q1["reused"] == 0 and q1["prompt_total"] == 115 and q1["total_ms"] == 12838.8, f"real log, empty slot: nothing reused, prompt 115 ({q1.get('reused')}, {q1.get('prompt_total')})")
check(q2["reused"] == 114 and q2["prompt_total"] == 115 and q2["prefill_tokens"] == 1 and q2["total_ms"] == 12288.99, f"real log, cached slot: 114 of 115 reused ({q2.get('reused')}, {q2.get('prompt_total')})")
mh = mm.Monitor()
mh.tick(1.0, None, None, None, None, None, False, hw={"gpu_util": 50.5, "cpu_sys": 12.3456, "io_r": None})
check(mh.samples[-1]["gpu_util"] == 50.5 and mh.samples[-1]["cpu_sys"] == 12.35 and mh.samples[-1]["io_r"] is None, "hardware readings join the sample row")
check(not mh.watched() and (mh.payload() and mh.watched()), "hardware is read only while somebody looked in the last 20 s")
check(isinstance(ui.token_mode_status({"kv_k": "q8_0", "ub": "4096", "env": {"MOE_CACHE_ROUTE": "skip"}}, True, {})[0], dict), "token modes come with their status")
tm = {x["id"]: x for x in ui.token_mode_status({"kv_k": "q8_0", "ub": "4096", "env": {"MOE_CACHE_ROUTE": "skip"}}, True, {"approx": "safe"})}
check(tm["kv8"]["active"] is True and tm["kv-fit"]["active"] is False and tm["long-prompt"]["active"] is True and tm["mtp"]["active"] is True and tm["fast1"]["active"] is True and tm["fewer"]["active"] is False and tm["approx-tiers"]["active"] is True and tm["kv8"]["status"] == "lost" and tm["kv-fit"]["status"] == "kept", "token modes: which are in use from the real arguments and environment")
tm2 = {x["id"]: x for x in ui.token_mode_status({"kv_k": "q8_0", "ub": "512"}, False, {})}
check(tm2["kv-fit"]["active"] is True and tm2["kv8"]["active"] is False, "token modes: a q8_0 KV cache without --fast / --approx is the kv-fit row, not kv8")
check(ui.token_mode_status({"ub": "512"}, False, {})[4]["active"] is None, "token modes: unknown (not off) when the environment cannot be read")

# ---- snapshots -> rates and layer columns ----
s1 = {"hits": 100, "misses": 10, "hits_dec": 50, "misses_dec": 5, "read_bytes": 1_000_000_000, "ns_ssd_wait": 100_000_000, "n_ssd_wait": 4, "ns_cpu": 400_000_000, "ns_total": 1_000_000_000,
      "evictions": 10, "layer_hits": [10, 20, 0], "layer_misses": [0, 5, 0]}
s2 = dict(s1, hits=190, misses=20, hits_dec=90, misses_dec=10, read_bytes=3_000_000_000, ns_ssd_wait=600_000_000, n_ssd_wait=9, ns_cpu=900_000_000, ns_total=2_000_000_000, evictions=30,
          layer_hits=[20, 20, 0], layer_misses=[0, 15, 0])
s1["ex"] = {"flagwait_ns": 1000}
s2["ex"] = {"flagwait_ns": 4_000_001_000}
m.add_snapshot(200.0, s1); m.add_snapshot(202.0, s2)
r = m.rates
check(abs(r["hit"] - 90 / 100) < 1e-9 and abs(r["hit_dec"] - 40 / 45) < 1e-9, f"interval hit rates ({r['hit']}, {r['hit_dec']})")
check(r["worker_wait_s_per_s"] == 2, "worker wait sums across threads and stays distinct from GPU wait")
check(abs(r["logical_expert_gbs"] - 1.0) < 1e-9 and abs(r["ssd_wait"] - 0.25) < 1e-9 and r["ssd_waits"] == 5, f"logical expert GB/s and wait over the interval ({r['logical_expert_gbs']}, {r['ssd_wait']})")
check(abs(r["cpu"] - 0.5) < 1e-9 and abs(r["evict"] - 10.0) < 1e-9, "executor share and evictions per second")
check(len(m.layer_cols) == 1 and m.layer_cols[0]["rate"] == [1.0, 0.0, None], f"per-layer column: layer 0 all hits, layer 1 all misses, layer 2 no lookups ({m.layer_cols[0]['rate']})")

# ---- GUI-042: the approximate modes' counters live, from the stats snapshot ----
ma = mm.Monitor()
sa = {"hits": 1, "misses": 1, "approx": {"route": 1, "considered": 1000, "skipped": 100, "substituted": 20, "fewer": 2, "fewer_considered": 500, "fewer_dropped": 300}}
sb = {"hits": 2, "misses": 1, "approx": {"route": 1, "considered": 3000, "skipped": 400, "substituted": 80, "fewer": 2, "fewer_considered": 1500, "fewer_dropped": 900}}
ma.add_snapshot(10.0, sa); ma.add_snapshot(12.0, sb)
ma.tick(13.0, None, None, None, None, None, True)
pa = ma.payload()
check(pa["approx"]["mode"] == "skip" and pa["approx"]["live"] is True and pa["approx"]["considered"] == 3000 and pa["approx"]["given_up"] == 400 and pa["approx"]["replaced"] == 80
      and pa["approx"]["fewer"] == 2 and pa["approx"]["fewer_dropped"] == 900, f"approximate counters from the snapshot ({pa['approx']})")
check(abs(pa["samples"][-1]["alt"] - ((400 + 80 + 900) - (100 + 20 + 300)) / 2) < 1e-6, f"picks changed per second between two snapshots ({pa['samples'][-1]['alt']})")
mb = mm.Monitor(); mb.add_snapshot(1.0, {"hits": 1}); mb.add_snapshot(3.0, {"hits": 2}); mb.tick(4.0, None, None, None, None, None, False)
check(mb.payload()["approx"] == {} and mb.payload()["samples"][-1]["alt"] is None, "no approximate mode: no counters and no rate (nothing invented)")
mc_ = mm.Monitor(); mc_.add_line(1, 1.0, "njae: approximate routing (skip): 1000 low-ranked picks looked at, 300 given up")
check(mc_.payload()["approx"]["mode"] == "skip" and "live" not in mc_.payload()["approx"], "an older plugin: the counters still come from its stop-time line")
md_ = mm.Monitor(); md_.add_line(1, 1.0, "njae: approximate routing (skip): 1000 low-ranked picks looked at, 300 given up, 0 replaced by a resident expert")
check(md_.payload()["approx"]["given_up"] == 300 and md_.payload()["approx"]["replaced"] == 0, "a plugin from before 2026-11-20 (its line names 'replaced'): still read")
me_ = mm.Monitor(); me_.add_snapshot(1.0, {"hits": 1, "approx": {"route": 1, "considered": 10, "skipped": 4, "fewer": 0}}); me_.tick(2.0, None, None, None, None, None, True)
check(me_.payload()["approx"]["mode"] == "skip" and me_.payload()["approx"]["replaced"] == 0, "today's snapshot (no 'substituted' field, subst removed): replaced 0")

# ---- GUI-043: decode steps the routing change touched, attributed to requests by time ----
ms = mm.Monitor()
ms.add_line(1, 100.0, "0.00.000.001 I slot launch_slot_: id  0 | task 1 | processing task, is_child = 0")
ms.add_line(2, 103.0, "0.00.003.000 I slot print_timing: id  0 | task 1 | prompt eval time =      50.00 ms /    10 tokens (    5.00 ms per token,   200.00 tokens per second)")
ms.add_line(3, 103.0, "0.00.003.000 I slot print_timing: id  0 | task 1 |        eval time =    2000.00 ms /     5 tokens (  400.00 ms per token,     2.50 tokens per second)")
ms.add_line(4, 103.0, "0.00.003.000 I slot print_timing: id  0 | task 1 |       total time =    2050.00 ms /    15 tokens")
ms.add_line(5, 103.1, "0.00.003.100 I slot      release: id  0 | task 1 | stop processing: n_tokens = 15, truncated = 0")
tail = [[1000 * 100 + 200 * k, [0, 3, 0, 5, 1][k], 1] for k in range(5)]          # plugin clock: 100.0 s + k * 0.2 s, picks changed per step
snap = {"hits": 1, "approx": {"route": 1, "considered": 10, "skipped": 9, "substituted": 0, "fewer": 0}, "steps": {"total": 5, "now_ms": 101000, "tail": tail}}
ms.add_snapshot(101.0, snap)
rk = ms.risk(100.0, 103.1)
check(rk["n"] == 5 and rk["changed_steps"] == 3 and rk["picks"] == 9 and rk["steps"][1] == [3, 1] and rk["lost"] == 0 and rk["final"] is False, f"steps in a request's window: 3 of 5 changed, 9 picks ({rk})")
ms.add_snapshot(105.0, dict(snap, steps={"total": 5, "now_ms": 105000, "tail": tail}))
check(ms.risk(100.0, 103.1)["n"] == 5 and ms.risk(100.0, 103.1)["final"] is True, "the same snapshot again adds no steps; a snapshot after the request makes the answer final")
rq = ms.payload()["requests"][-1]
check(rq["risk"]["steps"] == 5 and rq["risk"]["changed_steps"] == 3 and rq["risk"]["picks"] == 9 and rq["risk"]["final"] is True, f"the request row carries its at-risk summary ({rq.get('risk')})")
ms.add_snapshot(107.0, {"hits": 1, "approx": {"route": 1}, "steps": {"total": 2000, "now_ms": 107000, "tail": [[107000, 1, 1]] * 512}})
check(ms.steps_lost > 0 and len(ms.st_t) == 5 + 512, f"a gap bigger than one tail is counted as lost steps ({ms.steps_lost})")
check(ms.risk(50.0, 60.0)["n"] == 0 and mm.Monitor().risk(0, 1)["n"] == 0, "no steps outside the window, none without a plugin that sends them")
mo = mm.Monitor(); mo.add_snapshot(1.0, {"hits": 1}); check(mo.st_t == [] and "risk" not in (mo.payload()["requests"][-1] if mo.payload()["requests"] else {}), "no approximate mode: no steps and no at-risk summary")

# ---- /metrics rates, tick, payload ----
m.add_metrics(300.0, "llamacpp:prompt_tokens_total 100\nllamacpp:prompt_seconds_total 1\nllamacpp:tokens_predicted_total 10\nllamacpp:tokens_predicted_seconds_total 1\n")
m.add_metrics(302.0, "llamacpp:prompt_tokens_total 1100\nllamacpp:prompt_seconds_total 2\nllamacpp:tokens_predicted_total 10\nllamacpp:tokens_predicted_seconds_total 1\nllamacpp:requests_processing 1\n")
check(m.prom_rates == {"pre": 1000.0, "dec": None}, f"prompt and decode tok/s from the counters' difference ({m.prom_rates})")
m.tick(303.0, 18.5, 5e9, (20e9, 32e9), None, (6e9, 8e9), True)
pl = m.payload(0, 0, ctx_max=65536, plan={"ub": "4096"}, cap=28 * 2**30, totals={"state": "ready"})
smp = pl["samples"][-1]
check(smp["dec"] == 18.5 and smp["pre"] == 1000.0 and smp["hit"] == 0.9 and smp["ssd"] == 1.0 and smp["ram"] == 20e9 and smp["vram"] == 6e9 and smp["commit"] is None, f"the sample row ({smp})")
check(pl["layer_total"][:2] == [1.0, 0.571] and pl["cap"] == 28 * 2**30 and pl["ctx"] == {"depth": 812, "max": 65536} and pl["mtp"]["rate"] == 0.75, "payload: whole-run layer rates, cap, context, MTP rate")
check(json.loads(json.dumps(pl))["log_seq"] == 8 and len(pl["log"]) == 8 and len(m.payload(0, 5)["log"]) == 3, "payload: log lines after a sequence number")
check(len(m.payload(smp["t"])["samples"]) == 0, "payload: samples after a time")
check([x[0] for x in m.payload(0, 0, tail=3)["log"]] == [6, 7, 8], "payload: tail=3 keeps only the newest three lines")
for i in range(mm.MAX_LOG + 50):
    m.add_line(1000 + i, 400.0, "x")
check(len(m.log) == mm.MAX_LOG, f"the log ring holds {mm.MAX_LOG} lines")

# ---- off switch ----
os.environ["MOE_CACHE_MONITOR"] = "0"
off = mm.Monitor()
off.add_snapshot(1.0, s1); off.add_snapshot(3.0, s2); off.tick(3.0, 1, 1, None, None, None, False)
check(not off.samples and not off.layer_cols and off.payload()["enabled"] is False, "NJAE_MONITOR=0: no samples, no layer columns")
del os.environ["MOE_CACHE_MONITOR"]

# ---- export ----
ex = mm.export_text([(1, 0.0, "plugin", "warn", "hello")], "jsonl")
check(json.loads(ex)["text"] == "hello" and "[plugin/warn] hello" in mm.export_text([(1, 0.0, "plugin", "warn", "hello")]), "export as text and as JSON lines")

# ---- the Runner's hooks ----
rn = ui.Runner()
rn.add_line("njae: planning")
rn.take_snapshot(s1); rn.take_snapshot(dict(s2))
rn.mon.add_snapshot(time.time() + 2, dict(s2, hits=300))       # a second interval for the monitor
rn.monitor_tick(1, None, False)       # nothing listens on port 1: /metrics fails, memory still sampled
pay = rn.monitor_payload(0, 0)
check(pay["log"] and pay["log"][0][4] == "njae: planning" and "plan" in pay and "totals" in pay and pay["samples"], f"Runner: the payload has log, plan, totals and a sample ({list(pay)})")
check(rn.monitor_payload(1e12, 10 ** 9)["log"] == [] and rn.monitor_payload(1e12, 10 ** 9)["samples"] == [], "Runner: nothing newer than what the page has")
# R15-01: the payload's schema, request ids, the delta parameters and the reset flag
check(isinstance(pay["schema"], int) and not isinstance(pay["schema"], bool) and pay["schema"] == mm.MONITOR_SCHEMA == 1, f"the payload carries an integer schema ({pay.get('schema')!r})")
mr = mm.Monitor()
for k in range(3):
    base = 10 * k
    mr.add_line(base + 1, 100.0 + base, "prompt eval time =     400.00 ms /   812 tokens (    0.49 ms per token,  2030.00 tokens per second)")
    mr.add_line(base + 2, 101.0 + base, "       eval time =    2000.00 ms /    40 tokens (   50.00 ms per token,    20.00 tokens per second)")
ids = [r["id"] for r in mr.payload()["requests"]]
check(ids == [1, 2, 3], f"every finished request has the next id ({ids})")
check([r["id"] for r in mr.payload(req_after=1)["requests"]] == [2, 3] and mr.payload(req_after=3)["requests"] == [] and len(mr.payload(req_after=0)["requests"]) == 3, "req=<id> returns only the requests after that id")
check(len(mr.payload()["requests"]) == 3, "without req the last requests as before")
mr.layers["hits"], mr.layers["misses"] = [3, 1], [1, 1]
mr.layer_cols.append({"t": time.time(), "col": [0.5, 0.5]})
full, slim = mr.payload(), mr.payload(layers=False)
check(full["layer_total"] and full["layers_included"] is True and slim["layer_total"] == [] and slim["layer_cols"] == [] and slim["layers_included"] is False, "layers=0 leaves out the per-layer columns and totals")
check(set(full) - set(slim) == set() and set(slim) == set(full), "the same keys either way (additive schema: a client never has to test for a missing key)")
check(mr.payload(since=mr.t0 + 1000)["reset"] is False and mr.payload(since=mr.t0 - 50)["reset"] is True and mr.payload()["reset"] is False, "reset: true when the client's 'since' is older than this Monitor (the server was restarted)")
check(mr.payload(log_seq=10 ** 6)["reset"] is True and mr.payload(log_seq=3)["reset"] is False, "reset: also when the client's log position is ahead of the log")
check(rn.monitor_payload(0, 0, req_after=0, layers=False)["layers_included"] is False, "Runner.monitor_payload passes the delta parameters on")
rn.reset({})
check(len(rn.mon.log) == 0, "a new run starts a new Monitor")

# ---- LAN allow-list, process arguments ----
check("/api/monitor" not in ui.REMOTE_GET and "/api/monitor" not in ui.REMOTE_POST, "/api/monitor is not on the LAN allow-list (it carries the whole log)")
a1 = ui.process_args(os.getpid())
check(isinstance(a1, tuple) and ui.process_args(os.getpid()) == a1, "process_args answers (argv, env) and is cached per pid")
check(ui.process_args(2 ** 22 + 1)[0] == [], "process_args: a pid that is not there gives no arguments")

# ---- the page's own code under node ----
node = shutil.which("node")
page = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
check('id="monopen"' in page and 'id="mondlg"' in page and "/api/monitor" in page, "the page has the Monitor button, view and route")
if node:
    js = re.search(r"<script[^>]*>(.*)</script>", page, re.S).group(1)
    pj = os.path.join(TMP, "page_all.js"); open(pj, "w", encoding="utf-8").write(js)
    o = subprocess.run([node, "--check", pj], capture_output=True, text=True, timeout=60)
    check(o.returncode == 0, "the page's whole script parses (node --check)" + ("" if o.returncode == 0 else ": " + o.stderr[:300]))
    pick = lambda pat: re.search(pat, js, re.S).group(0)
    fn = "".join(pick(p_) for p_ in (r"const nz = [^\n]*\n", r"const cfmt = [^\n]*\n", r"function niceMax\(v\) \{.*?\n\}\n", r"const hhmmss = [^\n]*\n", r"function monRange\(\) \{[^\n]*\n",
                                       r"function monLine\(id, series, o\) \{.*?\n\}\n", r"function monLogFilter\(\) \{.*?\n\}\n"))
    harness = ("const esc = s => String(s);\nconst M = {samples: [], cols: [], log: []};\nconst els = {};\n"
               "const $ = id => els[id] || (els[id] = {value: '', innerHTML: '', firstChild: {}, hidden: true, style: {}});\n"
               "const chartColours = () => ({moe:'#c00', gpu:'#00c', ok:'#0a0', warn:'#fa0', bad:'#f00', line:'#ccc', muted:'#888', text:'#000'});\n"
               "const document = {querySelectorAll: () => [{value:'plugin'},{value:'llama'}]};\n" + fn +
               "for (let i = 0; i < 30; i++) M.samples.push({t: 1000 + i * 2, dec: i < 10 ? null : 20 + i, pre: 500, ctx: 100 * i, hit: 0.9});\n"
               "$('monrange').value = '0';\n"
               "monLine('a', [{k: 'dec', name: 'decode', color: 'moe'}, {k: 'pre', name: 'prompt', color: 'gpu'}], {});\n"
               "const a = els['a'].innerHTML;\n"
               "monLine('b', [{k: 'hit', color: 'ok', scale: 100}], {ymax: 100, fmt: v => v.toFixed(0) + ' %', hline: {v: 50, label: 'cap'}});\n"
               "M.samples.length = 0; monLine('c', [{k: 'dec', color: 'moe'}], {});\n"
               "$('monq').value = '/ba[dr]/'; $('monlevel').value = 'warn';\n"
               "const f = monLogFilter();\n"
               "console.log(JSON.stringify({a, b: els['b'].innerHTML, c: els['c'].innerHTML, f1: f.test([1, 0, 'plugin', 'warn', 'a BAD thing']), f2: f.test([1, 0, 'plugin', 'info', 'a BAD thing']), f3: f.test([1, 0, 'ui', 'warn', 'bad']), f4: f.test([1, 0, 'llama', 'error', 'nothing'])}));\n")
    hf = os.path.join(TMP, "mon.js"); open(hf, "w", encoding="utf-8").write(harness)
    o = subprocess.run([node, hf], capture_output=True, text=True, encoding="utf-8", timeout=30)
    try:
        r_ = json.loads(o.stdout.strip().splitlines()[-1])
    except Exception:
        r_ = None; print(o.stdout[-300:], o.stderr[-600:])
    check(r_ is not None and r_["a"].count("<polyline") == 2 and "1000" not in r_["a"][:0] and "no data yet" in r_["c"] and "no data yet" not in r_["a"], "chart: two lines for two series, the gap before the first value breaks nothing, an empty chart says so")
    check(r_ is not None and "stroke-dasharray" in r_["b"] and "50 %" in r_["b"], "chart: a reference line (the cap) with the unit on the axis")
    check(r_ is not None and (r_["f1"], r_["f2"], r_["f3"], r_["f4"]) == (True, False, False, False), "log filter: regex search, source and level boxes")
    fn2 = re.search(r"function riskMarks\(cuts, steps\) \{.*?\n\}\n", js, re.S).group(0)
    h2 = os.path.join(TMP, "risk.js"); open(h2, "w", encoding="utf-8").write(fn2 + """
const cuts = [3, 6, 9, 12, 15], steps = [[0, 1], [2, 1], [0, 1], [5, 1], [1, 1]];
const a = riskMarks(cuts, steps);
const b = riskMarks([4, 8], [[0, 1], [0, 1], [0, 1], [3, 1], [0, 1], [0, 1]]);        // 2 pieces, 6 steps (drafted several at a time): proportional
const c = riskMarks([], []);
console.log(JSON.stringify({a, b, c}));""")
    o2 = subprocess.run([node, h2], capture_output=True, text=True, encoding="utf-8", timeout=30)
    try:
        r2 = json.loads(o2.stdout.strip().splitlines()[-1])
    except Exception:
        r2 = None; print(o2.stdout[-300:], o2.stderr[-500:])
    check(r2 is not None and r2["a"]["ranges"] == [[3, 6], [9, 15]] and r2["a"]["exact"] is True and r2["a"]["strip"] == [0, 1, 0, 1, 1], f"chat marks: pieces of changed steps become text ranges, neighbours merge ({r2 and r2['a']})")
    check(r2 is not None and r2["b"]["exact"] is False and r2["b"]["ranges"] == [[4, 8]] and r2["c"]["ranges"] == [], "chat marks: proportional mapping when pieces and steps differ; nothing for an empty answer")
else:
    print("  skip page checks: node not found")

print("monitor_test:", "FAILED" if fails else "ok", f"({len(fails)} failed)" if fails else "")
sys.exit(1 if fails else 0)
# ==== end: monitor_test ====
# ==== case: model_folders_test ====
#!/usr/bin/env python3
"""GUI-1052: the folders models are looked for in without any setting. One implementation (bin/moe_cache_pick.py default_folders) for the page and the picker:
~/models and, on Windows, <drive>:\\models on every FIXED drive (the owner moved the models from C:\\models to D:\\models; the page listed only C:, the picker only C: and D:).
A fake drive list stands in for Windows; nothing here touches a real drive.
   python3 tests/model_folders_test.py"""
import json, os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="moe-folders-test-")
os.environ["XDG_CACHE_HOME"] = os.path.join(TMP, "cache")
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache_pick as pk   # noqa: E402
import moe_cache_ui as ui     # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

home = os.path.join(os.path.expanduser("~"), "models")
check(pk.default_folders(windows=False, drives=["C", "D"]) == [home], "not Windows: only ~/models, whatever the drive list says")
got = pk.default_folders(windows=True, drives=["C", "D", "E", "G"])
check(got == [home, "C:\\models", "D:\\models", "E:\\models", "G:\\models"], f"Windows with four fixed drives: ~/models + one <drive>:\\models each, in drive order ({got})")
check("C:\\models" not in pk.default_folders(windows=True, drives=["D"]), "the owner's case (C:\\models deleted, models on D:): D:\\models is listed, C: is only listed when it is a fixed drive")
check(pk.default_folders(windows=True, drives=["E"]) == [home, "E:\\models"], "a PC whose only fixed drive is E: gets E:\\models (not a hard-coded C and D)")

print("the page and the picker use the same function")
check(ui.default_folders is pk.default_folders, "ui.default_folders IS picker.default_folders (one implementation)")
saved = (pk.WINDOWS, pk.fixed_drives, pk.SETTINGS_FILE)
try:
    pk.WINDOWS = True
    pk.fixed_drives = lambda: ["C", "D", "F"]
    settings = os.path.join(TMP, "ui.json")
    json.dump({"folders": ["Z:\\my models", "D:\\models"]}, open(settings, "w"))
    pk.SETTINGS_FILE = settings
    st = ui.Store.__new__(ui.Store); st.saved = {"folders": ["Z:\\my models", "Q:\\other"]}
    page = st.folders()
    check(all(x in page for x in (home, "C:\\models", "D:\\models", "F:\\models")), f"page: ~/models and every fixed drive's models folder ({page})")
    check("Z:\\my models" in page and "Q:\\other" in page, "page: folders the user added are kept")
    check(len(page) == len(set(page)), "page: no folder twice")
    pick = pk.model_folders(["X:\\extra"])
    check(pick[0] == "X:\\extra" and all(x in pick for x in (home, "C:\\models", "D:\\models", "F:\\models", "Z:\\my models")), f"picker: the same defaults plus saved and extra folders ({pick})")
    check(len(pick) == len(set(pick)), "picker: D:\\models is in the defaults and in the saved folders: listed once")
finally:
    pk.WINDOWS, pk.fixed_drives, pk.SETTINGS_FILE = saved

print("fixed_drives")
check(pk.fixed_drives() == [] if not pk.WINDOWS else all(len(x) == 1 for x in pk.fixed_drives()), "fixed_drives(): [] off Windows; letters on Windows")
if pk.WINDOWS:      # the real GetLogicalDrives / GetDriveTypeW query (Windows CI): the system drive is a fixed drive, and it comes from the query, not the fallback
    real = pk.fixed_drives()
    sysdrive = (os.environ.get("SystemDrive") or "C:")[0].upper()
    check(sysdrive in real and real == sorted(real), f"Windows: the system drive {sysdrive}: is in the fixed drives, sorted ({real})")
    check(f"{sysdrive}:\\models" in pk.default_folders(), "Windows: the real default list holds the system drive's models folder")
sv = pk.WINDOWS
try:
    pk.WINDOWS = True
    import ctypes
    had = hasattr(ctypes, "windll")
    check(pk.fixed_drives() == ["C", "D"] if not had else True, "Windows cannot be asked (no ctypes.windll): C and D, the old behaviour")
finally:
    pk.WINDOWS = sv

print("FAIL" if fails else "all ok")
sys.exit(1 if fails else 0)
# ==== end: model_folders_test ====
# ==== case: model_parts_test ====
#!/usr/bin/env python3
"""model_parts() finds every shard of a split GGUF with glob: the folder and file name are the user's own text, so '[', ']' and '*' in them must match
themselves (a folder 'models [new]' returned no shards: the size was 0 and the launcher's stock-or-plugin decision, the planner and the page all saw an empty model).
   python3 tests/model_parts_test.py"""
import os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(prefix="parts-")
for d in ("plain", "models [new]", "a*b", "q?x"):
    if os.name == "nt" and d in ("a*b", "q?x"):
        continue            # Windows file names cannot hold * or ? (WinError 123); the brackets above cover the glob escaping there
    os.makedirs(os.path.join(tmp, d))
    stem = "Big" if d == "plain" else "Big [Q4]"
    names = [f"{stem}-{i:05d}-of-00003.gguf" for i in (1, 2, 3)]
    for n in names:
        open(os.path.join(tmp, d, n), "wb").write(b"x")
    open(os.path.join(tmp, d, f"{stem}-00001-of-00004.gguf"), "wb").write(b"x")      # another split of the same name: not a part
    got = mc.model_parts(os.path.join(tmp, d, names[0]))
    check(sorted(os.path.basename(p) for p in got) == names, f"all 3 shards found in '{d}' ({len(got)})")
sys.path.insert(0, os.path.join(ROOT, "planner"))
import gguf_plan  # noqa: E402
import moe_cache_pick as picker  # noqa: E402
d = os.path.join(tmp, "models [new]")
first = os.path.join(d, "Big [Q4]-00001-of-00003.gguf")
check(len(gguf_plan.shards(first)) == 3, "the planner's shards() finds all 3 in a folder with brackets")
# LAUNCHER-1984: a sibling quant of the same name prefix and another index width are not parts of this model
for n in ("Big [Q4]-Q4-00001-of-00003.gguf", "Big [Q4]-Q4-00002-of-00003.gguf", "Big [Q4]-0001-of-00003.gguf", "Big [Q4]-00004-of-00003.gguf", "Big [Q4]-00000-of-00003.gguf"):
    open(os.path.join(d, n), "wb").write(b"x")
check([os.path.basename(x) for x in gguf_plan.shards(first)] == [f"Big [Q4]-{i:05d}-of-00003.gguf" for i in (1, 2, 3)],
      "shards(): another quant's parts, another index width and an index past the total are not parts of this model (LAUNCHER-1984)")
check(gguf_plan.missing_parts(first) == [] and gguf_plan.missing_parts(os.path.join(d, "one.gguf")) == [], "missing_parts(): none for a complete set or a name that is not split (LAUNCHER-1984)")
os.remove(os.path.join(d, "Big [Q4]-00002-of-00003.gguf"))
check(gguf_plan.missing_parts(first) == ["Big [Q4]-00002-of-00003.gguf"] and gguf_plan.missing_parts(os.path.join(d, "Big [Q4]-00001-of-99999.gguf")) == ["99999 parts (not a real count)"],
      "missing_parts(): names the part that is not there; a count that is not real is named (LAUNCHER-1984)")
# critic f5e52744 F1 (main's decision): the shard list is checked in ONE place: shards() refuses a split model with a part missing and names it; shards_found() lists what is there
import contextlib, io
_err = io.StringIO()
try:
    with contextlib.redirect_stderr(_err):
        gguf_plan.shards(first)
    _refused = None
except gguf_plan.SplitModelError as e:
    _refused = str(e)
check(_refused is not None and _err.getvalue().startswith("njae: ") and "Big [Q4]-00002-of-00003.gguf" in _err.getvalue(),
      "shards() leaves the 'part missing' line on stderr too, so a caller that turns the refusal into 'unknown' is not silent")
check(_refused is not None and "Big [Q4]-00002-of-00003.gguf" in _refused and "not found next to it" in _refused and len(gguf_plan.shards_found(first)) == 2,
      f"shards() refuses a split model with part 2 missing and names it; shards_found() lists the 2 that are there ({_refused})")
# main's addition: the page shows a split model with a part missing as incomplete, never as a smaller model
try:
    import moe_cache_ui as _ui
    _pm = _ui.plan_model(first, ram="8")
    check(_pm.get("kind") == "error" and "incomplete" in _pm.get("verdict", "") and any("Big [Q4]-00002-of-00003.gguf" in r for r in _pm["reasons"]),
          f"the page: a split model with a part missing is incomplete, naming the part ({_pm.get('verdict')})")
except Exception as e:
    check(False, f"the page check raised {e!r}")
open(os.path.join(d, "Big [Q4]-00002-of-00003.gguf"), "wb").write(b"x")
check([os.path.basename(x) for x in gguf_plan.shards_found(os.path.join(d, "Big [Q4]-Q4-00002-of-00003.gguf"))] == ["Big [Q4]-Q4-00001-of-00003.gguf", "Big [Q4]-Q4-00002-of-00003.gguf"],
      "shards(): the sibling quant's own parts are found from its name")
# LAUNCHER-2023 (Codex review b501df42 #6): from an unpadded "-1-of-10" name the tenth part is "-10-of-10" (the old listing matched one-digit indexes only and
# dropped it: the plan and the saved-state key missed part 10); 99 -> 100 the same; part order, not "1, 10, 2"; shards() returns exactly the parts it checked;
# a zero count and an index outside 1..N are refused; past 20 missing names the line gives the count and the first and last
import moe_cache_model as _mcm
u = os.path.join(tmp, "unpadded")
os.makedirs(u)
for i in range(1, 11):
    open(os.path.join(u, f"m-{i}-of-10.gguf"), "wb").write(b"x")
for i in range(1, 101):
    open(os.path.join(u, f"h-{i:02d}-of-100.gguf"), "wb").write(b"x")
_ten = [f"m-{i}-of-10.gguf" for i in range(1, 11)]
_b = lambda v: [os.path.basename(x) for x in v]
check(_b(gguf_plan.shards(os.path.join(u, "m-1-of-10.gguf"))) == _ten and _b(gguf_plan.shards_found(os.path.join(u, "m-1-of-10.gguf"))) == _ten
      and _b(_mcm.shard_paths(os.path.join(u, "m-1-of-10.gguf"))) == _ten and gguf_plan.missing_parts(os.path.join(u, "m-1-of-10.gguf")) == [],
      f"LAUNCHER-2023: -1-of-10: shards, shards_found and the model key's shard_paths all give the 10 parts in order ({_b(gguf_plan.shards_found(os.path.join(u, 'm-1-of-10.gguf')))})")
check(_b(gguf_plan.shards(os.path.join(u, "h-01-of-100.gguf"))) == [f"h-{i:02d}-of-100.gguf" for i in range(1, 101)], "LAUNCHER-2023: -01-of-100: all 100 parts, the 100th too")
os.remove(os.path.join(u, "m-10-of-10.gguf"))
try:
    gguf_plan.shards(os.path.join(u, "m-1-of-10.gguf")); _r10 = None
except gguf_plan.SplitModelError as e:
    _r10 = str(e)
check(gguf_plan.missing_parts(os.path.join(u, "m-1-of-10.gguf")) == ["m-10-of-10.gguf"] and _r10 is not None and _r10.endswith("not found next to it: m-10-of-10.gguf"),
      f"LAUNCHER-2023: part 10 missing is named and refused ({_r10})")
check(gguf_plan.missing_parts(os.path.join(u, "m-1-of-0.gguf")) == ["0 parts (not a real count)"]
      and gguf_plan.missing_parts(os.path.join(u, "m-11-of-10.gguf")) == ["part 11 of 10 (not a part number of this split)"]
      and gguf_plan.missing_parts(os.path.join(u, "m-0-of-10.gguf")) == ["part 0 of 10 (not a part number of this split)"]
      and gguf_plan.missing_parts(os.path.join(u, "m-1-of-010001.gguf")) == ["10001 parts (not a real count)"]
      and gguf_plan.shards_found(os.path.join(u, "m-11-of-10.gguf")) == [os.path.join(u, "m-11-of-10.gguf")],
      "LAUNCHER-2023: a zero count, an index outside 1..N and a count past 10,000 are refused with what is wrong")
# LAUNCHER-2023 N1 (critic dc7af1db): a name that is not a real part set gets its own text in shards(), the launcher gate and the page: rename, not "put every
# part in the same folder" (that advice is for a missing part)
try:
    gguf_plan.shards(os.path.join(u, "m-11-of-10.gguf")); _r11 = None
except gguf_plan.SplitModelError as e:
    _r11 = str(e)
check(_r11 == os.path.join(u, "m-11-of-10.gguf") + ": the name reads as one part of a split model, but part 11 of 10 (not a part number of this split): rename the file "
      "(a whole model in one file needs no -N-of-M in its name; the parts of a split model are numbered 1 to N)", f"LAUNCHER-2023 N1: shards() refusal text ({_r11})")
check(gguf_plan.split_refusal(os.path.join(u, "m-1-of-0.gguf")) == "0 parts (not a real count)" and gguf_plan.split_refusal(os.path.join(u, "m-1-of-10.gguf")) is None
      and gguf_plan.split_refusal(os.path.join(u, "one.gguf")) is None, "LAUNCHER-2023 N1: split_refusal names only a name that is not a real part set")
import launcher_src as _ls
_gate = _ls.read_launcher_src()
_gi = _gate.index("bad = split_refusal(model)")
check("refused_text(os.path.basename(model), bad)" in _gate[_gi:_gi + 400] and _gate.index("bad = split_refusal(model)") < _gate.index("gap = missing_parts(model)"),
      "LAUNCHER-2023 N1: the launcher gate checks the name first and says the rename text, before the missing-part check")
open(os.path.join(u, "m-11-of-10.gguf"), "wb").write(b"x")
try:
    _pm11 = _ui.plan_model(os.path.join(u, "m-11-of-10.gguf"), ram="8")
    check(_pm11.get("kind") == "error" and "rename the file" in " ".join(_pm11.get("reasons", [])) and "same folder" not in " ".join(_pm11.get("reasons", [])),
          f"LAUNCHER-2023 N1: the page shows the rename text, not 'same folder' ({_pm11.get('verdict')}, {_pm11.get('reasons')})")
except Exception as e:
    check(False, f"LAUNCHER-2023 N1: the page check raised {e!r}")
_gone30 = [f"z-{i}-of-30.gguf" for i in range(1, 31)]
check(gguf_plan.say_missing("z-1-of-30.gguf", _gone30) == "z-1-of-30.gguf: one part of a split model, but not found next to it: 30 parts, from z-1-of-30.gguf to z-30-of-30.gguf",
      "LAUNCHER-2023: past 20 missing names the line gives the count and the first and last name")
open(os.path.join(d, "Other [x].gguf"), "wb").write(b"x")
picker.MODELS = dict(picker.MODELS, probe=dict(name="p", size=1, pattern=r"^Other \[x\]\.gguf$", repo="r", include="i"))
picker.is_draft_head = lambda p: False
check("probe" in picker.find_local([d], ollama_stores=[]), "the picker finds a model in a folder whose name has brackets")
single = os.path.join(tmp, "plain", "one.gguf")
check(mc.model_parts(single) == [single], "a single file is itself")
sys.exit(1 if fails else 0)
# ==== end: model_parts_test ====
# ==== case: amd_kfd_test ====
#!/usr/bin/env python3
"""ENGINE-1943 (v0.4.2): Linux /sys/class/kfd AMD GPU architecture decoder """
import os, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "planner"))
import amd_kfd as A  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

cases = {
    90006: ("gfx906", "gfx906", "nightly"),
    90008: ("gfx908", "gfx908", "stable"),
    90010: ("gfx90a", "gfx90a", "stable"),
    90012: ("gfx90c", None, None),
    90402: ("gfx942", None, None),
    100300: ("gfx1030", "gfx103X", "stable"),
    100301: ("gfx1031", "gfx103X", "stable"),
    110000: ("gfx1100", "gfx110X", "stable"),
    110501: ("gfx1151", "gfx115X", "stable"),
    120001: ("gfx1201", "gfx120X", "stable"),
    120500: ("gfx1250", None, None),
}
for ver, (exp_t, exp_fam, exp_str) in cases.items():
    t = A.decode_gfx_target(ver)
    fam, stream, _ = A.target_family(t)
    check(t == exp_t and (fam, stream) == (exp_fam, exp_str), f"decode {ver} -> {t} ({fam}/{stream})")
check(A.decode_gfx_target(0) is None, "decode 0 -> None (CPU-only node)")

with tempfile.TemporaryDirectory() as td:
    for nid, props in [
        ("0", "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\n"),
        ("1", "cpu_cores_count 8\nsimd_count 64\nwave_front_size 32\ngfx_target_version 110501\n"),
        ("2", "cpu_cores_count 0\nsimd_count 128\nwave_front_size 32\ngfx_target_version 120001\n"),
        ("10", "cpu_cores_count 0\nsimd_count 240\nwave_front_size 64\ngfx_target_version 90006\n"),
    ]:
        os.makedirs(os.path.join(td, nid))
        open(os.path.join(td, nid, "properties"), "w").write(props)
    gpus = A.read_kfd_gpus(td)
    check([g["node_id"] for g in gpus] == [1, 2, 10], f"KFD numeric node order ({[g['node_id'] for g in gpus]})")
    check([g["target"] for g in gpus] == ["gfx1151", "gfx1201", "gfx906"], "KFD targets incl. APU + dGPU + gfx906")
    check(gpus[0]["is_apu"] and not gpus[1]["is_apu"], "APU vs dGPU flag")
    plan = A.amd_runtime_plan(kfd_root=td, dev_path="/nonexistent/kfd",
                              env={"HSA_OVERRIDE_GFX_VERSION": "10.3.0"})
    check(not plan["kfd_ok"] and "Vulkan" in plan["fallback_reason"], "missing /dev/kfd falls back to Vulkan")
    check(len(plan["notes"]) == 1 and "HSA_OVERRIDE_GFX_VERSION" in plan["notes"][0], "HSA_OVERRIDE note reported")
    check(not plan["notes"][0].startswith("njae:"), "HSA_OVERRIDE note carries no prefix of its own (the njae check line adds one; critic F6)")
    p_empty = A.amd_runtime_plan(kfd_root="/nonexistent/kfd_nodes", dev_path="/nonexistent/kfd", env={}, which_fn=lambda _: None)
    check(p_empty["gpus"] == [] and "Vulkan" in p_empty["fallback_reason"], "missing KFD sysfs falls back to Vulkan")

check(A.gpu_l2_cache_mib("gfx1100") == 96 and A.gpu_l2_cache_mib("gfx1201") == 64 and A.gpu_l2_cache_mib("gfx906") == 4, "AMD GPU L2/Infinity Cache sizes")

sys.exit(1 if fails else 0)
# ==== end: amd_kfd_test ====
