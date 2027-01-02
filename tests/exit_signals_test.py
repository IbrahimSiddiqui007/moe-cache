#!/usr/bin/env python3
"""exit_signals_test suite (14 cases): each case is a former tests/<name>.py, byte for byte between its markers (tests/suite_loader.py runs one case per interpreter;
the text between markers is never edited or indented here). python3 tests/exit_signals_test.py --list | --case NAME [-- ARGS] | (no argument: every case)"""
__import__("suite_loader").run(__file__)
# ==== case: broken_pipe_test ====
#!/usr/bin/env python3
"""LAUNCHER-1710: launcher output piped into a reader that closes early (`njae --version | head -1`) must not print a BrokenPipeError traceback,
and the guard (bin/moe_cache.py run_cli) must not change any other exit. Cases (critic compact-1 on 1bea4f58, F1-F5):
  stdout on a pipe whose reader is gone: --version, --help, server --help -> exit 141 exactly (1 on Windows), stderr silent;
  stdout closed (`>&-`, a daemon): --version -> 0, server --bogus-flag -> 2 with its argparse text on stderr (F1);
  stdout and stderr on a gone reader (`2>&1 | head -0`): server --bogus-flag keeps 2, nosuchcmd keeps 1, never 120 (F3);
  normal runs and error exits keep their codes and text;
  run_cli() called from an import (the way bin/moe_cache_entry.py and the wrappers run it): same 141 (F2);
  a BrokenPipeError that is not the reader going away still shows its traceback (F5);
  no bin/*.py calls moe_cache.main() itself: every entry goes through run_cli() (F2).
   python3 tests/broken_pipe_test.py"""
import glob, os, re, subprocess, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MC = os.path.join(HERE, "bin", "moe_cache.py")
WIN = os.name == "nt"
GONE = 1 if WIN else 141
bad = []


def gone_pipe():
    r, w = os.pipe()
    os.close(r)                                   # the reader is gone before the launcher writes
    return w


def run(cmd, stdout=None, stderr=None, close_stdout=False):
    pre = (lambda: os.close(1)) if close_stdout and not WIN else None
    p = subprocess.run(cmd, stdout=stdout if stdout is not None else subprocess.PIPE, stderr=stderr if stderr is not None else subprocess.PIPE,
                       timeout=120, preexec_fn=pre)
    out = p.stdout.decode(errors="replace") if isinstance(p.stdout, bytes) else ""
    err = p.stderr.decode(errors="replace") if isinstance(p.stderr, bytes) else ""
    return p.returncode, out, err


def noisy(err):
    return any(k in err for k in ("Traceback", "BrokenPipe", "Exception ignored", "AttributeError"))


# 1. stdout on a gone reader, buffered and unbuffered (CI quick 51825838867: with unbuffered output argparse swallowed the write error of
#    server --help's 20 kB text and the launcher said 0)
for args in (["--version"], ["--help"], ["server", "--help"]):
  for py in ([sys.executable], [sys.executable, "-u"]):
    w = gone_pipe()
    rc, _, err = run(py + [MC] + args, stdout=w)
    os.close(w)
    tag = " (python -u)" if "-u" in py else ""
    if noisy(err):
        bad.append(f"{' '.join(args)} | (gone reader){tag}: stderr shows {err.strip().splitlines()[-1][:120]!r}")
    if rc != GONE and not (WIN and "-u" in py):
        bad.append(f"{' '.join(args)} | (gone reader){tag}: exit {rc}, expected {GONE}")
for args in (["--version"], ["--help"], ["server", "--help"]):
    rc, out, _ = run([sys.executable, MC] + args)
    if rc != 0 or not out.strip():
        bad.append(f"{' '.join(args)}: the normal run changed (rc {rc})")

# 2. error exits keep their codes and text
for args, want in ((["nosuchcmd"], 1), (["server", "--bogus-flag"], 2)):
    rc, out, err = run([sys.executable, MC] + args)
    if rc != want or not (err.strip() or out.strip()) or noisy(err):
        bad.append(f"{' '.join(args)}: rc {rc} (want {want}), stderr {err.strip()[-120:]!r}")

if not WIN:
    # 3. stdout closed (F1): sys.stdout is None in the child
    for args, want, need_err in ((["--version"], 0, False), (["server", "--bogus-flag"], 2, True)):
        rc, _, err = run([sys.executable, MC] + args, close_stdout=True)
        if rc != want or noisy(err) or (need_err and "bogus" not in err):
            bad.append(f"{' '.join(args)} >&-: rc {rc} (want {want}), stderr {err.strip()[-160:]!r}")
    # 4. stdout and stderr on a gone reader (F3): the error code stays, never 120
    # argparse swallows its own stderr write error, so --bogus-flag keeps 2; nosuchcmd writes its usage to stdout before it returns 1,
    # so that write meets the gone reader first: 141, as for any program a SIGPIPE ends
    for args, want in ((["server", "--bogus-flag"], 2), (["nosuchcmd"], GONE)):
        w = gone_pipe()
        rc, _, _ = run([sys.executable, MC] + args, stdout=w, stderr=w)
        os.close(w)
        if rc != want:
            bad.append(f"{' '.join(args)} 2>&1 | (gone reader): exit {rc}, expected {want} (120 = the exit flush failed)")

# 5. run_cli() from an import, the way bin/moe_cache_entry.py runs it (F2)
ENTRY = ("import sys; sys.path.insert(0, %r); sys.argv = ['moe-cache'] + sys.argv[1:]; import moe_cache; sys.exit(moe_cache.run_cli())"
         % os.path.join(HERE, "bin"))
w = gone_pipe()
rc, _, err = run([sys.executable, "-c", ENTRY, "--version"], stdout=w)
os.close(w)
if rc != GONE or noisy(err):
    bad.append(f"run_cli() from an import, gone reader: exit {rc} (want {GONE}), stderr {err.strip()[-120:]!r}")

# 6. a BrokenPipeError that is not the reader going away keeps its traceback (F5)
OTHER = ("import sys; sys.path.insert(0, %r); sys.argv = ['moe-cache', '--version']; import moe_cache\n"
         "def boom():\n    raise BrokenPipeError(32, 'a socket, not stdout')\n"
         "moe_cache.main = boom; sys.exit(moe_cache.run_cli())" % os.path.join(HERE, "bin"))
if not WIN:
    rc, _, err = run([sys.executable, "-c", OTHER])
    if "Traceback" not in err or "a socket, not stdout" not in err or rc == 0:
        bad.append(f"a BrokenPipeError with both readers alive was hidden: rc {rc}, stderr {err.strip()[-160:]!r}")

# 6b. Windows (forced here, so it runs on every OS): an EINVAL out of main() is a real error and keeps its traceback; only our own flush's
#     EINVAL is a closed pipe (critic W1 on d4732697/addeb39a)
BIN = os.path.join(HERE, "bin")
EINVAL_MAIN = ("import sys; sys.path.insert(0, %r); sys.argv = ['moe-cache', '--version']; import moe_cache\n"
               "moe_cache.WINDOWS = True\n"
               "def boom():\n    raise OSError(22, 'a bad handle, not a pipe')\n"
               "moe_cache.main = boom; sys.exit(moe_cache.run_cli())" % BIN)
rc, _, err = run([sys.executable, "-c", EINVAL_MAIN])
if "Traceback" not in err or "a bad handle, not a pipe" not in err or rc == 0:
    bad.append(f"Windows: an EINVAL out of main() was taken for a broken pipe: rc {rc}, stderr {err.strip()[-160:]!r}")
EINVAL_FLUSH = ("import sys; sys.path.insert(0, %r); sys.argv = ['moe-cache', '--version']; import moe_cache\n"
                "moe_cache.WINDOWS = True\n"
                "moe_cache.main = lambda: 0\n"
                "def fl():\n    raise OSError(22, 'Invalid argument')\n"
                "moe_cache._flush_std = fl; sys.exit(moe_cache.run_cli())" % BIN)
rc, _, err = run([sys.executable, "-c", EINVAL_FLUSH])
if rc != 1 or "Traceback" in err:
    bad.append(f"Windows: the flush's EINVAL (a closed pipe) did not exit 1 quietly: rc {rc}, stderr {err.strip()[-160:]!r}")

# 7. every entry goes through run_cli (F2): no bin/*.py calls moe_cache.main() itself
for p in glob.glob(os.path.join(HERE, "bin", "*.py")):
    if os.path.basename(p) == "moe_cache.py":
        continue
    for n, line in enumerate(open(p, encoding="utf-8"), 1):
        if re.search(r"\bmoe_cache\.main\(\)|\bmc\.main\(\)", line):
            bad.append(f"{os.path.relpath(p, HERE)}:{n}: calls moe_cache.main() itself; call moe_cache.run_cli() (the broken-pipe and exit-code guard)")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
src = launcher_src.read_launcher_src()
if not re.search(r'^if __name__ == "__main__":\n    sys\.exit\(run_cli\(\)\)\s*$', src, re.M):
    bad.append("bin/moe_cache.py: the __main__ block does not end in sys.exit(run_cli())")

for b in bad:
    print("  FAIL " + b)
print(("  ok   " if not bad else "  FAIL ") + "broken pipe: a gone reader exits quietly (141), closed or broken stdio keeps every other exit code, every entry uses run_cli()")
sys.exit(1 if bad else 0)
# ==== end: broken_pipe_test ====
# ==== case: exit_crash_note_test ====
#!/usr/bin/env python3
"""LAUNCHER-1630: llama-server that crashes at exit after OUR stop. The one plain line ("the known crash of the NVIDIA Linux driver at exit") is said ONLY for the case seen
with ASan on 12-22: driver 620.x, the Vulkan backend, every Vulkan device an NVIDIA card (critic af2d8698 M1). CUDA, CPU only, an AMD card next to the NVIDIA card, another driver
version, no stop asked, no NVIDIA driver: the crash is reported as before. The line also says whether the plugin's profile was written (M2). The exit code comes from a real
fake server (a script that dies with SIGSEGV or SIGABRT when it gets SIGTERM, and writes the profile file first or not); no model, no GPU.
   python3 tests/exit_crash_note_test.py"""
import contextlib, io, os, signal, subprocess, sys, tempfile, atexit, shutil
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
from no_core_dump import PRELUDE  # noqa: E402  (fakes that kill themselves write no core dump: tests/no_core_dump.py)

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(); atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))
FAKE = os.path.join(tmp, "fake-server.py")
open(FAKE, "w").write(PRELUDE + "import os, signal, sys, time\nsig = getattr(signal, sys.argv[1])\nprof = sys.argv[2] if len(sys.argv) > 2 else ''\n"
                      "def die(*a):\n    if prof:\n        open(prof, 'w').write('profile')\n    signal.signal(sig, signal.SIG_DFL); os.kill(os.getpid(), sig)\n"
                      "signal.signal(signal.SIGTERM, die)\nprint('ready', flush=True)\ntime.sleep(30)\n")

def server_rc(how, prof=None):
    """Start the fake server, wait for its 'ready', send SIGTERM (our stop), return its real exit code."""
    p = subprocess.Popen([sys.executable, FAKE, how] + ([prof] if prof else []), stdout=subprocess.PIPE)
    p.stdout.readline()
    p.terminate()
    return p.wait(timeout=10)

VK_NV = ["ggml_vulkan: Found 1 Vulkan devices:", "ggml_vulkan: 0 = NVIDIA GeForce RTX 4060 Laptop GPU (NVIDIA proprietary driver) | uma: 0 | fp16: 1"]
VK_AMD_NV = ["ggml_vulkan: 0 = AMD Radeon RX 9070 XT (AMD proprietary driver) | uma: 0 | fp16: 1", "ggml_vulkan: 1 = NVIDIA GeForce RTX 4060 (NVIDIA proprietary driver) | uma: 0"]
CUDA = ["ggml_cuda_init: found 1 CUDA devices:", "  Device 0: NVIDIA GeForce RTX 4060, compute capability 8.9"]

def seen_from(lines, **kw):
    s = {"ready": True, "last": "", "user_stop": kw.pop("user_stop", True), "guard": None}
    for l in lines:
        mc.note_backend_line(l, s)
    s.update(kw)
    return s

def said(rc, seen, driver):
    saved = mc.nvidia_driver_version
    mc.nvidia_driver_version = lambda path=None: driver
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            mc.say_exit(rc, seen, 1)
    finally:
        mc.nvidia_driver_version = saved
    return err.getvalue()

DRV = "known crash of the NVIDIA Linux driver at exit"
if os.name != "nt":
    for how in ("SIGSEGV", "SIGABRT"):
        rc = server_rc(how)
        check(rc == -getattr(signal, how), f"the fake server dies with {how} after our SIGTERM (rc {rc})")
        out = said(rc, seen_from(VK_NV), "620.85.02")
        check(out.count(DRV) == 1 and "answers were not affected" in out and "not in njae or llama.cpp" in out and "620.85.02" in out and "exited after it was ready" not in out and "was stopped" not in out,
              f"{how}: driver 620.85.02, Vulkan, only an NVIDIA card: one plain line, no 'exited' line")
        for what, seen, drv in (("no stop asked", seen_from(VK_NV, user_stop=False), "620.85.02"),
                                ("no NVIDIA driver", seen_from(VK_NV), None),
                                ("another driver version (580.1)", seen_from(VK_NV), "580.1.2"),
                                ("the CUDA backend", seen_from(CUDA), "620.85.02"),
                                ("CPU only (no Vulkan device listed)", seen_from([]), "620.85.02"),
                                ("an AMD card with the NVIDIA card also present", seen_from(VK_AMD_NV), "620.85.02"),
                                ("an NVIDIA Vulkan card but the CUDA backend also started", seen_from(VK_NV + CUDA), "620.85.02")):
            o = said(rc, seen, drv)
            check(DRV not in o and "was stopped" in o, f"{how} with {what}: reported as before, no driver line")
    # M2: the profile file
    prof = os.path.join(tmp, "profile.bin")
    open(prof, "w").write("old"); os.utime(prof, ns=(1, 1))
    before = mc.file_mtime(prof)
    rc = server_rc("SIGSEGV", prof)
    out = said(rc, seen_from(VK_NV, profile=(before, mc.file_mtime(prof))), "620.85.02")
    check("The cache profile was saved." in out and "NOT saved" not in out, "the fake server wrote the profile before it crashed: the line says it was saved")
    os.utime(prof, ns=(1, 1)); before = mc.file_mtime(prof)
    rc = server_rc("SIGSEGV")
    out = said(rc, seen_from(VK_NV, profile=(before, mc.file_mtime(prof))), "620.85.02")
    check("profile was NOT saved (the driver crash came first)" in out and "learns again" in out, "the fake server crashed before it wrote the profile: the line says it was NOT saved")
    out = said(rc, seen_from(VK_NV, profile=(None, None)), "620.85.02")
    check("NOT saved" in out, "no profile file before and none after: not saved")
    check("profile" not in said(rc, seen_from(VK_NV), "620.85.02").replace("the cache profile", ""), "no profile in use (stock, or no plugin): the line says nothing about one")
    check(said(0, seen_from(VK_NV), "620.85.02") == "" and said(-signal.SIGTERM, seen_from(VK_NV), "620.85.02") == "" and said(1, seen_from(VK_NV), "620.85.02") == "",
          "a normal stop (rc 0, SIGTERM, exit 1: LAUNCHER-1623) says nothing")
    check(DRV not in said(-signal.SIGKILL, seen_from(VK_NV), "620.85.02"), "SIGKILL after the stop is not called a driver crash")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, dir=tmp) as f:
        f.write("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  620.85.02  Release Build  (notroot@)  Mon Dec  7 10:33:24 UTC 2026\nGCC version:  x\n")
    check(mc.nvidia_driver_version(f.name) == "620.85.02", "nvidia_driver_version reads /proc/driver/nvidia/version")
    check(mc.nvidia_driver_version(os.path.join(tmp, "missing")) is None, "no such file: None")
    # critic_a2967d15397e M1: two-device log (Intel iGPU + NVIDIA dGPU) judged by --device VulkanN
    VK_INTEL_NV = [
        "ggml_vulkan: Found 2 Vulkan devices:",
        "ggml_vulkan: 0 = Intel(R) Graphics (RPL-P) (Intel open-source Mesa driver) | uma: 1 | fp16: 1",
        "ggml_vulkan: 1 = NVIDIA GeForce RTX 4060 Laptop GPU (NVIDIA proprietary driver) | uma: 0 | fp16: 1",
    ]
    out_nv = said(-signal.SIGSEGV, seen_from(VK_INTEL_NV, vk_device="Vulkan1"), "620.85.02")
    check(DRV in out_nv, "M1: two-device Intel+NVIDIA log with --device Vulkan1 prints the NVIDIA driver line")
    out_igpu = said(-signal.SIGSEGV, seen_from(VK_INTEL_NV, vk_device="Vulkan0"), "620.85.02")
    check(DRV not in out_igpu and "was stopped" in out_igpu, "M1: two-device Intel+NVIDIA log with --device Vulkan0 (Intel) does NOT print the NVIDIA driver line")
    # critic_a2967d15397e L2: real run_child_once wiring with a fake two-device server (and L1 mid-run profile save)
    FAKE_CHILD = os.path.join(tmp, "fake_child.py")
    open(FAKE_CHILD, "w").write(PRELUDE +
        "import os, signal, sys, time\n"
        "prof = os.environ.get('MOE_CACHE_PROFILE')\n"
        "def die(s, f):\n"
        "    if prof and '--exit-save' in sys.argv:\n"
        "        open(prof, 'w').write('exit')\n"
        "    os.kill(os.getpid(), signal.SIGSEGV)\n"
        # LAUNCHER-1747 A.1 CI (quick 51787541491, rc -15): the handlers go in BEFORE the mid-run save, because the test sends the stop as soon as it
        # sees 'mid'; with the save first, a slow runner delivered SIGTERM before the handler existed and the child died of plain SIGTERM (-15)
        "signal.signal(signal.SIGTERM, die)\n"
        "signal.signal(signal.SIGINT, die)\n"
        "sys.stderr.write('ggml_vulkan: 0 = Intel(R) Graphics (RPL-P) (Mesa) | uma: 1\\n')\n"
        "sys.stderr.write('ggml_vulkan: 1 = NVIDIA GeForce RTX 4060 Laptop GPU (NVIDIA) | uma: 0\\n')\n"
        "sys.stderr.flush()\n"
        "if prof and '--mid-save' in sys.argv:\n"
        "    open(prof, 'w').write('mid')\n"
        "time.sleep(30)\n"
    )
    import threading, time
    saved_drv, saved_kg, saved_st = mc.nvidia_driver_version, mc.systemd_kills_group, mc.systemd_stopping
    mc.nvidia_driver_version = lambda path=None: "620.85.02"

    def wire_run(name, sysd):
        """TOOLS-1678: one run_child_once with the fake server. The systemd check is faked (sysd = None: not a service; else the unit tuple, not
        stopping), so the result never depends on the host: a CI runner under a systemd unit took the other path and ran systemctl first, and a
        stop sent after a fixed 0.4 s then came before the server's mid-run save. The stop now waits until the server has saved AND the
        launcher's SIGTERM handler is in place (bounded: 20 s, then the check fails with a reason instead of hanging)."""
        prof = os.path.join(tmp, f"prof_wire_{name}.bin")
        open(prof, "w").write("init"); os.utime(prof, ns=(1, 1))
        def kills_group():
            if sysd:
                time.sleep(1.0)        # a slow systemctl, as on a loaded CI runner: the stop must still come after the save and the handler
                return sysd
            return False
        mc.systemd_kills_group = kills_group
        mc.systemd_stopping = lambda unit: False
        before = signal.getsignal(signal.SIGTERM)
        ready = {"ok": False}
        def send_term():
            t_end = time.monotonic() + 20
            while time.monotonic() < t_end:
                try:
                    mid = open(prof).read() == "mid"
                except OSError:
                    mid = False
                if mid and signal.getsignal(signal.SIGTERM) is not before:
                    ready["ok"] = True
                    break
                time.sleep(0.02)
            os.kill(os.getpid(), signal.SIGTERM)
        err = io.StringIO()
        try:
            mc.STOP_ASKED = False
            t = threading.Thread(target=send_term, daemon=True); t.start()
            with contextlib.redirect_stderr(err):
                rc, seen = mc.run_child_once([sys.executable, FAKE_CHILD, "--device", "Vulkan1", "--mid-save"],
                                             dict(os.environ, MOE_CACHE_PROFILE=prof), 0, True, None, False, final=True)
            t.join(timeout=25)
        finally:
            mc.STOP_ASKED = False
        return rc, seen, err.getvalue(), ready["ok"]

    try:
        rc2, seen2, out2, ok2 = wire_run("plain", None)
        rc3, seen3, out3, ok3 = wire_run("sysd", ("moe-cache-server.service", True))
    finally:
        mc.nvidia_driver_version, mc.systemd_kills_group, mc.systemd_stopping = saved_drv, saved_kg, saved_st
    check(ok2 and ok3, "TOOLS-1678: each stop came after the server's mid-run save and the launcher's SIGTERM handler (not on a timer)")
    check(rc2 == -signal.SIGSEGV and seen2.get("vk_device") == "Vulkan1" and len(seen2.get("vk_devs") or []) == 2,
          f"L2: run_child_once captured two vk_devs and --device Vulkan1 (rc={rc2})")
    check(DRV in out2 and "NOT saved" in out2,
          f"L1+L2: mid-run profile save before SIGTERM crash is NOT misreported as saved at exit [{out2.strip()[:160]}]")
    check("systemd" not in out2, "TOOLS-1678: not a systemd service (faked): no systemd line, whatever the host runs under")
    check(rc3 == -signal.SIGSEGV and "not a systemd stop of this unit (unit still active): passed on to llama-server" in out3,
          f"TOOLS-1678: a KillMode=control-group unit that is not stopping: the stop is passed on and said (rc={rc3}) [{out3.strip()[:160]}]")
    check(DRV in out3 and "NOT saved" in out3,
          f"TOOLS-1678: the same crash note under a systemd unit: mid-run save NOT misreported as saved at exit [{out3.strip()[-200:]}]")
print("\nexit crash note tests: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
# ==== end: exit_crash_note_test ====
# ==== case: kill_children_term_test ====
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
# ==== end: kill_children_term_test ====
# ==== case: lau1787_break_test ====
#!/usr/bin/env python3
"""LAUNCHER-1787: on Windows the launcher takes Ctrl+Break as Ctrl+C (a handler that raises KeyboardInterrupt), so its exit work runs; off Windows
nothing is set. A stand-in signal module, no process is signalled (the live half is tests/lau1787_win_break_live.py in windows.yml)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc  # noqa: E402
import launcher_src  # noqa: E402
FAILS = []
def check(c, w):
    print(("ok   " if c else "FAIL ") + w)
    if not c: FAILS.append(w)
class Sig:
    SIGBREAK = 21
    SIGINT = 2
    @staticmethod
    def default_int_handler(n, f):
        raise KeyboardInterrupt
    def __init__(self, fail=None): self.set, self.fail = {}, fail
    def signal(self, n, h):
        if self.fail: raise self.fail
        self.set[n] = h
s = Sig()
check(mc.win_break_as_ctrl_c(s) is True and 21 in s.set, "a SIGBREAK handler is set")
try:
    s.set[21](21, None); raised = False
except KeyboardInterrupt:
    raised = True
check(raised, "the handler raises KeyboardInterrupt: the Ctrl+C path (stop, wait, exit line, atexit)")
try:
    s.set[21](21, None); raised2 = False
except KeyboardInterrupt:
    raised2 = True
check(raised2, "a second Ctrl+Break raises again: the second-Ctrl+C escalation path gets it (the escalation itself is that path's, not tested live)")
class NoBreak:
    def signal(self, n, h): raise AssertionError("must not be called")
check(mc.win_break_as_ctrl_c(NoBreak()) is False, "no SIGBREAK in the signal module (Linux, macOS): nothing set")
check(mc.win_break_as_ctrl_c(Sig(fail=ValueError("not main thread"))) is False, "not the main thread: left alone, no error")
# critic c18560aa F1: the spawn hold (LAUNCHER-1431) sets SIGINT through _sig_int, which on Windows sets SIGBREAK to the same handler
hs = Sig(); _w, _s = mc.WINDOWS, mc.signal
mc.WINDOWS, mc.signal = True, hs
try:
    hold = lambda n, f: None
    mc._sig_int(hold)
    got = []; hold = lambda n, f: got.append(n); mc._sig_int(hold); b0 = mc.BREAKS[0]; hs.set[21](21, None)
    check(hs.set.get(2) is hold and got == [21] and mc.BREAKS[0] == b0 + 1, "Windows: the spawn hold counts a Ctrl+Break like a Ctrl-C (SIGBREAK calls the same handler), and the break is counted (TOOLS-2065)")
    mc._sig_int(hs.default_int_handler)
    try:
        hs.set[21](21, None); r21 = False
    except KeyboardInterrupt:
        r21 = True
    check(r21 and hs.set.get(2) is hs.default_int_handler, "Windows: after the hold both raise again")
    mc.WINDOWS = False; hs.set.clear(); mc._sig_int(hold)
    check(21 not in hs.set and hs.set.get(2) is hold, "off Windows only SIGINT is set")
finally:
    mc.WINDOWS, mc.signal = _w, _s
check(launcher_src.read_launcher_src().count("signal.signal(signal.SIGINT, ") == 2, "SIGINT is set only in _sig_int and restore_sigint (every other place goes through _sig_int)")
if not mc.WINDOWS:
    check(mc.win_break_as_ctrl_c() is False, "the real call off Windows sets nothing")
src = launcher_src.read_launcher_src()
i = src.index("def main():")
check("win_break_as_ctrl_c()" in src[i:i + 200], "main() sets it at the start, next to restore_sigint()")
print("FAIL" if FAILS else "PASS", "lau1787_break_test")
sys.exit(1 if FAILS else 0)
# ==== end: lau1787_break_test ====
# ==== case: lau1788_exit_keys_test ====
#!/usr/bin/env python3
"""LAUNCHER-1788: once the server has exited, the first stop key is only counted (the exit work runs whole), a second one raises (a stuck exit can still be
forced), and the next spawn takes the default handler back (a key counted since the last exit stops that spawn). Real SIGINTs to this test's own process
(POSIX only; on Windows the same handler is set for Ctrl+Break through _sig_int, LAUNCHER-1787)."""
import os, signal, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import moe_cache as mc  # noqa: E402
import launcher_src  # noqa: E402
FAILS = []
def check(c, w):
    print(("ok   " if c else "FAIL ") + w)
    if not c: FAILS.append(w)
def key():
    os.kill(os.getpid(), signal.SIGINT)
    time.sleep(0.05)                    # the handler runs at the next bytecode in the main thread
signal.signal(signal.SIGINT, signal.default_int_handler)
if os.name != "nt":
    mc.exit_keys_on()
    check(signal.getsignal(signal.SIGINT) is mc.EXIT_KEYS, "after the server exits the exit-key handler is set")
    try:
        key(); raised = False
    except KeyboardInterrupt:
        raised = True
    check(not raised and mc.EXIT_KEYS.n == 1, "the first stop key after the exit is only counted: it cannot cut the exit work")
    try:
        key(); raised = False
    except KeyboardInterrupt:
        raised = True
    check(raised, "a second stop key raises: a launcher stuck in its exit work can still be forced out")
    mc.exit_keys_on()                   # handler still EXIT_KEYS: not reset over itself (only over the default handler)
    check(mc.EXIT_KEYS.n == 2, "exit_keys_on does not reset a count it did not start from the default handler")
    try:
        mc.exit_keys_off(); raised = False
    except KeyboardInterrupt:
        raised = True
    check(raised and signal.getsignal(signal.SIGINT) is signal.default_int_handler, "a spawn after counted keys gets the default handler back and is stopped")
    mc.exit_keys_on()
    try:
        mc.exit_keys_off(); raised = False
    except KeyboardInterrupt:
        raised = True
    check(not raised and signal.getsignal(signal.SIGINT) is signal.default_int_handler, "a spawn with no key since the exit just gets the default handler back")
    try:
        key(); raised = False
    except KeyboardInterrupt:
        raised = True
    check(raised, "back on the default handler, the first Ctrl-C raises again (a retry's server stays stoppable)")
    h = lambda n, f: None
    signal.signal(signal.SIGINT, h); mc.exit_keys_on()
    check(signal.getsignal(signal.SIGINT) is h, "a handler that is not the default one (a service wrapper's, say) is left alone")
    signal.signal(signal.SIGINT, signal.default_int_handler)
if os.name != "nt":                   # critic 29da7553 F1: guard_child's finally put the default handler back over EXIT_KEYS when run_child_once returned
    signal.signal(signal.SIGINT, signal.default_int_handler)
    @mc.guard_child
    def _ends_after_stop():
        mc.exit_keys_on()
        return 0
    _ends_after_stop()
    check(signal.getsignal(signal.SIGINT) is mc.EXIT_KEYS, "guard_child keeps EXIT_KEYS when the run it wraps set it (no gap before run_child sets it again)")
    @mc.guard_child
    def _fails_after_stop():
        mc.exit_keys_on()
        raise RuntimeError("x")
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        _fails_after_stop()
    except RuntimeError:
        pass
    check(signal.getsignal(signal.SIGINT) is mc.EXIT_KEYS, "the same on guard_child's error path")
    signal.signal(signal.SIGINT, signal.default_int_handler)
src = launcher_src.read_launcher_src()
check("exit_keys_off()" in src[src.index("def guard_child"):src.index("def guard_child") + 600], "guard_child takes the default handler back before every spawn")
i = src.index("def run_child(")
check("exit_keys_on()" in src[i:i + 1500], "run_child sets the exit-key handler when the last server has exited")
i = src.index('seen["user_stop"] = bool(first_int[1])')
check("exit_keys_on()" in src[i - 400:i], "run_child_once sets it after a stop was asked (no retry follows)")
print("FAIL lau1788_exit_keys_test" if FAILS else "PASS lau1788_exit_keys_test"); sys.exit(1 if FAILS else 0)
# ==== end: lau1788_exit_keys_test ====
# ==== case: lau1788_exit_live_test ====
#!/usr/bin/env python3
"""LAUNCHER-1788 live half (critic 29da7553 F1, F2), Linux/macOS: a real run_child (guard_child, run_child_once, OwnsPort) on a fake server (a script that
exits at its first SIGINT), driven in a separate Python process that sends itself real SIGINTs:
  1. the first Ctrl-C stops the server (the launcher passes it on);
  2. after run_child has returned, the handler is still EXIT_KEYS (guard_child's finally no longer puts the default one back: F1);
  3. one more Ctrl-C is absorbed and the exit work after it (here an atexit callback, as the plan file's removal is) runs whole;
  4. the next one forces the process out (KeyboardInterrupt, exit code 1).
No model, no GPU.   python3 tests/lau1788_exit_live_test.py"""
import os, subprocess, sys, tempfile, textwrap
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILS = []
def check(c, w):
    print(("ok   " if c else "FAIL ") + w)
    if not c: FAILS.append(w)
if os.name == "nt":
    print("PASS lau1788_exit_live_test (POSIX only; Windows: tests/lau1787_win_break_live.py)"); sys.exit(0)
d = tempfile.mkdtemp(prefix="lau1788_")
ready, work, after = (os.path.join(d, n) for n in ("ready", "work", "after"))
fake = os.path.join(d, "fake_server.py")
open(fake, "w").write(textwrap.dedent(f"""
    import signal, sys, time
    signal.signal(signal.SIGINT, lambda n, f: sys.exit(0))
    open({ready!r}, "w").close()
    while True:
        time.sleep(0.05)
"""))
drv = os.path.join(d, "driver.py")
open(drv, "w").write(textwrap.dedent(f"""
    import atexit, os, signal, sys, threading, time
    sys.path.insert(0, {os.path.join(HERE, "bin")!r})
    import moe_cache as mc
    signal.signal(signal.SIGINT, signal.default_int_handler)
    def exit_work():
        time.sleep(0.3)                                  # the exit work takes a moment; the absorbed key landed before it
        open({work!r}, "w").write("done")
    atexit.register(exit_work)
    def stopper():
        for _ in range(400):
            if os.path.exists({ready!r}):
                break
            time.sleep(0.025)
        time.sleep(0.2)
        os.kill(os.getpid(), signal.SIGINT)              # 1: the stop
    threading.Thread(target=stopper, daemon=True).start()
    rc = mc.run_child([sys.executable, {fake!r}], dict(os.environ), port=None)
    h = signal.getsignal(signal.SIGINT)
    print("after-run-child handler", "EXIT_KEYS" if h is mc.EXIT_KEYS else repr(h), flush=True)
    os.kill(os.getpid(), signal.SIGINT); time.sleep(0.05)     # 3: one more key, absorbed
    open({after!r}, "w").write(str(mc.EXIT_KEYS.n))
    if len(sys.argv) > 1:
        os.kill(os.getpid(), signal.SIGINT); time.sleep(0.5)  # 4: the next one forces the process out
        print("not forced", flush=True)
"""))
r = subprocess.run([sys.executable, drv], capture_output=True, text=True, timeout=120)
out = r.stdout + r.stderr
check("after-run-child handler EXIT_KEYS" in out, "after run_child returns the exit-key handler is still set (guard_child does not undo it)")
check(os.path.exists(after) and open(after).read() == "1", "one more Ctrl-C after the stop is absorbed (counted, nothing raised)")
check(r.returncode == 0 and os.path.exists(work) and open(work).read() == "done", "the exit work after it runs whole (rc %s)" % r.returncode)
for f in (ready, work, after):
    if os.path.exists(f): os.remove(f)
r = subprocess.run([sys.executable, drv, "force"], capture_output=True, text=True, timeout=120)
out2 = r.stdout + r.stderr
check(r.returncode != 0 and "not forced" not in out2 and "KeyboardInterrupt" in out2, "the next Ctrl-C forces the process out (rc %s)" % r.returncode)
if FAILS:
    print(out[-3000:]); print(out2[-3000:])
print("FAIL lau1788_exit_live_test" if FAILS else "PASS lau1788_exit_live_test"); sys.exit(1 if FAILS else 0)
# ==== end: lau1788_exit_live_test ====
# ==== case: launcher_sigint_hint_test ====
#!/usr/bin/env python3
"""Rule 8 fixes (prefill-1 12-24, main's go):
1. A launcher started as a background job of a non-interactive bash inherits SIGINT as ignored; Ctrl-C / kill -INT did nothing (the server, in its own
   session, only hears the SIGINT the launcher passes on). restore_sigint() gives it back, so one SIGINT stops launcher and server, as with plain
   llama-server. The test starts the driver from `bash -c '... &'` (SIGINT really ignored there), checks the control without the fix still hangs, and
   that with it one SIGINT ends both within seconds.
2. llama-server flags placed before the bare -- get a hint that says to put them after it."""
import os, signal, subprocess, sys, time
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.abspath(__file__))
MC = os.path.join(HERE, "..", "bin", "moe_cache.py")
FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


sys.path.insert(0, os.path.join(HERE, "..", "bin"))
import moe_cache as mc  # noqa: E402

# 1a. unit: restore_sigint turns an ignored SIGINT back into KeyboardInterrupt, and leaves a set handler alone
if not mc.WINDOWS:
    before = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    check(mc.restore_sigint() is True and signal.getsignal(signal.SIGINT) is signal.default_int_handler, "restore_sigint: an ignored SIGINT gets the default handler")
    mine = lambda s, f: None
    signal.signal(signal.SIGINT, mine)
    check(mc.restore_sigint() is False and signal.getsignal(signal.SIGINT) is mine, "restore_sigint: a handler someone set is left alone")
    signal.signal(signal.SIGINT, before)
    import ast                                                   # critic F3: read main()'s first statement from the parse tree, not a fixed source line
    fn = next(n for n in ast.parse(launcher_src.read_launcher_src()).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    stmts = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]     # a docstring does not count
    first = stmts[0]
    check(isinstance(first, ast.Expr) and isinstance(first.value, ast.Call) and getattr(first.value.func, "id", "") == "restore_sigint",
          "main() calls restore_sigint() first, before any subcommand")

# 1b. end to end from a non-interactive bash background job (Linux: the server child is in its own session, as in run_child_once)
if sys.platform.startswith("linux"):
    child = ("import signal,sys,time,os; print('CHILD', os.getpid(), flush=True); "
             "signal.signal(signal.SIGINT, lambda s,f: (print('CHILD-INT', flush=True), sys.exit(0))); time.sleep(120)")

    def drive(fix, tag):
        # fix: False = control, True = restore_sigint() called by hand, "main" = the real main() of moe_cache.py with argv `server`
        # (critic F3: the entry point itself, not a call the test makes); only `server` is swapped, for one that runs the same child
        head = ("import sys, os, signal, importlib.util as u\n"
                "s = u.spec_from_file_location('mc', %r); m = u.module_from_spec(s); s.loader.exec_module(m)\n"
                "print('IGNORED', signal.getsignal(signal.SIGINT) is signal.SIG_IGN, flush=True)\n" % MC)
        run = "m.run_child_once([sys.executable, '-u', '-c', %r], dict(os.environ))\nprint('LAUNCHER-DONE', flush=True)\n" % child
        if fix == "main":
            body = ("def fake(argv):\n" + "".join("    " + x + "\n" for x in run.splitlines()) + "    return 0\n"
                    "m.server = fake\nsys.argv = ['moe_cache.py', 'server']\nsys.exit(m.main())\n")
        else:
            body = ("m.restore_sigint()\n" if fix else "") + run
        drv = head + body
        out = f"/tmp/sigint_hint_test_{os.getpid()}_{tag}.out"
        # the bash prints the driver's pid; the driver is a background job of a non-interactive shell, so it starts with SIGINT ignored
        sh = subprocess.run(["bash", "-c", f'{sys.executable} -u -c "$0" > {out} 2>&1 & echo $!', drv], capture_output=True, text=True, timeout=20)
        pid = int(sh.stdout.strip())
        end = time.monotonic() + 15
        txt = ""
        while time.monotonic() < end and "CHILD " not in txt:
            time.sleep(0.05)
            txt = open(out).read() if os.path.exists(out) else ""
        cpid = int(txt.split("CHILD ", 1)[1].split()[0]) if "CHILD " in txt else None
        time.sleep(0.5)                                      # into the wait loop
        os.kill(pid, signal.SIGINT)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6:
            try:
                os.kill(pid, 0)
            except OSError:
                break
            if open(f"/proc/{pid}/stat").read().split()[2] == "Z":
                break
            time.sleep(0.05)
        dt = time.monotonic() - t0
        alive = lambda p: p is not None and os.path.exists(f"/proc/{p}") and open(f"/proc/{p}/stat").read().split()[2] != "Z"
        drv_alive, child_alive = alive(pid), alive(cpid)
        for p in (pid, cpid):                               # cleanup by our own pids only
            if alive(p):
                os.kill(p, signal.SIGKILL)
        txt = open(out).read()
        os.remove(out)
        return txt, dt, drv_alive, child_alive

    txt, dt, da, ca = drive(False, "control")
    check("IGNORED True" in txt, "control: the background job really starts with SIGINT ignored")
    check(da and ca, f"control (no fix): one SIGINT does nothing, launcher and server still run after {dt:.1f} s (the bug this guards)")
    txt, dt, da, ca = drive(True, "fixed")
    check("IGNORED True" in txt, "fixed: the background job starts with SIGINT ignored")
    check(not da and not ca and dt < 5, f"fixed: one SIGINT stops launcher and server in {dt:.1f} s")
    check("CHILD-INT" in txt and "LAUNCHER-DONE" in txt, "fixed: the server got the SIGINT passed on and the launcher ran to its end")
    txt, dt, da, ca = drive("main", "main")
    check("IGNORED True" in txt and not da and not ca and dt < 5 and "CHILD-INT" in txt and "LAUNCHER-DONE" in txt,
          f"the real main() (njae server, started with SIGINT ignored): one SIGINT stops launcher and server in {dt:.1f} s")

# 2. the hint for llama-server flags before --. Critic R1 on 56784b9e: the server's own --help decides what is its flag, so the test gives the
# launcher a FAKE llama-server with a fixed help (its cache goes to a temporary folder), and a missing one for the fallback
import tempfile                                                          # noqa: E402
TMPH = tempfile.mkdtemp(prefix="sigint-hint-test-")
FAKE = os.path.join(TMPH, "llama-server")
with open(FAKE, "w") as f:
    f.write("#!" + sys.executable + "\nprint('''----- common params -----\n\n"
            "-h,    --help, --usage                  print usage and exit\n"
            "-dev,  --device <dev1,dev2,..>          devices to use\n"
            "-c,    --ctx-size N                     size of the prompt context\n"
            "-lv,   --verbosity, --log-verbosity N   log level\n"
            "-hf,   -hfr, --hf-repo <user>/<model>   Hugging Face repo\n"
            "--spec-draft-ngl, -ngld N               draft GPU layers\n"
            "--no-mmproj                             no multimodal projector\n''')\n")
os.chmod(FAKE, 0o755)
ENV = dict(os.environ, XDG_CACHE_HOME=os.path.join(TMPH, "cache"))
def run(args, ls=FAKE):
    return subprocess.run([sys.executable, MC, "server", "--llama-server", ls] + args, capture_output=True, text=True, timeout=60, env=ENV)
check(mc.help_flags(open(FAKE).read().split("print('''")[1]) >= {"-dev", "--device", "-c", "--ctx-size", "-lv", "--log-verbosity", "-hf", "-hfr", "--hf-repo", "--spec-draft-ngl", "-ngld"},
      "help_flags: every name of each flag line, a value with commas (<dev1,dev2,..>) does not end it")

r = run(["/nonexistent/m.gguf", "--dry-run", "--device", "none", "-c", "4096"])
check(r.returncode == 2 and "unrecognized arguments: --device none -c 4096" in r.stderr, "flags before --: still refused (exit 2), the words named")
check("These are llama-server flags: put them after a bare --" in r.stderr and "-- --device none -c 4096" in r.stderr and "Did you mean" not in r.stderr, "server flags (in its --help) before --: the -- way, the same words after --")
r = run(["/nonexistent/m.gguf", "--dry-run", "--cpu-onyl"])     # critic F1: a mistyped launcher option is not called a llama-server flag
check(r.returncode == 2 and "Did you mean --cpu-only (for --cpu-onyl)?" in r.stderr and "after a bare --" not in r.stderr,
      "a mistyped launcher option (not in the server's help): 'did you mean --cpu-only', no -- advice")
r = run(["/nonexistent/m.gguf", "--dry-run", "--ctxx=4096"])
check(r.returncode == 2 and "Did you mean --ctx (for --ctxx=4096)?" in r.stderr, "a mistyped option in the = form: 'did you mean --ctx'")
for flag, words in (("-hf", ["-hf", "x/y"]), ("--spec-draft-ngl", ["--spec-draft-ngl", "99"]), ("--no-mmproj", ["--no-mmproj"])):   # critic R1, main's ruling
    r = run(["/nonexistent/m.gguf", "--dry-run"] + words)
    check(r.returncode == 2 and "This is a llama-server flag: put it after a bare --" in r.stderr and "-- " + " ".join(words) + "`" in r.stderr
          and ("Did you mean" in r.stderr) == (flag != "-hf"),
          f"{flag} (in the server's help): always the -- way" + (", plus 'did you mean' (close to a launcher option)" if flag != "-hf" else ""))
r = run(["/nonexistent/m.gguf", "--dry-run", "--cpu-onyl", "-lv", "4"])
check("Did you mean --cpu-only (for --cpu-onyl)?" in r.stderr and "-lv: this is a llama-server flag: put it after a bare --" in r.stderr and "-- -lv 4`" in r.stderr,
      "a typo and a server flag together: each gets its own advice, the example holds only the server flag")
r = run(["/nonexistent/m.gguf", "--dry-run", "--zzz"])
check(r.returncode == 2 and "--zzz: not an option of this command, and not in llama-server --help either" in r.stderr and "after a bare --" not in r.stderr,
      "a flag known to neither: named as unknown to both")
r = run(["/nonexistent/m.gguf", "--dry-run", "--cpu-onyl"], ls=os.path.join(TMPH, "missing-llama-server"))
check(r.returncode == 2 and "Did you mean --cpu-only (for --cpu-onyl)?" in r.stderr and "If they are llama-server flags" in r.stderr,
      "server help not readable: a close match names both ways, as a possibility")
r = run(["/nonexistent/m.gguf", "--dry-run", "--device", "none"], ls=os.path.join(TMPH, "missing-llama-server"))
check(r.returncode == 2 and "These look like llama-server flags" in r.stderr, "server help not readable, nothing close: 'these look like' (not a claim)")
r = run(["/nonexistent/m.gguf", "--dry-run", "stray"])
check(r.returncode == 2 and "unrecognized arguments: stray" in r.stderr and "after a bare --" not in r.stderr, "a stray word (not a flag): plain message, no flag hint")
r = run(["/nonexistent/m.gguf", "--dry-run", "--", "--device", "none", "-c", "4096"])
check("unrecognized arguments" not in r.stderr, "the same flags after --: no parse error")
r = run(["/nonexistent/m.gguf", "--dry-run", "--cpu-only", "--ctx", "4096"])
check("unrecognized arguments" not in r.stderr, "launcher options alone: no parse error")

# 3. the same hint in the other two commands with a -- passthrough (main 12-24: rule 8, same misleading message)
r = subprocess.run([sys.executable, MC, "diffusion", "/nonexistent/m.gguf", "--dry-run", "--cli", os.path.join(TMPH, "missing-cli"), "-lv", "4"],
                   capture_output=True, text=True, timeout=60, env=ENV)
check(r.returncode == 2 and "These look like llama-diffusion-cli flags" in r.stderr and "`njae diffusion MODEL.gguf -p PROMPT [options] -- -lv 4`" in r.stderr,
      "diffusion: flags before -- get the hint with the diffusion form")
with tempfile.TemporaryDirectory() as home:                              # on-demand checks its options with a dry run of the launcher; nothing is remembered on a refusal
    open(os.path.join(home, "m.gguf"), "w").close()
    env = dict(os.environ, HOME=home, XDG_CONFIG_HOME=home, APPDATA=home)
    r = subprocess.run([sys.executable, MC, "on-demand", os.path.join(home, "m.gguf"), "-lv", "4", "--remember-only"], capture_output=True, text=True, timeout=120, env=env)
    out = r.stdout + r.stderr
    check(r.returncode != 0 and "`njae on-demand MODEL.gguf [options] -- -lv 4`" in out and "njae server MODEL.gguf" not in out
          and "[--leave-room]" not in out, "on-demand: flags before -- get the hint in the on-demand form, without the server's usage block")
    check(sorted(x for x in os.listdir(home) if not x.startswith(".")) == ["m.gguf"], "on-demand: nothing remembered on the refusal (hidden caches of llama-server --help may appear)")

import shutil  # noqa: E402
shutil.rmtree(TMPH, ignore_errors=True)
print(f"launcher_sigint_hint_test: {'FAIL' if FAILS else 'PASS'} ({len(FAILS)} failed)")
sys.exit(1 if FAILS else 0)
# ==== end: launcher_sigint_hint_test ====
# ==== case: launcher_sigterm_setup_test ====
#!/usr/bin/env python3
"""TEST-1439 / SERVER-1375 (R22): SIGTERM while the launcher is still in its setup (it asks llama-server for its version and device list, here a stand-in that hangs on every
call) ends it by the signal (the probe child gets SIGTERM first, SIGKILL after a 2 s grace) with no traceback, and the probe child is dead afterwards. Linux only (skips
elsewhere)."""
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
# ==== end: launcher_sigterm_setup_test ====
# ==== case: lazy_import_exit_test ====
#!/usr/bin/env python3
"""Track 3 crash fix (quick CI 51181301488, kv_keys_test SIGSEGV at exit on Python 3.12): the lazy HTTP openers make an SSL context and read the CA certificates
when first built. Built first inside the launcher's background threads (--agent snippets, warm keeper, project restore), that OpenSSL work could still run while
the process exited, and OpenSSL's exit cleanup crashed it. Checked here: preload_lazy() builds the openers (and loads the lazy modules) in the calling thread;
the launcher calls it before it starts those threads; daemon threads that keep calling http() while the main thread exits leave the process exiting 0.
   python3 tests/lazy_import_exit_test.py"""
import os, re, subprocess, sys, textwrap
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin"))
import moe_cache as mc  # noqa: E402
mc.nvidia_driver_present = lambda: False      # ENGINE-1863: no test asks this machine's NVIDIA driver (the exit library on LD_PRELOAD)

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

mc.preload_lazy()
lazy = [mc.argparse, mc.functools, mc.glob, mc.json, mc.shlex, mc.shutil, mc.socket, mc.subprocess, mc.tempfile, mc.threading]
check(all(object.__getattribute__(m, "_mod") is not None for m in lazy), "preload_lazy loads every lazy module")
check("moe_cache_connect" in sys.modules and "moe_cache_subcmds" in sys.modules and "moe_cache_draft" in sys.modules,
      "preload_lazy imports the split-out moe_cache_connect, moe_cache_subcmds and moe_cache_draft modules (critic 1e4f7362 N1)")
check(mc._HTTP_OPENERS is not None and mc._http_opener(True) is mc._HTTP_OPENERS[1] and mc._http_opener(False) is mc._HTTP_OPENERS[0],
      "preload_lazy builds both HTTP openers once (direct for this machine, proxied for remote URLs)")

# the launcher: preload_lazy() runs before the first background thread that calls http()
src = launcher_src.read_launcher_src()
pre = src.find("\n    preload_lazy()")
starts = [m.start() for m in re.finditer(r"threading\.Thread\(target=(restore|warm_keeper|snippets|opener)\b", src)]
check(pre > 0 and len(starts) == 4 and all(pre < s for s in starts),
      f"the launcher calls preload_lazy() before it starts the restore / warm-keeper / snippets / opener threads ({pre}, {starts})")

# critic eb637984 (should fix): the other commands whose threads call mc.http() build the openers at import, in the main thread
for name in ("moe_cache_ui", "moe_cache_on_demand", "moe_cache_bench"):
    text = open(os.path.join(HERE, "bin", name + ".py"), encoding="utf-8").read()
    imp = text.find("import moe_cache as mc")
    pre = text.find("mc.preload_lazy()", imp)
    first_thread = text.find("threading.Thread(")
    check(0 <= imp < pre and (first_thread < 0 or pre < first_thread), f"{name}: mc.preload_lazy() right after `import moe_cache as mc`, before any thread ({imp}, {pre}, {first_thread})")

# a child interpreter: daemon threads call http() on a closed port in a loop; the main thread exits while they run
child = textwrap.dedent("""
    import sys, threading
    sys.path.insert(0, %r)
    import moe_cache as mc
    mc.preload_lazy()
    def poll():
        while True:
            mc.http("http://127.0.0.1:9/health", timeout=0.2)
    for _ in range(4):
        threading.Thread(target=poll, daemon=True).start()
    print("main thread ends", flush=True)
""") % os.path.join(HERE, "bin")
rcs = []
for _ in range(5):
    r = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=60)
    rcs.append(r.returncode)
check(all(rc == 0 for rc in rcs), f"daemon threads calling http() while the process exits: it exits 0 every time ({rcs})")
sys.exit(1 if fails else 0)
# ==== end: lazy_import_exit_test ====
# ==== case: no_core_dump_test ====
#!/usr/bin/env python3
"""tests/no_core_dump.py: a test fake that kills itself with SIGSEGV or SIGABRT writes no core dump, so its death does not wait on the machine's
core handler (CI: a fake server's wait timed out after 10 s, quick 51834275696). Checks: with PRELUDE the fake is not dumpable and still dies with
-11 / -6; every self-kill with a core-dump signal in a test file has PRELUDE just before it, and no shell fake kills itself so.
   python3 tests/no_core_dump_test.py"""
import os, re, signal, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from no_core_dump import PRELUDE  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


if sys.platform.startswith("linux"):
    for sig in ("SIGSEGV", "SIGABRT"):
        src = PRELUDE + ("import ctypes, os, signal, sys\n"
                         "sys.stdout.write(str(ctypes.CDLL(None).prctl(3, 0, 0, 0, 0)) + '\\n'); sys.stdout.flush()     # PR_GET_DUMPABLE\n"
                         f"os.kill(os.getpid(), signal.{sig})\n")
        p = subprocess.run([sys.executable, "-c", src], capture_output=True, text=True, timeout=30)
        check(p.stdout.strip() == "0", f"{sig}: the fake is not dumpable (PR_GET_DUMPABLE {p.stdout.strip()!r})")
        check(p.returncode == -getattr(signal, sig), f"{sig}: it still dies of {sig} (rc {p.returncode})")
else:
    print("  skip the dumpable check (Linux only)")

# every self-kill with a core-dump signal in a test file has PRELUDE in the text just before it (the fake's own source); a self-kill by a
# variable or a number counts; a shell fake that kills itself so cannot carry PRELUDE, so it fails (write it in Python with PRELUDE)
PY_KILL = re.compile(r"os\.kill\(os\.getpid\(\), *(?! )(?!signal\.SIG(?:TERM|INT|KILL|HUP|USR1|USR2|ALRM|CHLD|CONT|STOP|PIPE)\b)[^)]+\)"
                     r"|os\.abort\(\)|signal\.raise_signal\(|faulthandler\._sig")
SH_KILL = re.compile(r"kill +-(?:SIG)?(?:SEGV|ABRT|BUS|ILL|FPE|QUIT|TRAP|SYS|XCPU|XFSZ|3|4|5|6|7|8|11) +\$\$")
NEAR = 1500
for name in sorted(os.listdir(HERE)):
    if not name.endswith((".py", ".sh")) or name == "no_core_dump.py":
        continue
    text = open(os.path.join(HERE, name), encoding="utf-8", errors="replace").read()
    for m in PY_KILL.finditer(text):
        line = text.count("\n", 0, m.start()) + 1
        check("PRELUDE" in text[max(0, m.start() - NEAR):m.start()], f"{name}:{line}: the self-killing fake starts with no_core_dump.PRELUDE")
    for m in SH_KILL.finditer(text):
        check(False, f"{name}:{text.count(chr(10), 0, m.start()) + 1}: a shell fake kills itself with a core-dump signal (write it in Python with PRELUDE)")

print(f"no core dump tests: {'%d FAILED' % len(fails) if fails else 'all passed'}")
sys.exit(1 if fails else 0)
# ==== end: no_core_dump_test ====
# ==== case: run_plain_child_test ====
#!/usr/bin/env python3
"""LAUNCHER-1234 row 15: run_plain_child (the `diffusion` child) is tied to the launcher: SIGTERM to the launcher reaches the child, SIGKILL of the launcher kills it (Linux)."""
import os, sys, subprocess, time, signal, importlib.util
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mc", os.path.join(here, "..", "bin", "moe_cache.py")); mc = importlib.util.module_from_spec(spec); spec.loader.exec_module(mc)
FAILS = []
def check(ok, msg):
    print(("  ok   " if ok else "  FAIL ") + msg); (None if ok else FAILS.append(msg))
check(mc.run_plain_child([sys.executable, "-c", "import sys; sys.exit(3)"], dict(os.environ)) == 3, "exit code passed through")
if sys.platform.startswith("linux"):
    drv = "import sys,os; sys.path.insert(0,%r); import importlib.util as u; s=u.spec_from_file_location('mc',%r); m=u.module_from_spec(s); s.loader.exec_module(m); print('CHILDPID', flush=True); m.run_plain_child(['sleep','60'], dict(os.environ))" % (here, os.path.join(here, "..", "bin", "moe_cache.py"))
    for sig, name in ((signal.SIGTERM, "SIGTERM"), (signal.SIGKILL, "SIGKILL")):
        l = subprocess.Popen([sys.executable, "-c", drv], stdout=subprocess.PIPE, text=True); l.stdout.readline(); time.sleep(0.7)
        kids = subprocess.run(["pgrep", "-P", str(l.pid)], capture_output=True, text=True).stdout.split()
        check(len(kids) == 1, f"{name}: the launcher has one child ({kids})")
        os.kill(l.pid, sig); l.wait(); time.sleep(1.0)
        alive = [k for k in kids if os.path.exists(f"/proc/{k}") and open(f"/proc/{k}/stat").read().split()[2] != "Z"]
        check(not alive, f"{name} to the launcher: the child is gone ({alive})")
        for k in alive: os.kill(int(k), 9)
print("run_plain_child test:", "FAIL" if FAILS else "PASS"); sys.exit(1 if FAILS else 0)
# ==== end: run_plain_child_test ====
# ==== case: watchdog_wiring_test ====
#!/usr/bin/env python3
"""UPSTREAM-659: the graph watchdog is wired into be_compute (outermost call arms and disarms through an RAII scope), the thread is detached (no join under the
Windows loader lock), and the two switches are documented. The behaviour itself: tests/watchdog_test.cpp (g++ -std=c++17 -Isrc tests/watchdog_test.cpp)."""
import os, re, subprocess, sys, tempfile
import atexit as _ae, shutil as _sh, tempfile as _tf
_mk, _made = _tf.mkdtemp, []
_tf.mkdtemp = lambda *a, **k: (_made.append(_mk(*a, **k)) or _made[-1])      # every temp folder this test makes is removed when it ends
_ae.register(lambda: [_sh.rmtree(d, ignore_errors=True) for d in _made])
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda *p: open(os.path.join(R, *p), encoding="utf-8").read()
c, h = rd("src", "mc_compute.inl"), rd("src", "mc_watchdog.h")
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
check("watch_scope_t ws(graph_watch());" in c and re.search(r"watch_scope_t ws\(graph_watch\(\)\);\s*st = be_compute_run\(backend, cg\);", c) is not None, "be_compute runs be_compute_run inside the watch scope")
check("~watch_scope_t() { g_watch_depth--; if (outer) { w.disarm(slot); } }" in c, "the scope disarms on any exit, exceptions included")
check(".detach()" in h and "start_detached" in c, "the watcher thread is detached (never joined at unload)")
check("MOE_CACHE_GRAPH_WATCHDOG_S" in c and "MOE_CACHE_GRAPH_WATCHDOG_ACTION" in c, "both switches are read")
d = rd("docs", "reference", "configuration.md") if os.path.isfile(os.path.join(R, "docs", "reference", "configuration.md")) else ""
check("NJAE_GRAPH_WATCHDOG_S" in d and "NJAE_GRAPH_WATCHDOG_ACTION" in d, "docs/reference/configuration.md documents both switches")
t = tempfile.mkdtemp(); exe = os.path.join(t, "wd")
r = subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I" + os.path.join(R, "src"), os.path.join(R, "tests", "watchdog_test.cpp"), "-o", exe, "-lpthread"], capture_output=True, text=True)
check(r.returncode == 0, "watchdog_test.cpp builds" + ((": " + r.stderr[:200]) if r.returncode else ""))
if r.returncode == 0:
    r2 = subprocess.run([exe], capture_output=True, text=True, timeout=60)
    check(r2.returncode == 0 and "watchdog: ok" in r2.stdout, "watchdog_test passes")
print(f"watchdog wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
# ==== end: watchdog_wiring_test ====
# ==== case: quality_gate_exit_crash_test ====
#!/usr/bin/env python3
"""tools/quality_gate.py: a llama-perplexity that crashes only at exit, after it printed all of its results, does not fail the gate
(the NVIDIA Linux driver 620.85 exit bug, PATCH-1336 P5); a crash before the last result line, or any other non-zero exit, still fails."""
import os, shutil, stat, sys, tempfile, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
import quality_gate as qg      # noqa: E402
from no_core_dump import PRELUDE  # noqa: E402  (fakes that kill themselves write no core dump: tests/no_core_dump.py)

fails = 0
def check(ok, what):
    global fails
    print(("  ok   " if ok else "  FAIL ") + what); fails += not ok

KL = "Mean    KLD:   0.006 ±   0.0005\nSame top p: 95.4 ± 0.7 %\n"
BASE = "0.55.774.435 I Final estimate: PPL = 11.0690 +/- 1.16270\n"
check(qg.exit_crash_after_results(-11, KL, True), "SIGSEGV after the KL statistics: results used")
check(qg.exit_crash_after_results(134, KL, True), "SIGABRT through a shell (134) after the KL statistics: results used")
check(qg.exit_crash_after_results(-6, BASE, False), "SIGABRT after a base run's final estimate: results used")
check(not qg.exit_crash_after_results(-11, "Mean    KLD:   0.006\n", True), "SIGSEGV before 'Same top p': still a failure")
check(not qg.exit_crash_after_results(-11, KL, False), "a base run needs its own final line: still a failure")
check(not qg.exit_crash_after_results(1, KL, True), "exit 1 (an ordinary error): still a failure")
check(not qg.exit_crash_after_results(-9, KL, True), "SIGKILL: still a failure")

# through run_ppl with a fake binary that prints the KL block and then kills itself with SIGSEGV
d = tempfile.mkdtemp(prefix="qg-exit-")
fake = os.path.join(d, "llama-perplexity")
for crash_first in (False, True):
    body = (PRELUDE + "import os, signal, sys\n" + ("os.kill(os.getpid(), signal.SIGSEGV)\n" if crash_first else "") +
            f"sys.stdout.write({KL!r}); sys.stdout.flush()\nos.kill(os.getpid(), signal.SIGSEGV)\n")
    open(fake, "w").write(f"#!{sys.executable}\n" + body)
    os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
    a = types.SimpleNamespace(perplexity=fake, model="m.gguf", text="t.txt", chunks=3, ngl="99", n_cpu_moe="999", common_args="")
    qg.EXIT_CRASHES.clear(); qg.EXIT_CRASH_ARMS.clear()
    log = os.path.join(d, "kl.log")
    try:
        out = qg.run_ppl(a, "base.kld", True, {}, [], log)
        got = "used" if "Same top p" in out and qg.EXIT_CRASHES == ["kl.log"] else "wrong"
    except SystemExit as e:
        got = f"exit {e.code}"
    want = "exit 2" if crash_first else "used"
    check(got == want, f"run_ppl, fake binary {'crashes before printing' if crash_first else 'prints, then crashes'}: {got} (want {want})")
# critic 94a80126 F3: crashes are counted per arm with a ceiling, and a candidate-only crash is not reported as the driver's
body = PRELUDE + f"import os, signal, sys\nsys.stdout.write({KL!r}); sys.stdout.flush()\nos.kill(os.getpid(), signal.SIGSEGV)\n"
open(fake, "w").write(f"#!{sys.executable}\n" + body); os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
qg.EXIT_CRASHES.clear(); qg.EXIT_CRASH_ARMS.clear(); qg.EXIT_CRASH_MAX = 1
qg.run_ppl(a, "base.kld", True, {}, [], os.path.join(d, "kl_candidate.log"))
check(qg.EXIT_CRASH_ARMS == {"candidate": 1}, f"the crash is counted for the candidate arm [{qg.EXIT_CRASH_ARMS}]")
check(qg.exit_crash_verdict(qg.EXIT_CRASH_ARMS).startswith("candidate only"), "candidate crashed, base and floor did not: the verdict says it cannot be told from a candidate bug")
try:
    qg.run_ppl(a, "base.kld", True, {}, [], os.path.join(d, "kl_candidate.log")); got = "used"
except SystemExit as e:
    got = f"exit {e.code}"
check(got == "exit 2", f"a second exit crash of the same arm passes the ceiling of 1: {got} (want exit 2)")
check(qg.exit_crash_verdict({"floor": 1}).startswith("seen in a non-candidate"), "a floor-arm crash alone: consistent with the driver's exit crash")
check(qg.exit_crash_verdict({"candidate": 1, "base": 1}).startswith("seen in a non-candidate"), "candidate and base crashed: consistent with the driver's exit crash")
check(qg.exit_crash_verdict({}) == "none", "no crash: none")
check(qg.exit_crash_arm("/x/kl_stock.log") == "base" and qg.exit_crash_arm("kl_plugin_base.log") == "base" and qg.exit_crash_arm("kl_floor.log") == "floor", "arm names from the log names")
shutil.rmtree(d, ignore_errors=True)
print("quality_gate exit-crash checks:", "all passed" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
# ==== end: quality_gate_exit_crash_test ====
# ==== case: cli_entry_test ====
#!/usr/bin/env python3
"""Tests for bytecode-cached CLI entry (bin/moe_cache_entry.py), never_list mtime cache, and hidden-tab monitor pause."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRY = os.path.join(HERE, "bin", "moe_cache_entry.py")
MAIN = os.path.join(HERE, "bin", "moe_cache.py")
sys.path.insert(0, os.path.join(HERE, "planner"))
import never_list  # noqa: E402


def check(cond, msg):
    if not cond:
        print("FAIL:", msg)
        sys.exit(1)
    print("  ok ", msg)


# 1. --version matches moe_cache.py identically
r_main = subprocess.run([sys.executable, MAIN, "--version"], capture_output=True, text=True, check=True)
r_entry = subprocess.run([sys.executable, ENTRY, "--version"], capture_output=True, text=True, check=True)
check(r_entry.stdout == r_main.stdout and r_entry.stdout.strip(), f"entry --version matches main ({r_entry.stdout.strip()})")

# 2. Signal exit code (-9 -> 137 on POSIX) preserved via exit_status()
if os.name != "nt":
    code = (
        f"import sys; sys.path.insert(0, {os.path.join(HERE, 'bin')!r}); "
        "import moe_cache; moe_cache.main = lambda: -9; "
        "sys.exit(moe_cache.exit_status(moe_cache.main()))"
    )
    r_sig = subprocess.run([sys.executable, "-c", code])
    check(r_sig.returncode == 137, f"negative signal exit -9 becomes 137 (got {r_sig.returncode})")
    # critic F12: run the entry file itself (not a copy of its last line), with the launcher's main() faked to report a signal death
    code = (
        f"import runpy, sys; sys.path.insert(0, {os.path.join(HERE, 'bin')!r}); "
        "import moe_cache; moe_cache.main = lambda: -9; "
        f"sys.argv = [{ENTRY!r}]; runpy.run_path({ENTRY!r}, run_name='__main__')"
    )
    r_sig = subprocess.run([sys.executable, "-c", code])
    check(r_sig.returncode == 137, f"bin/moe_cache_entry.py itself turns a signal death (-9) into 137 (got {r_sig.returncode})")
# 2b. an error exit and its message are the same through the entry file and moe_cache.py
r_main = subprocess.run([sys.executable, MAIN, "no-such-command"], capture_output=True, text=True)
r_entry = subprocess.run([sys.executable, ENTRY, "no-such-command"], capture_output=True, text=True)
check(r_main.returncode != 0 and r_entry.returncode == r_main.returncode and r_entry.stderr == r_main.stderr and r_entry.stdout == r_main.stdout,
      f"an unknown command exits the same way through the entry file (rc {r_entry.returncode} vs {r_main.returncode}, same output)")

# 3. never_list.rows() caches by (path, mtime_ns, size) and reloads on change
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "nl.json")
    open(p, "w", encoding="utf-8").write(json.dumps({"rows": [{"id": "R1", "kind": "flag", "name": "-ub", "value": "8192"}]}))
    r1 = never_list.rows(p)
    check(len(r1) == 1 and r1[0]["id"] == "R1", "never_list initial load")
    r2 = never_list.rows(p)
    check(r2 is r1, "never_list returns cached list on unchanged file")
    open(p, "w", encoding="utf-8").write(json.dumps({"rows": [
        {"id": "R1", "kind": "flag", "name": "-ub", "value": "8192"},
        {"id": "R2", "kind": "env", "name": "FOO", "value": "1"},
    ]}))
    r3 = never_list.rows(p)
    check(len(r3) == 2 and r3[1]["id"] == "R2", "never_list reloads when file changes")

# 4. ui/index.html pauses monitor polling on hidden tab and resumes on visibilitychange
ui_src = open(os.path.join(HERE, "ui", "index.html"), encoding="utf-8").read()
# critic F12: not just the two words somewhere in the page: monPoll's first statement returns while the tab is hidden, and the
# visibilitychange listener polls again when the tab shows (only for an open, unpaused monitor)
import re  # noqa: E402
m = re.search(r"function monPoll\([^)]*\)\s*\{\s*([^\n]*)", ui_src) or re.search(r"monPoll\s*=\s*(?:async\s*)?\([^)]*\)\s*=>\s*\{\s*([^\n]*)", ui_src)
check(m and "document.hidden" in m.group(1) and m.group(1).rstrip().endswith("return;"), "monPoll returns at once while the tab is hidden (its first line)")
check('document.addEventListener("visibilitychange", () => { if (!document.hidden && M.open && !M.paused) monPoll(); });' in ui_src,
      "a visible tab polls again, only for an open, unpaused monitor")

print("cli_entry_test: PASS")
# ==== end: cli_entry_test ====
