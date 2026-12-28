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
        check(out.count(DRV) == 1 and "answers were not affected" in out and "not in moe-cache or llama.cpp" in out and "620.85.02" in out and "exited after it was ready" not in out and "was stopped" not in out,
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
