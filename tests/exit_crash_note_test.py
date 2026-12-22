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

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

tmp = tempfile.mkdtemp(); atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))
FAKE = os.path.join(tmp, "fake-server.py")
open(FAKE, "w").write("import os, signal, sys, time\nsig = getattr(signal, sys.argv[1])\nprof = sys.argv[2] if len(sys.argv) > 2 else ''\n"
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
print("\nexit crash note tests: " + ("all passed" if not fails else f"{len(fails)} FAILED"))
sys.exit(1 if fails else 0)
