#!/usr/bin/env python3
"""LAUNCHER-1679 (n1224kvonly, PC 12-24): a --device of yours that names the integrated GPU while a discrete card is listed is said, with both cards named.
On the PC a pin copied from an earlier command of ours (--device Vulkan0, which meant the RX 9070 XT only behind the hand-over's visible-devices filter) ran on the iGPU:
13 GB private RAM, and the RAM guard stopped every run."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import launch_plan_test as lp
import moe_cache as mc

fails = []
def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)

PC = "Available devices:\n  Vulkan0: AMD Radeon(TM) Graphics (24576 MiB, 24000 MiB free)\n  Vulkan1: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n"
n = mc.user_device_igpu_note(["--device", "Vulkan0"], PC)
check(bool(n) and "WARNING" in n and "Vulkan0 (AMD Radeon(TM) Graphics)" in n and "Vulkan1 (AMD Radeon RX 9070 XT)" in n and "name Vulkan1" in n,
      "the PC's raw order: --device Vulkan0 is the iGPU, the line names both cards")
check(mc.user_device_igpu_note(["--device=Vulkan0"], PC) is not None, "--device=Vulkan0 form")
check(mc.user_device_igpu_note(["-dev", "Vulkan0"], PC) is not None, "-dev form")
check(mc.user_device_igpu_note(["--device", "Vulkan1"], PC) is None, "the discrete card: no line")
check(mc.user_device_igpu_note([], PC) is None, "no --device: no line (the launcher picks)")
check(mc.user_device_igpu_note(["--device", "Vulkan0"], "Available devices:\n  Vulkan0: AMD Radeon(TM) Graphics (24576 MiB, 24000 MiB free)\n") is None,
      "an iGPU-only machine: no line")
check(mc.user_device_igpu_note(["--device", "Vulkan0,Vulkan1"], PC) is not None, "a list that includes the iGPU")

# through the real launch path (the fake Windows machine lists the iGPU as Vulkan1)
tmp = tempfile.mkdtemp()
m = os.path.join(tmp, "synthetic-moe.gguf"); lp.make_synthetic_model(m)
r = lp.run_case("win", ["--ctx", "8192"], ["--device", "Vulkan1"], m, tmp)
out = r["stdout"] + r["stderr"]
check("WARNING: your --device Vulkan1 names Vulkan1 (AMD Radeon(TM) Graphics)" in out, "launch path: the warning is printed for the iGPU")
r = lp.run_case("win", ["--ctx", "8192"], ["--device", "Vulkan0"], m, tmp)
check("WARNING: your --device" not in r["stdout"] + r["stderr"], "launch path: the discrete card gives no warning")
print("\nuser_device_igpu_test:", "FAIL" if fails else "PASS", f"({len(fails)} failed)")
sys.exit(1 if fails else 0)
