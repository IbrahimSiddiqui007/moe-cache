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
# LAUNCHER-1935: a typed --device card is the card whose room is measured (pick_gpu_full), not the largest discrete one
TWO = "Available devices:\n  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15000 MiB free)\n  Vulkan1: AMD Radeon RX 7600 (8176 MiB, 7900 MiB free)\n"
_env = os.environ.pop("LLAMA_ARG_DEVICE", None)
check(mc.typed_device(["--device", "Vulkan1"]) == "Vulkan1" and mc.typed_device(["-dev", "Vulkan1"]) == "Vulkan1" and mc.typed_device(["--device=Vulkan1"]) == "Vulkan1", "typed_device: the three forms")
check(mc.typed_device(["--device", "Vulkan0,Vulkan1"]) is None and mc.typed_device(["--device", "none"]) is None and mc.typed_device([]) is None, "typed_device: a list, none or nothing is not one card")
os.environ["LLAMA_ARG_DEVICE"] = "Vulkan1"
check(mc.typed_device([]) == "Vulkan1" and mc.typed_device(["--device", "Vulkan0"]) == "Vulkan0", "typed_device: LLAMA_ARG_DEVICE, and the flag wins over it")
os.environ.pop("LLAMA_ARG_DEVICE")
if _env is not None:
    os.environ["LLAMA_ARG_DEVICE"] = _env
mc.USER_DEVICE[0] = None
check(mc.pick_gpu_full(TWO)[0] == "Vulkan0", "no typed card: the largest discrete card, as before")
check(mc.pick_gpu_full(TWO, want="Vulkan1") == ("Vulkan1", "AMD Radeon RX 7600", 7900, 8176), "a typed second card: that card and its own figures")
check(mc.pick_gpu_full(TWO, want="vulkan1")[0] == "Vulkan1", "the name is matched without case")
check(mc.pick_gpu_full(TWO, want="Vulkan5")[0] == "Vulkan0", "a typed card the list does not have: as before")
check(mc.pick_gpu_full(PC, want="Vulkan0")[0] == "Vulkan1", "a typed integrated card: not its shared-RAM figure; the discrete card, as before (the warning above names both)")
mc.USER_DEVICE[0] = "Vulkan1"
check(mc.pick_gpu_full(TWO)[0] == "Vulkan1", "the stage's remembered card is used by later re-reads (after a failed load)")
check(mc.pick_gpu_full(TWO, want="")[0] == "Vulkan0", "want='' (outside a plan): no typed card, even with a remembered one (critic-2 N2)")
mc.USER_DEVICE[0] = None
print("\nuser_device_igpu_test:", "FAIL" if fails else "PASS", f"({len(fails)} failed)")
sys.exit(1 if fails else 0)
