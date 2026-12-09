#!/usr/bin/env python3
"""LAUNCHER-1433: an MTP plan at or below a recorded out-of-memory --n-cpu-moe takes one layer more (mtp_served_edge_stage). Model-free.
   python3 tests/mtp_served_edge_test.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc  # noqa: E402

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

said = []
mc.say = lambda s, err=False: said.append(s)
edge = [40]
mc.known_failed_edge = lambda a, machine, ls, model, ctx, cmd, engine: edge[0]
sys.path.insert(0, os.path.join(ROOT, "planner"))
import gguf_plan  # noqa: E402
heads = [0]
gguf_plan.mtp_layers = lambda model: (heads[0], heads[0])
mc.planner_path = lambda: None
MTP = ["llama-server", "-m", "x.gguf", "--n-cpu-moe", "40", "--spec-type", "draft-mtp"]
st = lambda cmd, user=(), n=40, layers=41: mc.mtp_served_edge_stage(None, list(cmd), str(n), list(user), None, "ls", "x.gguf", 32768, "plugin", layers)
cmd, n = st(MTP)
check(n == "41" and mc.arg_after(cmd, "--n-cpu-moe") == "41" and "ran out of GPU memory here at 40" in said[-1], f"failed at 40, plan 40 -> 41 and says why [{n} {said[-1:]}]")
cmd, n = st(MTP[:4] + ["38"] + MTP[5:], n=38)
check(n == "41", f"plan below the failed value also goes to failed + 1 [{n}]")
cmd, n = st(MTP[:4] + ["41"] + MTP[5:], n=41)
check(n == "41" and mc.arg_after(cmd, "--n-cpu-moe") == "41", "plan above the failed value: unchanged")
cmd, n = st(MTP, user=["--n-cpu-moe", "40"])
check(n == "40", "the user's own --n-cpu-moe is left as given")
cmd, n = st([x for x in MTP if x not in ("--spec-type", "draft-mtp")])
check(n == "40", "no MTP: unchanged")
edge[0] = None
cmd, n = st(MTP)
check(n == "40", "nothing recorded: unchanged")
edge[0] = 41
cmd, n = st(MTP, layers=41)
check(n == "41", f"failed at 41 of 41 layers, plan 40 -> 41 (capped at the layer count) [{n}]")
cmd, n = st(MTP[:4] + ["41"] + MTP[5:], n=41, layers=41)
check(n == "41", f"already every layer on the CPU: unchanged [{n}]")
edge[0] = 40
cmd, n = st(MTP, user=["--n-cpu-moe=40"])
check(n == "40", "the user's --n-cpu-moe=N form is left as given too")
# the real line from the laptop run (handover drafting-1 files/abba/r1/mtp_2.server.log)
REAL = b"1.05.072.851 E ggml_vulkan: graph compute failed (vk::Device::allocateMemory: ErrorOutOfDeviceMemory); returning status -1\n"
check(mc.served_oom_line(REAL) and mc.served_oom_line(REAL.decode()), "served_oom_line: the real Vulkan line (bytes and text)")
check(not mc.served_oom_line(b"ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory\n") and not mc.served_oom_line(b"graph compute failed: aborted\n"),
      "served_oom_line: neither half alone")
# a 40-layer model with its MTP block inside (Qwen4): the block counts, so 40 -> 41 is allowed (the laptop dry run stayed at 40 before this)
heads[0] = 1
edge[0] = 40
cmd, n = st(MTP, layers=40)
check(n == "41", f"40 expert layers + 1 MTP block: failed at 40 -> 41 [{n}]")
cmd, n = st(MTP + ["-md", "head.gguf"], layers=40)
check(n == "40", f"a separate head file adds no block to the model: capped at 40 [{n}]")
heads[0] = 0
print("FAILED: " + "; ".join(fails) if fails else "mtp_served_edge_test: all passed")
sys.exit(1 if fails else 0)
