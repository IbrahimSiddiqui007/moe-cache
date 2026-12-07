#!/usr/bin/env python3
"""PROMPT-1362: the launcher's hybrid stage (bin/moe_cache.py prompt_offload_stage). Opt-in through MOE_CACHE_PROMPT_OFFLOAD; only on the fits-in-RAM plugin path."""
import os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402
from moe_cache_planstate import plan_state  # noqa: E402
from planfake import with_state  # noqa: E402

fails = 0
def check(c, what):
    global fails
    if not c:
        fails += 1
        print("FAIL:", what)

A = lambda **kw: with_state(types.SimpleNamespace(**{"exact": False, "hybrid": False, "fast": None, "partial_offload": True, **kw}))
for k in ("MOE_CACHE_PROMPT_OFFLOAD", "GGML_OP_OFFLOAD_MIN_BATCH"):
    os.environ.pop(k, None)

a = A(); env = mc.prompt_offload_stage(a, [], False)
check(plan_state(a).prompt_offload is False and env == [], "unset: off, nothing added")

os.environ["MOE_CACHE_PROMPT_OFFLOAD"] = "1"
a = A(); env = mc.prompt_offload_stage(a, [("MOE_CACHE_SIZE_GIB", "auto")], False)
check(plan_state(a).prompt_offload is True, "on for the fits-in-RAM plugin path")
check(("MOE_CACHE_PROMPT_OFFLOAD", "1") in env and ("GGML_OP_OFFLOAD_MIN_BATCH", str(mc.STOCK_OFFLOAD_MIN_BATCH)) in env, "env: the switch and stock's short-batch threshold")
check(("MOE_CACHE_SIZE_GIB", "auto") in env, "other env kept")

os.environ["GGML_OP_OFFLOAD_MIN_BATCH"] = "128"
a = A(); env = mc.prompt_offload_stage(a, [], False)
check(not any(k == "GGML_OP_OFFLOAD_MIN_BATCH" for k, _ in env), "your own GGML_OP_OFFLOAD_MIN_BATCH wins (not added)")
os.environ.pop("GGML_OP_OFFLOAD_MIN_BATCH")

for kw, stock, label in (({}, True, "stock"), ({"exact": True}, False, "--exact"), ({"partial_offload": False}, False, "not the fits-in-RAM path"),
                         ({"hybrid": True}, False, "--hybrid"), ({"fast": "kv"}, False, "--fast")):
    a = A(**kw); env = mc.prompt_offload_stage(a, [("MOE_CACHE_PROMPT_OFFLOAD", "1")], stock)
    check(plan_state(a).prompt_offload is False and env == [("MOE_CACHE_PROMPT_OFFLOAD", "0")], f"{label}: off, and the server is told so (no inherited 1)")
a = A(); env = mc.prompt_offload_stage(a, [], False, "on")
check(plan_state(a).prompt_offload is False, "GPU expert cache: off")
a = A(); env = mc.prompt_offload_stage(a, [("MOE_CACHE_PROMPT_OFFLOAD", "1")], False, "auto")
check(plan_state(a).prompt_offload is False and env == [("MOE_CACHE_PROMPT_OFFLOAD", "0")], "--gpu-cache auto on the plugin path: off, and the server is told so")
a = A(partial_offload=False, always_plugin=True); env = mc.prompt_offload_stage(a, [], False)
check(plan_state(a).prompt_offload is False, "--always-plugin on a fits-in-RAM model (not the partial-offload path): off")

os.environ["MOE_CACHE_PROMPT_OFFLOAD"] = "0"
a = A(); env = mc.prompt_offload_stage(a, [], False)
check(plan_state(a).prompt_offload is False and env == [], "explicit 0: off")
os.environ.pop("MOE_CACHE_PROMPT_OFFLOAD")

print("prompt_offload_launcher_test:", "ok" if not fails else f"{fails} failure(s)")
sys.exit(1 if fails else 0)
