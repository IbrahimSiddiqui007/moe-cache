#!/usr/bin/env python3
"""The launcher's opt-in plugin env stages (bin/mcinc_argenv.py). PROMPT-1362: the hybrid stage (prompt_offload_stage), opt-in through MOE_CACHE_PROMPT_OFFLOAD,
only on the fits-in-RAM plugin path. CACHE-1874: --cache-policy (cache_policy_stage), opt-in classlru with 8 classes for the plugin's RAM expert cache; the
default adds nothing; --stock and --exact ignore it with a line; your own MOE_CACHE_POLICY / MOE_CACHE_CLASSES win."""
import contextlib, io, os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bin")); sys.path.insert(0, os.path.join(HERE, "planner"))
import moe_cache as mc  # noqa: E402

fails = 0
def check(c, what):
    global fails
    if not c:
        fails += 1
        print("FAIL:", what)

A = lambda **kw: types.SimpleNamespace(**{"exact": False, "hybrid": False, "fast": None, "partial_offload": True, **kw})
for k in ("MOE_CACHE_PROMPT_OFFLOAD", "GGML_OP_OFFLOAD_MIN_BATCH"):
    os.environ.pop(k, None)

a = A(); env = mc.prompt_offload_stage(a, [], False)
check(a.prompt_offload is False and env == [], "unset: off, nothing added")

os.environ["MOE_CACHE_PROMPT_OFFLOAD"] = "1"
a = A(); env = mc.prompt_offload_stage(a, [("MOE_CACHE_SIZE_GIB", "auto")], False)
check(a.prompt_offload is True, "on for the fits-in-RAM plugin path")
check(("MOE_CACHE_PROMPT_OFFLOAD", "1") in env and ("GGML_OP_OFFLOAD_MIN_BATCH", str(mc.STOCK_OFFLOAD_MIN_BATCH)) in env, "env: the switch and stock's short-batch threshold")
check(("MOE_CACHE_SIZE_GIB", "auto") in env, "other env kept")

os.environ["GGML_OP_OFFLOAD_MIN_BATCH"] = "128"
a = A(); env = mc.prompt_offload_stage(a, [], False)
check(not any(k == "GGML_OP_OFFLOAD_MIN_BATCH" for k, _ in env), "your own GGML_OP_OFFLOAD_MIN_BATCH wins (not added)")
os.environ.pop("GGML_OP_OFFLOAD_MIN_BATCH")

for kw, stock, label in (({}, True, "stock"), ({"exact": True}, False, "--exact"), ({"partial_offload": False}, False, "not the fits-in-RAM path"),
                         ({"hybrid": True}, False, "--hybrid"), ({"fast": "kv"}, False, "--fast")):
    a = A(**kw); env = mc.prompt_offload_stage(a, [("MOE_CACHE_PROMPT_OFFLOAD", "1")], stock)
    check(a.prompt_offload is False and env == [("MOE_CACHE_PROMPT_OFFLOAD", "0")], f"{label}: off, and the server is told so (no inherited 1)")
a = A(); env = mc.prompt_offload_stage(a, [], False, "on")
check(a.prompt_offload is False, "GPU expert cache: off")
a = A(); env = mc.prompt_offload_stage(a, [("MOE_CACHE_PROMPT_OFFLOAD", "1")], False, "auto")
check(a.prompt_offload is False and env == [("MOE_CACHE_PROMPT_OFFLOAD", "0")], "--gpu-cache auto on the plugin path: off, and the server is told so")
a = A(partial_offload=False, always_plugin=True); env = mc.prompt_offload_stage(a, [], False)
check(a.prompt_offload is False, "--always-plugin on a fits-in-RAM model (not the partial-offload path): off")

os.environ["MOE_CACHE_PROMPT_OFFLOAD"] = "0"
a = A(); env = mc.prompt_offload_stage(a, [], False)
check(a.prompt_offload is False and env == [], "explicit 0: off")
os.environ.pop("MOE_CACHE_PROMPT_OFFLOAD")

# CACHE-1874: --cache-policy
def run(a, env, stock):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        pol = mc.cache_policy_stage(a, env, stock)
    return pol, out.getvalue()

AC = lambda **kw: types.SimpleNamespace(**{"exact": False, "cache_policy": None, **kw})
for k in ("MOE_CACHE_POLICY", "MOE_CACHE_CLASSES"):
    os.environ.pop(k, None)

for cp in (None, "lru"):
    env = [("MOE_CACHE_SIZE_GIB", "auto")]
    pol, text = run(AC(cache_policy=cp), env, False)
    check(pol == "lru" and env == [("MOE_CACHE_SIZE_GIB", "auto")] and text == "", f"--cache-policy {cp}: plain LRU, nothing added, nothing said")

env = [("MOE_CACHE_SIZE_GIB", "auto")]
pol, text = run(AC(cache_policy="classlru"), env, False)
check(pol == "classlru", "classlru: on")
check(("MOE_CACHE_POLICY", "classlru") in env and ("MOE_CACHE_CLASSES", "8") in env, "classlru: the plugin is told classlru with 8 classes")
check(("MOE_CACHE_SIZE_GIB", "auto") in env, "other env kept")
check(text.count("\n") == 1 and "RAM expert cache: classlru, 8 classes" in text and "residency only" in text and "replay forecast" in text, "one start line naming the policy, its gain labelled a forecast")

env = [("MOE_CACHE_POLICY", "lru")]
run(AC(cache_policy="classlru"), env, False)
check(env.count(("MOE_CACHE_POLICY", "classlru")) == 1 and ("MOE_CACHE_POLICY", "lru") not in env, "an earlier MOE_CACHE_POLICY entry is replaced, not doubled")

for kw, stock, label in (({}, True, "--stock"), ({"exact": True}, False, "--exact")):
    env = []
    pol, text = run(AC(cache_policy="classlru", **kw), env, stock)
    check(pol == "lru" and env == [] and "ignored" in text, f"{label}: ignored with a line, nothing added")

os.environ["MOE_CACHE_CLASSES"] = "4"
env = []
pol, text = run(AC(cache_policy="classlru"), env, False)
check(("MOE_CACHE_CLASSES", "4") in env and "your MOE_CACHE_CLASSES" in text, "your MOE_CACHE_CLASSES wins")
os.environ.pop("MOE_CACHE_CLASSES")

os.environ["MOE_CACHE_POLICY"] = "lru"
env = []
pol, text = run(AC(cache_policy="classlru"), env, False)
check(pol == "lru" and env == [] and "your MOE_CACHE_POLICY=lru wins" in text, "your MOE_CACHE_POLICY wins")
os.environ["MOE_CACHE_POLICY"] = "classlru"
env = []
pol, text = run(AC(cache_policy="classlru"), env, False)
check(pol == "classlru" and env == [] and "your MOE_CACHE_POLICY=classlru kept" in text and "ignored" not in text, "your own MOE_CACHE_POLICY=classlru: kept, not 'ignored'")
os.environ.pop("MOE_CACHE_POLICY")

# the flag is parsed, defaults to None (plain LRU), and has a help line; the stage is called on the launch path
src = {f: open(os.path.join(HERE, "bin", f)).read() for f in ("mcinc_planobj.py", "mcinc_launch_body.py")}
check('"--cache-policy", dest="cache_policy", choices=["lru", "classlru"], default=None' in src["mcinc_planobj.py"], "argparse: --cache-policy lru|classlru, default None")
check("--cache-policy lru|classlru" in src["mcinc_planobj.py"], "help line")
check("cache_policy_stage(a, env," in src["mcinc_launch_body.py"], "the launch path calls the stage")

print("prompt_offload_launcher_test:", "ok" if not fails else f"{fails} failure(s)")
sys.exit(1 if fails else 0)
