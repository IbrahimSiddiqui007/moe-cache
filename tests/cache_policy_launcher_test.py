#!/usr/bin/env python3
"""CACHE-1874: the launcher's --cache-policy stage (bin/mcinc_argenv.py cache_policy_stage). Opt-in classlru with 8 classes for the plugin's RAM
expert cache; the default adds nothing; --stock and --exact ignore it with a line; your own MOE_CACHE_POLICY / MOE_CACHE_CLASSES win."""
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

def run(a, env, stock):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        pol = mc.cache_policy_stage(a, env, stock)
    return pol, out.getvalue()

A = lambda **kw: types.SimpleNamespace(**{"exact": False, "cache_policy": None, **kw})
for k in ("MOE_CACHE_POLICY", "MOE_CACHE_CLASSES"):
    os.environ.pop(k, None)

for cp in (None, "lru"):
    env = [("MOE_CACHE_SIZE_GIB", "auto")]
    pol, text = run(A(cache_policy=cp), env, False)
    check(pol == "lru" and env == [("MOE_CACHE_SIZE_GIB", "auto")] and text == "", f"--cache-policy {cp}: plain LRU, nothing added, nothing said")

env = [("MOE_CACHE_SIZE_GIB", "auto")]
pol, text = run(A(cache_policy="classlru"), env, False)
check(pol == "classlru", "classlru: on")
check(("MOE_CACHE_POLICY", "classlru") in env and ("MOE_CACHE_CLASSES", "8") in env, "classlru: the plugin is told classlru with 8 classes")
check(("MOE_CACHE_SIZE_GIB", "auto") in env, "other env kept")
check(text.count("\n") == 1 and "RAM expert cache: classlru, 8 classes" in text and "output unchanged" in text, "one start line naming the policy")

env = [("MOE_CACHE_POLICY", "lru")]
run(A(cache_policy="classlru"), env, False)
check(env.count(("MOE_CACHE_POLICY", "classlru")) == 1 and ("MOE_CACHE_POLICY", "lru") not in env, "an earlier MOE_CACHE_POLICY entry is replaced, not doubled")

for kw, stock, label in (({}, True, "--stock"), ({"exact": True}, False, "--exact")):
    env = []
    pol, text = run(A(cache_policy="classlru", **kw), env, stock)
    check(pol == "lru" and env == [] and "ignored" in text, f"{label}: ignored with a line, nothing added")

os.environ["MOE_CACHE_CLASSES"] = "4"
env = []
pol, text = run(A(cache_policy="classlru"), env, False)
check(("MOE_CACHE_CLASSES", "4") in env and "your MOE_CACHE_CLASSES" in text, "your MOE_CACHE_CLASSES wins")
os.environ.pop("MOE_CACHE_CLASSES")

os.environ["MOE_CACHE_POLICY"] = "lru"
env = []
pol, text = run(A(cache_policy="classlru"), env, False)
check(pol == "lru" and env == [] and "your MOE_CACHE_POLICY=lru wins" in text, "your MOE_CACHE_POLICY wins")
os.environ.pop("MOE_CACHE_POLICY")

# the flag is parsed, defaults to None (plain LRU), and has a help line; the stage is called on the launch path
src = {f: open(os.path.join(HERE, "bin", f)).read() for f in ("mcinc_planobj.py", "mcinc_launch_body.py")}
check('"--cache-policy", dest="cache_policy", choices=["lru", "classlru"], default=None' in src["mcinc_planobj.py"], "argparse: --cache-policy lru|classlru, default None")
check("--cache-policy lru|classlru" in src["mcinc_planobj.py"], "help line")
check("cache_policy_stage(a, env," in src["mcinc_launch_body.py"], "the launch path calls the stage")

print("cache_policy_launcher_test:", "ok" if not fails else f"{fails} failure(s)")
sys.exit(1 if fails else 0)
