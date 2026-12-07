#!/usr/bin/env python3
"""TOOLS-1419: what the launch stages work out lives in one declared object (bin/moe_cache_planstate.py), not as new names on the parsed options.
Checked in the source (no stage stores a name that is not an option) and by running plans.   python3 tests/plan_state_test.py"""
import ast, contextlib, io, os, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "bin"), os.path.join(HERE, "planner")]
import launch_plan_test as L  # noqa: E402
mc = L.mc

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

src = open(os.path.join(HERE, "bin", "moe_cache.py"), encoding="utf-8").read()
tree = ast.parse(src)
options = set()
for n in ast.walk(tree):
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument":
        names = [x.value for x in n.args if isinstance(x, ast.Constant)]
        longs = [x for x in names if x.startswith("--")]
        options.add(next((k.value.value for k in n.keywords if k.arg == "dest"), (longs or names or ["?"])[0].lstrip("-").replace("-", "_")))
NOT_PLAN = {"url_given"}          # the agent check command's own note, not part of a plan
stray = sorted({n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name)
                and n.value.id in ("a", "a2", "t") and n.attr not in options} - NOT_PLAN)
check(not stray, f"no launcher code stores a non-option on the options object ({len(stray)}: {', '.join(stray[:6])})")

try:
    from moe_cache_planstate import PlanState, plan_state
except ImportError:
    check(False, "bin/moe_cache_planstate.py exists")
    sys.exit(1)

fields = {k for k in vars(PlanState) if not k.startswith("__")}
check(not fields & options, f"no plan value shares its name with an option ({sorted(fields & options)})")
for f in ("moe_cache.py", "moe_cache_planfile.py"):
    t = ast.parse(open(os.path.join(HERE, "bin", f), encoding="utf-8").read())
    direct = sorted({n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute) and n.attr in fields and isinstance(n.value, ast.Name) and n.value.id in ("a", "a2", "t")}
                    | {n.args[1].value for n in ast.walk(t) if isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("getattr", "setattr", "hasattr") and len(n.args) > 1
                       and isinstance(n.args[1], ast.Constant) and n.args[1].value in fields and getattr(n.args[0], "id", "") in ("a", "a2", "t")})
    check(not direct, f"{f}: plan values are read through plan_state(a), not off the options ({direct[:6]})")

try:
    plan_state(type("A", (), {})()).no_such_value = 1
    check(False, "a name that is not declared is refused")
except AttributeError:
    check(True, "a name that is not declared is refused")
check(plan_state(None).plan_plugin is True and plan_state(None).loop_armed is False, "no options object: the declared defaults")

with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "synthetic-moe.gguf"); L.make_synthetic_model(model)
    for f in ("llama-server", "libggml-moe-cache.so"):
        open(os.path.join(tmp, f), "w").close()
    saved = (mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS)
    mc.CACHE_DIR = os.path.join(tmp, "cache"); mc.KEY_FILE = os.path.join(mc.CACHE_DIR, "api.key"); mc.WINDOWS = False
    mc.default_llama_server = lambda refresh=False: os.path.join(tmp, "llama-server")
    try:
        for opts in (["--ram", "12"], ["--ram", "12", "--long-prompt"], ["--ram", "32"], ["--ram", "12", "--fast"]):
            a, extra, argv = mc.parse_server([model, "--llama-server", os.path.join(tmp, "llama-server"), "--no-pin", "--plan-json", *opts])
            before = set(vars(a))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                mc.launch_plan(a, extra, argv, machine=L.FakeMachine(tmp), quiet=True)
            new = sorted(set(vars(a)) - before)
            check(new in ([], ["_plan_state"]), f"after a plan ({' '.join(opts)}) the options carry no new name but the plan state ({new[:6]})")
    finally:
        mc.CACHE_DIR, mc.KEY_FILE, mc.default_llama_server, mc.WINDOWS = saved
print("plan state test:", "PASS" if not fails else f"FAIL ({len(fails)})")
sys.exit(1 if fails else 0)
