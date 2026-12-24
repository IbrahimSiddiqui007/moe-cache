#!/usr/bin/env python3
"""LAUNCHER-1685 (v0.3.10.4): the engine check counts the CPU expert layers the plugin's plan really keeps.

The PC case (chain32 n1224rel03104pin, RX 9070 XT, Qwen3.6-35B-A3B UD-IQ3_XXS, 64k, --vram 13.59, llama.cpp b12969): the
check planned the plugin without llama-server's build (LAUNCHER-1382's shape-keyed compute buffer), printed "the plugin's
own plan keeps 11 ... against plain llama.cpp's 8", and the plan then ran --n-cpu-moe 8. Here: the test's "win" machine
profile, the 35B header twin, --vram 13.59, llama-server answering build 12969: every line that names the plugin's CPU
layers must name the layers of the command it prints. And with no build known, the old behaviour stays (the check and
the plan both use the formula).
"""
import os, re, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "tests"), os.path.join(HERE, "bin")]
import launch_plan_test as lpt
from twin35b import make_twin

fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def plan(model, tmp, build, opts):
    old = lpt.mc.ls_build_cached
    lpt.mc.ls_build_cached = lambda ls: build
    try:
        r = lpt.run_case("win", ["--ctx", "65536", "--vram", "13.59"] + opts, [], model, tmp)
    finally:
        lpt.mc.ls_build_cached = old
    out = r["stdout"] + "\n" + r["stderr"]
    cmd = [int(x) for x in re.findall(r"--n-cpu-moe (\d+)", out)]
    said = [int(x) for x in re.findall(r"the plugin's own plan keeps (\d+) expert layers", out)]
    said += [int(x) for x in re.findall(r"the plugin would keep (\d+)", out)]
    return r["rc"], out, cmd, said


with tempfile.TemporaryDirectory() as tmp:
    model = os.path.join(tmp, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
    make_twin(model)
    for build in (12969, None):
        rc, out, cmd, said = plan(model, tmp, build, [])
        check(rc == 0 and len(cmd) == 1, f"build {build}: one --n-cpu-moe in the printed command ({cmd})")
        check(all(s == cmd[-1] for s in said) if cmd else False,
              f"build {build}: a line naming the plugin's CPU layers names the command's ({said} vs {cmd})")
        check("engine: the plugin" in out, f"build {build}: the plugin runs (the model nearly fits; its plan is within 7/4 or under the usual rule)")
        rc_s, out_s, cmd_s, _ = plan(model, tmp, build, ["--stock"])
        rc_p, out_p, cmd_p, _ = plan(model, tmp, build, ["--always-plugin"])
        check(cmd and cmd_p and cmd[-1] == cmd_p[-1], f"build {build}: the default plugin plan is --always-plugin's ({cmd} vs {cmd_p})")
        if build == 12969:
            check(cmd and cmd_s and cmd[-1] == cmd_s[-1] == 8,
                  f"build 12969: the PC case: the plugin keeps plain llama.cpp's 8 CPU layers ({cmd} vs stock {cmd_s})")
            check("nearly fits the GPU: the plugin's own plan keeps" not in out,
                  "build 12969: 8 vs 8 is the usual plugin rule, not the nearly-fits line")

print(f"engine check build test: {'FAIL (' + str(len(fails)) + ')' if fails else 'PASS'}")
sys.exit(1 if fails else 0)
