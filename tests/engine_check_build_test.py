#!/usr/bin/env python3
"""LAUNCHER-1685 (v0.3.10.4; experimental figures since 12-28, b'): the engine check counts the CPU expert layers the plugin's plan really keeps.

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
            # experimental: --stock takes the measured stock row of the 35B shape (LAUNCHER-1323: 845 MiB at 64k -ub 2048, not the Flash-Next 1750), so stock keeps 5 here
            check(cmd and cmd_s and cmd[-1] == 8 and cmd_s[-1] == 5 and cmd[-1] >= cmd_s[-1],
                  f"build 12969: the PC case: the plugin keeps 8 CPU layers, at least the same-build stock plan's 5 (LAUNCHER-1323 stock row) ({cmd} vs stock {cmd_s})")
            check("nearly fits the GPU: the plugin's own plan keeps" not in out,
                  "build 12969: 8 vs 8 is the usual plugin rule, not the nearly-fits line")

    # LAUNCHER-1685 guard (main 12-24): the plugin only where its plan keeps AT LEAST plain llama.cpp's CPU layers (the measured 13.59 case, 8 vs 8); where it would keep
    # fewer (14.0: 6 vs 7, 15.0: 2 vs 3; n1224night6_v15 decode 48.8 vs 82.1) v0.3.10.3's choice stays: plain llama-server, said in one line. An unknown build is unchanged.
    def plan_v(build, vram, opts):
        old = lpt.mc.ls_build_cached
        lpt.mc.ls_build_cached = lambda ls: build
        try:
            r = lpt.run_case("win", ["--ctx", "65536", "--vram", vram] + opts, [], model, tmp)
        finally:
            lpt.mc.ls_build_cached = old
        out = r["stdout"] + "\n" + r["stderr"]
        return r["rc"], out, [int(x) for x in re.findall(r"--n-cpu-moe (\d+)", out)], "GGML_BACKEND_PATH" in out
    # critic b19cd991 F1: v0.3.10.4's guard line does not exist on experimental; the line that would mean "plain llama-server runs it" here is the old nearly-fits rule's
    GUARD = "more than its expert executor can make up"
    # critic 0bba5472 G1: at 11.2 / 12.2 / 13.0 the plugin keeps fewer layers but v0.3.10.3 ran the plugin (its build-less check): that choice stays
    # experimental (LAUNCHER-1685 b', main 12-28): the plugin runs at every --vram (LAUNCHER-1646 floor, owner 12-23: no default to plain llama.cpp); the guard's intent is kept as
    # a check: on a known build the plugin never keeps fewer CPU layers than the same-build --stock plan (below; critic b19cd991 F2: against the measured --stock row, 14/5/0;
    # the engine check's own formula stock gives 7 at 14.0 and 3 at 15.0, which the plugin is below; a count check only: it cannot see a spill, n1229vram1685 measures it). 14.0 -> 6 and 15.0 -> 2: the floor's placement (LAUNCHER-1646/1728).
    # USER RISK (row LAUNCHER-1685): plugin@2 at --vram 15.0 is the plan that spilled in n1224v15sp (decode 48.7, shared GPU peak 1591 MiB); a PC item checks it before the tag.
    for vram, want_plugin, want_n in (("11.2", True, 17), ("12.2", True, 13), ("13.0", True, 10), ("13.59", True, 8), ("14.0", True, 6), ("15.0", True, 2)):
        rc, out, cmd, plug = plan_v(12969, vram, [])
        check(rc == 0 and plug == want_plugin and cmd and cmd[-1] == want_n,
              f"build 12969 --vram {vram}: {'the plugin' if want_plugin else 'plain llama-server'} at --n-cpu-moe {want_n} (got plugin={plug}, {cmd})")
        check((GUARD in out) == (not want_plugin), f"build 12969 --vram {vram}: the old-rule plain llama-server line {'printed' if not want_plugin else 'not printed'}")
        rc_s, out_s, cmd_s, plug_s = plan_v(12969, vram, ["--stock"])
        check(cmd and cmd_s and not plug_s and cmd[-1] >= cmd_s[-1],
              f"build 12969 --vram {vram}: the guard's intent: the plugin keeps at least the same-build stock plan's CPU layers ({cmd} vs stock {cmd_s})")
        if vram in ("14.0", "15.0"):
            rc_p, out_p, cmd_p, plug_p = plan_v(12969, vram, ["--always-plugin"])
            check(rc_p == 0 and plug_p and GUARD not in out_p, f"build 12969 --vram {vram}: --always-plugin runs the plugin, no old-rule plain llama-server line")
    # --stock on experimental: 14 / 5 / 0 (LAUNCHER-1323: the measured stock row of the 35B shape; v0.3.10.3 had 18 / 8 / 3 from the Flash-Next table); --exact as v0.3.10.3
    # (--exact keeps the old table: plugin 17, stock 8, stock 3)
    for vram, opts, want_plugin, want_n in (("11.2", ["--stock"], False, 14), ("13.59", ["--stock"], False, 5), ("15.0", ["--stock"], False, 0),
                                            ("11.2", ["--exact"], True, 17), ("13.59", ["--exact"], False, 8), ("15.0", ["--exact"], False, 3)):
        rc, out, cmd, plug = plan_v(12969, vram, opts)
        check(rc == 0 and plug == want_plugin and cmd and cmd[-1] == want_n,
              f"build 12969 --vram {vram} {opts[0]}: {'plugin' if want_plugin else 'stock'} {want_n} (got plugin={plug}, {cmd})")
    # build unknown: the formula on both sides (no shape row); 15.0 -> plugin 6 on experimental (LAUNCHER-1646 floor: the plugin is not given up; v0.3.10.3 ran stock 3)
    for vram, want_plugin, want_n in (("14.0", True, 10), ("15.0", True, 6)):
        rc, out, cmd, plug = plan_v(None, vram, [])
        check(rc == 0 and plug == want_plugin and cmd and cmd[-1] == want_n and GUARD not in out,
              f"build unknown --vram {vram}: {'plugin' if want_plugin else 'stock'} {want_n} (got plugin={plug}, {cmd})")

print(f"engine check build test: {'FAIL (' + str(len(fails)) + ')' if fails else 'PASS'}")
sys.exit(1 if fails else 0)
