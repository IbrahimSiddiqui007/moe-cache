#!/usr/bin/env python3
"""LAUNCHER-1477 (owner box 12-19): Qwen3.6-35B-A3B on the plugin with a partial offload, a Vulkan GPU, 64k to 128k: -ub 4096 by default (the measured arm was a typed --ub 4096).
Fake machines and a synthetic header as tests/launch_plan_test.py; the 35B shape check is stubbed (the synthetic header has no key_length etc.). No model, no GPU.
   python3 tests/ub4096_35b_default_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "planner"))
import launch_plan_test as lp  # noqa: E402
mc = lp.mc

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def cmd(r):
    return next((l for l in (r["stdout"] + r["stderr"]).split("\n") if " -m " in l and "llama-server" in l), "")
def ub(r):
    return cmd(r).split(" -ub ")[1].split()[0] if " -ub " in cmd(r) else None
def text(r):
    return r["stdout"] + r["stderr"]

real = mc.gguf_plan_qwen35b
with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "q.gguf"); lp.make_synthetic_model(m)
    try:
        mc.gguf_plan_qwen35b = lambda p: True
        base = ["--ram", "24"]
        d64 = lp.run_case("win", base + ["--ctx", "65536"], [], m, t)
        typed = lp.run_case("win", base + ["--ctx", "65536", "--ub", "4096"], [], m, t)
        check(ub(d64) == "4096" and " -b 4096" in cmd(d64), f"35B shape, 64k, Vulkan, plugin: -ub 4096 -b 4096 ({ub(d64)})")
        check(cmd(d64) == cmd(typed), "the default is the same command as a typed --ub 4096 (what the PC test measured)")
        check("MOE_CACHE_GPU_MIN_TOKENS" not in text(d64), "no plugin 64-token threshold added below 128k (it was not in the measured arm)")
        check("default for Qwen3.6-35B-A3B" in text(d64) and "forecast n=2" in text(d64) and "quality not measured" in text(d64), "the plan line names the rule, its source and that it is a forecast")
        for ctx, why in (("32768", "32k was never measured"), ("262144", "256k went over the RAM budget")):
            r = lp.run_case("win", base + ["--ctx", ctx], [], m, t)
            check(ub(r) != "4096" and "default for Qwen3.6-35B-A3B" not in text(r), f"{ctx}: not applied ({why})")
        for opts, why in ((["--no-long-prompt"], "--no-long-prompt"), (["--exact"], "--exact"), (["--ub", "1024"], "your own --ub"), (["--stock"], "--stock"), (["--mtp"], "MTP on (the draft is measured to -ub 2048)")):
            r = lp.run_case("win", base + ["--ctx", "65536"] + opts, [], m, t)
            check("default for Qwen3.6-35B-A3B" not in text(r) and (ub(r) != "4096" or opts == ["--ub", "1024"] and ub(r) == "1024"), f"{why}: the default is not taken ({ub(r)})")
        # L2 (Opus critic #2): the -ub actually chosen with the q8_0 KV cache of --fast / --fast=kv / --approx on the 35B shape is 2048, not 4096
        for opts in (["--fast=kv"], ["--fast"], ["--approx", "safe"]):
            r = lp.run_case("win", base + ["--ctx", "65536"] + opts, [], m, t)
            check(ub(r) in ("2048", None) and ub(r) != "4096", f"{' '.join(opts)} on the 35B shape: the -ub in the command is {ub(r)}, not 4096 (q8_0 + 4096 read prompts 42 % slower)")
        # M1 (Opus critic #2): the planned-RAM check: the server's memory budget must hold the measured peak plus margin
        r24 = lp.run_case("win", base + ["--ctx", "65536"], [], m, t)
        check(ub(r24) == "4096", f"--ram 24 at 64k: the RAM budget holds the measured peak plus margin: taken ({ub(r24)})")
        _real_ram = mc.LP35_RAM_MIB
        try:
            mc.LP35_RAM_MIB = 40 * 1024          # a budget that cannot hold it (the synthetic plan keeps the rule's other conditions true)
            rno = lp.run_case("win", base + ["--ctx", "65536"], [], m, t)
        finally:
            mc.LP35_RAM_MIB = _real_ram
        check(ub(rno) == "2048" and "not taken" in text(rno) and "may use" in text(rno) and "default for Qwen3.6-35B-A3B" not in text(rno), f"RAM budget too small: -ub 2048 and the line says why ({ub(rno)})")
        for opts, why in ((["--fast=kv"], "--fast=kv"), (["--fast"], "--fast"), (["--approx", "safe"], "--approx safe"), (["--", "-ctk", "q8_0", "-ctv", "q8_0"], "your own q8_0 KV type")):
            r = lp.run_case("win", base + ["--ctx", "65536"] + opts, [], m, t)
            check("default for Qwen3.6-35B-A3B" not in text(r), f"{why}: the 35B -ub 4096 rule is not taken (it was measured with the f16 KV cache; q8_0 + -ub 4096 read prompts 42 % slower) (Opus critic of 8d355ee9)")
        lin = lp.run_case("linux", base + ["--ctx", "65536"], [], m, t)
        check("default for Qwen3.6-35B-A3B" not in text(lin), "a CUDA machine: not applied (measured on Vulkan only, R19)")
        mc.gguf_plan_qwen35b = lambda p: False
        other = lp.run_case("win", base + ["--ctx", "65536"], [], m, t)
        check(ub(other) == "2048" and "default for Qwen3.6-35B-A3B" not in text(other), f"another model: unchanged ({ub(other)})")
        check("measured only for Qwen3.6-35B-A3B" in text(other), "the 'off for a model that fits in RAM' line names where it is on")
    finally:
        mc.gguf_plan_qwen35b = real
print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)
