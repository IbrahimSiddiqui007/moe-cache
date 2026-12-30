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
        base = ["--ram", "24", "--no-floor"]          # LAUNCHER-1646: the rule itself; with the floor it holds only while -ub 4096 keeps llama.cpp's GPU layers within its measured cost (tests/floor_test.py)
        d64 = lp.run_case("win", base + ["--ctx", "65536"], [], m, t)
        typed = lp.run_case("win", base + ["--ctx", "65536", "--ub", "4096"], [], m, t)
        check(ub(d64) == "4096" and " -b 4096" in cmd(d64), f"35B shape, 64k, Vulkan, plugin: -ub 4096 -b 4096 ({ub(d64)})")
        check(cmd(d64) == cmd(typed), "the default is the same command as a typed --ub 4096 (what the PC test measured)")
        check("MOE_CACHE_GPU_MIN_TOKENS" not in text(d64) and "NJAE_GPU_MIN_TOKENS" not in text(d64), "no plugin 64-token threshold added below 128k (it was not in the measured arm)")
        check("default for Qwen3.6-35B-A3B" in text(d64) and "forecast n=2" in text(d64) and "quality not measured" in text(d64), "the plan line names the rule, its source and that it is a forecast")
        for ctx, why in (("32768", "32k was never measured"), ("262144", "256k went over the RAM budget")):
            r = lp.run_case("win", base + ["--ctx", ctx], [], m, t)
            check(ub(r) != "4096" and "default for Qwen3.6-35B-A3B" not in text(r), f"{ctx}: not applied ({why})")
        for opts, why in ((["--no-long-prompt"], "--no-long-prompt"), (["--exact"], "--exact"), (["--ub", "1024"], "your own --ub"), (["--stock"], "--stock"), (["--mtp"], "MTP on (the draft is measured to -ub 2048)")):
            r = lp.run_case("win", base + ["--ctx", "65536"] + opts, [], m, t)
            check("default for Qwen3.6-35B-A3B" not in text(r) and (ub(r) != "4096" or opts == ["--ub", "1024"] and ub(r) == "1024"), f"{why}: the default is not taken ({ub(r)})")
        # L2 (Opus critic #2): the -ub actually chosen with the q8_0 KV cache of --fast / --fast=kv / --approx on the 35B shape is 2048, not 4096
        for opts in (["--fast=kv"], ["--fast"]):          # (--approx safe is its own mode: it sets the long-prompt mode explicitly, a.lp_explicit, so the rule does not touch it)
            r = lp.run_case("win", base + ["--ctx", "65536"] + opts, [], m, t)
            check(ub(r) in ("2048", None) and ub(r) != "4096", f"{' '.join(opts)} on the 35B shape: the -ub in the command is {ub(r)}, not 4096 (q8_0 + 4096 read prompts 42 % slower)")
        # H1 (Opus critic #4): --approx safe on a file whose name the gate knows (Qwen3.6-35B-A3B) must not run -ub 4096 with q8_0 KV, whatever --ram says; --long-prompt typed still asks for it
        mq = os.path.join(t, "Qwen3.6-35B-A3B-test.gguf"); lp.make_synthetic_model(mq)
        for ram_ in ("24", "12"):
            ra = lp.run_case("win", ["--ram", ram_, "--ctx", "65536", "--approx", "safe"], [], mq, t)
            check("q8_0" in cmd(ra) and ub(ra) != "4096", f"H1: --approx safe on a Qwen3.6-35B-A3B-named file, --ram {ram_}: -ub {ub(ra)} with the q8_0 KV cache (not 4096)")
        rl = lp.run_case("win", ["--ram", "24", "--ctx", "65536", "--approx", "safe", "--long-prompt"], [], mq, t)
        check(ub(rl) == "4096", f"H1: --approx safe plus a typed --long-prompt still asks for -ub 4096 ({ub(rl)})")
        # H2 (Opus critic #4): a 35B that fits the RAM budget gets no 'does not fit' clause with --fast
        rf = lp.run_case("win", ["--ram", "24", "--ctx", "65536", "--fast=kv"], [], m, t)
        check(ub(rf) == "2048" and "does not fit the memory" not in text(rf) and "off by default for a model that fits in RAM" in text(rf), f"H2/L9: --fast=kv on a 35B that fits the RAM budget: the general default is off (it fits), -ub {ub(rf)}, no false does-not-fit clause")
        # L7: the pass line also on the general long-prompt path; L8: below 64k the line says 64k figure
        class _M:                                       # a machine with a known 24 GB memory budget (no hasattr fallback)
            @staticmethod
            def mem_for_server(r): return 24e9
        check("below 64k" in mc.lp35_ram_ok(type("A", (), {"ram": "24"})(), _M(), 32768)[1], "L8: below 64k the line says it is the 64k figure")
        # L1 (critic #5): --approx safe on a fitting 35B: one decision, no 'enough' line followed by 'not added'
        rq = lp.run_case("win", ["--ram", "24", "--ctx", "65536", "--approx", "safe"], [], mq, t)
        check("not added" in text(rq) and ": enough" not in text(rq), "L1: --approx safe on the 35B: no 'RAM check: enough' line next to 'not added'")
        # M2 (Opus critic #3): the general long-prompt path (a model bigger than the memory it may use) gave this model -ub 4096 with a small --ram: the same RAM check closes it (64k needs 14.0 GiB, so 12 and 13 GB are refused; 16 passes)
        for ram_, want_taken in (("12", False), ("13", False)):
            rg = lp.run_case("win", ["--ram", ram_, "--ctx", "65536"], [], m, t)
            check(ub(rg) != "4096" and "RAM check for -ub 4096" in text(rg) and "not enough" in text(rg), f"--ram {ram_} (general long-prompt path): -ub {ub(rg)}, not 4096, with the RAM line")
        # L3: the pass line is printed too, with its label
        rp = lp.run_case("win", base + ["--ctx", "65536"], [], m, t)
        check("RAM check for -ub 4096 at 64k" in text(rp) and "on our test PC (Qwen3.6-35B-A3B Q4_K_M, --ram 24)" in text(rp) and ": enough" in text(rp) and ub(rp) == "4096", "L3: the check passes and says so, with the figures labelled 'on our test PC, Q4_K_M, --ram 24'")
        # M2: the cost is per context (64k adds 0.8 GiB, 128k 2.1 GiB), not one 128k peak for all
        p64, a64 = mc.lp35_ram_need_mib(65536); p128, a128 = mc.lp35_ram_need_mib(131072); pmid, _ = mc.lp35_ram_need_mib(98304)
        check(abs(p64 - 12239) < 1 and abs(a64 - 825) < 1 and abs(p128 - 15132) < 1 and abs(a128 - 2145) < 1 and p64 < pmid < p128, f"the RAM need follows the context: 64k {p64:.0f} MiB, 96k {pmid:.0f}, 128k {p128:.0f}")
        # M1 (Opus critic #2): the planned-RAM check: the server's memory budget must hold the measured peak plus margin
        r24 = lp.run_case("win", base + ["--ctx", "65536"], [], m, t)
        check(ub(r24) == "4096", f"--ram 24 at 64k: the RAM budget holds the measured peak plus margin: taken ({ub(r24)})")
        _real_pts = mc.LP35_RAM_POINTS
        try:
            mc.LP35_RAM_POINTS = ((65536, 40 * 1024, 825), (131072, 40 * 1024, 2145))          # a budget that cannot hold it (the synthetic plan keeps the rule's other conditions true)
            rno = lp.run_case("win", base + ["--ctx", "65536"], [], m, t)
        finally:
            mc.LP35_RAM_POINTS = _real_pts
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
