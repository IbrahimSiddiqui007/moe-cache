#!/usr/bin/env python3
"""tools/stage2_arms.py: the four IQ3_XXS stage 2 arms give the defined llama-server options in the launcher's --dry-run (synthetic MoE header, no model run).
   python3 tests/stage2_arms_test.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tests")); sys.path.insert(0, os.path.join(HERE, "tools"))
import launch_plan_test as lp   # noqa: E402
import stage2_arms as sa        # noqa: E402

with tempfile.TemporaryDirectory() as t:
    m = os.path.join(t, "synthetic-moe.gguf"); lp.make_synthetic_model(m)
    def runner(opts):
        # the arms are for the PC's 16 GB card (RX 9070 XT); the fake Linux machine has an 8 GB card, where -ub 4096 cannot keep the long-prompt block's room
        # (arm C was capped to 2048 there, arm B over-full): --vram 16 gives the test the target's card
        r = lp.run_case("linux", ["--ram", "24", "--ctx", "65536", "--always-plugin", "--vram", "16"] + opts, [], m, t)
        return r["rc"], r["stdout"] + r["stderr"]
    bad = sa.check(m, runner=runner)
    for b in bad:
        print("  FAIL " + b)
    if not bad:
        print("  ok   arms A B C D: -ub 2048 / 4096 and the q8_0 KV flags are in the dry-run line as defined")
    # R16: an arm whose dry run shows the launcher changed a declared setting gets no PC line (the 8 GB card: arm C's -ub 4096 is capped to 2048)
    def runner8(opts):
        r = lp.run_case("linux", ["--ram", "24", "--ctx", "65536", "--always-plugin"] + opts, [], m, t)
        return r["rc"], r["stdout"] + r["stderr"]
    res8 = sa.check_arms(m, runner=runner8)
    lines8 = sa.pc_lines(m, refused={n for n, ps in res8.items() if ps})
    okc = (any("changed its -ub 4096 to 2048" in p for p in res8["C"]) and any("declared -ub 4096, the llama-server line has -ub 2048" in p for p in res8["C"])
           and "REFUSED" in lines8[2] and "--ub=4096" not in lines8[2] and not res8["A"] and not res8["D"] and "REFUSED" not in lines8[0]
           and "REFUSED" in lines8[1] and any("does not fit on this machine's GPU" in p for p in res8["B"]))
    print(("  ok   " if okc else "  FAIL ") + f"a changed or over-full arm is refused a PC line (8 GB card: arm C capped to -ub 2048, arm B over-full): {res8['C']} {res8['B']}")
    # the launcher's own warning (main38 12-10): an asked -ub that does not fit even without the long-prompt block is said, kept as asked, and names the -ub that fits
    rb8 = runner8(["--ub=4096"])[1]
    okw = ("WARNING: -ub 4096 does not fit on the GPU by this plan, even without the long-prompt block" in rb8 and "about 428 MiB more" in rb8
           and "-ub 2048 fits with the block" in rb8 and "Kept as asked" in rb8 and "using -ub" not in rb8)
    okw = okw and "does not fit on the GPU by this plan" not in runner8(["--ub=4096", "--fast=kv"])[1] and "does not fit on the GPU by this plan" not in runner8(["--ub=2048"])[1]
    print(("  ok   " if okw else "  FAIL ") + "over-full -ub warning: 8 GB card, f16 KV, -ub 4096 (428 MiB over without the block) is said and kept; q8_0 KV (the block cap's case) and -ub 2048 get none")
    fake = ("moe-cache: -ub 4096 leaves no room on the GPU for the long-prompt block (1107 MiB), so long prompts would be read on the CPU: using -ub 2048, the largest that fits\n"
            "llama-server -m x.gguf -ub 4096 -ctk q8_0 -ctv q8_0\n")
    oke = (any("changed its -ub" in p for p in sa.arm_problems("C", sa.ARMS["C"], 0, fake))
           and any("declared -ub 2048" in p for p in sa.arm_problems("A", sa.ARMS["A"], 0, "llama-server -m x.gguf -ub 1024\n")))
    print(("  ok   " if oke else "  FAIL ") + "either sign alone refuses the arm: the change line, or a -ub in the command that differs from the declared one")
    lines = sa.pc_lines(m)
    ok = len(lines) == 4 and "LLAMA_N_OUTPUTS_MAX" in lines[1] and "LLAMA_N_OUTPUTS_MAX" in lines[2] and "LLAMA_N_OUTPUTS_MAX" not in lines[0]
    print(("  ok   " if ok else "  FAIL ") + "the PC lines carry the output-row cap on B and C only")
    sys.exit(0 if not bad and ok and okc and oke and okw else 1)
