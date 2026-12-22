#!/usr/bin/env python3
"""DECODE-1520: with drafting on, the launcher keeps llama-server's 2-token warm-up (--warmup instead of its own --no-warmup), because drafting skips the
load-time probe decode and the plugin's start-up fill would land in the first request. Model-free.
   python3 tests/drafting_warmup_test.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin"))
import moe_cache as mc

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

base = ["llama-server", "-m", "m.gguf", "-ngl", "99", "--n-cpu-moe", "30", "-c", "65536", "-fa", "on", "--load-mode", "mmap", "--no-warmup", "--port", "8080"]
mtp = base + ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-ubatch", "512"]
c, line = mc.drafting_warmup(mtp, [])
check("--warmup" in c and "--no-warmup" not in c and line and "--warmup" in line, "MTP on: --no-warmup becomes --warmup, one start line")
check(c.index("--warmup") == base.index("--no-warmup") and len(c) == len(mtp), "in place: nothing else moves")
check(mtp.count("--no-warmup") == 1, "the input command is not changed")
c, line = mc.drafting_warmup(base + ["--spec-type=ngram-simple"], [])
check("--warmup" in c and line, "n-gram drafting (--spec-type=...) too")
c, line = mc.drafting_warmup(base, [])
check(c == base and line is None, "drafting off: unchanged (the load-time probe decode runs)")
c, line = mc.drafting_warmup(mtp + ["--no-warmup"], ["--no-warmup"])
check(c == mtp + ["--no-warmup"] and line is None, "your own --no-warmup stays")
c, line = mc.drafting_warmup(mtp, ["--warmup"])
check(c == mtp and line is None, "your own --warmup: the launcher changes nothing")
nw = [x for x in mtp if x != "--no-warmup"]
c, line = mc.drafting_warmup(nw, [])
check(c == nw and line is None, "no --no-warmup in the command: unchanged")
# the stage is wired into the server path right after the hand-over stage
src = open(mc.__file__, encoding="utf-8").read()
check("cmd, warm_line = drafting_warmup(cmd, list(argv) + user_extra)" in src, "wired into the server command path")
if fails:
    print(f"drafting warmup test: FAIL ({len(fails)})"); sys.exit(1)
print("drafting warmup test: all passed")
