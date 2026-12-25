#!/usr/bin/env python3
"""DECODE-1520: with drafting on, the launcher keeps llama-server's 2-token warm-up (--warmup instead of its own --no-warmup), because drafting skips the
load-time probe decode and the plugin's start-up fill would land in the first request. Model-free.
   python3 tests/drafting_warmup_test.py"""
import os, sys
import launcher_src  # noqa: E402  (CLEANUP-1697: the launcher as one text, include files spliced in)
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
# DECODE-1661: "--spec-type none" is no drafting; the environment and a draft model with no type count
c, line = mc.drafting_warmup(base + ["--spec-type", "none"], [])
check("--no-warmup" in c and line is None, "--spec-type none: no drafting, --no-warmup stays")
c, line = mc.drafting_warmup(base + ["--spec-type=none"], [])
check("--no-warmup" in c and line is None, "--spec-type=none: no drafting")
c, line = mc.drafting_warmup(base + ["--spec-type", "none,draft-mtp"], [])
check("--warmup" in c and line, "--spec-type none,draft-mtp: drafting (the values add up)")
saved_env = dict(os.environ)
try:
    os.environ["LLAMA_ARG_SPEC_TYPE"] = "ngram-simple"
    c, line = mc.drafting_warmup(base, [])
    check("--warmup" in c and line, "LLAMA_ARG_SPEC_TYPE=ngram-simple in the environment: drafting")
    os.environ["LLAMA_ARG_SPEC_TYPE"] = "none"
    c, line = mc.drafting_warmup(base, [])
    check("--no-warmup" in c and line is None, "LLAMA_ARG_SPEC_TYPE=none: no drafting")
    del os.environ["LLAMA_ARG_SPEC_TYPE"]
    c, line = mc.drafting_warmup(base + ["-md", "draft.gguf"], [])
    check("--warmup" in c and line, "a draft model with no --spec-type (the server infers the type): drafting")
finally:
    os.environ.clear(); os.environ.update(saved_env)
# the stage is wired into the server path right after the hand-over stage
src = launcher_src.read_launcher_src()
check("cmd, warm_line = drafting_warmup(cmd, list(argv) + user_extra)" in src, "wired into the server command path")
# DECODE-1661: end to end, the real server stage chain in --dry-run on a fake machine (tests/launch_plan_test.py helpers, a synthetic MoE header with an MTP head)
import tempfile                                    # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import launch_plan_test as lp                      # noqa: E402
import gguf_plan                                   # noqa: E402
real_layers, real_help = gguf_plan.mtp_layers, mc.ls_help
gguf_plan.mtp_layers = lambda model: (1, 1)
mc.ls_help = lambda ls: lp.HELP_TEXT
def plan_cmd(opts, extra):
    with tempfile.TemporaryDirectory() as t:
        m = os.path.join(t, "moe.gguf"); lp.make_synthetic_model(m)
        r = lp.run_case("linux", opts, extra, m, t)
    lines = [l for l in r["stdout"].splitlines() if "llama-server" in l and " -m " in l]
    return r, (lines[-1] if lines else "")
try:
    r, cmdline = plan_cmd(["--ram", "12", "--mtp"], [])
    check(r["rc"] in (0, None) and "draft-mtp" in cmdline and " --warmup" in cmdline and "--no-warmup" not in cmdline,
          f"dry run with MTP on: the planned command has --warmup ({cmdline[-160:]!r}, rc {r['rc']})")
    check("drafting on: llama-server's 2-token warm-up runs at load" in r["stdout"] + r["stderr"], "dry run with MTP on: the start line is printed")
    r, cmdline = plan_cmd(["--ram", "12", "--no-mtp"], [])
    check("--no-warmup" in cmdline and "draft-mtp" not in cmdline, f"dry run with --no-mtp: --no-warmup stays ({cmdline[-120:]!r})")
    r, cmdline = plan_cmd(["--ram", "12", "--no-mtp"], ["--spec-type", "none"])
    check("--no-warmup" in cmdline, f"dry run with your --spec-type none: --no-warmup stays ({cmdline[-120:]!r})")
finally:
    gguf_plan.mtp_layers, mc.ls_help = real_layers, real_help
if fails:
    print(f"drafting warmup test: FAIL ({len(fails)})"); sys.exit(1)
print("drafting warmup test: all passed")
