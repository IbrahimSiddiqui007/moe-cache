#!/usr/bin/env python3
"""LAUNCHER-1514 F2': a card that lists 0 MiB free is said as "0 MiB free", and a dense plan leaves the placement to llama.cpp's --fit (real launcher dry run on a fake machine)."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ("tests", "planner", "bin"):
    sys.path.insert(0, os.path.join(HERE, d))
fails = []
def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)

# 9. LAUNCHER-1514 F2': a card that lists 0 MiB free is said as "0 MiB free", and the dense plan leaves the placement to --fit (real launcher dry run, fake machine)
import io, re, struct, contextlib
import sparsefile
import launch_plan_test as lp   # noqa: E402
import moe_cache as mc          # noqa: E402
_ds = open(os.path.join(HERE, "tests", "dense_share_test.py")).read().split("\n")
_ns = dict(struct=struct, sparsefile=sparsefile, GIB=2**30)
exec("\n".join(_ds[22:44]), _ns)            # make_dense(path): a 24-layer dense GGUF header
lp.MACHINES["linux0"] = dict(lp.MACHINES["linux"], free_vram=0, listing=lp.LINUX_LIST.replace("7600 MiB free", "0 MiB free"))
with tempfile.TemporaryDirectory() as _t:
    _m = os.path.join(_t, "dense", "dense-7b-Q4.gguf"); os.makedirs(os.path.dirname(_m)); _ns["make_dense"](_m)
    _old = mc.other_llama_servers
    mc.other_llama_servers = lambda: []
    try:
        _r = lp.run_case("linux0", ["--ram", "12"], [], _m, _t)
    finally:
        mc.other_llama_servers = _old
_o = _r["stdout"] + _r["stderr"]
check("reports 0 MiB free of 8188 MiB right now: no usable memory figure to plan with" in _o, "0 MiB free: the message says the card reports 0 MiB free")
_cmd = [l for l in _o.split("\n") if re.search(r"llama-server\S* -m ", l)]
check(bool(_cmd) and " -ngl " not in _cmd[0] and " -ot " not in _cmd[0], "0 MiB free, dense: the command has no -ngl and no -ot (llama.cpp's --fit places the layers)")
check("llama.cpp's --fit places the layers" in _o, "0 MiB free, dense: the plan says --fit places the layers")
check("no GPU found" not in _o and "the GPU reports no free memory right now (0 bytes free)" in _o, "0 MiB free, dense: the FFN line says 0 free, never 'no GPU found'")

print("\nzero free VRAM checks: " + ("FAILED: " + "; ".join(fails) if fails else "all passed"))
sys.exit(1 if fails else 0)
