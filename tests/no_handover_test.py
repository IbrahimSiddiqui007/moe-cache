#!/usr/bin/env python3
"""DEFAULTS-1613 (rule 6): the hand-over's own off flag. --no-handover turns it off like MOE_CACHE_HANDOVER=0 and wins over MOE_CACHE_HANDOVER=1;
without it the environment decides as before; --exact also keeps it off (handover_scope_why). No process is started."""
import os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bin")); sys.path.insert(0, os.path.join(HERE, "..", "planner"))
import moe_cache as mc  # noqa: E402
FAILS = []
def check(c, w):
    print(("ok   " if c else "FAIL ") + w)
    if not c: FAILS.append(w)
saved = os.environ.get("MOE_CACHE_HANDOVER")
try:
    os.environ.pop("MOE_CACHE_HANDOVER", None)
    a, extra, _ = mc.parse_server(["m.gguf", "--no-handover"])
    check(a.no_handover is True and "--no-handover" not in extra, "--no-handover is the launcher's flag, not passed to llama-server")
    check(mc.handover_switch() == (False, True), "--no-handover: off")
    os.environ["MOE_CACHE_HANDOVER"] = "1"
    check(mc.handover_switch() == (False, True), "--no-handover wins over MOE_CACHE_HANDOVER=1")
    a2 = types.SimpleNamespace()
    cmd = ["llama-server", "-m", "m.gguf"]
    out = mc.handover_stage(a2, list(cmd), {}, 65536, "llama-server", None, [])
    check(out == cmd and a2.handover_on is False and a2.handover_why == "--no-handover", "handover_stage: command unchanged, off, why '--no-handover'")
    mc.parse_server(["m.gguf"])
    check(mc.handover_switch() == (True, False), "without the flag MOE_CACHE_HANDOVER=1 asks for it again (the flag is per start)")
    os.environ["MOE_CACHE_HANDOVER"] = "0"
    check(mc.handover_switch() == (False, True), "MOE_CACHE_HANDOVER=0 still turns it off")
    os.environ.pop("MOE_CACHE_HANDOVER", None)
    check(mc.handover_switch() == (False, False), "no flag, no variable: the default decides")
    a3, _, _ = mc.parse_server(["m.gguf", "--exact"])
    check(mc.handover_scope_why(a3, cmd, 65536, "llama-server", None, []) == "--exact", "--exact keeps the hand-over off (handover_scope_why)")
finally:
    if saved is None:
        os.environ.pop("MOE_CACHE_HANDOVER", None)
    else:
        os.environ["MOE_CACHE_HANDOVER"] = saved
    mc.HANDOVER_FLAG_OFF[0] = False
print("no_handover_test: " + ("all passed" if not FAILS else f"{len(FAILS)} FAILED"))
sys.exit(1 if FAILS else 0)
