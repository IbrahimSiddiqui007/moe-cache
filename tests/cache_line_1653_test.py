#!/usr/bin/env python3
"""ENGINE-1639 / rule 8: with --n-cpu-moe 0 and an -ot placement the launcher must not say "the cache has nothing to manage" (the plugin's own log says cache=on for the
CPU-side expert layers). The text names the layers and their size; the old sentence stays only when there is no -ot rule. Model-free."""
import os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bin"))
import moe_cache as mc
bad = 0
def check(name, ok):
    global bad
    print(("PASS " if ok else "FAIL ") + name)
    bad += (not ok)

cmd = ["llama-server", "-m", "x.gguf", "-ot", r"blk\.(3|4|5)\.ffn_(up|down|gate)_exps\.weight=CPU"]
t = mc.ot_cpu_managed_text(cmd, "/nonexistent.gguf")
check("names the layer count", "manages the 3 CPU-side expert layers placed by -ot" in t)
check("no 'nothing to manage'", "nothing to manage" not in t)
check("size unreadable is said, not invented", "(size not read)" in t)
t2 = mc.ot_cpu_managed_text(["llama-server", "-ot", "exps=CPU"], "/nonexistent.gguf")
check("a rule the launcher cannot parse says so", "layer list could not be read" in t2 and "nothing to manage" not in t2)
src = open(os.path.join(ROOT, "bin", "moe_cache.py")).read()
seg = src[src.index('    elif ncmoe == "0":\n        if any(x in'):][:900]
check("no -ot keeps the old sentence", "the cache has nothing to manage for this model/context" in seg and "ot_cpu_managed_text" in seg)
sys.exit(1 if bad else 0)
