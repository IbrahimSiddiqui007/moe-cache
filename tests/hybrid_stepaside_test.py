#!/usr/bin/env python3
"""--hybrid / MOE_CACHE_HYBRID is never dropped in silence by the executor's step-aside (rule 8).

PC 12-26: Inkling-2-Mini UD-IQ4_XS (every expert resident, weights bandwidth-bound) ran with MOE_CACHE_HYBRID=1024 and the plugin printed no
'hybrid:' line at all: the second step-aside (everything resident and bandwidth-bound) handed every graph to llama.cpp before the executor's
MUL_MAT_ID loop, where the GPU bank is built. This checks the source of be_compute_run: both step-asides keep the executor when hybrid is
asked, and the once-only 'asked for but never reached' line exists and carries no tracking code.
"""
import os, re, sys

src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "mc_compute.inl")
src = open(src_path, encoding="utf-8").read()
fails = []

start = src.find("enum ggml_status be_compute_run(")
assert start >= 0, "be_compute_run not found"
nxt = re.search(r"\n(?:enum |bool |void |static |int |size_t )[^\n]*\(", src[start + 10:])
body = src[start:start + 10 + (nxt.start() if nxt else len(src))]

# 1. the first step-aside (weights not compute-bound) keeps the executor for hybrid
if not re.search(r"if \(exec_graph && !s\.exec_force && !\(s\.route_mode \|\| s\.fewer > 0\) && !hybrid_asked\)", body):
    fails.append("first step-aside no longer keeps the executor when hybrid is asked")
# 2. the second step-aside (everything resident and bandwidth-bound) keeps it too
m = re.search(r"if \(exec_graph && exec_jobs == 0 && !exec_heavy && !s\.exec_force([^)]*)\)", body)
if not m:
    fails.append("second step-aside condition not found")
elif "!hybrid_asked" not in m.group(1):
    fails.append("second step-aside drops --hybrid in silence (no !hybrid_asked)")
# 3. hybrid_asked is defined before both uses
d = body.find("static const bool hybrid_asked = hybrid_requested();")
if d < 0 or (m and d > m.start()):
    fails.append("hybrid_asked not defined before the step-asides")
# 4. the once-only guard line: says asked-for and that the run goes without it, counts small graphs only, no tracking code in the text
g = re.search(r'fprintf\(stderr, "(moe-cache: hybrid: asked for[^"]*)"', body)
if not g:
    fails.append("no 'hybrid: asked for ... never reached' guard line")
else:
    txt = g.group(1)
    if "goes without it" not in txt:
        fails.append("guard line does not say the run goes without the bank")
    if re.search(r"\b[A-Z]{2,}-\d{3,}\b", txt):
        fails.append("guard line carries a tracking code: " + txt)
    gi = body.find(g.group(0))
    cond = body[max(0, gi - 400):gi]
    if "exec_graph" not in cond or "!c->hb_tried" not in cond:
        fails.append("guard does not count only executor-size graphs that never tried the bank")

for f in fails:
    print("FAIL:", f)
print("ok" if not fails else "FAILED", len(fails))
sys.exit(1 if fails else 0)
