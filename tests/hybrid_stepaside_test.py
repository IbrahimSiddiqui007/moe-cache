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
g = re.search(r'fprintf\(stderr, "((?:moe-cache|njae): hybrid: asked for[^"]*)"', body)
if not g:
    fails.append("no 'hybrid: asked for ... never reached' guard line")
else:
    txt = g.group(1)
    if "goes without it" not in txt:
        fails.append("guard line does not say the run goes without the bank")
    if re.search(r"\b[A-Z]{2,}-\d{3,}\b", txt):
        fails.append("guard line carries a tracking code: " + txt)
    gi = body.find(g.group(0))
    cond = body[max(0, gi - 1800):gi]
    if "!c->hb_tried" not in cond:
        fails.append("guard does not wait for a bank that was never tried")
    if not re.search(r"exec_graph && hb_small_graphs\.fetch_add\(1\) \+ 1 >= 512", cond):
        fails.append("guard: the 512 executor-size graph count is gone or changed")
    if not re.search(r"hb_all_graphs\.fetch_add\(1\) \+ 1 >= 4096 && !hb_exec_seen\.load\(\)", cond):
        fails.append("guard: the 4096 any-graph count (executor never takes a graph) is gone or changed")
    if "!hb_never_said.exchange(true)" not in cond:
        fails.append("guard is no longer once-only (exchange(true))")
    for why in ("the executor is off", "repacked", "no executor graph reached the GPU bank"):
        if why not in cond:
            fails.append("guard reason missing: " + why)

# 5. hybrid_init says why when the bank is asked for but there is no GPU device or the GPU path failed (it sets hb_tried first, so the guard above cannot)
hpath = os.path.join(os.path.dirname(src_path), "mc_hybrid.inl")
h = open(hpath, encoding="utf-8").read()
hi = h.find("bool hybrid_init(moe_cache_backend_ctx * c, state_t & s) {")
hb = h[hi:hi + 3000]
k5 = hb.find("if (!s.gpu_dev || c->gpu_failed) {")
m5 = k5 >= 0 and re.search(r'fprintf\(stderr, "(?:moe-cache|njae): hybrid: asked for[^"]*goes without it', hb[k5:k5 + 1600]) is not None and "return false;" in hb[k5:k5 + 1600]
if hi < 0 or not m5:
    fails.append("hybrid_init returns false without a line when there is no GPU device or the GPU path failed")
# 6. the no-device reason tells the block-off case (gpu_min_tokens 0: --no-op-offload, the floor's placement) apart from no GPU at all (laptop 12-26:
#    an RTX 4060 laptop was told "no usable GPU" when only the long-prompt block was off)
if "s.gpu_min_tokens == 0" not in hb or "long-prompt GPU block" not in hb:
    fails.append("the no-device reason does not tell 'long-prompt block off' apart from 'no usable GPU'")
# 7. the block-off reason names the source the rule recorded (s.gpu_min_src: MOE_CACHE_GPU_MIN_TOKENS, --no-op-offload, GGML_OP_OFFLOAD_MIN_BATCH,
#    --split-mode none) and how the device was picked (s.gpu_pick_why), never a fixed guessed list (critic 59f55ce8 F1)
if "s.gpu_min_src" not in hb or "s.gpu_pick_why" not in hb:
    fails.append("the no-device reason does not print the recorded source (gpu_min_src / gpu_pick_why)")
if "llama.cpp's own placement from the floor check" in hb:
    fails.append("the no-device reason still names a guessed cause (the floor)")
st = open(os.path.join(os.path.dirname(src_path), "mc_state.inl"), encoding="utf-8").read()
if 'gpu_min_src = "--split-mode none";' not in st or 'no usable GPU at that index' not in st:
    fails.append("the --split-mode none source no longer records itself and its 'no usable GPU at that index' reason")

for f in fails:
    print("FAIL:", f)
print("ok" if not fails else "FAILED", len(fails))
sys.exit(1 if fails else 0)
