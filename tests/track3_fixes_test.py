#!/usr/bin/env python3
"""track3_fixes_test (PREFILL-1640 L1 / L3, ENGINE-1639): three small fixes of track 3, CPU only, no model, no GPU.
  3a  a deliberate short-prompt skip (MOE_CACHE_GPU_MIN_EXPERT_REUSE) is not a GPU fallback: source checks of the plugin (the code needs a GPU build to run);
  3b  MOE_CACHE_PREFILL_NO_LAYER_LOSS=1 never sets block_cap_mib to 0 (0 = uncapped): synthetic header twin of Qwen3.6-35B-A3B, a sweep of free GPU room;
  3c  MOE_CACHE_INKLING_PLUGIN_UB is gone from the launcher (its branch could never be reached)."""
import os, re, sys, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "planner"), os.path.join(HERE, "tests"), os.path.join(HERE, "bin")]
import gguf_plan  # noqa: E402
from twin35b import make_twin  # noqa: E402

fails = []
GiB = 1 << 30


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def src(*p):
    return open(os.path.join(HERE, *p), encoding="utf-8").read()


# ---- 3a: the skip is not a fallback
be, co, io_ = src("src", "mc_backend.inl"), src("src", "mc_compute.inl"), src("src", "mc_state_io.inl")
i = be.index("s.gpu_low_reuse_skips++;")
check("c->seg_skip = true;" in be[i:i + 400] and "return false;" in be[i:i + 600], "3a: the skip site marks c->seg_skip before it returns false")
# critic eb637984 B1: the skip leaked the block's graph context. From ctx_new(c, ip) to the end of that function, every `return false;` of the function itself
# (not of a lambda inside it) frees ctx between the opening brace of its own block and the return
k = be.index("ggml_context * ctx = ctx_new(c, ip);")
body = be[k:be.find("\n}\n", k)].split("\n")
def path_frees(ix):
    """(frees, in_lambda): walking back from the return, a ctx_free(c, ctx) counts only on the return's own path: directly in its block or an enclosing one,
    never inside a block that already closed before the return (a sibling branch). in_lambda: an enclosing block up to the function is a lambda."""
    depth, frees, in_lambda = 0, False, False
    for j in range(ix - 1, -1, -1):
        code = re.sub(r"//.*", "", body[j])
        if depth == 0 and "ctx_free(c, ctx)" in code:
            frees = True
        depth += code.count("}") - code.count("{")
        if depth < 0:                          # an opening brace still open at the return: one level out
            in_lambda = in_lambda or "[&]" in code or "[=]" in code
            depth = 0
    return frees, in_lambda
rets = [ix for ix, ln in enumerate(body) if ln.strip() == "return false;"]
leaks, own = [], 0
for ix in rets:
    frees, in_lambda = path_frees(ix)
    if in_lambda:
        continue
    own += 1
    if not frees:
        leaks.append(be[:k].count("\n") + 1 + ix)
check(own >= 3 and not leaks, f"3a/B1: every `return false;` of the block function after its ctx_new frees the context first ({own} returns, lines without ctx_free: {leaks})")
check("ctx_free(c, ctx);" in be[i:i + 600].split("return false;")[0], "3a/B1: the low-reuse skip frees the graph context before it returns")
check(re.search(r"bool\s+seg_skip\s*=\s*false;", be) is not None, "3a: seg_skip is a member of the backend context")
check("} else if (!c->seg_skip) {" in co and co.count("c->seg_skip = false;") == 2, "3a: the call site notes a fallback only when the block was not skipped on purpose; the flag is reset before both tries")
j = co.index("} else if (!c->seg_skip) {")
check("note_gpu_fallback(s, c->seg_why);" in co[j:j + 300], "3a: note_gpu_fallback (count + 'slow path' line) stays for every other failure")
check("gpu_low_reuse_skips" in io_ and '\\"gpu_low_reuse_skips\\":' in io_ and "if (gpu_low_reuse_skips)" in io_, "3a: print_snapshot() prints gpu_low_reuse_skips when it is non-zero")

# ---- 3b: no uncapped block under MOE_CACHE_PREFILL_NO_LAYER_LOSS=1
twin = os.path.join(tempfile.mkdtemp(prefix="track3-"), "twin.gguf")
make_twin(twin)
os.environ["MOE_CACHE_PREFILL_NO_LAYER_LOSS"] = "1"
seen = low = no_cut = 0
try:
    for q in range(24, 80):
        for ub in (512, 2048):
            t = gguf_plan.tune(twin, 8192, free=q / 4 * GiB, want_cache=False, plugin=True, free_source="room", ub=ub)
            line = next((w for w in t["why"] if "no-layer-loss rule" in w), None)
            if not line:
                continue
            slack = int(re.search(r"slack (\d+) MiB", line).group(1))
            seen += 1
            low += slack < 256
            if t["block_cap_mib"] != max(64, slack):
                check(False, f"3b: free {q / 4} GiB ub {ub}: slack {slack} MiB gave block_cap_mib {t['block_cap_mib']}, expected {max(64, slack)}")
            # critic eb637984 B2: where L1 fires with the cut, a plan without the cut (--exact, MOE_CACHE_GPU_CHUNKS=0, a plugin without the cap: the
            # launcher passes no cap) must not take the block's room for layers: L1 stays off and the plan equals the one without the switch
            nc = gguf_plan.tune(twin, 8192, free=q / 4 * GiB, want_cache=False, plugin=True, free_source="room", ub=ub, cut_block=False)
            os.environ.pop("MOE_CACHE_PREFILL_NO_LAYER_LOSS", None)
            nc_off = gguf_plan.tune(twin, 8192, free=q / 4 * GiB, want_cache=False, plugin=True, free_source="room", ub=ub, cut_block=False)
            os.environ["MOE_CACHE_PREFILL_NO_LAYER_LOSS"] = "1"
            no_cut += 1
            if any("no-layer-loss rule" in w for w in nc["why"]) or (nc["n_cpu_moe"], nc["block_cap_mib"]) != (nc_off["n_cpu_moe"], nc_off["block_cap_mib"]):
                check(False, f"3b/B2: free {q / 4} GiB ub {ub}, cut_block=False: L1 fired or the plan changed (n_cpu_moe {nc['n_cpu_moe']} vs {nc_off['n_cpu_moe']}, "
                             f"block_cap_mib {nc['block_cap_mib']} vs {nc_off['block_cap_mib']})")
finally:
    os.environ.pop("MOE_CACHE_PREFILL_NO_LAYER_LOSS", None)
check(seen >= 5 and low >= 3, f"3b: the sweep reached the rule {seen} times, {low} with under 256 MiB of slack (the case that gave 0)")
check(not [1 for f in fails if f.startswith("3b")], "3b: block_cap_mib is max(64, slack) every time, never 0")
check(no_cut == seen and not [1 for f in fails if f.startswith("3b/B2")], f"3b/B2: without the cut (cut_block=False) L1 never takes the block's room: same plan as with the switch off ({no_cut} cases)")

# ---- critic eb637984 B3: patch 0109 is inert with its switch off: the hand-over runs in the reviewed 0099/0101/0107 order (recycle door_pending, then signal)
p0109 = src("patches", "llama.cpp", "0109-ho-async-record.patch")
new_side = "\n".join(ln[1:] for ln in p0109.split("\n") if ln[:1] in (" ", "+"))      # the patched code (context + added lines)
off_at = new_side.find("if (!async_rec && door_pending) {")
gate_at = new_side.find("if (gated) {", off_at if off_at >= 0 else 0)
on_at = new_side.find("if (door_pending) {        // set here only with 0109 on")
check(0 <= off_at < gate_at < on_at, f"3/B3: with 0109 off door_pending is recycled before the gate signal, as reviewed; the signal-first recycle only after it ({off_at}, {gate_at}, {on_at})")
check("\n-        if (door_pending) {\n" in p0109 and "\n+        if (!async_rec && door_pending) {\n" in p0109,
      "3/B3: the old unconditional recycle before the signal is kept, guarded by the switch, not removed")

# ---- 3c: the unreachable option is removed
import launcher_src  # noqa: E402
mc_src = launcher_src.read_launcher_src()      # bin/moe_cache.py with its include files (CLEANUP-1697)
check("MOE_CACHE_INKLING_PLUGIN_UB" not in re.sub(r"#[^\n]*", "", mc_src), "3c: no code of the launcher reads MOE_CACHE_INKLING_PLUGIN_UB")

print("track3_fixes_test: " + ("all passed" if not fails else f"FAILED {len(fails)}"))
sys.exit(1 if fails else 0)
