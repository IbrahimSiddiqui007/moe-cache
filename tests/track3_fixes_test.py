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
check(re.search(r"bool\s+seg_skip\s*=\s*false;", be) is not None, "3a: seg_skip is a member of the backend context")
check("} else if (!c->seg_skip) {" in co and co.count("c->seg_skip = false;") == 2, "3a: the call site notes a fallback only when the block was not skipped on purpose; the flag is reset before both tries")
j = co.index("} else if (!c->seg_skip) {")
check("note_gpu_fallback(s, c->seg_why);" in co[j:j + 300], "3a: note_gpu_fallback (count + 'slow path' line) stays for every other failure")
check("gpu_low_reuse_skips" in io_ and '\\"gpu_low_reuse_skips\\":' in io_ and "if (gpu_low_reuse_skips)" in io_, "3a: print_snapshot() prints gpu_low_reuse_skips when it is non-zero")

# ---- 3b: no uncapped block under MOE_CACHE_PREFILL_NO_LAYER_LOSS=1
twin = os.path.join(tempfile.mkdtemp(prefix="track3-"), "twin.gguf")
make_twin(twin)
os.environ["MOE_CACHE_PREFILL_NO_LAYER_LOSS"] = "1"
seen = low = 0
try:
    for q in range(24, 80):
        for ub in (512, 2048):
            t = gguf_plan.tune(twin, 8192, free=q / 4 * GiB, want_cache=False, plugin=True, free_source="room", ub=ub)
            line = next((w for w in t["why"] if "PREFILL-1640 L1" in w), None)
            if not line:
                continue
            slack = int(re.search(r"slack (\d+) MiB", line).group(1))
            seen += 1
            low += slack < 256
            if t["block_cap_mib"] != max(64, slack):
                check(False, f"3b: free {q / 4} GiB ub {ub}: slack {slack} MiB gave block_cap_mib {t['block_cap_mib']}, expected {max(64, slack)}")
finally:
    os.environ.pop("MOE_CACHE_PREFILL_NO_LAYER_LOSS", None)
check(seen >= 5 and low >= 3, f"3b: the sweep reached the rule {seen} times, {low} with under 256 MiB of slack (the case that gave 0)")
check(not [1 for f in fails if f.startswith("3b")], "3b: block_cap_mib is max(64, slack) every time, never 0")

# ---- 3c: the unreachable option is removed
mc_src = src("bin", "moe_cache.py")
check("MOE_CACHE_INKLING_PLUGIN_UB" not in re.sub(r"#[^\n]*", "", mc_src), "3c: no code of the launcher reads MOE_CACHE_INKLING_PLUGIN_UB")

print("track3_fixes_test: " + ("all passed" if not fails else f"FAILED {len(fails)}"))
sys.exit(1 if fails else 0)
