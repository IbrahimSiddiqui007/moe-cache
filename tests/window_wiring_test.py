#!/usr/bin/env python3
"""PROMPT-1406: ordering in the split long-prompt block of src/mc_backend.inl (model-free, source level). With MOE_CACHE_GPU_STAGE / _OVERLAP the compute is handed over
with graph_compute_async, the result copy is queued behind it, the next part is prepared (next_window), and only then does sync_result() wait. The blocking
ggml_backend_graph_compute stays the path when the switches are off. The decision itself is tests/window_test.cpp."""
import os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
b = open(os.path.join(R, "src", "mc_backend.inl"), encoding="utf-8").read()
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
i = b.index("const bool async_c = ")
body = b[i:i + 9000]
check("(stage_env || overlap_env) && mcwin::async_compute(" in body[:300], "the async compute needs a switch AND the window decision (default path unchanged)")
t = body.index("async_c ? ggml_backend_graph_compute_async(c->gpu, g) : ggml_backend_graph_compute(c->gpu, g)")
check(t > 0, "one call site: async when the window exists, the blocking compute otherwise")
# in both read-back branches: the copy is queued, then the next part is prepared, then the wait
for name, start in (("rows branch", body.index("flush();\n            next_window(ch);")), ("whole-result branch", body.index("ggml_backend_tensor_get_async(c->gpu, gout, rb, 0, out_bytes);"))):
    seg = body[start:start + 400]
    check(seg.index("next_window(ch)") < seg.index("sync_result()"), f"{name}: next_window(ch) runs before sync_result()")
g = body.index("ggml_backend_tensor_get_async(c->gpu, gout, rb, 0, out_bytes);")
check(body.index("ggml_backend_graph_compute_async") < g < body.index("next_window(ch);", g) < body.index("sync_result();", g), "compute handed over, then the result copy queued, then the next part prepared, then the wait")
check("if (!rb || seg_times) {\n            ggml_backend_synchronize(c->gpu);" in body, "no extra synchronize after the compute when the read-back is on (it is queued behind it)")
check("no overlap window for a split block" in body, "a switch that cannot apply says so once")
check("mcwin::backend_async(getenv(\"GGML_VK_DISABLE_ASYNC\")" in b and ", async_be)" in body, "the window is off where the Vulkan backend runs graphs synchronously (GGML_VK_DISABLE_ASYNC, DG1)")
check("static const bool async_be" not in b, "the Vulkan async answer is asked per device, not cached from the first card (MOE_CACHE_GPU_DEV2)")
print(f"window wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
