#!/usr/bin/env python3
"""N6 of critic a16623240e40 (checked against llama.cpp b12969, work/llama-b12969, 2026-12-12): between patch 0098's build push and its pop in
llama_context::process_ubatch there are TWO early `return nullptr` paths (graph init failed, graph alloc failed). Each must pop the build scope, or the
decode-stats stack stays unbalanced for that ubatch. Model-free: reads the patch text and also applies it to a pristine b12969 llama-context.cpp when
LLAMA_B12969_SRC points at a checkout (skipped otherwise)."""
import os, re, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "patches", "llama.cpp", "0098-decode-time-stats.patch")
t = open(P).read()
bad = 0
def check(c, m):
    global bad
    print(("  ok   " if c else "  FAIL ") + m); bad += (not c)
# anchored on the status lines of the two early returns (PATCH-1336: on b13565 the "failed to allocate graph" message is outside the hunk context)
for what in ("ret = GGML_STATUS_FAILED;", "ret = GGML_STATUS_ALLOC_FAILED;"):
    i = t.find(" " + what)
    seg = t[i:i + 400] if i >= 0 else ""
    ret = seg.find("return nullptr;")
    check(ret > 0 and "+            if (mc_ds_build) { ggml_dstats_pop(); }" in seg[:ret], f"the '{what}' early return pops the build scope")
check(t.count("const int mc_ds_build = ggml_dstats_push(1 /* build */, 0);") == 1, "one build push")
src = os.environ.get("LLAMA_PIN_SRC") or os.environ.get("LLAMA_B12969_SRC")      # a pristine checkout or source tree of the pinned llama.cpp (b13565 since PATCH-1336)
if src and os.path.isfile(os.path.join(src, "src", "llama-context.cpp")):
    # the full series is not applied here: only the hunks of this patch for llama-context.cpp, with offsets (patch -F3 tolerates the missing earlier patches)
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "src"))
    orig = subprocess.run(["git", "-C", src, "show", "HEAD:src/llama-context.cpp"], capture_output=True, text=True).stdout
    if not orig:      # critic 94a80126 F4: a source tree without git (an archive of the pin)
        orig = open(os.path.join(src, "src", "llama-context.cpp")).read()
    open(os.path.join(d, "src", "llama-context.cpp"), "w").write(orig)
    L = t.index("diff --git a/src/llama-context.cpp")
    open(os.path.join(d, "ctx.patch"), "w").write(t[L:])
    r = subprocess.run(["patch", "-p1", "-s", "-i", "ctx.patch"], cwd=d, capture_output=True, text=True)
    check(r.returncode == 0, "the llama-context.cpp hunks apply to the pristine pin: " + (r.stdout + r.stderr).strip()[:200])
    s = open(os.path.join(d, "src", "llama-context.cpp")).read()
    a = s.find("const int mc_ds_build")
    b = s.find("graph_compute(res->get_gf()", a) if a >= 0 else -1
    check(a >= 0 and b > a, "the patched source has the build push and the graph_compute call after it")
    body = s[a:b] if a >= 0 and b > a else ""
    rets = len(re.findall(r"^\s*return\b[^;]*;", body, re.M)); pops = len(re.findall(r"ggml_dstats_pop\(\)", body))
    check(rets == 2 and pops >= rets + 1, f"between the build push and graph_compute: {rets} early returns, {pops} pops (needs one per return plus the normal one)")
else:
    print("  skip the source check (set LLAMA_PIN_SRC to a pristine checkout or source tree of the pinned llama.cpp)")
print(f"patch 0098 balance: {bad} problem(s)")
sys.exit(1 if bad else 0)
