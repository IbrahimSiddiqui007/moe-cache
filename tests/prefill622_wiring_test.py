#!/usr/bin/env python3
"""PREFILL-622 (rule 8, wiring test on the REAL sources; gpu_fallback_test.cpp only simulates the loop): after a caught GPU throw
  (1) the group loop of be_compute_run asks gpu_failed / gpu_blocks_off / gpu_retry_at BEFORE every gpu_segment_guarded call (no second try, no second log line,
      no second throw per group),
  (2) gpu_failed_cleanup synchronises the GPU and THEN frees every context in c->inflight and clears it (no context leaks per throw),
  (3) every graph context of a GPU block comes from ctx_new (it is tracked in c->inflight) and is released through ctx_free / ctx_keep; the only other
      ggml_init sites are the two documented non-block ones (the hybrid bank context, the held-upload context),
  (4) ctx_free removes the context from inflight before freeing it (a double free after a later throw is impossible).
The ggml_init scan covers src/mc_backend.inl and src/mc_hybrid.inl only (the layout probe in mc_common.inl:55 is not a GPU block context).
Each check is proven able to fail by applying a deletion to an in-memory copy of the source. NOT covered: a real Vulkan fault (needs a GPU run with MOE_CACHE_GPU_CATCH=2).
    python3 tests/prefill622_wiring_test.py"""
import os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def read(rel):
    return open(os.path.join(HERE, rel), encoding="utf-8").read()
def strip_comments(t):
    return re.sub(r"//[^\n]*", "", t)
def body(t, header):
    i = t.find(header)
    if i < 0:
        return ""
    j = t.find("\n}\n", i)
    return t[i:j + 3] if j > 0 else t[i:]

def check(compute, backend, hybrid):
    p = []
    c, b, h = strip_comments(compute), strip_comments(backend), strip_comments(hybrid)
    # (1) the loop that calls gpu_segment_guarded for each group
    k = c.find("gpu_segment_guarded(c, s, cg, gr.first")
    loop_head = c.rfind("for (const auto & gr : groups_found)", 0, k)
    if k < 0 or loop_head < 0:
        p.append("(1) the long-prompt group loop with gpu_segment_guarded(c, s, cg, gr.first ...) was not found")
    else:
        pre = c[loop_head:k]
        if not re.search(r"if \(c->gpu_failed \|\| s\.gpu_blocks_off \|\| s\.graphs\.load\(\) < c->gpu_retry_at\)\s*\{[^}]*continue;", pre, re.S):
            p.append("(1) the group loop no longer skips the GPU for the later groups after a throw (gpu_failed / gpu_blocks_off / gpu_retry_at, then continue)")
    # (2) the cleanup
    cl = body(c, "void gpu_failed_cleanup(")
    m = re.search(r"for \(ggml_context \* x : c->inflight\) \{\s*ggml_free\(x\);\s*\}\s*c->inflight\.clear\(\);", cl)
    if not m:
        p.append("(2) gpu_failed_cleanup no longer frees every context in c->inflight and clears it")
    elif "ggml_backend_synchronize(c->gpu)" not in cl[:m.start()]:
        p.append("(2) gpu_failed_cleanup frees the inflight contexts without synchronising the GPU first")
    # (3) contexts of a GPU block are tracked
    if "c->inflight.push_back(x)" not in body(b, "ggml_context * ctx_new(") :
        p.append("(3) ctx_new no longer tracks the context in c->inflight")
    bad = []
    for name, text in (("mc_backend.inl", b), ("mc_hybrid.inl", h)):
        for mm in re.finditer(r"ggml_init\(", text):
            line = text.count("\n", 0, mm.start()) + 1
            ctx_line = text[text.rfind("\n", 0, mm.start()) + 1:text.find("\n", mm.start())]
            if name == "mc_backend.inl" and "ggml_context * x = ggml_init(ip)" in ctx_line and text.rfind("ggml_context * ctx_new(", 0, mm.start()) > text.rfind("\n}\n", 0, mm.start()):
                continue                                   # inside ctx_new itself (the last function header before this line is ctx_new)
            if name == "mc_hybrid.inl" and "c->hb_ctx = ggml_init(ip)" in ctx_line:
                continue                                   # the hybrid bank's own context (freed by the bank teardown)
            if name == "mc_backend.inl" and "ggml_context * hc = ggml_init(hp)" in ctx_line:
                continue                                   # the held-upload context (kept in c->held, freed there)
            bad.append(f"{name}:{line}")
    if bad:
        p.append("(3) a new ggml_init site outside ctx_new would leak after a throw: " + ", ".join(bad))
    # (4) ctx_free
    cf = body(b, "void ctx_free(")
    kf, ff = cf.find("ctx_keep(c, x)"), cf.find("ggml_free(x)")
    if not cf or kf < 0 or ff < 0 or kf > ff:
        p.append("(4) ctx_free must remove the context from inflight (ctx_keep) before it frees it (both calls must be there, ctx_keep first)")
    return p

def mutate(src, old, new, what, which):
    assert old in src, what
    t = {"compute": read("src/mc_compute.inl"), "backend": read("src/mc_backend.inl"), "hybrid": read("src/mc_hybrid.inl")}
    t[which] = src.replace(old, new, 1)
    return check(t["compute"], t["backend"], t["hybrid"])

compute, backend, hybrid = read("src/mc_compute.inl"), read("src/mc_backend.inl"), read("src/mc_hybrid.inl")
bad = 0
def own(problems, n):
    """a mutant passes only if the check it targets reports it (a problem starting with the expected "(n)"), not just any check"""
    return any(x.startswith("(%s)" % n) for x in problems)

def ok(cond, what):
    global bad
    print(("ok   " if cond else "FAIL ") + what)
    bad += (not cond)

probs = check(compute, backend, hybrid)
ok(not probs, "the real sources pass every check" + ("" if not probs else ": " + "; ".join(probs)))
ok(own(mutate(compute, "if (c->gpu_failed || s.gpu_blocks_off || s.graphs.load() < c->gpu_retry_at) {", "if (false) {", "loop check", "compute"), 1), "mutant: the per-group skip removed -> (1) fails")
ok(own(mutate(compute, "    for (ggml_context * x : c->inflight) {", "    for (ggml_context * x : std::vector<ggml_context *>()) {", "inflight free", "compute"), 2), "mutant: the inflight free removed -> (2) fails")
ok(own(mutate(backend, "    c->inflight.push_back(x);", "    (void) x;", "ctx_new track", "backend"), 3), "mutant: ctx_new stops tracking -> (3) fails")
ok(own(mutate(backend, "    ggml_context * x = ctx_new(c, ip);", "    ggml_context * x = ggml_init(ip);", "untracked init", "backend"), 3), "mutant: a block context made with a bare ggml_init -> (3) fails")
ok(own(mutate(backend, "    ctx_keep(c, x);\n    ggml_free(x);", "    ggml_free(x);\n    ctx_keep(c, x);", "free order", "backend"), 4), "mutant: ctx_free frees before it untracks -> (4) fails")
print("prefill622 wiring: " + ("all passed" if not bad else f"{bad} failed"))
sys.exit(1 if bad else 0)
