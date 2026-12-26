#!/usr/bin/env python3
"""PLUGIN-1430 (audit 14 and 13): the hybrid bank allocation (hybrid_init, and hybrid_reload through it) runs inside mcguard::guarded: a throw turns the bank off for the run instead of
leaving be_compute. The guard itself is mc_guard.h (tests/gpu_guard_test.cpp). Here: no unguarded hybrid_init call is left in the compute path."""
import os, re, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
c = open(os.path.join(R, "src", "mc_compute.inl"), encoding="utf-8").read()
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
check("bool hybrid_init_guarded(" in c and "mcguard::guarded(catch_mode, injected, [&] { ok = hybrid_init(c, s); return ok; }" in c, "hybrid_init_guarded runs hybrid_init inside mcguard::guarded")
check("hybrid_unwind(c);" in c[c.index("bool hybrid_init_guarded("):c.index("bool hybrid_init_guarded(") + 900], "a throw marks the bank failed (never tried again)")
calls = [m.start() for m in re.finditer(r"hybrid_init\(c, s\)", c)]
inside = c.index("bool hybrid_init_guarded(")
outside = [p for p in calls if not (inside <= p <= inside + 700)]
check(not outside, f"no other hybrid_init(c, s) call in mc_compute.inl ({len(outside)} left)")
pool = open(os.path.join(R, "src", "mc_pool.inl"), encoding="utf-8").read()
i = pool.index("PLUGIN-1430 (audit 13)")
w = pool[i:pool.index("#endif", i)]
check("mcabort::stop_requested(mcabort::global())" in w and "cancelled = true" in w and "fin++;" in w and "continue;" in w, "audit 13: the pool's wait for an expert still being read checks the cancel flag, counts the chunk as done and moves on")
ex = open(os.path.join(R, "src", "mc_exec.inl"), encoding="utf-8").read()
bk = open(os.path.join(R, "src", "mc_backend.inl"), encoding="utf-8").read()
check("mcabort::wait_while_set(f, mcabort::global())" in ex[ex.index("bool exec_wait_loaded("):], "audit 13: exec_wait_loaded waits through the cancellable wait")
check("mcabort::wait_while_set(f, mcabort::global())" in bk[bk.index("static bool wait_experts("):], "audit 13: wait_experts waits through the cancellable wait")
check("std::this_thread::yield();" not in ex[ex.index("bool exec_wait_loaded("):ex.index("bool exec_wait_loaded(") + 1200] and "std::this_thread::yield();" not in bk[bk.index("static bool wait_experts("):bk.index("static bool wait_experts(") + 1500], "no bare yield spin left in the two waits")
# H1 (critic f4fdfd51): no consumer runs after a cancelled wait
import re as _re
unguarded = []
for m in _re.finditer(r"wait_experts\(s, ", bk):
    line = bk[bk.rfind("\n", 0, m.start()) + 1:m.start()]
    if not ("if (!" in line or "w_ok = " in line or "return " in line):
        unguarded.append(line)
check(not unguarded, f"audit 13: every wait_experts call is tested for a cancel before the weights are touched ({len(unguarded)} not)")
check("static bool wait_experts(" in bk, "wait_experts says whether the experts are complete")
cp = open(os.path.join(R, "src", "mc_compute.inl"), encoding="utf-8").read()
check(cp.count("cancelled while an expert was still being read") + cp.count("PLUGIN-1430 (audit 13): cancelled while waiting") + cp.count("a cancelled wait for an expert still being read") >= 3, "audit 13: the CPU paths (cpu_path_check, tiled batch, llama.cpp's CPU graph) stop after a cancelled exec_wait_loaded")
check(bk.count('"cancelled while an expert was still being read"') >= 6, "audit 13: the GPU block ends (seg_fail) at every cancelled wait")
hy = open(os.path.join(R, "src", "mc_hybrid.inl"), encoding="utf-8").read()
u = hy[hy.index("void hybrid_unwind("):hy.index("void hybrid_unwind(") + 700]
check("hybrid_pg_clear(c)" in u and "ggml_backend_buffer_free(c->hb_buf)" in u and "c->hybrid_failed = true" in u and "->data = nullptr" in u, "audit 14 (critic f4fdfd51): a throw out of hybrid init releases the persistent graphs and the bank buffer, clears the tensor pointers and marks the bank failed")
check("c->galloc = nullptr;" in hy[hy.index("bool hybrid_reload("):hy.index("bool hybrid_reload(") + 700], "hybrid_reload does not leave a freed allocator pointer if the new one throws")
check("break;" in cp[cp.index("exec_one_op(s, nd);\n            if (mcabort::stop_requested"):cp.index("exec_one_op(s, nd);\n            if (mcabort::stop_requested") + 400] and cp.index("exec_one_op(s, nd);\n            if (mcabort::stop_requested") < cp.index("if (s.exec_check) {\n                const size_t nb"), "H2 (critic 6404c994): MOE_CACHE_EXEC_CHECK verification is not entered after a cancel")
check("held_filled ? *held_filled : local_filled" in bk and "x.filled = true" not in bk, "H1 (critic 6404c994): the keeper's filled flag is published only by mcheld::upload_once, after the upload")
print(f"hybrid guard wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
