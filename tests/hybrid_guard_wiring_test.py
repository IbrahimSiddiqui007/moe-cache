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
check("c->hybrid_failed = true;" in c[c.index("bool hybrid_init_guarded("):c.index("bool hybrid_init_guarded(") + 900], "a throw marks the bank failed (never tried again)")
calls = [m.start() for m in re.finditer(r"hybrid_init\(c, s\)", c)]
inside = c.index("bool hybrid_init_guarded(")
outside = [p for p in calls if not (inside <= p <= inside + 700)]
check(not outside, f"no other hybrid_init(c, s) call in mc_compute.inl ({len(outside)} left)")
pool = open(os.path.join(R, "src", "mc_pool.inl"), encoding="utf-8").read()
i = pool.index("PLUGIN-1430 (audit 13)")
w = pool[i:i + 900]
check("mcabort::stop_requested(mcabort::global())" in w and "cancelled = true" in w and "fin++;" in w and "continue;" in w, "audit 13: the pool's wait for an expert still being read checks the cancel flag, counts the chunk as done and moves on")
print(f"hybrid guard wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
