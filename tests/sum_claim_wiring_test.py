#!/usr/bin/env python3
"""PATCH-127: the claim rule (tests/sum_claim_test.cpp) is the one supports_op uses, a split block and a failed GPU block stop the claim, an unsplit block restores it."""
import os, re, subprocess, sys, tempfile
import atexit as _ae, shutil as _sh, tempfile as _tf
_mk, _made = _tf.mkdtemp, []
_tf.mkdtemp = lambda *a, **k: (_made.append(_mk(*a, **k)) or _made[-1])      # every temp folder this test makes is removed when it ends
_ae.register(lambda: [_sh.rmtree(d, ignore_errors=True) for d in _made])
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda *p: open(os.path.join(R, *p), encoding="utf-8").read()
dev, be, comp, st = rd("src", "mc_device.inl"), rd("src", "mc_backend.inl"), rd("src", "mc_compute.inl"), rd("src", "mc_state_gpu.h")
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
# LAUNCHER-1806: the device argument also needs the long-prompt block on (a device picked only for --hybrid claims no block sums)
check("mcsum::claim(gpu_sum_on(), tmpl_off, S().gpu_dev != nullptr && S().gpu_min_tokens > 0,   /* LAUNCHER-1806: block on only */ S().sum_unclaim.load(" in dev, "dev_supports_op claims the sum nodes through mcsum::claim, with a device only when the block is on")
check("std::atomic<bool> sum_unclaim" in st, "the state keeps the flag")
check(re.search(r"s\.gpu_split_blocks\+\+;\s*s\.sum_unclaim\.store\(true", be) is not None, "the split-in-parts return path stops the claim")
check("mcsum::unclaim_after_block((int) n_chunk, false)" in be and "mcsum::latch_off((int) n_chunk, false, sum_offered, sum_taken)" in be, "the normal end of a block sets the flag from its chunk count (whole -> claim again)")
check("const bool sum_offered = mcsum::offered(gpu_sum_on(), tmpl_off, last + 1 < n_all && is_weighted_experts(ggml_graph_node(cg, last + 1)) && ggml_graph_node(cg, last + 1)->src[0] == out);" in be, "the latch uses where the scheduler put the nodes (in this graph), not the current flags, through the rule the C++ test drives (mcsum::offered)")
check(re.search(r"void gpu_failed_cleanup\([^)]*\) \{\s*s\.sum_unclaim\.store\(true", comp) is not None, "a failed GPU block stops the claim")
_g0 = comp.index("bool gpu_segment_guarded(")
gg = comp[_g0:comp.index("\n}\n", _g0)]      # the whole function (PREFILL-1786 made it longer than the old 900-character window)
check("if (!ok) {" in gg and "s.sum_unclaim.store(true" in gg[gg.index("if (!ok) {"):], "every block that returns false (allocation failure, rejected output, cancel) stops the claim, not only a throw")
t = tempfile.mkdtemp(); exe = os.path.join(t, "sc")
r = subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I" + os.path.join(R, "src"), os.path.join(R, "tests", "sum_claim_test.cpp"), "-o", exe], capture_output=True, text=True)
check(r.returncode == 0, "sum_claim_test.cpp builds" + ((": " + r.stderr[:200]) if r.returncode else ""))
if r.returncode == 0:
    r2 = subprocess.run([exe], capture_output=True, text=True, timeout=60)
    check(r2.returncode == 0 and "sum_claim: ok" in r2.stdout, "sum_claim_test passes")
print(f"sum claim wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
