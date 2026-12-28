#!/usr/bin/env python3
"""CACHE-164 / CACHE-693 (R22): every abort() left in src/ is a deliberate stop, listed here with its reason. A failed expert READ never aborts the server (it fails
one request: src/mc_readfail.h, tests/read_fail_test.cpp). A new abort() in src/ fails this test until it is added below with a reason, so a new read path cannot
quietly end every session again. Model-free, no build."""
import glob, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# file -> (number of abort() calls, why stopping is right)
ALLOWED = {
    "mc_buffer.inl": (1, "internal error: a buffer the plugin never made (wrong tensors would follow)"),
    "mc_common.inl": (1, "Windows refused memory (commit_fatal): the message names the page file / --ram; writing into memory that does not exist is worse"),
    "mc_interpose.inl": (1, "the CPU backend is not visible to a preloaded plugin: stops at the first call of an interposed function with the fix in the message"),
    "mc_stable_vec.h": (1, "capacity programming error"),
    "mc_state_io.inl": (1, "inside the CI-only MOE_CACHE_TEST_MUTANT_DIRECT_SHARED block (never in a shipped build); the read-buffer stops became failed requests (CACHE-693)"),
    "platform.h": (1, "the address reservation could not be restored after a failed file mmap: continuing would overlap buffers (wrong tokens)"),
    "mc_exec.inl": (2, "memory-safety invariants of the expert executor (column count, output bounds): stop before memory is overwritten. A bad expert id is a failed request, not a stop (CACHE-693)"),
    "mc_compute.inl": (1, "ids tensor computed inside the same split: an unsupported graph shape, stops with the reason"),
    "mc_backend.inl": (1, "no CPU backend is loaded"),
    "mc_retry.h": (1, "comment text only (the word abort() in a comment)"),
    "mc_readfail.h": (1, "comment text only"),
}
bad = 0
seen = {}
for p in sorted(glob.glob(os.path.join(ROOT, "src", "*"))):
    if not p.endswith((".inl", ".h", ".cpp")):
        continue
    n = len(re.findall(r"\babort\(\)", open(p, errors="replace").read()))
    if n:
        seen[os.path.basename(p)] = n
for f, n in seen.items():
    want = ALLOWED.get(f)
    ok = want is not None and want[0] == n
    print(("  ok   " if ok else "  FAIL ") + f"{f}: {n} abort() call(s)" + ("" if ok else f" (allowed: {want[0] if want else 0}; add the reason in tests/abort_sites_test.py or fix the call)"))
    bad += not ok
# CACHE-693 part 2: a stop that stays must say WHY and WHAT TO DO. Every shipped abort() has a stderr message in the 14 lines before it (or in the [[noreturn]] helper it calls)
# that names a next step: report it, run --stock, a lower --ram / larger page file, load with --load-method path, free memory, or an instruction on what to change.
NEXT_STEP = re.compile(r"report|--stock|--ram|page file|load-method|free memory|use a llama\.cpp build|run this model", re.I)
SKIP_FILES = {"mc_retry.h", "mc_readfail.h"}      # comment text only
for f in sorted(seen):
    if f in SKIP_FILES:
        continue
    txt = open(os.path.join(ROOT, "src", f), errors="replace").read().splitlines()
    for i, ln in enumerate(txt):
        if re.search(r"\babort\(\)", ln) and not ln.lstrip().startswith("//"):
            ctx = " ".join(txt[max(0, i - 14):i])
            if "MOE_CACHE_TEST_MUTANT" in " ".join(txt[max(0, i - 25):i]):
                continue      # the CI-only mutant block is never shipped
            ok = "fprintf(stderr" in ctx and NEXT_STEP.search(ctx)
            print(("  ok   " if ok else "  FAIL ") + f"{f}:{i + 1}: abort() has a message with a next step")
            bad += not ok
for f in ALLOWED:
    if f not in seen:
        print(f"  FAIL {f}: listed but has no abort() any more: remove it from the list"); bad += 1
print(f"abort sites: {bad} problem(s)")
sys.exit(1 if bad else 0)
