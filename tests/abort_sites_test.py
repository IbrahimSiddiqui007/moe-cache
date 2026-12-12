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
    "mc_interpose.inl": (1, "the CPU backend is not visible to a preloaded plugin: a launch error with the fix in the message"),
    "mc_state_pack.inl": (2, "out of memory for the pack read buffer (no memory to read into; stock llama.cpp needs the same RAM)"),
    "mc_stable_vec.h": (1, "capacity programming error"),
    "mc_state_io.inl": (3, "two out-of-memory stops for the reader's bounce buffer; one inside the CI-only MOE_CACHE_TEST_MUTANT_DIRECT_SHARED block"),
    "platform.h": (1, "the address reservation could not be restored after a failed file mmap: continuing would overlap buffers (wrong tokens)"),
    "mc_exec.inl": (3, "memory-safety invariants of the expert executor (expert id range, column count, output bounds): stop before memory is overwritten"),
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
for f in ALLOWED:
    if f not in seen:
        print(f"  FAIL {f}: listed but has no abort() any more: remove it from the list"); bad += 1
print(f"abort sites: {bad} problem(s)")
sys.exit(1 if bad else 0)
