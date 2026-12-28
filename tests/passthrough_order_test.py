#!/usr/bin/env python3
"""TRAPS-C: in src/mc_state.inl the MOE_CACHE_DISABLE check and the backend API / ABI checks come before the pass-through return
(`if (!gib) { ... pass-through ...; return; }`), so a disabled or mismatched plugin says so, sets disabled = true and claims nothing in
pass-through mode too. Before the fix the pass-through return came first and skipped all three.

Limit: this is a source-order lint on one file, not a run. It finds the first line of each check by its text and compares line numbers; it does
not prove that every path reaches the checks (a new early return above them, or a check moved into a function that is never called, would pass),
nor that dev_supports_op honours `disabled`. It fails loudly when it cannot find a marker, so a rename is noticed rather than passed.
   python3 tests/passthrough_order_test.py"""
import os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(HERE, "src", "mc_state.inl"), encoding="utf-8").read().splitlines()
dev = open(os.path.join(HERE, "src", "mc_device.inl"), encoding="utf-8").read()

fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def first(pattern, what):
    rx = re.compile(pattern)
    for i, line in enumerate(src):
        if rx.search(line) and not line.lstrip().startswith("//"):
            return i + 1
    check(False, f"marker not found in src/mc_state.inl: {what} ({pattern})")
    return None

passthru = first(r'pass-through mode \(no cache\)', "the pass-through line")
gib_ret = first(r'if \(!gib\)', "the pass-through branch `if (!gib)`")
disable = first(r'\("MOE_CACHE_DISABLE"\)', "the MOE_CACHE_DISABLE read")
api = first(r'moe_cache_api_of_ggml\(', "the backend API check")
abi = first(r'ggml_abi_mismatch\(\)', "the ABI check")
if None not in (passthru, gib_ret, disable, api, abi):
    check(gib_ret <= passthru, f"`if (!gib)` (line {gib_ret}) opens the pass-through branch (line {passthru})")
    check(disable < gib_ret, f"MOE_CACHE_DISABLE check (line {disable}) is before the pass-through return (line {gib_ret})")
    check(api < gib_ret, f"backend API check (line {api}) is before the pass-through return (line {gib_ret})")
    check(abi < gib_ret, f"ABI check (line {abi}) is before the pass-through return (line {gib_ret})")
    # the DISABLE check uses the shared boolean parse (MOE_CACHE_DISABLE=false must not disable)
    check(re.search(r'env_on\("MOE_CACHE_DISABLE"\)', src[disable - 1]) is not None, "MOE_CACHE_DISABLE is read with mcenv::env_on")
# a disabled plugin claims no op
m = re.search(r'bool dev_supports_op\([^)]*\)\s*\{\s*if \(S\(\)\.disabled\)\s*\{\s*return false;', dev)
check(m is not None, "dev_supports_op returns false first when the plugin is disabled")
# TOOLS-1738: a set-but-empty MOE_CACHE_SIZE_GIB gets its own message (both ways out), after the pass-through return and before the size is parsed
empty = first(r'if \(!\*gib\)', "the empty-size check `if (!*gib)`")
emsg = first(r'MOE_CACHE_SIZE_GIB is set but empty: unset it for pass-through mode, or give a size in GiB or auto', "the empty-size message")
parse = first(r'parse_gib\("MOE_CACHE_SIZE_GIB"', "the size parse")
auto = first(r'strcmp\(gib, "auto"\)', "the auto branch")
if None not in (empty, emsg, parse, auto, gib_ret):
    check(gib_ret < empty < auto < parse, f"empty check (line {empty}) is after the pass-through return (line {gib_ret}) and before the auto branch (line {auto}) and the parse (line {parse})")
    check(empty < emsg <= empty + 2 and re.search(r'^\s*fail\(', src[emsg - 1]), f"the empty-size message (line {emsg}) is a fail() right under the check")

if fails:
    print(f"passthrough_order_test: {len(fails)} failure(s)")
    sys.exit(1)
print("passthrough_order_test: all checks passed")
