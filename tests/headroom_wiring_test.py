#!/usr/bin/env python3
"""CACHE-1523 (critic 85cef325 #1): the scaled headroom (src/mc_headroom.h) applies only with chunks on. MOE_CACHE_GPU_CHUNKS=0 is documented as the
old behaviour, so the whole-block fit and the second-card fit must keep the fixed 256 MiB headroom there. Source check of src/mc_backend.inl.
   python3 tests/headroom_wiring_test.py"""
import os, re, sys
src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "mc_backend.inl")).read()
fails = []
def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)
GATE = "(chunks_env != 0 ? mchead::for_need(need) : headroom)"
uses = [m.start() for m in re.finditer(r"mchead::for_need\(", src)]
check(len(uses) >= 2, f"mchead::for_need is used ({len(uses)} uses)")
for pos in uses:
    line = src[src.rfind("\n", 0, pos) + 1:src.find("\n", pos)].strip()
    check(GATE in line, f"gated on chunks: {line[:110]}")
fit = re.search(r"auto fits = \[&\]\(size_t need\) \{(.*?)\};", src, re.S)
check(bool(fit) and GATE in fit.group(1), "the whole-block fit (fits lambda) keeps the fixed headroom with chunks off")
alt = re.search(r"f2 >= extra \+ (\([^)]*\)[^)]*\)|\w+)", src)
check(bool(alt) and alt.group(1).startswith("(chunks_env != 0"), "the second-card fit keeps the fixed headroom with chunks off")
check("const size_t headroom = (size_t) 256 << 20;" in src, "the fixed headroom is still 256 MiB")
print(f"headroom_wiring_test: {'FAIL' if fails else 'PASS'} ({len(fails)} failure(s))")
sys.exit(1 if fails else 0)
