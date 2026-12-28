#!/usr/bin/env python3
"""LAUNCHER-1903: every bin/ and planner/ module that puts a folder of ours on sys.path puts it FIRST, so a host that imports it with its current folder
ahead (sys.path = ['', bin, ...], as `python -c` and some hosts do) never reaches a same-named module planted in that folder (an untrusted model
folder can be the cwd). The old guard `if X not in sys.path: sys.path.insert(0, X)` skipped the insert when X was already present but behind the cwd.
   python3 tests/syspath_first_test.py"""
import glob
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN, PLANNER = os.path.join(HERE, "bin"), os.path.join(HERE, "planner")
FAILS = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)


# 1. static: the skip-if-present guard is gone from every module of ours (it is the bug: present but behind the cwd is not first)
hits = []
for p in sorted(glob.glob(os.path.join(BIN, "*.py")) + glob.glob(os.path.join(PLANNER, "*.py"))):
    for n, line in enumerate(open(p, encoding="utf-8"), 1):
        if "not in sys.path" in line:
            hits.append("%s:%d" % (os.path.relpath(p, HERE), n))
check(not hits, "no bin/ or planner/ module guards its sys.path insert with `not in sys.path` (put the folder first: sys.path[:] = [X] + [e for e in sys.path if e != X])" + (": " + ", ".join(hits) if hits else ""))

# 2. live: with the cwd ahead of bin/ and planted siblings in the cwd, the real modules load
CASES = [
    ("moe_cache (the launcher)", "moe_cache_codecache", "import moe_cache"),
    ("moe_cache_entry", "moe_cache", "import moe_cache_entry"),
    ("moe_cache_ingest", "moe_cache_codecache", "import moe_cache_ingest"),
    ("moe_cache_record", "moe_cache_codecache", "import moe_cache_record"),
    ("moe_cache_claims._gguf_plan (planner/)", "gguf_plan", "import moe_cache_claims as c; c._gguf_plan()"),
]
with tempfile.TemporaryDirectory() as evil:
    for what, planted, code in CASES:
        with open(os.path.join(evil, planted + ".py"), "w", encoding="utf-8") as f:
            f.write("raise SystemExit('PLANTED %s imported')\n" % planted)
        r = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path[:0] = ['', %r]; %s" % (BIN, code)], cwd=evil, capture_output=True, text=True, timeout=180)
        out = (r.stdout + r.stderr).strip()
        check(r.returncode == 0 and "PLANTED" not in out, "%s imported with the cwd ahead of bin/ ignores a %s.py planted in the cwd%s" % (what, planted, "" if r.returncode == 0 and "PLANTED" not in out else " (rc %d: %s)" % (r.returncode, out[-200:])))
        os.remove(os.path.join(evil, planted + ".py"))

# 3. no duplicates: putting the folder first twice leaves one entry
r = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path[:0] = [%r]; import moe_cache, importlib, moe_cache_claims as c; c._gguf_plan(); c._gguf_plan(); print(sys.path.count(%r), sys.path.count(%r))" % (BIN, BIN, PLANNER)],
                   cwd=HERE, capture_output=True, text=True, timeout=180)
check(r.returncode == 0 and r.stdout.split() == ["1", "1"], "bin/ and planner/ are on sys.path once each after repeated inserts (got %r)" % (r.stdout.strip() or r.stderr.strip()[-200:]))

print("FAIL: %d" % len(FAILS) if FAILS else "syspath_first_test: all ok")
sys.exit(1 if FAILS else 0)
