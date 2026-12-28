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

# 1b. LAUNCHER-1906 (AST, so command strings handed to a child are not counted): inside a function nothing calls sys.path.insert / append / extend
# (each call adds one more entry: a long-lived launcher's path grows) and bin/ code does not rewrite sys.path by hand: it calls
# moe_cache_syspath.path_first. Module-level code may insert(0, X) (once per process, and first). append / extend put a folder BEHIND the cwd: never.
# planner/ functions may rewrite sys.path inline only on a line marked "syspath-raw:" (they cannot import bin's helper before bin/ is on the path);
# bin/moe_cache_ingest.py's __main__ keeps its TOOLS-1875 rewrite (it drops the cwd: trusted_pythonpath).
import ast  # noqa: E402


def _is_syspath(node):
    return isinstance(node, ast.Attribute) and node.attr == "path" and isinstance(node.value, ast.Name) and node.value.id == "sys"


bad = []
for p in sorted(glob.glob(os.path.join(BIN, "*.py")) + glob.glob(os.path.join(PLANNER, "*.py"))):
    rel = os.path.relpath(p, HERE).replace(os.sep, "/")
    if rel == "bin/moe_cache_syspath.py":
        continue
    src = open(p, encoding="utf-8").read()
    lines = src.split("\n")
    tree = ast.parse(src)
    in_func = set()
    for f in ast.walk(tree):
        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            in_func.update(id(n) for n in ast.walk(f))
    for n in ast.walk(tree):
        line = lines[n.lineno - 1] if hasattr(n, "lineno") else ""
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and _is_syspath(n.func.value) and n.func.attr in ("insert", "append", "extend"):
            if n.func.attr != "insert":
                bad.append("%s:%d sys.path.%s puts a folder behind the cwd (use insert(0, X) at module level or path_first)" % (rel, n.lineno, n.func.attr))
            elif id(n) in in_func:
                bad.append("%s:%d sys.path.insert inside a function adds an entry per call: use moe_cache_syspath.path_first" % (rel, n.lineno))
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Subscript) and _is_syspath(t.value) for t in n.targets) and id(n) in in_func:
            if rel.startswith("planner/") and "syspath-raw:" in line:
                continue
            bad.append("%s:%d rewrites sys.path by hand inside a function: use moe_cache_syspath.path_first (planner/: mark the line syspath-raw:)" % (rel, n.lineno))
check(not bad, "no per-call sys.path insert, no append behind the cwd, no hand rewrite in a bin/ function (LAUNCHER-1906)" + (": " + "; ".join(bad) if bad else ""))

# 1c. the helper itself: first, one entry, the same list object
r = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path[:0] = ['', %r, '/x', %r]; l = sys.path; import moe_cache_syspath as s; s.path_first('/x'); s.path_first('/x'); print(sys.path[0], sys.path.count('/x'), sys.path.count(%r), l is sys.path)" % (BIN, BIN, BIN)],
                   capture_output=True, text=True, timeout=60)
check(r.stdout.split() == ["/x", "1", "2", "True"], "path_first puts the folder first, keeps one entry of it, leaves the rest, rewrites sys.path in place (got %r)" % (r.stdout.strip() or r.stderr.strip()[-200:]))

# 2. live: with the cwd ahead of bin/ and planted siblings in the cwd, the real modules load
CASES = [
    ("moe_cache (the launcher)", "moe_cache_codecache", "import moe_cache"),
    ("moe_cache_entry", "moe_cache", "import moe_cache_entry"),
    ("moe_cache_ingest", "moe_cache_codecache", "import moe_cache_ingest"),
    ("moe_cache_record", "moe_cache_codecache", "import moe_cache_record"),
    ("moe_cache_claims._gguf_plan (planner/)", "gguf_plan", "import moe_cache_claims as c; c._gguf_plan()"),
    ("moe_cache_on_demand", "moe_cache_codecache", "import moe_cache_on_demand"),
    ("moe_cache_pick", "moe_cache_codecache", "import moe_cache_pick"),
    ("moe_cache_models", "moe_cache", "import moe_cache_models"),
    ("moe_cache_monitor", "moe_cache", "import moe_cache_monitor"),
    ("moe_cache_concurrent", "moe_cache", "import moe_cache_concurrent"),
    ("moe_cache_update", "moe_cache", "import moe_cache_update"),
    ("moe_cache_launch", "moe_cache", "import moe_cache_launch"),
    ("moe_cache_bench", "moe_cache_record", "import moe_cache_bench"),
    ("moe_cache_ui", "moe_cache", "import moe_cache_ui"),
    ("moe_cache.planner_path (an mcinc_ include) then gguf_plan", "gguf_plan", "import moe_cache as m; m.planner_path(); import gguf_plan"),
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
r = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path[:0] = [%r]; import moe_cache, importlib, moe_cache_claims as c; c._gguf_plan(); c._gguf_plan(); moe_cache.planner_path(); moe_cache.planner_path(); print(sys.path.count(%r), sys.path.count(%r))" % (BIN, BIN, PLANNER)],
                   cwd=HERE, capture_output=True, text=True, timeout=180)
check(r.returncode == 0 and r.stdout.split() == ["1", "1"], "bin/ and planner/ are on sys.path once each after repeated inserts (got %r)" % (r.stdout.strip() or r.stderr.strip()[-200:]))

print("FAIL: %d" % len(FAILS) if FAILS else "syspath_first_test: all ok")
sys.exit(1 if FAILS else 0)
