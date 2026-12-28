#!/usr/bin/env python3
"""UPSTREAM-659: the graph watchdog is wired into be_compute (outermost call arms and disarms through an RAII scope), the thread is detached (no join under the
Windows loader lock), and the two switches are documented. The behaviour itself: tests/watchdog_test.cpp (g++ -std=c++17 -Isrc tests/watchdog_test.cpp)."""
import os, re, subprocess, sys, tempfile
import atexit as _ae, shutil as _sh, tempfile as _tf
_mk, _made = _tf.mkdtemp, []
_tf.mkdtemp = lambda *a, **k: (_made.append(_mk(*a, **k)) or _made[-1])      # every temp folder this test makes is removed when it ends
_ae.register(lambda: [_sh.rmtree(d, ignore_errors=True) for d in _made])
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda *p: open(os.path.join(R, *p), encoding="utf-8").read()
c, h = rd("src", "mc_compute.inl"), rd("src", "mc_watchdog.h")
bad = 0
def check(ok, m):
    global bad
    print(("  ok   " if ok else "  FAIL ") + m); bad += (not ok)
check("watch_scope_t ws(graph_watch());" in c and re.search(r"watch_scope_t ws\(graph_watch\(\)\);\s*st = be_compute_run\(backend, cg\);", c) is not None, "be_compute runs be_compute_run inside the watch scope")
check("~watch_scope_t() { g_watch_depth--; if (outer) { w.disarm(slot); } }" in c, "the scope disarms on any exit, exceptions included")
check(".detach()" in h and "start_detached" in c, "the watcher thread is detached (never joined at unload)")
check("MOE_CACHE_GRAPH_WATCHDOG_S" in c and "MOE_CACHE_GRAPH_WATCHDOG_ACTION" in c, "both switches are read")
d = rd("docs", "reference", "configuration.md") if os.path.isfile(os.path.join(R, "docs", "reference", "configuration.md")) else ""
check("MOE_CACHE_GRAPH_WATCHDOG_S" in d and "MOE_CACHE_GRAPH_WATCHDOG_ACTION" in d, "docs/reference/configuration.md documents both switches")
t = tempfile.mkdtemp(); exe = os.path.join(t, "wd")
r = subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I" + os.path.join(R, "src"), os.path.join(R, "tests", "watchdog_test.cpp"), "-o", exe, "-lpthread"], capture_output=True, text=True)
check(r.returncode == 0, "watchdog_test.cpp builds" + ((": " + r.stderr[:200]) if r.returncode else ""))
if r.returncode == 0:
    r2 = subprocess.run([exe], capture_output=True, text=True, timeout=60)
    check(r2.returncode == 0 and "watchdog: ok" in r2.stdout, "watchdog_test passes")
print(f"watchdog wiring: {bad} problem(s)"); sys.exit(1 if bad else 0)
