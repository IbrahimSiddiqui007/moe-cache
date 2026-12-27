#!/usr/bin/env python3
"""TOOLS-1877 (owner E-500): every C++ test quick.yml compiles in its "Plugin syntax" step is in tools/run_quick_tests.sh
(CPP_FLAGGED) with the same g++ flags, and the other way round, so a local run covers what CI covers. A test only in the
script's CPP_TESTS (plain flags) is fine: CI runs it through the script's shards."""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = []

def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)

def yml_rows(text):
    """(id, source, flags) for each g++ line that builds a test in the step, for loops expanded; the source is @SRC@ in flags."""
    step = text.split("- name: Plugin syntax with both header sets")[1].split("\n      - name:")[0]
    rows, loop = [], None
    for line in step.splitlines():
        s = line.strip()
        m = re.match(r"for t in ([\w ]+?)\s*;\s*do", s)
        if m:
            loop = m.group(1).split()
            continue
        if s.startswith("done"):
            loop = None
            continue
        if not s.startswith("g++") or "-fsyntax-only" in s:
            continue
        cmd = s.split("&&")[0].split()
        for v in (loop or [None]):
            c = [x.replace("${t}", v) if v else x for x in cmd]
            src = [x for x in c if x.startswith("tests/")][0]
            oi = c.index("-o")
            flags = " ".join("@SRC@" if x == src else x for i, x in enumerate(c[1:], 1) if i not in (oi, oi + 1))
            base = re.match(r"tests/(\w+)_test\.cpp$", src).group(1)
            rows.append((base + ("_nopopulate" if "-DMOE_CACHE_TEST_NO_POPULATE" in flags else ""), base, flags))
    return rows

def script_rows(text):
    block = re.search(r'^CPP_FLAGGED="\n(.*?)\n"$', text, re.S | re.M).group(1)
    return [tuple(l.split("|", 2)) for l in block.splitlines() if l.strip()]

y = yml_rows(open(os.path.join(ROOT, ".github/workflows/quick.yml")).read())
s = script_rows(open(os.path.join(ROOT, "tools/run_quick_tests.sh")).read())
check(len(y) >= 30, f"quick.yml: the test step was found and read ({len(y)} C++ test builds)")
check(len({r[0] for r in s}) == len(s), "run_quick_tests.sh: each CPP_FLAGGED id is listed once")
for r in sorted(set(y) - set(s)):
    check(False, f"quick.yml builds {r[0]} (tests/{r[1]}_test.cpp, flags '{r[2]}') but CPP_FLAGGED in tools/run_quick_tests.sh has no such line")
for r in sorted(set(s) - set(y)):
    check(False, f"CPP_FLAGGED has {r[0]} (flags '{r[2]}') but quick.yml builds no such test")
check(set(y) == set(s), "quick.yml C++ tests and CPP_FLAGGED in tools/run_quick_tests.sh are the same list with the same flags")
for r in s:
    check(os.path.isfile(os.path.join(ROOT, "tests", r[1] + "_test.cpp")), f"tests/{r[1]}_test.cpp exists ({r[0]})")
# the self-check: a quick.yml with one more test is caught
extra = open(os.path.join(ROOT, ".github/workflows/quick.yml")).read().replace(
    "          for t in wake_pipe reserve_msg;", "          g++ -std=c++17 -Isrc tests/zz_test.cpp -o /tmp/zz && /tmp/zz\n          for t in wake_pipe reserve_msg;", 1)
check(set(yml_rows(extra)) - set(s) == {("zz", "zz", "-std=c++17 -Isrc @SRC@")}, "self-check: a test added to quick.yml only is reported")
print("all ok" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
