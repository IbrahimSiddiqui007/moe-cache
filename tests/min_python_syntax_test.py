#!/usr/bin/env python3
"""TOOLS-1780 (critic G1): every shipped .py must still parse on the oldest Python we support (3.8+: README, the launcher's docstring). The checking Python is newer, so this cannot just
compile the files: it parses with feature_version=(3, 8) (no match, no parenthesised with, ...) and checks f-strings by hand, because PEP 701 (3.12+) lets an f-string expression reuse
the string's own quote, contain a backslash or a comment, and older Pythons raise SyntaxError for each of those. The launcher imports most of bin/ on every start, so one such line breaks it for users on 3.8-3.11.
   python3 tests/min_python_syntax_test.py"""
import ast, os, subprocess, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN = (3, 8)
fails = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        fails.append(what)


def problems(src, name="x"):
    """-> [(line, why)] for syntax newer than MIN: parse errors with feature_version, and PEP 701 f-strings."""
    try:
        tree = ast.parse(src, feature_version=MIN)
    except SyntaxError as e:
        return [(e.lineno or 0, "SyntaxError for Python %d.%d: %s" % (MIN + (e.msg,)))]
    out = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.JoinedStr):
            continue
        seg = ast.get_source_segment(src, n)
        if not seg:
            continue
        i = 0
        while i < len(seg) and seg[i] not in "'\"":
            i += 1
        q = seg[i:i + 3] if seg[i:i + 3] in ('"""', "'''") else seg[i:i + 1]
        for v in n.values:
            if not isinstance(v, ast.FormattedValue):
                continue
            expr = ast.get_source_segment(src, v.value) or ""
            if "\\" in expr:
                out.append((v.lineno, "a backslash inside an f-string expression (3.12+ only)"))
            for sub in ast.walk(v.value):
                if isinstance(sub, ast.Constant) and not isinstance(sub.value, str):
                    continue
                if isinstance(sub, (ast.Constant, ast.JoinedStr)):
                    s = (ast.get_source_segment(src, sub) or "").lstrip("rbfRBF")
                    if len(q) == 1 and s[:1] == q:
                        out.append((sub.lineno, "the f-string's own quote reused inside {} (3.12+ only)"))
    return out


# the checker itself
check(problems('x = f"a {d["k"]} b"\n') != [], "the checker finds an f-string that reuses its own double quote inside {}")
check(problems("x = f'a {d['k']} b'\n") != [], "the checker finds an f-string that reuses its own single quote inside {}")
check(problems('x = f"a {d[\'k\']} b"\n') == [] and problems("x = f'a {d[\"k\"]} b'\n") == [], "the other quote inside {} is fine")
check(problems('x = f"a {chr(10)} b"\nprint(f"{x!r:>5}")\n') == [], "plain f-strings are fine")
check(problems('x = f"a {"\\n".join(y)} b"\n') != [], "a backslash inside {} is found")
check(problems('match x:\n    case 1: pass\n') != [], "a match statement (3.10+) is found")
check(problems('x = f"""a {d["k"]} b"""\n') == [], "a triple-quoted f-string may hold a single double quote inside {}")

try:
    files = subprocess.run(["git", "ls-files", "*.py"], cwd=HERE, capture_output=True, text=True, timeout=60, check=True).stdout.split("\n")
except Exception:
    files = [os.path.relpath(os.path.join(dp, f), HERE) for dp, dn, fn in os.walk(HERE) if ".git" not in dp and "work" not in dp.split(os.sep) for f in fn if f.endswith(".py")]
bad = []
n = 0
for rel in files:
    p = os.path.join(HERE, rel)
    if not rel.endswith(".py") or not os.path.isfile(p):
        continue
    with open(p, encoding="utf-8") as fh:
        src = fh.read()
    n += 1
    for ln, why in problems(src, rel):
        bad.append(f"{rel}:{ln} {why}")
check(n > 100 and not bad, f"all {n} tracked .py files parse on Python {MIN[0]}.{MIN[1]}" + ("" if not bad else ": " + "; ".join(bad[:15])))
print("min python syntax test: " + ("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
